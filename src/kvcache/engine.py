"""Real-model engine: the prefix cache holding real key/value tensors.

The cache logic is exactly the one the simulator uses (``PrefixCache`` and a
policy). The difference is that each cached block now carries the model's
actual key/value vectors for its 16 tokens, a hit really skips computation,
and time is measured instead of modelled.

Serving a prompt:

1. ask the cache which leading blocks of the prompt are stored (for this tenant);
2. glue those blocks' tensors together and hand them to the model as its past;
3. run the model on the remaining tokens only - the first token it produces
   marks the time to first token;
4. cut the newly computed key/value vectors into blocks and offer them to the
   cache, which admits or evicts according to the policy.

Requests are served one at a time.

Needs ``torch`` and ``transformers``.
"""

from __future__ import annotations

import inspect
import threading
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from .cache import AccessResult, PrefixCache

# Architectures that can be built with random weights, without downloading
# anything. Timing and memory depend on the architecture, not on the weight
# values, so these are enough to measure latency; the text they produce is noise.
PRESETS: dict[str, dict] = {
    # Two small layers: for tests.
    "tiny": dict(
        vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
        tie_word_embeddings=True,
    ),
    # Same shape as HuggingFaceTB/SmolLM2-135M.
    "smollm2-135m": dict(
        vocab_size=49152, hidden_size=576, intermediate_size=1536, num_hidden_layers=30,
        num_attention_heads=9, num_key_value_heads=3, max_position_embeddings=8192,
        tie_word_embeddings=True,
    ),
    # Same shape as HuggingFaceTB/SmolLM2-360M.
    "smollm2-360m": dict(
        vocab_size=49152, hidden_size=960, intermediate_size=2560, num_hidden_layers=32,
        num_attention_heads=15, num_key_value_heads=5, max_position_embeddings=8192,
        tie_word_embeddings=True,
    ),
}  # fmt: skip


def random_model(preset: str, seed: int = 0):
    """A model with the preset's architecture and random weights (no download)."""
    from transformers import LlamaConfig, LlamaForCausalLM

    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
    torch.manual_seed(seed)
    return LlamaForCausalLM(LlamaConfig(**PRESETS[preset])).eval()


def pretrained_model(name: str):
    """A model and its tokenizer from the Hugging Face hub (downloads the weights)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return AutoModelForCausalLM.from_pretrained(name).eval(), AutoTokenizer.from_pretrained(name)


@dataclass
class Completion:
    tokens: list[int]  # generated tokens
    prompt_tokens: int
    cached_tokens: int  # prompt tokens whose key/value vectors came from the cache
    ttft_ms: float  # request start to first generated token
    busy_ms: float  # request start until the engine is free again
    access: AccessResult


class Engine:
    def __init__(self, model, cache: PrefixCache, tokenizer=None, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.cache = cache
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.lock = threading.Lock()
        # The model without its output layer. Running it directly lets us turn
        # only the last position into vocabulary scores, as serving engines do,
        # instead of every position of the prompt.
        self._body = self.model.base_model
        self._head = self.model.get_output_embeddings()
        # Newer transformers releases call the argument ``cache``, older ones ``past_key_values``.
        self._past_kwarg = (
            "cache" if "cache" in inspect.signature(self._body.forward).parameters else "past_key_values"
        )
        self.block_bytes = self._measure_block_bytes()

    # ------------------------------------------------------------- serving

    def complete(
        self,
        tenant: str,
        tokens: Sequence[int],
        max_new_tokens: int = 1,
        now: Optional[float] = None,
    ) -> Completion:
        """Serve one prompt for ``tenant`` (which must come from a trusted source)."""
        if not tokens:
            raise ValueError("the prompt is empty")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        tokens = list(tokens)
        size = self.cache.block_size
        with self.lock, torch.inference_mode():
            started = self._clock()
            hit = self.cache.match(tenant, tokens)
            # The model needs at least one token to run on, even if all are cached.
            reused = min(len(hit) * size, len(tokens) - 1)
            past = self._assemble([block.payload for block in hit], reused)
            scores, past = self._forward(tokens[reused:], past)
            first = int(scores.argmax())
            ttft_ms = (self._clock() - started) * 1000

            layers = self._layers(past)

            def payload(index: int) -> torch.Tensor:
                lo, hi = index * size, (index + 1) * size
                return torch.stack([torch.stack((k[0, :, lo:hi], v[0, :, lo:hi])) for k, v in layers])

            access = self.cache.access(tenant, tokens, now=now, payload_fn=payload)
            busy_ms = (self._clock() - started) * 1000

            generated = [first]
            while len(generated) < max_new_tokens:
                scores, past = self._forward(generated[-1:], past)
                generated.append(int(scores.argmax()))

        return Completion(
            tokens=generated,
            prompt_tokens=len(tokens),
            cached_tokens=reused,
            ttft_ms=ttft_ms,
            busy_ms=busy_ms,
            access=access,
        )

    # ---------------------------------------------------------- inspection

    def cache_bytes(self) -> int:
        """Memory held by cached key/value tensors right now."""
        return sum(block.payload.nbytes for block in self.cache.blocks() if block.payload is not None)

    def time_uncached(self, prompt_tokens: int, repeats: int = 3) -> float:
        """Median milliseconds to prepare a prompt of this length with nothing cached."""
        vocab = self.model.config.vocab_size
        timings = []
        with self.lock, torch.inference_mode():
            for i in range(repeats + 1):
                generator = torch.Generator().manual_seed(i)
                ids = torch.randint(0, vocab, (prompt_tokens,), generator=generator).tolist()
                started = self._clock()
                self._forward(ids, None)
                timings.append((self._clock() - started) * 1000)
        return sorted(timings[1:])[len(timings[1:]) // 2]  # the first run warms up and is dropped

    # ------------------------------------------------------------ internals

    def _clock(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _forward(self, tokens: Sequence[int], past):
        """Run the model on ``tokens`` after ``past``; returns (next-token scores, new past)."""
        ids = torch.tensor([list(tokens)], device=self.device)
        out = self._body(input_ids=ids, use_cache=True, **{self._past_kwarg: past})
        scores = self._head(out.last_hidden_state[:, -1])
        return scores[0], getattr(out, self._past_kwarg)

    @staticmethod
    def _layers(past) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per-layer (keys, values), each shaped [1, heads, tokens, head_dim]."""
        if hasattr(past, "layers"):
            return [(layer.keys, layer.values) for layer in past.layers]
        if hasattr(past, "key_cache"):
            return list(zip(past.key_cache, past.value_cache))
        return [(layer[0], layer[1]) for layer in past]

    def _assemble(self, payloads: list[torch.Tensor], tokens: int):
        """Turn stored blocks back into the past the model expects, cut to ``tokens``."""
        if tokens <= 0:
            return None
        from transformers import DynamicCache

        joined = torch.cat(payloads, dim=3)[:, :, :, :tokens]  # [layers, 2, heads, tokens, head_dim]
        layers = [(joined[i, 0].unsqueeze(0), joined[i, 1].unsqueeze(0)) for i in range(joined.shape[0])]
        try:
            return DynamicCache(ddp_cache_data=layers)
        except TypeError:  # older transformers
            return DynamicCache.from_legacy_cache(tuple(layers))

    def _measure_block_bytes(self) -> int:
        size = self.cache.block_size
        with torch.inference_mode():
            _, past = self._forward([0] * size, None)
        return sum(k.nbytes + v.nbytes for k, v in self._layers(past))
