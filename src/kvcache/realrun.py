"""The noisy-neighbour experiment on a real model.

    python -m kvcache.realrun --random-model smollm2-135m --seeds 2
    python -m kvcache.realrun --model HuggingFaceTB/SmolLM2-135M --seeds 2

Three steps:

1. Calibrate. Time prompts of several lengths with several cached fractions,
   and fit the simulator's cost model to them: ms per computed token, ms per
   reused token, ms per request.
2. Measure. Run the workload against every policy on the model: cached blocks
   hold real key/value tensors, hits skip real computation, and time is
   measured with a clock.
3. Compare. Rerun the same workload in the simulator with the fitted cost
   model and put the two side by side. The fit never sees the experiment's
   requests, so this is a genuine prediction.

``--random-model`` builds the architecture with random weights and needs no
download. Latency and memory depend on the architecture, not on the weight
values, so the measurements are valid for that architecture; the generated
text is noise. ``--model`` downloads real weights from the Hugging Face hub.

What this does and does not validate: the eviction decisions come from the
same cache code in both cases, so coverage will match almost exactly. What is
being checked is that reusing stored tensors is correct and really is that
much cheaper, that latency grows linearly with uncached tokens as the cost
model assumes, and that memory per block is what the cache accounts for.

Arrival times are stretched automatically so the server is about 70% busy when
nothing is cached, whatever the speed of the machine.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import asdict, replace
from typing import Optional, Sequence

import torch

from .engine import PRESETS, Engine, pretrained_model, random_model
from .cache import PrefixCache
from .experiments import _system_row, _tenant_row, format_report, summarize, write_csv
from .policies import POLICY_NAMES, GlobalPolicy
from .sim import CacheConfig, CostModel, RunResult, build_cache, replay, simulate
from .workload import Request, Workload, benign, noisy

VICTIM = "victim"


def make_workload(args, vocab: int, seed: int) -> Workload:
    return Workload(
        (
            benign(VICTIM, args.victim_rate, prefix_count=args.prefix_count,
                   prefix_tokens=args.prefix_tokens, suffix_tokens=args.suffix_tokens),
            noisy("noisy", args.noisy_rate, prefix_tokens=args.prefix_tokens,
                  suffix_tokens=args.suffix_tokens),
        ),
        duration=args.duration,
        vocab=vocab,
        seed=seed,
    )  # fmt: skip


def measure(
    model, workload: Workload, policy: str, config: CacheConfig, warmup: float, time_scale: float,
    samples: list, device: str, progress=None,
) -> tuple[RunResult, float]:  # fmt: skip
    """Replay ``workload`` on the model. Returns the run and the peak cache memory in MB."""
    engine = Engine(model, build_cache(policy, workload, config), device=device)
    peak = 0

    def serve(request: Request, start: float):
        nonlocal peak
        done = engine.complete(request.tenant, request.tokens, now=start)
        peak = max(peak, engine.cache.used)
        samples.append((done.cached_tokens, done.prompt_tokens - done.cached_tokens, done.ttft_ms))
        if progress:
            progress()
        return done.access, done.ttft_ms, done.busy_ms

    run = replay(workload, engine.cache, serve, warmup, time_scale=time_scale)
    return run, peak * engine.block_bytes / 1e6


def calibrate(
    model,
    block_size: int,
    device: str = "cpu",
    lengths: Sequence[int] = (64, 128, 256, 512),
    cached_fractions: Sequence[float] = (0.0, 0.5, 1.0),
    repeats: int = 3,
) -> list[tuple[int, int, float]]:
    """Time prompts of different lengths with different amounts already cached.

    Returns ``(reused tokens, computed tokens, ms to first token)`` per prompt.
    Length and cached fraction are varied independently; without that, the
    per-request cost and the per-token costs cannot be told apart.
    """
    engine = Engine(model, PrefixCache(4 * max(lengths) // block_size, GlobalPolicy(), block_size), device=device)
    vocab = model.config.vocab_size
    generator = torch.Generator().manual_seed(12345)
    samples = []
    for round_ in range(repeats + 1):  # the first round warms up and is not kept
        for length in lengths:
            for fraction in cached_fractions:
                prompt = torch.randint(0, vocab, (length,), generator=generator).tolist()
                cached = int(length * fraction) // block_size * block_size
                if cached:
                    engine.complete("calibration", prompt[:cached])
                done = engine.complete("calibration", prompt)
                if round_:
                    samples.append((done.cached_tokens, length - done.cached_tokens, done.ttft_ms))
    return samples


def prediction_error(cost: CostModel, samples: Sequence[tuple[int, int, float]]) -> float:
    """Median relative error of the cost model on ``samples`` (0.05 = 5%)."""
    errors = sorted(abs(cost.prefill_ms(hit, miss) - ms) / ms for hit, miss, ms in samples)
    return errors[len(errors) // 2]


def fit_cost_model(samples: Sequence[tuple[int, int, float]]) -> tuple[CostModel, float]:
    """Least-squares fit of ``ms = overhead + miss * a + hit * b``; also returns R squared."""
    hit = torch.tensor([s[0] for s in samples], dtype=torch.float64)
    miss = torch.tensor([s[1] for s in samples], dtype=torch.float64)
    ms = torch.tensor([s[2] for s in samples], dtype=torch.float64)
    design = torch.stack([torch.ones_like(miss), miss, hit], dim=1)
    overhead, per_miss, per_hit = torch.linalg.lstsq(design, ms.unsqueeze(1)).solution.squeeze(1).tolist()
    residual = ms - design @ torch.tensor([overhead, per_miss, per_hit], dtype=torch.float64)
    r_squared = 1 - float((residual**2).sum() / ((ms - ms.mean()) ** 2).sum())
    return CostModel(miss_ms_per_token=per_miss, hit_ms_per_token=per_hit, overhead_ms=overhead), r_squared


def comparison_table(summaries: Sequence[dict]) -> str:
    """Victim's numbers, measured next to simulated, one line per policy."""
    by_key = {(s["case"], s["tenant"]): s for s in summaries}
    lines = [
        f"{'policy':14s} {'coverage':>19s} {'mean prefill (ms)':>21s} {'ttft p95 (ms)':>21s}",
        f"{'':14s} {'measured':>9s} {'simulated':>9s} {'measured':>10s} {'simulated':>10s} "
        f"{'measured':>10s} {'simulated':>10s}",
    ]
    for policy in POLICY_NAMES:
        real, sim = by_key.get((policy, VICTIM)), by_key.get((f"{policy} (simulated)", VICTIM))
        if not real or not sim:
            continue
        lines.append(
            f"{policy:14s} {real['coverage']:9.3f} {sim['coverage']:9.3f} "
            f"{real['prefill_mean_ms']:10.1f} {sim['prefill_mean_ms']:10.1f} "
            f"{real['ttft_p95_ms']:10.1f} {sim['ttft_p95_ms']:10.1f}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Noisy-neighbour experiment on a real model.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", help="Hugging Face model name (downloads weights)")
    source.add_argument("--random-model", choices=sorted(PRESETS), default="smollm2-135m",
                        help="architecture to build with random weights (default smollm2-135m)")  # fmt: skip
    parser.add_argument("--policies", default=",".join(POLICY_NAMES), help="comma-separated policies")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--duration", type=float, default=75.0, help="workload length in seconds")
    parser.add_argument("--warmup", type=float, default=15.0, help="seconds not measured")
    parser.add_argument("--victim-rate", type=float, default=1.0)
    parser.add_argument("--noisy-rate", type=float, default=4.0)
    parser.add_argument("--prefix-count", type=int, default=8, help="prefixes the victim reuses")
    parser.add_argument("--prefix-tokens", type=int, default=192)
    parser.add_argument("--suffix-tokens", type=int, default=64)
    parser.add_argument("--capacity-blocks", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--target-load", type=float, default=0.7,
                        help="how busy the server should be when nothing is cached")  # fmt: skip
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for the model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=os.path.join("results", "real"))
    args = parser.parse_args(argv)

    say = lambda message: print(message, file=sys.stderr, flush=True)  # noqa: E731
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.model:
        model, _ = pretrained_model(args.model)
        model_name, weights = args.model, "pretrained"
    else:
        model = random_model(args.random_model)
        model_name, weights = args.random_model, "random"
    model = model.to(args.device)
    vocab = model.config.vocab_size
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    config = CacheConfig(args.capacity_blocks, block_size=args.block_size)

    # How slow is this machine? Stretch time so that the offered load is the target.
    probe = Engine(model, build_cache("global", make_workload(args, vocab, 0), config), device=args.device)
    prompt_tokens = args.prefix_tokens + args.suffix_tokens
    uncached_ms = probe.time_uncached(prompt_tokens)
    offered = (args.victim_rate + args.noisy_rate) * uncached_ms / 1000
    time_scale = max(1.0, offered / args.target_load)
    config = replace(config, half_life=config.half_life * time_scale)
    block_mb = probe.block_bytes / 1e6
    say(f"{model_name} ({weights} weights), {torch.get_num_threads()} threads on {args.device}")
    say(f"an uncached {prompt_tokens}-token prompt takes {uncached_ms:.0f} ms; "
        f"arrival times stretched x{time_scale:.2f} for a {args.target_load:.0%} uncached load")  # fmt: skip
    say(f"cache: {args.capacity_blocks} blocks = {args.capacity_blocks * block_mb:.0f} MB "
        f"({probe.block_bytes / args.block_size / 1024:.1f} KB per token)")  # fmt: skip
    del probe

    cost, r_squared = fit_cost_model(calibrate(model, args.block_size, args.device))
    say(f"calibrated cost model: {cost.miss_ms_per_token:.3f} ms per computed token, "
        f"{cost.hit_ms_per_token:.4f} ms per reused token, {cost.overhead_ms:.1f} ms per request "
        f"(R squared {r_squared:.3f})")  # fmt: skip

    rows: list[dict] = []
    samples: list[tuple[int, int, float]] = []
    peak_mb: dict[str, float] = {}
    started = time.time()
    for seed in range(args.seeds):
        workload = make_workload(args, vocab, seed)
        total = sum(1 for _ in workload.requests())
        for policy in policies:
            count = 0

            def progress(policy: str = policy) -> None:
                nonlocal count
                count += 1
                if count % 25 == 0:
                    print(f"\rseed {seed} {policy}: {count} requests", end="", file=sys.stderr, flush=True)

            shared, peak = measure(model, workload, policy, config, args.warmup, time_scale,
                                   samples, args.device, progress)  # fmt: skip
            solo, _ = measure(model, workload.only(VICTIM), policy, config, args.warmup, time_scale,
                              samples, args.device, progress)  # fmt: skip
            peak_mb[policy] = max(peak_mb.get(policy, 0.0), peak)
            key = {"scenario": "real_noisy_neighbor", "case": policy, "seed": seed, "source": "measured"}
            for tenant, metrics in shared.tenants.items():
                alone = solo.tenants[tenant] if tenant == VICTIM else None
                rows.append({**key, "tenant": tenant, **_tenant_row(metrics, alone)})
            rows.append({**key, "tenant": "(all)", **_system_row(shared), "server_load": shared.server_load})
            say(f"\rseed {seed} {policy}: victim coverage {shared.tenants[VICTIM].coverage:.3f}, "
                f"server {shared.server_load:.0%} busy, {total} requests, {time.time() - started:.0f}s elapsed")  # fmt: skip

    error = prediction_error(cost, samples)
    say(f"the calibrated cost model predicts the experiment's {len(samples)} requests "
        f"with a median error of {error:.1%}")  # fmt: skip

    # The same workloads in the simulator, with the fitted cost model.
    for seed in range(args.seeds):
        workload = make_workload(args, vocab, seed)
        for policy in policies:
            shared = simulate(workload, build_cache(policy, workload, config), cost, args.warmup,
                              time_scale=time_scale)  # fmt: skip
            solo = simulate(workload.only(VICTIM), build_cache(policy, workload, config), cost,
                            args.warmup, time_scale=time_scale)  # fmt: skip
            key = {"scenario": "real_noisy_neighbor", "case": f"{policy} (simulated)", "seed": seed,
                   "source": "simulated"}  # fmt: skip
            for tenant, metrics in shared.tenants.items():
                alone = solo.tenants[tenant] if tenant == VICTIM else None
                rows.append({**key, "tenant": tenant, **_tenant_row(metrics, alone)})
            rows.append({**key, "tenant": "(all)", **_system_row(shared), "server_load": shared.server_load})

    summaries = summarize(rows)
    print(f"Measured on {model_name} ({weights} weights), {args.seeds} seeds\n")
    print(format_report([s for s in summaries if "(simulated)" not in s["case"]]))
    print("\nVictim: measured against the simulator using the calibrated cost model\n")
    print(comparison_table(summaries))

    os.makedirs(args.out, exist_ok=True)
    write_csv(rows, os.path.join(args.out, "rows.csv"))
    meta = {
        "model": model_name,
        "weights": weights,
        "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "device": args.device,
        "threads": torch.get_num_threads(),
        "machine": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "seeds": args.seeds,
        "settings": {k: v for k, v in vars(args).items() if k not in ("model", "random_model", "out")},
        "uncached_prompt_ms": uncached_ms,
        "time_scale": time_scale,
        "kv_bytes_per_token": int(block_mb * 1e6 / args.block_size),
        "capacity_mb": args.capacity_blocks * block_mb,
        "peak_cache_mb": peak_mb,
        "fitted_cost_model": asdict(cost),
        "fit_r_squared": r_squared,
        "experiment_requests": len(samples),
        "median_prediction_error": error,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nRows written to {os.path.join(args.out, 'rows.csv')}, settings to {os.path.join(args.out, 'meta.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
