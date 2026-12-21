"""HTTP front end for the real-model engine.

    python -m kvcache.server --random-model smollm2-135m --keys keys.json --policy borrowing

Tenant identity
---------------
The tenant is decided here, on the server, from the API key in the
``Authorization: Bearer <key>`` header. Nothing in the request body can change
it: a ``tenant`` field in the body is ignored. This is what makes the cache's
reuse isolation meaningful.

``keys.json`` maps each tenant to its key, plus an optional operator key::

    {"tenants": {"alice": "sk-alice-...", "bob": "sk-bob-..."}, "admin_key": "sk-admin-..."}

Endpoints
---------
``POST /v1/completions``
    Body: ``{"prompt": "text"}`` or ``{"tokens": [1, 2, 3]}``, optional
    ``"max_tokens"``. Returns the generated tokens (and text when a tokenizer
    is loaded), token usage and timing.
``GET /admin/stats``
    Operator only (needs the admin key). Per-tenant cache statistics, which
    reveal who evicted whom and must not be shown to tenants.
``GET /healthz``
    No key needed.

Requests are served one at a time.
"""

from __future__ import annotations

import argparse
import hmac
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Mapping, Optional, Sequence

from .cache import PUBLIC_ACCOUNT, SHARING_RULES, PrefixCache
from .policies import POLICY_NAMES, make_policy

MAX_BODY_BYTES = 8 * 1024 * 1024


class Tenants:
    """Maps API keys to tenants. The only place a tenant identity is created."""

    def __init__(self, keys: Mapping[str, str], admin_key: Optional[str] = None):
        if PUBLIC_ACCOUNT in keys:
            raise ValueError(f"{PUBLIC_ACCOUNT!r} is reserved and cannot be a tenant")
        if len(set(keys.values())) != len(keys):
            raise ValueError("every tenant needs its own key")
        if admin_key is not None and admin_key in keys.values():
            raise ValueError("the admin key must differ from every tenant key")
        self._keys = dict(keys)  # tenant -> key
        self._admin_key = admin_key

    @classmethod
    def from_file(cls, path: str) -> "Tenants":
        with open(path) as f:
            data = json.load(f)
        return cls(data["tenants"], data.get("admin_key"))

    @property
    def names(self) -> list[str]:
        return list(self._keys)

    @staticmethod
    def _bearer(header: Optional[str]) -> Optional[str]:
        if not header or not header.startswith("Bearer "):
            return None
        return header[len("Bearer ") :].strip()

    def tenant_for(self, header: Optional[str]) -> Optional[str]:
        """The tenant this Authorization header belongs to, or None."""
        presented = self._bearer(header)
        if presented is None:
            return None
        found = None
        for tenant, key in self._keys.items():  # compare against every key, in constant time
            if hmac.compare_digest(presented.encode(), key.encode()):
                found = tenant
        return found

    def is_admin(self, header: Optional[str]) -> bool:
        presented = self._bearer(header)
        if presented is None or self._admin_key is None:
            return False
        return hmac.compare_digest(presented.encode(), self._admin_key.encode())


def stats_snapshot(engine) -> dict:
    """Operator view of the cache."""
    cache: PrefixCache = engine.cache
    accounts = sorted(set(cache.stats) | set(cache.owners()))
    return {
        "policy": cache.policy.name,
        "sharing": cache.sharing,
        "capacity_blocks": cache.capacity,
        "used_blocks": cache.used,
        "block_bytes": engine.block_bytes,
        "cache_bytes": engine.cache_bytes(),
        "accounts": {
            account: {
                "usage_blocks": cache.usage(account),
                "requests": cache.stats[account].requests,
                "prompt_tokens": cache.stats[account].prompt_tokens,
                "hit_tokens": cache.stats[account].hit_tokens,
                "evicted_blocks": cache.stats[account].evicted_blocks,
                "evicted_by_others": cache.stats[account].evicted_by_others,
            }
            for account in accounts
        },
        "cross_evictions": [
            {"evictor": evictor, "victim": victim, "blocks": blocks}
            for (evictor, victim), blocks in sorted(cache.cross_evictions.items())
        ],
    }


def make_server(engine, tenants: Tenants, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """An HTTP server around ``engine``. Call ``serve_forever()`` on the result."""
    started = time.monotonic()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # quiet by default
            pass

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                return self._send(200, {"status": "ok"})
            if self.path == "/admin/stats":
                if not tenants.is_admin(self.headers.get("Authorization")):
                    return self._send(403, {"error": "operator key required"})
                return self._send(200, stats_snapshot(engine))
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/completions":
                return self._send(404, {"error": "not found"})
            # The tenant comes from the key and from nowhere else.
            tenant = tenants.tenant_for(self.headers.get("Authorization"))
            if tenant is None:
                return self._send(401, {"error": "missing or unknown API key"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY_BYTES:
                    return self._send(400, {"error": "request body missing or too large"})
                body = json.loads(self.rfile.read(length))
                tokens = self._tokens(body)
                max_tokens = int(body.get("max_tokens", 16))
                if not 1 <= max_tokens <= 1024:
                    raise ValueError("max_tokens must be between 1 and 1024")
            except (ValueError, TypeError, KeyError) as error:
                return self._send(400, {"error": str(error)})

            began = time.perf_counter()
            done = engine.complete(tenant, tokens, max_tokens, now=time.monotonic() - started)
            response = {
                "tokens": done.tokens,
                "usage": {
                    "prompt_tokens": done.prompt_tokens,
                    "cached_tokens": done.cached_tokens,
                    "completion_tokens": len(done.tokens),
                },
                "timing": {
                    "ttft_ms": round(done.ttft_ms, 3),
                    "total_ms": round((time.perf_counter() - began) * 1000, 3),
                },
            }
            if engine.tokenizer is not None:
                response["text"] = engine.tokenizer.decode(done.tokens)
            self._send(200, response)

        def _tokens(self, body: dict) -> list[int]:
            if not isinstance(body, dict):
                raise ValueError("the body must be a JSON object")
            if "tokens" in body:
                tokens = body["tokens"]
                vocab = engine.model.config.vocab_size
                if (
                    not isinstance(tokens, list)
                    or not tokens
                    or not all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < vocab for t in tokens)
                ):
                    raise ValueError(f"tokens must be a non-empty list of integers below {vocab}")
            elif "prompt" in body:
                if engine.tokenizer is None:
                    raise ValueError("no tokenizer is loaded; send 'tokens' instead of 'prompt'")
                if not isinstance(body["prompt"], str) or not body["prompt"]:
                    raise ValueError("prompt must be a non-empty string")
                tokens = engine.tokenizer.encode(body["prompt"])
            else:
                raise ValueError("send either 'prompt' or 'tokens'")
            limit = getattr(engine.model.config, "max_position_embeddings", None)
            if limit and len(tokens) + int(body.get("max_tokens", 16)) > limit:
                raise ValueError(f"prompt plus max_tokens exceeds the model's limit of {limit} tokens")
            return tokens

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .engine import PRESETS, Engine, pretrained_model, random_model

    parser = argparse.ArgumentParser(description="Serve a model with a tenant-aware prefix cache.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", help="Hugging Face model name (downloads weights)")
    source.add_argument("--random-model", choices=sorted(PRESETS), default="smollm2-135m",
                        help="architecture to build with random weights (default smollm2-135m)")  # fmt: skip
    parser.add_argument("--keys", required=True, help="JSON file mapping tenants to API keys")
    parser.add_argument("--policy", choices=POLICY_NAMES, default="borrowing")
    parser.add_argument("--sharing", choices=SHARING_RULES, default="split",
                        help="who is charged for a registered public prefix")  # fmt: skip
    parser.add_argument("--capacity-mb", type=float, default=256.0, help="cache size in megabytes")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--public-prompt-file", help="text file with a prefix every tenant may share")
    parser.add_argument("--half-life", type=float, default=60.0, help="fair_share: seconds")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    tenants = Tenants.from_file(args.keys)
    if args.model:
        model, tokenizer = pretrained_model(args.model)
    else:
        model, tokenizer = random_model(args.random_model), None
    if args.public_prompt_file and tokenizer is None:
        parser.error("--public-prompt-file needs a tokenizer, so it needs --model")

    # The cache size in blocks depends on the model, so measure one block first.
    probe = Engine(model, PrefixCache(1, make_policy("global", tenants.names, 1), args.block_size), device=args.device)
    capacity = max(1, int(args.capacity_mb * 1e6 // probe.block_bytes))
    public = tokenizer.encode(open(args.public_prompt_file).read()) if args.public_prompt_file else []
    pool = len(public) // args.block_size if args.sharing == "shared_pool" else 0
    policy = make_policy(args.policy, tenants.names, capacity, half_life=args.half_life, public_pool=pool)
    cache = PrefixCache(capacity, policy, args.block_size, args.sharing)
    if public:
        cache.register_public(public)
    engine = Engine(model, cache, tokenizer, args.device)

    server = make_server(engine, tenants, args.host, args.port)
    print(
        f"serving on http://{args.host}:{args.port}  policy={args.policy}  sharing={args.sharing}  "
        f"cache={capacity} blocks ({capacity * engine.block_bytes / 1e6:.0f} MB)  tenants={', '.join(tenants.names)}",
        file=sys.stderr,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
