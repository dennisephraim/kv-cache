"""The real-model engine, its HTTP server and the measurement harness (tiny random model)."""

import gc
import json
import random
import threading
import urllib.error
import urllib.request
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from kvcache import PUBLIC_ACCOUNT, PrefixCache, make_policy  # noqa: E402
from kvcache.engine import Engine, random_model  # noqa: E402
from kvcache.realrun import fit_cost_model  # noqa: E402
from kvcache.realrun import main as realrun_main  # noqa: E402
from kvcache.server import Tenants, make_server  # noqa: E402

BLOCK = 8
TENANTS = ["alice", "bob"]


@pytest.fixture(scope="module")
def model():
    return random_model("tiny")


def make_engine(model, policy="tenant_scoped", capacity=200, **kw) -> Engine:
    cache = PrefixCache(capacity, make_policy(policy, TENANTS, capacity), block_size=BLOCK, **kw)
    return Engine(model, cache)


def prompt(seed: int, tokens: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000) for _ in range(tokens)]


def cold_scores(model, tokens):
    """Next-token scores computed from scratch, with no cache involved."""
    with torch.inference_mode():
        return make_engine(model)._forward(tokens, None)[0]


def warm_scores(engine, tenant, tokens):
    """Next-token scores computed the way the engine serves a request with hits."""
    with torch.inference_mode():
        hit = engine.cache.match(tenant, tokens)
        reused = min(len(hit) * BLOCK, len(tokens) - 1)
        past = engine._assemble([b.payload for b in hit], reused)
        return engine._forward(tokens[reused:], past)[0], reused


# ------------------------------------------------------------ correctness


def test_reusing_cached_blocks_gives_the_same_output_as_computing_from_scratch(model):
    engine = make_engine(model)
    shared = prompt(1, 5 * BLOCK)
    engine.complete("alice", shared + prompt(2, 3 * BLOCK + 3))
    target = shared + prompt(3, 2 * BLOCK + 5)
    scores, reused = warm_scores(engine, "alice", target)
    assert reused == 5 * BLOCK
    assert torch.allclose(scores, cold_scores(model, target), atol=1e-4)


def test_a_fully_cached_prompt_still_produces_the_right_output(model):
    engine = make_engine(model)
    p = prompt(4, 6 * BLOCK)  # exactly six blocks, nothing left over
    cold = engine.complete("alice", p, max_new_tokens=4)
    warm = engine.complete("alice", p, max_new_tokens=4)
    assert cold.cached_tokens == 0
    assert warm.cached_tokens == len(p) - 1  # one token is always recomputed
    assert warm.tokens == cold.tokens
    scores, _ = warm_scores(engine, "alice", p)
    assert torch.allclose(scores, cold_scores(model, p), atol=1e-4)


def test_generation_matches_with_and_without_the_cache(model):
    p = prompt(5, 4 * BLOCK + 2)
    cold = make_engine(model).complete("alice", p, max_new_tokens=6)
    engine = make_engine(model)
    engine.complete("alice", p)
    warm = engine.complete("alice", p, max_new_tokens=6)
    assert len(warm.tokens) == 6
    assert warm.tokens == cold.tokens


def test_engine_reports_what_the_cache_did(model):
    engine = make_engine(model)
    p = prompt(6, 4 * BLOCK + 3)
    first = engine.complete("alice", p)
    assert (first.prompt_tokens, first.cached_tokens) == (len(p), 0)
    assert first.access.inserted_blocks == 4
    second = engine.complete("alice", p)
    assert second.cached_tokens == 4 * BLOCK
    assert second.access.hit_blocks == 4
    assert 0 < second.ttft_ms <= second.busy_ms


def test_invalid_requests_are_rejected(model):
    engine = make_engine(model)
    with pytest.raises(ValueError):
        engine.complete("alice", [])
    with pytest.raises(ValueError):
        engine.complete("alice", [1, 2, 3], max_new_tokens=0)


# -------------------------------------------------------------- isolation


def test_scoped_policy_does_not_reuse_another_tenants_tensors(model):
    engine = make_engine(model, "tenant_scoped")
    p = prompt(7, 4 * BLOCK)
    engine.complete("alice", p)
    assert engine.complete("bob", p).cached_tokens == 0
    assert engine.complete("alice", p).cached_tokens > 0


def test_global_policy_reuses_across_tenants(model):
    engine = make_engine(model, "global")
    p = prompt(7, 4 * BLOCK)
    engine.complete("alice", p)
    assert engine.complete("bob", p).cached_tokens > 0


def test_registered_public_prefix_is_reused_across_tenants(model):
    engine = make_engine(model, "fixed_quota", sharing="split")
    public = prompt(8, 3 * BLOCK)
    engine.cache.register_public(public)
    engine.complete("alice", public + prompt(9, 2 * BLOCK))
    done = engine.complete("bob", public + prompt(9, 2 * BLOCK))
    assert done.cached_tokens == 3 * BLOCK  # the public part only


# ----------------------------------------------------------------- memory


def test_cache_memory_is_blocks_times_block_size(model):
    engine = make_engine(model)
    for seed in range(5):
        engine.complete("alice", prompt(seed, 5 * BLOCK + 1))
    assert engine.cache.used == 25
    assert engine.cache_bytes() == 25 * engine.block_bytes
    block = engine.cache.blocks()[0]
    assert block.payload.nbytes == engine.block_bytes
    assert block.payload._base is None  # its own memory, not a view of a whole prompt


def test_memory_never_exceeds_capacity_and_evicted_tensors_are_freed(model):
    engine = make_engine(model, capacity=20)
    engine.complete("alice", prompt(100, 5 * BLOCK))
    first = weakref.ref(engine.cache.blocks()[0].payload)
    for seed in range(20):
        engine.complete("alice", prompt(200 + seed, 5 * BLOCK))
        assert engine.cache_bytes() <= 20 * engine.block_bytes
    gc.collect()
    assert first() is None


def test_quota_limits_real_memory_per_tenant(model):
    engine = make_engine(model, "fixed_quota", capacity=40)  # 20 blocks each
    useful = prompt(300, 10 * BLOCK)
    engine.complete("alice", useful)
    for seed in range(30):
        engine.complete("bob", prompt(400 + seed, 5 * BLOCK))
    assert engine.cache.usage("bob") == 20
    assert engine.complete("alice", useful).cached_tokens == 10 * BLOCK - 1


def test_uncached_timing_probe(model):
    assert make_engine(model).time_uncached(64, repeats=2) > 0


# ------------------------------------------------------------ HTTP server

KEYS = {"alice": "sk-alice", "bob": "sk-bob"}
ADMIN = "sk-admin"


@pytest.fixture
def server(model):
    engine = make_engine(model)
    httpd = make_server(engine, Tenants(KEYS, ADMIN), port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", engine
    httpd.shutdown()
    httpd.server_close()


def call(base, path, key=None, body=None):
    request = urllib.request.Request(base + path, method="POST" if body is not None else "GET")
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(request, data=data, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_completion_requires_a_known_key(server):
    base, _ = server
    body = {"tokens": prompt(1, 20)}
    assert call(base, "/v1/completions", None, body)[0] == 401
    assert call(base, "/v1/completions", "sk-wrong", body)[0] == 401
    assert call(base, "/v1/completions", ADMIN, body)[0] == 401  # the operator key is not a tenant


def test_completion_returns_tokens_usage_and_timing(server):
    base, _ = server
    body = {"tokens": prompt(2, 4 * BLOCK + 2), "max_tokens": 3}
    status, first = call(base, "/v1/completions", KEYS["alice"], body)
    assert status == 200
    assert len(first["tokens"]) == 3
    assert first["usage"] == {"prompt_tokens": 4 * BLOCK + 2, "cached_tokens": 0, "completion_tokens": 3}
    assert first["timing"]["ttft_ms"] > 0
    _, second = call(base, "/v1/completions", KEYS["alice"], body)
    assert second["usage"]["cached_tokens"] == 4 * BLOCK
    assert second["tokens"] == first["tokens"]


def test_tenant_comes_from_the_key_not_from_the_body(server):
    base, engine = server
    p = prompt(3, 4 * BLOCK)
    call(base, "/v1/completions", KEYS["alice"], {"tokens": p})
    # Bob claims to be alice in the body. He must still be served as bob.
    status, reply = call(base, "/v1/completions", KEYS["bob"], {"tokens": p, "tenant": "alice", "user": "alice"})
    assert status == 200
    assert reply["usage"]["cached_tokens"] == 0
    assert engine.cache.stats["bob"].requests == 1
    assert engine.cache.stats["alice"].requests == 1


def test_stats_are_for_the_operator_only(server):
    base, _ = server
    call(base, "/v1/completions", KEYS["alice"], {"tokens": prompt(4, 3 * BLOCK)})
    assert call(base, "/admin/stats")[0] == 403
    assert call(base, "/admin/stats", KEYS["alice"])[0] == 403
    status, stats = call(base, "/admin/stats", ADMIN)
    assert status == 200
    assert stats["accounts"]["alice"]["requests"] == 1
    assert stats["used_blocks"] == 3
    assert stats["cache_bytes"] == 3 * stats["block_bytes"]


def test_bad_requests_get_a_clear_error(server):
    base, _ = server
    key = KEYS["alice"]
    assert call(base, "/v1/completions", key, {"prompt": "hello"})[0] == 400  # no tokenizer loaded
    assert call(base, "/v1/completions", key, {"tokens": []})[0] == 400
    assert call(base, "/v1/completions", key, {"tokens": [1, 2, 999_999]})[0] == 400
    assert call(base, "/v1/completions", key, {"tokens": [1, True]})[0] == 400
    assert call(base, "/v1/completions", key, {"tokens": [1], "max_tokens": 0})[0] == 400
    assert call(base, "/v1/completions", key, {})[0] == 400
    assert call(base, "/nope", key, {})[0] == 404
    assert call(base, "/healthz") == (200, {"status": "ok"})


def test_key_configuration_is_validated():
    with pytest.raises(ValueError):
        Tenants({"alice": "same", "bob": "same"})
    with pytest.raises(ValueError):
        Tenants({PUBLIC_ACCOUNT: "sk-x"})
    with pytest.raises(ValueError):
        Tenants({"alice": "sk-a"}, admin_key="sk-a")
    tenants = Tenants(KEYS, ADMIN)
    assert tenants.tenant_for("Bearer sk-bob") == "bob"
    assert tenants.tenant_for("sk-bob") is None  # not a Bearer header
    assert tenants.tenant_for(None) is None
    assert tenants.is_admin("Bearer sk-admin") and not tenants.is_admin("Bearer sk-bob")
    assert not Tenants(KEYS).is_admin("Bearer anything")


# ------------------------------------------------------ measurement harness


def test_cost_model_fit_recovers_known_coefficients():
    rng = random.Random(0)
    samples = []
    for _ in range(200):
        hit, miss = rng.randrange(0, 500), rng.randrange(1, 500)
        samples.append((hit, miss, 3.0 + 0.8 * miss + 0.02 * hit))
    cost, r_squared = fit_cost_model(samples)
    assert cost.miss_ms_per_token == pytest.approx(0.8, abs=1e-6)
    assert cost.hit_ms_per_token == pytest.approx(0.02, abs=1e-6)
    assert cost.overhead_ms == pytest.approx(3.0, abs=1e-4)
    assert r_squared == pytest.approx(1.0)


def test_real_run_writes_measured_and_simulated_rows(tmp_path, capsys):
    out = tmp_path / "real"
    code = realrun_main(
        ["--random-model", "tiny", "--seeds", "1", "--duration", "20", "--warmup", "5",
         "--policies", "tenant_scoped,fixed_quota", "--prefix-tokens", "64", "--suffix-tokens", "16",
         "--capacity-blocks", "64", "--out", str(out)]
    )  # fmt: skip
    assert code == 0
    assert "measured" in capsys.readouterr().out
    rows = (out / "rows.csv").read_text().splitlines()
    assert sum("measured" in r for r in rows) == 2 * 3
    assert sum("simulated" in r for r in rows[1:]) == 2 * 3
    meta = json.loads((out / "meta.json").read_text())
    assert meta["weights"] == "random"
    assert meta["fitted_cost_model"]["miss_ms_per_token"] > 0
    assert meta["kv_bytes_per_token"] > 0
