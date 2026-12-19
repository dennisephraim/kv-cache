"""The synthetic workload generator."""

import pytest

from kvcache.workload import TenantProfile, Workload, benign, mixed, noisy


def two_tenants(seed=0, **kw):
    return Workload((benign("victim", 5.0, prefix_count=4), noisy("noisy", 20.0)), duration=30, seed=seed, **kw)


def prefix_of(request, workload, tokens=512):
    start = workload.public_tokens
    return tuple(request.tokens[start : start + tokens])


def test_same_seed_gives_identical_requests():
    assert list(two_tenants(3).requests()) == list(two_tenants(3).requests())


def test_different_seeds_give_different_requests():
    assert list(two_tenants(3).requests()) != list(two_tenants(4).requests())


def test_requests_arrive_in_time_order_within_the_duration():
    times = [r.time for r in two_tenants().requests()]
    assert times == sorted(times)
    assert 0 < times[0] and times[-1] < 30


def test_request_rate_matches_the_profile():
    workload = Workload((benign("a", 5.0), noisy("b", 20.0)), duration=400, seed=1)
    counts = {"a": 0, "b": 0}
    for request in workload.requests():
        counts[request.tenant] += 1
    assert counts["a"] == pytest.approx(5.0 * 400, rel=0.1)
    assert counts["b"] == pytest.approx(20.0 * 400, rel=0.1)


def test_benign_tenant_reuses_a_fixed_set_of_prefixes():
    workload = two_tenants()
    prefixes = {prefix_of(r, workload) for r in workload.requests() if r.tenant == "victim"}
    assert len(prefixes) == 4


def test_noisy_tenant_never_repeats_a_prefix():
    workload = two_tenants()
    requests = [r for r in workload.requests() if r.tenant == "noisy"]
    assert len({prefix_of(r, workload) for r in requests}) == len(requests)
    assert all(r.reusable_tokens == 0 for r in requests)


def test_suffix_is_always_new():
    workload = two_tenants()
    suffixes = [tuple(r.tokens[-64:]) for r in workload.requests()]
    assert len(set(suffixes)) == len(suffixes)


def test_mixed_tenant_reuses_some_of_the_time():
    workload = Workload((mixed("m", 20.0, reuse_prob=0.5, prefix_count=3),), duration=100, seed=2)
    requests = list(workload.requests())
    reused = sum(r.reusable_tokens > 0 for r in requests)
    assert reused / len(requests) == pytest.approx(0.5, abs=0.07)


def test_popularity_skew_favours_the_first_prefixes():
    def top_share(alpha):
        workload = Workload((benign("a", 50.0, prefix_count=10, zipf_alpha=alpha),), duration=100, seed=5)
        seen = [prefix_of(r, workload) for r in workload.requests()]
        return max(seen.count(p) for p in set(seen)) / len(seen)

    assert top_share(0.0) < 0.15
    assert top_share(1.5) > 0.4


def test_removing_a_tenant_leaves_the_others_unchanged():
    workload = two_tenants()
    together = [r for r in workload.requests() if r.tenant == "victim"]
    alone = list(workload.only("victim").requests())
    assert together == alone


def test_changing_one_tenant_leaves_the_others_unchanged():
    quiet = Workload((benign("victim", 5.0), noisy("noisy", 1.0)), duration=30, seed=0)
    loud = Workload((benign("victim", 5.0), noisy("noisy", 50.0)), duration=30, seed=0)
    victim = lambda w: [r for r in w.requests() if r.tenant == "victim"]  # noqa: E731
    assert victim(quiet) == victim(loud)


def test_public_prompt_starts_every_request_that_uses_it():
    workload = Workload(
        (benign("a", 5.0), benign("b", 5.0, use_public=False)), duration=20, public_tokens=128, seed=0
    )
    public = workload.public_prefix()
    assert len(public) == 128
    for request in workload.requests():
        if request.tenant == "a":
            assert request.tokens[:128] == public
            assert len(request.tokens) == 128 + 512 + 64
            assert request.reusable_tokens == 128 + 512
        else:
            assert request.tokens[:128] != public
            assert len(request.tokens) == 512 + 64


def test_common_pool_gives_tenants_identical_prefixes():
    workload = Workload(
        (benign("a", 10.0, common_prob=1.0), benign("b", 10.0, common_prob=1.0)),
        duration=50,
        common_count=3,
        seed=0,
    )
    by_tenant = {"a": set(), "b": set()}
    for request in workload.requests():
        by_tenant[request.tenant].add(prefix_of(request, workload))
    assert by_tenant["a"] == by_tenant["b"]
    assert len(by_tenant["a"]) == 3


def test_private_prefixes_differ_between_tenants():
    workload = Workload((benign("a", 10.0), benign("b", 10.0)), duration=50, seed=0)
    by_tenant = {"a": set(), "b": set()}
    for request in workload.requests():
        by_tenant[request.tenant].add(prefix_of(request, workload))
    assert not by_tenant["a"] & by_tenant["b"]


def test_activity_window_is_respected():
    workload = Workload((benign("a", 10.0, start=10.0, stop=20.0),), duration=60, seed=0)
    times = [r.time for r in workload.requests()]
    assert times and 10 < min(times) and max(times) < 20


def test_tokens_stay_inside_the_vocabulary():
    workload = two_tenants(vocab=1000, public_tokens=32)
    assert all(0 <= t < 1000 for r in workload.requests() for t in r.tokens)


def test_invalid_profiles_are_rejected():
    with pytest.raises(ValueError):
        TenantProfile("a", rate=0)
    with pytest.raises(ValueError):
        TenantProfile("a", rate=1, reuse_prob=1.5)
    with pytest.raises(ValueError):
        Workload((benign("a", 1.0), benign("a", 2.0)), duration=10)
