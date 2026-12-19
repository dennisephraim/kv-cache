"""Proportional share and its Slurm-style decayed variant."""

import pytest

from kvcache import PrefixCache, ProportionalPolicy

from conftest import BLOCK, TENANTS, flood, make_cache, prompt, random_workload

WEIGHTS = {"alice": 3, "bob": 2, "carol": 1}  # of a 60-block cache: 30 / 20 / 10


def weighted_cache(half_life=None, capacity=60, weights=WEIGHTS):
    return PrefixCache(capacity, ProportionalPolicy(weights, half_life), block_size=BLOCK)


def flood_round_robin(cache, tenants, rounds):
    for i in range(rounds):
        for n, tenant in enumerate(tenants):
            cache.access(tenant, prompt(100_000 + i * 10 + n, blocks=2))


def test_space_settles_in_proportion_to_weights_under_contention():
    cache = weighted_cache()
    flood_round_robin(cache, ["alice", "bob", "carol"], rounds=200)
    assert cache.free == 0
    for tenant, share in {"alice": 30, "bob": 20, "carol": 10}.items():
        assert cache.usage(tenant) == pytest.approx(share, abs=2)


def test_idle_share_is_divided_by_weight():
    cache = weighted_cache()
    flood_round_robin(cache, ["alice", "bob"], rounds=200)  # carol never shows up
    assert cache.usage("alice") == pytest.approx(36, abs=2)  # 3/5 of 60
    assert cache.usage("bob") == pytest.approx(24, abs=2)  # 2/5 of 60


def test_late_arrival_gets_its_share_back():
    cache = weighted_cache()
    flood_round_robin(cache, ["alice", "bob"], rounds=100)
    flood(cache, "carol", requests=20, blocks=2)
    assert cache.usage("carol") == pytest.approx(10, abs=2)
    assert cache.cross_evictions[("carol", "alice")] + cache.cross_evictions[("carol", "bob")] > 0


def test_account_within_its_share_never_loses_a_block_to_another(rng):
    cache = weighted_cache(capacity=30)
    share = {t: 30 * w / 6 for t, w in WEIGHTS.items()}
    violations = []

    def check(hold, payer, usage_before):
        if payer != hold.holder and usage_before <= share[hold.holder]:
            violations.append((hold.holder, payer, usage_before))

    cache.on_evict = check
    for tenant, tokens in random_workload(rng, 5000):
        cache.access(tenant, tokens)
    assert sum(cache.cross_evictions.values()) > 0
    assert violations == []


def test_noisy_neighbour_cannot_take_the_victims_share():
    cache = make_cache("proportional", capacity=40, tenants=["alice", "bob"])
    useful = prompt(1, blocks=8)
    cache.access("alice", useful)
    flood(cache, "bob", requests=50)
    assert cache.usage("bob") == 32  # alice's idle 12 blocks are put to use
    assert cache.access("alice", useful).hit_tokens == 8 * BLOCK
    assert cache.stats["alice"].evicted_by_others == 0


def test_zero_weight_account_uses_idle_space_and_is_evicted_first():
    cache = weighted_cache(capacity=20, weights={"alice": 1})
    cache.access("mallory", prompt(1, blocks=4))
    assert cache.access("mallory", prompt(1, blocks=4)).hit_blocks == 4
    flood(cache, "alice", requests=5)
    assert cache.usage("mallory") == 0


# ------------------------------------------------- Slurm-style decayed usage


def coverage_of_working_set(half_life) -> float:
    """Alice reuses a 24-block working set while bob floods; equal weights, 40 blocks."""
    cache = weighted_cache(half_life, capacity=40, weights={"alice": 1, "bob": 1})
    working_set = [prompt(seed, blocks=4) for seed in range(6)]
    hit = total = 0
    for step in range(600):
        result = cache.access("alice", working_set[step % 6], now=step)
        if step >= 300:
            hit += result.hit_tokens
            total += result.prompt_tokens
        for n in range(3):
            cache.access("bob", prompt(50_000 + step * 3 + n, blocks=4), now=step)
    return hit / total


def test_plain_proportional_caps_the_victim_at_its_share():
    # Alice's share is 20 blocks but she needs 24, so cycling through them misses.
    assert coverage_of_working_set(half_life=None) < 0.5


def test_decayed_usage_shrinks_the_heavy_writers_share():
    # Bob writes far more than his share, so his weight shrinks and alice fits.
    assert coverage_of_working_set(half_life=20) > 0.9


def test_weight_recovers_after_a_quiet_period():
    policy = ProportionalPolicy({"alice": 1, "bob": 1}, half_life=10)
    cache = PrefixCache(40, policy, block_size=BLOCK)
    for i in range(20):
        cache.access("bob", prompt(1000 + i, blocks=4), now=i)
        cache.access("alice", prompt(1, blocks=1), now=i)
    assert policy.effective_weight("bob") < 0.4
    for i in range(20):
        cache.access("alice", prompt(2000 + i, blocks=4), now=200 + i)
    assert policy.effective_weight("bob") > 0.95
    assert policy.effective_weight("alice") < 0.4


def test_all_tenants_keep_full_weight_before_any_writes():
    policy = ProportionalPolicy({t: 1 for t in TENANTS}, half_life=10)
    assert all(policy.effective_weight(t) == 1 for t in TENANTS)
