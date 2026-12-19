"""Capacity isolation: who can evict whose entries."""

import pytest

from kvcache import BorrowingPolicy, FixedQuotaPolicy, PrefixCache

from conftest import ALL, BLOCK, TENANTS, make_cache, prompt, random_workload


def flood(cache, tenant, requests, blocks=4, start=1000):
    """Send ``requests`` prompts that have never been seen before."""
    for i in range(requests):
        cache.access(tenant, prompt(start + i, blocks))


# ------------------------------------------------------------ all policies


@pytest.mark.parametrize("policy", ALL)
def test_capacity_is_never_exceeded(policy, rng):
    cache = make_cache(policy, capacity=30)
    for tenant, tokens in random_workload(rng, 3000):
        cache.access(tenant, tokens)
        assert cache.used <= cache.capacity
        assert sum(cache.usage(t) for t in TENANTS) == cache.used


@pytest.mark.parametrize("policy", ALL)
def test_no_block_is_left_without_its_parent(policy, rng):
    """A block is only reachable through its parent, so orphans would waste space."""
    cache = make_cache(policy, capacity=30)
    for step, (tenant, tokens) in enumerate(random_workload(rng, 3000)):
        cache.access(tenant, tokens)
        if step % 50 == 0:
            keys = {b.key for b in cache.blocks()}
            assert all(b.parent is None or b.parent in keys for b in cache.blocks())


@pytest.mark.parametrize("policy", ALL)
def test_a_request_never_evicts_its_own_prefix(policy):
    cache = make_cache(policy, capacity=6, tenants=["alice"])
    cache.access("alice", prompt(1, blocks=4))
    result = cache.access("alice", prompt(1, blocks=4) + prompt(2, blocks=5))
    assert result.hit_blocks == 4
    assert result.inserted_blocks == 2  # only two more fit
    assert result.rejected_blocks == 3
    assert cache.access("alice", prompt(1, blocks=4)).hit_blocks == 4


# ----------------------------------------------- shared pool: interference


def test_shared_pool_evicts_least_recently_used_first():
    cache = make_cache("global", capacity=12)
    a, b, c = (prompt(s, blocks=4) for s in (1, 2, 3))
    for p in (a, b, c):
        cache.access("alice", p)
    cache.access("alice", a)  # a is now the most recent, b the oldest
    cache.access("alice", prompt(4, blocks=4))
    assert cache.access("alice", b).hit_blocks == 0
    assert len(cache.match("alice", a)) == 4


@pytest.mark.parametrize("policy", ["global", "tenant_scoped"])
def test_noisy_neighbour_evicts_victim_in_a_shared_pool(policy):
    cache = make_cache(policy, capacity=40, tenants=["alice", "bob"])
    useful = prompt(1, blocks=8)
    cache.access("alice", useful)
    flood(cache, "bob", requests=20)
    assert cache.access("alice", useful).hit_tokens == 0
    assert cache.stats["alice"].evicted_by_others == 8
    assert cache.cross_evictions[("bob", "alice")] == 8


# ------------------------------------------------------------ fixed quotas


def test_fixed_quota_protects_victim_from_noisy_neighbour():
    cache = make_cache("fixed_quota", capacity=40, tenants=["alice", "bob"])
    useful = prompt(1, blocks=8)
    cache.access("alice", useful)
    flood(cache, "bob", requests=50)
    assert cache.access("alice", useful).hit_tokens == 8 * BLOCK
    assert cache.stats["alice"].evicted_by_others == 0
    assert not cache.cross_evictions


def test_fixed_quota_is_a_hard_cap_even_when_the_cache_is_idle(rng):
    cache = make_cache("fixed_quota", capacity=40, tenants=["alice", "bob"])
    flood(cache, "bob", requests=50)
    assert cache.usage("bob") == 20
    assert cache.free == 20  # alice's unused share is wasted
    for tenant, tokens in random_workload(rng, 2000, tenants=["alice", "bob"]):
        cache.access(tenant, tokens)
        assert cache.usage("alice") <= 20 and cache.usage("bob") <= 20


def test_fixed_quota_caches_only_what_fits():
    cache = PrefixCache(40, FixedQuotaPolicy({"alice": 3}), block_size=BLOCK)
    result = cache.access("alice", prompt(1, blocks=5))
    assert (result.inserted_blocks, result.rejected_blocks) == (3, 2)
    assert cache.access("alice", prompt(1, blocks=5)).hit_blocks == 3


def test_tenant_without_quota_gets_nothing_cached():
    cache = PrefixCache(40, FixedQuotaPolicy({"alice": 20}), block_size=BLOCK)
    cache.access("mallory", prompt(1, blocks=4))
    assert cache.usage("mallory") == 0
    assert cache.access("mallory", prompt(1, blocks=4)).hit_tokens == 0


# --------------------------------------------------- protected + borrowing


def test_borrowing_lets_a_tenant_use_idle_capacity():
    cache = make_cache("borrowing", capacity=40, tenants=["alice", "bob"])
    flood(cache, "bob", requests=50)
    assert cache.usage("bob") == 40  # twice bob's reservation
    assert cache.free == 0


def test_borrowed_capacity_is_reclaimed_when_the_owner_needs_it():
    cache = make_cache("borrowing", capacity=40, tenants=["alice", "bob"])
    flood(cache, "bob", requests=50)
    for seed in range(1, 6):
        cache.access("alice", prompt(seed, blocks=4))
    assert cache.usage("alice") == 20
    assert cache.usage("bob") == 20
    assert cache.cross_evictions[("alice", "bob")] == 20


def test_borrowing_protects_victim_from_noisy_neighbour():
    cache = make_cache("borrowing", capacity=40, tenants=["alice", "bob"])
    useful = prompt(1, blocks=8)
    cache.access("alice", useful)
    flood(cache, "bob", requests=50)
    assert cache.usage("bob") == 32  # bob borrowed alice's idle 12 blocks
    assert cache.access("alice", useful).hit_tokens == 8 * BLOCK
    assert cache.stats["alice"].evicted_by_others == 0


def test_blocks_beyond_the_reservation_are_not_protected():
    cache = make_cache("borrowing", capacity=40, tenants=["alice", "bob"])
    for seed in range(1, 8):  # 28 blocks: 8 more than alice's reservation
        cache.access("alice", prompt(seed, blocks=4))
    flood(cache, "bob", requests=50)
    assert cache.usage("alice") == 20  # pushed back to the reservation, no further
    assert cache.stats["alice"].evicted_by_others == 8


def test_no_tenant_is_pushed_below_its_reservation(rng):
    reserved = {"alice": 10, "bob": 6, "carol": 4}  # 10 blocks unreserved
    cache = PrefixCache(30, BorrowingPolicy(reserved), block_size=BLOCK)
    violations = []

    def check(block, evictor, held_before):
        if evictor != block.owner and held_before <= reserved[block.owner]:
            violations.append((block.owner, evictor, held_before))

    cache.on_evict = check
    for tenant, tokens in random_workload(rng, 5000):
        cache.access(tenant, tokens)
    assert sum(cache.cross_evictions.values()) > 0  # the test did exercise reclaiming
    assert violations == []


def test_tenant_without_reservation_can_borrow_but_is_evicted_first():
    cache = PrefixCache(20, BorrowingPolicy({"alice": 20}), block_size=BLOCK)
    cache.access("mallory", prompt(1, blocks=4))
    assert cache.access("mallory", prompt(1, blocks=4)).hit_blocks == 4
    flood(cache, "alice", requests=5)
    assert cache.usage("mallory") == 0


# -------------------------------------------------------------- validation


@pytest.mark.parametrize("policy_cls", [FixedQuotaPolicy, BorrowingPolicy])
def test_shares_must_fit_in_capacity(policy_cls):
    with pytest.raises(ValueError):
        PrefixCache(10, policy_cls({"alice": 6, "bob": 5}), block_size=BLOCK)
