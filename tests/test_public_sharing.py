"""Registered public prefixes and the three ways of charging for them."""

import random

import pytest

from kvcache import PUBLIC_ACCOUNT, SHARING_RULES

from conftest import ALL, BLOCK, SCOPED, TENANTS, flood, make_cache, prompt

PUBLIC = prompt(500, blocks=3)


def public_cache(policy, sharing="first_inserter", capacity=60, tenants=TENANTS, **kw):
    if sharing == "shared_pool":
        kw.setdefault("public_pool", 6)
    cache = make_cache(policy, capacity=capacity, tenants=tenants, sharing=sharing, **kw)
    assert cache.register_public(PUBLIC) == 3
    return cache


def total_usage(cache):
    return sum(cache.usage(a) for a in [*TENANTS, PUBLIC_ACCOUNT])


# ----------------------------------------------------------- what is shared


@pytest.mark.parametrize("policy", SCOPED)
@pytest.mark.parametrize("sharing", SHARING_RULES)
def test_public_prefix_is_stored_once_and_reused_by_all(policy, sharing):
    cache = public_cache(policy, sharing)
    cache.access("alice", PUBLIC + prompt(1, blocks=2))
    result = cache.access("bob", PUBLIC + prompt(2, blocks=2))
    assert result.hit_blocks == 3
    assert cache.used == 3 + 2 + 2


@pytest.mark.parametrize("policy", SCOPED)
@pytest.mark.parametrize("sharing", SHARING_RULES)
def test_what_follows_a_public_prefix_stays_private(policy, sharing):
    cache = public_cache(policy, sharing)
    same_suffix = prompt(1, blocks=2)
    cache.access("alice", PUBLIC + same_suffix)
    result = cache.access("bob", PUBLIC + same_suffix)
    assert result.hit_blocks == 3  # the public part only
    assert result.inserted_blocks == 2  # bob's own copy of the suffix
    assert cache.access("alice", PUBLIC + same_suffix).hit_blocks == 5


@pytest.mark.parametrize("policy", SCOPED)
def test_unregistered_prefix_is_not_shared(policy):
    cache = public_cache(policy)
    other = prompt(501, blocks=3)
    cache.access("alice", other)
    assert cache.access("bob", other).hit_blocks == 0


@pytest.mark.parametrize("policy", SCOPED)
def test_public_prefix_only_counts_at_the_start_of_a_prompt(policy):
    cache = public_cache(policy)
    cache.access("alice", prompt(1, blocks=1) + PUBLIC)
    assert cache.access("bob", prompt(1, blocks=1) + PUBLIC).hit_blocks == 0


@pytest.mark.parametrize("policy", SCOPED)
def test_leading_part_of_a_public_prefix_is_shared(policy):
    cache = public_cache(policy)
    cache.access("alice", PUBLIC)
    result = cache.access("bob", PUBLIC[: 2 * BLOCK] + prompt(9, blocks=2))
    assert result.hit_blocks == 2


def test_global_policy_shares_everything_with_or_without_registration():
    cache = public_cache("global")
    p = prompt(1, blocks=4)
    cache.access("alice", p)
    assert cache.access("bob", p).hit_blocks == 4


# -------------------------------------------------------------- who pays


def test_first_inserter_pays_for_the_whole_public_prefix():
    cache = public_cache("fixed_quota", "first_inserter")
    cache.access("alice", PUBLIC + prompt(1, blocks=2))
    cache.access("bob", PUBLIC + prompt(2, blocks=2))
    assert cache.usage("alice") == 3 + 2
    assert cache.usage("bob") == 2  # bob rides for free


def test_split_charges_every_user_an_equal_part():
    cache = public_cache("fixed_quota", "split")
    cache.access("alice", PUBLIC + prompt(1, blocks=2))
    assert cache.usage("alice") == 3 + 2
    cache.access("bob", PUBLIC + prompt(2, blocks=2))
    assert cache.usage("alice") == pytest.approx(1.5 + 2)
    assert cache.usage("bob") == pytest.approx(1.5 + 2)
    cache.access("carol", PUBLIC)
    assert cache.usage("carol") == pytest.approx(1.0)
    assert total_usage(cache) == pytest.approx(cache.used)


def test_shared_pool_charges_nobody():
    cache = public_cache("fixed_quota", "shared_pool")
    cache.access("alice", PUBLIC + prompt(1, blocks=2))
    cache.access("bob", PUBLIC + prompt(2, blocks=2))
    assert cache.usage(PUBLIC_ACCOUNT) == 3
    assert cache.usage("alice") == 2
    assert cache.usage("bob") == 2


# ------------------------------------------------- what happens on eviction


def churn_out(cache, tenant):
    """Make ``tenant`` fill its whole quota with prompts that skip the public prefix."""
    flood(cache, tenant, requests=4, blocks=4)


def test_first_inserter_everyone_loses_the_prefix_when_the_payer_evicts_it():
    cache = public_cache("fixed_quota", "first_inserter", capacity=16, tenants=["alice", "bob"])
    cache.access("alice", PUBLIC + prompt(1, blocks=2))
    cache.access("bob", PUBLIC + prompt(2, blocks=2))
    churn_out(cache, "alice")
    result = cache.access("bob", PUBLIC + prompt(2, blocks=2))
    assert result.hit_tokens == 0  # bob's private blocks are unreachable without the prefix
    assert result.inserted_blocks == 3  # bob re-creates it and is now the payer
    assert cache.usage("bob") == 5
    assert cache.access("bob", PUBLIC + prompt(2, blocks=2)).hit_blocks == 5


def test_split_the_prefix_survives_while_anyone_still_uses_it():
    cache = public_cache("fixed_quota", "split", capacity=16, tenants=["alice", "bob"])
    cache.access("alice", PUBLIC + prompt(1, blocks=2))
    cache.access("bob", PUBLIC + prompt(2, blocks=2))
    churn_out(cache, "alice")
    assert cache.usage("bob") == 3 + 2  # bob now carries the full cost
    assert cache.access("bob", PUBLIC + prompt(2, blocks=2)).hit_blocks == 5


def test_split_the_prefix_is_freed_when_the_last_user_lets_go():
    cache = public_cache("fixed_quota", "split", capacity=16, tenants=["alice", "bob"])
    cache.access("alice", PUBLIC)
    cache.access("bob", PUBLIC)
    churn_out(cache, "alice")
    churn_out(cache, "bob")
    assert cache.match("alice", PUBLIC) == []


@pytest.mark.parametrize("policy", ["fixed_quota", "borrowing", "proportional"])
def test_shared_pool_tenants_cannot_evict_the_public_prefix(policy):
    cache = public_cache(policy, "shared_pool")
    cache.access("alice", PUBLIC)
    for tenant in TENANTS:
        flood(cache, tenant, requests=30)
    assert cache.access("carol", PUBLIC).hit_blocks == 3
    assert cache.stats[PUBLIC_ACCOUNT].evicted_blocks == 0


def test_split_pushes_a_co_holder_over_quota_and_it_pays_the_space_back():
    # 8 blocks each. Both hold 6 private blocks plus half of a 4-block public prefix.
    cache = make_cache("fixed_quota", capacity=16, tenants=["alice", "bob"], sharing="split")
    public = prompt(600, blocks=4)
    cache.register_public(public)
    cache.access("alice", public)
    cache.access("bob", public)
    for tenant, seed in (("alice", 1), ("bob", 2)):
        for i in range(3):
            cache.access(tenant, prompt(seed * 10 + i, blocks=2))
    assert cache.usage("alice") == cache.usage("bob") == pytest.approx(8)
    assert cache.free == 0
    # Alice stops using the public prefix. Her new prompts evict her hold on it,
    # which moves the whole cost of the prefix onto bob: 6 + 4 = 10 > 8.
    for i in range(4):
        cache.access("alice", prompt(70 + i, blocks=2))
    assert cache.usage("alice") == 8
    assert cache.usage("bob") == 8  # bob was made to give the excess back
    assert cache.stats["bob"].evicted_by_others == 2
    assert cache.used == cache.capacity


# ------------------------------------------------------ randomised checks


def mixed_workload(rng, n):
    for i in range(n):
        tenant = rng.choice(TENANTS)
        seed = rng.randrange(10) if rng.random() < 0.6 else 10_000 + i
        head = PUBLIC[: rng.randint(1, 3) * BLOCK] if rng.random() < 0.5 else []
        yield tenant, head + prompt(seed, rng.randint(1, 6), rng.randrange(BLOCK))


@pytest.mark.parametrize("policy", ALL)
@pytest.mark.parametrize("sharing", SHARING_RULES)
def test_capacity_and_charges_always_add_up(policy, sharing):
    cache = public_cache(policy, sharing, capacity=30)
    for tenant, tokens in mixed_workload(random.Random(7), 3000):
        cache.access(tenant, tokens)
        assert cache.used <= cache.capacity
        assert total_usage(cache) == pytest.approx(cache.used)


@pytest.mark.parametrize("policy", SCOPED)
@pytest.mark.parametrize("sharing", SHARING_RULES)
def test_only_registered_blocks_are_ever_reused_across_tenants(policy, sharing):
    cache = public_cache(policy, sharing, capacity=30)
    for tenant, tokens in mixed_workload(random.Random(8), 3000):
        for block in cache.match(tenant, tokens):
            assert block.shared or set(block.holders) == {tenant}
        cache.access(tenant, tokens)
    shared = [b for b in cache.blocks() if b.shared]
    assert len(shared) <= 3  # never more than the registered prefix


@pytest.mark.parametrize("policy", ["fixed_quota"])
@pytest.mark.parametrize("sharing", ["first_inserter", "shared_pool"])
def test_quota_is_never_exceeded_without_split_charging(policy, sharing):
    cache = public_cache(policy, sharing, capacity=30)
    quotas = cache.policy.quotas
    for tenant, tokens in mixed_workload(random.Random(9), 3000):
        cache.access(tenant, tokens)
        for account, quota in quotas.items():
            assert cache.usage(account) <= quota


def test_split_quota_holds_after_every_insert():
    cache = public_cache("fixed_quota", "split", capacity=30)
    for tenant, tokens in mixed_workload(random.Random(10), 3000):
        if cache.access(tenant, tokens).inserted_blocks:
            assert cache.usage(tenant) <= cache.policy.quotas[tenant] + 1e-9


@pytest.mark.parametrize("policy", SCOPED)
@pytest.mark.parametrize("sharing", ["split", "shared_pool"])
def test_no_block_is_left_without_its_parent(policy, sharing):
    cache = public_cache(policy, sharing, capacity=30)
    for step, (tenant, tokens) in enumerate(mixed_workload(random.Random(11), 3000)):
        cache.access(tenant, tokens)
        if step % 50 == 0:
            keys = {b.key for b in cache.blocks()}
            assert all(b.parent is None or b.parent in keys for b in cache.blocks())
