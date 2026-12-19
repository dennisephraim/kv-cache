"""Reuse isolation: who can hit whose entries."""

import pytest

from kvcache import block_hashes

from conftest import ALL, BLOCK, SCOPED, TENANTS, make_cache, prompt, random_workload


def test_global_shares_prefixes_across_tenants():
    cache = make_cache("global")
    p = prompt(1, blocks=5)
    assert cache.access("alice", p).hit_tokens == 0
    assert cache.access("bob", p).hit_tokens == 5 * BLOCK
    assert cache.used == 5  # stored once


@pytest.mark.parametrize("policy", SCOPED)
def test_scoped_policies_never_reuse_across_tenants(policy):
    cache = make_cache(policy)
    p = prompt(1, blocks=5)
    cache.access("alice", p)
    assert cache.access("bob", p).hit_tokens == 0  # bob cannot use alice's entry
    assert cache.access("alice", p).hit_tokens == 5 * BLOCK  # alice still can
    assert cache.access("bob", p).hit_tokens == 5 * BLOCK  # bob hits his own copy
    assert cache.used == 10  # the same prefix is stored once per tenant


@pytest.mark.parametrize("policy", SCOPED)
def test_scoped_hits_always_belong_to_the_requesting_tenant(policy, rng):
    cache = make_cache(policy)
    for tenant, tokens in random_workload(rng, 3000):
        assert all(set(block.holders) == {tenant} for block in cache.match(tenant, tokens))
        cache.access(tenant, tokens)


def test_tenant_names_cannot_alias_each_other_or_the_global_namespace():
    p = prompt(7, blocks=3)
    scopes = [None, "", "alice", "alic", "alice\x00", "global"]
    first_keys = [block_hashes(p, BLOCK, s)[0] for s in scopes]
    assert len(set(first_keys)) == len(scopes)


@pytest.mark.parametrize("policy", ALL)
def test_partial_prefix_match(policy):
    cache = make_cache(policy)
    shared = prompt(1, blocks=3)
    cache.access("alice", shared + prompt(2, blocks=2))
    result = cache.access("alice", shared + prompt(3, blocks=2))
    assert result.hit_blocks == 3
    assert result.inserted_blocks == 2
    assert result.miss_tokens == 2 * BLOCK


@pytest.mark.parametrize("policy", ALL)
def test_trailing_partial_block_is_not_cached(policy):
    cache = make_cache(policy)
    p = prompt(1, blocks=2, extra=BLOCK - 1)
    cache.access("alice", p)
    assert cache.used == 2
    result = cache.access("alice", p)
    assert result.hit_tokens == 2 * BLOCK
    assert result.miss_tokens == BLOCK - 1


@pytest.mark.parametrize("policy", ALL)
def test_a_prefix_must_match_from_the_first_token(policy):
    cache = make_cache(policy)
    p = prompt(1, blocks=4)
    cache.access("alice", p)
    # Same later blocks, different first block: nothing may be reused.
    assert cache.access("alice", prompt(9, blocks=1) + p[BLOCK:]).hit_tokens == 0


def test_stats_report_coverage():
    cache = make_cache("tenant_scoped")
    p = prompt(1, blocks=4)
    cache.access("alice", p)
    cache.access("alice", p)
    assert cache.stats["alice"].requests == 2
    assert cache.stats["alice"].coverage == pytest.approx(0.5)
    assert TENANTS[1] not in cache.owners()
