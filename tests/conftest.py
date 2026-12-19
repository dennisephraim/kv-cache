import random

import pytest

from kvcache import PrefixCache, make_policy

BLOCK = 4  # small blocks keep the tests readable
TENANTS = ["alice", "bob", "carol"]
SCOPED = ["tenant_scoped", "fixed_quota", "borrowing", "proportional", "fair_share"]
ALL = ["global", *SCOPED]


def prompt(seed: int, blocks: int, extra: int = 0) -> list[int]:
    """A deterministic prompt of ``blocks`` full blocks plus ``extra`` loose tokens."""
    rng = random.Random(seed)
    return [rng.randrange(50_000) for _ in range(blocks * BLOCK + extra)]


def make_cache(
    policy_name: str, capacity: int = 60, tenants=TENANTS, sharing: str = "first_inserter", **kw
) -> PrefixCache:
    policy = make_policy(policy_name, tenants, capacity, **kw)
    return PrefixCache(capacity, policy, block_size=BLOCK, sharing=sharing)


def flood(cache, tenant, requests, blocks=4, start=1000):
    """Send ``requests`` prompts that have never been seen before."""
    for i in range(requests):
        cache.access(tenant, prompt(start + i, blocks))


def random_workload(rng: random.Random, n: int, tenants=TENANTS, pool: int = 12):
    """Requests mixing a small pool of shared prompt seeds with fresh ones."""
    for i in range(n):
        tenant = rng.choice(tenants)
        seed = rng.randrange(pool) if rng.random() < 0.6 else 10_000 + i
        yield tenant, prompt(seed, rng.randint(1, 8), rng.randrange(BLOCK))


@pytest.fixture
def rng():
    return random.Random(1234)
