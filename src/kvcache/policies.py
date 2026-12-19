"""The four isolation policies under comparison.

Each policy answers two questions for the cache:

``scope(tenant)``
    The namespace the tenant's prompts hash into. ``None`` means the shared
    namespace (anyone can reuse). Returning the tenant's own name gives reuse
    isolation.

``choose(cache, tenant, protected)``
    Called when ``tenant`` needs room for one more block. Returns
    ``(allowed, victim)``:

    * ``(True, None)``   use a free block
    * ``(True, block)``  evict ``block``, then use the freed space
    * ``(False, None)``  the block may not be cached

    ``protected`` is the set of keys belonging to the request being served;
    those must not be chosen as victims.

Summary
-------
====================  ===============  ==========================================
policy                reuse            capacity
====================  ===============  ==========================================
GlobalPolicy          shared           one pool, least recently used goes first
TenantScopedPolicy    per tenant       one pool, least recently used goes first
FixedQuotaPolicy      per tenant       hard cap per tenant, unused space is wasted
BorrowingPolicy       per tenant       reserved share per tenant, idle space lent
====================  ===============  ==========================================
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

from .cache import Block, PrefixCache

Decision = tuple[bool, Optional[Block]]


def _oldest_among(cache: PrefixCache, owners: Iterable[str], protected) -> Optional[Block]:
    """Least recently used evictable block across ``owners``."""
    best: Optional[Block] = None
    for owner in owners:
        head = cache.oldest(owner, protected)
        if head is not None and (best is None or head.tick < best.tick):
            best = head
    return best


class GlobalPolicy:
    """Baseline: everything shared.

    Identical prefixes from different tenants are stored once and reused by
    all. Capacity is a single pool with least-recently-used eviction.
    """

    name = "global"

    def scope(self, tenant: str) -> Optional[str]:
        return None

    def validate(self, capacity: int) -> None:
        pass

    def choose(self, cache: PrefixCache, tenant: str, protected) -> Decision:
        if cache.free > 0:
            return True, None
        victim = _oldest_among(cache, cache.owners(), protected)
        return victim is not None, victim


class TenantScopedPolicy(GlobalPolicy):
    """Reuse isolation only.

    A tenant can only hit entries it created, but capacity is still one pool:
    any tenant can evict any other tenant's blocks.
    """

    name = "tenant_scoped"

    def scope(self, tenant: str) -> Optional[str]:
        return tenant


class FixedQuotaPolicy:
    """Reuse isolation plus a hard capacity cap per tenant.

    A tenant at its quota evicts only its own blocks. Space a tenant is not
    using stays empty: nobody else may use it. Tenants without a quota get
    nothing cached.
    """

    name = "fixed_quota"

    def __init__(self, quotas: Mapping[str, int]):
        if any(q < 0 for q in quotas.values()):
            raise ValueError("quotas must be non-negative")
        self.quotas = dict(quotas)

    @classmethod
    def equal(cls, tenants: Iterable[str], capacity: int) -> "FixedQuotaPolicy":
        tenants = list(tenants)
        return cls({t: capacity // len(tenants) for t in tenants})

    def scope(self, tenant: str) -> Optional[str]:
        return tenant

    def validate(self, capacity: int) -> None:
        if sum(self.quotas.values()) > capacity:
            raise ValueError("quotas add up to more than the cache capacity")

    def choose(self, cache: PrefixCache, tenant: str, protected) -> Decision:
        if cache.usage(tenant) < self.quotas.get(tenant, 0):
            return True, None  # free space is guaranteed: quotas fit in capacity
        victim = cache.oldest(tenant, protected)
        return victim is not None, victim


class BorrowingPolicy:
    """Reuse isolation plus a protected share per tenant, with borrowing.

    Every tenant has a reserved number of blocks. While the cache has free
    space, anyone may grow past its reservation (borrowing). When the cache is
    full:

    * a tenant still *under* its reservation reclaims space from tenants that
      are over theirs;
    * a tenant *at or over* its reservation competes for the borrowed space:
      the least recently used block among all over-reservation tenants and
      itself is evicted.

    Guarantee: a tenant holding no more than its reservation never loses a
    block to another tenant.
    """

    name = "borrowing"

    def __init__(self, reserved: Mapping[str, int]):
        if any(r < 0 for r in reserved.values()):
            raise ValueError("reservations must be non-negative")
        self.reserved = dict(reserved)

    @classmethod
    def equal(
        cls, tenants: Iterable[str], capacity: int, reserved_fraction: float = 1.0
    ) -> "BorrowingPolicy":
        """Split ``reserved_fraction`` of the capacity evenly; the rest is never reserved."""
        tenants = list(tenants)
        share = int(capacity * reserved_fraction) // len(tenants)
        return cls({t: share for t in tenants})

    def scope(self, tenant: str) -> Optional[str]:
        return tenant

    def validate(self, capacity: int) -> None:
        if sum(self.reserved.values()) > capacity:
            raise ValueError("reservations add up to more than the cache capacity")

    def choose(self, cache: PrefixCache, tenant: str, protected) -> Decision:
        if cache.free > 0:
            return True, None
        candidates = [
            owner
            for owner in cache.owners()
            if owner != tenant and cache.usage(owner) > self.reserved.get(owner, 0)
        ]
        if cache.usage(tenant) >= self.reserved.get(tenant, 0):
            candidates.append(tenant)
        victim = _oldest_among(cache, candidates, protected)
        return victim is not None, victim


POLICY_NAMES = ("global", "tenant_scoped", "fixed_quota", "borrowing")


def make_policy(name: str, tenants: Iterable[str], capacity: int, reserved_fraction: float = 1.0):
    """Build a policy by name with capacity split evenly between ``tenants``."""
    if name == "global":
        return GlobalPolicy()
    if name == "tenant_scoped":
        return TenantScopedPolicy()
    if name == "fixed_quota":
        return FixedQuotaPolicy.equal(tenants, capacity)
    if name == "borrowing":
        return BorrowingPolicy.equal(tenants, capacity, reserved_fraction)
    raise ValueError(f"unknown policy {name!r}; expected one of {POLICY_NAMES}")
