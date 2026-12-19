"""The isolation policies under comparison.

Each policy answers two questions for the cache:

``scope(tenant)``
    The namespace the tenant's prompts hash into. ``None`` means the shared
    namespace (anyone can reuse). Returning the tenant's own name gives reuse
    isolation.

``choose(cache, account)``
    Called when ``account`` needs room for one more block. Returns
    ``(allowed, victim)``:

    * ``(True, None)``   go ahead, there is free space
    * ``(True, hold)``   evict this hold, then ask again
    * ``(False, None)``  the block may not be cached

    The cache keeps asking until it gets the first or the last answer. Asking
    again matters when blocks are split between accounts: evicting one
    account's hold on a split block lowers that account's charge but frees no
    space.

Summary
-------
=====================  ============  ===========================================
policy                 reuse         capacity
=====================  ============  ===========================================
GlobalPolicy           shared        one pool, least recently used goes first
TenantScopedPolicy     per tenant    one pool, least recently used goes first
FixedQuotaPolicy       per tenant    hard cap per tenant, unused space is wasted
BorrowingPolicy        per tenant    reserved share per tenant; idle space goes
                                     to whoever used it most recently
ProportionalPolicy     per tenant    weighted share per tenant; idle space is
                                     divided by weight
  with ``half_life``                 as above, but a tenant's weight shrinks
                                     with its recent cache writes (Slurm-style
                                     fair-share)
=====================  ============  ===========================================
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

from .cache import PUBLIC_ACCOUNT, Hold, PrefixCache

Decision = tuple[bool, Optional[Hold]]

# Usage can be fractional when blocks are split between accounts.
EPS = 1e-9


def _oldest_among(cache: PrefixCache, accounts: Iterable[str]) -> Optional[Hold]:
    """Least recently used evictable hold across ``accounts``."""
    best: Optional[Hold] = None
    for account in accounts:
        head = cache.oldest(account)
        if head is not None and (best is None or head.tick < best.tick):
            best = head
    return best


def _even_split(tenants: Iterable[str], capacity: int, public_pool: int) -> dict[str, int]:
    tenants = list(tenants)
    if public_pool < 0 or public_pool > capacity:
        raise ValueError("public_pool must be between 0 and the capacity")
    shares = {t: (capacity - public_pool) // len(tenants) for t in tenants}
    if public_pool:
        shares[PUBLIC_ACCOUNT] = public_pool
    return shares


class Policy:
    name = "policy"

    def scope(self, tenant: str) -> Optional[str]:
        return tenant

    def validate(self, capacity: int) -> None:
        pass

    def choose(self, cache: PrefixCache, account: str) -> Decision:
        raise NotImplementedError

    def observe(self, cache: PrefixCache, tenant: str, inserted_blocks: int) -> None:
        """Called after every request; policies that track history override it."""


class GlobalPolicy(Policy):
    """Baseline: everything shared.

    Identical prefixes from different tenants are stored once and reused by
    all. Capacity is a single pool with least-recently-used eviction.
    """

    name = "global"

    def scope(self, tenant: str) -> Optional[str]:
        return None

    def choose(self, cache: PrefixCache, account: str) -> Decision:
        if cache.free > 0:
            return True, None
        victim = _oldest_among(cache, cache.owners())
        return victim is not None, victim


class TenantScopedPolicy(GlobalPolicy):
    """Reuse isolation only.

    A tenant can only hit entries it created, but capacity is still one pool:
    any tenant can evict any other tenant's blocks.
    """

    name = "tenant_scoped"

    def scope(self, tenant: str) -> Optional[str]:
        return tenant


class FixedQuotaPolicy(Policy):
    """Reuse isolation plus a hard capacity cap per account.

    An account at its quota evicts only its own blocks. Space an account is
    not using stays empty: nobody else may use it. Accounts without a quota
    get nothing cached.
    """

    name = "fixed_quota"

    def __init__(self, quotas: Mapping[str, float]):
        if any(q < 0 for q in quotas.values()):
            raise ValueError("quotas must be non-negative")
        self.quotas = dict(quotas)

    @classmethod
    def equal(cls, tenants: Iterable[str], capacity: int, public_pool: int = 0) -> "FixedQuotaPolicy":
        return cls(_even_split(tenants, capacity, public_pool))

    def validate(self, capacity: int) -> None:
        if sum(self.quotas.values()) > capacity + EPS:
            raise ValueError("quotas add up to more than the cache capacity")

    def choose(self, cache: PrefixCache, account: str) -> Decision:
        if cache.usage(account) + 1 > self.quotas.get(account, 0) + EPS:
            victim = cache.oldest(account)
            return victim is not None, victim
        if cache.free > 0:
            return True, None
        # Within quota but the cache is full. This only happens with split
        # charging: another account's charge grew past its quota when a
        # co-holder let go of a block. That account gives the space back.
        over = [
            other
            for other in cache.owners()
            if other != account and cache.usage(other) > self.quotas.get(other, 0) + EPS
        ]
        victim = _oldest_among(cache, over)
        return victim is not None, victim


class BorrowingPolicy(Policy):
    """Reuse isolation plus a protected share per account, with borrowing.

    Every account has a reserved number of blocks. While the cache has free
    space, anyone may grow past its reservation (borrowing). When the cache is
    full:

    * an account that would still be within its reservation after the insert
      reclaims space from accounts that are over theirs;
    * otherwise it competes for the borrowed space: the least recently used
      block among all over-reservation accounts and itself is evicted.

    Guarantee: an account holding no more than its reservation never loses a
    block to another account.
    """

    name = "borrowing"

    def __init__(self, reserved: Mapping[str, float]):
        if any(r < 0 for r in reserved.values()):
            raise ValueError("reservations must be non-negative")
        self.reserved = dict(reserved)

    @classmethod
    def equal(
        cls,
        tenants: Iterable[str],
        capacity: int,
        reserved_fraction: float = 1.0,
        public_pool: int = 0,
    ) -> "BorrowingPolicy":
        """Reserve ``reserved_fraction`` of each tenant's even share; the rest is open to all."""
        if not 0 <= reserved_fraction <= 1:
            raise ValueError("reserved_fraction must be between 0 and 1")
        shares = _even_split(tenants, capacity, public_pool)
        return cls(
            {a: s if a == PUBLIC_ACCOUNT else int(s * reserved_fraction) for a, s in shares.items()}
        )

    def validate(self, capacity: int) -> None:
        if sum(self.reserved.values()) > capacity + EPS:
            raise ValueError("reservations add up to more than the cache capacity")

    def choose(self, cache: PrefixCache, account: str) -> Decision:
        if cache.free > 0:
            return True, None
        candidates = [
            other
            for other in cache.owners()
            if other != account and cache.usage(other) > self.reserved.get(other, 0) + EPS
        ]
        if cache.usage(account) + 1 > self.reserved.get(account, 0) + EPS:
            candidates.append(account)
        victim = _oldest_among(cache, candidates)
        return victim is not None, victim


class ProportionalPolicy(Policy):
    """Reuse isolation plus weighted proportional sharing of capacity.

    Every account has a weight. When the cache is full, the account holding
    the most space per unit of weight gives up its least recently used block
    (the requester is counted as if it already held the block it wants). Under
    contention, space therefore settles in proportion to the weights; space an
    account does not want is divided among the others by weight.

    Guarantee: an account holding no more than ``weight / total weight`` of the
    capacity never loses a block to another account.

    With ``half_life`` set, weights are adjusted the way Slurm's fair-share
    priority works. Each account's cache writes are tracked with exponential
    decay, and its weight is multiplied by ``2 ** -(U / S)``, where ``U`` is
    its fraction of all recent writes and ``S`` its fraction of the total
    weight. An account that has recently written much more than its share
    holds less space; one that has been quiet keeps its full weight. In this
    mode the guarantee above is relative to the adjusted weights.
    """

    name = "proportional"

    def __init__(self, weights: Mapping[str, float], half_life: Optional[float] = None):
        if any(w < 0 for w in weights.values()):
            raise ValueError("weights must be non-negative")
        if half_life is not None and half_life <= 0:
            raise ValueError("half_life must be positive")
        self.weights = dict(weights)
        self.half_life = half_life
        self._total_weight = sum(self.weights.values())
        self._writes: dict[str, float] = {}  # tenant -> decayed blocks written
        self._writes_at = 0.0  # clock value the decayed counters refer to

    @classmethod
    def equal(
        cls,
        tenants: Iterable[str],
        capacity: int,
        half_life: Optional[float] = None,
        public_pool: int = 0,
    ) -> "ProportionalPolicy":
        return cls(_even_split(tenants, capacity, public_pool), half_life)

    def observe(self, cache: PrefixCache, tenant: str, inserted_blocks: int) -> None:
        if self.half_life is None:
            return
        elapsed = cache.clock - self._writes_at
        if elapsed > 0:
            decay = 0.5 ** (elapsed / self.half_life)
            for name in self._writes:
                self._writes[name] *= decay
            self._writes_at = cache.clock
        if inserted_blocks:
            self._writes[tenant] = self._writes.get(tenant, 0.0) + inserted_blocks

    def effective_weight(self, account: str) -> float:
        weight = self.weights.get(account, 0)
        if self.half_life is None or weight <= 0:
            return weight
        total_writes = sum(self._writes.values())
        if total_writes <= 0:
            return weight
        usage_fraction = self._writes.get(account, 0.0) / total_writes
        share_fraction = weight / self._total_weight
        return weight * 2.0 ** -(usage_fraction / share_fraction)

    def choose(self, cache: PrefixCache, account: str) -> Decision:
        if cache.free > 0:
            return True, None

        def load(name: str) -> float:
            held = cache.usage(name) + (1 if name == account else 0)
            weight = self.effective_weight(name)
            return held / weight if weight > 0 else float("inf")

        # Ties are broken by name so that runs are reproducible.
        ranked = sorted({account, *cache.owners()}, key=lambda name: (-load(name), name))
        for name in ranked:
            victim = cache.oldest(name)
            if victim is not None:
                return True, victim
            if name == account:
                return False, None  # most over its share, with nothing left to give up
        return False, None


POLICY_NAMES = ("global", "tenant_scoped", "fixed_quota", "borrowing", "proportional", "fair_share")


def make_policy(
    name: str,
    tenants: Iterable[str],
    capacity: int,
    *,
    reserved_fraction: float = 1.0,
    half_life: float = 60.0,
    public_pool: int = 0,
) -> Policy:
    """Build a policy by name with capacity split evenly between ``tenants``.

    ``public_pool`` sets aside that many blocks for the public account; use it
    together with the ``shared_pool`` sharing rule.
    ``fair_share`` is the proportional policy with decayed-usage weights.
    """
    if name == "global":
        return GlobalPolicy()
    if name == "tenant_scoped":
        return TenantScopedPolicy()
    if name == "fixed_quota":
        return FixedQuotaPolicy.equal(tenants, capacity, public_pool)
    if name == "borrowing":
        return BorrowingPolicy.equal(tenants, capacity, reserved_fraction, public_pool)
    if name == "proportional":
        return ProportionalPolicy.equal(tenants, capacity, None, public_pool)
    if name == "fair_share":
        policy = ProportionalPolicy.equal(tenants, capacity, half_life, public_pool)
        policy.name = "fair_share"
        return policy
    raise ValueError(f"unknown policy {name!r}; expected one of {POLICY_NAMES}")
