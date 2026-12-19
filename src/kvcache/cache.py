"""The prefix cache.

The cache stores *blocks*. A block stands for the key/value vectors of
``block_size`` consecutive prompt tokens. Capacity is counted in blocks.

Two questions are delegated to a policy object (see ``policies.py``):

* scope:  which namespace does this tenant's prompt hash into?  (reuse isolation)
* choose: when this tenant needs one more block, may it have one, and whose
          block is evicted to make room?                        (capacity isolation)

Who pays for a block
--------------------
Every block is *held* by one or more accounts, and its one block of space is
charged to its holders in equal parts. A private block is always held by the
tenant that created it. For a block that several tenants may reuse (a
registered public prefix, or any block under the global policy) the
``sharing`` rule decides who holds it:

``first_inserter``  the tenant whose request created the block pays for all of
                    it. Others reuse it for free, and lose it when the payer
                    evicts it.
``split``           every tenant that uses the block holds a share, so k users
                    pay 1/k each. The block disappears when the last holder
                    lets go.
``shared_pool``     the block is charged to a separate account
                    (``PUBLIC_ACCOUNT``) with its own slice of the capacity.

Each account has its own recency list of the blocks it holds. Eviction removes
one account's hold on one block; the block itself is freed when nobody holds
it any more.

``tenant`` must come from a trusted source (the server maps an API key to a
tenant). The cache never reads a tenant label out of the prompt.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .hashing import chain_keys

PUBLIC_ACCOUNT = "__public__"
SHARING_RULES = ("first_inserter", "split", "shared_pool")


class Block:
    __slots__ = ("key", "parent", "shared", "holders", "payload")

    def __init__(self, key: bytes, parent: Optional[bytes], shared: bool, payload: Any = None):
        self.key = key
        self.parent = parent  # key of the previous block in the prefix, None for the first
        self.shared = shared  # True if tenants other than the creator may reuse it
        self.holders: dict[str, "Hold"] = {}  # account -> that account's hold
        self.payload = payload  # real KV tensors in the model server, None in simulation


class Hold:
    """One account's claim on one block, with that account's last use of it."""

    __slots__ = ("block", "holder", "tick")

    def __init__(self, block: Block, holder: str, tick: int):
        self.block = block
        self.holder = holder
        self.tick = tick  # logical time of last use; larger is more recent


@dataclass
class TenantStats:
    requests: int = 0
    prompt_tokens: int = 0
    hit_tokens: int = 0  # prompt tokens served from the cache
    inserted_blocks: int = 0
    rejected_blocks: int = 0  # full blocks the policy refused to cache
    evicted_blocks: int = 0  # holds this account lost
    evicted_by_others: int = 0  # ...of which were taken to make room for another account
    peak_usage: float = 0.0

    @property
    def coverage(self) -> float:
        """Fraction of prompt tokens that did not need recomputing."""
        return self.hit_tokens / self.prompt_tokens if self.prompt_tokens else 0.0


@dataclass
class AccessResult:
    tenant: str
    prompt_tokens: int
    hit_blocks: int
    hit_tokens: int
    inserted_blocks: int = 0
    rejected_blocks: int = 0
    evictions: Counter = field(default_factory=Counter)  # victim account -> holds evicted

    @property
    def miss_tokens(self) -> int:
        """Tokens the model must still compute for this prompt."""
        return self.prompt_tokens - self.hit_tokens


# Called on every eviction: (hold being removed, account that needed the room,
# the victim account's usage just before the eviction).
EvictionListener = Callable[[Hold, str, float], None]


class PrefixCache:
    def __init__(
        self,
        capacity_blocks: int,
        policy,
        block_size: int = 16,
        sharing: str = "first_inserter",
    ):
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if sharing not in SHARING_RULES:
            raise ValueError(f"unknown sharing rule {sharing!r}; expected one of {SHARING_RULES}")
        policy.validate(capacity_blocks)
        self.capacity = capacity_blocks
        self.block_size = block_size
        self.policy = policy
        self.sharing = sharing
        self.clock = 0.0  # time of the current request; used by time-decayed policies

        self._blocks: dict[bytes, Block] = {}
        # One recency list per account, least recently used first.
        self._lru: dict[str, OrderedDict[bytes, Hold]] = defaultdict(OrderedDict)
        # account -> {k: number of blocks it holds together with k-1 others}.
        # Usage is recomputed from these integers, so it never drifts.
        self._held: dict[str, Counter] = defaultdict(Counter)
        self._public_keys: set[bytes] = set()
        self._tick = 0
        # Blocks of the request being served, and the tenant being served.
        self._pinned: frozenset | set = frozenset()
        self._serving: Optional[str] = None

        self.stats: dict[str, TenantStats] = defaultdict(TenantStats)
        self.cross_evictions: Counter = Counter()  # (requesting tenant, victim account) -> holds
        self.on_evict: Optional[EvictionListener] = None

    # ------------------------------------------------------------------ setup

    def register_public(self, tokens: Sequence[int]) -> int:
        """Declare a prefix safe to share between all tenants.

        Only the server operator should call this. Returns the number of
        blocks that became shareable (a trailing partial block is not).
        """
        keys, _ = chain_keys(tokens, self.block_size, None)
        self._public_keys.update(keys)
        return len(keys)

    # ------------------------------------------------------------------ views

    @property
    def used(self) -> int:
        return len(self._blocks)

    @property
    def free(self) -> int:
        return self.capacity - len(self._blocks)

    def usage(self, account: str) -> float:
        """Blocks of space charged to ``account`` (fractional for split blocks)."""
        held = self._held.get(account)
        if not held:
            return 0
        if len(held) == 1 and 1 in held:
            return held[1]  # nothing split: the common case
        return sum(n / k for k, n in held.items() if n)

    def owners(self) -> list[str]:
        """Accounts that currently hold at least one block."""
        return [account for account, lru in self._lru.items() if lru]

    def blocks(self) -> list[Block]:
        return list(self._blocks.values())

    def oldest(self, account: str) -> Optional[Hold]:
        """``account``'s least recently used hold, or None if nothing may be evicted.

        Blocks of the request being served must survive it. Those holds are
        touched before anything is evicted, so they sit at the recent end of
        their list: if the head is one of them, so is everything behind it.
        """
        lru = self._lru.get(account)
        if not lru:
            return None
        head = next(iter(lru.values()))
        if head.block.key in self._pinned and (
            len(head.block.holders) == 1 or account == self._serving
        ):
            return None
        return head

    def match(self, tenant: str, tokens: Sequence[int]) -> list[Block]:
        """Cached blocks covering the longest cached prefix of ``tokens``.

        Read-only: recency and statistics are not changed.
        """
        hit: list[Block] = []
        for key in self._keys(tenant, tokens)[0]:
            block = self._blocks.get(key)
            if block is None:
                break
            hit.append(block)
        return hit

    # ---------------------------------------------------------------- serving

    def access(
        self,
        tenant: str,
        tokens: Sequence[int],
        now: Optional[float] = None,
        payload_fn: Optional[Callable[[int], Any]] = None,
    ) -> AccessResult:
        """Serve one prompt: reuse what is cached, then cache the rest.

        ``now`` is the request's time in seconds; without it the clock simply
        counts requests. ``payload_fn(i)`` supplies the payload for block
        index ``i`` and is only called for blocks that are actually inserted.
        """
        if tenant == PUBLIC_ACCOUNT:
            raise ValueError(f"{PUBLIC_ACCOUNT!r} is reserved")
        self.clock = self.clock + 1.0 if now is None else float(now)
        keys, n_shared = self._keys(tenant, tokens)

        hit = 0
        for key in keys:
            if key not in self._blocks:
                break
            hit += 1
        result = AccessResult(
            tenant=tenant,
            prompt_tokens=len(tokens),
            hit_blocks=hit,
            hit_tokens=hit * self.block_size,
        )

        self._pinned, self._serving = set(keys), tenant
        try:
            # Mark every block of this prompt that is already cached as recent
            # before evicting anything, so the request cannot evict its own prefix.
            for key in reversed(keys):
                block = self._blocks.get(key)
                if block is not None:
                    self._touch(block, tenant)

            cached = hit
            for i in range(hit, len(keys)):
                key = keys[i]
                if key not in self._blocks:
                    shared = i < n_shared
                    payer = PUBLIC_ACCOUNT if shared and self.sharing == "shared_pool" else tenant
                    if not self._make_room(payer, tenant, result):
                        break  # a block is useless without its parent, so stop here
                    block = Block(
                        key=key,
                        parent=keys[i - 1] if i > 0 else None,
                        shared=shared,
                        payload=payload_fn(i) if payload_fn else None,
                    )
                    self._blocks[key] = block
                    self._add_hold(block, payer)
                    result.inserted_blocks += 1
                cached += 1
            result.rejected_blocks = len(keys) - cached

            # Final recency order: last block oldest, first block newest. An
            # account therefore always lets go of a block before the blocks it
            # depends on.
            for key in reversed(keys[:cached]):
                self._touch(self._blocks[key], tenant)
        finally:
            self._pinned, self._serving = frozenset(), None

        st = self.stats[tenant]
        st.requests += 1
        st.prompt_tokens += result.prompt_tokens
        st.hit_tokens += result.hit_tokens
        st.inserted_blocks += result.inserted_blocks
        st.rejected_blocks += result.rejected_blocks
        for account in {tenant, PUBLIC_ACCOUNT, *result.evictions}:
            s = self.stats[account]
            s.peak_usage = max(s.peak_usage, self.usage(account))
        self.policy.observe(self, tenant, result.inserted_blocks)
        return result

    def reset_stats(self) -> None:
        """Forget counters but keep cache contents (use after a warm-up phase)."""
        self.stats = defaultdict(TenantStats)
        self.cross_evictions = Counter()

    # --------------------------------------------------------------- internals

    def _keys(self, tenant: str, tokens: Sequence[int]) -> tuple[list[bytes], int]:
        return chain_keys(tokens, self.block_size, self.policy.scope(tenant), self._public_keys)

    def _make_room(self, payer: str, tenant: str, result: AccessResult) -> bool:
        """Ask the policy until ``payer`` may insert one block, or is refused."""
        while True:
            allowed, victim = self.policy.choose(self, payer)
            if not allowed:
                return False
            if victim is None:
                if self.free <= 0:
                    raise RuntimeError(
                        f"policy {self.policy.name!r} admitted a block with no free space"
                    )
                return True
            result.evictions[victim.holder] += 1
            self._evict(victim, payer, tenant)

    def _touch(self, block: Block, tenant: str) -> None:
        if block.shared and self.sharing == "split" and tenant not in block.holders:
            self._add_hold(block, tenant)
        own = block.holders.get(tenant)
        for hold in (own,) if own is not None else tuple(block.holders.values()):
            self._tick += 1
            hold.tick = self._tick
            self._lru[hold.holder].move_to_end(block.key)

    def _add_hold(self, block: Block, account: str) -> None:
        k = len(block.holders)
        for other in block.holders:
            self._held[other][k] -= 1
            self._held[other][k + 1] += 1
        self._held[account][k + 1] += 1
        self._tick += 1
        hold = Hold(block, account, self._tick)
        block.holders[account] = hold
        self._lru[account][block.key] = hold

    def _evict(self, hold: Hold, payer: str, tenant: str) -> None:
        block, victim = hold.block, hold.holder
        usage_before = self.usage(victim)
        k = len(block.holders)
        del block.holders[victim]
        del self._lru[victim][block.key]
        self._held[victim][k] -= 1
        for other in block.holders:
            self._held[other][k] -= 1
            self._held[other][k - 1] += 1
        if not block.holders:
            del self._blocks[block.key]

        st = self.stats[victim]
        st.evicted_blocks += 1
        if victim != payer:
            st.evicted_by_others += 1
            if victim != tenant:
                self.cross_evictions[(tenant, victim)] += 1
        if self.on_evict is not None:
            self.on_evict(hold, payer, usage_before)
