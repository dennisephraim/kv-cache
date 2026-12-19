"""The prefix cache.

The cache stores *blocks*. A block stands for the key/value vectors of
``block_size`` consecutive prompt tokens. Capacity is counted in blocks.

The cache itself knows nothing about tenants' rights. Two questions are
delegated to a policy object (see ``policies.py``):

* scope:  which namespace does this tenant's prompt hash into?  (reuse isolation)
* choose: when this tenant needs one more block, may it have one, and whose
          block is evicted to make room?                        (capacity isolation)

``tenant`` must come from a trusted source (the server maps an API key to a
tenant). The cache never reads a tenant label out of the prompt.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .hashing import block_hashes


@dataclass(slots=True)
class Block:
    key: bytes
    parent: Optional[bytes]  # key of the previous block in the prefix, None for the first
    owner: str  # tenant whose request inserted the block
    tick: int  # logical time of last use; larger is more recent
    payload: Any = None  # real KV tensors in the model server, None in simulation


@dataclass
class TenantStats:
    requests: int = 0
    prompt_tokens: int = 0
    hit_tokens: int = 0  # prompt tokens served from the cache
    inserted_blocks: int = 0
    rejected_blocks: int = 0  # full blocks the policy refused to cache
    evicted_blocks: int = 0  # blocks this tenant lost
    evicted_by_others: int = 0  # ...of which were evicted to make room for another tenant
    peak_blocks: int = 0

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
    inserted_blocks: int
    rejected_blocks: int
    evictions: Counter = field(default_factory=Counter)  # victim tenant -> blocks evicted

    @property
    def miss_tokens(self) -> int:
        """Tokens the model must still compute for this prompt."""
        return self.prompt_tokens - self.hit_tokens


# Called on every eviction: (evicted block, tenant that needed the room,
# number of blocks the victim held just before the eviction).
EvictionListener = Callable[[Block, str, int], None]


class PrefixCache:
    def __init__(self, capacity_blocks: int, policy, block_size: int = 16):
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        policy.validate(capacity_blocks)
        self.capacity = capacity_blocks
        self.block_size = block_size
        self.policy = policy
        self._blocks: dict[bytes, Block] = {}
        # One recency list per owner, least recently used first. Policies that
        # want a single shared LRU compare the heads of these lists by tick.
        self._lru: dict[str, OrderedDict[bytes, Block]] = defaultdict(OrderedDict)
        self._tick = 0
        self.stats: dict[str, TenantStats] = defaultdict(TenantStats)
        self.cross_evictions: Counter = Counter()  # (evictor, victim) -> blocks
        self.on_evict: Optional[EvictionListener] = None

    # ------------------------------------------------------------------ views

    @property
    def used(self) -> int:
        return len(self._blocks)

    @property
    def free(self) -> int:
        return self.capacity - len(self._blocks)

    def usage(self, tenant: str) -> int:
        """Blocks currently owned by ``tenant``."""
        lru = self._lru.get(tenant)
        return len(lru) if lru else 0

    def owners(self) -> list[str]:
        return [t for t, lru in self._lru.items() if lru]

    def blocks(self) -> list[Block]:
        return list(self._blocks.values())

    def oldest(self, owner: str, protected: frozenset | set = frozenset()) -> Optional[Block]:
        """``owner``'s least recently used block, or None if it may not be evicted.

        ``protected`` holds the keys of the request being served. Those blocks
        are always the most recent ones in their owner's list (``access``
        touches them first), so if the head is protected, every block the
        owner has is protected and there is nothing to evict.
        """
        lru = self._lru.get(owner)
        if not lru:
            return None
        head = next(iter(lru.values()))
        return None if head.key in protected else head

    def match(self, tenant: str, tokens: Sequence[int]) -> list[Block]:
        """Cached blocks covering the longest cached prefix of ``tokens``.

        Read-only: recency and statistics are not changed.
        """
        hit: list[Block] = []
        for key in block_hashes(tokens, self.block_size, self.policy.scope(tenant)):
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
        payload_fn: Optional[Callable[[int], Any]] = None,
    ) -> AccessResult:
        """Serve one prompt: reuse what is cached, then cache the rest.

        ``payload_fn(i)`` supplies the payload for block index ``i`` and is
        only called for blocks that are actually inserted.
        """
        keys = block_hashes(tokens, self.block_size, self.policy.scope(tenant))
        protected = set(keys)

        hit = 0
        for key in keys:
            if key not in self._blocks:
                break
            hit += 1

        # Mark the reused blocks as recent before evicting anything, so this
        # request can never evict the prefix it is about to build on.
        self._touch_chain(keys[:hit])

        result = AccessResult(
            tenant=tenant,
            prompt_tokens=len(tokens),
            hit_blocks=hit,
            hit_tokens=hit * self.block_size,
            inserted_blocks=0,
            rejected_blocks=0,
        )

        cached = hit
        for i in range(hit, len(keys)):
            allowed, victim = self.policy.choose(self, tenant, protected)
            if not allowed:
                break  # a block is useless without its parent, so stop here
            if victim is not None:
                result.evictions[victim.owner] += 1
                self._evict(victim, evictor=tenant)
            if self.free <= 0:
                raise RuntimeError(f"policy {self.policy.name!r} admitted a block with no free space")
            self._tick += 1
            block = Block(
                key=keys[i],
                parent=keys[i - 1] if i > 0 else None,
                owner=tenant,
                tick=self._tick,
                payload=payload_fn(i) if payload_fn else None,
            )
            self._blocks[block.key] = block
            self._lru[tenant][block.key] = block
            cached += 1

        result.inserted_blocks = cached - hit
        result.rejected_blocks = len(keys) - cached

        # Final recency order: last block oldest, first block newest. A block
        # is therefore always evicted before the blocks it depends on, and no
        # cached block is ever left without its parent.
        self._touch_chain(keys[:cached])

        st = self.stats[tenant]
        st.requests += 1
        st.prompt_tokens += result.prompt_tokens
        st.hit_tokens += result.hit_tokens
        st.inserted_blocks += result.inserted_blocks
        st.rejected_blocks += result.rejected_blocks
        for owner in {tenant, *result.evictions}:
            s = self.stats[owner]
            s.peak_blocks = max(s.peak_blocks, self.usage(owner))
        return result

    def reset_stats(self) -> None:
        """Forget counters but keep cache contents (use after a warm-up phase)."""
        self.stats = defaultdict(TenantStats)
        self.cross_evictions = Counter()

    # --------------------------------------------------------------- internals

    def _touch_chain(self, keys: Sequence[bytes]) -> None:
        for key in reversed(keys):
            block = self._blocks[key]
            self._tick += 1
            block.tick = self._tick
            self._lru[block.owner].move_to_end(key)

    def _evict(self, block: Block, evictor: str) -> None:
        held = self.usage(block.owner)
        del self._blocks[block.key]
        del self._lru[block.owner][block.key]
        st = self.stats[block.owner]
        st.evicted_blocks += 1
        if block.owner != evictor:
            st.evicted_by_others += 1
            self.cross_evictions[(evictor, block.owner)] += 1
        if self.on_evict is not None:
            self.on_evict(block, evictor, held)
