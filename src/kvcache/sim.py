"""Trace-driven simulator.

Replays a workload against a cache and turns hits and misses into latency
with a simple cost model. No model is run: the point is to compare policies
quickly, over many seeds, on exactly the same requests.

Latency model
-------------
Before the first token can be produced, the server must have key/value
vectors for the whole prompt. Tokens found in the cache are nearly free;
the rest are computed at a fixed cost per token::

    prefill = overhead + miss_tokens * miss_cost + hit_tokens * hit_cost

Requests are served one at a time in arrival order, so a request may also
wait for the ones ahead of it::

    time to first token = waiting time + prefill

Both numbers are reported. ``prefill`` shows the cache's effect alone;
``ttft`` adds the queueing that slow prefills cause for everyone behind them.

Conclusions drawn from this simulator are limited to the cache's allocation
and eviction behaviour under this cost model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

from .cache import PUBLIC_ACCOUNT, AccessResult, PrefixCache
from .policies import make_policy
from .workload import Request, Workload

# Serves one request at a given start time. Returns what the cache did, the
# time until the first token (ms) and the time until the server was free again
# (ms). The simulator takes both times from a cost model; the real-model engine
# measures them.
Serve = Callable[[Request, float], tuple[AccessResult, float, float]]


@dataclass(frozen=True)
class CostModel:
    miss_ms_per_token: float = 0.1  # computing a token's key/value vectors
    hit_ms_per_token: float = 0.002  # reusing cached ones
    overhead_ms: float = 2.0  # fixed per-request cost

    def prefill_ms(self, hit_tokens: int, miss_tokens: int) -> float:
        return (
            self.overhead_ms
            + miss_tokens * self.miss_ms_per_token
            + hit_tokens * self.hit_ms_per_token
        )


@dataclass(frozen=True)
class CacheConfig:
    capacity_blocks: int
    block_size: int = 16
    sharing: str = "first_inserter"
    register_public: bool = True  # register the workload's system prompt as public
    reserved_fraction: float = 1.0  # borrowing: part of each even share that is protected
    half_life: float = 60.0  # fair_share: seconds for past cache writes to count half
    public_pool: Optional[int] = None  # shared_pool: blocks set aside (default: the system prompt)


def build_cache(policy: str, workload: Workload, config: CacheConfig) -> PrefixCache:
    """A cache for ``workload``, with capacity divided evenly between its tenants.

    Pass the *full* workload even when only one tenant will run, so that a
    tenant running alone has the same share as when it runs with others.
    """
    public = workload.public_prefix() if config.register_public else []
    pool = 0
    if config.sharing == "shared_pool" and public:
        pool = config.public_pool
        if pool is None:
            pool = len(public) // config.block_size
    policy_obj = make_policy(
        policy,
        workload.tenant_names,
        config.capacity_blocks,
        reserved_fraction=config.reserved_fraction,
        half_life=config.half_life,
        public_pool=pool,
    )
    cache = PrefixCache(config.capacity_blocks, policy_obj, config.block_size, config.sharing)
    if public:
        cache.register_public(public)
    return cache


def percentile(values: Sequence[float], q: float) -> float:
    """``q``-th percentile (0-100) with linear interpolation."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


@dataclass
class TenantMetrics:
    requests: int = 0
    prompt_tokens: int = 0
    hit_tokens: int = 0
    reusable_tokens: int = 0
    prefill_ms: list[float] = field(default_factory=list)
    ttft_ms: list[float] = field(default_factory=list)
    usage_sum: float = 0.0  # blocks charged to the tenant, summed over samples
    samples: int = 0
    evicted_by_others: int = 0

    @property
    def coverage(self) -> float:
        """Fraction of prompt tokens served from the cache."""
        return self.hit_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    @property
    def reuse_efficiency(self) -> float:
        """Hits as a fraction of what a cache of unlimited size could have saved."""
        return self.hit_tokens / self.reusable_tokens if self.reusable_tokens else 0.0

    @property
    def mean_usage(self) -> float:
        return self.usage_sum / self.samples if self.samples else 0.0


@dataclass
class RunResult:
    policy: str
    capacity_blocks: int
    tenants: dict[str, TenantMetrics]
    used_sum: float = 0.0
    samples: int = 0
    busy_seconds: float = 0.0  # time the server spent on prefill, measured part only
    measured_seconds: float = 0.0

    @property
    def server_load(self) -> float:
        """Fraction of the measured time the server spent preparing prompts."""
        return self.busy_seconds / self.measured_seconds if self.measured_seconds else float("nan")

    @property
    def utilization(self) -> float:
        """Average fraction of the cache that holds something."""
        return self.used_sum / self.samples / self.capacity_blocks if self.samples else 0.0

    @property
    def requests(self) -> int:
        return sum(t.requests for t in self.tenants.values())

    @property
    def throughput_rps(self) -> float:
        """Requests per second the server could sustain at this cache behaviour."""
        return self.requests / self.busy_seconds if self.busy_seconds else float("nan")

    @property
    def coverage(self) -> float:
        prompt = sum(t.prompt_tokens for t in self.tenants.values())
        return sum(t.hit_tokens for t in self.tenants.values()) / prompt if prompt else 0.0


def replay(
    workload: Workload,
    cache: PrefixCache,
    serve: Serve,
    warmup: float = 0.0,
    queue: bool = True,
    time_scale: float = 1.0,
) -> RunResult:
    """Feed ``workload`` to ``serve`` in arrival order and collect the measurements.

    Requests are handled one at a time. With ``queue`` on, a request that
    arrives while the server is busy waits, and its time to first token
    includes the wait. ``time_scale`` stretches arrival times (2.0 = requests
    arrive half as often); ``warmup`` is in unstretched seconds and excludes
    the first part of the run from the measurements.
    """
    accounts = [*workload.tenant_names, PUBLIC_ACCOUNT]
    result = RunResult(
        policy=cache.policy.name,
        capacity_blocks=cache.capacity,
        tenants={name: TenantMetrics() for name in workload.tenant_names},
        measured_seconds=max(workload.duration - warmup, 0.0) * time_scale,
    )
    server_free = 0.0
    lost_before: dict[str, int] = {}
    for request in workload.requests():
        arrival = request.time * time_scale
        start = max(arrival, server_free) if queue else arrival
        access, prefill, busy = serve(request, start)
        server_free = start + busy / 1000

        if request.time < warmup:
            lost_before = {a: cache.stats[a].evicted_by_others for a in accounts}
            continue
        m = result.tenants[request.tenant]
        m.requests += 1
        m.prompt_tokens += access.prompt_tokens
        m.hit_tokens += access.hit_tokens
        m.reusable_tokens += request.reusable_tokens
        m.prefill_ms.append(prefill)
        m.ttft_ms.append((start - arrival) * 1000 + prefill)
        result.busy_seconds += busy / 1000
        result.used_sum += cache.used
        result.samples += 1
        for name, metrics in result.tenants.items():
            metrics.usage_sum += cache.usage(name)
            metrics.samples += 1

    for name, metrics in result.tenants.items():
        metrics.evicted_by_others = cache.stats[name].evicted_by_others - lost_before.get(name, 0)
    return result


def simulate(
    workload: Workload,
    cache: PrefixCache,
    cost: CostModel = CostModel(),
    warmup: float = 0.0,
    queue: bool = True,
    time_scale: float = 1.0,
) -> RunResult:
    """Replay ``workload`` on ``cache``, taking latency from the cost model."""

    def serve(request: Request, start: float) -> tuple[AccessResult, float, float]:
        access = cache.access(request.tenant, request.tokens, now=start)
        prefill = cost.prefill_ms(access.hit_tokens, access.miss_tokens)
        return access, prefill, prefill

    return replay(workload, cache, serve, warmup, queue, time_scale)


def simulate_policy(
    policy: str,
    workload: Workload,
    config: CacheConfig,
    cost: CostModel = CostModel(),
    warmup: float = 0.0,
    tenants: Optional[Iterable[str]] = None,
) -> tuple[RunResult, dict[str, RunResult]]:
    """Run all tenants together, then each of ``tenants`` alone on an identical cache.

    Returns ``(shared run, {tenant: solo run})``. The solo run is the
    "no interference" baseline: same requests, same policy, same share of the
    cache, nobody else present.
    """
    shared = simulate(workload, build_cache(policy, workload, config), cost, warmup)
    solo = {
        name: simulate(workload.only(name), build_cache(policy, workload, config), cost, warmup)
        for name in (workload.tenant_names if tenants is None else tenants)
    }
    return shared, solo
