"""Synthetic multi-tenant workloads.

A prompt has up to three parts:

    [ public system prompt ][ prefix ][ unique suffix ]

* The public system prompt is the same for every tenant that uses it.
* The prefix is where tenants differ. It is drawn from the tenant's own small
  set of reusable prefixes, from a pool common to all tenants, or it is brand
  new (never seen before and never seen again).
* The suffix stands for the user's actual question and is always new.

Three tenant behaviours matter for the experiments:

``benign``  always reuses one of a few private prefixes
``noisy``   a new prefix on every request, usually at a high rate
``mixed``   some of each

Every tenant draws from its own random stream, keyed by the workload seed and
the tenant's name. Removing or changing one tenant therefore leaves every
other tenant's requests exactly as they were, which is what makes a "same
tenant, running alone" baseline meaningful.
"""

from __future__ import annotations

import heapq
import random
from array import array
from dataclasses import dataclass, replace
from itertools import accumulate
from typing import Iterator, Optional


@dataclass(frozen=True)
class Request:
    time: float  # arrival time in seconds
    tenant: str
    tokens: list[int]
    reusable_tokens: int  # tokens that recur in other requests (the most a cache could save)


@dataclass(frozen=True)
class TenantProfile:
    name: str
    rate: float  # mean requests per second (Poisson arrivals)
    prefix_count: int = 8  # size of the tenant's set of reusable private prefixes
    prefix_tokens: int = 512  # length of each prefix
    suffix_tokens: int = 64  # new tokens at the end of every request
    reuse_prob: float = 1.0  # chance the prefix comes from the reusable set, else it is new
    zipf_alpha: float = 0.0  # popularity skew inside the set (0 = all equally likely)
    common_prob: float = 0.0  # chance the prefix comes from the pool all tenants draw from
    use_public: bool = True  # start with the public system prompt, if the workload has one
    start: float = 0.0  # the tenant is active between start and stop
    stop: Optional[float] = None

    def __post_init__(self):
        if self.rate <= 0:
            raise ValueError("rate must be positive")
        if not 0 <= self.reuse_prob <= 1 or not 0 <= self.common_prob <= 1:
            raise ValueError("probabilities must be between 0 and 1")
        if self.reuse_prob > 0 and self.prefix_count <= 0:
            raise ValueError("a tenant that reuses prefixes needs prefix_count > 0")


def benign(name: str, rate: float, **kw) -> TenantProfile:
    """Always reuses one of a small set of private prefixes."""
    return TenantProfile(name, rate, **{"reuse_prob": 1.0, **kw})


def noisy(name: str, rate: float, **kw) -> TenantProfile:
    """A brand-new prefix on every request."""
    return TenantProfile(name, rate, **{"reuse_prob": 0.0, "prefix_count": 0, **kw})


def mixed(name: str, rate: float, reuse_prob: float = 0.5, **kw) -> TenantProfile:
    """Reuses a prefix some of the time."""
    return TenantProfile(name, rate, **{"reuse_prob": reuse_prob, **kw})


def _tokens(rng: random.Random, n: int, vocab: int) -> list[int]:
    return [t % vocab for t in array("I", rng.randbytes(4 * n))]


@dataclass(frozen=True)
class Workload:
    tenants: tuple[TenantProfile, ...]
    duration: float  # seconds
    public_tokens: int = 0  # length of the public system prompt (0 = none)
    common_count: int = 0  # prefixes in the pool all tenants draw from (never registered public)
    common_tokens: int = 512
    vocab: int = 32_000
    seed: int = 0

    def __post_init__(self):
        object.__setattr__(self, "tenants", tuple(self.tenants))
        names = [t.name for t in self.tenants]
        if len(set(names)) != len(names):
            raise ValueError("tenant names must be unique")

    @property
    def tenant_names(self) -> list[str]:
        return [t.name for t in self.tenants]

    def only(self, name: str) -> "Workload":
        """The same workload with every other tenant silent."""
        return replace(self, tenants=tuple(t for t in self.tenants if t.name == name))

    def public_prefix(self) -> list[int]:
        """The system prompt the server operator may register as public."""
        return _tokens(random.Random(f"{self.seed}/public"), self.public_tokens, self.vocab)

    def requests(self) -> Iterator[Request]:
        """All requests in arrival order."""
        streams = [self._stream(profile) for profile in self.tenants]
        return heapq.merge(*streams, key=lambda request: request.time)

    def _stream(self, p: TenantProfile) -> Iterator[Request]:
        rng = random.Random(f"{self.seed}/tenant/{p.name}")
        public = self.public_prefix() if p.use_public else []
        own = [
            _tokens(random.Random(f"{self.seed}/prefix/{p.name}/{i}"), p.prefix_tokens, self.vocab)
            for i in range(p.prefix_count)
        ]
        common = [
            _tokens(random.Random(f"{self.seed}/common/{i}"), self.common_tokens, self.vocab)
            for i in range(self.common_count)
        ]
        popularity = list(accumulate(1 / (rank + 1) ** p.zipf_alpha for rank in range(len(own))))
        end = self.duration if p.stop is None else min(p.stop, self.duration)

        time = p.start
        while True:
            time += rng.expovariate(p.rate)
            if time >= end:
                return
            if common and rng.random() < p.common_prob:
                prefix, reusable = rng.choice(common), True
            elif own and rng.random() < p.reuse_prob:
                prefix, reusable = rng.choices(own, cum_weights=popularity)[0], True
            else:
                prefix, reusable = _tokens(rng, p.prefix_tokens, self.vocab), False
            suffix = _tokens(rng, p.suffix_tokens, self.vocab)
            yield Request(
                time=time,
                tenant=p.name,
                tokens=public + prefix + suffix,
                reusable_tokens=len(public) + (len(prefix) if reusable else 0),
            )
