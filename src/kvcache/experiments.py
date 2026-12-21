"""Named scenarios, run over several seeds and summarised.

    python -m kvcache.experiments --list
    python -m kvcache.experiments noisy_neighbor --seeds 5
    python -m kvcache.experiments shared_prompt --seeds 5 --csv results.csv

A scenario is a workload (rebuilt for every seed) and a list of cases. Each
case is one cache configuration: a policy plus its settings. Every case sees
exactly the same requests, so differences between cases are due to the cache.

For every tenant the tables report, averaged over seeds with a 95% confidence
interval:

coverage    fraction of prompt tokens served from the cache
prefill     time to prepare the prompt, in ms (the cache's direct effect)
ttft p95    95th-percentile time to first token, including waiting in the queue
slowdown    mean prefill with the other tenants present, divided by mean
            prefill when the tenant runs alone on an identical cache
            (1.00 = no interference)
blocks      cache space charged to the tenant, on average
lost        blocks the tenant had evicted to make room for someone else

The whole-system table adds the coverage of the worst-off and best-off tenant
in each run, the average fraction of the cache in use, and the request rate
the server could sustain.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, replace
from statistics import mean, stdev
from typing import Callable, Iterable, Optional, Sequence

from .policies import POLICY_NAMES
from .sim import CacheConfig, CostModel, RunResult, TenantMetrics, percentile, simulate_policy
from .workload import TenantProfile, Workload, benign, noisy

ALL_TENANTS = "(all)"


@dataclass(frozen=True)
class Case:
    label: str
    policy: str
    config: CacheConfig


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    workload: Callable[[int], Workload]  # seed -> workload
    cases: tuple[Case, ...]
    warmup: float = 60.0  # seconds excluded from measurement
    cost: CostModel = CostModel()
    # Tenants to also run alone as the "no interference" baseline (None = all).
    solo_tenants: Optional[tuple[str, ...]] = None


def policy_cases(config: CacheConfig, policies: Iterable[str] = POLICY_NAMES) -> tuple[Case, ...]:
    return tuple(Case(policy, policy, config) for policy in policies)


# ---------------------------------------------------------------- scenarios


def noisy_neighbor(
    capacity_blocks: int = 1024,
    victim_rate: float = 2.0,
    noisy_rate: float = 10.0,
    prefix_count: int = 12,
    prefix_tokens: int = 512,
    duration: float = 300.0,
) -> Scenario:
    """The main interference experiment: one well-behaved tenant, one flooding tenant."""

    def workload(seed: int) -> Workload:
        return Workload(
            (
                benign("victim", victim_rate, prefix_count=prefix_count, prefix_tokens=prefix_tokens),
                noisy("noisy", noisy_rate, prefix_tokens=prefix_tokens),
            ),
            duration=duration,
            seed=seed,
        )

    return Scenario(
        "noisy_neighbor",
        "A tenant reusing a small set of prefixes shares the cache with a tenant "
        "sending a new prefix on every request.",
        workload,
        policy_cases(CacheConfig(capacity_blocks)),
        solo_tenants=("victim",),
    )


def three_tenants(
    capacity_blocks: int = 1200,
    heavy_prefixes: int = 20,
    half_life: float = 60.0,
    duration: float = 300.0,
    policies: Iterable[str] = POLICY_NAMES,
) -> Scenario:
    """Who gets the space an idle tenant is not using?

    ``heavy`` needs more than an even share, ``light`` needs far less, and
    ``noisy`` will take anything. The policies differ in how light's unused
    space is divided between heavy and noisy.
    """

    def workload(seed: int) -> Workload:
        return Workload(
            (
                benign("heavy", 4.0, prefix_count=heavy_prefixes),
                benign("light", 0.2, prefix_count=2, suffix_tokens=16),
                noisy("noisy", 10.0),
            ),
            duration=duration,
            seed=seed,
        )

    return Scenario(
        "three_tenants",
        "One tenant needs more than an even share, one needs much less, one floods.",
        workload,
        policy_cases(CacheConfig(capacity_blocks, half_life=half_life), policies),
        solo_tenants=("heavy", "light"),
    )


SHARING_CASES = ("not shared", "first_inserter", "split", "shared_pool")


def shared_prompt(
    capacity_blocks: int = 512, public_tokens: int = 1024, duration: float = 300.0
) -> Scenario:
    """Who pays for a system prompt that most tenants use?

    Four well-behaved tenants with fixed quotas of 128 blocks. Three of them
    start every prompt with the same system prompt (64 blocks by default) and
    then need 96 blocks for their own prefixes. The fourth, ``loner``, does not
    use the system prompt and needs 112 blocks for its own prefixes.
    """

    def workload(seed: int) -> Workload:
        users = [benign(f"user{i}", 2.0, prefix_count=6, prefix_tokens=256) for i in (1, 2, 3)]
        loner = benign("loner", 2.0, prefix_count=7, prefix_tokens=256, use_public=False)
        return Workload((*users, loner), duration=duration, public_tokens=public_tokens, seed=seed)

    base = CacheConfig(capacity_blocks)
    cases = [Case("not shared", "fixed_quota", replace(base, register_public=False))]
    cases += [
        Case(sharing, "fixed_quota", replace(base, sharing=sharing))
        for sharing in SHARING_CASES[1:]
    ]
    return Scenario(
        "shared_prompt",
        "Three of four tenants with fixed quotas start their prompts with the same system prompt.",
        workload,
        tuple(cases),
    )


def diverse_tenant(
    capacity_blocks: int = 1024, new_fraction: float = 0.4, duration: float = 300.0
) -> Scenario:
    """What does penalising cache writes cost a legitimate tenant?

    ``explorer`` is not misbehaving: it reuses a small set of prefixes most of
    the time, but ``new_fraction`` of its requests bring a prefix nobody has
    seen (think of documents attached to a question). ``steady`` only ever
    reuses, and would like more than half of the cache.
    """

    def workload(seed: int) -> Workload:
        return Workload(
            (
                benign("steady", 4.0, prefix_count=18),
                TenantProfile("explorer", 4.0, prefix_count=6, reuse_prob=1.0 - new_fraction),
            ),
            duration=duration,
            seed=seed,
        )

    policies = ("tenant_scoped", "fixed_quota", "borrowing", "proportional", "fair_share")
    return Scenario(
        "diverse_tenant",
        "A tenant whose prompts are partly new shares the cache with one that only reuses.",
        workload,
        policy_cases(CacheConfig(capacity_blocks), policies),
    )


def reuse_cost(
    capacity_blocks: int = 1024, common_prob: float = 0.5, duration: float = 300.0
) -> Scenario:
    """What does reuse isolation give up when tenants really do send the same prefixes?

    Four well-behaved tenants. Some of their requests use a prefix from a pool
    of eight that all tenants draw from; nobody has registered that pool as
    public. Stored once, everything fits. Stored once per tenant, it does not.
    """

    def workload(seed: int) -> Workload:
        return Workload(
            tuple(benign(f"tenant{i}", 3.0, prefix_count=4, common_prob=common_prob) for i in (1, 2, 3, 4)),
            duration=duration,
            common_count=8,
            seed=seed,
        )

    return Scenario(
        "reuse_cost",
        "Four tenants send some prefixes that are identical across tenants but not registered as public.",
        workload,
        policy_cases(CacheConfig(capacity_blocks), ("global", "tenant_scoped", "fixed_quota", "borrowing")),
        solo_tenants=(),
    )


SCENARIOS: dict[str, Callable[..., Scenario]] = {
    "noisy_neighbor": noisy_neighbor,
    "three_tenants": three_tenants,
    "shared_prompt": shared_prompt,
    "diverse_tenant": diverse_tenant,
    "reuse_cost": reuse_cost,
}


# ------------------------------------------------------------------ running

TENANT_METRICS = (
    "coverage",
    "reuse_efficiency",
    "prefill_mean_ms",
    "prefill_p50_ms",
    "prefill_p95_ms",
    "prefill_p99_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "usage_blocks",
    "evicted_by_others",
    "solo_coverage",
    "solo_prefill_mean_ms",
    "slowdown",
)
SYSTEM_METRICS = ("coverage", "worst_coverage", "best_coverage", "utilization", "throughput_rps")


def _tenant_row(m: TenantMetrics, solo: Optional[TenantMetrics]) -> dict:
    """``solo`` is the same tenant running alone, or None if that was not simulated."""
    prefill = mean(m.prefill_ms) if m.prefill_ms else math.nan
    solo_prefill = mean(solo.prefill_ms) if solo and solo.prefill_ms else math.nan
    return {
        "requests": m.requests,
        "coverage": m.coverage,
        "reuse_efficiency": m.reuse_efficiency,
        "prefill_mean_ms": prefill,
        "prefill_p50_ms": percentile(m.prefill_ms, 50),
        "prefill_p95_ms": percentile(m.prefill_ms, 95),
        "prefill_p99_ms": percentile(m.prefill_ms, 99),
        "ttft_p50_ms": percentile(m.ttft_ms, 50),
        "ttft_p95_ms": percentile(m.ttft_ms, 95),
        "ttft_p99_ms": percentile(m.ttft_ms, 99),
        "usage_blocks": m.mean_usage,
        "evicted_by_others": m.evicted_by_others,
        "solo_coverage": solo.coverage if solo else math.nan,
        "solo_prefill_mean_ms": solo_prefill,
        "slowdown": prefill / solo_prefill,
    }


def _system_row(run: RunResult) -> dict:
    return {
        "requests": run.requests,
        "coverage": run.coverage,
        "worst_coverage": min(t.coverage for t in run.tenants.values()),
        "best_coverage": max(t.coverage for t in run.tenants.values()),
        "utilization": run.utilization,
        "throughput_rps": run.throughput_rps,
    }


def run_scenario(scenario: Scenario, seeds: Sequence[int], progress=None) -> list[dict]:
    """One row per (seed, case, tenant), plus one ``(all)`` row per (seed, case)."""
    rows: list[dict] = []
    for seed in seeds:
        workload = scenario.workload(seed)
        for case in scenario.cases:
            if progress:
                progress(f"seed {seed}: {case.label}")
            shared, solo = simulate_policy(
                case.policy, workload, case.config, scenario.cost, scenario.warmup, scenario.solo_tenants
            )
            key = {"scenario": scenario.name, "case": case.label, "seed": seed}
            for tenant, metrics in shared.tenants.items():
                alone = solo[tenant].tenants[tenant] if tenant in solo else None
                rows.append({**key, "tenant": tenant, **_tenant_row(metrics, alone)})
            rows.append({**key, "tenant": ALL_TENANTS, **_system_row(shared)})
    return rows


# -------------------------------------------------------------- summarising

# Two-sided 95% Student-t critical values, indexed by degrees of freedom.
_T95 = [math.nan, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]  # fmt: skip


def mean_ci(values: Sequence[float]) -> tuple[float, float]:
    """Mean and half-width of the 95% confidence interval."""
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return math.nan, math.nan
    if len(values) == 1:
        return values[0], math.nan
    df = len(values) - 1
    t = _T95[df] if df < len(_T95) else 1.96
    return mean(values), t * stdev(values) / math.sqrt(len(values))


def summarize(rows: Iterable[dict]) -> list[dict]:
    """Average each metric over seeds; ``<metric>_ci`` holds the interval's half-width."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["scenario"], row["case"], row["tenant"]), []).append(row)
    out = []
    for (scenario, case, tenant), group in groups.items():
        summary = {"scenario": scenario, "case": case, "tenant": tenant, "seeds": len(group)}
        for metric in TENANT_METRICS if tenant != ALL_TENANTS else SYSTEM_METRICS:
            summary[metric], summary[metric + "_ci"] = mean_ci([r.get(metric, math.nan) for r in group])
        out.append(summary)
    return out


def _cell(summary: dict, metric: str, digits: int) -> str:
    value, ci = summary[metric], summary[metric + "_ci"]
    if math.isnan(value):
        return "-"
    text = f"{value:.{digits}f}"
    return text if math.isnan(ci) else f"{text} ±{ci:.{digits}f}"


def _table(header: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(r[i])) for r in [header, *body]) for i in range(len(header))]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in [header, *body]]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def format_report(summaries: Sequence[dict]) -> str:
    tenants = [s for s in summaries if s["tenant"] != ALL_TENANTS]
    system = [s for s in summaries if s["tenant"] == ALL_TENANTS]
    per_tenant = _table(
        ["case", "tenant", "coverage", "prefill mean", "prefill p95", "ttft p95", "slowdown", "blocks", "lost"],
        [
            [
                s["case"],
                s["tenant"],
                _cell(s, "coverage", 3),
                _cell(s, "prefill_mean_ms", 1),
                _cell(s, "prefill_p95_ms", 1),
                _cell(s, "ttft_p95_ms", 1),
                _cell(s, "slowdown", 2),
                _cell(s, "usage_blocks", 0),
                _cell(s, "evicted_by_others", 0),
            ]
            for s in tenants
        ],
    )
    whole = _table(
        ["case", "coverage", "worst tenant", "best tenant", "cache in use", "throughput (req/s)"],
        [
            [
                s["case"],
                _cell(s, "coverage", 3),
                _cell(s, "worst_coverage", 3),
                _cell(s, "best_coverage", 3),
                _cell(s, "utilization", 2),
                _cell(s, "throughput_rps", 1),
            ]
            for s in system
        ],
    )
    return f"Per tenant\n{per_tenant}\n\nWhole system\n{whole}"


def write_csv(rows: Sequence[dict], path: str) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------- CLI


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run a cache-policy scenario in the simulator.")
    parser.add_argument("scenario", nargs="?", choices=sorted(SCENARIOS))
    parser.add_argument("--list", action="store_true", help="list scenarios and exit")
    parser.add_argument("--seeds", type=int, default=5, help="number of repetitions (default 5)")
    parser.add_argument("--csv", help="also write one row per seed, case and tenant to this file")
    args = parser.parse_args(argv)

    if args.list or not args.scenario:
        for name, factory in SCENARIOS.items():
            print(f"{name}: {factory().description}")
        return 0

    scenario = SCENARIOS[args.scenario]()
    rows = run_scenario(
        scenario, range(args.seeds), progress=lambda msg: print(msg, file=sys.stderr)
    )
    print(f"{scenario.name}: {scenario.description}")
    print(f"{args.seeds} seeds, mean ± 95% confidence interval\n")
    print(format_report(summarize(rows)))
    if args.csv:
        write_csv(rows, args.csv)
        print(f"\nPer-seed rows written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
