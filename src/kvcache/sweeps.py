"""Parameter sweeps: one scenario, one setting varied, several seeds per value.

    python -m kvcache.sweeps --list
    python -m kvcache.sweeps cache_pressure --seeds 5
    python -m kvcache.sweeps all --seeds 5 --out results

Each sweep writes ``<out>/<name>.csv`` with one row per (value, seed, case,
tenant). The rows are the same as ``kvcache.experiments`` produces, plus two
columns: ``sweep`` and ``x`` (the value of the setting being varied).
``python -m kvcache.plots`` turns those files into figures.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .experiments import (
    Scenario,
    diverse_tenant,
    noisy_neighbor,
    reuse_cost,
    run_scenario,
    shared_prompt,
    three_tenants,
    write_csv,
)

VICTIM_PREFIXES = 12  # prefixes the victim reuses in the noisy-neighbour sweeps


@dataclass(frozen=True)
class Sweep:
    name: str
    description: str
    x_label: str
    values: tuple
    make: Callable[[float], Scenario]


def _prefix_length(tokens: float) -> Scenario:
    """Longer prefixes at constant cache pressure.

    The cache grows with the prefix so that the victim's even share is always
    4/3 of what its prefixes need. Rates are lower than in the other sweeps to
    keep the server from saturating at the longest prefixes.
    """
    tokens = int(tokens)
    working_set = VICTIM_PREFIXES * tokens // 16
    return noisy_neighbor(
        capacity_blocks=working_set * 8 // 3,
        victim_rate=1.0,
        noisy_rate=3.0,
        prefix_count=VICTIM_PREFIXES,
        prefix_tokens=tokens,
        duration=400.0,
    )


SWEEPS: dict[str, Sweep] = {
    s.name: s
    for s in (
        Sweep(
            "cache_pressure",
            "Noisy neighbour, varying the size of the cache.",
            "Cache capacity (blocks)",
            (256, 384, 512, 768, 1024, 1536, 2048, 3072),
            lambda x: noisy_neighbor(capacity_blocks=int(x)),
        ),
        Sweep(
            "noisy_rate",
            "Noisy neighbour, varying how fast the noisy tenant sends requests.",
            "Noisy tenant's request rate (requests/s)",
            (0.5, 1, 2, 4, 8, 12),
            lambda x: noisy_neighbor(noisy_rate=float(x)),
        ),
        Sweep(
            "prefix_length",
            "Noisy neighbour, varying prefix length at constant cache pressure.",
            "Prefix length (tokens)",
            (128, 256, 512, 1024, 2048),
            _prefix_length,
        ),
        Sweep(
            "heavy_demand",
            "Three tenants, varying how much cache the heavy tenant needs.",
            "Prefixes the heavy tenant reuses",
            (8, 12, 16, 20, 24, 28, 32),
            lambda x: three_tenants(heavy_prefixes=int(x)),
        ),
        Sweep(
            "half_life",
            "Three tenants, varying how quickly fair share forgets past cache writes.",
            "Half-life of past cache writes (s)",
            (5, 15, 60, 240, 960),
            lambda x: three_tenants(half_life=float(x), policies=("proportional", "fair_share")),
        ),
        Sweep(
            "prompt_length",
            "Shared system prompt, varying its length.",
            "System prompt length (tokens)",
            (256, 512, 1024, 1536),
            lambda x: shared_prompt(public_tokens=int(x)),
        ),
        Sweep(
            "diverse_tenant",
            "A partly-new workload next to a pure-reuse one, varying how much is new.",
            "Share of the explorer's requests with a new prefix",
            (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
            lambda x: diverse_tenant(new_fraction=float(x)),
        ),
        Sweep(
            "reuse_cost",
            "Identical unregistered prefixes across tenants, varying how common they are.",
            "Share of requests using a prefix common to all tenants",
            (0.0, 0.25, 0.5, 0.75, 1.0),
            lambda x: reuse_cost(common_prob=float(x)),
        ),
    )
}


def _run_point(name: str, x: float, seed: int) -> list[dict]:
    rows = run_scenario(SWEEPS[name].make(x), [seed])
    return [{"sweep": name, "x": x, **row} for row in rows]


def run_sweep(name: str, seeds: Sequence[int], jobs: int = 1, progress=None) -> list[dict]:
    """All rows of one sweep, ordered by value then seed."""
    points = [(x, seed) for x in SWEEPS[name].values for seed in seeds]
    results: dict[tuple, list[dict]] = {}
    if jobs <= 1:
        for x, seed in points:
            results[(x, seed)] = _run_point(name, x, seed)
            if progress:
                progress(len(results), len(points))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(_run_point, name, x, seed): (x, seed) for x, seed in points}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                if progress:
                    progress(len(results), len(points))
    return [row for point in points for row in results[point]]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run parameter sweeps in the simulator.")
    parser.add_argument("sweep", nargs="?", choices=[*sorted(SWEEPS), "all"])
    parser.add_argument("--list", action="store_true", help="list sweeps and exit")
    parser.add_argument("--seeds", type=int, default=5, help="repetitions per value (default 5)")
    parser.add_argument("--out", default="results", help="directory for the CSV files")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="parallel processes")
    args = parser.parse_args(argv)

    if args.list or not args.sweep:
        for sweep in SWEEPS.values():
            print(f"{sweep.name}: {sweep.description}")
            print(f"    {sweep.x_label}: {', '.join(str(v) for v in sweep.values)}")
        return 0

    os.makedirs(args.out, exist_ok=True)
    for name in SWEEPS if args.sweep == "all" else [args.sweep]:
        started = time.time()

        def progress(done: int, total: int, name: str = name) -> None:
            print(f"\r{name}: {done}/{total}", end="", file=sys.stderr, flush=True)

        rows = run_sweep(name, range(args.seeds), args.jobs, progress)
        path = os.path.join(args.out, f"{name}.csv")
        write_csv(rows, path)
        print(f"\r{name}: wrote {path} ({len(rows)} rows, {time.time() - started:.0f}s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
