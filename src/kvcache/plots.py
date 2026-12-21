"""Figures from sweep results.

    python -m kvcache.plots --results results --out results/figures

Reads the CSV files written by ``python -m kvcache.sweeps`` and draws one
figure per sweep. Lines are means over seeds; shaded bands are 95% confidence
intervals.

Cases whose lines would lie on top of each other are drawn as one line and
named together in that panel's legend, so no line is hidden under another:
``a = b`` means the numbers are identical, ``a ≈ b`` means they differ by less
than can be seen at the panel's scale.

Needs matplotlib (``pip install matplotlib``).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import textwrap
from collections import defaultdict
from typing import Callable, Iterable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

from .experiments import ALL_TENANTS, SHARING_CASES, mean_ci  # noqa: E402
from .policies import POLICY_NAMES  # noqa: E402

# Ink and chrome.
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
# Categorical colours in their fixed order; a case keeps its colour and marker in every figure.
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
MARKERS = ("o", "s", "^", "D", "v", "P")
POLICY_STYLE = {name: (SLOTS[i], MARKERS[i]) for i, name in enumerate(POLICY_NAMES)}
SHARING_STYLE = {name: (SLOTS[i], MARKERS[i]) for i, name in enumerate(SHARING_CASES)}
# One hue, light to dark, for ordered categories (percentiles).
ORDINAL = ("#84b9f3", "#257de0", "#0f4a96")

LABELS = {
    "global": "global",
    "tenant_scoped": "tenant-scoped",
    "fixed_quota": "fixed quota",
    "borrowing": "borrowing",
    "proportional": "proportional",
    "fair_share": "fair share",
    "not shared": "not shared",
    "first_inserter": "first inserter pays",
    "split": "split among users",
    "shared_pool": "shared pool",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)

Rows = list[dict]
Pick = Callable[[Rows], float]  # rows of one (x, seed, case) -> the number to plot
Series = dict[str, list[tuple[float, float, float]]]  # case -> [(x, mean, ci half-width)]


# ------------------------------------------------------------------- data


def load(path: str) -> Rows:
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for key, value in row.items():
                if value in ("", None):
                    parsed[key] = float("nan")
                    continue
                try:
                    parsed[key] = float(value)
                except ValueError:
                    parsed[key] = value  # a name: sweep, scenario, case, tenant, source
            rows.append(parsed)
    return rows


def tenant(name: str, metric: str) -> Pick:
    """The value of ``metric`` for one tenant (or ``ALL_TENANTS`` for the whole system)."""
    return lambda rows: next(r[metric] for r in rows if r["tenant"] == name)


def worst(prefix: str, metric: str) -> Pick:
    """The largest ``metric`` among tenants whose name starts with ``prefix``."""
    return lambda rows: max(r[metric] for r in rows if r["tenant"].startswith(prefix))


def series(rows: Rows, pick: Pick, x_of: Callable[[float], float] = lambda x: x) -> Series:
    """Mean and confidence interval over seeds, per case and x value."""
    points: dict[tuple, Rows] = defaultdict(list)
    for row in rows:
        points[(row["case"], row["x"], row["seed"])].append(row)
    per_seed: dict[tuple, list[float]] = defaultdict(list)
    for (case, x, _seed), group in points.items():
        per_seed[(case, x)].append(pick(group))
    out: Series = defaultdict(list)
    for (case, x), values in sorted(per_seed.items(), key=lambda item: item[0][1]):
        out[case].append((x_of(x), *mean_ci(values)))
    return dict(out)


def merge_overlapping(data: Series, order: Sequence[str], tolerance: float):
    """Group cases whose lines coincide: [(case names, points, identical?)], in ``order``."""
    groups: list[list] = []
    for case in (c for c in order if c in data):
        means = [m for _, m, _ in data[case]]
        for group in groups:
            gaps = [abs(a - b) for a, (_, b, _) in zip(means, group[1])]
            if len(gaps) == len(means) and max(gaps) <= tolerance:
                group[0].append(case)
                group[2] = group[2] and max(gaps) <= 1e-9
                break
        else:
            groups.append([[case], data[case], True])
    return [tuple(g) for g in groups]


# ---------------------------------------------------------------- drawing


def _row_major(items: list, ncol: int) -> list:
    """Reorder so that a legend, which fills column by column, reads row by row."""
    rows = -(-len(items) // ncol)
    grid = [items[r * ncol : (r + 1) * ncol] for r in range(rows)]
    return [row[c] for c in range(ncol) for row in grid if c < len(row)]


def line_panel(
    ax,
    data: Series,
    styles: dict,
    title: str,
    ylabel: str,
    xlabel: str,
    logx: bool = False,
    ylim: Optional[tuple] = None,
    percent_x: bool = False,
) -> None:
    """Draw one panel; its legend goes between the title and the plot (see finish)."""
    means_all = [m for points in data.values() for _, m, _ in points]
    low = ylim[0] if ylim and ylim[0] is not None else min(means_all)
    high = ylim[1] if ylim and ylim[1] is not None else max(means_all)
    handles, labels = [], []
    for names, points, identical in merge_overlapping(data, list(styles), 0.02 * (high - low)):
        color, marker = styles[names[0]]
        xs = [p[0] for p in points]
        means = [p[1] for p in points]
        cis = [0 if p[2] != p[2] else p[2] for p in points]  # NaN (single seed) -> no band
        ax.fill_between(
            xs, [m - c for m, c in zip(means, cis)], [m + c for m, c in zip(means, cis)],
            color=color, alpha=0.15, linewidth=0,
        )  # fmt: skip
        (line,) = ax.plot(
            xs, means, color=color, linewidth=2, marker=marker, markersize=7.5,
            markeredgecolor=SURFACE, markeredgewidth=1.5, solid_capstyle="round",
            solid_joinstyle="round", zorder=3,
        )  # fmt: skip
        handles.append(line)
        labels.append((" = " if identical else " ≈ ").join(LABELS.get(n, n) for n in names))

    xs = sorted({p[0] for points in data.values() for p in points})
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(xs)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}" if percent_x else f"{v:g}"))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)

    # The legend and title are placed by finish(), once every panel's legend size is known.
    ax.kv_title = title
    ax.kv_legend = (handles, labels) if len(labels) > 1 else ([], [])


def reference(
    ax, value: float, label: str, vertical: bool = False, where: str = "end",
    fontsize: float = 8.5, linewidth: float = 1.5,
) -> None:  # fmt: skip
    """A dashed reference line with its name written beside it.

    ``where`` places the name: for a horizontal line ``end`` (right, above),
    ``start`` (left, above) or ``below`` (right, below); for a vertical line
    ``end`` (top) or ``start`` (bottom).
    """
    kwargs = dict(color=INK_2, linewidth=linewidth, linestyle=(0, (4, 3)), zorder=2)
    text = dict(textcoords="offset points", color=INK_2, fontsize=fontsize)
    if vertical:
        ax.axvline(value, **kwargs)
        top = where != "start"
        ax.annotate(label, (value, 1.0 if top else 0.0), xycoords=("data", "axes fraction"),
                    xytext=(5, -4 if top else 5), ha="left", va="top" if top else "bottom", **text)  # fmt: skip
    else:
        ax.axhline(value, **kwargs)
        left, below = where == "start", where == "below"
        ax.annotate(label, (0.0 if left else 1.0, value), xycoords=("axes fraction", "data"),
                    xytext=(4 if left else -4, -5 if below else 6), ha="left" if left else "right",
                    va="top" if below else "bottom", **text)  # fmt: skip


def _panel_legends(fig) -> None:
    """Give every panel its legend and title, with titles at the same height."""
    panels = [ax for ax in fig.axes if hasattr(ax, "kv_legend")]
    layouts = []
    for ax in panels:
        handles, labels = ax.kv_legend
        ncol = 1 if labels and max(map(len, labels)) > 26 else 2
        layouts.append((ncol, -(-len(labels) // ncol)))
    rows = max((r for _, r in layouts), default=0)
    for ax, (ncol, _) in zip(panels, layouts):
        handles, labels = ax.kv_legend
        if labels:
            # Blank entries fill the bottom rows, so the legend always starts right under the title.
            blanks = rows * ncol - len(labels)
            handles = _row_major(handles, ncol) if blanks == 0 else handles
            labels = _row_major(labels, ncol) if blanks == 0 else labels
            if blanks:
                grid = [(handles + [Line2D([], [], alpha=0)] * blanks)[r * ncol : (r + 1) * ncol] for r in range(rows)]
                text = [(labels + [""] * blanks)[r * ncol : (r + 1) * ncol] for r in range(rows)]
                handles = [row[c] for c in range(ncol) for row in grid]
                labels = [row[c] for c in range(ncol) for row in text]
            ax.legend(
                handles, labels, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=ncol,
                frameon=False, fontsize=9, labelcolor=INK_2, handlelength=2.3, columnspacing=1.4,
                labelspacing=0.35, borderaxespad=0.3,
            )  # fmt: skip
        ax.set_title(ax.kv_title, pad=10 + rows * 14.5)


def finish(fig, title: str, subtitle: str, path: str, legend_rows: int = 0) -> None:
    """Panel legends, title block above the panels, then save."""
    _panel_legends(fig)
    width, height = fig.get_size_inches()
    lines = textwrap.wrap(subtitle, int(width * 13.5))
    fig.suptitle(title, x=0.012, y=1 - 0.08 / height, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.012, 1 - 0.42 / height, "\n".join(lines), ha="left", va="top", fontsize=9.5,
             color=INK_2, linespacing=1.35)  # fmt: skip
    block = 0.50 + 0.19 * len(lines) + 0.30 * legend_rows
    fig.tight_layout(rect=(0, 0, 1, 1 - block / height))
    fig.savefig(path, dpi=200)
    plt.close(fig)


NOTE = "Simulator, mean of {n} seeds, band = 95% confidence interval. Lines joined by = are identical; by ≈, too close to tell apart."


def _seeds(rows: Rows) -> int:
    return len({r["seed"] for r in rows})


# ---------------------------------------------------------------- figures

SIZE = (10.8, 5.6)
MOST = 512 / 576  # coverage when the whole 512-token prefix hits and the 64-token suffix misses


def fig_cache_pressure(rows: Rows, path: str) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=SIZE)
    xl = "Cache capacity (blocks of 16 tokens)"
    line_panel(a, series(rows, tenant("victim", "coverage")), POLICY_STYLE,
               "Victim's prompt tokens served from cache", "Coverage", xl, logx=True, ylim=(0, 1))  # fmt: skip
    reference(a, MOST, "most the victim can reach: 0.89", where="start")
    reference(a, 768, "even share = the victim's\nprefixes (384 blocks)", vertical=True, where="start")
    line_panel(b, series(rows, tenant("victim", "prefill_mean_ms")), POLICY_STYLE,
               "Victim's time to prepare a prompt", "Mean prefill (ms)", xl, logx=True, ylim=(0, 60))  # fmt: skip
    finish(fig, "A shared pool needs several times more cache to protect the victim as well as a quota does",
           "One tenant reuses 12 prefixes (384 blocks); another sends a new prefix on every request at 5x the rate. "
           + NOTE.format(n=_seeds(rows)), path)  # fmt: skip


def fig_noisy_rate(rows: Rows, path: str) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=SIZE)
    xl = "Noisy tenant's request rate (requests/s; the victim sends 2/s)"
    line_panel(a, series(rows, tenant("victim", "coverage")), POLICY_STYLE,
               "Victim's prompt tokens served from cache", "Coverage", xl, logx=True, ylim=(0, 1))  # fmt: skip
    reference(a, MOST, "most the victim can reach: 0.89")
    line_panel(b, series(rows, tenant("victim", "slowdown")), POLICY_STYLE,
               "Victim's slowdown compared with running alone", "Mean prefill, shared / alone", xl,
               logx=True, ylim=(0, 5))  # fmt: skip
    reference(b, 1.0, "no interference", where="below")
    finish(fig, "In a shared pool, interference grows with the neighbour's request rate",
           "Cache of 1024 blocks; the victim reuses 12 prefixes (384 blocks). " + NOTE.format(n=_seeds(rows)),
           path)  # fmt: skip


def fig_prefix_length(rows: Rows, path: str) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=SIZE)
    xl = "Prefix length (tokens)"
    line_panel(a, series(rows, tenant("victim", "prefill_mean_ms")), POLICY_STYLE,
               "Victim's time to prepare a prompt", "Mean prefill (ms)", xl, logx=True, ylim=(0, None))  # fmt: skip
    line_panel(b, series(rows, tenant("victim", "slowdown")), POLICY_STYLE,
               "Victim's slowdown compared with running alone", "Mean prefill, shared / alone", xl,
               logx=True, ylim=(0, None))  # fmt: skip
    reference(b, 1.0, "no interference", where="below")
    finish(fig, "Longer prefixes make every lost cache entry more expensive",
           "Cache sized so the victim's even share is always 4/3 of what its prefixes need; victim 1 request/s, "
           "noisy 3/s. " + NOTE.format(n=_seeds(rows)), path)  # fmt: skip


def fig_heavy_demand(rows: Rows, path: str) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=SIZE)
    blocks = lambda prefixes: prefixes * 32  # noqa: E731  (512-token prefixes, 16-token blocks)
    xl = "Cache the heavy tenant's prefixes need (blocks)"
    line_panel(a, series(rows, tenant("heavy", "coverage"), blocks), POLICY_STYLE,
               "Heavy tenant's prompt tokens served from cache", "Coverage", xl, ylim=(0, 1))  # fmt: skip
    reference(a, 400, "even share: 400", vertical=True, where="start")
    reference(a, MOST, "most it can reach: 0.89")
    line_panel(b, series(rows, tenant("noisy", "usage_blocks"), blocks), POLICY_STYLE,
               "Cache held by the noisy tenant", "Blocks (of 1200)", xl, ylim=(0, 1200))  # fmt: skip
    reference(b, 400, "even share: 400", where="below")
    finish(fig, "Borrowing hands idle capacity to the noisy tenant; fair share gives it to the tenant that reuses",
           "Three tenants on 1200 blocks: heavy (reuses), light (nearly idle, holds about 100 blocks), noisy "
           "(never reuses). " + NOTE.format(n=_seeds(rows)), path)  # fmt: skip


def fig_half_life(rows: Rows, path: str) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    line_panel(ax, series(rows, tenant("heavy", "coverage")), POLICY_STYLE,
               "Heavy tenant's prompt tokens served from cache", "Coverage",
               "Half-life of past cache writes (s)", logx=True, ylim=(0, 1))  # fmt: skip
    reference(ax, MOST, "most it can reach: 0.89")
    finish(fig, "Fair share is insensitive to its half-life in this scenario",
           "Three-tenant scenario; the heavy tenant needs 640 blocks, its even share is 400. "
           + NOTE.format(n=_seeds(rows)), path)  # fmt: skip


def fig_prompt_length(rows: Rows, path: str) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=SIZE)
    xl = "System prompt length (tokens; each quota is 2048 tokens)"
    line_panel(a, series(rows, worst("user", "prefill_mean_ms")), SHARING_STYLE,
               "Worst-off tenant that uses the system prompt", "Mean prefill (ms)", xl, ylim=(0, 32))  # fmt: skip
    line_panel(b, series(rows, tenant("loner", "prefill_mean_ms")), SHARING_STYLE,
               "The tenant that does not use it", "Mean prefill (ms)", xl, ylim=(0, 32))  # fmt: skip
    finish(fig, "Splitting a shared prompt's cost among its users spares both the first payer and the non-user",
           "Fixed quotas of 128 blocks; three tenants start every prompt with the same system prompt, one does "
           "not. " + NOTE.format(n=_seeds(rows)), path)  # fmt: skip


def fig_diverse_tenant(rows: Rows, path: str) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=SIZE)
    xl = "Share of the explorer's requests that bring a new prefix"
    yl = "Hits / tokens that could be reused"
    line_panel(a, series(rows, tenant("explorer", "reuse_efficiency")), POLICY_STYLE,
               "Explorer: reuses 6 prefixes, plus new ones", yl, xl, ylim=(0, 1.02), percent_x=True)  # fmt: skip
    line_panel(b, series(rows, tenant("steady", "reuse_efficiency")), POLICY_STYLE,
               "Steady: only reuses, needs more than half the cache", yl, xl, ylim=(0, 1.02), percent_x=True)  # fmt: skip
    finish(fig, "Fair share moves cache from the tenant that writes more to the one that writes less",
           "Two legitimate tenants on 1024 blocks, same request rate. " + NOTE.format(n=_seeds(rows)), path)  # fmt: skip


def fig_reuse_cost(rows: Rows, path: str) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=SIZE)
    xl = "Share of requests using a prefix common to all tenants"
    line_panel(a, series(rows, tenant(ALL_TENANTS, "coverage")), POLICY_STYLE,
               "Prompt tokens served from cache, all tenants", "Coverage", xl, ylim=(0, 1), percent_x=True)  # fmt: skip
    reference(a, MOST, "most possible: 0.89")
    line_panel(b, series(rows, tenant(ALL_TENANTS, "throughput_rps")), POLICY_STYLE,
               "Request rate the server could sustain", "Requests/s", xl, ylim=(0, None), percent_x=True)  # fmt: skip
    finish(fig, "Reuse isolation is expensive when tenants really do send the same prefixes",
           "Four well-behaved tenants on 1024 blocks; the common prefixes are not registered as public. "
           + NOTE.format(n=_seeds(rows)), path)  # fmt: skip


def fig_latency_percentiles(rows: Rows, path: str) -> None:
    """Median and tail latency for the victim at the baseline setting (1024 blocks)."""
    rows = [r for r in rows if r["x"] == 1024 and r["tenant"] == "victim"]
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
    percentiles = (("p50", "50th"), ("p95", "95th"), ("p99", "99th"))
    step = 0.14
    for ax, (title, stem) in zip(
        axes,
        (("Prefill only (the cache's direct effect)", "prefill"),
         ("Time to first token (prefill plus waiting in the queue)", "ttft")),
    ):  # fmt: skip
        for i, (pct, _) in enumerate(percentiles):
            for j, policy in enumerate(POLICY_NAMES):
                value, ci = mean_ci([r[f"{stem}_{pct}_ms"] for r in rows if r["case"] == policy])
                ax.bar(i + (j - 2.5) * step, value, width=step * 0.86, color=POLICY_STYLE[policy][0], zorder=3,
                       yerr=None if ci != ci else ci, error_kw=dict(ecolor=INK, elinewidth=1, capsize=2))  # fmt: skip
        ax.set_xticks(range(3), [f"{name} percentile" for _, name in percentiles])
        ax.grid(axis="x", visible=False)
        ax.set_title(title, pad=10)
    axes[0].set_ylabel("Milliseconds")
    axes[0].set_ylim(bottom=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=POLICY_STYLE[p][0]) for p in POLICY_NAMES]
    width, height = fig.get_size_inches()
    fig.legend(handles, [LABELS[p] for p in POLICY_NAMES], loc="upper left",
               bbox_to_anchor=(0.008, 1 - 0.88 / height), ncol=6, frameon=False, fontsize=9.5,
               labelcolor=INK_2, borderaxespad=0, handlelength=1.2, columnspacing=1.8)  # fmt: skip
    finish(fig, "Quotas fix the victim's prefill time, but not the time it spends queueing",
           "Victim's latency in the noisy-neighbour scenario with 1024 blocks. Bars are in the order of the "
           f"legend. Simulator, mean of {_seeds(rows)} seeds, error bars = 95% confidence interval.",
           path, legend_rows=1)  # fmt: skip


def fig_real_vs_simulated(rows: Rows, meta: dict, path: str) -> None:
    """Measured latency on a real model next to the simulator's prediction."""
    victim = [r for r in rows if r["tenant"] == "victim"]
    policies = [p for p in POLICY_NAMES if any(r["case"] == p for r in victim)]
    sources = (("measured", "", SLOTS[0]), ("simulated", " (simulated)", SLOTS[1]))
    fig, axes = plt.subplots(1, 2, figsize=SIZE)
    for ax, (title, metric) in zip(
        axes,
        (("Victim's mean time to prepare a prompt", "prefill_mean_ms"),
         ("Victim's 95th-percentile time to first token", "ttft_p95_ms")),
    ):  # fmt: skip
        for j, policy in enumerate(policies):
            for i, (_, suffix, color) in enumerate(sources):
                values = [r[metric] for r in victim if r["case"] == policy + suffix]
                x = j + (i - 0.5) * 0.36
                ax.bar(x, sum(values) / len(values), width=0.32, color=color, zorder=3)
                ax.scatter([x] * len(values), values, s=22, color=INK, edgecolors=SURFACE,
                           linewidths=1, zorder=4)  # fmt: skip
        ax.set_xticks(range(len(policies)), [LABELS[p].replace(" ", "\n").replace("-", "-\n") for p in policies],
                      fontsize=8.5)  # fmt: skip
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Milliseconds")
        ax.set_ylim(bottom=0)
        ax.set_title(title, pad=10)
    width, height = fig.get_size_inches()
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in sources]
    handles.append(Line2D([], [], marker="o", color=INK, markeredgecolor=SURFACE, linestyle="", markersize=6))
    fig.legend(handles, ["measured on the model", "simulator with the fitted cost model", "one seed"],
               loc="upper left", bbox_to_anchor=(0.008, 1 - 0.88 / height), ncol=3, frameon=False,
               fontsize=9.5, labelcolor=INK_2, borderaxespad=0, handlelength=1.2, columnspacing=1.8)  # fmt: skip
    cost = meta["fitted_cost_model"]
    finish(fig, "The simulator reproduces latency measured on a real model once its three costs are fitted",
           f"Noisy-neighbour experiment on {meta['model']} ({meta['weights']} weights, {meta['threads']} CPU "
           f"threads). Fitted costs: {cost['miss_ms_per_token']:.2f} ms per computed token, "
           f"{cost['hit_ms_per_token']:.3f} ms per reused token, {cost['overhead_ms']:.0f} ms per request. "
           f"Bars are means of {meta['seeds']} seeds.", path, legend_rows=1)  # fmt: skip


# ------------------------------------------------ figures for the paper
#
# Compact versions for one column of a two-column page: no title or subtitle in
# the image (the caption carries them), small type, vector output.

COLUMN = 3.33  # inches
PAPER_RC = {
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "axes.titleweight": "normal",
    "xtick.labelsize": 7, "ytick.labelsize": 7, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
    "pdf.fonttype": 42,  # embed real fonts so the text stays sharp and selectable
}  # fmt: skip
SHORT = {"global": "global", "tenant_scoped": "scoped", "fixed_quota": "quota", "borrowing": "borrow",
         "proportional": "prop.", "fair_share": "fair"}  # fmt: skip


def paper_lines(ax, data: Series, styles: dict, ylim: tuple, logx: bool = False,
                percent_x: bool = False, xticks: Optional[Sequence[float]] = None):  # fmt: skip
    """Draw lines for one compact panel; returns (handles, labels) for a legend."""
    handles, labels = [], []
    for names, points, identical in merge_overlapping(data, list(styles), 0.02 * (ylim[1] - ylim[0])):
        color, marker = styles[names[0]]
        xs, means = [p[0] for p in points], [p[1] for p in points]
        cis = [0 if p[2] != p[2] else p[2] for p in points]
        ax.fill_between(xs, [m - c for m, c in zip(means, cis)], [m + c for m, c in zip(means, cis)],
                        color=color, alpha=0.15, linewidth=0)  # fmt: skip
        (line,) = ax.plot(xs, means, color=color, linewidth=1.4, marker=marker, markersize=4.5,
                          markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3)  # fmt: skip
        handles.append(line)
        labels.append((" = " if identical else " ≈ ").join(LABELS.get(n, n) for n in names))
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(xticks if xticks is not None else sorted({p[0] for pts in data.values() for p in pts}))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}" if percent_x else f"{v:g}"))
    ax.grid(axis="x", visible=False)
    ax.set_ylim(*ylim)
    return handles, labels


def _paper_save(fig, path: str) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _legend_above(ax, handles, labels, ncol: int) -> None:
    """A frameless legend just above the plot area, reading row by row."""
    ax.legend(_row_major(handles, ncol), _row_major(labels, ncol), loc="lower left",
              bbox_to_anchor=(-0.02, 1.0), ncol=ncol, frameon=False, labelcolor=INK_2, fontsize=6.5,
              handlelength=2, columnspacing=1.2, labelspacing=0.25, borderaxespad=0.2)  # fmt: skip


def paper_cache_pressure(rows: Rows, path: str) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN, 2.35))
    handles, labels = paper_lines(ax, series(rows, tenant("victim", "coverage")), POLICY_STYLE, (0, 1), logx=True)
    reference(ax, MOST, "maximum: 0.89", where="start", fontsize=6.5, linewidth=0.9)
    ax.set_xlabel("Cache capacity (blocks)")
    ax.set_ylabel("Victim's coverage")
    _legend_above(ax, handles, labels, ncol=1)
    _paper_save(fig, path)


def paper_heavy_demand(rows: Rows, path: str) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN, 2.3))
    handles, labels = paper_lines(ax, series(rows, tenant("heavy", "coverage"), lambda n: n * 32),
                                  POLICY_STYLE, (0, 1))  # fmt: skip
    reference(ax, 400, "even share", vertical=True, where="start", fontsize=6.5, linewidth=0.9)
    ax.set_xlabel("Blocks the heavy tenant's prefixes need")
    ax.set_ylabel("Heavy tenant's coverage")
    _legend_above(ax, handles, labels, ncol=2)
    _paper_save(fig, path)


def paper_diverse_tenant(rows: Rows, path: str) -> None:
    rows = [r for r in rows if r["case"] in ("proportional", "fair_share")]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.0), sharey=True)
    for ax, (name, title) in zip(axes, (("explorer", "Explorer"), ("steady", "Steady"))):
        handles, labels = paper_lines(ax, series(rows, tenant(name, "reuse_efficiency")), POLICY_STYLE,
                                      (0, 1.02), percent_x=True, xticks=(0, 0.2, 0.4, 0.6))  # fmt: skip
        ax.text(0.06, 0.07, title, transform=ax.transAxes, fontweight="bold", color=INK)
        ax.set_xlabel("Explorer's new prefixes")
    axes[0].set_ylabel("Reuse efficiency")
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.92))
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.56, 1.0), ncol=2, frameon=False,
               labelcolor=INK_2, fontsize=6.5, handlelength=2, columnspacing=1.5, borderaxespad=0)  # fmt: skip
    _paper_save(fig, path)


def paper_real(rows: Rows, path: str) -> None:
    victim = [r for r in rows if r["tenant"] == "victim"]
    policies = [p for p in POLICY_NAMES if any(r["case"] == p for r in victim)]
    sources = (("measured", "", SLOTS[0]), ("simulated", " (simulated)", SLOTS[1]))
    fig, ax = plt.subplots(figsize=(COLUMN, 2.0))
    for j, policy in enumerate(policies):
        for i, (_, suffix, color) in enumerate(sources):
            values = [r["prefill_mean_ms"] for r in victim if r["case"] == policy + suffix]
            x = j + (i - 0.5) * 0.36
            ax.bar(x, sum(values) / len(values), width=0.32, color=color, zorder=3)
            ax.scatter([x] * len(values), values, s=6, color=INK, edgecolors=SURFACE, linewidths=0.4, zorder=4)
    ax.set_xticks(range(len(policies)), [SHORT[p] for p in policies])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Victim's mean prefill (ms)")
    ax.set_ylim(0, 215)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in sources]
    handles.append(Line2D([], [], marker="o", color=INK, markeredgecolor=SURFACE, linestyle="", markersize=3))
    ax.legend(handles, ["measured", "simulated", "one seed"], loc="upper right", ncol=3, frameon=False,
              labelcolor=INK_2, fontsize=6.5, handlelength=1.1, columnspacing=1.2, borderaxespad=0.1)  # fmt: skip
    _paper_save(fig, path)


def paper_figures(results: str, out: str) -> None:
    """Write the paper's figures as PDF files into ``out``."""
    os.makedirs(out, exist_ok=True)
    jobs = (("cache_pressure.csv", paper_cache_pressure), ("heavy_demand.csv", paper_heavy_demand),
            ("diverse_tenant.csv", paper_diverse_tenant), (os.path.join("real", "rows.csv"), paper_real))  # fmt: skip
    with plt.rc_context(PAPER_RC):
        for source, draw in jobs:
            target = os.path.join(out, draw.__name__.removeprefix("paper_") + ".pdf")
            draw(load(os.path.join(results, source)), target)
            print(f"wrote {target}")


# (results file, figure function, figure file)
FIGURES = (
    ("cache_pressure", fig_cache_pressure, "cache_pressure.png"),
    ("cache_pressure", fig_latency_percentiles, "latency_percentiles.png"),
    ("noisy_rate", fig_noisy_rate, "noisy_rate.png"),
    ("prefix_length", fig_prefix_length, "prefix_length.png"),
    ("heavy_demand", fig_heavy_demand, "heavy_demand.png"),
    ("half_life", fig_half_life, "half_life.png"),
    ("prompt_length", fig_prompt_length, "prompt_length.png"),
    ("diverse_tenant", fig_diverse_tenant, "diverse_tenant.png"),
    ("reuse_cost", fig_reuse_cost, "reuse_cost.png"),
)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Draw figures from sweep results.")
    parser.add_argument("--results", default="results", help="directory holding the sweep CSV files")
    parser.add_argument("--out", default=None, help="directory for figures (default: <results>/figures)")
    parser.add_argument("--paper", action="store_true",
                        help="write the report's compact single-column figures (default: report/figures)")  # fmt: skip
    args = parser.parse_args(argv)
    if args.paper:
        paper_figures(args.results, args.out or os.path.join("report", "figures"))
        return 0
    out = args.out or os.path.join(args.results, "figures")
    os.makedirs(out, exist_ok=True)
    for name, draw, filename in FIGURES:
        source = os.path.join(args.results, f"{name}.csv")
        if not os.path.exists(source):
            print(f"skipping {filename}: {source} not found")
            continue
        draw(load(source), os.path.join(out, filename))
        print(f"wrote {os.path.join(out, filename)}")
    real_rows, real_meta = (os.path.join(args.results, "real", name) for name in ("rows.csv", "meta.json"))
    if os.path.exists(real_rows) and os.path.exists(real_meta):
        with open(real_meta) as f:
            fig_real_vs_simulated(load(real_rows), json.load(f), os.path.join(out, "real_vs_simulated.png"))
        print(f"wrote {os.path.join(out, 'real_vs_simulated.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
