"""Sweep runner and figure helpers."""

import math

import pytest

from kvcache.experiments import write_csv
from kvcache.sweeps import SWEEPS, _run_point, main


def test_every_sweep_builds_a_scenario_for_each_value():
    for sweep in SWEEPS.values():
        assert sweep.values
        for x in sweep.values:
            scenario = sweep.make(x)
            assert scenario.cases
            assert scenario.workload(0).tenants


def test_a_sweep_point_is_tagged_with_its_sweep_and_value():
    rows = _run_point("reuse_cost", 0.5, seed=0)
    assert rows
    assert {r["sweep"] for r in rows} == {"reuse_cost"}
    assert {r["x"] for r in rows} == {0.5}
    assert {r["seed"] for r in rows} == {0}


def test_sweep_points_are_reproducible():
    def comparable(rows):  # NaN never equals itself, so replace it before comparing
        return [{k: None if isinstance(v, float) and math.isnan(v) else v for k, v in r.items()} for r in rows]

    first, second = _run_point("reuse_cost", 0.5, seed=1), _run_point("reuse_cost", 0.5, seed=1)
    assert comparable(first) == comparable(second)


def test_cli_lists_sweeps(capsys):
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in SWEEPS)


# ------------------------------------------------------------------ figures

plots = pytest.importorskip("kvcache.plots", reason="matplotlib is not installed")


def fake_rows():
    """Two cases that coincide, one that is close, one that is far, over two seeds."""
    values = {"a": (0.50, 0.60), "b": (0.50, 0.60), "c": (0.505, 0.605), "d": (0.10, 0.90)}
    rows = []
    for case, ys in values.items():
        for x, y in zip((1.0, 2.0), ys):
            for seed, noise in ((0, -0.01), (1, 0.01)):
                rows.append(
                    {"sweep": "s", "scenario": "s", "case": case, "tenant": "t", "x": x, "seed": seed,
                     "coverage": y + noise}
                )  # fmt: skip
    return rows


def test_series_averages_over_seeds():
    data = plots.series(fake_rows(), plots.tenant("t", "coverage"))
    xs, means, cis = zip(*data["d"])
    assert xs == (1.0, 2.0)
    assert means == pytest.approx((0.10, 0.90))
    assert all(ci > 0 for ci in cis)


def test_coinciding_lines_are_merged_and_said_to_be_identical_or_close():
    data = plots.series(fake_rows(), plots.tenant("t", "coverage"))
    groups = plots.merge_overlapping(data, ["a", "b", "c", "d"], tolerance=0.01)
    assert [(names, identical) for names, _, identical in groups] == [
        (["a", "b", "c"], False),
        (["d"], True),
    ]
    exact = plots.merge_overlapping(data, ["a", "b", "d"], tolerance=0.01)
    assert [(names, identical) for names, _, identical in exact] == [(["a", "b"], True), (["d"], True)]


def test_worst_picks_the_largest_value_among_matching_tenants():
    rows = [{"tenant": "user1", "m": 1.0}, {"tenant": "user2", "m": 3.0}, {"tenant": "loner", "m": 9.0}]
    assert plots.worst("user", "m")(rows) == 3.0


def test_csv_round_trip_and_a_figure_can_be_drawn(tmp_path):
    rows = _run_point("reuse_cost", 0.0, seed=0) + _run_point("reuse_cost", 1.0, seed=0)
    source = tmp_path / "reuse_cost.csv"
    write_csv(rows, str(source))
    loaded = plots.load(str(source))
    assert len(loaded) == len(rows)
    assert loaded[0]["x"] == 0.0 and isinstance(loaded[0]["coverage"], float)
    assert any(math.isnan(r["slowdown"]) for r in loaded if "slowdown" in r)

    figure = tmp_path / "reuse_cost.png"
    plots.fig_reuse_cost(loaded, str(figure))
    assert figure.stat().st_size > 10_000
