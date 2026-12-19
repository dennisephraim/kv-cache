"""The trace-driven simulator and the experiment runner."""

import math

import pytest

from kvcache import PUBLIC_ACCOUNT, POLICY_NAMES
from kvcache.experiments import (
    ALL_TENANTS,
    SCENARIOS,
    format_report,
    main,
    mean_ci,
    noisy_neighbor,
    run_scenario,
    summarize,
    write_csv,
)
from kvcache.sim import CacheConfig, CostModel, build_cache, percentile, simulate, simulate_policy
from kvcache.workload import Workload, benign, noisy

COST = CostModel(miss_ms_per_token=0.1, hit_ms_per_token=0.0, overhead_ms=1.0)


def pair(seed=0, duration=60, noisy_rate=10.0):
    return Workload(
        (benign("victim", 2.0, prefix_count=6), noisy("noisy", noisy_rate)), duration=duration, seed=seed
    )


def run(policy, workload=None, capacity=512, **kw):
    workload = workload or pair()
    return simulate(workload, build_cache(policy, workload, CacheConfig(capacity)), COST, **kw)


# --------------------------------------------------------------- cost model


def test_cost_model_adds_up():
    cost = CostModel(miss_ms_per_token=0.5, hit_ms_per_token=0.01, overhead_ms=3.0)
    assert cost.prefill_ms(hit_tokens=100, miss_tokens=20) == pytest.approx(3.0 + 10.0 + 1.0)


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10], 99) == 10
    assert math.isnan(percentile([], 50))


def test_all_miss_tenant_pays_full_price_for_every_prompt():
    result = run("tenant_scoped", Workload((noisy("noisy", 5.0),), duration=30, seed=0), queue=False)
    m = result.tenants["noisy"]
    assert m.coverage == 0
    assert all(p == pytest.approx(1.0 + 576 * 0.1) for p in m.prefill_ms)
    assert m.ttft_ms == m.prefill_ms  # nothing waits when queueing is off


def test_benign_tenant_alone_reuses_all_it_can():
    result = run("tenant_scoped", Workload((benign("a", 5.0, prefix_count=4),), duration=120, seed=0), warmup=30)
    m = result.tenants["a"]
    assert m.reuse_efficiency == pytest.approx(1.0)
    assert m.coverage == pytest.approx(512 / 576)


def test_queueing_only_adds_waiting_time():
    result = run("tenant_scoped")
    for m in result.tenants.values():
        assert all(ttft >= prefill for ttft, prefill in zip(m.ttft_ms, m.prefill_ms))
    assert any(t > p for m in result.tenants.values() for t, p in zip(m.ttft_ms, m.prefill_ms))


def test_warmup_requests_are_not_measured():
    full, late = run("tenant_scoped"), run("tenant_scoped", warmup=30)
    assert 0 < late.requests < full.requests
    assert late.measured_seconds == 30


def test_simulation_is_reproducible():
    a, b = run("fair_share"), run("fair_share")
    assert a.tenants["victim"].ttft_ms == b.tenants["victim"].ttft_ms
    assert a.utilization == b.utilization


# ------------------------------------------------------- policy behaviour


def test_noisy_neighbour_hurts_in_a_shared_pool_but_not_with_quotas():
    shared_pool = run("tenant_scoped", warmup=20).tenants["victim"]
    quota = run("fixed_quota", warmup=20).tenants["victim"]
    assert shared_pool.evicted_by_others > 0
    assert quota.evicted_by_others == 0
    assert quota.coverage > shared_pool.coverage + 0.2


def test_fixed_quota_tenant_is_unaffected_by_others():
    workload = pair()
    shared, solo = simulate_policy("fixed_quota", workload, CacheConfig(512), COST)
    assert shared.tenants["victim"].prefill_ms == solo["victim"].tenants["victim"].prefill_ms


def test_fixed_quota_leaves_capacity_unused_when_a_tenant_is_idle():
    workload = Workload((benign("small", 1.0, prefix_count=1, suffix_tokens=0), noisy("noisy", 10.0)), duration=60, seed=0)
    assert run("fixed_quota", workload, warmup=20).utilization < 0.6
    assert run("borrowing", workload, warmup=20).utilization > 0.99


def test_only_the_global_policy_reuses_unregistered_prefixes_across_tenants():
    workload = Workload(
        tuple(benign(f"t{i}", 3.0, common_prob=1.0) for i in range(4)),
        duration=60,
        common_count=8,
        seed=0,
    )
    # 8 common prefixes of 32 blocks fit once (256) but not once per tenant (1024).
    assert run("global", workload, capacity=400, warmup=20).coverage > 0.85
    assert run("tenant_scoped", workload, capacity=400, warmup=20).coverage < 0.6


def test_solo_baseline_keeps_the_tenants_share():
    workload = pair()
    cache = build_cache("fixed_quota", workload, CacheConfig(512))
    assert cache.policy.quotas == {"victim": 256, "noisy": 256}


def test_shared_pool_is_sized_to_the_public_prompt():
    workload = Workload((benign("a", 1.0), benign("b", 1.0)), duration=10, public_tokens=160, seed=0)
    cache = build_cache("fixed_quota", workload, CacheConfig(100, sharing="shared_pool"))
    assert cache.policy.quotas == {"a": 45, "b": 45, PUBLIC_ACCOUNT: 10}
    cache = build_cache("fixed_quota", workload, CacheConfig(100, register_public=False))
    assert cache.policy.quotas == {"a": 50, "b": 50}


# ------------------------------------------------------- experiment runner


def test_mean_and_confidence_interval():
    value, ci = mean_ci([1.0, 2.0, 3.0])
    assert value == 2.0
    assert ci == pytest.approx(4.303 * 1.0 / math.sqrt(3))
    assert mean_ci([5.0]) == (5.0, pytest.approx(math.nan, nan_ok=True))


def test_scenario_produces_a_row_per_seed_case_and_tenant(tmp_path):
    scenario = noisy_neighbor(capacity_blocks=256, duration=100.0)
    rows = run_scenario(scenario, seeds=[0, 1])
    assert len(rows) == 2 * len(POLICY_NAMES) * 3  # two tenants plus the whole-system row
    assert {r["tenant"] for r in rows} == {"victim", "noisy", ALL_TENANTS}

    summaries = summarize(rows)
    by_key = {(s["case"], s["tenant"]): s for s in summaries}
    assert by_key[("fixed_quota", "victim")]["slowdown"] == pytest.approx(1.0)
    assert by_key[("tenant_scoped", "victim")]["slowdown"] > 1.5
    assert by_key[("fixed_quota", "victim")]["seeds"] == 2

    report = format_report(summaries)
    assert all(name in report for name in POLICY_NAMES)

    path = tmp_path / "rows.csv"
    write_csv(rows, str(path))
    assert len(path.read_text().splitlines()) == len(rows) + 1


def test_every_scenario_can_be_built():
    for factory in SCENARIOS.values():
        scenario = factory()
        workload = scenario.workload(0)
        for case in scenario.cases:
            build_cache(case.policy, workload, case.config)


def test_cli_lists_scenarios(capsys):
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in SCENARIOS)
