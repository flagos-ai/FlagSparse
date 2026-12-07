"""Quality sweeps and adaptive variants must never create misleading speedups."""

import json

import pytest

from applications.pagerank.results import aggregate, append_jsonl, pair_summaries, summarize


def records(case, *, epsilon=1e-6, alpha=.85, policy=None, precision="fp32", run="run", ms=10., **extra):
    policy = policy or {"kind": "fixed"}
    return [dict(kind="solve", run_id=run, case_id=case, comparison_key="common-key",
                 epsilon_l1=epsilon, alpha=alpha, graph_id="tiny", query_hash="queries",
                 backend="flagsparse", device="cuda:0", operator="spmm", algorithm="csr_row_panel",
                 precision=precision, policy_kind=policy["kind"], policy=policy, scale=1., batch_size=8,
                 repeat=i, expected_repeats=2, code_stable=True, status="PASS", solve_wall_ms=ms,
                 iterations=20, l1_error_max=epsilon/2, max_rho_l1=(1-alpha)*epsilon/2,
                 mass_error_max=epsilon/3, **extra) for i in range(2)]


def case(summaries, name):
    return next(r for r in summaries if r["case_id"] == name)


@pytest.mark.parametrize("change", [{"epsilon": 1e-3}, {"alpha": .9}])
def test_explicit_quality_fields_prevent_pairing_even_with_reused_key(change):
    rows = records("base") + records("method", precision="fp16_fp32", **change)
    row = case(pair_summaries(aggregate(rows)), "method")
    assert row["speedup"] is None
    assert row["comparison_reason"] == "no eligible baseline"


def test_each_quality_target_uses_its_own_float_and_double_baseline():
    rows = (records("strict32", ms=10) + records("strict64", precision="fp64", ms=20)
            + records("strict_mixed", precision="fp16_fp32", ms=5)
            + records("loose32", epsilon=1e-3, ms=4)
            + records("loose64", epsilon=1e-3, precision="fp64", ms=8)
            + records("loose_mixed", epsilon=1e-3, precision="fp16_fp32", ms=2))
    summaries = aggregate(rows)
    pair_summaries(summaries)
    assert case(summaries, "strict_mixed")["baseline_case"] == "strict32"
    assert case(summaries, "loose_mixed")["baseline_case"] == "loose32"
    assert case(summaries, "loose_mixed")["speedup"] == 2
    pair_summaries(summaries, baseline_precision="fp64")
    assert case(summaries, "strict_mixed")["baseline_case"] == "strict64"
    assert case(summaries, "loose_mixed")["baseline_case"] == "loose64"
    assert case(summaries, "strict_mixed")["speedup"] == 4


@pytest.mark.parametrize("field,value", [
    ("epsilon_l1", 1e-3), ("alpha", .9), ("comparison_key", "different"),
    ("policy", {"kind": "adaptive_cost", "probe_strategy": "cached"}),
    ("adaptive_probe_strategy", "cached"), ("precision", "fp64"),
])
def test_inconsistent_repeats_are_not_aggregated_into_an_eligible_method(field, value):
    rows = records("mixed-up")
    rows[-1][field] = value
    row = aggregate(rows)[0]
    assert not row["eligible"]
    assert field in row["inconsistent_fields"]
    assert row["failure_class"] == "incomplete_or_inconsistent"


def test_same_policy_legacy_and_cached_can_be_compared_explicitly():
    rows = records("legacy", policy={"kind": "adaptive_cost"}, precision="fp64", run="legacy", ms=30)
    rows += records("cached", policy={"kind": "adaptive_cost", "probe_strategy": "cached"},
                    precision="fp64", run="cached", ms=10)
    summaries = pair_summaries(aggregate(rows), baseline_precision="fp64", baseline_policy="adaptive_cost",
                               baseline_probe_strategy="legacy")
    row = case(summaries, "cached")
    assert row["speedup"] == 3 and row["baseline_case"] == "legacy"
    assert row["baseline_probe_strategy"] == "legacy"
    assert row["policy_variant"] == "adaptive_cost:cached"
    assert case(summaries, "legacy")["policy_variant"] == "adaptive_cost:legacy"


def test_variant_selector_does_not_pick_an_ambiguous_baseline():
    rows = records("legacy1", policy={"kind": "adaptive_error"}, precision="fp64", run="a")
    rows += records("legacy2", policy={"kind": "adaptive_error"}, precision="fp64", run="b")
    rows += records("cached", policy={"kind": "adaptive_error", "probe_strategy": "cached"},
                    precision="fp64", run="c")
    row = case(pair_summaries(aggregate(rows), baseline_precision="fp64", baseline_policy="adaptive_error",
                              baseline_probe_strategy="legacy"), "cached")
    assert row["speedup"] is None and row["comparison_reason"] == "ambiguous baseline"


def test_switch_schedules_remain_distinct_and_readable():
    fp32 = {"kind": "fixed_switch", "start_precision": "fp32",
            "switches": [{"after_iterations": 40, "precision": "fp64"}]}
    fp16 = {"kind": "fixed_switch", "start_precision": "fp16_fp32", "switches": [
        {"after_iterations": 10, "precision": "fp32"}, {"after_iterations": 40, "precision": "fp64"}]}
    summaries = aggregate(records("float_tail", policy=fp32) + records("half_tail", policy=fp16, precision="fp16_fp32"))
    assert case(summaries, "float_tail")["policy_variant"] == "fixed_switch:fp32@0->fp64@40"
    assert case(summaries, "half_tail")["policy_variant"] == "fixed_switch:fp16_fp32@0->fp32@10->fp64@40"
    assert len({r["policy_identity"] for r in summaries}) == 2


@pytest.mark.parametrize("status,expected", [
    ("MAX_ITER", "numerical"), ("QUALITY_FAIL", "numerical"), ("NONFINITE", "numerical"),
    ("ERROR", "execution"), ("OOM", "execution"), ("UNSUPPORTED", "unsupported"),
])
def test_failure_category_and_observed_error_are_available_without_a_speedup(status, expected):
    rows = records("failed")
    rows[0].update(status=status, max_rho_l1=1e-3, l1_error_max=1e-2)
    row = pair_summaries(aggregate(rows))[0]
    assert row["failure_class"] == expected and row["speedup"] is None
    assert row["max_observed_rho_l1"] == 1e-3
    assert row["max_observed_l1_error"] == 1e-2


def test_probe_overhead_counters_are_preserved_and_not_subtracted_from_wall_time():
    rows = records("cached", policy={"kind": "adaptive_cost", "probe_strategy": "cached"}, precision="fp64",
                   adaptive_profile_ms=2., adaptive_decision_count=4, adaptive_full_search_count=2,
                   adaptive_guard_only_count=2, adaptive_guard_escalation_count=1,
                   adaptive_probe_step_count=16, adaptive_timed_probe_step_count=8,
                   adaptive_reference_reuse_count=4)
    row = aggregate(rows)[0]
    assert row["median_solve_ms"] == 10.
    assert row["median_adaptive_profile_fraction"] == .2
    for suffix, expected in [("full_search_count", 2), ("guard_only_count", 2), ("guard_escalation_count", 1),
                             ("probe_step_count", 16), ("timed_probe_step_count", 8), ("reference_reuse_count", 4)]:
        assert row[f"median_adaptive_{suffix}"] == expected
    assert row["residual_threshold"] == pytest.approx(1.5e-7)


def test_summary_artifacts_expose_target_variant_and_baseline(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    rows = records("legacy", policy={"kind": "adaptive_error"}, precision="fp64", run="a")
    rows += records("cached", policy={"kind": "adaptive_error", "probe_strategy": "cached"}, precision="fp64", run="b")
    for row in rows:
        append_jsonl(source / "application.jsonl", row)
    out = tmp_path / "output"
    summarize(source, out, baseline_precision="fp64", baseline_policy="adaptive_error", baseline_probe_strategy="legacy")
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "Epsilon L1" in text and "adaptive_error:cached" in text
    assert "probe_strategy=legacy" in text
    payload = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert case(payload["cases"], "cached")["baseline_probe_strategy"] == "legacy"


@pytest.mark.parametrize("strategy,policy", [("unknown", "adaptive_cost"), ("cached", "fixed")])
def test_invalid_baseline_strategy_is_rejected(strategy, policy):
    with pytest.raises(ValueError, match="baseline.*strategy"):
        pair_summaries([], baseline_policy=policy, baseline_probe_strategy=strategy)
