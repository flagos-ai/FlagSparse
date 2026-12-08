"""Ranking quality, query coverage and like-for-like timing determine speedup."""

from copy import deepcopy
import json

import pytest

from applications.pagerank.results import aggregate, append_jsonl, pair_summaries, summarize


def records(case, *, precision="fp32", query_ms=10., solve_ms=3., **changes):
    result = []
    for repeat in range(2):
        row = dict(kind="solve", goal="ranking", run_id="run", case_id=case,
            comparison_key="same-problem", graph_id="graph", graph_hash="graph-hash", query_hash="query-hash",
            backend="flagsparse", device="cuda:0", operator="spmm", algorithm="csr_row_panel",
            precision=precision, policy_kind="fixed", policy={"kind": "fixed"}, scale=1., batch_size=2,
            alpha=.85, epsilon_l1=1e-6, repeat=repeat, expected_repeats=2, code_stable=True, code_identity="code-hash",
            max_iter=500, check_every=5, ranking_protocol_id="protocol-hash", candidate_mask_hash="mask-hash",
            reference_id="reference-hash", ranking_stop_rule_id="stop-hash",
            rank_timing_contract="query_materialization_to_host_topk_v1",
            ranking_protocol=dict(k=100, min_recall=.99, min_ndcg=.99, stable_checks=3, exclude_seeds=True),
            status="PASS", solver_status="MAX_ITER", execution_status="OK", ranking_quality="PASS", numerical_quality="FAIL",
            termination_reason="RANK_RULE", stopped_before_budget=True, ranking_quality_by_column=["PASS", "PASS"],
            recall_tie_at_k_by_column=[1., .99], ndcg_ref_at_k_by_column=[1., .995],
            rank_query_wall_ms=query_ms, rank_solve_wall_ms=solve_ms, solve_wall_ms=solve_ms,
            rank_check_ms=1., rank_confirm_ms=.5, output_transfer_ms=.25, iterations=25,
            adaptive_profile_ms=.5, l1_error_max=.01, max_rho_l1=.001, mass_error_max=.0001)
        row.update(deepcopy(changes))
        result.append(row)
    return result


def case(summaries, name):
    return next(row for row in summaries if row["case_id"] == name)


def test_ranking_pass_is_independent_of_numerical_convergence_and_uses_full_query_time():
    rows = records("float", query_ms=12, solve_ms=2, status="MAX_ITER")
    rows += records("mixed", precision="fp16_fp32", query_ms=6, solve_ms=1.5, epsilon_l1=1e-3)
    result = case(pair_summaries(aggregate(rows)), "mixed")
    assert result["eligible"] and result["speedup"] == 2
    assert result["median_comparison_ms"] == 6 and result["median_solve_ms"] == 1.5
    assert result["comparison_time_field"] == "rank_query_wall_ms"
    assert result["numerical_status_counts"] == {"FAIL": 2}
    assert result["max_observed_l1_error"] == .01
    assert result["median_adaptive_profile_ms"] == .5  # Included in full timing, never subtracted.


@pytest.mark.parametrize("change", [
    {"ranking_quality_by_column": ["PASS", "FAIL"]},
    {"ranking_quality_by_column": ["PASS"]}, {"ranking_quality_by_column": None},
    {"recall_tie_at_k_by_column": [1., .98]}, {"ndcg_ref_at_k_by_column": [1., .98]},
    {"recall_tie_at_k_by_column": [1.]}, {"ndcg_ref_at_k_by_column": [1., float("nan")]},
    {"ndcg_ref_at_k_by_column": [1., True]}, {"recall_tie_at_k_by_column": [1., 1.01]},
    {"ranking_protocol": None}, {"ranking_protocol": {"min_recall": float("inf"), "min_ndcg": .99}},
    {"ranking_protocol": {"min_recall": .99}}, {"ranking_protocol": {"min_recall": 0., "min_ndcg": .99}},
    {"rank_query_wall_ms": 0}, {"rank_query_wall_ms": float("nan")},
    {"rank_query_wall_ms": True}, {"code_stable": False}, {"execution_status": "ERROR"},
])
def test_incomplete_or_contradictory_rank_evidence_never_receives_speedup(change):
    rows = records("base") + records("candidate", precision="fp16_fp32", **change)
    result = case(pair_summaries(aggregate(rows)), "candidate")
    assert not result["eligible"] and result["speedup"] is None


@pytest.mark.parametrize("field,value", [
    ("ranking_protocol_id", "other"), ("candidate_mask_hash", "other"), ("reference_id", "other"),
    ("ranking_stop_rule_id", "other"), ("rank_timing_contract", "kernel-only"),
    ("graph_hash", "other"), ("query_hash", "other"), ("code_identity", "other"),
    ("max_iter", 200), ("check_every", 10), ("alpha", .9),
    ("ranking_protocol", dict(k=100, min_recall=.98, min_ndcg=.99, stable_checks=3, exclude_seeds=True)),
])
def test_reused_comparison_key_cannot_pair_different_protocols_or_environments(field, value):
    rows = records("base") + records("candidate", precision="fp16_fp32", **{field: value})
    result = case(pair_summaries(aggregate(rows)), "candidate")
    assert result["eligible"] and result["speedup"] is None
    assert result["comparison_reason"] == "no eligible baseline"


@pytest.mark.parametrize("field", ["ranking_protocol", "reference_id", "candidate_mask_hash", "ranking_stop_rule_id",
                                  "rank_timing_contract", "code_identity", "max_iter", "check_every"])
def test_each_repetition_must_have_the_same_full_protocol(field):
    rows = records("candidate")
    rows[-1][field] = {**rows[-1][field], "stable_checks": 4} if field == "ranking_protocol" else "changed"
    result = aggregate(rows)[0]
    assert not result["eligible"] and field in result["inconsistent_fields"]


@pytest.mark.parametrize("field", ["ranking_protocol_id", "candidate_mask_hash", "reference_id",
                                  "ranking_stop_rule_id", "rank_timing_contract", "code_identity"])
def test_missing_required_identity_is_not_eligible(field):
    assert not aggregate(records("case", **{field: None}))[0]["eligible"]


def test_missing_repetition_remains_in_registered_query_coverage():
    result = aggregate(records("case")[:1])[0]
    assert not result["eligible"]
    assert result["registered_query_count"] == 4 and result["observed_query_count"] == 2
    assert result["query_pass_rate"] == .5 and result["missing_query_records"] == 2


@pytest.mark.parametrize("repeat,duplicate,invalid", [(0, 1, 0), (True, 0, 1), (-1, 0, 1), (2, 0, 1)])
def test_duplicate_and_invalid_repeat_indices_cannot_create_complete_coverage(repeat, duplicate, invalid):
    rows = records("case")
    rows[1]["repeat"] = repeat
    result = aggregate(rows)[0]
    assert not result["eligible"] and result["query_pass_rate"] < 1
    assert result["duplicate_repeat_records"] == duplicate and result["invalid_repeat_records"] == invalid


def test_query_coverage_and_false_stops_include_failures_and_unassessed_queries():
    rows = records("case")
    rows[0].update(ranking_quality="FAIL", ranking_quality_by_column=["PASS", "FAIL"],
                   recall_tie_at_k_by_column=[1., .8])
    rows[1].update(termination_reason="MAX_ITER", stopped_before_budget=False,
                   ranking_quality="NOT_APPLICABLE", ranking_quality_by_column=["PASS", "NOT_APPLICABLE"])
    result = aggregate(rows)[0]
    assert not result["eligible"] and result["failure_class"] == "ranking"
    assert (result["registered_query_count"], result["observed_query_count"], result["passed_query_count"],
            result["failed_query_count"], result["unassessed_query_count"]) == (4, 4, 2, 1, 1)
    assert result["query_pass_rate"] == .5
    assert result["rule_returned_query_count"] == 2 and result["false_stop_query_count"] == 1
    assert result["false_stop_rate"] == .5 and result["early_returned_query_count"] == 2
    assert result["budget_returned_query_count"] == 2 and result["budget_passed_query_count"] == 1
    assert result["worst_recall_tie_at_k"] == .8


def test_rule_at_budget_boundary_is_not_counted_as_early_return():
    rows = records("case")
    rows[1].update(iterations=500, stopped_before_budget=False)
    result = aggregate(rows)[0]
    assert result["eligible"] and result["rule_returned_query_count"] == 4
    assert result["early_returned_query_count"] == result["early_passed_query_count"] == 2
    assert result["budget_boundary_rule_query_count"] == 2


def test_budget_return_can_pass_ranking_without_becoming_early_stop():
    result = aggregate(records("case", termination_reason="MAX_ITER", stopped_before_budget=False, iterations=500))[0]
    assert result["eligible"] and result["budget_passed_query_count"] == 4
    assert result["early_returned_query_count"] == result["rule_returned_query_count"] == 0
    assert result["false_stop_rate"] is None


@pytest.mark.parametrize("quality", ["NOT_APPLICABLE", "REFERENCE_INVALID", "REFERENCE_AMBIGUOUS", "NOT_EVALUATED"])
def test_unassessed_reference_or_queries_are_not_execution_errors(quality):
    result = aggregate(records("case", ranking_quality=quality, ranking_quality_by_column=[quality, quality]))[0]
    assert result["failure_class"] == "ranking_unassessed" and not result["eligible"]
    assert result["unassessed_query_count"] == 4 and result["query_pass_rate"] == 0


def test_ranking_and_numerical_rows_never_pair_even_if_the_key_is_reused():
    rows = records("numeric", goal="numerical") + records("rank", precision="fp16_fp32")
    result = case(pair_summaries(aggregate(rows)), "rank")
    assert result["eligible"] and result["speedup"] is None


def test_cached_rank_cost_can_be_compared_to_cached_residual_cost():
    rows = records("residual", precision="fp64", query_ms=20, run_id="residual-run", policy_kind="adaptive_cost",
                   policy={"kind": "adaptive_cost", "probe_strategy": "cached"})
    rows += records("rank", precision="fp64", query_ms=10, run_id="rank-run", policy_kind="adaptive_rank_cost",
                    policy={"kind": "adaptive_rank_cost", "probe_strategy": "cached"})
    result = case(pair_summaries(aggregate(rows), baseline_precision="fp64", baseline_policy="adaptive_cost",
                                 baseline_probe_strategy="cached"), "rank")
    assert result["speedup"] == 2 and result["baseline_case"] == "residual"
    assert result["policy_variant"] == "adaptive_rank_cost:cached"


def test_ranking_summary_artifacts_preserve_protocol_coverage_and_timing(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    for row in records("base", query_ms=12) + records("mixed", precision="fp16_fp32", query_ms=6):
        append_jsonl(source / "application.jsonl", row)
    out = tmp_path / "summary"
    summarize(source, out)
    payload = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    result = case(payload["cases"], "mixed")
    assert result["speedup"] == 2 and result["ranking_protocol"]["min_recall"] == .99
    assert result["registered_query_count"] == result["passed_query_count"] == 4
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "rank_query_wall_ms" in text and "Worst recall" in text and "4/4" in text
    assert "independent of numerical convergence" in text
    assert (out / "summary.csv").is_file()
