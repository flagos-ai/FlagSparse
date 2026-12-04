"""Result comparisons must retain failures and require comparable complete runs."""

import json
import math

import numpy as np
import pytest

from applications.pagerank.results import (
    aggregate, append_jsonl, create_output, pair_summaries, summarize, write_json,
)


def records(case, *, precision="fp32", run="run1", key="same-problem-quality-environment",
            milliseconds=10.0, repeats=3, expected=3, algorithm="auto"):
    return [dict(kind="solve", run_id=run, case_id=case, comparison_key=key,
                 graph_id="tiny", query_hash="queries", backend="flagsparse", device="cuda:0",
                 operator="spmv", algorithm=algorithm, precision=precision, policy_kind="fixed",
                 scale=1., batch_size=1, evidence="target_gpu", repeat=i, expected_repeats=expected,
                 status="PASS", solve_wall_ms=milliseconds, iterations=4, l1_error_max=1e-8)
            for i in range(repeats)]


def by_case(summaries, case, run="run1"):
    return next(row for row in summaries if row["case_id"] == case and row["run_id"] == run)


@pytest.mark.parametrize("failure", ["ERROR", "QUALITY_FAIL", "MAX_ITER", "NONFINITE", "OOM", "UNSUPPORTED"])
def test_one_failed_repetition_prevents_method_speedup(failure):
    method = records("method", precision="fp16_fp32", milliseconds=5.)
    method[1]["status"] = failure
    summaries = pair_summaries(aggregate(records("baseline") + method))
    row = by_case(summaries, "method")
    assert row["speedup"] is None
    assert row["eligible"] is False
    assert row["status_counts"][failure] == 1
    assert row["attempted"] == 3 and row["passed"] == 2


def test_failed_baseline_does_not_produce_speedup():
    baseline = records("baseline")
    baseline[0]["status"] = "QUALITY_FAIL"
    summaries = pair_summaries(aggregate(baseline + records("method", precision="fp16_fp32")))
    assert by_case(summaries, "method")["speedup"] is None


@pytest.mark.parametrize("incomplete", ["missing", "duplicate", "extra"])
def test_incomplete_or_duplicate_repetitions_do_not_receive_speedup(incomplete):
    method = records("method", precision="fp16_fp32")
    if incomplete == "missing":
        method.pop()
    elif incomplete == "duplicate":
        method[-1]["repeat"] = 0
    else:
        method.append(dict(method[-1], repeat=3))
    summaries = pair_summaries(aggregate(records("baseline") + method))
    assert by_case(summaries, "method")["eligible"] is False
    assert by_case(summaries, "method")["speedup"] is None


def test_different_comparison_keys_cannot_pair():
    summaries = pair_summaries(aggregate(records("baseline", key="device-A") +
                                         records("method", precision="fp16_fp32", key="device-B")))
    row = by_case(summaries, "method")
    assert row["speedup"] is None and row["comparison_reason"] == "no eligible baseline"


def test_ambiguous_cross_run_baselines_are_rejected():
    rows = (records("base-a", run="run-a", milliseconds=10.) +
            records("base-b", run="run-b", milliseconds=100.) +
            records("method", run="test-run", precision="fp16_fp32", milliseconds=5.))
    row = by_case(pair_summaries(aggregate(rows)), "method", "test-run")
    assert row["speedup"] is None and row["comparison_reason"] == "ambiguous baseline"


def test_same_run_baseline_is_preferred_over_other_runs():
    rows = (records("local", milliseconds=20.) + records("remote", run="other", milliseconds=100.) +
            records("method", precision="fp16_fp32", milliseconds=5.))
    row = by_case(pair_summaries(aggregate(rows)), "method")
    assert row["speedup"] == 4.
    assert row["baseline_case"] == "local"


def test_two_baselines_in_same_run_remain_ambiguous():
    rows = (records("base-a") + records("base-b") + records("method", precision="fp16_fp32"))
    row = by_case(pair_summaries(aggregate(rows)), "method")
    assert row["speedup"] is None and row["comparison_reason"] == "ambiguous baseline"


@pytest.mark.parametrize("bad_time", [float("inf"), float("nan"), True, 0., -1., None])
def test_nonfinite_nonpositive_and_boolean_times_are_ineligible(bad_time):
    rows = records("method", precision="fp16_fp32")
    rows[1]["solve_wall_ms"] = bad_time
    row = by_case(pair_summaries(aggregate(records("baseline") + rows)), "method")
    assert row["eligible"] is False
    assert row["speedup"] is None


def test_repairing_or_changing_pair_selection_does_not_keep_stale_speedups():
    summaries = pair_summaries(aggregate(records("base") + records("method", precision="fp16_fp32")))
    assert by_case(summaries, "method")["speedup"] == 1.
    pair_summaries(summaries, baseline_precision="fp64")
    row = by_case(summaries, "method")
    assert row["speedup"] is None
    assert row.get("baseline_case") is None


def test_json_outputs_are_strict_and_replace_nonfinite_values_with_null(tmp_path):
    payload = {"value": math.nan, "nested": [math.inf, -math.inf, np.float32("nan")],
               "array": np.array([1., np.inf]), "path": tmp_path}
    output = tmp_path / "strict.json"
    write_json(output, payload)
    def reject_constant(value):
        raise AssertionError(f"non-standard JSON number: {value}")
    parsed = json.loads(output.read_text(encoding="utf-8"), parse_constant=reject_constant)
    assert parsed["value"] is None
    assert parsed["nested"] == [None, None, None]
    assert parsed["array"] == [1., None]
    jsonl = tmp_path / "strict.jsonl"
    append_jsonl(jsonl, payload)
    assert json.loads(jsonl.read_text(encoding="utf-8"), parse_constant=reject_constant) == parsed


def test_nonempty_output_directory_cannot_be_overwritten(tmp_path):
    output = create_output(tmp_path / "run")
    artifact = output / "keep.txt"
    artifact.write_text("original result", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        create_output(output)
    assert artifact.read_text(encoding="utf-8") == "original result"


def test_empty_output_directory_is_usable(tmp_path):
    output = tmp_path / "empty"
    output.mkdir()
    assert create_output(output) == output


def test_summary_preserves_quality_failure_and_refuses_overwrite(tmp_path):
    source = create_output(tmp_path / "source")
    rows = records("base") + records("failed", precision="fp16_fp32")
    rows[-1]["status"] = "QUALITY_FAIL"
    for row in rows:
        append_jsonl(source / "application.jsonl", row)
    output = tmp_path / "report"
    summaries = summarize(source, output)
    assert by_case(summaries, "failed")["speedup"] is None
    assert (output / "summary.csv").exists()
    assert (output / "summary.md").exists()
    with pytest.raises(ValueError, match="not empty"):
        summarize(source, output)


def test_operator_smoke_is_not_treated_as_application_performance(tmp_path):
    source = create_output(tmp_path / "source")
    append_jsonl(source / "application.jsonl", {"kind": "operator", "status": "PASS"})
    with pytest.raises(ValueError, match="no solve records"):
        summarize(source, tmp_path / "report")
