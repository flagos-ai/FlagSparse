"""Real FlagSparse ranking application checks, never CPU performance evidence.

Run these on the target node with the FlagTree identity pytest options. Missing
hardware/compiler is a skip; compilation failures and wrong ranks are failures.
"""

import json

import pytest

torch = pytest.importorskip("torch", reason="ranking GPU tests require target-node torch")
pytest.importorskip("triton", reason="ranking GPU tests require target-node Triton/FlagTree")
pytest.importorskip("scipy")

from applications.pagerank.benchmark import main

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA/DCU GPU available")]

SEEDS = [0, 7, 31]


@pytest.mark.parametrize("runtime", ["optimized", "controlled"])
@pytest.mark.parametrize("operator", ["spmv", "spmm"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_real_gpu_runtime_variants(tmp_path, runtime, operator, adaptive):
    out = tmp_path / "runtime"
    flags = (["--policy", "adaptive_rank_cost", "--adaptive-candidates", "fp16_fp32,fp32,fp64",
              "--adaptive-probe-repeats", "1"] if adaptive else ["--precisions", "fp32"])
    assert main(arguments(out, operator) + ["--rank-runtime", runtime, *flags]) == 0
    row, = rows(out / "application.jsonl")
    assert row["ranking_quality"] == "PASS" and row["execution_status"] == "OK"
    assert row["rank_timing_contract"] == "registered_query_to_host_topk_v3"
    assert row["post_query_diagnostics_ms"] > 0
    assert row["runtime_counters"]["topk_cache_hits"] > 0
    assert row["phase_timings"]["fp64_checker_ms"] > 0
    assert row["rank_query_wall_ms"] >= row["rank_solve_wall_ms"] > 0
    artifact = json.loads((out / row["ranking_details_file"]).read_text(encoding="utf-8"))
    for col in artifact["topk_details"]:
        assert len(set(col["ids"])) == 100
        if operator == "spmm":
            assert SEEDS[col["column"]] not in col["ids"]
    if adaptive:
        assert "fp16_fp32" in row["adaptive_available_candidates"]
        decisions = rows(out / "adaptive_decisions.jsonl")
        assert any(d["search_budget_enabled"] for d in decisions) == (runtime == "controlled")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def arguments(out, operator):
    algorithm = "legacy_segbin" if operator == "spmv" else "csr_row_panel"
    result = ["run", "--goal", "ranking", "--synthetic", "ranktoy",
              "--backend", "flagsparse", "--device", "cuda:0", "--operator", operator,
              "--alg", algorithm, "--online-check", "device", "--checker-alg", algorithm,
              "--rank-k", "100", "--rank-min-recall", "0.99", "--rank-min-ndcg", "0.99",
              "--rank-stable-checks", "3", "--epsilon", "1e-14", "--max-iter", "200",
              "--check-every", "5", "--repeat", "1", "--warmup", "1", "--scale", "1",
              "--output", str(out)]
    if operator == "spmm":
        # Three genuinely different one-hot PPR queries also exercise tail B.
        result += ["--personalization", "seed", "--seed-nodes", ",".join(map(str, SEEDS)),
                   "--batch-sizes", str(len(SEEDS))]
    else:
        result += ["--personalization", "uniform"]
    return result


def check_application(out, row, operator):
    columns = 1 if operator == "spmv" else len(SEEDS)
    assert row["backend"] == "flagsparse" and row["evidence"] == "REAL_GPU"
    assert row["operator"] == operator and row["goal"] == "ranking"
    assert row["status"] == "PASS" and row["execution_status"] == "OK"
    assert row["ranking_quality"] == "PASS"
    assert row["numerical_quality"] in {"PASS", "FAIL"}  # independent diagnostic
    assert row["termination_reason"] in {"RANK_RULE", "MAX_ITER"}
    assert 0 < row["iterations"] <= 200
    assert sum(row["precision_steps"].values()) == row["iterations"]
    assert len(row["ranking_quality_by_column"]) == columns
    assert all(quality == "PASS" for quality in row["ranking_quality_by_column"])
    assert all(value >= .99 for value in row["recall_tie_at_k_by_column"])
    assert all(value >= .99 for value in row["ndcg_ref_at_k_by_column"])
    assert row["rank_timing_contract"] == "query_materialization_to_host_topk_v3"
    assert row["rank_query_wall_ms"] >= row["rank_solve_wall_ms"] > 0
    assert row["rank_output_ms"] > 0 and row["rank_check_ms"] > 0
    assert all(name and name != "unknown" for name in row["resolved_algorithms"].values())

    checkpoints = rows(out / "rank_checkpoints.jsonl")
    assert checkpoints and all(point["confirmation_is_probe_only"] for point in checkpoints)
    assert not checkpoints[0]["ready"]  # no ranking stop at the initial vector
    if row["termination_reason"] == "RANK_RULE":
        assert checkpoints[-1]["ready"]
        assert all(count >= 3 for count in checkpoints[-1]["stable_counts_by_column"])
        assert all(checkpoints[-1]["confirmed_by_column"])
        assert row["rank_confirm_ms"] > 0

    artifact = json.loads((out / row["ranking_details_file"]).read_text(encoding="utf-8"))
    assert len(artifact["topk_details"]) == columns
    reference = json.loads((out / row["reference_artifact"]).read_text(encoding="utf-8"))
    assert reference["reference_quality"] == "PASS"
    if operator == "spmm":
        assert reference["seed_nodes"] == SEEDS
    for detail in artifact["topk_details"]:
        ids = detail["ids"]
        assert len(ids) == len(set(ids)) == 100
        assert all(0 <= node < 128 for node in ids)
        if operator == "spmm":
            seed = SEEDS[detail["column"]]
            assert seed not in ids and seed not in detail["reference_topk_ids"]


@pytest.mark.parametrize("operator", ["spmv", "spmm"])
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_real_gpu_fixed_ranking_end_to_end(tmp_path, operator, precision):
    out = tmp_path / "run"
    assert main(arguments(out, operator) + ["--policy", "fixed", "--precisions", precision]) == 0
    row, = rows(out / "application.jsonl")
    check_application(out, row, operator)
    assert row["policy_kind"] == "fixed" and row["final_precision"] == precision
    assert row["switches"] == []
    assert row["precision_steps"] == {precision: row["iterations"]}
    assert set(row["resolved_algorithms"]) == {precision}


@pytest.mark.parametrize("operator", ["spmv", "spmm"])
def test_real_gpu_adaptive_ranking_with_half_candidate(tmp_path, operator):
    out = tmp_path / "run"
    assert main(arguments(out, operator) + [
        "--policy", "adaptive_rank_cost", "--adaptive-candidates", "fp16_fp32,fp32,fp64",
        "--adaptive-probe-strategy", "cached", "--adaptive-probe-repeats", "1",
        "--adaptive-probe-interval", "10", "--adaptive-timing-refresh-interval", "50",
        "--adaptive-min-gain", "0.05"]) == 0
    row, = rows(out / "application.jsonl")
    check_application(out, row, operator)
    assert row["adaptive_probe_strategy"] == "cached"
    # These explicit algorithms declare mixed-half support. Do not silently
    # accept a successful run that only exercised its FP64 fallback.
    assert "fp16_fp32" in row["adaptive_available_candidates"]
    assert "fp16_fp32" in row["resolved_algorithms"]
    decisions = rows(out / "adaptive_decisions.jsonl")
    assert len(decisions) == row["adaptive_decision_count"] > 0
    assert row["adaptive_reference_reuse_count"] == len(decisions)
    assert row["adaptive_probe_step_count"] >= row["adaptive_timed_probe_step_count"] > 0
    assert any(candidate["precision"] == "fp16_fp32"
               for decision in decisions for candidate in decision["candidates"])
    for decision in decisions:
        assert decision["feasibility_rule"] == "same_state_rank_step"
        assert decision["error_budget_l1_by_column"] is None
        assert decision["reference_reused"]
        assert decision["probe_step_count"] == sum(c["probe_step_count"] for c in decision["candidates"])
        assert decision["profile_ms"] >= decision["rank_probe_ms"] >= 0
        chosen = next(c for c in decision["candidates"] if c["precision"] == decision["selected_precision"])
        if not decision["fallback"]:
            assert chosen["feasible"] and all(chosen["feasible_by_column"])
            assert all(value >= .99 for value in chosen["rank_recall_tie_at_k_by_column"])
            assert all(value >= .99 for value in chosen["rank_ndcg_step_at_k_by_column"])
    # Which feasible precision wins is a target-device timing observation,
    # not a deterministic test expectation or evidence of an acceleration.
