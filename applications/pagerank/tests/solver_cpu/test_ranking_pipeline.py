"""Real CLI composition: independent rank gates, compact evidence and timing."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from applications.pagerank.benchmark import main

pytestmark = pytest.mark.solver_cpu


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run(out, *extra, mode="spmm", expected=0):
    code = main(["run", "--synthetic", "ranktoy", "--goal", "ranking",
                 "--backend", "torch", "--device", "cpu", "--online-check", "cpu",
                 "--operator", mode, "--task", "pr" if mode == "spmv" else "ppr",
                 "--personalization", "uniform" if mode == "spmv" else "seed",
                 "--batch-sizes", "3", "--precisions", "fp32", "--repeat", "1",
                 "--max-iter", "100", "--warmup", "1", "--output", str(out), *extra])
    assert code == expected
    rows = read_rows(out / "application.jsonl")
    assert all(r["code_stable"] for r in rows)
    return rows


@pytest.mark.parametrize("mode", ["spmv", "spmm", "columnwise_spmv"])
def test_full_rank_chain_is_independent_of_strict_score_gate(tmp_path, mode):
    out = tmp_path / mode
    row, = run(out, "--epsilon", "1e-14", mode=mode)
    assert row["status"] == row["ranking_quality"] == "PASS"
    assert row["execution_status"] == "OK" and row["numerical_quality"] == "FAIL"
    assert row["termination_reason"] == "RANK_RULE" and row["stopped_before_budget"]
    assert 15 <= row["iterations"] < row["max_iter"]
    assert row["rank_query_wall_ms"] >= row["rank_solve_wall_ms"] > 0
    assert row["rank_query_wall_ms"] == pytest.approx(row["rank_solve_wall_ms"] + row["query_prepare_ms"])
    assert 0 < row["rank_check_ms"] + row["rank_confirm_ms"] < row["rank_query_wall_ms"]
    assert row["rank_output_ms"] > 0 and row["offline_verify_ms"] > 0
    assert all(v >= .99 for v in row["recall_tie_at_k_by_column"])
    assert all(v >= .99 for v in row["ndcg_ref_at_k_by_column"])
    details = json.loads((out / row["ranking_details_file"]).read_text(encoding="utf-8"))
    query, = json.loads((out / "queries.json").read_text(encoding="utf-8"))
    for col in details["topk_details"]:
        assert len(set(col["ids"])) == 100
        if mode != "spmv":
            # ranktoy uses external IDs equal to internal 0-based rows.
            assert query["seed_nodes"][col["column"]] not in col["ids"]
        discount = np.log2(np.arange(100) + 2)
        ndcg = (np.array(col["reference_scores"]) / discount).sum() / (
            np.array(col["reference_topk_scores"]) / discount).sum()
        assert ndcg == pytest.approx(row["ndcg_ref_at_k_by_column"][col["column"]])
    reference_meta, = (out / "references").glob("*.json")
    assert reference_meta.stem == row["reference_id"]
    reference = json.loads((out / row["reference_artifact"]).read_text(encoding="utf-8"))
    assert reference["reference_error_bound"] >= 0
    assert reference["reference_diagnostics"][0]["reference_ambiguity_is_diagnostic"]
    assert not list(out.rglob("*.npy")) and not (out / "bundle.zip").exists()
    assert not (out / "application.csv").exists()


def test_budget_return_is_evaluated_but_not_claimed_as_early_stop(tmp_path):
    out = tmp_path / "budget"
    row, = run(out, "--rank-stable-checks", "1000", "--max-iter", "60")
    assert row["solver_status"] == row["termination_reason"] == "MAX_ITER"
    assert row["iterations"] == row["max_iter"] == 60
    assert row["status"] == row["ranking_quality"] == "PASS"
    assert not row["stopped_before_budget"]


def test_repeat_evidence_and_cross_policy_artifacts_are_shared(tmp_path):
    shared = tmp_path / "shared"
    fixed = tmp_path / "experiments" / "fixed"
    first, second = run(fixed, "--repeat", "2", "--artifact-root", str(shared))
    assert first["ranking_details_file"] and second["ranking_details_file"] is None
    assert second["ranking_details_reuse_repeat"] == 0
    assert first["ranking_details_hash"] == second["ranking_details_hash"]
    switched = tmp_path / "experiments" / "switch"
    other, = run(switched, "--start-precision", "fp32", "--switches", "10:fp64",
                 "--artifact-root", str(shared))
    assert other["reference_id"] == first["reference_id"]
    assert (switched / other["reference_artifact"]).resolve() == (fixed / first["reference_artifact"]).resolve()
    assert len(list(shared.glob("sources/*/application_source.zip"))) == 1
    assert len(list(shared.glob("ranking_references/*.json"))) == 1
    assert not list((tmp_path / "experiments").rglob("*.zip"))
    assert not list(tmp_path.rglob("*.npy"))


def test_failed_rank_query_keeps_details_and_summary_rejects_speedup(tmp_path):
    out = tmp_path / "too_short"
    row, = run(out, "--max-iter", "1", expected=2)
    assert row["execution_status"] == "OK" and row["ranking_quality"] == "FAIL"
    assert row["termination_reason"] == "MAX_ITER" and not row["stopped_before_budget"]
    assert (out / row["ranking_details_file"]).is_file()
    summary = tmp_path / "summary"
    assert main(["summarize", "--input", str(out), "--output", str(summary)]) == 0
    aggregate, = json.loads((summary / "summary.json").read_text(encoding="utf-8"))["cases"]
    assert aggregate["speedup"] is None and not aggregate["eligible"]


@pytest.mark.parametrize("diagnostic_failure", [False, True])
def test_route_metadata_is_collected_after_preflight_without_hiding_diagnostic_failure(tmp_path, monkeypatch, diagnostic_failure):
    from applications.pagerank.backends.torch_backend import TorchBackend

    calls = []

    def diagnostics(backend, product, rhs, out):
        calls.append(product.report["capability_status"])
        assert torch.isfinite(out).all()
        if diagnostic_failure:
            raise RuntimeError("metadata-only test failure")
        product.report["alg_resolved"] = "diagnostic_test_route"
        product.report["metadata"] = {"route_verified": True}

    monkeypatch.setattr(TorchBackend, "diagnostics", diagnostics, raising=False)
    out = tmp_path / "metadata"
    row, = run(out)
    assert calls == ["preflight_executed"]
    backend, = read_rows(out / "backend.jsonl")
    report = backend["products"]["fp32"]
    if diagnostic_failure:
        assert report["diagnostics_error"] == "RuntimeError: metadata-only test failure"
        assert row["resolved_algorithms"]["fp32"] == "torch_csr"
    else:
        assert report["metadata"]["route_verified"]
        assert row["resolved_algorithms"]["fp32"] == "diagnostic_test_route"
