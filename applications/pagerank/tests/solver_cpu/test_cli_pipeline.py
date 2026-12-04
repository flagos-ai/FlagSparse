"""Real Torch CSR CPU integration; these are never GPU validation results."""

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


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_args(output, *extra):
    return ["run", "--backend", "torch", "--device", "cpu", "--synthetic", "tiny4",
            "--precisions", "fp32,fp64", "--repeat", "1", "--warmup", "1", "--alg", "auto",
            "--save-scores", "--output", str(output), *extra]


def assert_quality(row):
    assert row["status"] == "PASS", row
    assert row["evidence"] == "CPU_SOLVER"
    assert row["backend"] == "torch" and row["device"] == "cpu"
    assert row["max_rho_l1"] <= (1 - row["alpha"]) * row["epsilon_l1"]
    assert row["l1_error_max"] <= row["epsilon_l1"] + 1e-12
    assert row["mass_error_max"] <= row["epsilon_l1"]
    assert row["solve_wall_ms"] > 0 and row["setup_wall_ms"] >= 0


def test_real_cpu_run_and_summary(tmp_path):
    output = tmp_path / "pr"
    assert main(run_args(output)) == 0
    rows = jsonl(output / "application.jsonl")
    assert {r["precision"] for r in rows} == {"fp32", "fp64"}
    assert len(rows) == 2
    for row in rows:
        assert_quality(row)
        scores = np.load(output / "solutions" / f"{row['case_id']}_0.npy", allow_pickle=False)
        assert scores.shape == (4,)
        assert np.isfinite(scores).all() and scores.min() >= 0
        assert abs(scores.sum() - 1) <= 1e-6
    environment = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    assert environment["same_device_gpu_baseline"] is False
    assert environment["gpu_available"] is False
    for backend in jsonl(output / "backend.jsonl"):
        assert backend["checker"]["precision"] == "fp64"
        assert all(product["alg_resolved"] == "torch_csr" for product in backend["products"].values())
    summary = tmp_path / "summary"
    assert main(["summarize", "--input", str(output), "--output", str(summary)]) == 0
    cases = json.loads((summary / "summary.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases) == 2
    assert all(r["eligible"] and r["speedup"] > 0 for r in cases)
    assert all("CPU diagnostic only" in r["comparison_reason"] for r in cases)
    assert (summary / "summary.csv").exists() and (summary / "summary.md").exists()


def test_ppr_spmm_and_columnwise_spmv_share_queries_and_scores(tmp_path):
    results = {}
    for operator in ("spmm", "columnwise_spmv"):
        output = tmp_path / operator
        assert main(run_args(output, "--operator", operator, "--personalization", "random",
                             "--batch-sizes", "1,3")) == 0
        rows = jsonl(output / "application.jsonl")
        assert len(rows) == 4
        columns = jsonl(output / "ppr_columns.jsonl")
        assert len(columns) == 8 and all(column["pass"] for column in columns)
        for row in rows:
            assert_quality(row)
            scores = np.load(output / "solutions" / f"{row['case_id']}_0.npy", allow_pickle=False)
            assert scores.shape == (4, row["batch_size"])
            results[(operator, row["batch_size"], row["precision"])] = (row, scores)
    for batch in (1, 3):
        for precision in ("fp32", "fp64"):
            a, scores_a = results[("spmm", batch, precision)]
            b, scores_b = results[("columnwise_spmv", batch, precision)]
            assert a["query_hash"] == b["query_hash"]
            assert a["iterations"] == b["iterations"]
            np.testing.assert_allclose(scores_a, scores_b, rtol=0, atol=1e-12 if precision == "fp64" else 1e-6)
        one = results[("spmm", 1, "fp64")][1]
        many = results[("spmm", 3, "fp64")][1]
        np.testing.assert_allclose(one[:, 0], many[:, 0], rtol=0, atol=1e-6)
    assert not np.allclose(results[("spmm", 3, "fp64")][1][:, 0], results[("spmm", 3, "fp64")][1][:, 1])


def test_switch_runs_one_scheduled_case_and_keeps_precision_trace(tmp_path):
    output = tmp_path / "switch"
    assert main(run_args(output, "--start-precision", "fp32", "--switches", "2:fp64",
                         "--epsilon", "1e-10", "--check-every", "2")) == 0
    row, = jsonl(output / "application.jsonl")
    assert_quality(row)
    assert row["policy_kind"] == "fixed_switch"
    assert row["switches"] == [{"after_iterations": 2, "from": "fp32", "to": "fp64"}]
    trace = jsonl(output / "checkpoints.jsonl")
    assert trace[0]["iteration"] == 0 and trace[0]["precision"] == "fp32"
    assert trace[-1]["precision"] == "fp64"
    backend, = jsonl(output / "backend.jsonl")
    assert set(backend["products"]) == {"fp32", "fp64"}


def test_max_iter_is_recorded_and_excluded_from_summary_speedups(tmp_path):
    output = tmp_path / "limited"
    assert main(run_args(output, "--max-iter", "1", "--epsilon", "1e-12")) == 2
    rows = jsonl(output / "application.jsonl")
    assert len(rows) == 2 and all(row["status"] == "MAX_ITER" for row in rows)
    assert all(row["iterations"] == 1 for row in rows)
    assert all(row["evidence"] == "CPU_SOLVER" for row in rows)
    summary = tmp_path / "limited_summary"
    assert main(["summarize", "--input", str(output), "--output", str(summary)]) == 0
    cases = json.loads((summary / "summary.json").read_text(encoding="utf-8"))["cases"]
    assert all(not row["eligible"] and row["speedup"] is None for row in cases)
    assert all(row["status_counts"] == {"MAX_ITER": 1} for row in cases)

