"""Real FlagSparse adaptive solver validation; CPU simulations do not replace it."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton", reason="requires target-node Triton/FlagTree")
pytest.importorskip("scipy")

from applications.pagerank.benchmark import main

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA/DCU GPU")]


@pytest.mark.parametrize("policy", ["adaptive_error", "adaptive_cost"])
@pytest.mark.parametrize("operator", ["spmv", "spmm", "columnwise_spmv"])
def test_real_gpu_adaptive_original_problem_accuracy(tmp_path, policy, operator):
    alg = "csr_row_panel" if operator == "spmm" else "legacy_segbin"
    checker = "legacy_segbin" if operator == "spmv" else "csr_row_panel"
    out = tmp_path / "run"
    assert main(["run", "--synthetic", "tiny4", "--backend", "flagsparse", "--device", "cuda:0",
                 "--operator", operator, "--alg", alg, "--checker-alg", checker, "--policy", policy,
                 "--personalization", "random", "--batch-sizes", "3", "--scale", "1024",
                 "--adaptive-candidates", "fp16_fp32,bf16_fp32,fp32,fp64", "--adaptive-probe-repeats", "1",
                 "--epsilon", "1e-8", "--max-iter", "300", "--repeat", "1", "--output", str(out)]) == 0
    row, = [json.loads(line) for line in (out / "application.jsonl").read_text().splitlines()]
    assert row["status"] == "PASS" and row["evidence"] == "REAL_GPU"
    assert row["adaptive_decision_count"] > 0
    assert row["max_rho_l1"] <= (1-row["alpha"]) * row["epsilon_l1"]
    assert sum(row["precision_steps"].values()) == row["iterations"]
    assert (out / "adaptive_decisions.jsonl").is_file()
