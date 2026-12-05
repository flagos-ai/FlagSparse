"""End-to-end adaptive decisions, reference checks and comparative artifacts."""

import json

import pytest

torch = pytest.importorskip("torch")

from applications.pagerank.benchmark import main

pytestmark = pytest.mark.solver_cpu


@pytest.fixture(autouse=True)
def one_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def args(out, *extra):
    return ["run", "--synthetic", "tiny4", "--backend", "torch", "--device", "cpu",
            "--repeat", "2", "--warmup", "1", "--epsilon", "1e-10", "--max-iter", "300",
            "--check-every", "5", "--output", str(out), *extra]


@pytest.mark.parametrize("policy,checker", [("adaptive_error", "cpu"), ("adaptive_cost", "device")])
@pytest.mark.parametrize("operator", ["spmv", "spmm", "columnwise_spmv"])
def test_real_adaptive_pipeline_preserves_quality_and_measurements(tmp_path, policy, checker, operator):
    out = tmp_path / "adaptive"
    assert main(args(out, "--policy", policy, "--operator", operator, "--batch-sizes", "1,3",
                     "--online-check", checker, "--adaptive-probe-repeats", "1", "--scale", "1024")) == 0
    rows = records(out / "application.jsonl")
    assert len(rows) == (2 if operator == "spmv" else 4)
    decisions = records(out / "adaptive_decisions.jsonl")
    assert (out / "adaptive_decisions.csv").exists()
    assert (out / "adaptive_capabilities.jsonl").exists()
    for row in rows:
        assert row["status"] == "PASS" and row["code_stable"]
        assert row["policy_kind"] == policy and row["precision"] == "fp64"
        assert row["evidence"] == "CPU_SOLVER"
        assert row["adaptive_available_candidates"] == ["fp32", "fp64"]
        assert set(row["adaptive_unavailable_candidates"]) == {"fp16_fp32", "bf16_fp32"}
        assert 0 < row["adaptive_profile_ms"] <= row["solve_wall_ms"]
        assert sum(row["precision_steps"].values()) == row["iterations"]
        assert row["max_rho_l1"] <= (1-row["alpha"]) * row["epsilon_l1"]
        selected = [d for d in decisions if d["case_id"] == row["case_id"] and d["repeat"] == row["repeat"]]
        assert len(selected) == row["adaptive_decision_count"]
        assert selected[0]["iteration"] == 0
        assert all(d["iteration"] % 5 == 0 and d["iteration"] < row["iterations"] for d in selected)
        for decision in selected:
            assert len(decision["rho_l1_by_column"]) == row["batch_size"]
            for candidate in decision["candidates"]:
                assert len(candidate["eta_l1_by_column"]) == row["batch_size"]
                if candidate["feasible"]:
                    assert all(eta <= decision["theta"]*rho for eta, rho in
                               zip(candidate["eta_l1_by_column"], decision["rho_l1_by_column"]))
        if policy == "adaptive_error":
            assert row["precision_steps"]["fp32"] > 0 and row["precision_steps"]["fp64"] > 0


def test_adaptive_cost_can_be_compared_to_error_only_and_fixed_baselines(tmp_path):
    root = tmp_path / "runs"
    for policy in ("fixed", "adaptive_error", "adaptive_cost"):
        flags = ["--policy", policy, "--online-check", "cpu"]
        flags += (["--precisions", "fp64"] if policy == "fixed" else
                  ["--adaptive-candidates", "fp32,fp64", "--adaptive-probe-repeats", "1"])
        assert main(args(root / policy, *flags)) == 0
    assert main(["summarize", "--input", str(root), "--baseline-policy", "adaptive_error",
                 "--baseline-precision", "fp64", "--output", str(tmp_path / "summary")]) == 0
    rows = json.loads((tmp_path / "summary/summary.json").read_text(encoding="utf-8"))["cases"]
    assert {r["policy_kind"] for r in rows} == {"fixed", "adaptive_error", "adaptive_cost"}
    assert all(r["eligible"] and r["speedup"] is not None for r in rows)
    assert all(r["baseline_policy"] == "adaptive_error" for r in rows)
    text = (tmp_path / "summary/summary.md").read_text(encoding="utf-8")
    assert "adaptive_error" in text and "adaptive_cost" in text


def test_adaptive_does_not_probe_an_already_solved_initial_state(tmp_path):
    out = tmp_path / "solved"
    assert main(args(out, "--synthetic", "all_dangling", "--policy", "adaptive_cost",
                     "--adaptive-candidates", "fp32,fp64")) == 0
    for row in records(out / "application.jsonl"):
        assert row["status"] == "PASS" and row["iterations"] == 0
        assert row["adaptive_decision_count"] == 0 and row["adaptive_profile_ms"] == 0
        assert row["precision_steps"] == {}


def test_nonperiodic_switch_checks_are_not_paired_with_periodic_adaptive_runs(tmp_path):
    root = tmp_path / "runs"
    assert main(args(root / "switch", "--start-precision", "fp32", "--switches", "3:fp64")) == 0
    assert main(args(root / "adaptive", "--policy", "adaptive_error", "--adaptive-candidates", "fp32,fp64",
                     "--adaptive-probe-repeats", "1")) == 0
    a, b = records(root / "switch/application.jsonl"), records(root / "adaptive/application.jsonl")
    assert a[0]["comparison_key"] != b[0]["comparison_key"]


def test_late_probe_failure_keeps_earlier_decisions_and_checkpoints(tmp_path, monkeypatch):
    from applications.pagerank import adaptive
    original = adaptive.probe_checkpoint
    def fail_later(**kwargs):
        if kwargs["iterations"] >= 5:
            raise RuntimeError("late probe failed")
        return original(**kwargs)
    monkeypatch.setattr(adaptive, "probe_checkpoint", fail_later)
    out = tmp_path / "failure"
    assert main(args(out, "--policy", "adaptive_error", "--adaptive-candidates", "fp32,fp64")) == 2
    assert records(out / "application.jsonl")[0]["status"] == "ERROR"
    assert [r["iteration"] for r in records(out / "checkpoints.jsonl")] == [0, 5]
    assert [r["iteration"] for r in records(out / "adaptive_decisions.jsonl")] == [0]
    assert "late probe failed" in (out / "failures.jsonl").read_text(encoding="utf-8")
