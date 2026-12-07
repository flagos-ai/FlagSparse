"""Exercise the public CLI with cached probes and independent quality targets."""

import json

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


def run_args(out, *extra):
    return ["run", "--synthetic", "tiny4", "--backend", "torch", "--device", "cpu",
            "--repeat", "1", "--warmup", "1", "--max-iter", "300", "--check-every", "5",
            "--epsilon", "1e-10", "--batch-sizes", "3", "--output", str(out), *extra]


@pytest.mark.parametrize("policy", ["adaptive_error", "adaptive_cost"])
@pytest.mark.parametrize("operator,checker", [("spmv", "cpu"), ("spmm", "device"), ("columnwise_spmv", "cpu")])
def test_cached_cli_reports_fresh_error_checks_and_probe_accounting(tmp_path, policy, operator, checker):
    out = tmp_path / "cached"
    assert main(run_args(out, "--operator", operator, "--online-check", checker,
                         "--policy", policy, "--adaptive-candidates", "fp32,fp64",
                         "--adaptive-probe-strategy", "cached", "--adaptive-probe-interval", "10",
                         "--adaptive-timing-refresh-interval", "50", "--adaptive-min-gain", ".05")) == 0
    row, = read_rows(out / "application.jsonl")
    decisions = read_rows(out / "adaptive_decisions.jsonl")
    checkpoints = read_rows(out / "checkpoints.jsonl")
    assert row["status"] == "PASS" and row["adaptive_probe_strategy"] == "cached"
    assert row["adaptive_reference_reuse_count"] == len(decisions) > 0
    assert row["adaptive_probe_step_count"] == sum(d["probe_step_count"] for d in decisions)
    assert row["adaptive_timed_probe_step_count"] == sum(d["timed_probe_step_count"] for d in decisions)
    assert row["adaptive_probe_step_count"] > row["adaptive_timed_probe_step_count"]
    assert row["adaptive_full_search_count"] + row["adaptive_guard_only_count"] == len(decisions)
    assert row["adaptive_guard_escalation_count"] <= row["adaptive_full_search_count"]
    assert 0 < row["adaptive_profile_ms"] <= row["solve_wall_ms"]
    assert sum(row["precision_steps"].values()) == row["iterations"]
    assert [d["iteration"] for d in decisions] == [p["iteration"] for p in checkpoints[:-1]]
    for decision in decisions:
        selected = next(c for c in decision["candidates"] if c["precision"] == decision["selected_precision"])
        if not decision["fallback"]:
            assert all(eta <= limit for eta, limit in zip(selected["eta_l1_by_column"], decision["error_budget_l1_by_column"]))


def test_quality_targets_pair_only_with_their_own_fixed_baselines(tmp_path):
    root = tmp_path / "runs"
    for epsilon in ("1e-6", "1e-3"):
        for label, flags in (
            ("fixed", ["--precisions", "fp32,fp64"]),
            ("fp32_switch", ["--start-precision", "fp32", "--switches", "10:fp64"]),
            ("legacy", ["--policy", "adaptive_error", "--adaptive-candidates", "fp32,fp64"]),
            ("cached", ["--policy", "adaptive_error", "--adaptive-candidates", "fp32,fp64",
                        "--adaptive-probe-strategy", "cached", "--adaptive-probe-interval", "10"]),
        ):
            assert main(run_args(root / epsilon / label, "--epsilon", epsilon, "--online-check", "device", *flags)) == 0
    summary_dir = tmp_path / "summary"
    assert main(["summarize", "--input", str(root), "--output", str(summary_dir),
                 "--baseline-precision", "fp64"]) == 0
    cases = json.loads((summary_dir / "summary.json").read_text())["cases"]
    assert {r["epsilon_l1"] for r in cases} == {1e-6, 1e-3}
    assert all(r["eligible"] and r["speedup"] is not None for r in cases)
    by_id = {r["case_id"]: r for r in cases}
    for case in cases:
        assert by_id[case["baseline_case"]]["epsilon_l1"] == case["epsilon_l1"]
    adaptive_summary = tmp_path / "adaptive_summary"
    assert main(["summarize", "--input", str(root), "--output", str(adaptive_summary),
                 "--baseline-precision", "fp64", "--baseline-policy", "adaptive_error",
                 "--baseline-probe-strategy", "legacy"]) == 0
    paired = json.loads((adaptive_summary / "summary.json").read_text())["cases"]
    assert all(r["speedup"] is not None for r in paired)
