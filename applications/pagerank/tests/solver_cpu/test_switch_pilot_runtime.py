"""Test-only CPU half-product simulation, never used by the production collector."""
import json
from collections import defaultdict

import pytest

torch = pytest.importorskip("torch")

from applications.pagerank import benchmark
from applications.pagerank.models import Mode
from applications.pagerank.results import aggregate, pair_summaries
from applications.pagerank.switch_pilot import check_schedule, paired_rows, pilot_arms
from applications.pagerank.tests.solver_cpu.test_adaptive_solver import SimulatedProduct

pytestmark = pytest.mark.solver_cpu


@pytest.mark.parametrize("task,operator", [("pr", "spmv"), ("ppr", "spmm")])
@pytest.mark.parametrize("runtime", ["controlled", "topk"])
def test_pilot_end_to_end(tmp_path, monkeypatch, task, operator, runtime):
    from applications.pagerank import pagerank, ranking_runtime
    import applications.pagerank.ranking_optimized as optimized
    original_solve = pagerank.solve

    def run_without_diagnostic_fences(**kwargs):
        def unexpected(*args, **kw):
            pytest.fail("phase synchronization or mask hashing inside primary solve")
        with monkeypatch.context() as ctx:
            ctx.setattr(ranking_runtime, "_sync", unexpected)
            ctx.setattr(ranking_runtime, "candidate_mask_identity", unexpected)
            ctx.setattr(optimized, "candidate_mask_identity", unexpected)
            return original_solve(**kwargs)

    monkeypatch.setattr(pagerank, "solve", run_without_diagnostic_fences)
    def bind(backend, graph, queries, spec, operator, algorithm):
        v = torch.tensor(queries.V64.copy(), dtype=getattr(torch, spec.state_dtype))
        product = SimulatedProduct(torch.tensor(graph.P64.toarray()), spec)
        product.report = dict(alg_resolved=algorithm, alg_requested=algorithm)
        return Mode(spec, product, torch.empty_like(v, dtype=getattr(torch, spec.storage_dtype)),
                    torch.empty_like(v, dtype=getattr(torch, spec.output_dtype)), v), product
    monkeypatch.setattr(benchmark, "_bind_mode", bind)
    root = tmp_path / "run"
    code = benchmark.main(["run", "--goal", "ranking", "--rank-ablation", "--switch-pilot", "10,15",
                           "--task", task, "--operator", operator, "--batch-sizes", "3", "--synthetic", "ranktoy",
                           "--backend", "torch", "--device", "cpu", "--online-check", "cpu", "--repeat", "2",
                           "--rank-runtime", runtime, "--max-iter", "50", "--output", str(root)])
    rows = [json.loads(s) for s in (root / "application.jsonl").read_text().splitlines()]
    assert code in (0, 2) and len(rows) == 20
    arms = pilot_arms("10,15", 5, 50, "45")
    by_id = defaultdict(list)
    for row in rows:
        assert row["execution_status"] == "OK"
        assert row["rank_timing_contract"].startswith("registered_query_to_host_topk_v4")
        assert row["initial_check_in_setup"]
        assert row["ranking_checkpoints"] == (0 if row["fixed_rounds"] else (row["iterations"] + 4) // 5)
        assert row["query_device_materialization_ms"] is None and row["query_prepare_ms"] is None
        assert row["phase_timings"]["fp64_checker_ms"] is None
        assert row["rank_query_wall_ms"] == pytest.approx(row["host_prepare_submit_ms"] + row["rank_solve_wall_ms"])
        if not row["fixed_rounds"]:
            assert row["rank_check_ms"] is None
            assert row["runtime_counters"]["fp64_checker_calls"] == row["runtime_counters"]["confirmation_attempts"]
        by_id[row["case_id"]].append(row)
        check_schedule(row, arms[row["pilot_arm"]])
        if runtime == "topk":
            assert not row["rank_confirm_ms"] and not row["runtime_counters"]["fp64_checker_calls"]
            assert row["first_confirmation"] is None
            if row["termination_reason"] == "RANK_RULE":
                assert 15 <= row["first_stable_iteration"] == row["iterations"]
        if row["fixed_rounds"]:
            assert row["runtime_counters"]["topk_extractions"] == 1
            assert not row["runtime_counters"]["fp64_checker_calls"]
            assert row["phase_timings"]["formal_iteration_ms"] > 0
            assert row["iterations"] == 45
            if row["pilot_arm"] == "staged":
                assert row["precision_steps"] == {"fp16_fp16": 10, "fp16_fp32": 5, "fp32": 30}
    cases = pair_summaries(aggregate(rows))
    assert len({c["comparison_key"] for c in cases}) == 2
    pairs = list(paired_rows(cases, by_id))
    assert len(pairs) == 10
    assert any(r["arm"] == "direct" and r["switch_count"] == 1 for r in pairs)
    assert not any(p.suffix in (".npz", ".npy", ".zip") for p in root.rglob("*"))
    assert not (root / "rank_checkpoints.jsonl").exists()
    cap = tmp_path / "cap"
    cap_code = benchmark.main(["run", "--goal", "ranking", "--rank-ablation", "--switch-pilot", "fixed",
                           "--task", task, "--operator", operator, "--batch-sizes", "3", "--synthetic", "ranktoy",
                           "--backend", "torch", "--device", "cpu", "--online-check", "cpu", "--repeat", "1",
                           "--rank-runtime", runtime, "--max-iter", "5", "--output", str(cap)])
    capped = [json.loads(s) for s in (cap / "application.jsonl").read_text().splitlines()]
    assert cap_code in (0, 2) and len(capped) == 3
    for r in capped:
        assert r["termination_reason"] == "MAX_ITER" and r["first_stable_iteration"] is None
        assert r["rank_confirm_ms"] == 0 and r["runtime_counters"]["fp64_checker_calls"] == 0
    if task == "pr":
        # Exercise the DCU audit on fixture records in memory only.
        from types import SimpleNamespace
        from applications.pagerank import collect_dcu
        from applications.pagerank.switch_pilot import verify_run
        routes = [json.loads(s) for s in (root / "backend.jsonl").read_text().splitlines()]
        for route in routes:
            route.update(environment=dict(accelerator="dcu", platform="rocm", compiler_backend="hcu"),
                         checker=dict(precision="fp64", alg_requested="checker", capability_status="preflight_executed"))
        for r in rows:
            r["evidence"] = "REAL_GPU"
        monkeypatch.setattr(collect_dcu, "read_lines", lambda path: routes if path.name == "backend.jsonl" else rows)
        job = SimpleNamespace(stage="pr", switch_pilot="10,15", check_every=5, max_iter=50, fixed_rounds="45",
                              repeat=2, alpha=.85, rank_runtime=runtime)
        cmd = dict(output=str(root), argv=["--checker-alg", "checker", "--alg", rows[0]["algorithm"]],
                   effective_exit_code=code)
        assert len(verify_run(cmd, job)) == 10
        correct = rows[0]["rank_timing_contract"]
        rows[0]["rank_timing_contract"] = "registered_query_to_host_topk_v3"
        with pytest.raises(ValueError, match="unverified query timing"):
            verify_run(cmd, job)
        rows[0]["rank_timing_contract"] = correct
        rows.pop()
        with pytest.raises(ValueError, match="incomplete"):
            verify_run(cmd, job)
