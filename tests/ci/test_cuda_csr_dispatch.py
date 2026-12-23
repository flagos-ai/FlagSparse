# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the private CUDA launch study."""
from contextlib import nullcontext
import importlib.util
import json
import sqlite3
from types import SimpleNamespace

import pytest

from tools import run_cuda_csr_dispatch as study


def launcher():
    path = study.ROOT / "src/flagsparse/sparse_operations/_spmv_hcu_launch.py"
    spec = importlib.util.spec_from_file_location("_probe_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HcuLaunch()


def test_same_grid_kernel_and_buffers():
    calls = []
    out = object()
    args = (1, 2, 3, 4, out, 6)

    class Compiled:
        src = SimpleNamespace(signature=dict.fromkeys("AIPXYMK"))

        def __getitem__(self, grid):
            assert grid == (7, 1, 1)
            return lambda *given: calls.append(("compiled", given))

    class Kernel:
        arg_names = list("AIPXYMK")

        def __getitem__(self, grid):
            assert grid == (7,)

            def submit(*given, K, num_warps):
                assert num_warps == 4
                calls.append(("jit", given + (K,)))
                return Compiled()
            return submit

    kernel = Kernel()
    module = SimpleNamespace(kernel=kernel)
    cache = launcher()

    def public():
        module.kernel[(7,)](*args, K=16, num_warps=4)
        return out

    groups = list(study._controls(module, "kernel", cache, public, out))
    assert [g[0] for g in groups] == ["fixed_jit", "public_cached", "fixed_compiled"]
    assert module.kernel is kernel
    for _ in range(2):
        for _, fn, ctx in groups:
            with ctx:
                assert fn() is out
            assert module.kernel is kernel
    assert (cache.hits, cache.misses) == (2, 1)
    assert [c[0] for c in calls] == ["jit"] + ["jit", "compiled", "compiled"] * 2
    assert all(c[1] == args + (16,) for c in calls)


def test_reject_unobserved_launch_and_restore():
    module = SimpleNamespace(kernel=object())
    original = module.kernel
    out = object()
    with pytest.raises(RuntimeError, match="one fixed-output"):
        list(study._controls(module, "kernel", launcher(), lambda: out, out))
    assert module.kernel is original
    assert "csr_owner_selective_raw_atomic" not in study.SINGLE
    assert study.SINGLE["row_tile"] == "row_tile_kernel"


def test_trace_group_boundaries_and_gaps(tmp_path):
    calls, events, labels = [], [], []
    cuda = SimpleNamespace(
        synchronize=lambda: events.append("sync"),
        profiler=SimpleNamespace(start=lambda: events.append("start"), stop=lambda: events.append("stop")),
        nvtx=SimpleNamespace(range=lambda name: labels.append(name) or nullcontext()))
    groups = [(dict(algorithm="foo", mode=mode), lambda: calls.append(1), nullcontext(), None)
              for mode in ("public", "fixed_compiled")]
    study._capture(cuda, groups, tmp_path, 3)
    assert len(calls) == 6
    assert events == ["sync", "start", "sync", "sync", "stop"]
    assert [s for s in labels if s.startswith("flagsparse")] == [f"flagsparse.run.{i}" for i in range(6)]
    sidecar = json.loads((tmp_path / "nsys_worker.json").read_text())
    assert sidecar["capture_iters"] == 6
    rows = study._annotate([dict(run_index=i, previous_run_gap_us=44) for i in range(6)], sidecar["labels"])
    assert [r["previous_run_gap_us"] for r in rows] == [None, 44, 44, None, 44, 44]
    assert rows[3]["mode"] == "fixed_compiled"
    with pytest.raises(ValueError, match="missing or duplicate"):
        study._annotate(rows[1:], sidecar["labels"])


def test_overview_retains_warnings_without_averaging_missing_kernels():
    key = dict(matrix="x", precision="f64", algorithm="foo", mode="public", accuracy="PASS")
    row = dict(key, kernel_count=1, issues="[]", trace_issues="[]",
               status="PARTIAL", host_run_us=180, host_to_first_launch_us=150,
               launch_api_union_us=6, kernel_union_us=25, kernel_span_us=25, previous_run_gap_us=None)
    public, control = study._overview([key, dict(key, mode="route")],
                                      [row, dict(row, kernel_count=0, kernel_union_us=0)])
    assert public["trace_runs"] == 2 and public["trace_usable"] == 1
    assert public["trace_median_kernel_union_us"] == 25
    assert public["trace_status"] == "PARTIAL"
    assert control["trace_runs"] == 0 and control["trace_median_kernel_union_us"] is None
    assert study._overview([dict(key, accuracy="FAIL")], [row])[0]["trace_usable"] == 0
    assert study._overview([key], [dict(row, accuracy="FAIL")])[0]["trace_usable"] == 0


def test_sync_and_header_copy_attribution_per_nvtx_run(tmp_path):
    path = tmp_path / "nsys.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds (id, value);
            INSERT INTO StringIds VALUES (1, 'cudaStreamSynchronize_v3020'),
                (2, 'cudaMemcpyAsync_v3020'), (3, 'cudaEventSynchronize_v3020');
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, correlationId, nameId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (10, 20, 7, 10, 2), (20, 1020, 7, 11, 1), (1020, 1520, 7, 12, 3),
                (30, 1030, 8, 13, 1), (60, 80, 7, 14, 2), (70, 90, 7, 15, 2),
                (1600, 1700, 7, 16, 1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (globalPid, correlationId, bytes, copyKind, start);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (0, 10, 16, 1, 5000), (16777216, 10, 16, 1, 5100),
                (0, 14, 16, 2, 5200), (0, 15, 32, 1, 5300);
        """)
    key = dict(matrix="x", precision="f32", algorithm="foo", mode="public", accuracy="PASS")
    common = dict(key, kernel_count=1, status="ATTRIBUTED", issues="[]", trace_issues="[]", global_tid=7)
    rows = [dict(common, host_start_ns=10, host_end_ns=1520),
            dict(common, host_start_ns=1800, host_end_ns=3000)]
    study._runtime_metrics(path, rows)
    assert [(r["host_sync_count"], r["host_sync_us"], r["h2d_16b_count"]) for r in rows] == [
        (2, 1.5, 1), (0, 0.0, 0)]
    overview, = study._overview([key], rows)
    assert overview["trace_median_host_sync_count"] == 1
    assert overview["trace_median_host_sync_us"] == .75
    assert overview["trace_median_h2d_16b_count"] == .5


def test_missing_optional_trace_tables_remain_blank(tmp_path):
    path = tmp_path / "nsys.sqlite"
    row = dict(global_tid=7, host_start_ns=0, host_end_ns=100)
    with sqlite3.connect(path) as db:
        study._runtime_metrics(path, [row])
        assert row["host_sync_count"] is row["host_sync_us"] is row["h2d_16b_count"] is None
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, correlationId, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (10, 40, 7, 10, 'cudaDeviceSynchronize');
        """)
    study._runtime_metrics(path, [row])
    assert row["host_sync_count"] == 1 and row["host_sync_us"] == .03
    assert row["h2d_16b_count"] is None


def test_full_coverage_and_repeated_trace_labels():
    rows = [dict(algorithm="foo", mode="public", accuracy="PASS"),
            dict(algorithm="bar", mode="route", accuracy="FAIL")] * 12
    assert study._coverage(rows, ["foo", "bar"]) == dict(missing_public=1, fail=1)
    assert study._coverage(rows[:1], ["foo"]) == dict(missing_public=0, fail=0)


def test_phase_diagnostics_do_not_synthesize_unmeasured_stages():
    samples = iter([0.02, 0.019, 0.20])
    def diagnostic():
        return None, dict(alg_resolved="foo", ms=1, compute_ms=next(samples), init_ms=0,
                          consumer_ms=None, workspace_peak_bytes=32768)

    row, raw = study._phases(diagnostic, "foo", 3)
    assert row["compute_us"] == 20 and row["init_us"] == 0
    assert "consumer_us" not in row and "ms" not in row
    assert row["workspace_peak_bytes"] == 32768 and len(raw) == 3
    with pytest.raises(RuntimeError, match="algorithm changed"):
        study._phases(lambda: (None, dict(alg_resolved="wrong")), "foo")


def test_full_and_explicit_selections(monkeypatch):
    import importlib.metadata
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from flagsparse.sparse_operations import _spmv_csr_config as policy
    from tools.run_cuda_spmv_csr_raw import select
    original = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.7.0" if name == "flagtree" else original(name))
    names = study._select_algorithms(None, True)
    raw = select(policy, "non", raw_only=True)
    assert len(names) == len(set(names)) == 51 and len(raw) == 12 and set(raw) <= set(names)
    assert study._select_algorithms(None, False) == study.ALGORITHMS
    assert study._select_algorithms(raw, False) == raw
    with pytest.raises(ValueError, match="not a real CUDA"):
        study._select_algorithms(["csr_alpha_transpose_raw"], False)


def test_multiple_kernels_exported_in_time_order(tmp_path):
    path = tmp_path / "nsys.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName TEXT, registersPerThread INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (5000, 8500, 'reduce', 48);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1000, 3500, 'producer', 32);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 500, 'outside', 20);
        """)
    row = dict(algorithm="foo", mode="public", accuracy="FAIL", run_index=3, status="PARTIAL",
               kernel_rowids="[1, 2]")
    kernels = study._kernel_details(path, [row])
    assert [(k["kernel"], k["kernel_us"], k["registersPerThread"]) for k in kernels] == [
        ("producer", 2.5, 32), ("reduce", 3.5, 48)]
    assert all(k["status"] == "PARTIAL" and k["accuracy"] == "FAIL" for k in kernels)


def test_cli_all_enables_phase_diagnostics(monkeypatch, tmp_path):
    import sys
    names = [f"kernel_{i}" for i in range(51)]
    monkeypatch.setattr(study, "_select_algorithms", lambda selected, full: names if full else None)
    monkeypatch.setattr(study, "_run", lambda args: args)
    monkeypatch.setattr(sys, "argv", ["dispatch", "--all-algorithms", "--matrix-dir", str(tmp_path),
                                    "--output-dir", str(tmp_path / "result"), "--matrices", "neos3", "wiki-Talk",
                                    "--precisions", "f64", "f32", "f16", "bf16", "f16-f32", "bf16-f32", "f32-f64"])
    args = study.main()
    assert args.details and args.alg == names and args.matrices == ["neos3", "wiki-Talk"]
    assert set(args.precisions) == set(study.PRECISIONS) and not args.eager_only
    assert not args.compare_launches
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--compare-launches"])
    assert study.main().compare_launches


def test_launch_rotation_preserves_independent_plans_and_multistage_selection():
    def configure(plan, mode):
        plan.mode = mode
        plan.cache = []
        return plan

    plan = configure(SimpleNamespace(alg="csr_three_tier_fused_static_reduce", data=object()), "jit")
    launch = SimpleNamespace(supports_algorithm=lambda alg: alg == plan.alg, set_launch_mode=configure)
    cases = study._public_routes(plan, launch, True, 1)
    assert [m for m, _ in cases] == ["public_v1", "public_v2", "public"]
    assert [p.mode for _, p in cases] == ["v1", "v2", "jit"]
    assert len({id(p.cache) for _, p in cases}) == 3
    assert all(p.data is plan.data for _, p in cases)
    assert study._public_routes(plan, launch, False, 2) == [("public", plan)]
    launch.supports_algorithm = lambda _: False
    assert study._public_routes(plan, launch, True, 2) == [("public", plan)]


def test_vendor_timer_controls_reverse_same_c_api_at_end():
    events = []
    out = object()

    def fn():
        events.append("run")
        return out

    def timer(call, warmup, iters):
        assert (call, warmup, iters) == (fn, 10, 50)
        return call(), 0.07

    cuda = SimpleNamespace(synchronize=lambda: events.append("sync"))
    before = list(study._vendor_timers("before", fn, cuda, timer, timer))
    after = list(study._vendor_timers("after", fn, cuda, timer, timer))
    assert before == [("device_sync", out, 0.07), ("end_event_sync", out, 0.07)]
    assert after == before[::-1]
    assert events == ["run", "sync", "run", "run", "run", "run", "sync", "run"]


def test_mixed_controls_separate_output_allocation_and_event_boundary():
    plan, rhs, out = SimpleNamespace(alg="row_tile"), object(), SimpleNamespace(dtype="float64")

    def run(given, vector, **kwargs):
        assert given is plan and vector is rhs
        if "out" not in kwargs:
            assert kwargs["out_dtype"] == out.dtype
        value = kwargs.get("out", object())
        if kwargs.get("return_meta"):
            assert kwargs["return_time"]
            return value, 2.0, dict(alg_resolved="row_tile")
        return value

    def inner(fn, warmup, iters):
        value, ms, meta = fn()
        return value, {"ms": ms}, meta

    controls = list(study._mixed_timers(run, plan, rhs, out, inner, lambda fn, *_: (fn(), 3.0)))
    assert [c[0] for c in controls] == ["inner_allocating", "inner_reused", "outer_allocating"]
    assert [c[1] is out for c in controls] == [False, True, False]
    assert [c[2] for c in controls] == [2.0, 2.0, 3.0]


def test_comparison_coverage_distinguishes_fallback_and_missing():
    key = dict(algorithm="foo", accuracy="PASS")
    rows = [dict(key, mode="public"), dict(key, mode="public_v1", cuda_launch_hits="0"),
            dict(key, mode="public_v2", cuda_stage_hits="36")]
    status = study._coverage(rows * 12, ["foo"], ["foo"])
    assert status["missing_launch_modes"] == 0 and status["modes_without_hits"] == 1
    assert study._coverage(rows[:2], ["foo"], ["foo"])["missing_launch_modes"] == 1


def test_trace_and_eager_launch_counters_remain_independent():
    key = dict(matrix="x", precision="f64", algorithm="foo", mode="public_v2", accuracy="PASS")
    trace = dict(key, kernel_count=4, issues="[]", trace_issues="[]", status="PARTIAL", cuda_stage_hits=48)
    entry, = study._overview([dict(key, cuda_stage_hits=248)], [trace])
    assert entry["trace_cuda_stage_hits"] == 48 and entry["cuda_stage_hits"] == 248


def test_comparison_worker_keeps_deferred_plans_and_timer_controls_separate(tmp_path, monkeypatch):
    """Exercise both worker stages with a simulated stream and two distinct multi-stage plans."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from tests import cusparse_generic_baseline as vendor, hcu_dispatch, utils
    from flagsparse.sparse_operations import _spmv_csr_benchmark as bench, _spmv_cuda_launch as launch
    csr = importlib.import_module("flagsparse.sparse_operations.spmv_csr")
    algorithms = ["csr_three_tier_fused_static_reduce", "csr_longrow_grid_atomic"]
    study._save(tmp_path / "job.json", dict(precision="bf16-f32", path="matrix", algorithms=algorithms,
                                          compare_launches=True, iters=3, rotation=1))
    x, y = torch.ones(1, dtype=torch.bfloat16), torch.ones(1)
    out, idx = torch.zeros(1), torch.zeros(1, dtype=torch.int32)
    monkeypatch.setattr(study, "_inputs", lambda *a, **k: ((x, idx, idx), (1, 1), x, y))
    monkeypatch.setattr(torch, "empty_like", lambda a, device: out)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "profiler", SimpleNamespace(start=lambda: None, stop=lambda: None))
    monkeypatch.setattr(torch.cuda, "nvtx", SimpleNamespace(range=lambda _: nullcontext()))
    monkeypatch.setattr(csr, "prepare_spmv_csr", lambda *args, alg, **kw: SimpleNamespace(alg=alg))
    monkeypatch.setattr(csr, "_execute_spmv_route_with_fallback", lambda *args: (out.copy_(y),))

    def configure(plan, mode):
        plan.mode, plan.calls = mode, 0
        return plan

    def run(plan, vector, **kwargs):
        plan.calls += 1
        result = kwargs.get("out", torch.zeros(1)).copy_(y)
        if kwargs.get("return_time"):
            return result, 0.01, dict(alg_resolved=plan.alg)
        return result

    def timer(fn, warmup, iters, *, samples_out=None):
        if samples_out is not None:
            samples_out.extend([0.01] * iters)
        return fn(), 0.01

    monkeypatch.setattr(launch, "set_launch_mode", configure)
    monkeypatch.setattr(launch, "launch_stats", lambda p: dict(cuda_launch_mode=p.mode, cuda_stage_hits=p.calls))
    monkeypatch.setattr(csr, "flagsparse_spmv_csr_run", run)
    monkeypatch.setattr(bench, "event_benchmark", timer)
    monkeypatch.setattr(utils, "cuda_event_benchmark_filtered", timer)
    monkeypatch.setattr(vendor, "prepare_spmv", lambda *a, **k: SimpleNamespace(
        run=lambda: out.copy_(y), metadata={}, close=lambda: None))
    monkeypatch.setattr(hcu_dispatch, "_sample", lambda *a, **k: dict(submit_us=1, event_us=2, wall_us=3, samples=[]))
    monkeypatch.setattr(hcu_dispatch, "_host_profile", lambda fn: dict(functions=[]))

    study._worker(tmp_path, False)
    study._worker(tmp_path, True)
    for name in ("errors", "trace_errors"):
        assert json.loads((tmp_path / (name + ".json")).read_text()) == []
    with (tmp_path / "timer_controls.csv").open() as stream:
        controls = list(study.csv.DictReader(stream))
    assert len(controls) == 4 + 3 * len(algorithms)
    labels = json.loads((tmp_path / "nsys_worker.json").read_text())["labels"]
    assert len(labels) == 3 * (3 * len(algorithms) + 1)
    for row in labels:
        assert row["accuracy"] == "PASS"
        if row["algorithm"] != "cuSPARSE":
            assert row["cuda_launch_mode"] == {"public": "jit", "public_v1": "v1", "public_v2": "v2"}[row["mode"]]
            assert row["cuda_stage_hits"] == 2 + 10 + 3
