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
