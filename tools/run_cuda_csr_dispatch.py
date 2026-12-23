# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA CSR/non study. Run with bash tools/run_cuda_csr_non.sh dispatch --all-algorithms.

Each matrix/precision gets independent eager and nsys processes. Public is
always ordinary JIT. --compare-launches also measures the actual public V1/V2
paths on independent plan copies in the same worker and stream. Timer controls
are eager-only and stay separate from formal measurements.
Host, event and device intervals overlap and may not be summed or subtracted.
The full sweep adds independent phase, queue and locality diagnostics. Only
the allowlisted single-kernel algorithms support fixed compiled replay.
"""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
import importlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from statistics import median
import sys
import traceback
from contextlib import closing, nullcontext
from copy import copy
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SINGLE = {
    "csr_row_scalar_bound": "row_scalar_bound_kernel",
    "csr_row_static_tile": "row_static_tile_kernel",
    "row_tile": "row_tile_kernel",
    "csr_alpha_scalar_raw": "portfolio_raw_kernel",
    "csr_alpha_vector_raw": "portfolio_raw_kernel",
}
# Keep initialization and any other stages of the atomic routes in the timing.
ALGORITHMS = (*SINGLE, "csr_longrow_grid_atomic", "csr_owner_selective_raw_atomic")
PRECISIONS = {"f64": ("float64", "float64"), "bf16-f32": ("bfloat16", "float32"),
              "f32-f64": ("float32", "float64"), "f16-f32": ("float16", "float32"),
              "f32": ("float32", "float32"), "f16": ("float16", "float16"),
              "bf16": ("bfloat16", "bfloat16")}


def _save(path, data):
    if path.name.endswith(".queues.json"):
        # Per-row arrays can otherwise consume hundreds of MiB in indentation.
        with path.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, separators=(",", ":"), default=str)
        return
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


class _Probe:
    """Intercept one allowlisted JIT object only within the private worker."""
    def __init__(self, kernel, cache):
        self.kernel, self.cache, self.calls = kernel, cache, []

    def __getitem__(self, grid):
        launch = self.cache.bind(self.kernel, grid)
        if self.calls is None:
            return launch

        def record(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            return launch(*args, **kwargs)
        return record


def _controls(module, attr, cache, public, out):
    probe = _Probe(getattr(module, attr), cache)
    with patch.object(module, attr, probe):
        actual = public()
    if actual is not out or len(probe.calls) != 1 or probe.calls[0][1][4] is not out:
        raise RuntimeError("expected one fixed-output launch")
    (grid, args, kwargs), = probe.calls
    probe.calls = None

    def jit():
        probe.kernel[grid](*args, **kwargs)
        return out

    yield "fixed_jit", jit, nullcontext()
    if cache.entry is None or cache.misses != 1 or cache.ineligible:
        raise RuntimeError(cache.ineligible or "unsupported compiled launch ABI")
    _, _, _, _, runner, tail, _ = cache.entry

    def bare():
        runner(*args, *tail)
        return out

    yield "public_cached", public, patch.object(module, attr, probe)
    yield "fixed_compiled", bare, nullcontext()


def _public_routes(plan, launch, compare, rotation):
    """Bind one plan per mode. The deferred nsys callbacks must never share a cache."""
    cases = [("public", plan)]
    if compare and launch.supports_algorithm(plan.alg):
        for mode in ("v1", "v2"):
            cases.append(("public_" + mode, launch.set_launch_mode(copy(plan), mode)))
    start = rotation % len(cases)
    return cases[start:] + cases[:start]


def _controls_for_plan(csr, plan, rhs, out, compare):
    import triton
    from flagsparse.sparse_operations._spmv_hcu_launch import HcuLaunch
    kernels = importlib.import_module("flagsparse.sparse_operations._spmv_csr_kernels")
    alg = plan.alg
    public = lambda: csr.flagsparse_spmv_csr_run(plan, rhs, out=out)
    yield "route", lambda: csr._execute_spmv_route_with_fallback(plan, rhs, out)[0], nullcontext(), None
    if alg in SINGLE:
        if not triton.__version__.startswith("3.6.") or os.getenv("TRITON_INTERPRET") == "1":
            raise RuntimeError("compiled control requires FlagTree 3.6")
        cache = HcuLaunch()
        for name, fn, context in _controls(kernels, SINGLE[alg], cache, public, out):
            # Keep the historical monkeypatch only in legacy studies. V1 and
            # V2 above run production code, including all initialization stages.
            if compare and name == "public_cached":
                continue
            yield name, fn, context, cache if name == "public_cached" else None


def _vendor_timers(phase, fn, cuda, legacy, current):
    """Reverse order at the second checkpoint, keeping the exact same C API plan."""
    timers = [("device_sync", legacy), ("end_event_sync", current)]
    if phase == "after":
        timers.reverse()
    for name, timer in timers:
        if name == "device_sync":
            # Historical worker explicitly performed the first invocation.
            fn()
            cuda.synchronize()
        value, ms = timer(fn, 10, 50)
        yield name, value, ms


def _mixed_timers(run, plan, rhs, out, internal, external):
    """JIT-only checks for event boundary and output allocation, never leaderboard rows."""
    def allocating():
        return run(plan, rhs, out_dtype=out.dtype)

    for reuse in (False, True):
        kwargs = dict(out=out) if reuse else dict(out_dtype=out.dtype)
        value, measured, meta = internal(
            lambda: run(plan, rhs, **kwargs, return_time=True, return_meta=True), 10, 50)
        if meta["alg_resolved"] != plan.alg or (reuse and value is not out):
            raise RuntimeError("internal control changed route or output")
        yield "inner_reused" if reuse else "inner_allocating", value, measured["ms"]
    value, ms = external(allocating, 10, 50)
    yield "outer_allocating", value, ms


def _inputs(path, precision, diagnostics=None, *, common_rhs=False):
    import torch
    from scipy.sparse import csr_matrix
    from tests.mtx_fast import load_csr
    a, col, ptr, shape = load_csr(path, dtype=torch.float64, device="cpu")
    if max(*shape, a.numel()) >= 2**31 or not min(shape) or not a.numel():
        raise ValueError("expected a nonempty int32-addressable matrix")
    dtype, target = (getattr(torch, t) for t in PRECISIONS[precision])
    a = a.to(dtype)
    if diagnostics is not None:
        from tests.benchmark_utils import csr_locality_structure, csr_tile_structure
        ptr_cpu = ptr.numpy()
        _save(diagnostics / "structure.json", dict(
            geometry=csr_tile_structure(ptr_cpu),
            locality=csr_locality_structure(ptr_cpu, col.numpy(), shape, element_bytes=a.element_size()),
            nonfinite_values=int((~torch.isfinite(a)).sum())))
    rhs = torch.randn(shape[1], generator=torch.Generator().manual_seed(2026),
                      dtype=torch.float64 if common_rhs or dtype == torch.float64 else torch.float32,
                      device="cpu").to(dtype)
    mat = csr_matrix((a.double().numpy(), col.numpy(), ptr.numpy()), shape=shape)
    reference = torch.from_numpy(mat @ rhs.double().numpy()).to(target)
    return (a.cuda(), col.int().cuda(), ptr.int().cuda()), shape, rhs.cuda(), reference


def _phases(diagnose, algorithm, repeats=5):
    """Summarize independent instrumented runs. Missing stages stay blank."""
    samples = [diagnose()[1] for _ in range(repeats)]
    if any(m["alg_resolved"] != algorithm for m in samples):
        raise RuntimeError("diagnostic algorithm changed")
    row = dict(algorithm=algorithm, samples=repeats)
    for key in ("compute_dtype", "output_dtype", "plan_strategy", "initialization", "output_conversion",
                "workspace_peak_bytes", "descriptor_peak_bytes", "reduction_levels", "tile_batches",
                "atomic_scope", "consumer_timing_scope", "compute_timing_scope"):
        row[key] = samples[0].get(key)
    for phase in ("process_cpu", "process_gpu", "compute", "init", "producer", "consumer", "finish",
                  "medium_consumer", "long_consumer", "consumer_fused", "fused_plan_compute",
                  "scatter", "reduce"):
        values = [m.get(phase + "_ms") for m in samples]
        if all(v is not None for v in values):
            row[phase + "_us"] = 1000 * median(values)
    return row, samples


def _worker(folder, trace):
    import torch
    import triton
    from tests.hcu_dispatch import _sample, _host_profile
    from tests.pytest.accuracy_utils import close_tolerances
    from tests.utils import cuda_event_benchmark_filtered, operator_benchmark_filtered, tensor_accuracy_metrics
    from flagsparse.sparse_operations import _spmv_cuda_launch as launch
    from flagsparse.sparse_operations._spmv_csr_benchmark import event_benchmark

    job = json.loads((folder / "job.json").read_text())
    compare = job.get("compare_launches", False)
    details = job.get("details", False) and not trace
    arrays, shape, rhs, reference = _inputs(job["path"], job["precision"], folder if details else None,
                                           common_rhs=compare)
    csr = importlib.import_module("flagsparse.sparse_operations.spmv_csr")
    out = torch.empty_like(reference, device="cuda")
    cuda = torch.cuda
    info = dict(gpu=cuda.get_device_name(), cuda=torch.version.cuda, triton=triton.__version__,
                torch=torch.__version__, shape=shape, nnz=arrays[0].numel(), seed=2026, op="non",
                rhs_source_dtype="float64" if compare or rhs.dtype == torch.float64 else "float32",
                input_dtype=rhs.dtype, output_dtype=out.dtype, index_dtype=arrays[1].dtype)
    if os.environ.get("FLAGSPARSE_CUDA_CSR_REPO"):
        from tools.ci.check_gpu_environment import cuda_csr_sources
        info.update(cuda_csr_sources())
    _save(folder / ("trace_env.json" if trace else "env.json"), info)
    timings, profiles, groups, errors, phases, controls = [], [], [], [], [], []
    samples_by_mode = []
    trace_plans = {}

    def accuracy(value):
        return tensor_accuracy_metrics(value, reference, *close_tolerances(out.dtype))

    def timer_control(algorithm, phase, timers):
        for name, value, ms in timers:
            metrics = accuracy(value)
            controls.append(dict(algorithm=algorithm, phase=phase, timer=name, event_us=1000 * ms,
                                 accuracy="PASS" if metrics["passed"] else "FAIL", **metrics))

    def measure(alg, mode, fn, context, cache, *, current=None, ordinal=None):
        if trace and mode in ("route", "fixed_jit"):
            return
        with context:
            out.fill_(float("nan"))
            if fn() is not out:
                raise RuntimeError("output was replaced")
            metrics = accuracy(out)
            label = dict(algorithm=alg, mode=mode)
            if cache is not None and (cache.hits != 1 or cache.misses != 1 or cache.ineligible):
                raise RuntimeError("compiled control did not hit")
            if compare and current is not None:
                # The first submission may only populate the binding. Verify a
                # second call with poisoned output to test the warm path itself.
                label.update(launch_order=ordinal, cuda_launch_supported=launch.supports_algorithm(alg),
                             first_passed=metrics["passed"])
                out.fill_(float("nan"))
                if fn() is not out:
                    raise RuntimeError("warm launch replaced output")
                warm = accuracy(out)
                label["warm_passed"] = warm["passed"]
                if metrics["passed"]:
                    metrics = warm
            label["accuracy"] = "PASS" if metrics["passed"] else "FAIL"
            if trace:
                for _ in range(10):
                    fn()
                if compare and current is not None:
                    trace_plans[alg, mode] = current
                groups.append((label, fn, context, cache))
                return
            events = []
            _, ms = event_benchmark(fn, 10, 50, samples_out=events if compare else None)
            row = dict(label, **metrics, formal_event_us=1000 * ms)
            if compare and current is not None:
                row.update(launch.launch_stats(current))
            raw = dict(algorithm=alg, mode=mode, formal_event_ms=events)
            for batch in (1, 16):
                sample = _sample(cuda, fn, batch=batch)
                if compare:
                    raw[f"batch{batch}"] = sample["samples"]
                for key in ("submit_us", "event_us", "wall_us"):
                    row[f"batch{batch}_{key}"] = sample[key]
            if cache is not None and (cache.misses != 1 or cache.ineligible):
                raise RuntimeError("compiled control missed during timing")
            timings.append(row)
            if compare:
                samples_by_mode.append(raw)
            _csv(folder / "timings.csv", timings)
            profiles.extend(dict(label, **rec) for rec in _host_profile(fn)["functions"])
            cuda.synchronize()

    def sweep():
        for index, alg in enumerate(job["algorithms"]):
            try:
                plan = csr.prepare_spmv_csr(*arrays, shape, alg=alg, op="non")
                if plan.alg != alg:
                    raise RuntimeError(f"unexpected resolution to {plan.alg}")
                # Never inherit a forced benchmark mode in the JIT control.
                launch.set_launch_mode(plan, "jit")
                cases = _public_routes(plan, launch, compare, job.get("rotation", 0) + index)
            except Exception:
                errors.append(dict(algorithm=alg, mode="prepare", error=traceback.format_exc()))
                continue

            for ordinal, (mode, current) in enumerate(cases):
                def public(current=current):
                    return csr.flagsparse_spmv_csr_run(current, rhs, out=out)
                try:
                    measure(alg, mode, public, nullcontext(), None, current=current, ordinal=ordinal)
                except Exception:
                    errors.append(dict(algorithm=alg, mode=mode, error=traceback.format_exc()))

            if details:
                try:
                    def diagnose():
                        return csr.flagsparse_spmv_csr_run(plan, rhs, out=out, timing=True, return_meta=True)

                    row, samples = _phases(diagnose, alg)
                    row["accuracy"] = next(t["accuracy"] for t in timings
                                           if t["algorithm"] == alg and t["mode"] == "public")
                    phases.append(row)
                    _save(folder / f"{alg}.phases.json", samples)
                    _csv(folder / "phases.csv", phases)
                    if alg in csr._csr_config.THREE_TIER_ALGORITHMS:
                        from tests.benchmark_utils import collect_csr_task_diagnostics
                        queues = collect_csr_task_diagnostics(plan, rhs, out, repeats=3)
                        _save(folder / f"{alg}.queues.json", queues)
                except Exception:
                    errors.append(dict(algorithm=alg, mode="diagnostics", error=traceback.format_exc()))
            try:
                for mode, fn, ctx, cache in _controls_for_plan(csr, plan, rhs, out, compare):
                    measure(alg, mode, fn, ctx, cache)
            except Exception:
                errors.append(dict(algorithm=alg, mode="controls", error=traceback.format_exc()))
            if compare and not trace and job["precision"] not in ("f32", "f64"):
                try:
                    timer_control(alg, "jit", _mixed_timers(
                        csr.flagsparse_spmv_csr_run, plan, rhs, out, operator_benchmark_filtered, event_benchmark))
                except Exception:
                    errors.append(dict(algorithm=alg, mode="mixed_timers", error=traceback.format_exc()))

    def vendor_control(phase):
        try:
            timer_control("cuSPARSE", phase, _vendor_timers(
                phase, vendor.run, cuda, cuda_event_benchmark_filtered, event_benchmark))
        except Exception:
            errors.append(dict(algorithm="cuSPARSE", mode=phase, error=traceback.format_exc()))

    vendor = None
    try:
        if not compare or trace:
            sweep()
        try:
            from tests.cusparse_generic_baseline import prepare_spmv
            compute = torch.float64 if out.dtype == torch.float64 else torch.float32
            vendor = prepare_spmv("csr", arrays, shape, rhs, out, "non", compute, backend="cuda")
            _save(folder / ("trace_vendor.json" if trace else "vendor.json"), vendor.metadata)
        except Exception as exc:
            meta = getattr(exc, "vendor_metadata", {})
            mode = "skip" if isinstance(exc, NotImplementedError) and meta.get("vendor_status_code") == 10 else "public"
            errors.append(dict(algorithm="cuSPARSE", mode=mode, metadata=meta, error=traceback.format_exc()))
        if compare and not trace:
            if vendor is not None:
                vendor_control("before")
            sweep()
        if vendor is not None:
            try:
                measure("cuSPARSE", "public", vendor.run, nullcontext(), None)
            except Exception:
                errors.append(dict(algorithm="cuSPARSE", mode="public", error=traceback.format_exc()))
            if compare and not trace:
                vendor_control("after")
        _save(folder / ("trace_errors.json" if trace else "errors.json"), errors)
        if trace:
            _capture(cuda, groups, folder, job["iters"])
            if trace_plans:
                # Capture counters outside all timed NVTX ranges. Repeated
                # labels for one mode refer to the same dictionary.
                for label, *_ in groups:
                    current = trace_plans.get((label["algorithm"], label["mode"]))
                    if current is not None:
                        label.update(launch.launch_stats(current))
                _trace_manifest(groups, folder, job["iters"])
        else:
            _csv(folder / "host_profile.csv", profiles)
            if compare:
                _csv(folder / "timer_controls.csv", controls)
                _save(folder / "timing_samples.json", samples_by_mode)
            if not timings:
                raise RuntimeError("no measurements")
    finally:
        if vendor is not None:
            vendor.close()


def _trace_manifest(groups, folder, count):
    labels = [label for label, *_ in groups for _ in range(count)]
    if not labels:
        raise RuntimeError("no trace groups")
    _save(folder / "nsys_worker.json", dict(capture_iters=len(labels), labels=labels))


def _capture(cuda, groups, folder, count):
    _trace_manifest(groups, folder, count)
    cuda.synchronize()
    index = 0
    cuda.profiler.start()
    try:
        for label, fn, context, cache in groups:
            with context, cuda.nvtx.range(label["algorithm"] + "/" + label["mode"]):
                for _ in range(count):
                    with cuda.nvtx.range(f"flagsparse.run.{index}"):
                        fn()
                    index += 1
                cuda.synchronize()
                if cache is not None and (cache.misses != 1 or cache.ineligible):
                    raise RuntimeError("compiled control missed during trace")
    finally:
        cuda.profiler.stop()


def _annotate(rows, labels):
    for row in rows:
        i = row["run_index"]
        if i is None or not 0 <= i < len(labels):
            raise ValueError(f"unmapped run {i}: {row.get('issues')}")
        row.update(labels[i])
        if not i or labels[i] != labels[i - 1]:
            row["previous_run_gap_us"] = None
    if sorted(r["run_index"] for r in rows) != list(range(len(labels))):
        raise ValueError("missing or duplicate NVTX run indices")
    return rows


def _runtime_metrics(database, rows):
    """Attribute explicit host waits and 16-byte H2D copies to individual NVTX runs.

    Use runtime calls only to avoid counting nested driver calls. DMA can finish
    after the CPU leaves the range. Missing optional tables leave blank fields.
    """
    from tools.cuda_spmv_nsys_summary import THREAD_MASK, _name, _table, _valid_interval
    for row in rows:
        row.update(host_sync_count=None, host_sync_us=None, h2d_16b_count=None)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        runtime = _table(conn, "CUPTI_ACTIVITY_KIND_RUNTIME")
        if not runtime:
            return
        strings = {r["id"]: r["value"] for r in (_table(conn, "StringIds") or [])}
        copies = _table(conn, "CUPTI_ACTIVITY_KIND_MEMCPY")
    can_count = copies is not None and (not copies or
                {"bytes", "copyKind", "globalPid", "correlationId"} <= copies[0].keys())
    # CUPTI copyKind 1 is host-to-device. Correlation IDs are process-local.
    headers = Counter((c["globalPid"], c["correlationId"]) for c in copies or []
                      if can_count and c["bytes"] == 16 and c["copyKind"] == 1)
    events = []
    for api in runtime:
        if not _valid_interval(api) or not isinstance(api.get("globalTid"), int):
            continue
        name = _name(api, strings, "nameId", "name")
        if not name:
            return
        sync = "Synchronize" in name
        if sync or "Memcpy" in name:
            pid = api.get("globalPid")
            if pid is None:
                pid = api["globalTid"] & ~THREAD_MASK
            events.append((api["start"], api["end"], api["globalTid"], sync,
                           headers[pid, api.get("correlationId")] if not sync else 0))
    events.sort()
    for row in rows:
        start, end = row["host_start_ns"], row["host_end_ns"]
        if start is None or end is None or end <= start or row["global_tid"] is None:
            continue
        count = elapsed = transfers = 0
        for lo, hi, tid, sync, n in events[bisect_left(events, (start,)):bisect_left(events, (end,))]:
            if tid != row["global_tid"] or hi > end:
                continue
            if sync:
                count += 1
                elapsed += hi - lo
            transfers += n
        row.update(host_sync_count=count, host_sync_us=elapsed / 1000,
                   h2d_16b_count=transfers if can_count else None)


def _kernel_details(database, rows):
    """Keep CUPTI kernels already attributed by PID, launch correlation and NVTX run."""
    from tools.cuda_spmv_nsys_summary import _name, _table
    result = []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        strings = {r["id"]: r["value"] for r in (_table(conn, "StringIds", ("id", "value")) or [])}
        table = _table(conn, "CUPTI_ACTIVITY_KIND_KERNEL", ("start", "end"))
        kernels = {k["_rowid"]: k for k in table or []}
    for row in rows:
        labels = {k: row[k] for k in ("algorithm", "mode", "accuracy", "run_index", "status")}
        ids = json.loads(row["kernel_rowids"])
        for position, k in enumerate(sorted((kernels[i] for i in ids), key=lambda k: k["start"])):
            resources = {field: k.get(field) for field in (
                "deviceId", "streamId", "correlationId", "registersPerThread", "gridX", "gridY", "gridZ",
                "blockX", "blockY", "blockZ", "staticSharedMemory", "dynamicSharedMemory", "localMemoryPerThread")}
            result.append(dict(labels, position=position, rowid=k["_rowid"], **resources,
                               kernel=_name(k, strings, "shortName", "demangledName", "mangledName", "name"),
                               kernel_us=(k["end"] - k["start"]) / 1000))
    return result


def _overview(timings, dispatch):
    """Join separate experiments by identity, excluding unattributed kernel rows."""
    def key(row):
        return tuple(row[k] for k in ("matrix", "precision", "algorithm", "mode"))

    groups = {}
    for row in dispatch:
        groups.setdefault(key(row), []).append(row)
    result = []
    for timing in timings:
        rows = groups.get(key(timing), [])
        valid = [r for r in rows if r["kernel_count"] and r["accuracy"] == timing["accuracy"] == "PASS"
                 and r["status"] in ("ATTRIBUTED", "PARTIAL")
                 and r["issues"] == "[]" and r["trace_issues"] == "[]"]
        current = dict(timing, trace_runs=len(rows), trace_usable=len(valid),
                       trace_status=",".join(sorted({r["status"] for r in rows})),
                       trace_accuracy=",".join(sorted({r["accuracy"] for r in rows})))
        if rows:
            current.update(("trace_" + k, v) for k, v in rows[0].items() if k.startswith("cuda_"))
        for field in ("host_run_us", "host_to_first_launch_us", "launch_api_union_us", "kernel_count",
                      "kernel_union_us", "kernel_span_us", "gap_us", "previous_run_gap_us",
                      "host_sync_count", "host_sync_us", "h2d_16b_count"):
            values = [r[field] for r in valid if r.get(field) is not None]
            current["trace_median_" + field] = median(values) if values else None
        result.append(current)
    return result


def _run(args):
    from tests.benchmark_utils import _profile_process, _profile_python_launch_state
    from tools.cuda_spmv_nsys_summary import summarize_sqlite
    os.environ["PATH"] = os.pathsep.join((os.environ["PATH"], "/usr/local/cuda/bin", "/usr/local/bin"))
    bootstrap, _ = _profile_python_launch_state()
    nsys = shutil.which("nsys")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print("Results", out, "Nsight", nsys, flush=True)
    timings, dispatch, status, phases, controls = [], [], [], [], []
    comparisons = []
    if args.compare_launches:
        from flagsparse.sparse_operations._spmv_cuda_launch import supports_algorithm
        comparisons = [name for name in args.alg if supports_algorithm(name)]
        args.compared_algorithms = comparisons
        args.rhs_source_dtype = "float64"
        args.rhs_seed = 2026
    print(f"{len(args.alg)} algorithms, {len(args.precisions)} precisions, {len(args.matrices)} matrices")
    _save(out / "manifest.json", vars(args))
    for matrix_index, matrix in enumerate(args.matrices):
        paths = list(args.matrix_dir.rglob(matrix + ".mtx"))
        if len(paths) != 1:
            status.append(dict(matrix=matrix, error=f"expected one matrix, got {len(paths)}"))
            print(status[-1], flush=True)
            continue
        for precision_index, precision in enumerate(args.precisions):
            identity = dict(matrix=matrix, precision=precision)
            folder = out / f"{matrix}-{precision}"
            folder.mkdir()
            _save(folder / "job.json", dict(identity, path=paths[0].resolve(),
                                            compare_launches=args.compare_launches,
                                            rotation=(matrix_index + precision_index) % 3,
                                            algorithms=args.alg, iters=args.profile_iters, details=args.details))
            worker = [sys.executable, "-S", "-c", bootstrap, "tools.run_cuda_csr_dispatch",
                      "--worker", str(folder)]
            for stage in (["eager"] if args.eager_only else ["eager", "nsys"]):
                print(matrix, precision, stage, flush=True)
                record = dict(identity, stage=stage)
                status.append(record)

                def run(cmd, name):
                    rc, timeout = _profile_process(cmd, folder / (name + ".log"), args.timeout)
                    if rc or timeout:
                        raise RuntimeError(f"see {name}.log (exit={rc}, timeout={timeout})")

                try:
                    if stage == "eager":
                        run(worker, stage)
                        with (folder / "timings.csv").open(newline="", encoding="utf-8") as fp:
                            rows = list(csv.DictReader(fp))
                        timings.extend(dict(identity, **row) for row in rows)
                        _csv(out / "timings.csv", timings)
                        if args.compare_launches and (folder / "timer_controls.csv").is_file():
                            with (folder / "timer_controls.csv").open(newline="", encoding="utf-8") as fp:
                                extra = list(csv.DictReader(fp))
                            controls.extend(dict(identity, **row) for row in extra)
                            _csv(out / "timer_controls.csv", controls)
                            record["timer_control_fail"] = sum(r["accuracy"] != "PASS" for r in extra)
                        if args.details:
                            with (folder / "phases.csv").open(newline="", encoding="utf-8") as fp:
                                samples = list(csv.DictReader(fp))
                            phases.extend(dict(identity, **row) for row in samples)
                            _csv(out / "phases.csv", phases)
                            record["missing_phases"] = len(set(args.alg) - {r["algorithm"] for r in samples})
                        errors = "errors.json"
                    else:
                        if not nsys:
                            raise RuntimeError("nsys not found in container")
                        prefix = folder / "nsys"
                        run([nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                             "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                             "--output", str(prefix), *worker, "--trace"], stage)
                        run([nsys, "stats", "--report", "cuda_gpu_kern_sum,cuda_api_sum", "--format", "csv",
                             "--output", str(folder / "nsys_stats"), str(prefix.with_suffix(".nsys-rep"))], "stats")
                        labels = json.loads((folder / "nsys_worker.json").read_text())["labels"]
                        rows = _annotate(summarize_sqlite(prefix.with_suffix(".sqlite")), labels)
                        _runtime_metrics(prefix.with_suffix(".sqlite"), rows)
                        dispatch.extend(dict(row, **identity) for row in rows)
                        _csv(out / "dispatch.csv", dispatch)
                        if args.details:
                            _csv(folder / "kernels.csv", _kernel_details(prefix.with_suffix(".sqlite"), rows))
                        record["partial"] = sum(r["status"] != "ATTRIBUTED" for r in rows)
                        record["missing_kernel"] = sum(not r["kernel_count"] for r in rows)
                        errors = "trace_errors.json"
                    record.update(_coverage(rows, args.alg, comparisons))
                    problems = json.loads((folder / errors).read_text())
                    record["errors"] = sum(x["mode"] != "skip" for x in problems)
                    record["skipped"] = len(problems) - record["errors"]
                    record["rows"] = len(rows)
                except Exception as exc:
                    record["error"] = str(exc)
                print(record, flush=True)
                _csv(out / "status.csv", status)
    _csv(out / "status.csv", status)
    _csv(out / "overview.csv", _overview(timings, dispatch))
    print("Results", out)
    return int(any(r.get(k) for r in status for k in
                   ("error", "missing_kernel", "errors", "missing_public", "missing_launch_modes",
                    "missing_phases", "fail")))


def _coverage(rows, algorithms, comparisons=()):
    seen = {r["algorithm"] for r in rows if r["mode"] == "public"}
    failed = {(r["algorithm"], r["mode"]) for r in rows if r["accuracy"] != "PASS"}
    status = dict(missing_public=len(set(algorithms) - seen), fail=len(failed))
    if comparisons:
        expected = {(alg, mode) for alg in comparisons for mode in ("public_v1", "public_v2")}
        actual = {(r["algorithm"], r["mode"]): r for r in rows}
        status["missing_launch_modes"] = len(expected - actual.keys())
        fields = ("cuda_launch_hits", "cuda_prebound_hits", "cuda_stage_hits")
        status["modes_without_hits"] = sum(not any(int(actual[k].get(f) or 0) for f in fields)
                                           for k in expected & actual.keys())
    return status


def _select_algorithms(requested, all_algorithms):
    if not all_algorithms and not requested:
        return ALGORITHMS
    from flagsparse.sparse_operations import _spmv_csr_config as policy
    from tools.run_cuda_spmv_csr_raw import select
    available = select(policy, "non", all_algorithms=True)
    if all_algorithms:
        return available
    unknown = set(requested) - set(available)
    if unknown:
        raise ValueError(f"not a real CUDA CSR/non algorithm: {sorted(unknown)}")
    return requested


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--trace", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--matrix-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--eager-only", action="store_true")
    parser.add_argument("--compare-launches", action="store_true",
                        help="Rotate public JIT/V1/V2 on supported algorithms. Add separate old/new timers "
                             "for native cuSPARSE and mixed JIT, and generate RHS from FP64 seed 2026.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--alg", nargs="+", help="Explicit registered CUDA/non routes (default: seven controls)")
    modes.add_argument("--all-algorithms", action="store_true",
                       help="All real CUDA/non routes, including all TLE Raw routes. Includes --details.")
    parser.add_argument("--details", action="store_true", help="Independent phase, structure and queue diagnostics")
    parser.add_argument("--timeout", type=int, help="Seconds per worker, default 3600 for full sweeps or 900 otherwise")
    parser.add_argument("--matrices", nargs="+", default=["ecology1", "roadNet-TX", "filter3D", "mip1"])
    parser.add_argument("--precisions", nargs="+", choices=PRECISIONS, default=["f64", "bf16-f32", "f32-f64"])
    parser.add_argument("--profile-iters", type=int, default=12)
    args = parser.parse_args()
    if args.worker:
        return _worker(args.worker, args.trace)
    if args.timeout is None:
        args.timeout = 3600 if args.all_algorithms else 900
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not args.matrix_dir or not args.output_dir or args.profile_iters < 2:
        parser.error("specify --matrix-dir and fresh --output-dir, --profile-iters >= 2")
    if any(Path(stem).name != stem or not stem or any(c in stem for c in "*?[]") for stem in args.matrices):
        parser.error("use matrix stems without paths or glob patterns")
    try:
        args.alg = _select_algorithms(args.alg, args.all_algorithms)
    except ValueError as exc:
        parser.error(str(exc))
    args.details = args.details or args.all_algorithms
    if any(len(set(items)) != len(items) for items in (args.matrices, args.precisions, args.alg)):
        parser.error("matrix, precision and algorithm selections must be unique")
    return _run(args)


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]
    raise SystemExit(main())
