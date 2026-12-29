# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in CSR SpMV dispatch study, in a separate HCU worker without hipprof."""

import cProfile
import os
from copy import copy
import pstats
from statistics import median
from time import perf_counter_ns


def _sample(cuda, fn, repeats=15, batch=16):
    """Submission, event span and synchronized wall overlap. Never sum them."""
    start, end = (cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(5):
        fn()
    start.record()
    end.record()
    end.synchronize()
    samples = []
    for _ in range(repeats):
        start.record()
        begin = perf_counter_ns()
        for _ in range(batch):
            fn()
        submitted = perf_counter_ns()
        end.record()
        end.synchronize()
        finished = perf_counter_ns()
        samples.append(dict(submit_us=(submitted - begin) / (1000 * batch),
                            event_us=start.elapsed_time(end) * 1000 / batch,
                            wall_us=(finished - begin) / (1000 * batch)))
    return dict(batch=batch, repeats=repeats, warmup=5, samples=samples,
                **{key: median(s[key] for s in samples) for key in samples[0]})


def _host_profile(fn, count=40):
    """Separate instrumented pass. Inclusive times overlap across stack frames."""
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        for _ in range(count):
            fn()
    finally:
        profiler.disable()
    records = []
    for (path, line, name), (_, calls, own, total, _) in pstats.Stats(profiler).stats.items():
        records.append(dict(file=path, line=line, function=name, calls=calls,
                            self_us=own * 1e6 / count, cumulative_us=total * 1e6 / count))
    return dict(calls=count, functions=sorted(records, key=lambda r: -r["self_us"]))


def vendor_study(arrays, shape, op, rhs, out, save, *, alg):
    """Native hipSPARSE on an identical private snapshot, outside hipprof."""
    from flagsparse.sparse_operations._spmv_csr_benchmark import golden_csr
    from flagsparse.sparse_operations._spmv_csr_config import hcu_graph_skip_reason
    from tests.cusparse_generic_baseline import prepare_spmv

    reference = golden_csr(*arrays, rhs, shape, op).to(rhs.device)
    plan = prepare_spmv("csr", arrays, shape, rhs, out, op, rhs.dtype, backend="rocm")
    try:
        _measure(plan.run, rhs, out, reference, save, {}, True, "hipsparse",
                 hcu_graph_skip_reason(alg, op != "non"))
    finally:
        plan.close()


def _launcher_probe(entry):
    """Read metadata from the real compiled runner. Never borrow a HIP handle."""
    import ctypes
    import hashlib
    import inspect
    from pathlib import Path
    import triton
    import torch

    kernel, grid, signature, options, _, tail, compiled = entry
    meta = getattr(compiled, "metadata", None)
    src = getattr(compiled, "src", None)
    asm = getattr(compiled, "asm", {}) or {}
    report = dict(status="metadata_only", native_launch_verified=False,
                  reason="HIP ABI, module ownership and stream lifetime require independent verification",
                  torch=str(torch.__version__), hip=torch.version.hip, triton=triton.__version__,
                  target=str(triton.runtime.driver.active.get_current_target()),
                  kernel=getattr(kernel, "__name__", None), grid=grid,
                  declared_names=list(getattr(kernel, "arg_names", ())),
                  runtime_prefix=[str(s[1]) if len(s) == 4 else str(s[0]) for s in signature],
                  compile_signature=str(getattr(src, "signature", None)),
                  options={k: str(v) for k, v in options.items()}, runner_tail=list(map(str, tail)),
                  artifacts=list(asm), metadata={}, hip_exports={})
    for key in ("name", "num_warps", "num_ctas", "shared", "num_stages",
                "global_scratch_size", "global_scratch_align", "warp_size"):
        v = meta.get(key) if isinstance(meta, dict) else getattr(meta, key, None)
        report["metadata"][key] = None if v is None else str(v)
    for key in ("hsaco", "amdgcn", "llir"):
        if key not in asm:
            continue
        blob = asm[key]
        if isinstance(blob, str):
            blob = blob.encode()
        if isinstance(blob, (bytes, bytearray)):
            report[key] = dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(),
                               elf=blob.startswith(b"\x7fELF"))
    # Only inspect a library already resident in this process, never load or
    # invoke another runtime. Symbol availability alone does not prove ABI.
    paths = {s.split()[-1] for s in Path("/proc/self/maps").read_text().splitlines()
             if "/libamdhip64.so" in s and s.split()[-1].startswith("/")}
    report["loaded_hip"] = sorted(paths)
    if len(paths) == 1 and hasattr(os, "RTLD_NOLOAD"):
        lib = ctypes.CDLL(next(iter(paths)), mode=os.RTLD_NOLOAD | os.RTLD_NOW)
        report["hip_exports"] = {s: hasattr(lib, s) for s in (
            "hipModuleLoadData", "hipModuleGetFunction", "hipModuleLaunchKernel", "hipModuleUnload")}
    driver = type(triton.runtime.driver.active)
    runner = getattr(compiled, "run", None)
    report["driver_type"] = str(driver)
    report["launcher_type"] = str(type(runner))
    for label, obj in (("driver", driver), ("launcher", type(runner))):
        try:
            source = Path(inspect.getfile(obj))
            report[label + "_source"] = dict(path=str(source),
                sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        except (TypeError, OSError) as exc:
            report[label + "_unavailable"] = str(exc)
    return report


def study(module, prepared, rhs, kwargs, expected_meta, save):
    import json
    import torch

    run = module.flagsparse_spmv_csr_run
    value, _, meta = run(prepared, rhs, **dict(kwargs, return_time=True, return_meta=True))
    for key, expected in expected_meta.items():
        if key not in meta or json.dumps(meta[key], sort_keys=True, default=str) != json.dumps(
                expected, sort_keys=True, default=str):
            raise RuntimeError(f"dispatch route mismatch for {key}")
    reference = value.detach().clone()
    out = kwargs.get("out")
    if out is None:
        out = torch.empty_like(value)
    fixed = dict(kwargs, out=out)

    def public():
        return run(prepared, rhs, **fixed)

    def route():
        # Identical validated, contiguous tensors in the device context of this
        # private worker only. This is not an alternative public entry point.
        return module._execute_spmv_route_with_fallback(prepared, rhs, out)[0]

    controls = {"route": route}
    cache = getattr(prepared, "_hcu_launch", None)
    first_bind = None
    if (os.environ.get("FLAGSPARSE_HCU_PROBE_LAUNCHER") == "1"
            and cache is not None and hasattr(cache, "checked_run") and "out" in kwargs):
        # Fresh binding of the already compiled specialization. This includes
        # one actual solve and must not be added to the steady-state timing.
        fresh = copy(prepared)
        fresh._hcu_launch = type(cache)()
        torch.cuda.synchronize(rhs.device)
        start = perf_counter_ns()
        actual = run(fresh, rhs, **fixed)
        submitted = perf_counter_ns()
        torch.cuda.synchronize(rhs.device)
        finished = perf_counter_ns()
        if actual is not out:
            raise RuntimeError("first bind replaced out")
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        first_bind = dict(submit_us=(submitted-start)/1000, wall_us=(finished-start)/1000,
                          includes_solve=True, misses=fresh._hcu_launch.misses)
    if cache is not None:
        # Same plan, data, output and stream. Only the compiled-call shortcut
        # is disabled in this control. No archive or second JIT is needed.
        original = copy(prepared)
        original._hcu_launch = None
        controls["public_jit"] = lambda: run(original, rhs, **fixed)
        if hasattr(cache, "prebound_hits"):
            # A paired v1 control with the same tensors, stream and worker.
            from flagsparse.sparse_operations._spmv_hcu_launch import HcuLaunch
            v1 = copy(prepared)
            v1._hcu_launch = HcuLaunch()
            controls["public_v1"] = lambda: run(v1, rhs, **fixed)
            if hasattr(cache, "checked_run"):
                from flagsparse.sparse_operations._spmv_hcu_launch import PreboundLaunch
                v2 = copy(prepared)
                v2._hcu_launch = PreboundLaunch()
                controls["public_v2"] = lambda: run(v2, rhs, **fixed)
                if hasattr(cache, "native_checks"):
                    from flagsparse.sparse_operations._spmv_hcu_launch import CheckedLaunch
                    v3 = copy(prepared)
                    v3._hcu_launch = CheckedLaunch()
                    controls["public_v3"] = lambda: run(v3, rhs, **fixed)
                    if hasattr(cache, "try_replay"):
                        from flagsparse.sparse_operations._spmv_hcu_launch import NativeCheckedLaunch
                        v4 = copy(prepared)
                        v4._hcu_launch = NativeCheckedLaunch()
                        controls["public_v4"] = lambda: run(v4, rhs, **fixed)

        # Capture the actual arguments of one validated single-kernel route
        # here only. Production never stores references to input/output buffers.
        class Capture:
            def __init__(self):
                self.calls = []

            def bind(self, kernel, grid):
                submit = cache.bind(kernel, grid)

                def record(*args, **kw):
                    compiled = submit(*args, **kw)
                    self.calls.append((compiled, args))
                    return compiled

                return record

        probe = copy(prepared)
        probe._hcu_launch = capture = Capture()
        run(probe, rhs, **fixed)
        if len(capture.calls) == 1 and cache.entry is not None:
            compiled, args = capture.calls[0]
            _, _, _, _, runner, tail, cached = cache.entry
            if compiled is cached and args[4] is out:
                def bare():
                    runner(*args, *tail)
                    return out
                controls["compiled_only"] = bare
    if hasattr(run, "__wrapped__"):
        controls["generic"] = lambda: run.__wrapped__(prepared, rhs, **fixed)
    if "out" not in kwargs:
        controls["public_allocating"] = lambda: run(prepared, rhs, **kwargs)
    reason = module._csr_config.hcu_graph_skip_reason(prepared.alg, prepared.transpose)
    probe_info = None
    if os.environ.get("FLAGSPARSE_HCU_PROBE_LAUNCHER") == "1":
        if "compiled_only" in controls:
            try:
                probe_info = _launcher_probe(cache.entry)
            except Exception as exc:
                probe_info = dict(status="probe_error", reason=repr(exc), native_launch_verified=False)
        else:
            probe_info = dict(status="no_verified_single_kernel", native_launch_verified=False)

    def record(report):
        if cache is not None:
            report["launch_reuse"] = dict(hits=cache.hits, misses=cache.misses)
            if hasattr(cache, "try_replay"):
                report["v5"] = dict(hits=cache.light_hits, binds=cache.light_binds,
                                    misses=dict(cache.light_misses), native_checks=cache.native_checks)
        if probe_info is not None:
            report["launcher_probe"] = probe_info
        if first_bind is not None:
            report["first_binding_after_compile"] = first_bind
        save(report)

    _measure(public, rhs, out, reference, record, controls, "out" in kwargs, "flagsparse", reason)


def _measure(public, rhs, out, reference, save, controls, reused, provider, graph_skip_reason):
    """Both providers use one stream, fixed output, the same samples and one op per graph."""
    import torch
    from tests.pytest.accuracy_utils import close_tolerances

    cuda = torch.cuda
    rtol, atol = close_tolerances(out.dtype)

    def check(fn, expected):
        out.fill_(float("nan"))
        actual = fn()
        if actual.data_ptr() != out.data_ptr():
            raise RuntimeError("fixed-output path replaced its output")
        torch.testing.assert_close(out, expected, atol=atol, rtol=rtol, equal_nan=False)

    report = dict(status="PROFILE_ERROR", graph_status="not_started", units="us_per_call",
                  provider=provider, fixed_out=True, formal_out_reused=reused,
                  reference="CPU golden" if provider == "hipsparse" else "validated eager route")
    with cuda.stream(cuda.Stream(device=rhs.device)):
        # The original stream populated the inputs and the reference.
        cuda.synchronize(rhs.device)
        check(public, reference)
        for name, batch in (("single", 1), ("public", 16)):
            report[name] = _sample(cuda, public, batch=batch)
            torch.testing.assert_close(out, reference, atol=atol, rtol=rtol)
        for name, fn in controls.items():
            if name != "public_allocating":
                check(fn, reference)
            else:
                torch.testing.assert_close(fn(), reference, atol=atol, rtol=rtol)
            report[name] = _sample(cuda, fn)
            if name in ("public_jit", "public_v1", "public_v2", "public_v3", "public_v4", "compiled_only"):
                report[name + "_single"] = _sample(cuda, fn, batch=1)
                report[name + "_host"] = _host_profile(fn)
        report["host_profile"] = _host_profile(public)
        if os.environ.get("FLAGSPARSE_HCU_DISPATCH_EAGER_ONLY") == "1":
            graph_skip_reason = "eager dispatch study requested"
            report["empty_events"] = _sample(cuda, lambda: None, batch=1)
            # Same fresh Event creation and filtering as both formal runs.
            from flagsparse.sparse_operations._spmv_csr_benchmark import event_benchmark
            for name, fn in (("formal", public), ("empty", lambda: None),
                             ("jit_formal", controls.get("public_jit")),
                             ("v1_formal", controls.get("public_v1")),
                             ("v2_formal", controls.get("public_v2")),
                             ("v3_formal", controls.get("public_v3")),
                             ("v4_formal", controls.get("public_v4")),
                             ("compiled_formal", controls.get("compiled_only"))):
                if fn is not None:
                    samples = []
                    _, elapsed = event_benchmark(fn, 10, 50, samples_out=samples)
                    report[name] = dict(event_us=elapsed * 1000, samples_us=[v * 1000 for v in samples])
        cuda.synchronize(rhs.device)
        if graph_skip_reason:
            report.update(status="PROFILE_OK", graph_status="skipped", graph_reason=graph_skip_reason)
            save(report)
            return
        report.update(status="PROFILE_OK", graph_status="capture_pending")
        save(report)  # retain ordinary measurements even if the HIP graph process aborts
        try:
            graph = cuda.CUDAGraph()
            with cuda.graph(graph, stream=cuda.current_stream()):
                public()
        except (AttributeError, NotImplementedError, RuntimeError) as exc:
            report.update(graph_status="capture_failed", graph_reason=str(exc))
            save(report)
            return

        def replay():
            graph.replay()
            return out

        report["graph_status"] = "validation_pending"
        save(report)
        try:
            check(replay, reference)
            # A stale output or a graph tied to the wrong input must fail.
            rhs.neg_()
            check(replay, -reference)
            rhs.neg_()
            check(replay, reference)
            single = _sample(cuda, replay, batch=1)
            times = _sample(cuda, replay, batch=16)
            torch.testing.assert_close(out, reference, atol=atol, rtol=rtol)
        except Exception as exc:
            report.update(status="PROFILE_ERROR", graph_status="replay_failed", reason=str(exc))
            save(report)
            raise
        report.update(graph_status="verified", graph=times, graph_single=single)
        save(report)
