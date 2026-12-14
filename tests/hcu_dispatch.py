# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in CSR SpMV dispatch study, in a separate HCU worker without hipprof."""

import cProfile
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
    return dict(batch=batch, samples=samples,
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


def study(module, prepared, rhs, kwargs, expected_meta, save):
    import json
    import torch
    from tests.pytest.accuracy_utils import close_tolerances

    cuda = torch.cuda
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
    rtol, atol = close_tolerances(out.dtype)
    fixed = dict(kwargs, out=out)

    def public():
        return run(prepared, rhs, **fixed)

    def route():
        # Identical validated, contiguous tensors in the device context of this
        # private worker only. This is not an alternative public entry point.
        return module._execute_spmv_route_with_fallback(prepared, rhs, out)[0]

    def check(fn, expected):
        out.fill_(float("nan"))
        actual = fn()
        if actual.data_ptr() != out.data_ptr():
            raise RuntimeError("fixed-output path replaced its output")
        torch.testing.assert_close(out, expected, atol=atol, rtol=rtol, equal_nan=False)

    report = dict(status="PROFILE_ERROR", graph_status="not_started", units="us_per_call",
                  reference="validated eager route", fixed_out=True, formal_out_reused="out" in kwargs)
    with cuda.stream(cuda.Stream(device=rhs.device)):
        # The original stream populated the inputs and the reference.
        cuda.synchronize(rhs.device)
        for name, fn in (("public", public), ("route", route)):
            check(fn, reference)
            report[name] = _sample(cuda, fn)
            torch.testing.assert_close(out, reference, atol=atol, rtol=rtol)
        if "out" not in kwargs:
            report["public_allocating"] = _sample(cuda, lambda: run(prepared, rhs, **kwargs))
        report["host_profile"] = _host_profile(public)
        cuda.synchronize(rhs.device)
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
            times = _sample(cuda, replay)
            torch.testing.assert_close(out, reference, atol=atol, rtol=rtol)
        except Exception as exc:
            report.update(status="PROFILE_ERROR", graph_status="replay_failed", reason=str(exc))
            save(report)
            raise
        report.update(graph_status="verified", graph=times)
        save(report)
