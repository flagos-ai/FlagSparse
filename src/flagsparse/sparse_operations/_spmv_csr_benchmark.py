"""Shared CSR SpMV measurements; setup and diagnostics never change the denominator."""

import torch
import triton
import triton.language as tl

from . import _common as common
from . import _spmv_csr_config as policy
from .spmv_csr import flagsparse_spmv_csr_run, _spmv_device_context


def _prepared_row_tile_op(prepared, x, out):
    """Bind a prepared real row-tile launch outside the event window."""
    if common._is_rocm_runtime() and prepared.rocm_nnz_plan is not None:
        from . import _spmv_csr_nnz

        return _spmv_csr_nnz.bind(prepared, x, out)
    from . import _spmv_csr_kernels as kernels

    config = prepared.config["row_tile"]
    grid = (triton.cdiv(prepared.n_rows, config["rows_per_program"]),)
    # Half inputs widen to FP32 in the production row-tile kernel.  Keeping
    # the benchmark on the same accumulator avoids charging the prepared path
    # for an unnecessary FP64 kernel variant.
    acc = (
        tl.float32
        if prepared.data.dtype
        in (torch.float16, torch.bfloat16, torch.complex64)
        or kernels.uses_native_rocm_fp32_accumulation(prepared)
        else tl.float64
    )
    avg_nnz = prepared.data.numel() / prepared.n_rows
    fixed_steps = policy.hip_row_tile_fixed_steps(
        prepared.backend_caps, dtype=prepared.data.dtype,
        max_row_nnz=prepared.max_row_nnz, mean_row_nnz=avg_nnz,
        lanes_per_row=config["lanes_per_row"],
    )

    def launch():
        if prepared.data.is_complex():
            kernels.row_tile_kernel[grid](
                torch.view_as_real(prepared.data.resolve_conj()).reshape(-1),
                prepared.kernel_indices,
                prepared.kernel_indptr,
                torch.view_as_real(x.resolve_conj()).reshape(-1),
                torch.view_as_real(out).reshape(-1),
                prepared.kernel_indptr,
                prepared.n_rows,
                INDEXED=False,
                R=config["rows_per_program"],
                V=config["lanes_per_row"],
                STAGES=config["loop_num_stages"],
                COMPLEX=True,
                ACC=acc,
                num_warps=config["num_warps"],
                enable_fp_fusion=False,
            )
        else:
            kernels.row_tile_real_kernel[grid](
                prepared.data,
                prepared.kernel_indices,
                prepared.kernel_indptr,
                x,
                out,
                prepared.kernel_indptr,
                prepared.n_rows,
                INDEXED=False,
                R=config["rows_per_program"],
                V=config["lanes_per_row"],
                STAGES=config["loop_num_stages"],
                ACC=acc,
                POSITION_64=not policy.hip_row_tile_uses_int32_positions(
                    rows=prepared.n_rows, nnz=prepared.data.numel(),
                    max_row_nnz=prepared.max_row_nnz,
                    indptr_dtype=prepared.kernel_indptr.dtype,
                    rows_per_program=config["rows_per_program"], lanes_per_row=config["lanes_per_row"],
                ),
                FIXED_STEPS=fixed_steps,
                num_warps=config["num_warps"],
                enable_fp_fusion=(prepared.data.dtype == torch.float32),
            )
        return out

    return launch


def _filtered_avg_ms(times):
    if not times:
        return None
    values = [float(t) for t in times]
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    n = len(ordered)
    if n % 2 == 0:
        median = (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
    else:
        median = ordered[n // 2]
    if median == 0.0:
        kept = [t for t in ordered if t == 0.0]
    else:
        lo = median * 0.9
        hi = median * 1.1
        kept = [t for t in ordered if lo <= t <= hi]
    return sum(kept) / len(kept) if kept else median


def event_benchmark(fn, warmup, iters, *, samples_out=None):
    """Stream elapsed time, including any idle gaps while the host submits work."""
    if warmup < 0 or iters < 1:
        raise ValueError("require warmup >= 0 and iters >= 1")
    # Always compile before measuring, including --warmup=0.
    value = fn()
    for _ in range(warmup):
        value = fn()
    common._ACCEL.synchronize()
    samples = []
    for _ in range(iters):
        start = common._ACCEL.Event(enable_timing=True)
        end = common._ACCEL.Event(enable_timing=True)
        start.record()
        value = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    if samples_out is not None:
        samples_out.extend(samples)
    return value, _filtered_avg_ms(samples)


def cuda_submission_ms(fn, iters, *, samples_out=None):
    """Warm host call latency, including any blocking inside fn, outside formal events.

    Start each call on a drained device. The final wait is deliberately outside
    the timer. This overlaps GPU work and must never be subtracted from gpu_ms.
    """
    from time import perf_counter_ns

    samples = []
    for _ in range(iters):
        common._ACCEL.synchronize()
        start = perf_counter_ns()
        fn()
        samples.append((perf_counter_ns() - start) / 1e6)
    common._ACCEL.synchronize()
    if samples_out is not None:
        samples_out.extend(samples)
    return _filtered_avg_ms(samples)


def _rocm_graph_replay(fn, output):
    """Capture one prepared ROCm launch and return a replay callable.

    The delivery benchmark invokes a fixed prepared operation many times with
    the same pointers.  A HIP graph removes the repeated host-side Triton
    launcher work from each event window while retaining the same kernel and
    output buffer.  Graph capture is an optional acceleration: unsupported
    ROCm/Triton combinations fall back to the ordinary callable.
    """
    if not common._is_rocm_runtime() or not hasattr(torch.cuda, "CUDAGraph"):
        return fn
    try:
        # The prepared probe may have been queued on the default stream.
        # Establish its completion before capturing on the private stream.
        torch.cuda.synchronize(output.device)
        stream = torch.cuda.Stream(device=output.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            fn()  # compile and establish all static allocations first
            graph.capture_begin()
            fn()
            graph.capture_end()
        stream.synchronize()

        def replay():
            graph.replay()
            return output

        return replay
    except (RuntimeError, NotImplementedError):
        # Some older HIP runtimes do not expose graph capture for Triton.
        # The prepared launch remains valid and is the safe fallback.
        return fn


def measure_route(prepared, x, warmup=10, iters=50, timing=False, *, samples_out=None,
                  out_dtype=None, cuda_public=False):
    with _spmv_device_context(prepared.data.device):
        # Keep the timed operation equivalent to the prepared hipSPARSE path,
        # whose DnVec output is allocated during descriptor setup.  The CSR
        # kernels overwrite every output element, so this buffer needs no
        # per-iteration initialization.
        output_size = prepared.n_cols if prepared.transpose else prepared.n_rows
        out = torch.empty(
            output_size, dtype=prepared.data.dtype if out_dtype is None else out_dtype,
            device=prepared.data.device
        )
        # Use the same ordinary API submission mode as the vendor baseline.
        def timed_op():
            return flagsparse_spmv_csr_run(prepared, x, out=out)
        value, gpu_ms = event_benchmark(
            timed_op, warmup, iters, samples_out=samples_out
        )
        if cuda_public:
            # Counts include first call and warmup. Neither the independent
            # diagnostic call nor host sampling should affect this snapshot.
            from ._spmv_cuda_launch import launch_stats
            counts = launch_stats(prepared)
            if (counts["cuda_launch_mode"] != "jit" and not counts["cuda_launch_hits"]
                    and not counts["cuda_stage_hits"] and not counts["cuda_prebound_hits"]
                    and not counts["cuda_launch_reason"]):
                counts["cuda_launch_reason"] = "no cached launches observed"
        # HCU diagnostics use the generic path. Don't let that path overwrite
        # the public fast-path result before the caller checks correctness.
        diagnostics_out = out
        if cuda_public or (prepared.backend_caps is not None and policy.is_hcu_caps(prepared.backend_caps)):
            diagnostics_out = torch.empty_like(out)
        _, meta = flagsparse_spmv_csr_run(
            prepared, x, out=diagnostics_out, return_meta=True, timing=timing
        )
        meta.update(gpu_ms=gpu_ms, op_gpu_ms=gpu_ms)
        meta["ms"] = meta["process_cpu_ms"] + gpu_ms
        meta["op_total_ms"] = meta["ms"]
        if cuda_public:
            meta.update(counts)

            def submit():
                return flagsparse_spmv_csr_run(prepared, x, out=diagnostics_out)

            if counts["cuda_launch_mode"] != "jit":
                # The diagnostics output has a different address, so warm its
                # cached binding before sampling steady-state host latency.
                submit()
            host_samples = []
            meta["host_submit_ms"] = cuda_submission_ms(submit, iters, samples_out=host_samples)
            meta["host_submit_samples_ms"] = host_samples
        return value, meta


def golden_csr(data, indices, indptr, x, shape, op="non"):
    """Correctness-only CPU FP64/complex128 scatter reference, cast to output dtype."""
    dtype = torch.complex128 if data.is_complex() else torch.float64
    a = data.detach().to(device="cpu", dtype=dtype)
    vector = x.detach().to(device="cpu", dtype=dtype)
    ptr = indptr.detach().to(device="cpu", dtype=torch.int64)
    col = indices.detach().to(device="cpu", dtype=torch.int64)
    rows = torch.repeat_interleave(torch.arange(shape[0]), ptr[1:] - ptr[:-1])
    if op == "non":
        output = torch.zeros(shape[0], dtype=dtype)
        output.index_add_(0, rows, a * vector[col])
    else:
        output = torch.zeros(shape[1], dtype=dtype)
        output.index_add_(0, col, (a.conj() if op == "conj" else a) * vector[rows])
    return output.to(data.dtype)


def check_result(value, reference, rtol, atol):
    actual = value.detach().cpu()
    dtype = torch.complex128 if actual.is_complex() else torch.float64
    actual, reference = actual.to(dtype), reference.to(dtype)
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())
    error = float((actual - reference).abs().max()) if actual.numel() else 0.0
    return finite and torch.allclose(actual, reference, rtol=rtol, atol=atol), error


def _pytorch_spmv(matrix, x_2d, op):
    if op == "non":
        return torch.sparse.mm(matrix, x_2d).squeeze(1)
    if op == "trans":
        return torch.sparse.mm(matrix.transpose(0, 1), x_2d).squeeze(1)
    if op == "conj":
        if matrix.is_complex():
            matrix = matrix.conj()
        return torch.sparse.mm(matrix.transpose(0, 1), x_2d).squeeze(1)
    raise ValueError(f"unsupported sparse operation: {op}")


def _measure_pytorch_spmv(data, indices, indptr, x, shape, op, warmup, iters):
    """Time MACA's working torch.sparse format after one out-of-band probe."""
    x_2d = x.unsqueeze(1)
    _, sparse_format = common._pytorch_sparse_mm(
        data, indices, indptr, shape, x_2d, op=op
    )
    if sparse_format == "COO":
        matrix = common._pytorch_sparse_coo_matrix(data, indices, indptr, shape)
    else:
        matrix, _ = common._pytorch_sparse_matrix(data, indices, indptr, shape)
    return (*event_benchmark(lambda: _pytorch_spmv(matrix, x_2d, op), warmup, iters), sparse_format)


def measure_vendor(data, indices, indptr, x, shape, op, warmup, iters):
    """Native same-device CSR baseline, with descriptors outside event measurement."""
    with _spmv_device_context(data.device):
        backend, reason = common._spmv_csr_sparse_ref_backend(
            data.dtype, indices.dtype, op=op
        )
        result = {
            "vendor_backend": backend or "N/A",
            "vendor_alg": "N/A",
            "vendor_ms": None,
            "vendor_reason": reason,
            "values": None,
        }
        if backend is None:
            return result
        if backend == "hipsparse":
            state = common._prepare_spmv_csr_ref_hipsparse(
                data, indices, indptr, x, shape, op=op
            )
            try:
                if not state.get("empty"):
                    from .gather_scatter import _set_hipsparse_stream

                    reason = _set_hipsparse_stream(state["handle"])
                    if reason:
                        result["vendor_reason"] = reason
                        return result
                value, ms = event_benchmark(
                    lambda: common._run_spmv_csr_ref_hipsparse_prepared(state),
                    warmup,
                    iters,
                )
                # The binding's selected enum is the source of truth.
                result["vendor_alg"] = str(state.get("alg", "empty"))
            finally:
                common._destroy_spmv_csr_ref_hipsparse_prepared(state)
        elif backend in ("cupy_cusparse", "iluvatar_legacy_cusparse"):
            if op != "non":
                result["vendor_reason"] = (
                    "CuPy transpose changes CSR storage; no native CSR transpose baseline exposed"
                )
                return result
            if common._is_iluvatar_runtime():
                # The CoreX package has no cupyx.cusparse module, which makes
                # common's generic-CuPy optional import unavailable.  Import
                # only the verified legacy path here; other backends retain
                # their existing shared imports and generic implementation.
                import cupy as cp
                import cupy.cusparse as cupy_cusparse
                import cupyx.scipy.sparse as cpx_sparse
            else:
                cp = common.cp
                cpx_sparse = common.cpx_sparse
            # Use the actual Torch stream on the input device for construction and timing.
            with cp.cuda.Device(data.device.index or 0):
                stream = common._torch_current_stream_ptr()
                if stream is None:
                    result["vendor_reason"] = "cannot identify the execution stream"
                    return result
                with cp.cuda.ExternalStream(stream):
                    if common._is_iluvatar_runtime():
                        # The verified CoreX legacy API consumes int32 CSR row
                        # offsets.  This setup conversion is outside events and
                        # leaves the operator's original index tensors intact.
                        legacy_indptr = (
                            indptr
                            if indptr.dtype == torch.int32
                            else indptr.to(torch.int32)
                        )
                        matrix_args = (
                            cp.from_dlpack(torch.utils.dlpack.to_dlpack(data)),
                            cp.from_dlpack(torch.utils.dlpack.to_dlpack(indices)),
                            cp.from_dlpack(torch.utils.dlpack.to_dlpack(legacy_indptr)),
                        )
                        vector = cp.from_dlpack(torch.utils.dlpack.to_dlpack(x))
                    else:
                        matrix_args = (
                            common._cupy_from_torch(data),
                            common._cupy_from_torch(indices),
                            common._cupy_from_torch(indptr),
                        )
                        vector = common._cupy_from_torch(x)
                    matrix = cpx_sparse.csr_matrix(matrix_args, shape=shape)
                    if common._is_iluvatar_runtime():
                        # CoreX generic SpMV has a broken buffer-size query.  Its
                        # legacy csrmv entry point is independently validated for
                        # fp32/int32/non and takes a reusable output buffer.
                        output_cp = cp.empty(shape[0], dtype=vector.dtype)
                        value_cp, ms = event_benchmark(
                            lambda: cupy_cusparse.csrmv(
                                matrix, vector, y=output_cp
                            ),
                            warmup,
                            iters,
                        )
                        result["vendor_alg"] = "cupy_legacy_csrmv"
                    else:
                        value_cp, ms = event_benchmark(
                            lambda: matrix @ vector, warmup, iters
                        )
                        result["vendor_alg"] = "cupy_csr_matvec (library selected)"
                    if common._is_iluvatar_runtime():
                        value = torch.utils.dlpack.from_dlpack(value_cp.toDlpack())
                    else:
                        value = common._torch_from_cupy(value_cp)
        elif backend == "torch":
            value, ms, sparse_format = _measure_pytorch_spmv(
                data, indices, indptr, x, shape, op, warmup, iters
            )
            result["vendor_alg"] = f"torch_sparse_{sparse_format.lower()}_matvec"
        else:
            result["vendor_reason"] = f"no event-timed CSR baseline for {backend}"
            return result
        result.update(values=value, vendor_ms=ms, vendor_reason=None)
        return result
