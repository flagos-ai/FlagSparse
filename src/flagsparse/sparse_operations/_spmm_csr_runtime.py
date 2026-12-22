# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-call GPU execution plans for CSR SpMM. Nothing is attached to prepared."""

from contextlib import contextmanager, nullcontext
from math import gcd

import torch
import triton
import triton.language as tl

from . import _common as common
from . import _spmm_csr_config as policy
from ._spmm_csr_kernels import panel_staged_mixed_kernel, finish_kernel, reduce_kernel, row_panel_kernel, rows_kernel
from ._spmm_csr_kernels import nnz_segment_panel_atomic_kernel, shared_multipanel_kernel, multipanel_layout


def output_has_internal_overlap(out):
    """Check rank-one/two output strides without rejecting sliced views."""
    if out.numel() == 0:
        return False
    axes = [(size, abs(stride)) for size, stride in zip(out.shape, out.stride()) if size > 1]
    if any(stride == 0 for _, stride in axes):
        return True
    if len(axes) < 2:
        return False
    (rows, row_stride), (cols, col_stride) = axes
    divisor = gcd(row_stride, col_stride)
    return rows > col_stride // divisor and cols > row_stride // divisor


def backend_caps(device):
    from ._hcu import compiler_backend
    backend = common._backend_name()
    compiler = compiler_backend()
    try:
        with common._ACCEL.device(device) if backend == "rocm" else nullcontext():
            driver = triton.runtime.driver.active
            target = driver.get_current_target()
            props = common._ACCEL.get_device_properties(device)
            shared_memory = getattr(props, "shared_memory_per_block", None)
            if shared_memory is None:
                shared_memory = getattr(props, "sharedMemPerBlock", 0)
            shared_memory = int(shared_memory or 0)
            if (backend == "rocm" and getattr(target, "backend", None) == "hip"
                    and compiler == "hcu" and shared_memory <= 0):
                # DTK PyTorch builds may omit LDS capacity. The HCU driver
                # exposes hipDeviceProp_t.sharedMemPerBlock as max_shared_mem.
                # Query the selected logical device while its context is active.
                try:
                    driver_props = driver.utils.get_device_properties(driver.get_current_device())
                    shared_memory = int(driver_props.get("max_shared_mem", 0) or 0)
                except (AttributeError, RuntimeError, NotImplementedError):
                    shared_memory = 0
    except (AttributeError, RuntimeError, NotImplementedError) as exc:
        raise NotImplementedError(f"cannot discover {backend} target capabilities: {exc}") from exc
    target_name = str(getattr(target, "backend", "unknown"))
    def property_value(*names, default=None):
        for name in names:
            value = getattr(props, name, None)
            if value is not None:
                return value
        return default

    def capability(*names, default=None):
        value = property_value(*names, default=default)
        return None if value is None else bool(value)

    subgroup = int(getattr(target, "warp_size", 0) or getattr(props, "warp_size", 0))
    # CUDA/HIP document these launch limits. Other targets must expose theirs.
    documented_cuda_hip = backend in ("cuda", "rocm") and target_name in ("cuda", "hip")
    limit = int(property_value("max_threads_per_block", "max_work_group_size", "maxThreadsPerBlock", default=0) or
                (1024 if documented_cuda_hip else 0))
    warps = tuple(getattr(props, "legal_num_warps", ()) or
                  (tuple(w for w in (1, 2, 4, 8) if w * subgroup <= limit)
                   if subgroup and limit else ()))
    return policy.BackendCaps(
        backend, target_name, str(getattr(target, "arch", "unknown")), subgroup, limit, warps,
        fp64=capability("supports_fp64", "has_fp64", default=True if documented_cuda_hip else None),
        int64=capability("supports_int64", default=True if documented_cuda_hip else None),
        reduction=capability("supports_reduction", default=True if documented_cuda_hip else None),
        stable_sort=capability("supports_stable_sort", default=True if backend in ("cuda", "rocm") else None),
        scan=capability("supports_scan", default=True if backend in ("cuda", "rocm") else None),
        int32_atomic=capability("supports_int32_atomic", default=True if documented_cuda_hip else None),
        fp32_atomic=capability("supports_fp32_atomic", default=True if documented_cuda_hip else None),
        fp64_atomic=capability("supports_fp64_atomic", default=(
            True if backend == "rocm" and target_name == "hip" else
            int(getattr(props, "major", 0)) >= 6 if backend == "cuda" and target_name == "cuda" else None)),
        shared_memory_per_block=shared_memory,
        compiler_backend=compiler,
    )


class Phases:
    def __init__(self, enabled):
        self.enabled = enabled
        self.events = {"process_gpu_ms": [], "compute_ms": []}

    @contextmanager
    def measure(self, phase):
        if not self.enabled:
            yield
            return
        start = common._ACCEL.Event(enable_timing=True)
        end = common._ACCEL.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.events[phase].append((start, end))

    def results(self):
        if not self.enabled:
            return {}
        common._ACCEL.synchronize()
        return {key: sum(a.elapsed_time(b) for a, b in pairs)
                for key, pairs in self.events.items()}


def _view(tensor):
    return torch.view_as_real(tensor) if tensor.is_complex() else tensor


def _prefix(counts):
    return torch.cat((counts.new_zeros(1), torch.cumsum(counts, 0, dtype=torch.int64)))


def _classify(lengths, short, long):
    codes = (lengths > short).to(torch.int64) + (lengths > long).to(torch.int64)
    order = torch.argsort(codes, stable=True)
    counts = torch.bincount(codes, minlength=3).tolist()
    a, b, c = counts
    return order[:a], order[a:a + b], order[a + b:a + b + c]


def run(prepared, B, *, algorithm, config, config_meta, timing=False,
        diagnostics=False, dense_layout="row", out=None, out_dtype=None):
    cfg = config
    output_dtype = B.dtype if out_dtype is None else out_dtype
    fp32_output = output_dtype in (torch.float16, torch.bfloat16) and algorithm in ("csr_split_nnz_reduce", "csr_adaptive_tile_split")
    buffer_dtype = torch.float32 if fp32_output else output_dtype
    phases = Phases(timing)
    m, n = prepared.n_rows, int(B.shape[1])
    complex_input = prepared.data.is_complex()
    acc = tl.float64 if output_dtype in (torch.float64, torch.complex128) else tl.float32
    launch = dict(num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    counts = {"tile_rows": 0, "kparallel_rows": 0, "split_rows": 0, "panel_rows": 0}
    stats = dict(segment_count=0, reduction_levels=0, workspace_peak_bytes=0,
                 descriptor_peak_bytes_estimate=0, segment_batches=0)
    multipanel_meta = {}
    logical_output_copy_back = (algorithm in ("csr_shared_multipanel", "csr_row_panel", "csr_row_kparallel") and out is not None
                           and (out.is_conj() or out.is_neg()))
    if algorithm == "csr_shared_multipanel":
        layouts, multipanel_meta = multipanel_layout(cfg, backend_caps(B.device))
    if algorithm == "csr_nnz_segment_panel_atomic":
        if out is not None and (out.is_conj() or out.is_neg()):
            raise ValueError("out must not be a lazy conjugate or negative view")
        with phases.measure("compute_ms"):
            A = prepared.data.resolve_conj().resolve_neg().contiguous()
            B = B.resolve_conj().resolve_neg()
            half_output = output_dtype in (torch.float16, torch.bfloat16)
            dtype = torch.float32 if half_output else output_dtype
            C = out if out is not None and not half_output else (
                torch.empty_strided((m, n), (1, max(m, 1)), device=B.device, dtype=dtype)
                if dense_layout == "col" else torch.empty((m, n), device=B.device, dtype=dtype))
            C.zero_()
            # Do not flatten complex strided views: flattening may allocate a copy.
            view = lambda t: torch.view_as_real(t) if complex_input else t
            if m and n and A.numel():
                nnz_segment_panel_atomic_kernel[(triton.cdiv(A.numel(), cfg["block_nnz"]), triton.cdiv(n, cfg["block_n"]))](
                    view(A), prepared.kernel_indices, prepared.kernel_indptr, view(B), view(C),
                    m, n, A.numel(), *B.stride(), *C.stride(), cfg["block_nnz"], cfg["block_n"],
                    complex_input, acc, cfg["atomic_mode"] == "all", **launch)
            workspace = C.numel() * C.element_size() if half_output else 0
            if half_output:
                if out is not None:
                    out.copy_(C)
                    C = out
                else:
                    C = C.to(output_dtype)
        meta = dict(config_meta, config=dict(cfg), algorithm=algorithm,
                    implementation_version=policy.IMPLEMENTATION_VERSION,
                    a_dtype=str(A.dtype), rhs_dtype=str(B.dtype), output_dtype=str(output_dtype),
                    compute_dtype="float64" if acc == tl.float64 else "float32",
                    process_cpu_ms=0.0, validation="unverified", b_stride=tuple(B.stride()),
                    c_stride=tuple(C.stride()), dense_layout=dense_layout,
                    output_layout="col" if C.stride(0) == 1 else "row" if C.stride(1) == 1 else "strided",
                    component_dtype="float64" if acc == tl.float64 else "float32",
                    atomic_mode=cfg["atomic_mode"],
                    execution_path="native_csr_nnz_segment_panel_atomic", initialization="zero",
                    owner_search="rank1_upper_bound",
                    output_conversion="fp32_to_output" if half_output else "none",
                    output_buffer="user_out" if out is not None and not half_output else "allocated",
                    workspace_peak_bytes=workspace, descriptor_peak_bytes_estimate=0)
        meta.update(phases.results())
        return C, meta
    if algorithm == "csr_nnz_panel_reduce":
        from ._spmv_csr_nnz import run_mixed

        with phases.measure("compute_ms"):
            B = B.resolve_conj().resolve_neg()
            C = out if out is not None else (
                torch.empty_strided((m, n), (1, max(m, 1)), device=B.device, dtype=output_dtype)
                if dense_layout == "col" else torch.empty((m, n), device=B.device, dtype=output_dtype))
        nnz_config = dict(block_nnz=cfg["block_k"], block_n=cfg["block_n"],
                          num_warps=cfg["num_warps"], reduce_block_size=cfg["reduce_block_size"],
                          workspace_bytes=cfg["workspace_bytes"], plan_mode=cfg["plan_mode"])
        stats = run_mixed(prepared, B, C, nnz_config, phases)
        meta = dict(config_meta, config=dict(cfg), algorithm=algorithm,
                    implementation_version=policy.IMPLEMENTATION_VERSION,
                    compute_dtype="float32", output_dtype=str(output_dtype),
                    a_dtype=str(prepared.data.dtype), rhs_dtype=str(B.dtype),
                    process_cpu_ms=0.0, validation="unverified", b_stride=tuple(B.stride()),
                    c_stride=tuple(C.stride()), **stats)
        meta.update(phases.results())
        return C, meta
    with phases.measure("compute_ms"):
        # Resolving lazy views is numerical input handling and remains inside run.
        A = prepared.data.resolve_conj().resolve_neg().contiguous()
        B = B.resolve_conj().resolve_neg()
        C = out if out is not None and not fp32_output and not logical_output_copy_back else (torch.empty_strided((m, n), (1, max(m, 1)), device=B.device, dtype=buffer_dtype)
             if dense_layout == "col" else torch.empty((m, n), device=B.device, dtype=buffer_dtype))
        if algorithm in ("csr_split_nnz_reduce", "csr_adaptive_tile_split"):
            C.zero_()
        if algorithm == "csr_shared_multipanel":
            multipanel_compute_stride = tuple(C.stride())
        if logical_output_copy_back:
            stats["workspace_peak_bytes"] = C.numel() * C.element_size()

    def rows(row_ids, tile=False):
        size = m if row_ids is None else row_ids.numel()
        if not size or not n:
            return
        r = cfg["tile_rows"] if tile else 1
        bk = cfg["tile_k"] if tile else cfg["block_k"]
        bn = cfg["tile_n"] if tile else cfg["block_n"] * cfg["panels"]
        with phases.measure("compute_ms"):
            rows_kernel[(triton.cdiv(size, r), triton.cdiv(n, bn))](
                _view(A), prepared.kernel_indices, prepared.kernel_indptr, _view(B), _view(C),
                prepared.kernel_indptr if row_ids is None else row_ids,
                prepared.kernel_indptr, prepared.kernel_indptr, size, n,
                B.stride(0), B.stride(1), C.stride(0), C.stride(1), 0,
                r, bk, bn, row_ids is not None, False, complex_input, acc, **launch)

    if m and n:
        if algorithm == "csr_shared_multipanel":
            with phases.measure("compute_ms"):
                compiled = shared_multipanel_kernel[(triton.cdiv(m, cfg["tile_rows"]),
                                         triton.cdiv(n, cfg["panels"] * cfg["block_n"]))](
                    _view(A), prepared.kernel_indices, prepared.kernel_indptr, _view(B), _view(C),
                    m, n, *B.stride(), *C.stride(), cfg["tile_rows"], cfg["panels"], cfg["block_k"],
                    cfg["block_n"], cfg["panel_accumulators"], cfg["staging"] == "shared",
                    complex_input, acc, layouts, **launch)
                from ._spmv_csr_kernels import _portfolio_compiled
                _portfolio_compiled(compiled, algorithm)
            counts["panel_rows"] = m
        elif algorithm == "csr_panel_staged_mixed":
            with phases.measure("compute_ms"):
                panel_staged_mixed_kernel[(triton.cdiv(m, cfg["tile_rows"]), triton.cdiv(n, cfg["tile_n"]))](
                    A, prepared.kernel_indices, prepared.kernel_indptr, B, C,
                    m, n, *B.stride(), *C.stride(), cfg["tile_rows"], cfg["tile_n"],
                    cfg["panel_load_nnz"], cfg["panel_accumulators"], cfg["value_stage"] == "compute", **launch)
            counts["panel_rows"] = m
        elif algorithm == "csr_row_panel":
            with phases.measure("compute_ms"):
                row_panel_kernel[(triton.cdiv(m, cfg["tile_rows"]), triton.cdiv(n, cfg["tile_n"]))](
                    _view(A), prepared.kernel_indices, prepared.kernel_indptr, _view(B), _view(C),
                    m, n, B.stride(0), B.stride(1), C.stride(0), C.stride(1),
                    cfg["tile_rows"], cfg["tile_n"], cfg["panel_accumulators"], complex_input, acc,
                    LOAD_NNZ=cfg["panel_load_nnz"],
                    **launch)
            counts["panel_rows"] = m
        elif algorithm == "csr_row_tile":
            rows(None, True)
            counts["tile_rows"] = m
        elif algorithm == "csr_row_kparallel":
            rows(None)
            counts["kparallel_rows"] = m
        else:
            with phases.measure("process_gpu_ms"):
                lengths = prepared.kernel_indptr[1:] - prepared.kernel_indptr[:-1]
                if algorithm == "csr_adaptive_tile_split":
                    short, medium, long = _classify(
                        lengths, cfg["short_row_threshold"], cfg["split_row_threshold"])
                else:
                    short, medium, long = _classify(lengths, cfg["segment_nnz"], cfg["segment_nnz"])
                    medium = short
                    short = short[:0]
            rows(short, True)
            rows(medium)
            counts.update(tile_rows=short.numel(), kparallel_rows=medium.numel(), split_rows=long.numel())
            if long.numel():
                _split(prepared, A, B, C, long, cfg, phases, stats, complex_input, acc, launch)
    if logical_output_copy_back:
        with phases.measure("compute_ms"):
            # copy_ applies the destination's logical conjugate/negative bits;
            # raw device pointer writes cannot preserve those view semantics.
            out.copy_(C)
            C = out
    if fp32_output:
        with phases.measure("compute_ms"):
            C = C.to(output_dtype)
            if out is not None:
                out.copy_(C)
                C = out
    meta = dict(config_meta, config=dict(cfg), algorithm=algorithm,
                a_dtype=str(prepared.data.dtype), rhs_dtype=str(B.dtype),
                output_dtype=str(output_dtype),
                implementation_version=policy.IMPLEMENTATION_VERSION,
                compute_dtype="float64" if acc == tl.float64 else "float32",
                complex_component_dtype=("float64" if acc == tl.float64 else "float32") if complex_input else None,
                validation="unverified", process_cpu_ms=0.0,
                dense_layout=dense_layout, b_stride=tuple(B.stride()), c_stride=tuple(C.stride()),
                output_layout=("row" if C.is_contiguous() else "col" if C.T.is_contiguous() else "strided"), **counts, **stats)
    if algorithm == "csr_panel_staged_mixed":
        meta.update(implementation_version=1, panel_load_nnz=cfg["panel_load_nnz"],
                    value_stage=cfg["value_stage"], execution_path="native_csr_staged_panel",
                    output_buffer="user_out" if out is not None else "direct_output")
    if algorithm in ("csr_row_panel", "csr_row_kparallel"):
        meta.update(execution_path=f"native_{algorithm}", input_conversion="on_load",
                    output_conversion="copy_to_logical_view" if logical_output_copy_back else "none",
                    output_buffer="temporary_for_lazy_out" if logical_output_copy_back else "user_out" if out is not None else "direct_output")
    if algorithm == "csr_shared_multipanel":
        meta.update(multipanel_meta, implementation_version=1, staging=cfg["staging"],
                    execution_path="native_csr_shared_multipanel" if cfg["staging"] == "shared" else "native_csr_register_multipanel",
                    shared_bytes=config_meta["shared_bytes"], barriers_per_chunk=2 if cfg["staging"] == "shared" else 0,
                    loop_control="scalar_max_row_length", control_pointer_loads_per_cta=2 * cfg["tile_rows"],
                    compute_c_stride=multipanel_compute_stride,
                    output_conversion="copy_to_logical_view" if logical_output_copy_back else "none",
                    output_buffer="temporary_for_lazy_out" if logical_output_copy_back else "user_out" if out is not None else "direct_output")
    meta.update(phases.results())
    if diagnostics:
        meta["diagnostics"] = {**counts, **stats, "config": dict(cfg),
                               "launch_config_scope": "all_paths", "num_warps": cfg["num_warps"],
                               "num_stages": cfg["num_stages"]}
    return C, meta


def _split(prepared, A, B, C, rows, cfg, phases, stats, complex_input, acc, launch):
    n = B.shape[1]
    bn = cfg["block_n"]
    # C is already FP32 for narrow output and FP64 for the FP32 -> FP64 route.
    # Every level must retain that precision, including cross-batch partials.
    partial_dtype = C.dtype
    element_bytes = C.element_size()
    # Three equally sized numeric slabs bound X/Y plus allocation transition.
    wave, capacity = policy.workspace_geometry(n, element_bytes, cfg)
    with phases.measure("process_gpu_ms"):
        starts = prepared.kernel_indptr[rows]
        lengths = prepared.kernel_indptr[rows + 1] - starts
        segment_counts = torch.div(lengths + cfg["segment_nnz"] - 1, cfg["segment_nnz"], rounding_mode="floor")
        offsets = _prefix(segment_counts)
        total = int(offsets[-1].item())
    stats["segment_count"] = total
    stats["descriptor_peak_bytes_estimate"] = (starts.numel() * 3 + offsets.numel()) * 8
    for col in range(0, n, wave):
        width = min(wave, n - col)
        for first in range(0, total, capacity):
            last = min(total, first + capacity)
            size = last - first
            stats["segment_batches"] += 1
            with phases.measure("process_gpu_ms"):
                ids = torch.arange(first, last, device=B.device, dtype=torch.int64)
                owners = torch.searchsorted(offsets[1:], ids, right=True)
                seg_rows = rows[owners]
                seg_start = starts[owners] + (ids - offsets[owners]) * cfg["segment_nnz"]
                seg_end = torch.minimum(seg_start + cfg["segment_nnz"], prepared.kernel_indptr[seg_rows + 1])
                local_offsets = offsets.clamp(first, last) - first
                local_counts = local_offsets[1:] - local_offsets[:-1]
                # Full-row descriptor arrays are separate from the numeric workspace.
                stats["descriptor_peak_bytes_estimate"] = max(stats["descriptor_peak_bytes_estimate"],
                    (starts.numel() * 3 + offsets.numel() * 4 + size * 5) * 8)
            with phases.measure("compute_ms"):
                partial = torch.empty((size, width), device=B.device, dtype=partial_dtype)
                rows_kernel[(size, triton.cdiv(width, bn))](
                    _view(A), prepared.kernel_indices, prepared.kernel_indptr, _view(B), _view(partial),
                    seg_rows, seg_start, seg_end, size, width, B.stride(0), B.stride(1), width, 1, col,
                    1, cfg["block_k"], bn, True, True, complex_input, acc, **launch)
            peak = partial.numel() * element_bytes
            levels = 0
            while True:
                with phases.measure("process_gpu_ms"):
                    maximum = int(local_counts.max().item())
                if maximum <= 1:
                    break
                with phases.measure("process_gpu_ms"):
                    next_counts = torch.div(local_counts + cfg["reduce_block_size"] - 1,
                                            cfg["reduce_block_size"], rounding_mode="floor")
                    next_offsets = _prefix(next_counts)
                    next_size = int(next_offsets[-1].item())
                    group_ids = torch.arange(next_size, device=B.device, dtype=torch.int64)
                    group_rows = torch.searchsorted(next_offsets[1:], group_ids, right=True)
                    reduce_starts = local_offsets[group_rows] + (group_ids - next_offsets[group_rows]) * cfg["reduce_block_size"]
                    reduce_ends = torch.minimum(reduce_starts + cfg["reduce_block_size"], local_offsets[group_rows + 1])
                with phases.measure("compute_ms"):
                    reduced = torch.empty((next_size, width), device=B.device, dtype=partial_dtype)
                    peak = max(peak, (partial.numel() + reduced.numel()) * element_bytes)
                    reduce_kernel[(next_size, triton.cdiv(width, bn))](
                        _view(partial), _view(reduced), reduce_starts, reduce_ends, width,
                        cfg["reduce_block_size"], bn, complex_input, acc, **launch)
                    partial = reduced
                    del reduced
                local_counts, local_offsets = next_counts, next_offsets
                levels += 1
            with phases.measure("compute_ms"):
                finish_kernel[(rows.numel(), triton.cdiv(width, bn))](
                    _view(partial), _view(C), rows, local_offsets, local_counts, width, col,
                    C.stride(0), C.stride(1), bn, complex_input, **launch)
                del partial
            stats["workspace_peak_bytes"] = max(stats["workspace_peak_bytes"], peak)
            stats["reduction_levels"] = max(stats["reduction_levels"], levels)
