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

"""AlphaSparse-style CSR SpMM route benchmark.

This test is intentionally route-based: each output row represents one
algorithm for one matrix/dtype/op case, so future CSR algorithms can be swept
and ranked without changing the CSV schema.
"""

import argparse
import csv
import glob
import json
import itertools
import math
import time
import traceback
import os
import sys
from pathlib import Path

import torch

from benchmark_utils import ACCEL, accelerator_device

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

if __package__:
    from .utils import filtered_avg_ms, cupy_event_benchmark_filtered, operator_benchmark_filtered, sparse_work_metrics, sparse_reference_metrics
else:
    from utils import filtered_avg_ms, cupy_event_benchmark_filtered, operator_benchmark_filtered, sparse_work_metrics, sparse_reference_metrics

import flagsparse as fs
from flagsparse.sparse_operations import _common as fs_common
import flagsparse.sparse_operations.spmm_csr as spmm_ops

from test_spmm import (
    _build_dense_matrix,
    _build_pytorch_reference,
    _normalize_csv_path,
    load_mtx_to_csr_torch,
)

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}
INDEX_DTYPE_MAP = {
    "int32": torch.int32,
    "int64": torch.int64,
}
DEFAULT_DTYPE_NAMES = ("float32", "float64", "complex64", "complex128")
DEFAULT_RUN_DTYPE_NAMES = ("float32", "float64")
DEFAULT_INDEX_DTYPE_NAMES = ("int32", "int64")
DEFAULT_OP_NAMES = tuple(spmm_ops.SPMM_OP_NAMES.values())
CUSPARSE_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
TLE_CSR_SPMM_ALGORITHMS = {"alpha_alg1_tle_opt", "alpha_alg1_tle_opt2", "csr_shared_multipanel"}

PERF_FIELDS = [
    "metadata",
    "matrix",
    "dtype",
    "index_dtype",
    "indptr_dtype",
    "op",
    "op_b",
    "layout",
    "alg",
    "n_rows",
    "n_cols",
    "nnz",
    "dense_cols",
    "b_stride",
    "c_stride",
    "ms",
    "gpu_ms",
    "process_cpu_ms",
    "torch_ms",
    "cusparse_ms",
    "torch_vs_alg_speedup",
    "cusparse_vs_alg_speedup",
    "err_vs_torch",
    "err_vs_cusparse",
    "status",
    "reason",
    "execution_error",
    "cusparse_reason",
]

TIMING_FIELDS = ["process_gpu_ms", "compute_ms"]
METRIC_FIELDS = ["metrics_model", "metrics_time_basis", "metrics_gpu_time_basis", "metrics_traffic_kind", "metrics_excludes", "gpu_gnnz_s", "useful_flops", "sparse_input_bytes",
                 "rhs_gather_bytes", "output_write_bytes", "logical_bytes", "arithmetic_intensity",
                 "useful_gflops", "logical_gbs", "gnnz_s", "gpu_useful_gflops", "gpu_logical_gbs",
                 "metrics_reason", "prepared_run_ms", "prepared_run_time_basis",
                 "prepared_useful_gflops", "prepared_logical_gbs", "reference_bandwidth_gbs",
                 "reference_bandwidth_source", "reference_peak_gflops", "reference_peak_source",
                 "logical_bw_ratio", "gpu_logical_bw_ratio", "logical_roofline_gflops", "gpu_logical_roofline_ratio"]

DIAG_FIELDS = [
    "matrix",
    "dtype",
    "index_dtype",
    "indptr_dtype",
    "op",
    "op_b",
    "dense_cols",
    "layout",
    "alg",
    "launch_config_scope",
    "launch_config_count",
    "bucket_count",
    "long_row_count",
    "long_part_count",
    "num_warps",
    "num_stages",
    "block_n",
    "block_nnz",
    "warp_size",
    "factor",
    "block_rows",
    "block_cols",
    "grid_m",
    "grid_n",
    "launch_version",
    "dense_layout",
    "b_stride",
    "c_stride",
    "output_layout",
]

BEST_FIELDS = [
    "matrix",
    "dtype",
    "index_dtype",
    "indptr_dtype",
    "op",
    "op_b",
    "dense_cols",
    "layout",
    "best_alg",
    "best_status",
    "best_ms",
    "best_gpu_ms",
    "best_torch_speedup",
    "best_cusparse_speedup",
]

LAYOUT_NAMES = ("row", "col")




def _dtype_name(dtype):
    return str(dtype).replace("torch.", "")


def _fmt(value, digits=4):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _normalize_layout_name(layout):
    token = str(layout).strip().lower()
    if token in ("row", "row_major", "row-major", "c", "c_order"):
        return "row"
    if token in (
        "col",
        "column",
        "col_major",
        "column_major",
        "col-major",
        "column-major",
        "f",
        "fortran",
    ):
        return "col"
    raise ValueError("layout must be one of: row, col, all")


def _layout_names(value):
    value = str(value).strip().lower()
    if value == "all":
        return list(LAYOUT_NAMES)
    return [_normalize_layout_name(value)]


def _materialize_dense_layout_for_test(tensor, layout):
    layout = _normalize_layout_name(layout)
    if layout == "row":
        return tensor.contiguous()
    out = torch.empty_strided(
        tuple(tensor.shape),
        (1, max(1, int(tensor.shape[0]))),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    out.copy_(tensor)
    return out


def _stride_string(tensor):
    if tensor is None:
        return ""
    return "x".join(str(int(v)) for v in tensor.stride())


def _reference_tolerance(dtype):
    if dtype in (torch.float32, torch.complex64):
        return 1.3e-6, 1e-3
    if dtype in (torch.float64, torch.complex128):
        return 1e-7, 1e-5
    if dtype == torch.float16:
        return 1e-3, 2e-3
    if dtype == torch.bfloat16:
        return 0.016, 1e-1
    return 1e-6, 1e-5


def _error_profile(candidate, reference, dtype):
    if candidate is None or reference is None:
        return {"global_err": None, "status": "SKIP"}
    atol, rtol = _reference_tolerance(dtype)
    if candidate.numel() == 0:
        return {"global_err": 0.0, "status": "PASS"}
    diff = torch.abs(candidate - reference).to(torch.float64)
    denom = (atol + rtol * torch.abs(reference)).to(torch.float64)
    ratio = diff / denom
    global_err = float(torch.max(ratio).item()) if ratio.numel() > 0 else 0.0
    return {"global_err": global_err, "status": "PASS" if global_err <= 1.0 else "FAIL"}


def _resolve_input_paths(input_paths):
    paths = []
    for path in input_paths:
        if os.path.isfile(path) and path.lower().endswith(".mtx"):
            paths.append(os.path.abspath(path))
        elif os.path.isdir(path):
            paths.extend(sorted(glob.glob(os.path.join(path, "*.mtx"))))
    return paths


def _parse_csv_names(value, all_names, option_name, explicit_names=None):
    value = str(value).strip().lower()
    if value == "all":
        return list(all_names)
    allowed = tuple(all_names if explicit_names is None else explicit_names)
    names = [token.strip().lower() for token in value.split(",") if token.strip()]
    if not names:
        raise ValueError(f"{option_name} must not be empty")
    invalid = [name for name in names if name not in allowed]
    if invalid:
        raise ValueError(
            f"unsupported {option_name}: {', '.join(invalid)}; allowed: all,{','.join(allowed)}"
        )
    return names


def _parse_algs(value):
    value = str(value).strip().lower()
    if value == "compare":
        value = "all"
    if value in ("auto", "all"):
        return [value]
    allowed = set(fs.SPMM_CSR_ALGORITHMS)
    names = [token.strip().lower() for token in value.split(",") if token.strip()]
    if not names:
        raise ValueError("--alg must not be empty")
    invalid = [name for name in names if name not in allowed]
    if invalid:
        raise ValueError(
            f"unsupported --alg: {', '.join(invalid)}; allowed: auto,all,{','.join(sorted(allowed))}"
        )
    return names


def _index_pairs(index_names, indptr_names):
    """Preserve paired legacy defaults; explicit pointer types form a product."""
    if indptr_names is None:
        return [(name, name) for name in index_names]
    return list(itertools.product(index_names, indptr_names))


def _expand_algs(alg_names, op, dtype, exclude_tle=False, exclude_raw=False):
    expanded = []
    for alg in alg_names:
        if alg == "all":
            expanded.extend(fs.list_spmm_csr_algorithms(op=op, dtype=dtype))
        elif alg == "auto":
            expanded.append("auto")
        else:
            expanded.append(alg)
    if exclude_tle:
        expanded = [
            alg
            for alg in expanded
            if alg not in TLE_CSR_SPMM_ALGORITHMS
            and fs.resolve_spmm_csr_algorithm(alg, op, dtype).name
            not in TLE_CSR_SPMM_ALGORITHMS
        ]
    if exclude_raw:
        # Current SpMM registry is entirely non-Raw. Consume the common switch
        # through specs so a future Raw addition cannot silently enter this sweep.
        for alg in expanded:
            name = fs.resolve_spmm_csr_algorithm(alg, op, dtype).name
            if fs.get_spmm_csr_algorithm_spec(name).get("uses_tle_raw", False) and alg in alg_names:
                raise ValueError(f"explicit Raw algorithm {alg} conflicts with --exclude-raw")
        expanded = [alg for alg in expanded if not fs.get_spmm_csr_algorithm_spec(
            fs.resolve_spmm_csr_algorithm(alg, op, dtype).name).get("uses_tle_raw", False)]
    deduped = []
    for alg in expanded:
        if alg not in deduped:
            deduped.append(alg)
    return deduped


def _selected_tle_algs(alg_names):
    selected = set()
    for alg in alg_names:
        if alg == "all":
            selected.update(("alpha_alg1_tle_opt", "alpha_alg1_tle_opt2"))
        elif alg in ("alpha_alg1_tle_opt", "alpha_alg1_tle_opt2"):
            selected.add(alg)
    return tuple(
        name
        for name in ("alpha_alg1_tle_opt", "alpha_alg1_tle_opt2")
        if name in selected
    )


def _print_tle_availability(alg_names):
    selected = _selected_tle_algs(alg_names)
    if not selected:
        return
    checks = {
        "alpha_alg1_tle_opt": (
            fs.is_alpha_spmm_alg1_tle_opt_available,
            fs.alpha_spmm_alg1_tle_opt_unavailable_reason,
        ),
        "alpha_alg1_tle_opt2": (
            fs.is_alpha_spmm_alg1_tle_opt2_available,
            fs.alpha_spmm_alg1_tle_opt2_unavailable_reason,
        ),
    }
    print("TLE runtime availability:")
    for name in selected:
        available_fn, reason_fn = checks[name]
        available = bool(available_fn())
        print(f"{name}: {'available' if available else 'unavailable'}")
        if not available:
            print(f"  reason: {reason_fn()}")


def _cuda_event_benchmark(op, warmup, iters):
    out = op()  # Mandatory cold/JIT call stays outside events, even with warmup=0.
    for _ in range(max(0, int(warmup))):
        out = op()
    ACCEL.synchronize()
    samples = []
    for _ in range(max(1, int(iters))):
        start = ACCEL.Event(enable_timing=True)
        end = ACCEL.Event(enable_timing=True)
        start.record()
        out = op()
        end.record()
        ACCEL.synchronize()
        samples.append(start.elapsed_time(end))
    return out, filtered_avg_ms(samples)


def _cupy_event_benchmark(op, warmup, iters):
    return cupy_event_benchmark_filtered(op, warmup, iters)


def _time_route(
    prepared, B, alg, warmup, iters, timing=False, diagnose=False, layout="row", config=None, op_b="non"
):
    out, measured, _ = operator_benchmark_filtered(
        lambda: fs.flagsparse_spmm_csr_run(prepared, B, alg=alg, dense_layout=layout, config=config, op_b=op_b, return_time=True, return_meta=True),
        warmup,
        iters,
    )
    _, meta = fs.flagsparse_spmm_csr_run(
        prepared,
        B,
        alg=alg,
        dense_layout=layout,
        config=config,
        op_b=op_b,
        return_meta=True,
        timing=bool(timing),
        diagnostics=bool(diagnose),
    )
    process_cpu_ms = measured["process_cpu_ms"]
    gpu_ms = measured["gpu_ms"]
    meta.update(gpu_ms=gpu_ms, process_cpu_ms=process_cpu_ms,
                operator_ms=measured["ms"], op_total_ms=measured["ms"])
    row = {
        "metadata": json.dumps(meta, default=str, ensure_ascii=False),
        "alg": meta.get("alg", alg),
        "ms": process_cpu_ms + gpu_ms,
        "gpu_ms": gpu_ms,
        "process_cpu_ms": process_cpu_ms,
        "process_gpu_ms": None,
        "compute_ms": None,
        "dense_layout": meta.get("dense_layout", layout),
        "b_stride": meta.get("b_stride"),
        "c_stride": meta.get("c_stride"),
        "output_layout": meta.get("output_layout"),
        "diagnostics": meta.get("diagnostics", {}),
        "out": out,
    }
    if timing:
        row["process_gpu_ms"] = meta.get("process_gpu_ms")
        row["compute_ms"] = meta.get("compute_ms")
        if row["compute_ms"] is None and row["alg"] == "csr_base":
            row["compute_ms"] = gpu_ms
        if row["process_gpu_ms"] is None and row["alg"] == "csr_base":
            row["process_gpu_ms"] = 0.0
    return row


def _skip_row(
    path,
    dtype,
    index_dtype_name,
    op,
    layout,
    alg,
    shape,
    nnz,
    dense_cols,
    b_stride,
    torch_ms,
    cusparse_ms,
    reason,
    timing,
    cusparse_reason="",
):
    n_rows, n_cols = shape
    row = {
        "matrix": os.path.basename(path),
        "dtype": _dtype_name(dtype),
        "index_dtype": index_dtype_name,
        "op": op,
        "layout": layout,
        "alg": alg,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "nnz": int(nnz),
        "dense_cols": dense_cols,
        "b_stride": b_stride,
        "c_stride": "",
        "ms": None,
        "gpu_ms": None,
        "process_cpu_ms": None,
        "torch_ms": torch_ms,
        "cusparse_ms": cusparse_ms,
        "torch_vs_alg_speedup": None,
        "cusparse_vs_alg_speedup": None,
        "err_vs_torch": None,
        "err_vs_cusparse": None,
        "status": "SKIP",
        "reason": reason,
        "cusparse_reason": cusparse_reason or "",
    }
    if timing:
        row["process_gpu_ms"] = None
        row["compute_ms"] = None
    return row


def _vendor_label():
    return fs_common._expected_vendor_sparse_label()


def _vendor_column_label():
    return fs_common._expected_vendor_sparse_short().lower()


def _time_vendor_sparse_ref(
    data, indices, indptr, shape, B, op, warmup, iters, layout="row"
):
    vendor = fs_common._expected_vendor_sparse_backend()
    if vendor == "hipsparse":
        try:
            sparse_ref = spmm_ops._benchmark_spmm_csr_sparse_ref(
                data,
                indices,
                indptr,
                B,
                shape,
                warmup=warmup,
                iters=iters,
                op=op,
                dense_layout=layout,
            )
        except Exception as exc:
            return None, None, str(exc)
        if sparse_ref["backend"] is None:
            return None, None, sparse_ref["reason"]
        return sparse_ref["values"], sparse_ref["ms"], None
    if vendor != "cupy_cusparse":
        return (
            None,
            None,
            f"{fs_common._sparse_backend_label(vendor)} CSR SpMM baseline is not wired for this runner",
        )

    if data.dtype not in CUSPARSE_DTYPES:
        return None, None, "dtype not supported by CuPy/cuSPARSE reference"
    if op != "non":
        return (
            None,
            None,
            f"CuPy/cuSPARSE CSR SpMM baseline supports op=non only in this runner; op={op} is unsupported",
        )
    if layout != "row":
        return (
            None,
            None,
            f"CuPy/cuSPARSE CSR SpMM baseline supports row-major dense RHS only in this runner; layout={layout} is unsupported",
        )
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cpx_sparse
    except Exception as exc:
        return None, None, f"CuPy/cuSPARSE unavailable: {exc}"
    try:
        data_cp = cp.from_dlpack(torch.utils.dlpack.to_dlpack(data))
        indices_cp = cp.from_dlpack(
            torch.utils.dlpack.to_dlpack(indices.to(torch.int64))
        )
        indptr_cp = cp.from_dlpack(torch.utils.dlpack.to_dlpack(indptr))
        B_cp = cp.from_dlpack(torch.utils.dlpack.to_dlpack(B))
        A = cpx_sparse.csr_matrix((data_cp, indices_cp, indptr_cp), shape=shape)
        out_cp, ms = _cupy_event_benchmark(lambda: A @ B_cp, warmup, iters)
        out = torch.utils.dlpack.from_dlpack(out_cp.toDlpack())
        return out, ms, None
    except Exception as exc:
        return None, None, str(exc)


def run_one_case(
    path,
    dtype,
    index_dtype_name,
    index_dtype,
    op,
    layout,
    alg_names,
    dense_cols,
    warmup,
    iters,
    run_cusparse,
    timing,
    diagnose,
    exclude_tle=False,
    config=None,
    op_b="non", exclude_raw=False, perf_metrics=False, reference_options=None, emit_row=None,
    diagnostic_args=None, diagnostic_cache=None,
    indptr_dtype_name=None,
):
    device = accelerator_device()
    if path == "synthetic":
        # Direct CSR preserves duplicates and includes an empty row and K tails.
        lengths = torch.tensor([0, 1, 65, 3, 129], device=device, dtype=torch.int64)
        indptr = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
        offsets = torch.arange(198, device=device)
        indices = (offsets * 13) % 71
        real = ((offsets % 11) - 5).to(torch.float64) / 32
        data = (torch.complex(real, real.flip(0) / 2) if dtype.is_complex else real).to(dtype)
        shape = (5, 71)
    else:
        data, indices, indptr, shape = load_mtx_to_csr_torch(path, dtype=dtype, device=device)
    indices = indices.to(index_dtype)
    indptr_dtype_name = index_dtype_name if indptr_dtype_name is None else indptr_dtype_name
    indptr = indptr.to(INDEX_DTYPE_MAP[indptr_dtype_name])
    n_rows, n_cols = shape
    b_rows = n_rows if op in ("trans", "conj") else n_cols
    effective_b = _materialize_dense_layout_for_test(
        _build_dense_matrix(b_rows, dense_cols, dtype, device),
        layout,
    )
    B = effective_b if op_b == "non" else effective_b.T
    if op_b == "conj":
        B = B.conj().resolve_conj()
    b_stride = _stride_string(B)
    ref, torch_op, _torch_format, _torch_reason = _build_pytorch_reference(
        data, indices, indptr, shape, effective_b, op=op
    )
    # Some backends provide a correctness-only CPU reference, without a timed
    # PyTorch device implementation. That does not disable the native routes.
    torch_ms = None
    if torch_op is not None and op_b == "non":
        _torch_out, torch_ms = _cuda_event_benchmark(torch_op, warmup, iters)
    cusparse_out = None
    cusparse_ms = None
    cusparse_reason = ""
    if run_cusparse and op_b != "non":
        cusparse_reason = "regular vendor adapter does not expose op_b; transformed RHS is correctness-only"
    elif run_cusparse:
        cusparse_out, cusparse_ms, cusparse_reason = _time_vendor_sparse_ref(
            data, indices, indptr, shape, B, op, warmup, iters, layout=layout
        )

    rows = []
    diag_rows = []
    def record(row):
        row["op_b"] = op_b
        row["indptr_dtype"] = indptr_dtype_name
        rows.append(row)
        if emit_row is not None:
            emit_row(row)
    prepared = fs.prepare_spmm_csr_route(
        data, indices, indptr, shape, op=op, alg="auto"
    )
    for alg in _expand_algs(alg_names, op, dtype, exclude_tle=exclude_tle, exclude_raw=exclude_raw):
        try:
            resolved = fs.resolve_spmm_csr_algorithm(alg, op, dtype)
            if layout == "col" and "col" not in fs.get_spmm_csr_algorithm_spec(resolved.name)["layouts"]:
                record(
                    _skip_row(
                        path,
                        dtype,
                        index_dtype_name,
                        op,
                        layout,
                        alg,
                        shape,
                        data.numel(),
                        dense_cols,
                        b_stride,
                        torch_ms,
                        cusparse_ms,
                        "col-major layout is currently supported only by CSR SpMM main algorithms",
                        timing,
                        cusparse_reason=cusparse_reason,
                    )
                )
                continue
            result = _time_route(
                prepared,
                B,
                alg,
                warmup,
                iters,
                timing=timing,
                diagnose=diagnose,
                layout=layout,
                config=config,
                op_b=op_b,
            )
        except Exception as exc:
            failed_row = _skip_row(
                    path,
                    dtype,
                    index_dtype_name,
                    op,
                    layout,
                    alg,
                    shape,
                    data.numel(),
                    dense_cols,
                    b_stride,
                    torch_ms,
                    cusparse_ms,
                    f"{type(exc).__name__}: {exc}",
                    timing,
                    cusparse_reason=cusparse_reason,
                )
            from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
            if not isinstance(exc, (fs.SpmmCsrAlgorithmUnavailable, BackendCapabilityUnavailable)):
                failed_row["status"] = "FAIL"
                failed_row["execution_error"] = True
                traceback.print_exc()
            record(failed_row)
            continue
        out = result.pop("out")
        diagnostics = result.pop("diagnostics")
        torch_profile = _error_profile(out, ref, dtype)
        cusparse_profile = _error_profile(out, cusparse_out, dtype)
        row = {
            "matrix": os.path.basename(path),
            "dtype": _dtype_name(dtype),
            "index_dtype": index_dtype_name,
            "op": op,
            "layout": layout,
            "alg": result["alg"],
            "metadata": result["metadata"],
            "n_rows": n_rows,
            "n_cols": n_cols,
            "nnz": int(data.numel()),
            "dense_cols": dense_cols,
            "b_stride": _stride_string(B),
            "c_stride": _stride_string(out),
            "ms": result["ms"],
            "gpu_ms": result["gpu_ms"],
            "process_cpu_ms": result["process_cpu_ms"],
            "torch_ms": torch_ms,
            "cusparse_ms": cusparse_ms,
            "torch_vs_alg_speedup": _ratio(torch_ms, result["ms"]),
            "cusparse_vs_alg_speedup": _ratio(cusparse_ms, result["ms"]),
            "err_vs_torch": torch_profile["global_err"],
            "err_vs_cusparse": cusparse_profile["global_err"],
            "status": torch_profile["status"],
            "reason": "correctness check failed" if torch_profile["status"] == "FAIL" else "",
            "cusparse_reason": cusparse_reason or "",
        }
        if timing:
            row["process_gpu_ms"] = result["process_gpu_ms"]
            row["compute_ms"] = result["compute_ms"]
        if perf_metrics:
            if dtype.is_complex:
                row.update(metrics_model="not_applicable", metrics_reason="logical-access v1 supports real values only; timings remain available")
            else:
                row.update(sparse_work_metrics(operator="spmm_csr", shape=tuple(shape), nnz=data.numel(),
                    dense_cols=dense_cols, a_dtype=dtype, rhs_dtype=dtype, output_dtype=dtype,
                    index_dtype=indices.dtype, indptr_dtype=indptr.dtype, op=op,
                    ms=row["ms"], gpu_ms=row["gpu_ms"]))
            row.update(sparse_reference_metrics(row, **(reference_options or {})))
            try:
                wall_samples = []
                for _ in range(iters):
                    ACCEL.synchronize()
                    wall_start = time.perf_counter()
                    # Same allocation semantics as _time_route; this is an
                    # independent wall measurement without internal timing.
                    wall_out = fs.flagsparse_spmm_csr_run(prepared, B, alg=alg, config=config,
                        dense_layout=layout, op_b=op_b)
                    ACCEL.synchronize()
                    wall_samples.append((time.perf_counter() - wall_start) * 1000)
                    del wall_out
                wall = filtered_avg_ms(wall_samples)
                row.update(prepared_run_ms=wall, prepared_run_time_basis="synchronized_wall_run_without_internal_timing",
                           prepared_useful_gflops=row["useful_flops"] / (wall * 1e6) if wall > 0 and row.get("useful_flops") is not None else None,
                           prepared_logical_gbs=row["logical_bytes"] / (wall * 1e6) if wall > 0 and row.get("logical_bytes") is not None else None)
            except Exception as exc:
                traceback.print_exc()
                row.update(status="FAIL", execution_error=True,
                           reason=f"{row['reason']}; independent wall run: {type(exc).__name__}: {exc}".strip("; "))
        resolved_config = json.loads(row["metadata"]).get("config", config)
        if diagnostic_args is not None and diagnostic_args.locality_diagnostics:
            from benchmark_utils import write_sparse_locality_diagnostics
            row["op_b"] = op_b
            row.update(write_sparse_locality_diagnostics("spmm_csr", diagnostic_args.csv or "spmm_csr.csv",
                row, (data, indices, indptr), B, shape, op, resolved_config,
                diagnostic_cache if diagnostic_cache is not None else {}))
        record(row)
        if diagnostic_args is not None and diagnostic_args.profile:
            from benchmark_utils import profile_benchmark_case
            profile_benchmark_case("spmm_csr", diagnostic_args, row, (data, indices, indptr), B,
                shape, resolved_config, run_kwargs={"op_b": op_b, "dense_layout": layout})
        if diagnose:
            diag = {
                "matrix": os.path.basename(path),
                "dtype": _dtype_name(dtype),
                "index_dtype": index_dtype_name,
                "indptr_dtype": indptr_dtype_name,
                "op": op,
                "op_b": op_b,
                "dense_cols": dense_cols,
                "layout": layout,
                "alg": result["alg"],
            }
            for field in DIAG_FIELDS:
                if field not in diag:
                    diag[field] = diagnostics.get(field)
            diag_rows.append(diag)
    return rows, diag_rows


def _best_rows(rows):
    groups = {}
    for row in rows:
        if row.get("execution_error") or row.get("ms") is None or not math.isfinite(row["ms"]) or row["ms"] <= 0:
            continue
        key = (
            row["matrix"],
            row["dtype"],
            row["index_dtype"],
            row.get("indptr_dtype", row["index_dtype"]),
            row["op"],
            row.get("op_b", "non"),
            row["dense_cols"],
            row["layout"],
        )
        groups.setdefault(key, []).append(row)
    best = []
    for (matrix, dtype, index_dtype, indptr_dtype, op, op_b, dense_cols, layout), group in sorted(groups.items()):
        selected = min(group, key=lambda item: item["ms"])
        best.append(
            {
                "matrix": matrix,
                "dtype": dtype,
                "index_dtype": index_dtype,
                "indptr_dtype": indptr_dtype,
                "op": op,
                "op_b": op_b,
                "dense_cols": dense_cols,
                "layout": layout,
                "best_alg": selected["alg"],
                "best_status": selected["status"],
                "best_ms": selected["ms"],
                "best_gpu_ms": selected["gpu_ms"],
                "best_torch_speedup": selected["torch_vs_alg_speedup"],
                "best_cusparse_speedup": selected["cusparse_vs_alg_speedup"],
            }
        )
    return best


def _write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _print_row(row):
    print(
        f"{row['matrix']:<28} {row['dtype']:<10} {row['index_dtype']+'/'+row.get('indptr_dtype', row['index_dtype']):<11} {row['op']+'/'+row.get('op_b', 'non'):<11} {row['dense_cols']:<5} {row['layout']:<4} {row['alg']:<10} "
        f"{_fmt(row['ms']):>9} {_fmt(row['gpu_ms']):>9} {_fmt(row['process_cpu_ms']):>9} "
        f"{_fmt(row['torch_ms']):>9} {_fmt(row['cusparse_ms']):>9} "
        f"{_fmt(row['torch_vs_alg_speedup'], 2):>9} {_fmt(row['cusparse_vs_alg_speedup'], 2):>9} "
        f"{_fmt(row['err_vs_torch'], 2):>10} {row['status']:>6}"
        + (f" {_fmt(row.get('gpu_useful_gflops')):>10} {_fmt(row.get('gpu_logical_gbs')):>10} {_fmt(row.get('prepared_run_ms')):>10}"
           if "metrics_model" in row else "")
    )


def main():
    parser = argparse.ArgumentParser(
        description="AlphaSparse-style CSR SpMM route benchmark."
    )
    parser.add_argument("input", nargs="*", help=".mtx file(s) or directories")
    parser.add_argument(
        "--alg", default="auto", help="auto, all, or comma-separated algorithms"
    )
    parser.add_argument(
        "--dtype",
        default=",".join(DEFAULT_RUN_DTYPE_NAMES),
        help=(
            "Comma-separated dtype names. Default: float32,float64. "
            "all runs float32,float64,complex64,complex128; float16/bfloat16 are opt-in."
        ),
    )
    parser.add_argument(
        "--op", default="all", help="all or comma-separated ops: non,trans,conj"
    )
    parser.add_argument("--index-dtype", default="all", help="int32, int64, or all")
    parser.add_argument("--layout", default="row", help="row, col, or all")
    parser.add_argument("--dense-cols", default="32", help="Comma-separated nonnegative dense widths")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", "--csv-csr", dest="csv", default=None, help="Performance CSV path")
    parser.add_argument(
        "--no-cusparse",
        action="store_true",
        help="Disable vendor sparse reference (cuSPARSE on CUDA, hipSPARSE on ROCm)",
    )
    parser.add_argument(
        "--no-hipsparse",
        dest="no_cusparse",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--timing", action="store_true", help="Add process_gpu_ms/compute_ms columns"
    )
    parser.add_argument(
        "--exclude-tle",
        action="store_true",
        help="Exclude all TLE routes, including non-Raw shared/layout kernels",
    )
    parser.add_argument(
        "--diagnose", action="store_true", help="Write separate diagnose metadata CSV"
    )
    from benchmark_utils import add_type_combo_arguments, run_type_combo_benchmark
    add_type_combo_arguments(parser, spmm=True)
    args = parser.parse_args()
    if run_type_combo_benchmark("spmm_csr", args, parser):
        return

    if not ACCEL.is_available():
        print("A CUDA/ROCm PyTorch device is not available.")
        return
    paths = _resolve_input_paths(args.input)
    if args.synthetic:
        paths.append("synthetic")
    if not paths:
        print("No .mtx files found.")
        return
    try:
        dtype_names = _parse_csv_names(
            args.dtype,
            DEFAULT_DTYPE_NAMES,
            "--dtype",
            explicit_names=tuple(DTYPE_MAP),
        )
        op_names = _parse_csv_names(args.op, DEFAULT_OP_NAMES, "--op")
        op_b_names = _parse_csv_names(args.op_b, DEFAULT_OP_NAMES, "--op-b")
        dense_widths = tuple(dict.fromkeys(int(n.strip()) for n in str(args.dense_cols).split(",")))
        if not dense_widths or min(dense_widths) < 0 or args.warmup < 0 or args.iters < 1:
            raise ValueError("require nonnegative dense-cols/warmup and positive iters")
        index_dtype_names = _parse_csv_names(
            args.index_dtype,
            DEFAULT_INDEX_DTYPE_NAMES,
            "--index-dtype",
            explicit_names=tuple(INDEX_DTYPE_MAP),
        )
        indptr_dtype_names = (None if args.indptr_dtypes is None else _parse_csv_names(
            args.indptr_dtypes, DEFAULT_INDEX_DTYPE_NAMES, "--indptr-dtypes",
            explicit_names=tuple(INDEX_DTYPE_MAP)))
        layout_names = _layout_names(args.layout)
        alg_names = _parse_algs(args.alg)
        config = json.loads(args.config) if isinstance(args.config, str) else args.config
        if config is not None and (not isinstance(config, dict) or len(alg_names) != 1 or alg_names[0] in ("auto", "all")):
            raise ValueError("--config requires a JSON object and one explicit algorithm")
    except ValueError as exc:
        parser.error(str(exc))

    torch.manual_seed(int(args.seed))
    fields = PERF_FIELDS + (TIMING_FIELDS if args.timing else []) + (METRIC_FIELDS if args.perf_metrics else [])
    if args.locality_diagnostics:
        from benchmark_utils import CSR_LOCALITY_FIELDS
        fields += CSR_LOCALITY_FIELDS
    csv_path = _normalize_csv_path(args.csv) if args.csv else None
    if csv_path:
        _write_csv(csv_path, [], fields)
    def emit(row):
        _print_row(row)
        if csv_path:
            with open(csv_path, "a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=fields).writerow({key: json.dumps(value, default=str)
                    if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})
        if args.fail_fast and row.get("execution_error"):
            raise RuntimeError(f"execution failed: {row['matrix']}/{row['alg']}")
    reference_options = dict(reference_gbs=args.reference_bandwidth_gbs,
        bandwidth_source=args.reference_bandwidth_source, peak_gflops=args.reference_peak_gflops,
        peak_source=args.reference_peak_source)
    try:
        sparse_reference_metrics({}, **reference_options)
    except ValueError as exc:
        parser.error(str(exc))
    rows = []
    diag_rows = []
    diagnostic_cache = {}
    if args.exclude_tle:
        print("TLE runtime availability: skipped by --exclude-tle")
    else:
        _print_tle_availability(alg_names)
    if args.exclude_raw:
        print("Raw exclusion enabled; all current CSR SpMM specifications are non-Raw.")
    vendor_label = _vendor_label()
    vendor_column = _vendor_column_label()
    first_dtype = DTYPE_MAP[dtype_names[0]]
    first_index_dtype = INDEX_DTYPE_MAP[index_dtype_names[0]]
    vendor_backend, vendor_reason = spmm_ops._spmm_csr_sparse_ref_backend(
        first_dtype, first_index_dtype, first_index_dtype
    )
    for line in fs_common._backend_summary_lines(
        op_name="SpMM CSR",
        native_format="CSR",
        correctness_ref="PyTorch CSR/COO",
        vendor_backend=vendor_backend,
        vendor_reason=vendor_reason,
        run_vendor=not args.no_cusparse,
    ):
        print(line)
    print(
        f"Vendor sparse baseline: {vendor_label}; unsupported combinations are reported as N/A with reason."
    )
    print(
        f"{'Matrix':<28} {'DType':<10} {'Idx/Ptr':<11} {'OpA/OpB':<11} {'N':<5} {'Lay':<4} {'Alg':<10} "
        f"{'ms':>9} {'gpu_ms':>9} {'cpu_ms':>9} {'torch':>9} {vendor_column:>9} "
        f"{'PT/Alg':>9} {'V/Alg':>9} {'ErrPT':>10} {'Status':>6}"
        + (f" {'GPU GFLOPS':>10} {'LogicalGBs':>10} {'Wall ms':>10}" if args.perf_metrics else "")
    )
    for dtype_name in dtype_names:
        dtype = DTYPE_MAP[dtype_name]
        for index_dtype_name, indptr_dtype_name in _index_pairs(index_dtype_names, indptr_dtype_names):
            index_dtype = INDEX_DTYPE_MAP[index_dtype_name]
            for op in op_names:
                for layout in layout_names:
                    for path, op_b, dense_cols in itertools.product(paths, op_b_names, dense_widths):
                        try:
                            case_rows, case_diag = run_one_case(
                                path,
                                dtype,
                                index_dtype_name,
                                index_dtype,
                                op,
                                layout,
                                alg_names,
                                dense_cols,
                                args.warmup,
                                args.iters,
                                not args.no_cusparse,
                                args.timing,
                                args.diagnose,
                                exclude_tle=args.exclude_tle,
                                config=config,
                                op_b=op_b, exclude_raw=args.exclude_raw, perf_metrics=args.perf_metrics,
                                reference_options=reference_options, emit_row=emit,
                                diagnostic_args=args, diagnostic_cache=diagnostic_cache,
                                indptr_dtype_name=indptr_dtype_name,
                            )
                            rows.extend(case_rows)
                            diag_rows.extend(case_diag)
                        except Exception as exc:
                            traceback.print_exc()
                            print(
                                f"  ERROR on {os.path.basename(path)} dtype={dtype_name} "
                                f"index_dtype={index_dtype_name} op={op}/{op_b} N={dense_cols} layout={layout}: {exc}"
                            )
                            if args.fail_fast:
                                raise
    if args.csv:
        # Rows were flushed individually; retain completed work on interruption.
        root, ext = os.path.splitext(csv_path)
        best_path = f"{root}.best{ext}"
        _write_csv(best_path, _best_rows(rows), BEST_FIELDS)
        print(f"Wrote {len(rows)} rows to {csv_path}")
        print(f"Wrote best summary to {best_path}")
        if args.diagnose:
            diag_path = f"{root}.diagnose{ext}"
            _write_csv(diag_path, diag_rows, DIAG_FIELDS)
            print(f"Wrote diagnose metadata to {diag_path}")


if __name__ == "__main__":
    main()
