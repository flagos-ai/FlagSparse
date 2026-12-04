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

"""Native CSC SpMV benchmark and correctness script."""

import argparse
import csv
import glob
import math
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
    from .utils import filtered_avg_ms, cupy_event_benchmark_filtered
else:
    from utils import filtered_avg_ms, cupy_event_benchmark_filtered

import flagsparse as fs
from flagsparse.sparse_operations import _common as ast_ops

try:
    import cupy as cp
    import cupyx.scipy.sparse as cpx_sparse
except ImportError:
    cp = None
    cpx_sparse = None


VALUE_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
INDEX_DTYPES = (torch.int32, torch.int64)
OPS = ("non", "trans", "conj")
TEST_SIZES = ((64, 96), (160, 1024), (128, 256))
WARMUP = 10
ITERS = 50


def _dtype_name(dtype):
    return str(dtype).replace("torch.", "")


DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}
INDEX_DTYPE_MAP = {"int32": torch.int32, "int64": torch.int64}


def _parse_csv_tokens(value, mapping, option_name):
    if str(value).strip().lower() == "all":
        return list(mapping.values())
    tokens = [token.strip().lower() for token in str(value).split(",") if token.strip()]
    if not tokens:
        raise ValueError(f"{option_name} must not be empty")
    invalid = [token for token in tokens if token not in mapping]
    if invalid:
        raise ValueError(
            f"unsupported {option_name}: {', '.join(invalid)}; allowed: {', '.join(mapping)}"
        )
    return [mapping[token] for token in tokens]


def _parse_ops(value):
    token = "non,trans,conj" if value is None else str(value).strip().lower()
    if token == "all":
        return list(OPS)
    ops = [item.strip().lower() for item in token.split(",") if item.strip()]
    invalid = [op for op in ops if op not in OPS]
    if not ops or invalid:
        raise ValueError(f"unsupported --ops: {', '.join(invalid or ops)}")
    return ops


def _random_values(shape, dtype, device):
    if dtype in (torch.float32, torch.float64):
        return torch.randn(shape, dtype=dtype, device=device)
    if dtype == torch.complex64:
        return torch.complex(
            torch.randn(shape, dtype=torch.float32, device=device),
            torch.randn(shape, dtype=torch.float32, device=device),
        )
    if dtype == torch.complex128:
        return torch.complex(
            torch.randn(shape, dtype=torch.float64, device=device),
            torch.randn(shape, dtype=torch.float64, device=device),
        )
    raise TypeError(f"unsupported dtype: {dtype}")


def _reference_dtype(dtype):
    if dtype == torch.float32:
        return torch.float64
    if dtype == torch.complex64:
        return torch.complex128
    return dtype


def _reference_tolerance(dtype):
    if dtype == torch.float16:
        from tests.pytest.accuracy_utils import close_tolerances

        rtol, atol = close_tolerances(dtype)
        return atol, rtol
    if dtype in (torch.float32, torch.complex64):
        return 1.3e-6, 1e-3
    if dtype in (torch.float64, torch.complex128):
        return 1e-7, 1e-5
    return 1e-6, 1e-5


def _op_transposes(op):
    return op in ("trans", "conj")


def _x_size_for_op(shape, op):
    return int(shape[0]) if _op_transposes(op) else int(shape[1])


def _out_size_for_op(shape, op):
    return int(shape[1]) if _op_transposes(op) else int(shape[0])


def _dense_to_csc(dense, index_dtype):
    rows, cols = dense.nonzero(as_tuple=True)
    if rows.numel() == 0:
        data = dense.new_empty((0,))
        indices = torch.empty(0, dtype=index_dtype, device=dense.device)
        indptr = torch.zeros(
            int(dense.shape[1]) + 1, dtype=index_dtype, device=dense.device
        )
        return data, indices, indptr
    order = torch.argsort(cols * max(1, int(dense.shape[0])) + rows)
    rows = rows[order]
    cols = cols[order]
    data = dense[rows, cols].contiguous()
    col_counts = torch.bincount(cols, minlength=int(dense.shape[1]))
    indptr = torch.zeros(
        int(dense.shape[1]) + 1, dtype=torch.int64, device=dense.device
    )
    indptr[1:] = torch.cumsum(col_counts, dim=0)
    return data, rows.to(index_dtype).contiguous(), indptr.to(index_dtype)


def _csc_col_indices(indptr):
    counts = indptr[1:].to(torch.int64) - indptr[:-1].to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(indptr.numel() - 1, dtype=torch.int64, device=indptr.device),
        counts,
    )


def _csc_to_torch_coo(data, indices, indptr, shape):
    cols = _csc_col_indices(indptr)
    row = indices.to(torch.int64)
    return torch.sparse_coo_tensor(
        torch.stack([row, cols]),
        data,
        size=shape,
        device=data.device,
        dtype=data.dtype,
    ).coalesce()


def _pytorch_reference(data, indices, indptr, x, shape, dtype, op):
    ref_dtype = _reference_dtype(dtype)
    A = _csc_to_torch_coo(
        data.to(ref_dtype),
        indices,
        indptr,
        shape,
    )
    x_ref = x.to(ref_dtype)
    if op == "non":
        out = torch.sparse.mm(A, x_ref.unsqueeze(1)).squeeze(1)
    elif op == "trans":
        out = torch.sparse.mm(A.transpose(0, 1), x_ref.unsqueeze(1)).squeeze(1)
    elif op == "conj":
        out = torch.sparse.mm(A.conj().transpose(0, 1), x_ref.unsqueeze(1)).squeeze(1)
    else:
        raise ValueError(f"unsupported op: {op}")
    return out.to(dtype)


def _allclose_error_ratio(actual, expected, atol, rtol):
    if expected.numel() == 0:
        return 0.0
    diff = torch.abs(actual - expected).to(torch.float64)
    denom = atol + rtol * torch.abs(expected).to(torch.float64)
    return float(torch.max(diff / denom).item())


def _cuda_event_benchmark(op, warmup, iters):
    out = None
    count = max(1, int(iters))
    for _ in range(max(0, int(warmup))):
        out = op()
    ACCEL.synchronize()
    samples = []
    for _ in range(count):
        start = ACCEL.Event(enable_timing=True)
        end = ACCEL.Event(enable_timing=True)
        start.record()
        out = op()
        end.record()
        ACCEL.synchronize()
        samples.append(start.elapsed_time(end))
    return out, filtered_avg_ms(samples)


def _time_flagsparse_csc(
    data, indices, indptr, x, shape, op, warmup, iters, timing=False
):
    prepared = fs.prepare_spmv_csc(data, indices, indptr, shape, op=op)
    out, gpu_ms = _cuda_event_benchmark(
        lambda: fs.flagsparse_spmv_csc(x=x, prepared=prepared),
        warmup,
        iters,
    )
    return {
        "out": out,
        "ms": gpu_ms,
        "gpu_ms": gpu_ms,
        "process_cpu_ms": 0.0,
        "process_gpu_ms": 0.0 if timing else None,
        "compute_ms": gpu_ms if timing else None,
    }


def _time_pytorch(data, indices, indptr, x, shape, op, warmup, iters):
    if ast_ops._is_maca_runtime():
        # MACA has a native sparse CSC path, so the baseline does not need the
        # COO round-trip the other backends take.
        A = torch.sparse_csc_tensor(
            indptr,
            indices,
            data,
            size=shape,
            device=data.device,
            dtype=data.dtype,
        )
    else:
        A = _csc_to_torch_coo(data, indices, indptr, shape)
    if op == "non":
        fn = lambda: torch.sparse.mm(A, x.unsqueeze(1)).squeeze(1)
    elif op == "trans":
        At = A.transpose(0, 1)
        fn = lambda: torch.sparse.mm(At, x.unsqueeze(1)).squeeze(1)
    else:
        AH = A.conj().transpose(0, 1)
        fn = lambda: torch.sparse.mm(AH, x.unsqueeze(1)).squeeze(1)
    _, ms = _cuda_event_benchmark(fn, warmup, iters)
    return ms


def _time_cusparse(data, indices, indptr, x, shape, op, warmup, iters):
    backend, _ = ast_ops._spmv_csc_sparse_ref_backend(data.dtype, indices.dtype, op=op)
    if backend == "hipsparse":
        # DCU/ROCm: hipSPARSE replaces cuSPARSE as the vendor baseline, via
        # hipsparseCreateCsc + the generic SpMV.  Without this branch the DCU
        # run reports no vendor baseline at all and the CSC timings have
        # nothing to be compared against.
        ref = ast_ops._benchmark_spmv_csc_sparse_ref(
            data, indices, indptr, x, shape, warmup, iters, op=op
        )
        return ref["ms"]
    if backend != "cupy_cusparse":
        return None
    if cp is None or cpx_sparse is None:
        return None
    if data.dtype not in (
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        return None
    data_cp = cp.from_dlpack(torch.utils.dlpack.to_dlpack(data))
    ind_cp = cp.from_dlpack(torch.utils.dlpack.to_dlpack(indices.to(torch.int64)))
    ptr_cp = cp.from_dlpack(torch.utils.dlpack.to_dlpack(indptr.to(torch.int64)))
    x_cp = cp.from_dlpack(torch.utils.dlpack.to_dlpack(x))
    A = cpx_sparse.csc_matrix((data_cp, ind_cp, ptr_cp), shape=shape)
    # Keep the requested operation inside the measured Python call.
    def fn():
        if op == "non":
            operand = A
        elif op == "trans":
            operand = A.T
        else:
            operand = A.conj().T
        return operand @ x_cp
    _, elapsed_ms = cupy_event_benchmark_filtered(fn, warmup, iters)
    return elapsed_ms


def _fmt(v):
    return "N/A" if v is None else f"{v:.4f}"


def _fmt_err(v):
    return "N/A" if v is None else f"{v:.2e}"


def _spd(base, other):
    if base is None or other is None or other <= 0:
        return "N/A"
    return f"{base / other:.2f}x"


def _status(ok):
    return "PASS" if ok else "FAIL"


def _header(timing=False):
    vendor_short = ast_ops._expected_vendor_sparse_short()
    split = f" {'ProcGPU':>9} {'Compute':>9}" if timing else ""
    return (
        f"{'Matrix':<28} {'Op':>5} {'Out':>7} {'N_rows':>7} {'N_cols':>7} {'NNZ':>10}  "
        f"{'CSC(ms)':>9} {'CSCGPU':>9} {'CPUProc':>9}{split} "
        f"{'PT(ms)':>9} {(vendor_short + '(ms)'):>9}  {'CSC/PT':>8} {('CSC/' + vendor_short):>8} "
        f"{'Err':>10} {'Status':>6}"
    )


def _sep(timing=False):
    return "-" * (150 if timing else 130)


def _print_row(row, timing=False):
    name = str(row["matrix"])[:27]
    if len(str(row["matrix"])) > 27:
        name += "..."
    split = (
        f" {_fmt(row.get('process_gpu_ms')):>9} {_fmt(row.get('compute_ms')):>9}"
        if timing
        else ""
    )
    print(
        f"{name:<28} {row['op']:>5} {row['out_size']:>7} {row['n_rows']:>7} {row['n_cols']:>7} {row['nnz']:>10}  "
        f"{_fmt(row['csc_ms']):>9} {_fmt(row['csc_gpu_ms']):>9} {_fmt(row['process_cpu_ms']):>9}{split} "
        f"{_fmt(row['pytorch_ms']):>9} {_fmt(row['cusparse_ms']):>9}  "
        f"{_spd(row['pytorch_ms'], row['csc_ms']):>8} {_spd(row['cusparse_ms'], row['csc_ms']):>8} "
        f"{_fmt_err(row['err']):>10} {row['status']:>6}"
    )
    error = row.get("error")
    if error:
        print(f"  error: {str(error)[:240]}")


def _run_one_case(
    data,
    indices,
    indptr,
    shape,
    dtype,
    index_dtype,
    op,
    matrix_name,
    warmup,
    iters,
    timing=False,
    run_cusparse=True,
):
    indices = indices.to(index_dtype).contiguous()
    indptr = indptr.to(index_dtype).contiguous()
    x = _random_values((_x_size_for_op(shape, op),), dtype, data.device)
    atol, rtol = _reference_tolerance(dtype)
    base_row = {
        "matrix": matrix_name,
        "value_dtype": _dtype_name(dtype),
        "index_dtype": _dtype_name(index_dtype),
        "op": op,
        "out_size": _out_size_for_op(shape, op),
        "n_rows": int(shape[0]),
        "n_cols": int(shape[1]),
        "nnz": int(data.numel()),
        "csc_ms": None,
        "csc_gpu_ms": None,
        "process_cpu_ms": 0.0,
        "process_gpu_ms": 0.0 if timing else None,
        "compute_ms": None,
        "pytorch_ms": None,
        "csc_speedup_vs_pytorch": None,
        "cusparse_ms": None,
        "err": None,
        "status": "ERROR",
        "error": None,
    }
    try:
        csc = _time_flagsparse_csc(
            data, indices, indptr, x, shape, op, warmup, iters, timing=timing
        )
    except Exception as exc:
        base_row["error"] = f"flagsparse_spmv_csc failed: {exc}"
        return base_row
    base_row.update(
        {
            "csc_ms": csc["ms"],
            "csc_gpu_ms": csc["gpu_ms"],
            "process_cpu_ms": csc["process_cpu_ms"],
            "process_gpu_ms": csc["process_gpu_ms"],
            "compute_ms": csc["compute_ms"],
        }
    )
    try:
        y_ref = _pytorch_reference(data, indices, indptr, x, shape, dtype, op)
        err = _allclose_error_ratio(csc["out"], y_ref, atol, rtol)
    except Exception as exc:
        base_row["error"] = f"reference failed after CSC run: {exc}"
        return base_row
    pt_ms = None
    cu_ms = None
    try:
        pt_ms = _time_pytorch(data, indices, indptr, x, shape, op, warmup, iters)
    except Exception:
        pass
    if run_cusparse:
        try:
            cu_ms = _time_cusparse(data, indices, indptr, x, shape, op, warmup, iters)
        except Exception:
            pass
    ok = (not math.isnan(err)) and err <= 1.0
    base_row.update(
        {
            "pytorch_ms": pt_ms,
            "csc_speedup_vs_pytorch": (
                pt_ms / csc["ms"] if pt_ms is not None and csc["ms"] > 0 else None
            ),
            "cusparse_ms": cu_ms,
            "err": err,
            "status": _status(ok),
            "error": None if ok else "correctness check failed",
        }
    )
    return base_row


def _mtx_value_for_dtype(raw_value, dtype):
    if dtype in (torch.complex64, torch.complex128):
        return complex(raw_value)
    return float(raw_value.real if isinstance(raw_value, complex) else raw_value)


def load_mtx_to_csc_torch(path, dtype=torch.float32, device=None):
    """Load a .mtx into CSC torch tensors via the C-accelerated scipy reader
    (see tests/mtx_fast.py); the former pure-Python parser took minutes on
    large SuiteSparse matrices. Returns (data, row_indices, col_indptr, shape)."""
    from mtx_fast import load_csc

    data, indices, indptr, shape = load_csc(path, dtype=dtype, device=device)
    return data, indices, indptr, shape


def run_synthetic(
    value_dtypes=None,
    index_dtypes=None,
    ops=None,
    warmup=WARMUP,
    iters=ITERS,
    timing=False,
    run_cusparse=True,
):
    if not ACCEL.is_available():
        print("A CUDA/ROCm PyTorch device is not available.")
        return
    device = accelerator_device()
    value_dtypes = VALUE_DTYPES if value_dtypes is None else value_dtypes
    index_dtypes = INDEX_DTYPES if index_dtypes is None else index_dtypes
    ops = OPS if ops is None else ops
    print("=" * 140)
    print("FLAGSPARSE SpMV CSC BENCHMARK (native CSC Triton)")
    print("=" * 140)
    print(
        "Timing policy: csc_ms = process_cpu_ms + csc_gpu_ms; CSC v1 has no process phase."
    )
    for dtype in value_dtypes:
        for index_dtype in index_dtypes:
            for op in ops:
                print(_sep(timing))
                print(
                    f"dtype: {_dtype_name(dtype)} | index_dtype: {_dtype_name(index_dtype)} | op: {op}"
                )
                print(_sep(timing))
                print(_header(timing))
                print(_sep(timing))
                for m, n in TEST_SIZES:
                    dense = _random_values((m, n), dtype, device)
                    dense *= (torch.rand(m, n, device=device) < 0.1).to(dtype=dtype)
                    data, indices, indptr = _dense_to_csc(dense, index_dtype)
                    row = _run_one_case(
                        data,
                        indices,
                        indptr,
                        (m, n),
                        dtype,
                        index_dtype,
                        op,
                        f"{m}x{n}",
                        warmup,
                        iters,
                        timing=timing,
                        run_cusparse=run_cusparse,
                    )
                    _print_row(row, timing=timing)
                print(_sep(timing))
                print()


def run_csv(
    mtx_paths,
    csv_path,
    value_dtypes=None,
    index_dtypes=None,
    ops=None,
    warmup=WARMUP,
    iters=ITERS,
    timing=False,
    run_cusparse=True,
    fail_fast=False,
):
    if not ACCEL.is_available():
        print("A CUDA/ROCm PyTorch device is not available.")
        return
    device = accelerator_device()
    value_dtypes = VALUE_DTYPES if value_dtypes is None else value_dtypes
    index_dtypes = INDEX_DTYPES if index_dtypes is None else index_dtypes
    ops = OPS if ops is None else ops
    rows = []
    for dtype in value_dtypes:
        for index_dtype in index_dtypes:
            for op in ops:
                print(_sep(timing))
                print(
                    f"Value dtype: {_dtype_name(dtype)} | Index dtype: {_dtype_name(index_dtype)} | op: {op}"
                )
                print(_sep(timing))
                print(_header(timing))
                print(_sep(timing))
                for path in mtx_paths:
                    try:
                        data, indices, indptr, shape = load_mtx_to_csc_torch(
                            path, dtype=dtype, device=device
                        )
                        row = _run_one_case(
                            data,
                            indices,
                            indptr,
                            shape,
                            dtype,
                            index_dtype,
                            op,
                            os.path.basename(path),
                            warmup,
                            iters,
                            timing=timing,
                            run_cusparse=run_cusparse,
                        )
                    except Exception as exc:
                        if fail_fast:
                            raise
                        row = {
                            "matrix": os.path.basename(path),
                            "value_dtype": _dtype_name(dtype),
                            "index_dtype": _dtype_name(index_dtype),
                            "op": op,
                            "out_size": "ERR",
                            "n_rows": "ERR",
                            "n_cols": "ERR",
                            "nnz": "ERR",
                            "csc_ms": None,
                            "csc_gpu_ms": None,
                            "process_cpu_ms": None,
                            "process_gpu_ms": None,
                            "compute_ms": None,
                            "pytorch_ms": None,
                            "csc_speedup_vs_pytorch": None,
                            "cusparse_ms": None,
                            "err": None,
                            "status": "ERROR",
                            "error": str(exc),
                        }
                    if fail_fast and row.get("status") == "ERROR":
                        raise RuntimeError(row.get("error") or "CSC SpMV case failed")
                    rows.append(row)
                    _print_row(row, timing=timing)
                print(_sep(timing))
    fieldnames = [
        "matrix",
        "value_dtype",
        "index_dtype",
        "op",
        "out_size",
        "n_rows",
        "n_cols",
        "nnz",
        "csc_ms",
        "csc_gpu_ms",
        "process_cpu_ms",
        "process_gpu_ms",
        "compute_ms",
        "pytorch_ms",
        "csc_speedup_vs_pytorch",
        "cusparse_ms",
        "err",
        "status",
        "error",
    ]
    if not timing:
        fieldnames = [
            field
            for field in fieldnames
            if field not in ("process_gpu_ms", "compute_ms")
        ]
    csv_parent = Path(csv_path).parent
    if str(csv_parent) not in ("", "."):
        csv_parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: ("" if value is None else value) for key, value in row.items()}
            )
    print(f"Wrote {len(rows)} rows to {csv_path}")


def _run_registered_scan(args, value_dtypes, index_dtypes, ops):
    """Explicit algorithm scan; the established default benchmark stays unchanged."""
    import hashlib
    import json
    import traceback

    config = json.loads(args.config) if args.config else None
    if config is not None and (not isinstance(config, dict) or args.alg in ("all", "compare", "auto") or "," in args.alg):
        raise ValueError("--config requires one explicit algorithm and a JSON object")
    paths = []
    for path in args.mtx:
        paths.extend(sorted(glob.glob(os.path.join(path, "*.mtx"))) if os.path.isdir(path) else [path])
    if args.synthetic:
        paths = [None]
    if not paths:
        raise ValueError("algorithm scanning requires matrix inputs or --synthetic")
    output = Path(args.csv_csc or "spmv_csc_algorithms.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["matrix", "value_dtype", "index_dtype", "op", "alg", "ms", "gpu_ms",
              "process_cpu_ms", "process_gpu_ms", "compute_ms", "cusparse_ms",
              "speedup_vs_vendor", "status", "err", "reason", "metadata", "m", "n", "nnz",
              "backend", "vendor_backend", "vendor_status", "vendor_reason"]
    if args.perf_metrics:
        from benchmark_utils import SPARSE_METRIC_FIELDS, regular_sparse_metrics
        fields += SPARSE_METRIC_FIELDS
        reference_options = dict(reference_gbs=args.reference_bandwidth_gbs,
            bandwidth_source=args.reference_bandwidth_source, peak_gflops=args.reference_peak_gflops,
            peak_source=args.reference_peak_source)
        print("Metrics use full GPU event time and modeled logical accesses, NOT DRAM/HBM counters.")
    print("Explicit native csc scan; prepare outside sampling; existing event sampling policy.")
    print("Correctness reference is PyTorch (correctness-only); unavailable native vendor baselines have N/A timing and a reason.")
    reported_vendor_reasons = set()
    print(f"{'Matrix':28} {'dtype':10} {'idx':6} {'op':5} {'Algorithm':34} {'ms':>10} {'CPU':>9} {'ProcGPU':>9} {'Compute':>9} {'Vendor':>9} {'V/Alg':>8} Status")
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dtype in value_dtypes:
            for path in paths:
                seed = int.from_bytes(hashlib.sha256(f"{path}:{dtype}".encode()).digest()[:4], "little")
                torch.manual_seed(seed)
                device = accelerator_device()
                if path is None:
                    data = torch.tensor([1, -2, 3, 1, 0], dtype=dtype, device=device)
                    first = torch.tensor([3, 0, 0, 3, 6], device=device)
                    second = torch.tensor([0, 1, 3, 4, 4, 5], device=device)
                    shape = (7, 5)
                else:
                    data, first, second, shape = load_mtx_to_csc_torch(path, dtype=dtype, device=device)
                for index_dtype in index_dtypes:
                    ii, jj = first.to(index_dtype), second.to(index_dtype)
                    for op in ops:
                        torch.manual_seed(seed)
                        x = _random_values((_x_size_for_op(shape, op),), torch.float32 if dtype == torch.float16 else dtype, device).to(dtype)
                        reference = (_pytorch_reference(data.float(), ii, jj, x.float(), shape, torch.float32, op).to(dtype)
                                     if dtype == torch.float16 else _pytorch_reference(data, ii, jj, x, shape, dtype, op))
                        atol, rtol = _reference_tolerance(dtype)
                        vendor_ms, vendor_reason = None, "disabled"
                        if not args.no_cusparse:
                            try:
                                vendor_ms = _time_cusparse(data, ii, jj, x, shape, op, args.warmup, args.iters)
                                vendor_reason = "" if vendor_ms is not None else "native vendor CSC unavailable"
                            except Exception as exc:
                                vendor_reason = str(exc)
                                traceback.print_exc()
                        if vendor_reason and vendor_reason not in reported_vendor_reasons:
                            print(f"Vendor N/A: {vendor_reason}")
                            reported_vendor_reasons.add(vendor_reason)
                        names = (fs.list_spmv_csc_algorithms(op=op, dtype=dtype)
                                 if args.alg in ("all", "compare") else args.alg.split(","))
                        print(f"Algorithms {dtype}/{index_dtype}/{op}: {', '.join(names)}")
                        for alg in names:
                            row = dict(matrix=os.path.basename(path) if path else "synthetic", value_dtype=_dtype_name(dtype),
                                       index_dtype=_dtype_name(index_dtype), op=op, alg=alg,
                                       cusparse_ms=vendor_ms, reason=vendor_reason, process_cpu_ms=0.0,
                                       m=int(shape[0]), n=int(shape[1]), nnz=int(data.numel()),
                                       backend=ast_ops._backend_name(), vendor_backend=ast_ops._expected_vendor_sparse_backend(),
                                       vendor_status="AVAILABLE" if vendor_ms is not None else "N/A", vendor_reason=vendor_reason)
                            try:
                                if dtype == torch.float16 and alg in ("auto", "spmv_csc_base"):
                                    fn = lambda: fs.flagsparse_spmv_csc(data, ii, jj, x, shape, op=op)
                                    y, gpu_ms = _cuda_event_benchmark(fn, args.warmup, args.iters)
                                    meta = {"execution_path": "legacy_mixed", "compute_ms": gpu_ms}
                                else:
                                    prepared = fs.prepare_spmv_csc(data, ii, jj, shape, op=op, alg=alg, config=config)
                                    y, gpu_ms = _cuda_event_benchmark(lambda: fs.flagsparse_spmv_csc_run(prepared, x), args.warmup, args.iters)
                                    _, meta = fs.flagsparse_spmv_csc_run(prepared, x, return_meta=True, timing=args.timing)
                                err = _allclose_error_ratio(y, reference, atol, rtol)
                                row.update(ms=gpu_ms, gpu_ms=gpu_ms, err=err,
                                    status="PASS" if math.isfinite(err) and err <= 1 else "FAIL",
                                    speedup_vs_vendor=vendor_ms / gpu_ms if vendor_ms is not None and gpu_ms > 0 else None,
                                    process_gpu_ms=meta.get("process_gpu_ms"), compute_ms=meta.get("compute_ms"),
                                    metadata=json.dumps(meta, default=str))
                                if args.perf_metrics:
                                    row.update(regular_sparse_metrics(row, operator="spmv_csc", shape=shape,
                                        nnz=data.numel(), dtype=dtype, index_dtype=index_dtype, op=op,
                                        reference_options=reference_options,
                                        fallback_reason=("legacy mixed path; use --type-combos for native FP16 metrics"
                                                         if meta.get("execution_path") == "legacy_mixed" else None)))
                            except NotImplementedError as exc:
                                row.update(status="SKIP", reason=str(exc))
                            except Exception as exc:
                                row.update(status="ERROR", reason=str(exc))
                                traceback.print_exc()
                                writer.writerow(row)
                                handle.flush()
                                if getattr(args, "fail_fast", False):
                                    raise
                                continue
                            writer.writerow(row)
                            handle.flush()
                            fmt_ms = lambda value: "N/A" if value is None else f"{value:.4f}"
                            print(f"{row['matrix'][:28]:28} {row['value_dtype']:10} {row['index_dtype']:6} {op:5} {alg:34} "
                                  f"{fmt_ms(row.get('ms')):>10} {fmt_ms(row.get('process_cpu_ms')):>9} "
                                  f"{fmt_ms(row.get('process_gpu_ms')):>9} {fmt_ms(row.get('compute_ms')):>9} "
                                  f"{fmt_ms(vendor_ms):>9} {fmt_ms(row.get('speedup_vs_vendor')):>8} {row['status']}")


def main():
    parser = argparse.ArgumentParser(description="Native CSC SpMV benchmark/test.")
    parser.add_argument("mtx", nargs="*", help=".mtx files or directories")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--csv-csc", type=str, default=None, metavar="FILE")
    parser.add_argument("--dtypes", default="float32,float64,complex64,complex128")
    parser.add_argument("--index-dtypes", default="int32,int64")
    parser.add_argument("--ops", default="non,trans,conj")
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--timing", action="store_true")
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
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--alg", default=None, help="Explicit algorithm or all/compare; omit for existing delivery")
    parser.add_argument("--config", default=None, help="JSON configuration for one explicit algorithm")
    from benchmark_utils import add_type_combo_arguments, run_type_combo_benchmark
    add_type_combo_arguments(parser)
    args = parser.parse_args()
    if run_type_combo_benchmark("spmv_csc", args, parser):
        return
    if args.perf_metrics and args.alg is None:
        args.alg = "auto"
    try:
        value_dtypes = _parse_csv_tokens(args.dtypes, DTYPE_MAP, "--dtypes")
        index_dtypes = _parse_csv_tokens(
            args.index_dtypes, INDEX_DTYPE_MAP, "--index-dtypes"
        )
        ops = _parse_ops(args.ops)
    except ValueError as exc:
        parser.error(str(exc))
    if args.alg is not None:
        _run_registered_scan(args, value_dtypes, index_dtypes, ops)
        return
    if args.config is not None:
        parser.error("--config requires --alg")
    if args.synthetic:
        run_synthetic(
            value_dtypes=value_dtypes,
            index_dtypes=index_dtypes,
            ops=ops,
            warmup=args.warmup,
            iters=args.iters,
            timing=args.timing,
            run_cusparse=not args.no_cusparse,
            fail_fast=args.fail_fast,
        )
        return
    paths = []
    for path in args.mtx:
        if os.path.isfile(path) and path.endswith(".mtx"):
            paths.append(path)
        elif os.path.isdir(path):
            paths.extend(sorted(glob.glob(os.path.join(path, "*.mtx"))))
    if args.csv_csc:
        if not paths:
            paths = sorted(glob.glob("*.mtx"))
        if not paths:
            print("No .mtx files found for --csv-csc")
            return
        run_csv(
            paths,
            args.csv_csc,
            value_dtypes=value_dtypes,
            index_dtypes=index_dtypes,
            ops=ops,
            warmup=args.warmup,
            iters=args.iters,
            timing=args.timing,
            run_cusparse=not args.no_cusparse,
            fail_fast=args.fail_fast,
        )
        import q4_variant_bench

        if not any(token.split("=", 1)[0] == "--alg" for token in sys.argv[1:]):
            q4_variant_bench.run_and_append(
                "spmv_csc", paths, args.csv_csc, args.warmup, args.iters
            )
        return
    if not paths:
        print("No .mtx files. Use --synthetic or --csv-csc with inputs.")
        return
    run_csv(
        paths,
        "spmv_csc_results.csv",
        value_dtypes=value_dtypes,
        index_dtypes=index_dtypes,
        ops=ops,
        warmup=args.warmup,
        iters=args.iters,
        timing=args.timing,
        run_cusparse=not args.no_cusparse,
        fail_fast=args.fail_fast,
    )


if __name__ == "__main__":
    main()
