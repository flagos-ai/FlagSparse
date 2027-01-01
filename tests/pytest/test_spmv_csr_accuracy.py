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

import importlib
import json
import os
from pathlib import Path

import itertools

import pytest
import torch
import triton
import triton.language as tl

from flagsparse import flagsparse_spmv_csr
from flagsparse.sparse_operations import _common as common
from flagsparse.sparse_operations import _spmv_csr_kernels as _hcu_probe_kernels
from flagsparse.sparse_operations._spmv_csr_benchmark import golden_csr
from tests import reference_utils
from tests.pytest.accuracy_utils import (
    ACCELERATOR_REQUIRED,
    accelerator_available,
    accelerator_device,
    close_tolerances,
    golden_device,
)
from tests.pytest.param_shapes import SPMV_MN_SHAPES

spmv_mod = importlib.import_module("flagsparse.sparse_operations.spmv_csr")
pytestmark = pytest.mark.skipif(
    not accelerator_available(), reason=ACCELERATOR_REQUIRED
)


def _value_dtype_cases():
    cases = [
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
        ("float32", torch.float32),
        ("float64", torch.float64),
        ("complex64", torch.complex64),
        ("complex128", torch.complex128),
    ]
    return [(name, dtype) for name, dtype in cases if dtype is not None]


def _random_dense(shape, dtype, device):
    if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return torch.randn(shape, dtype=dtype, device=device)
    if dtype == torch.complex64:
        real = torch.randn(shape, dtype=torch.float32, device=device)
        imag = torch.randn(shape, dtype=torch.float32, device=device)
        return torch.complex(real, imag)
    if dtype == torch.complex128:
        real = torch.randn(shape, dtype=torch.float64, device=device)
        imag = torch.randn(shape, dtype=torch.float64, device=device)
        return torch.complex(real, imag)
    raise TypeError(f"unsupported dtype: {dtype}")


def _reference_dtype(dtype):
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if dtype == torch.float32:
        return torch.float64
    if dtype == torch.complex64:
        return torch.complex128
    return dtype


def _tol(dtype):
    # fp32 / fp16 / bf16 and complex64 accumulate in fp32-precision components and
    # carry standard fp32 SpMV error (order-dependent), so they use a realistic
    # fp32 tolerance rather than the fp64-then-cast accuracy of the former
    # baseline. fp64 and complex128 accumulate in fp64 and keep the strict shared
    # tolerance.
    if dtype in (torch.float32, torch.float16, torch.bfloat16, torch.complex64):
        return 1e-3, 1e-3
    return close_tolerances(dtype)


def _random_csr_mn(M, N, dtype, index_dtype, device):
    """Random CSR matrix: kernel inputs on ``device``, dense oracle copy on CPU.

    Construction runs on CPU because ``torch.where`` has no muDNN kernel for float64
    or complex on Moore Threads, so building the matrix on the accelerator failed
    before the operator under test was ever reached.  See ``golden_device()``.
    """
    golden = golden_device()
    denom = max(M * N, 1)
    p = min(0.25, max(0.06, 32.0 / denom))
    mask = torch.rand(M, N, device=golden) < p
    if int(mask.sum().item()) == 0:
        mask[0, 0] = True
    dense = torch.where(
        mask,
        _random_dense((M, N), dtype, golden),
        torch.zeros((), dtype=dtype, device=golden),
    )
    rows, cols = torch.nonzero(mask, as_tuple=True)
    data = dense[rows, cols].contiguous()
    row_counts = torch.bincount(rows, minlength=M)
    indptr = torch.zeros(M + 1, dtype=torch.int64, device=golden)
    indptr[1:] = torch.cumsum(row_counts, dim=0)
    return (
        data.to(device),
        cols.to(index_dtype).contiguous().to(device),
        indptr.to(index_dtype).to(device),
        dense,
    )


def _make_x(length, dtype, device):
    return _random_dense((length,), dtype, device)


def _op_transposes(op):
    return op in ("trans", "conj")


def _apply_dense_op(dense, op):
    if op == "non":
        return dense
    if op == "trans":
        return dense.t()
    if op == "conj":
        return dense.conj().t()
    raise ValueError(f"unsupported op: {op}")


def _assert_close(actual, expected, dtype):
    """Compare on the golden device; ``expected`` never leaves CPU."""
    rtol, atol = _tol(dtype)
    ref_dtype = _reference_dtype(dtype)
    golden = golden_device()
    assert torch.allclose(
        actual.to(device=golden, dtype=ref_dtype),
        expected.to(device=golden, dtype=ref_dtype),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.spmv_csr
@pytest.mark.parametrize("M, N", SPMV_MN_SHAPES)
@pytest.mark.parametrize(
    "name,dtype", _value_dtype_cases(), ids=[c[0] for c in _value_dtype_cases()]
)
@pytest.mark.parametrize(
    "index_dtype", [torch.int32, torch.int64], ids=["int32", "int64"]
)
@pytest.mark.parametrize("op", ["non", "trans", "conj"], ids=["non", "trans", "conj"])
def test_spmv_csr_matches_dense_reference(M, N, name, dtype, index_dtype, op):
    device = accelerator_device()
    data, indices, indptr, dense = _random_csr_mn(M, N, dtype, index_dtype, device)
    transpose = _op_transposes(op)
    x_len = M if transpose else N
    x = _make_x(x_len, dtype, golden_device())
    ref_dtype = _reference_dtype(dtype)
    if common._use_scipy_accuracy_reference():
        matrix = reference_utils.scipy_csr(data, indices, indptr, (M, N), ref_dtype)
        ref = reference_utils.as_torch(
            reference_utils.spmv(matrix, x, ref_dtype, op=op),
            ref_dtype,
            golden_device(),
        ).to(dtype)
    else:
        ref_mat = _apply_dense_op(dense, op)
        ref = (ref_mat.to(ref_dtype) @ x.to(ref_dtype)).to(dtype)
    out = flagsparse_spmv_csr(
        data,
        indices,
        indptr,
        x.to(device),
        shape=(M, N),
        op=op,
        index_fallback_policy="auto",
    )
    _assert_close(out, ref, dtype)


@pytest.mark.spmv_csr
def test_spmv_csr_prepared_transpose_mismatch_rejected():
    device = accelerator_device()
    data, indices, indptr, _dense = _random_csr_mn(
        8, 10, torch.float32, torch.int32, device
    )
    prepared = spmv_mod.prepare_spmv_csr(data, indices, indptr, (8, 10), transpose=True)
    x = torch.randn(8, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="does not match prepared.transpose"):
        flagsparse_spmv_csr(x=x, prepared=prepared, transpose=False)


@pytest.mark.spmv_csr
def test_spmv_csr_prepared_op_mismatch_rejected():
    device = accelerator_device()
    data, indices, indptr, _dense = _random_csr_mn(
        8, 10, torch.complex64, torch.int32, device
    )
    prepared = spmv_mod.prepare_spmv_csr(data, indices, indptr, (8, 10), op="conj")
    x = _make_x(8, torch.complex64, device)
    with pytest.raises(ValueError, match="does not match prepared.op"):
        flagsparse_spmv_csr(x=x, prepared=prepared, op="trans")


@pytest.mark.spmv_csr
def test_spmv_csr_int64_auto_fallback_to_int32(monkeypatch):
    device = accelerator_device()
    data, indices, indptr, dense = _random_csr_mn(
        12, 9, torch.float32, torch.int64, device
    )
    x = torch.randn(9, dtype=torch.float32, device=golden_device())
    ref = dense.to(torch.float64) @ x.to(torch.float64)
    state = {"forced_once": False}
    original = spmv_mod._execute_spmv_route

    def fail_int64_once(prepared, x_in, out=None, timing=False):
        if prepared.kernel_indices.dtype == torch.int64 and not state["forced_once"]:
            state["forced_once"] = True
            raise RuntimeError("unsupported int64 kernel indices")
        return original(prepared, x_in, out=out, timing=timing)

    monkeypatch.setattr(spmv_mod, "_execute_spmv_route", fail_int64_once)
    out = flagsparse_spmv_csr(
        data,
        indices,
        indptr,
        x.to(device),
        shape=(12, 9),
        index_fallback_policy="auto",
    )
    assert state["forced_once"]
    rtol, atol = _tol(torch.float32)
    assert torch.allclose(
        out.to(device=golden_device(), dtype=torch.float64), ref, rtol=rtol, atol=atol
    )


@pytest.mark.spmv_csr
def test_spmv_csr_int64_strict_no_fallback(monkeypatch):
    device = accelerator_device()
    data, indices, indptr, _dense = _random_csr_mn(
        12, 9, torch.float32, torch.int64, device
    )
    x = torch.randn(9, dtype=torch.float32, device=device)

    original = spmv_mod._execute_spmv_route

    def fail_int64(prepared, x_in, out=None, timing=False):
        if prepared.kernel_indices.dtype == torch.int64:
            raise RuntimeError("unsupported int64 kernel indices")
        return original(prepared, x_in, out=out, timing=timing)

    monkeypatch.setattr(spmv_mod, "_execute_spmv_route", fail_int64)
    with pytest.raises(RuntimeError, match="unsupported int64 kernel indices"):
        flagsparse_spmv_csr(
            data,
            indices,
            indptr,
            x,
            shape=(12, 9),
            index_fallback_policy="strict",
        )


@pytest.mark.spmv_csr
def test_spmv_csr_int64_auto_does_not_fallback_when_index_exceeds_int32(monkeypatch):
    device = accelerator_device()
    limit = spmv_mod._INDEX_LIMIT_INT32
    data = torch.ones(1, dtype=torch.float32, device=device)
    prepared = spmv_mod.PreparedCsrSpmv(
        data=data,
        kernel_indices=torch.tensor([limit + 1], dtype=torch.int64, device=device),
        kernel_indptr=torch.tensor([0, 1], dtype=torch.int64, device=device),
        shape=(1, limit + 2),
        n_rows=1,
        n_cols=limit + 2,
        block_nnz=256,
        max_segments=1,
        max_row_nnz=1,
        opt_buckets=[],
        transpose=False,
        index_fallback_policy="auto",
    )

    def fail_launch(_prepared, _x, use_opt=False, opt_buckets=None):
        raise RuntimeError("unsupported native int64 kernel indices")

    monkeypatch.setattr(spmv_mod, "_run_spmv_prepared", fail_launch)
    x = torch.empty(0, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="int32 fallback is unsafe"):
        spmv_mod._run_spmv_prepared_with_fallback(prepared, x, use_opt=False)


NEW_ALGORITHMS = spmv_mod.SPMV_CSR_NEW_ALGORITHMS
# The new CSR routes have launch profiles only for CUDA and ROCm.  Keep their
# coverage on those backends, but do not collect them as skipped XPU tests.
TESTED_ALGORITHMS = spmv_mod.list_spmv_csr_algorithms(
    backend=spmv_mod._backend_name(), dtype=torch.float32
)
TESTED_NEW_ALGORITHMS = tuple(
    alg for alg in NEW_ALGORITHMS if alg in TESTED_ALGORITHMS
    and "non" in spmv_mod.get_spmv_csr_algorithm_spec(alg)["ops"]
)
TESTED_ROUTES = tuple((alg, op) for alg in TESTED_ALGORITHMS
                      for op in spmv_mod.get_spmv_csr_algorithm_spec(alg)["ops"])
TARGETED_ROUTES = tuple((alg, op) for alg in
                       ("csr_row_refill_reduce", "csr_transpose_sharded_atomic")
                       if alg in TESTED_ALGORITHMS
                       for op in spmv_mod.get_spmv_csr_algorithm_spec(alg)["ops"])


def _csr_mark_raw(cases):
    """Mark individual GPU cases; pure policy tests and non-Raw layouts remain."""
    result = []
    for case in cases:
        values = case if isinstance(case, tuple) else (case,)
        raw = spmv_mod.get_spmv_csr_algorithm_spec(values[0]).get("uses_tle_raw", False)
        result.append(pytest.param(*values, marks=pytest.mark.tle_raw if raw else (),
                                   id="-".join(str(value) for value in values)))
    return tuple(result)


REGRESSIONS = json.loads(
    (Path(__file__).resolve().parents[1] / "data/spmv_csr_regressions.json").read_text()
)


def _native_case(lengths, dtype, col_dtype, ptr_dtype, n=4099):
    device = accelerator_device()
    counts = torch.tensor(lengths, dtype=torch.int64)
    ptr = torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0)))
    nnz = int(ptr[-1])
    common._ACCEL.manual_seed(71)
    data = torch.randn(nnz, dtype=dtype, device=device)
    col = (torch.arange(nnz, dtype=torch.int64) % n).to(device=device, dtype=col_dtype)
    ptr = ptr.to(device=device, dtype=ptr_dtype)
    x = torch.randn(n, dtype=dtype, device=device)
    return data, col, ptr, x, (len(lengths), n)


def _new_prepared(data, col, ptr, shape, alg, request=None, **kwargs):
    if alg in spmv_mod._csr_config.HCU_NON_VARIANTS:
        spec = spmv_mod.get_spmv_csr_algorithm_spec(alg)
        if spmv_mod._csr_config.dtype_name(data.dtype) not in spec["value_dtypes"]:
            pytest.skip(f"{alg} does not support {data.dtype}")
    try:
        return spmv_mod.prepare_spmv_csr(data, col, ptr, shape, alg=alg, **kwargs)
    except spmv_mod._csr_config.BackendCapabilityUnavailable as exc:
        # Missing hardware/compiler capabilities are distinct from compilation
        # and runtime faults, which must propagate as failures.
        if (request is not None and spmv_mod._backend_name() == "cuda"
                and request.config.getoption("require_flagtree", default=False)
                and spmv_mod.get_spmv_csr_algorithm_spec(alg).get("uses_tle_raw")):
            pytest.fail(f"Required CUDA TLE route {alg} is unavailable: {exc}")
        pytest.skip(str(exc))


def _record_short_row_numerics(data, col, ptr, x, actual, expected, rtol, atol, record_property):
    """Replay only a failing half->FP32 row on CPU; never change the oracle.

    This is a failure diagnostic, outside all operator/performance timing. A
    match with serial FP32 is evidence about rounding order, not a reason to
    accept a result that failed the shared tolerance.
    """
    if data.dtype not in (torch.float16, torch.bfloat16) or actual.dtype != torch.float32:
        return
    actual, expected = actual.detach().cpu(), expected.detach().cpu()
    if actual.shape != expected.shape or not actual.numel():
        record_property("short_row_numerics", dict(reason="shape mismatch or empty output"))
        return
    if not (torch.isfinite(actual).all() and torch.isfinite(expected).all()):
        record_property("short_row_numerics", dict(reason="nonfinite output/reference"))
        return
    error = (actual.double() - expected.double()).abs()
    normalized = error / (atol + rtol * expected.double().abs())
    row = int(normalized.argmax())
    pointers = ptr.detach().cpu().to(torch.int64)
    start, stop = int(pointers[row]), int(pointers[row + 1])
    values = data[start:stop].detach().cpu().float()
    columns = col[start:stop].detach().cpu().to(torch.int64)
    rhs = x.detach().cpu().float()[columns]
    products = values * rhs
    serial = torch.zeros((), dtype=torch.float32, device="cpu")
    for product in products:
        serial.add_(product)
    # Explicit pairwise FP32 additions, rather than an unspecified sum kernel.
    tree = products.clone()
    while tree.numel() > 1:
        if tree.numel() % 2:
            tree = torch.cat((tree, torch.zeros(1, dtype=torch.float32, device="cpu")))
        tree = tree[::2] + tree[1::2]
    pairwise = float(tree[0]) if tree.numel() else 0.0
    exact_products = values.double() * rhs.double()
    reference64 = float(exact_products.sum())
    scale = float(atol + rtol * expected[row].double().abs())
    record_property("short_row_numerics", dict(
        input_seed=71, row=row, row_nnz=stop - start,
        failed_elements=int((normalized > 1).sum()),
        rtol=rtol, atol=atol, gpu_result=float(actual[row]),
        golden_output=float(expected[row]), reference_fp64=reference64,
        sum_abs_products=float(exact_products.abs().sum()),
        serial_fp32=float(serial), pairwise_fp32=pairwise,
        gpu_matches_serial_fp32=bool(actual[row] == serial),
        gpu_normalized_error=float(normalized[row]),
        serial_normalized_error=abs(float(serial) - float(expected[row])) / scale,
        pairwise_normalized_error=abs(pairwise - float(expected[row])) / scale,
    ))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _csr_mark_raw(tuple(a for a in TESTED_NEW_ALGORITHMS
                                      if a not in spmv_mod._csr_config.SHORT_ROW_ALGORITHMS)))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_spmv_csr_default_segment_multilevel(alg, dtype):
    data, col, ptr, x, shape = _native_case(
        [1024 * 257 + 1], dtype, torch.int64, torch.int32
    )
    prepared = _new_prepared(data, col, ptr, shape, alg)
    result = spmv_mod.flagsparse_spmv_csr_run(prepared, x)
    rtol, atol = close_tolerances(dtype)
    torch.testing.assert_close(
        result.cpu(), golden_csr(data, col, ptr, x, shape), rtol=rtol, atol=atol
    )


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _csr_mark_raw(TESTED_NEW_ALGORITHMS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "col_dtype,ptr_dtype",
    [
        (torch.int32, torch.int32),
        (torch.int32, torch.int64),
        (torch.int64, torch.int32),
        (torch.int64, torch.int64),
    ],
)
@pytest.mark.parametrize(
    "lengths",
    [
        [],
        [0] * 19,
        [0, 1, 7, 8, 9, 31, 32] * 3,
        [0, 33, 1024, 1, 1025, 32, 2048, 2049, 7],
    ],
)
def test_spmv_csr_new_boundaries(alg, dtype, col_dtype, ptr_dtype, lengths):
    data, col, ptr, x, shape = _native_case(lengths, dtype, col_dtype, ptr_dtype)
    prepared = _new_prepared(data, col, ptr, shape, alg)
    out = torch.full((shape[0],), float("nan"), device=data.device, dtype=dtype)
    actual, meta = spmv_mod.flagsparse_spmv_csr_run(
        prepared, x, out=out, return_meta=True, timing=True
    )
    assert actual is out
    rtol, atol = close_tolerances(dtype)
    torch.testing.assert_close(
        actual.cpu(), golden_csr(data, col, ptr, x, shape), rtol=rtol, atol=atol
    )
    assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
    native_fp32 = (common._is_rocm_runtime() and dtype == torch.float32
                   and alg in ("row_tile", "row_vector", "row_split_reduce", "row_adaptive_split")
                   and max(lengths, default=0) <= 32)
    assert meta["compute_dtype"] == ("float32" if native_fp32 else "float64")
    assert meta["alg_resolved"] == alg
    assert not prepared.opt_buckets


@pytest.mark.spmv_csr
@pytest.mark.parametrize(
    "alg",
    tuple(
        alg
        for alg in ("row_split_reduce", "row_adaptive_split")
        if alg in TESTED_NEW_ALGORITHMS
    ),
)
@pytest.mark.parametrize("dtype", spmv_mod.SUPPORTED_SPMV_VALUE_DTYPES)
def test_spmv_csr_multilevel_and_rebuild(alg, dtype, monkeypatch):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels

    config = {
        "short_row_threshold": 4,
        "split_row_threshold": 8,
        "row_split_reduce": {"segment_nnz": 8, "reduce_block_size": 2},
    }
    data, col, ptr, x, shape = _native_case(
        [0, 1, 4, 8, 9, 8 * 17 + 1, 2], dtype, torch.int64, torch.int32
    )
    prepared = _new_prepared(data, col, ptr, shape, alg, config=config)
    plans = []
    original = kernels.build_plan

    def record_plan(*args):
        plan = original(*args)
        plans.append(plan)
        return plan

    monkeypatch.setattr(kernels, "build_plan", record_plan)
    for vector in (x, x * -0.75):
        result = spmv_mod.flagsparse_spmv_csr_run(prepared, vector)
        rtol, atol = close_tolerances(dtype)
        torch.testing.assert_close(
            result.cpu(),
            golden_csr(data, col, ptr, vector, shape),
            rtol=rtol,
            atol=atol,
        )
    assert len(plans) == 2 and plans[0] is not plans[1]
    assert len(plans[0]["levels"]) == 5


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _csr_mark_raw(TESTED_NEW_ALGORITHMS))
def test_spmv_csr_cancellation(alg):
    data, col, ptr, x, shape = _native_case(
        [1025, 0, 1031], torch.float32, torch.int64, torch.int64
    )
    data.copy_(
        torch.tensor(
            [1e6, 1, -1e6, -1] * (data.numel() // 4) + [1] * (data.numel() % 4),
            device=data.device,
        )
    )
    x.fill_(1)
    prepared = _new_prepared(data, col, ptr, shape, alg)
    actual = spmv_mod.flagsparse_spmv_csr_run(prepared, x)
    rtol, atol = close_tolerances(data.dtype)
    torch.testing.assert_close(
        actual.cpu(), golden_csr(data, col, ptr, x, shape), rtol=rtol, atol=atol
    )


@pytest.mark.spmv_csr
def test_spmv_csr_new_out_and_prepared_validation():
    data, col, ptr, x, shape = _native_case(
        [1, 2, 3, 0], torch.float32, torch.int32, torch.int64, n=4
    )
    prepared = _new_prepared(data, col, ptr, shape, "row_vector")
    for out in (
        x,
        data[:4],
        torch.empty(3, device=x.device),
        torch.empty(4, device=x.device, dtype=torch.float64),
    ):
        with pytest.raises((ValueError, TypeError)):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)
    for args in (
        {"op": "trans"},
        {"alg": "row_tile"},
        {"config": {"row_vector": {"block_nnz": 64}}},
    ):
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, **args)
    transposed = spmv_mod.prepare_spmv_csr(
        data, col, ptr, shape, alg="row_vector", op="trans"
    )
    assert transposed.shape == shape
    assert transposed.kernel_indptr is ptr


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", _csr_mark_raw(tuple((a, op) for a in TESTED_NEW_ALGORITHMS
                                        for op in spmv_mod.get_spmv_csr_algorithm_spec(a)["ops"])))
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.complex128])
def test_spmv_csr_new_fallback_preserves_selection(alg, dtype, op, monkeypatch):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels

    data, col, ptr, x, shape = _native_case([0, 3, 65], dtype, torch.int64, torch.int64)
    if op != "non":
        x = _make_x(shape[0], dtype, data.device)
    config = (None if alg in spmv_mod._csr_config.ABC_ALGORITHMS + spmv_mod._csr_config.PORTFOLIO_ALGORITHMS + spmv_mod._csr_config.NONRAW_ALGORITHMS + spmv_mod._csr_config.ALPHA_ALGORITHMS else {"window_rows": 32} if alg == "csr_window_grouped_reduce"
              else {"strips_per_program": 32} if alg == "csr_merge_event_atomic"
              else {"window_rows": 128} if alg == "csr_row_refill_reduce"
              else {"block_nnz": 64} if alg == "csr_rowgroup_stream_reduce"
              else {"rows_per_program": 32} if alg in ("csr_row_scalar_strip", "csr_row_scalar_bound", "csr_row_scalar_tail_reduce")
              else {"long_row_threshold": 32, "segment_nnz": 32, "block_nnz": 32} if alg in spmv_mod._csr_config.LONGROW_ALGORITHMS
              else {"short_row_threshold": 8, "block_nnz": 64} if alg in spmv_mod._csr_config.ROWQUEUE_ALGORITHMS
              else {"long_row_threshold": 32, "cooperative_parts": 4, "block_nnz": 32} if alg in spmv_mod._csr_config.COOPERATIVE_ALGORITHMS
              else {"short_row_threshold": 8, "long_row_threshold": 32, "block_nnz": 64} if alg in spmv_mod._csr_config.THREE_TIER_ALGORITHMS
              else {"block_nnz": 128, "atomic_mode": "all"} if alg == "csr_nnz_local_reduce_atomic"
              else {"block_nnz": 16} if alg == "csr_row_static_tile"
              else {"row_vector": {"block_nnz": 64}})
    prepared = _new_prepared(data, col, ptr, shape, alg, config=config, op=op)
    if alg in spmv_mod._csr_config.LONGROW_ALGORITHMS + spmv_mod._csr_config.ROWQUEUE_ALGORITHMS + spmv_mod._csr_config.COOPERATIVE_ALGORITHMS + spmv_mod._csr_config.THREE_TIER_ALGORITHMS + ("csr_nnz_local_reduce_atomic",) + spmv_mod._csr_config.EXPERIMENT_ALGORITHMS + spmv_mod._csr_config.ABC_ALGORITHMS + spmv_mod._csr_config.PORTFOLIO_ALGORITHMS + spmv_mod._csr_config.NONRAW_ALGORITHMS + spmv_mod._csr_config.ALPHA_ALGORITHMS:
        name = "run_alpha_spmv" if alg in spmv_mod._csr_config.ALPHA_ALGORITHMS else "run_nonraw_spmv" if alg in spmv_mod._csr_config.NONRAW_ALGORITHMS else "run_portfolio" if alg in spmv_mod._csr_config.PORTFOLIO_ALGORITHMS else "run_abc" if alg in spmv_mod._csr_config.ABC_ALGORITHMS else {"csr_window_grouped_reduce": "run_window_or_merge", "csr_merge_event_atomic": "run_window_or_merge",
                "csr_longrow_queue_atomic": "run_longrow_queue", "csr_longrow_grid_atomic": "run_longrow_grid",
                "csr_nnz_local_reduce_atomic": "run_nnz_local_reduce", "csr_short_rowqueue_vector": "run_short_rowqueue",
                "csr_short_rowqueue_strided_vector": "run_short_rowqueue_strided",
                "csr_longrow_cooperative_reduce": "run_longrow_cooperative",
                "csr_three_tier_queue_reduce": "run_three_tier_queue",
                "csr_three_tier_bounded_reduce": "run_three_tier_bounded",
                "csr_three_tier_ticket_reduce": "run_three_tier_ticket",
                "csr_three_tier_fused_static_reduce": "run_three_tier_fused_static"}[alg]
        original = getattr(kernels, name)
        def fail_queue_i64(route, vector, output, timing, phase):
            if route.kernel_indices.dtype == torch.int64:
                raise RuntimeError("unsupported int64 kernel indices")
            assert route.alg == alg and route.config == prepared.config
            return original(route, vector, output, timing, phase)
        monkeypatch.setattr(kernels, name, fail_queue_i64)
    else:
        original = kernels.compute
        def fail_i64(route, vector, output, algorithm, cfg, plan):
            if route.kernel_indices.dtype == torch.int64:
                raise RuntimeError("unsupported int64 kernel indices")
            assert algorithm == alg and cfg == prepared.config
            return original(route, vector, output, algorithm, cfg, plan)
        monkeypatch.setattr(kernels, "compute", fail_i64)

    actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, return_meta=True)
    rtol, atol = close_tolerances(data.dtype)
    torch.testing.assert_close(
        actual.cpu(), golden_csr(data, col, ptr, x, shape, op), rtol=rtol, atol=atol
    )
    assert meta["index_fallback_applied"] and meta["alg_resolved"] == alg
    assert meta["indices_dtype"] == "int32" and meta["input_indices_dtype"] == "int64"
    assert prepared.op == spmv_mod._normalize_spmv_op(op)
    prepared.index_fallback_policy = "strict"
    with pytest.raises(RuntimeError, match="unsupported int64"):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x)


if not TESTED_NEW_ALGORITHMS:
    # Do not leave empty parametrizations behind: an empty parametrization is
    # reported by pytest as a skipped case, which obscures XPU delivery rows.
    test_spmv_csr_default_segment_multilevel = None
    test_spmv_csr_new_boundaries = None
    test_spmv_csr_multilevel_and_rebuild = None
    test_spmv_csr_cancellation = None
    test_spmv_csr_new_out_and_prepared_validation = None
    test_spmv_csr_new_fallback_preserves_selection = None


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", _csr_mark_raw(TESTED_ROUTES))
@pytest.mark.parametrize(
    "dtype",
    spmv_mod.SUPPORTED_SPMV_VALUE_DTYPES,
    ids=lambda dtype: str(dtype).removeprefix("torch."),
)
@pytest.mark.parametrize("matrix_name", REGRESSIONS["matrices"])
def test_spmv_csr_external_matrix_regressions(alg, dtype, op, matrix_name):
    """Set FLAGSPARSE_SPMV_CSR_MTX_DIR to run every supplied matrix, including FP32 failures."""
    directory = os.environ.get("FLAGSPARSE_SPMV_CSR_MTX_DIR")
    if not directory:
        pytest.skip("external matrix regression directory not configured")
    from tests.mtx_fast import load_csr

    paths = list(Path(directory).rglob(matrix_name))
    assert (
        len(paths) == 1
    ), f"expected exactly one regression input {matrix_name} under {directory}"
    path = paths[0]
    data, col, ptr, shape = load_csr(path, dtype=dtype, device=accelerator_device())
    common._ACCEL.manual_seed(2026)
    assert not col.numel() or int(col.max()) <= 2147483647
    col, ptr = col.to(torch.int32), ptr.to(torch.int64)
    x = torch.randn(
        shape[1] if op == "non" else shape[0], dtype=dtype, device=data.device
    )
    prepared = _new_prepared(data, col, ptr, shape, alg, op=op)
    actual = spmv_mod.flagsparse_spmv_csr_run(prepared, x)
    rtol, atol = close_tolerances(dtype)
    torch.testing.assert_close(
        actual.cpu(),
        golden_csr(data, col, ptr, x, shape, op),
        rtol=rtol,
        atol=atol,
        msg=str(path),
    )


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", _csr_mark_raw(TESTED_ROUTES))
@pytest.mark.parametrize("dtype", spmv_mod.SUPPORTED_SPMV_VALUE_DTYPES)
@pytest.mark.parametrize(
    "col_dtype,ptr_dtype",
    [
        (torch.int32, torch.int32),
        (torch.int32, torch.int64),
        (torch.int64, torch.int32),
        (torch.int64, torch.int64),
    ],
)
def test_spmv_csr_full_dtype_op_surface(alg, dtype, op, col_dtype, ptr_dtype):
    if alg == "legacy_bucket_vector" and col_dtype == torch.int64:
        pytest.skip("legacy bucket requires int32 column indices")
    data, col, ptr, _, shape = _native_case(
        [3, 0, 1, 5], dtype, col_dtype, ptr_dtype, n=7
    )
    # Unsorted, duplicate column IDs and an explicit zero are retained by transpose.
    col.copy_(
        torch.tensor([5, 1, 5, 2, 6, 0, 3, 0, 1], device=col.device, dtype=col_dtype)
    )
    data[0] = 0
    x = _make_x(shape[1] if op == "non" else shape[0], dtype, data.device)
    prepared = _new_prepared(data, col, ptr, shape, alg, op=op)
    assert prepared.shape == shape and prepared.kernel_indptr is ptr
    output_size = shape[0] if op == "non" else shape[1]
    out = torch.full((output_size,), float("nan"), dtype=dtype, device=data.device)
    actual, meta = spmv_mod.flagsparse_spmv_csr_run(
        prepared, x, out=out, return_meta=True
    )
    assert actual is out
    rtol, atol = close_tolerances(dtype)
    torch.testing.assert_close(
        actual.cpu(), golden_csr(data, col, ptr, x, shape, op), rtol=rtol, atol=atol
    )
    expected_compute = str(dtype).removeprefix("torch.")
    family = spmv_mod._csr_config.HCU_NON_VARIANTS.get(alg, alg)
    if dtype in (torch.float16, torch.bfloat16):
        expected_compute = "float32"
    elif dtype == torch.float32 and family in (*NEW_ALGORITHMS, "legacy_rowpar"):
        expected_compute = "float64"
        if common._is_rocm_runtime() and family in (
            "row_tile", "row_vector", "row_split_reduce", "row_adaptive_split"
        ):
            # Both original and transposed matrices in this fixture have at
            # most nine entries per row, so the existing native shortcut runs.
            expected_compute = "float32"
    assert meta["compute_dtype"] == expected_compute
    assert meta["transpose_strategy"] == (
        "none" if op == "non" else spmv_mod.get_spmv_csr_algorithm_spec(alg)["transpose_strategy"]
    )
    assert meta["alg_resolved"] == alg
    with pytest.raises(ValueError):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out[:-1])
    with pytest.raises(ValueError):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x[:-1])


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _csr_mark_raw(tuple(a for a in TESTED_ALGORITHMS if spmv_mod.get_spmv_csr_algorithm_spec(a)["transpose_strategy"] == "per_run_csr_rebuild")))
@pytest.mark.parametrize("op", ["trans", "conj"])
def test_spmv_csr_transpose_rebuilt_inside_each_run(alg, op, monkeypatch):
    data, col, ptr, _, shape = _native_case(
        [1] * 2051, torch.complex64, torch.int32, torch.int64, n=3
    )
    col.zero_()  # Short original rows become one long output row and two empty rows.
    data.fill_(1 + 0.5j)
    x = torch.full((shape[0],), 1 + 0.25j, dtype=data.dtype, device=data.device)
    rebuilds = []
    original = spmv_mod._transpose_csr_for_spmv

    def record(*args, **kwargs):
        value = original(*args, **kwargs)
        rebuilds.append(value)
        return value

    monkeypatch.setattr(spmv_mod, "_transpose_csr_for_spmv", record)
    config = (
        {"row_split_reduce": {"segment_nnz": 8, "reduce_block_size": 2}}
        if alg in ("row_split_reduce", "row_adaptive_split")
        else None
    )
    prepared = _new_prepared(data, col, ptr, shape, alg, op=op, config=config)
    assert not rebuilds
    saved_data = data.clone()
    actual, meta = spmv_mod.flagsparse_spmv_csr_run(
        prepared, x, timing=True, return_meta=True
    )
    assert len(rebuilds) == 2  # Complete run and separate phase diagnostic.
    second, plain = spmv_mod.flagsparse_spmv_csr_run(prepared, -x, return_meta=True)
    assert len(rebuilds) == 3
    assert rebuilds[0][2].data_ptr() != rebuilds[1][2].data_ptr()
    assert prepared.shape == shape and prepared.data is data
    torch.testing.assert_close(data, saved_data, rtol=0, atol=0)
    rtol, atol = close_tolerances(data.dtype)
    ref = golden_csr(data, col, ptr, x, shape, op)
    torch.testing.assert_close(actual.cpu(), ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(second.cpu(), -ref, rtol=rtol, atol=atol)
    for timing_meta in (plain, meta):
        assert (
            timing_meta["ms"] == timing_meta["gpu_ms"] + timing_meta["process_cpu_ms"]
        )
    assert meta["process_gpu_ms"] >= 0 and meta["compute_ms"] >= 0


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", _csr_mark_raw(TESTED_ROUTES))
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.complex64, torch.complex128]
)
@pytest.mark.parametrize("shape", [(0, 7), (5, 0), (0, 0), (5, 7)])
def test_spmv_csr_empty_dtype_ops(alg, dtype, op, shape):
    device = accelerator_device()
    data = torch.empty(0, dtype=dtype, device=device)
    col = torch.empty(0, dtype=torch.int32, device=device)
    ptr = torch.zeros(shape[0] + 1, dtype=torch.int64, device=device)
    x = torch.ones(shape[1] if op == "non" else shape[0], dtype=dtype, device=device)
    prepared = _new_prepared(data, col, ptr, shape, alg, op=op)
    actual = spmv_mod.flagsparse_spmv_csr_run(prepared, x)
    assert actual.shape == (shape[0] if op == "non" else shape[1],)
    assert torch.count_nonzero(actual) == 0


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", _csr_mark_raw(TESTED_ROUTES))
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_spmv_csr_complex_cancellation(alg, dtype, op):
    data, col, ptr, _, shape = _native_case(
        [1025, 0, 1031], dtype, torch.int32, torch.int64, n=3
    )
    col.zero_()
    pattern = torch.tensor(
        [10000 + 5000j, 1 - 2j, -10000 - 5000j, -1 + 2j],
        dtype=dtype,
        device=data.device,
    )
    data.copy_(pattern.repeat((data.numel() + 3) // 4)[: data.numel()])
    x = torch.full(
        (shape[1] if op == "non" else shape[0],),
        1 + 0.5j,
        dtype=dtype,
        device=data.device,
    )
    prepared = _new_prepared(data, col, ptr, shape, alg, op=op)
    actual = spmv_mod.flagsparse_spmv_csr_run(prepared, x)
    rtol, atol = close_tolerances(dtype)
    torch.testing.assert_close(
        actual.cpu(), golden_csr(data, col, ptr, x, shape, op), rtol=rtol, atol=atol
    )


# Explicit migrated algorithms share this operator's marker, golden and tolerance.

@pytest.mark.spmv_csr
@pytest.mark.skipif(common._backend_name() != "cuda" or not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("alg,config", [
    ("csr_subgroup_pair_mixed", {"csr_subgroup_pair_mixed": {"prefetch_chunks": k}}) for k in (1, 2)
] + [
    ("csr_nnz_tile_reduce", dict(plan_mode=mode, block_nnz=8, reduce_block_size=4, workspace_bytes=256))
    for mode in ("compact", "fixed")
])
@pytest.mark.parametrize("dtype,output", [
    (torch.float16, torch.float16), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32), (torch.float32, torch.float64), (torch.float64, torch.float64),
])
def test_spmv_csr_non_real_reductions(alg, config, dtype, output):
    # (1+d)(1-d)-1 must survive even when the final output is FP32.
    d = 2.0 ** (-26 if dtype == torch.float64 else -13 if dtype == torch.float32 else -4)
    a = torch.tensor([1 + d, -1] + [0.125] * 513, dtype=dtype, device="cuda")
    col = torch.tensor([0] + [1] * 514, dtype=torch.int32, device=a.device)
    ptr = torch.tensor([0, 2, 2, 515, 515], dtype=torch.int64, device=a.device)
    x = torch.tensor([1 - d, 0., 1., 0.], dtype=dtype, device=a.device)[::2]
    expected = torch.tensor([-d * d, 0, 513 / 8, 0], dtype=output)
    route = spmv_mod.prepare_spmv_csr(a, col, ptr, (4, 2), alg=alg, config=config, op="non")
    backing = torch.full((8,), float("nan"), dtype=output, device=a.device)
    out = backing[::2]
    for factor in (1, -1):
        a.mul_(factor)
        out.fill_(float("nan"))
        actual, meta = spmv_mod.flagsparse_spmv_csr_run(route, x, out=out, return_meta=True)
        assert actual is out and meta["alg_resolved"] == alg
        assert meta["compute_dtype"] == ("float64" if dtype in (torch.float32, torch.float64) else "float32")
        assert torch.isnan(backing[1::2]).all()
        torch.testing.assert_close(actual.cpu(), expected * factor, rtol=0, atol=0)
        if alg == "csr_nnz_tile_reduce":
            assert meta["plan_builds"] == 1 and meta["workspace_peak_bytes"] <= 256


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("lengths", [[], [0, 0, 0], [0, 1, 7, 8, 9, 0, 513, 2, 0]])
@pytest.mark.parametrize("plan_mode", ["compact", "fixed"])
@pytest.mark.parametrize("workspace", [512, 16384])
def test_spmv_csr_nnz_tiles_batched_boundaries(plan_mode, workspace, dtype, wide, lengths):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    if "csr_nnz_tile_reduce" not in spmv_mod.list_spmv_csr_algorithms(dtype=dtype, backend=common._backend_name()):
        pytest.skip("NNZ tile capability is unavailable on this backend")
    output_dtype = torch.float32 if wide else dtype
    device = accelerator_device()
    ptr_cpu = torch.tensor([0] + list(itertools.accumulate(lengths)), dtype=torch.int64)
    count = int(ptr_cpu[-1])
    cols_cpu = (torch.arange(count) * 13) % 37
    values_cpu = torch.where(torch.arange(count) % 3 == 0, -0.125, 0.25).to(dtype)
    values, cols, ptr = values_cpu.to(device), cols_cpu.to(device), ptr_cpu.to(device)
    x = torch.full((37,), 0.5, dtype=dtype, device=device)
    cfg = dict(block_nnz=8, reduce_block_size=4, workspace_bytes=workspace, plan_mode=plan_mode)
    try:
        prepared = spmv_mod.prepare_spmv_csr(values, cols, ptr, (len(lengths), 37),
                                            alg="csr_nnz_tile_reduce", config=cfg)
        backing = torch.full((2 * len(lengths),), float("nan"), dtype=output_dtype, device=device)
        out = backing[::2]
        for _ in range(2):
            values.mul_(0.5)
            out.fill_(float("nan"))
            result, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True)
            expected = torch.zeros(len(lengths), dtype=torch.float64)
            owners = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths, dtype=torch.int64))
            expected.index_add_(0, owners, values.cpu().double() * 0.5)
            assert result is out
            rtol, atol = close_tolerances(output_dtype)
            torch.testing.assert_close(result.cpu(), expected.to(output_dtype), rtol=rtol, atol=atol)
            assert meta["workspace_peak_bytes"] <= cfg["workspace_bytes"]
            assert meta["plan_builds"] == 1
            assert meta["plan_mode"] == plan_mode
            if plan_mode == "fixed":
                assert "boundary_record_count" not in meta
                assert meta["boundary_slot_capacity"] >= 0
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))

@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("plan_mode", ["compact", "fixed"])
@pytest.mark.parametrize("return_time,return_meta,timing", list(itertools.product([False, True], repeat=3)))
def test_spmv_csr_nnz_return_contract(dtype, wide, plan_mode, return_time, return_meta, timing):
    """Benchmark requests time+metadata; tensor-only success is not sufficient."""
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    if "csr_nnz_tile_reduce" not in spmv_mod.list_spmv_csr_algorithms(dtype=dtype, backend=common._backend_name()):
        pytest.skip("NNZ tile capability is unavailable on this backend")
    device = accelerator_device()
    output_dtype = torch.float32 if wide else dtype
    values = torch.tensor([1, 0.00390625, -0.125, 0.5, 0.25], dtype=dtype, device=device)
    indices = torch.tensor([0, 0, 1, 1, 2], dtype=torch.int32, device=device)
    indptr = torch.tensor([0, 3, 3, 5], dtype=torch.int32, device=device)
    x = torch.full((4,), 1.0078125, dtype=dtype, device=device)
    expected = torch.tensor([0.87890625, 0, 0.75], dtype=torch.float64) * float(x[0].cpu())
    out = torch.full((6,), float("nan"), dtype=output_dtype, device=device)[::2]
    cfg = dict(plan_mode=plan_mode, block_nnz=2, reduce_block_size=4, workspace_bytes=256)
    try:
        prepared = spmv_mod.prepare_spmv_csr(values, indices, indptr, (3, 4),
                                            alg="csr_nnz_tile_reduce", config=cfg)
        result = spmv_mod.flagsparse_spmv_csr_run(
            prepared, x, out=out, out_dtype=output_dtype,
            return_time=return_time, return_meta=return_meta, timing=timing,
        )
        if return_meta:
            if return_time:
                actual, elapsed, meta = result
                assert elapsed == meta["ms"]
            else:
                actual, meta = result
            assert meta["plan_mode"] == plan_mode
            assert meta["ms"] == meta["process_cpu_ms"] + meta["gpu_ms"]
            assert meta["plan_builds"] == 1
            assert meta["workspace_peak_bytes"] <= cfg["workspace_bytes"]
            assert ("process_gpu_ms" in meta) == timing
            assert ("compute_ms" in meta) == timing
            expected_key = "boundary_slot_capacity" if plan_mode == "fixed" else "boundary_record_count"
            other_key = "boundary_record_count" if plan_mode == "fixed" else "boundary_slot_capacity"
            assert meta[expected_key] >= 0
            assert other_key not in meta
        elif return_time:
            actual, elapsed = result
            assert elapsed >= 0
        else:
            actual = result
        assert actual is out
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(actual.cpu(), expected.to(output_dtype), rtol=rtol, atol=atol)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


_MIGRATED_ROUTES = (('row_subgroup_stream', 'non'), ('row_subgroup_stream', 'trans'), ('row_subgroup_stream', 'conj'))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", _MIGRATED_ROUTES, ids=[f"{a}-{o}" for a, o in _MIGRATED_ROUTES])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.complex64, torch.complex128], ids=["float16", "float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])

def test_spmv_csr_migrated_routes(alg, op, dtype, index_dtype):
    import importlib
    from tests.pytest.conftest import QUICK_MODE

    module = importlib.import_module("flagsparse.sparse_operations.spmv_csr")
    device = accelerator_device()
    # Repeated coordinates, unsorted inner indices, an empty row/column and tile tails.
    rows = torch.tensor([0, 4, 0, 6, 4, 1, 6, 0, 4], dtype=torch.int64)
    cols = torch.tensor([2, 0, 2, 3, 1, 4, 0, 1, 1], dtype=torch.int64)
    real = torch.tensor([1, -2, 3, 0, -1, 2, 1, -3, 4], dtype=torch.float64) / 8
    values = (torch.complex(real, real.flip(0)) if dtype.is_complex else real).to(dtype)
    shape = (9, 7)
    reference_dtype = torch.complex128 if dtype.is_complex else torch.float64
    dense = torch.zeros(shape, dtype=reference_dtype)
    dense.index_put_((rows, cols), values.to(reference_dtype), accumulate=True)
    order = torch.argsort(rows, stable=True)
    values = values[order]
    first = cols[order].to(device=device, dtype=index_dtype)
    counts = torch.bincount(rows, minlength=shape[0])
    ptr_dtype = torch.int64 if index_dtype == torch.int32 else torch.int32
    second = torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0))).to(device=device, dtype=ptr_dtype)
    data = values.to(device)
    input_rows = shape[1] if op == "non" else shape[0]
    operand = (torch.arange(input_rows, dtype=torch.float64) % 7 - 3) / 8
    if dtype.is_complex:
        operand = torch.complex(operand, operand.flip(0) / 2)
    operand = operand.to(dtype)
    expected_matrix = dense if op == "non" else dense.T.conj() if op == "conj" else dense.T
    expected = (expected_matrix @ operand.to(reference_dtype)).to(dtype)
    operand = operand.to(device)

    try:
        prepared = module.prepare_spmv_csr(data, first, second, shape, op=op, alg=alg)
        out = torch.full(expected.shape, float("nan"), dtype=dtype, device=device)
        result = module.flagsparse_spmv_csr_run(prepared, operand, out=out)
        direct = module.flagsparse_spmv_csr(data=data, indices=first, indptr=second, x=operand, shape=shape, op=op, alg=alg)
    except NotImplementedError as exc:
        pytest.skip(f"backend capability unavailable: {exc}")
    assert result is out
    rtol, atol = close_tolerances(dtype)
    torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(direct.cpu(), expected, rtol=rtol, atol=atol)
    with pytest.raises(ValueError, match="op"):
        module.flagsparse_spmv_csr_run(prepared, operand, op="trans" if op == "non" else "non")


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", _MIGRATED_ROUTES)
@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 5), (3, 5)])
def test_spmv_csr_migrated_empty(alg, op, shape):
    import importlib

    module = importlib.import_module("flagsparse.sparse_operations.spmv_csr")
    device = accelerator_device()
    data = torch.empty(0, dtype=torch.float32, device=device)
    first = torch.empty(0, dtype=torch.int64, device=device)
    second = torch.zeros(shape[0] + 1, dtype=torch.int32, device=device)
    input_rows, output_rows = shape[1], shape[0]
    if op != "non":
        input_rows, output_rows = output_rows, input_rows
    operand = torch.ones((input_rows,), device=device)
    out = torch.full((output_rows,), float("nan"), device=device)
    try:
        prepared = module.prepare_spmv_csr(data, first, second, shape, op=op, alg=alg)
        result = module.flagsparse_spmv_csr_run(prepared, operand, out=out)
    except NotImplementedError as exc:
        pytest.skip(str(exc))
    assert result is out
    assert torch.equal(result.cpu(), torch.zeros_like(result.cpu()))


from tests.pytest.conftest import QUICK_MODE as _MIXED_QUICK_MODE


@pytest.mark.parametrize("index_pair", [(torch.int32, torch.int64)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64),
    (torch.int64, torch.int32), (torch.int64, torch.int64),
], ids=lambda pair: "/".join(str(dtype).removeprefix("torch.") for dtype in pair))
@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,config", [(name, None) for name in [
    "csr_rowgroup_stream_reduce",
    "row_tile", "row_vector", "row_subgroup_stream", "csr_subgroup_pair_mixed",
    "csr_nnz_tile_reduce",
    "row_split_reduce", "row_adaptive_split",
    "legacy_rowpar", "legacy_segbin", "legacy_bucket_vector",
]] + [
    pytest.param("csr_nnz_tile_reduce", {"plan_mode": "fixed"}, id="nnz-fixed"),
    pytest.param("row_subgroup_stream", {"row_subgroup_stream": {"row_tiles_per_program": 1, "lanes_per_row": 2}}, id="subgroup-small"),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("wide", [False, True], ids=["same_out", "f32_out"])
def test_spmv_csr_registered_wide_output(alg, config, dtype, op, wide, index_pair):
    """Wide output must retain bits that a half-output intermediate would lose."""
    spec = spmv_mod.get_spmv_csr_algorithm_spec(alg)
    if str(index_pair[0]).removeprefix("torch.") not in spec["index_dtypes"]:
        pytest.skip("algorithm does not support this column index dtype")
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    try:
        output_dtype = torch.float32 if wide else dtype
        device = accelerator_device()
        # Duplicate entries also exercise accumulation without coalescing.
        ptr = torch.tensor([0, 3, 3, 5], dtype=index_pair[1], device=device)
        cols = torch.tensor([0, 0, 1, 1, 2], dtype=index_pair[0], device=device)
        values_cpu = torch.tensor([1, 0.00390625, -0.125, 0.5, 0.25], dtype=dtype)
        values = values_cpu.to(device)
        matrix = torch.zeros((3, 4), dtype=torch.float64)
        matrix.index_put_(
            (torch.tensor([0, 0, 0, 2, 2]), cols.cpu().long()),
            values_cpu.double(), accumulate=True,
        )
        inner = 4 if op == "non" else 3
        x = torch.ones(inner, dtype=dtype, device=device) * 1.0078125
        expected = ((matrix if op == "non" else matrix.T) @ x.cpu().double()).to(output_dtype)
        from flagsparse.sparse_operations._common import _backend_name
        if alg not in spmv_mod.list_spmv_csr_algorithms(
            op=op, dtype=dtype, rhs_dtype=dtype, out_dtype=output_dtype, backend=_backend_name()
        ):
            pytest.skip("algorithm does not declare this type/op/backend combination")
        prepared = spmv_mod.prepare_spmv_csr(values, cols, ptr, (3, 4), op=op, alg=alg, config=config)
        out = torch.full(expected.shape, float("nan"), dtype=output_dtype, device=device)
        result = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, out_dtype=output_dtype)
        assert result is out
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
        direct = flagsparse_spmv_csr(
            values, cols, ptr, x, (3, 4), alg=alg, config=config, op=op, out_dtype=output_dtype
        )
        torch.testing.assert_close(direct, result, rtol=rtol, atol=atol)
        with pytest.raises(ValueError, match="conflicts"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, out_dtype=dtype if wide else torch.float32)
        with pytest.raises(ValueError, match="overlap"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=values)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("config", [None, {'csr_subgroup_pair_mixed': {'prefetch_chunks': 1, 'lanes_per_row': 2, 'row_tiles_per_program': 1}}], ids=lambda c: "default" if c is None else str(c))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("wide", [False, True], ids=["same_out", "f32_out"])
@pytest.mark.parametrize("case", ["empty", "tails", "unordered", "zero_axis"])
def test_spmv_csr_independent_mixed_boundaries(config, dtype, wide, case):
    from importlib import import_module
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    module = import_module("flagsparse.sparse_operations.spmv_csr")
    device = accelerator_device()
    lengths = [0] * 13 if case == "empty" else [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129, 257]
    if case == "zero_axis":
        lengths = []
    axis = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths, dtype=torch.int64))
    other = (torch.arange(axis.numel()) * 7) % 19
    vals = ((torch.arange(axis.numel()) % 7 - 3).float() / 16).to(dtype)
    rows, cols = (axis, other)
    shape = (len(lengths), 19)
    if case == "unordered":
        # Reverse within each compressed object; COO additionally disperses owners.
        order = torch.arange(axis.numel() - 1, -1, -1)
        order = order[torch.argsort(axis[order], stable=True)]
        rows, cols, vals = rows[order], cols[order], vals[order]
    matrix = torch.zeros(shape, dtype=torch.float64)
    matrix.index_put_((rows.long(), cols.long()), vals.double(), accumulate=True)
    values = vals.to(device)
    first = cols.to(device=device, dtype=torch.int32)
    second = torch.tensor([0] + torch.tensor(lengths, dtype=torch.int64).cumsum(0).tolist(), dtype=torch.int64, device=device)
    op = "non"
    effective = matrix.T if op == "trans" else matrix
    output_dtype = torch.float32 if wide else dtype
    rhs = ((torch.arange(effective.shape[1]) % 5 - 2).float() / 8).to(dtype)
    operand = torch.empty(rhs.numel() * 2, dtype=dtype, device=device)[::2]
    operand.copy_(rhs.to(device))
    expected = (effective @ rhs.double()).to(output_dtype)
    backing = torch.full((*expected.shape[:-1], expected.shape[-1] * 2), float("nan"), dtype=output_dtype, device=device)
    out = backing[..., ::2]
    originals = [v.clone() for v in (values, first, second, operand)]
    try:
        prepared = module.prepare_spmv_csr(values, first, second, shape, op=op, alg="csr_subgroup_pair_mixed", config=config)
        result, meta = module.flagsparse_spmv_csr_run(prepared, operand, out=out, out_dtype=output_dtype, return_meta=True)
        assert result is out
        if config is None and case == "tails":
            measured, elapsed, diagnostic = module.flagsparse_spmv_csr_run(
                prepared, operand, out=out, out_dtype=output_dtype,
                return_meta=True, return_time=True, timing=True)
            assert measured is out
            assert elapsed == pytest.approx(diagnostic["gpu_ms"] + diagnostic.get("process_cpu_ms", 0.0))
            assert diagnostic["compute_ms"] >= 0
            assert diagnostic["process_gpu_ms"] >= 0
            with pytest.raises(ValueError, match="op|prepared"):
                module.flagsparse_spmv_csr_run(prepared, operand, op="non" if op == "trans" else "trans")
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
        for actual, original in zip((values, first, second, operand), originals):
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
        assert meta.get("alg_resolved", meta.get("algorithm")) == "csr_subgroup_pair_mixed"
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("case", ["empty", "boundaries"])
@pytest.mark.parametrize("index_pair", [(torch.int32, torch.int64)] if _MIXED_QUICK_MODE else list(itertools.product((torch.int32, torch.int64), repeat=2)))
def test_csr_rowgroup_stream_contract(dtype, op, case, monkeypatch, record_property, index_pair):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    def forbidden(*args, **kwargs):
        raise AssertionError("rowgroup must not construct a runtime partition plan")
    monkeypatch.setattr(kernels, "build_plan", forbidden)
    device = accelerator_device()
    lengths = torch.tensor([0] * 19 if case == "empty" else
                           [0, 1, 63, 64, 65, 0, 129, 3, 0, 0, 513, 2, 1, 0, 7, 0, 9, 1, 0])
    ptr = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    ids = torch.arange(int(ptr[-1]))
    cols = (ids * 13 % 23).to(torch.int32)
    raw = (ids % 7 - 3).double() / 32
    if dtype.is_complex:
        raw = raw + 1j * (ids % 5 - 2).double() / 16
    values = raw.to(dtype)
    golden_dtype = torch.complex128 if dtype.is_complex else torch.float64
    matrix = torch.zeros((19, 23), dtype=golden_dtype)
    matrix.index_put_((torch.repeat_interleave(torch.arange(19), lengths), cols.long()),
                      values.to(golden_dtype), accumulate=True)
    effective = matrix if op == "non" else matrix.T if op == "trans" else matrix.mH
    x_cpu = (torch.arange(effective.shape[1]).double() % 5 - 2) / 8
    if dtype.is_complex:
        x_cpu = x_cpu + 0.125j
    x_cpu = x_cpu.to(dtype)
    a, idx, p = values.to(device), cols.to(device=device, dtype=index_pair[0]), ptr.to(device=device, dtype=index_pair[1])
    x_storage = torch.zeros(x_cpu.numel() * 2, dtype=dtype, device=device)
    x = x_storage[::2]
    x.copy_(x_cpu)
    before = a.clone()
    record_property("algorithm", "csr_rowgroup_stream_reduce")
    record_property("a_dtype", str(dtype))
    record_property("rhs_dtype", str(dtype))
    record_property("output_dtypes", [str(dtype), "torch.float32"] if dtype in (torch.float16, torch.bfloat16) else [str(dtype)])
    record_property("compute_dtype", "float64" if dtype in (torch.float32, torch.float64, torch.complex128) else "float32")
    record_property("opA", op)
    try:
        prepared = spmv_mod.prepare_spmv_csr(a, idx, p, (19, 23), op=op,
            alg="csr_rowgroup_stream_reduce", config={"rows_per_program": 8, "block_nnz": 64})
        output_types = [dtype, torch.float32] if dtype in (torch.float16, torch.bfloat16) else [dtype]
        for output_dtype in output_types:
            out = torch.full((effective.shape[0] * 2,), float("nan"), dtype=output_dtype, device=device)[::2]
            y, ms, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out,
                out_dtype=output_dtype, return_time=True, return_meta=True, timing=True)
            assert y is out
            assert meta["workspace_peak_bytes"] == 0
            assert meta["process_cpu_ms"] == 0
            assert ms == meta["gpu_ms"] + meta["process_cpu_ms"]
            expected = (effective @ x_cpu.to(golden_dtype)).to(output_dtype)
            rtol, atol = close_tolerances(output_dtype)
            torch.testing.assert_close(y.cpu(), expected, rtol=rtol, atol=atol)
        torch.testing.assert_close(a, before, rtol=0, atol=0)
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, op="trans" if op == "non" else "non")
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", TARGETED_ROUTES)
@pytest.mark.parametrize("dtype,wide", [(dt, False) for dt in (
    torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128)]
    + [(torch.float16, True), (torch.bfloat16, True)])
@pytest.mark.parametrize("case", ["empty", "refill_tail", "hotspot"])
@pytest.mark.parametrize("index_pair", [(torch.int32, torch.int64)] if _MIXED_QUICK_MODE else
                         list(itertools.product((torch.int32, torch.int64), repeat=2)))
@pytest.mark.parametrize("stride", [1, 2])
def test_spmv_csr_targeted_contract(alg, op, dtype, wide, case, index_pair, stride, monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    def forbidden(*args, **kwargs):
        raise AssertionError("targeted algorithms must not build a segment plan")
    monkeypatch.setattr(kernels, "build_plan", forbidden)
    if alg == "csr_transpose_sharded_atomic":
        monkeypatch.setattr(spmv_mod, "_transpose_csr_for_spmv", forbidden)
    lengths = ([0] * 19 if case == "empty" else
               ([1, 1, 1, 64, 64, 1, 1, 1, 0] * 3 + [513, 0, 2]))
    data, col, ptr, _, shape = _native_case(lengths, dtype, *index_pair, n=23)
    ids = torch.arange(data.numel(), device=data.device)
    data.copy_(((ids % 7 - 3).float() / 32).to(dtype))
    if dtype.is_complex:
        data.add_(1j * ((ids % 5 - 2).float() / 16))
    if case == "hotspot":
        col.zero_()
    x_cpu = ((torch.arange(shape[1] if op == "non" else shape[0]) % 5 - 2).double() / 8).to(dtype)
    if dtype.is_complex:
        x_cpu += 0.125j
    x = torch.zeros(stride * x_cpu.numel(), dtype=dtype, device=data.device)[::stride]
    x.copy_(x_cpu)
    output_dtype = torch.float32 if wide else dtype
    output_size = shape[0] if op == "non" else shape[1]
    saved = [t.clone() for t in (data, col, ptr, x)]
    configs = ([{"rows_per_program": 4, "lanes_per_row": 8, "window_rows": w} for w in (4, 16, 128)]
               if alg == "csr_row_refill_reduce" else [{"output_shards": h} for h in (1, 2, 4, 8)])
    # CPU reference retains FP64/complex128 until the requested final output.
    cpu_a, cpu_col, cpu_ptr = data.cpu(), col.cpu().long(), ptr.cpu().long()
    ref_type = torch.complex128 if dtype.is_complex else torch.float64
    mat = torch.zeros(shape, dtype=ref_type)
    owners = torch.repeat_interleave(torch.arange(shape[0]), cpu_ptr[1:] - cpu_ptr[:-1])
    mat.index_put_((owners, cpu_col), cpu_a.to(ref_type), accumulate=True)
    effective = mat if op == "non" else mat.T if op == "trans" else mat.mH
    expected = (effective @ x_cpu.to(ref_type)).to(output_dtype)
    record_property("algorithm", alg)
    record_property("type_combo", f"{dtype}:{dtype}:{output_dtype}")
    record_property("compute_dtype", "float64" if dtype in (torch.float32, torch.float64, torch.complex128) else "float32")
    record_property("opA", op)
    for config in configs:
        try:
            prepared = spmv_mod.prepare_spmv_csr(data, col, ptr, shape, alg=alg, op=op, config=config)
        except BackendCapabilityUnavailable as exc:
            pytest.skip(str(exc))
        out = torch.full((stride * output_size,), float("nan"), dtype=output_dtype, device=data.device)[::stride]
        actual, ms, meta = spmv_mod.flagsparse_spmv_csr_run(
            prepared, x, out=out, out_dtype=output_dtype, return_time=True, return_meta=True, timing=True)
        assert actual is out and meta["alg_resolved"] == alg
        if alg == "csr_transpose_sharded_atomic":
            assert all(meta[key] >= 0 for key in ("init_ms", "scatter_ms", "reduce_ms"))
            assert ms == meta["gpu_ms"] + meta["process_cpu_ms"]
        assert ms == meta["gpu_ms"] + meta["process_cpu_ms"]
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        high = spmv_mod.flagsparse_spmv_csr(data, col, ptr, x, shape, alg=alg, op=op,
                                           config=config, out_dtype=output_dtype)
        torch.testing.assert_close(high.cpu(), expected, rtol=rtol, atol=atol)
        if alg == "csr_transpose_sharded_atomic":
            assert meta["transpose_strategy"] == "native_csr_sharded_scatter"
            assert meta["process_gpu_ms"] == 0
        else:
            assert meta["workspace_peak_bytes"] == 0
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, op="non" if op != "non" else "trans")
        with pytest.raises(ValueError, match="overlap"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=x)
        with pytest.raises((ValueError, TypeError)):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out,
                out_dtype=torch.float64 if output_dtype != torch.float64 else torch.float32)
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, alg="row_vector")
    for tensor, before in zip((data, col, ptr, x), saved):
        torch.testing.assert_close(tensor, before, rtol=0, atol=0)


@pytest.mark.spmv_csr
def test_spmv_sharded_workspace_and_fallback(monkeypatch):
    from flagsparse.sparse_operations import _spmv_csr_transpose as transpose
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    data, col, ptr, _, shape = _native_case([0, 3, 5], torch.float16, torch.int64, torch.int64, n=7)
    x = torch.ones(shape[0], dtype=data.dtype, device=data.device)
    try:
        prepared = spmv_mod.prepare_spmv_csr(data, col, ptr, shape, op="trans",
            alg="csr_transpose_sharded_atomic", config={"output_shards": 2})
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    original = transpose.compute_sharded
    def inject(route, vector, out=None):
        if route.kernel_indices.dtype == torch.int64:
            raise RuntimeError("unsupported int64 kernel indices")
        assert route.config == prepared.config and route.op == prepared.op
        return original(route, vector, out)
    monkeypatch.setattr(transpose, "compute_sharded", inject)
    out = torch.empty(shape[1], dtype=torch.float32, device=data.device)
    actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True)
    assert actual is out and meta["index_fallback_applied"]
    assert meta["compute_dtype"] == "float32" and meta["output_dtype"] == "float32"
    prepared.index_fallback_policy = "strict"
    with pytest.raises(RuntimeError, match="unsupported int64"):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)
    monkeypatch.setattr(transpose, "compute_sharded", original)
    small = spmv_mod.prepare_spmv_csr(data, col, ptr, shape, op="trans",
        alg="csr_transpose_sharded_atomic", config={"workspace_limit_bytes": 1})
    with pytest.raises(MemoryError, match="workspace"):
        spmv_mod.flagsparse_spmv_csr_run(small, x)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", ["csr_row_refill_reduce", "csr_transpose_sharded_atomic",
                                  "csr_row_scalar_strip", "csr_row_static_tile", "csr_row_scalar_bound", "csr_row_scalar_tail_reduce", "csr_longrow_queue_atomic",
                                  "csr_nnz_local_reduce_atomic", "csr_longrow_grid_atomic", "csr_short_rowqueue_vector",
                                  "csr_short_rowqueue_strided_vector", "csr_longrow_cooperative_reduce", "csr_three_tier_queue_reduce", "csr_three_tier_bounded_reduce", "csr_three_tier_ticket_reduce", "csr_three_tier_fused_static_reduce"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_spmv_targeted_wide_output_not_roundtrip(alg, dtype):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    device = accelerator_device()
    delta = 2 ** (-11 if dtype == torch.float16 else -9)
    a = torch.tensor([1.0, delta], dtype=dtype, device=device)
    if alg == "csr_row_scalar_tail_reduce":
        # Place both terms in the parallel tail, beyond the default scalar prefix.
        a = torch.cat((torch.zeros(8, dtype=dtype, device=device), a))
    if alg in ("csr_nnz_local_reduce_atomic", "csr_longrow_grid_atomic", *spmv_mod._csr_config.ROWQUEUE_ALGORITHMS, *spmv_mod._csr_config.COOPERATIVE_ALGORITHMS):
        # Force the two nonzero contributions into distinct tile/segment jobs.
        a = torch.cat((a[:1], torch.zeros(2047, dtype=dtype, device=device), a[1:]))
    if alg != "csr_transpose_sharded_atomic":
        shape, op, offsets, columns = (1, 2), "non", [0, a.numel()], [0] * (a.numel() - 1) + [1]
    else:
        shape, op, offsets, columns = (2, 1), "trans", [0, 1, 2], [0, 0]
    ptr = torch.tensor(offsets, dtype=torch.int64, device=device)
    col = torch.tensor(columns, dtype=torch.int32, device=device)
    x = torch.ones(2, dtype=dtype, device=device)
    try:
        prepared = spmv_mod.prepare_spmv_csr(a, col, ptr, shape, alg=alg, op=op)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    y = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=torch.float32)
    expected = torch.tensor([1 + delta], dtype=torch.float32, device=device)
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    assert not torch.equal(y, y.to(dtype).float())


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,config", [
    ("csr_row_scalar_tail_reduce", None),
    ("csr_row_scalar_tail_reduce", {"scalar_steps": 0, "block_nnz": 8, "rows_per_program": 32}),
    ("csr_row_scalar_tail_reduce", {"scalar_steps": 4, "block_nnz": 16}),
    ("csr_row_scalar_tail_reduce", {"scalar_steps": 32, "block_nnz": 64, "rows_per_program": 128}),
    ("csr_row_scalar_bound", None), ("csr_row_scalar_bound", {"rows_per_program": 32}),
    ("csr_row_scalar_strip", None), ("csr_row_scalar_strip", {"rows_per_program": 32}),
    ("csr_row_static_tile", None),
    ("csr_row_static_tile", {"rows_per_program": 4, "block_nnz": 8}),
])
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.float16, torch.float16), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32), (torch.float64, torch.float64),
    (torch.complex64, torch.complex64), (torch.complex128, torch.complex128),
], ids=lambda dtype: str(dtype).removeprefix("torch."))
@pytest.mark.parametrize("index_pair", [(torch.int64, torch.int32)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64),
    (torch.int64, torch.int32), (torch.int64, torch.int64),
])
def test_spmv_csr_short_rows_native(alg, config, dtype, output_dtype, index_pair, monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           output_dtype=str(output_dtype), opA="non", opB="non",
                           config=config, input_seed=71,
                           compute_dtype="float64" if dtype in (torch.float32, torch.float64, torch.complex128) else "float32").items():
        record_property(key, value)

    def forbidden(*args, **kwargs):
        raise AssertionError("short rows must not build a runtime plan")

    monkeypatch.setattr(kernels, "build_plan", forbidden)
    # Empty groups, a full fast group, both K boundaries, a long-row group and R tail.
    lengths = [0] * 128 + [1, 2, 3, 4, 5, 7] * 2 + [8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 0, 2, 1]
    if not _MIXED_QUICK_MODE:
        lengths += [8193, 0, 1, 0, 1025]
    data, col, ptr, x, shape = _native_case(lengths, dtype, *index_pair, n=19)
    x_storage = torch.empty(38, dtype=dtype, device=x.device)
    x_storage[::2] = x
    x = x_storage[::2]
    originals = [t.clone() for t in (data, col, ptr, x)]
    backing = torch.full((shape[0] * 2,), float("nan"), dtype=output_dtype, device=x.device)
    out = backing[::2]
    try:
        prepared = _new_prepared(data, col, ptr, shape, alg, config=config)
        result, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True, timing=True)
        direct = spmv_mod.flagsparse_spmv_csr(data, col, ptr, x, shape,
                                            alg=alg, config=config, out_dtype=output_dtype)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    # Golden from stored input values, before any low-precision output conversion.
    reference_type = torch.complex128 if dtype.is_complex else torch.float64
    expected = golden_csr(data.to(reference_type), col, ptr, x.to(reference_type), shape).to(output_dtype)
    rtol, atol = close_tolerances(output_dtype)
    actual_cpu = result.cpu()
    try:
        torch.testing.assert_close(actual_cpu, expected, rtol=rtol, atol=atol)
    except AssertionError:
        _record_short_row_numerics(data, col, ptr, x, actual_cpu, expected, rtol, atol, record_property)
        raise
    torch.testing.assert_close(direct, result, rtol=rtol, atol=atol)
    assert result is out and meta["alg_resolved"] == alg
    if alg == "csr_row_scalar_tail_reduce":
        assert meta["plan_strategy"] == "none" and meta["workspace_peak_bytes"] == 0
        assert meta["scalar_steps"] == prepared.config["scalar_steps"]
    assert meta["process_cpu_ms"] == 0 and meta["process_gpu_ms"] == 0
    assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
    assert torch.isnan(backing[1::2]).all()
    for tensor, original in zip((data, col, ptr, x), originals):
        torch.testing.assert_close(tensor, original, rtol=0, atol=0)
    with pytest.raises(ValueError, match="op"):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x, op="trans")
    with pytest.raises(ValueError, match="overlap"):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=data[:shape[0]])


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.float16, torch.float16), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
], ids=lambda d: str(d).removeprefix("torch."))
@pytest.mark.parametrize("threshold", [0, 8, 128, 256])
@pytest.mark.parametrize("alg", spmv_mod._csr_config.ROWQUEUE_ALGORITHMS)
def test_spmv_csr_short_rowqueue_thresholds(dtype, output_dtype, threshold, alg, record_property):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    lengths = [0, 1, 8, 9, 32, 33, 128, 129, 256, 257, 602, 713, 0]
    a, i, p, x, shape = _native_case(lengths, dtype, torch.int64, torch.int32, n=19)
    a.copy_(((torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16).to(dtype))
    x_storage = torch.ones(x.numel() * 3, dtype=dtype, device=x.device)
    x = x_storage[::3]
    out_storage = torch.full((shape[0] * 3,), float("nan"), dtype=output_dtype, device=x.device)
    out = out_storage[::3]
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           compute_dtype="float32", output_dtype=str(output_dtype), opA="non",
                           short_row_threshold=threshold).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg,
                                config=dict(short_row_threshold=threshold, block_nnz=64))
        for sign in (1, -1):
            x.fill_(sign)
            out.fill_(float("nan"))
            result, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True)
            expected = golden_csr(a.double(), i, p, x.double(), shape).to(output_dtype)
            rtol, atol = close_tolerances(output_dtype)
            torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
            assert result is out and meta["row_queue_capacity"] == min(shape[0], a.numel() // (threshold + 1))
            assert meta["x_stride"] == (3,) and meta["y_stride"] == (3,)
            assert meta["queue_count_readback"] is False
        assert torch.isnan(out_storage[1::3]).all() and torch.isnan(out_storage[2::3]).all()
        assert torch.equal(x_storage[1::3], torch.ones_like(x_storage[1::3]))
        assert torch.equal(x_storage[2::3], torch.ones_like(x_storage[2::3]))
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.float16, torch.float16), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32), (torch.float64, torch.float64),
    (torch.complex64, torch.complex64), (torch.complex128, torch.complex128),
], ids=lambda dtype: str(dtype).removeprefix("torch."))
@pytest.mark.parametrize("case", ["zero_rows", "empty", "ordinary", "mixed", "single_long", "queue_full", "medium_mix"])
@pytest.mark.parametrize("alg", ["csr_longrow_queue_atomic", "csr_longrow_grid_atomic", *spmv_mod._csr_config.ROWQUEUE_ALGORITHMS])
@pytest.mark.parametrize("index_pair", [(torch.int64, torch.int32)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64),
    (torch.int64, torch.int32), (torch.int64, torch.int64),
])
def test_spmv_csr_longrow_queue_native(dtype, output_dtype, case, index_pair, monkeypatch, alg, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    def forbidden(*args, **kwargs):
        raise AssertionError("long-row queue must not use a global row/split plan")
    monkeypatch.setattr(kernels, "build_plan", forbidden)
    lengths = {"zero_rows": [], "empty": [0] * 19, "ordinary": [0, 1, 31, 32, 0] * 5,
               "mixed": [0, 32, 33, 64, 1, 65, 257, 0, 31, 513, 7],
               "single_long": [4097 if _MIXED_QUICK_MODE else 65537],
               "queue_full": [33] * 129, "medium_mix": [0, 4, 128, 602, 713, 1024] * 23}[case]
    a, i, p, x, shape = _native_case(lengths, dtype, *index_pair, n=19)
    # Binary values keep the queue test focused on coverage, boundaries and races.
    values = (torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16
    if dtype.is_complex:
        values = torch.complex(values, values.flip(0) / 2)
    a.copy_(values.to(dtype))
    x.fill_(1)
    backing = torch.full((shape[0] * 2,), float("nan"), device=a.device, dtype=output_dtype)
    out = backing[::2]
    originals = [t.clone() for t in (a, i, p, x)]
    config = dict(long_row_threshold=32, segment_nnz=64, block_nnz=32, worker_programs=32)
    if alg == "csr_longrow_grid_atomic":
        config.pop("worker_programs")
    if alg in spmv_mod._csr_config.ROWQUEUE_ALGORITHMS:
        config = dict(short_row_threshold=32, rows_per_program=32, block_nnz=128)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           output_dtype=str(output_dtype), opA="non", opB="non",
                           compute_dtype="float64" if dtype in (torch.float32, torch.float64, torch.complex128) else "float32").items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=config)
        for sign in (1, -1):
            out.fill_(float("nan"))
            operand = x * sign
            result, meta = spmv_mod.flagsparse_spmv_csr_run(
                prepared, operand, out=out, return_meta=True, timing=True)
            ref_type = torch.complex128 if dtype.is_complex else torch.float64
            expected = golden_csr(a.to(ref_type), i, p, operand.to(ref_type), shape).to(output_dtype)
            rtol, atol = close_tolerances(output_dtype)
            torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
            assert result is out and meta["alg_resolved"] == alg
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert meta["queue_count_readback"] is False
            assert meta["fused_plan_compute_ms"] >= 0
            assert meta["workspace_peak_bytes"] <= prepared.config["workspace_limit_bytes"]
            assert all(meta[k] >= 0 for k in ("init_ms", "producer_ms", "consumer_ms", "finish_ms"))
            if alg in spmv_mod._csr_config.ROWQUEUE_ALGORITHMS:
                assert meta["row_queue_capacity"] == min(shape[0], a.numel() // 33)
                assert meta["floating_point_atomic"] is False and meta["numeric_workspace_bytes"] == 0
                assert meta["plan_strategy"] == "per_run_row_ids_only"
                assert meta["finish_ms"] == 0 and meta["output_conversion"] == "final_store"
            if alg == "csr_longrow_grid_atomic":
                assert meta["task_acquisition"] == "static_program_id"
                assert meta["grid_capacity"] == meta["job_capacity"]
                assert all(meta[k] >= 0 for k in ("init_ms", "producer_ms", "consumer_ms", "finish_ms"))
        direct = spmv_mod.flagsparse_spmv_csr(a, i, p, -x, shape,
                    alg=alg, config=config, out_dtype=output_dtype)
        torch.testing.assert_close(direct, out, rtol=rtol, atol=atol)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    assert torch.isnan(backing[1::2]).all()
    for value, original in zip((a, i, p, x), originals):
        torch.testing.assert_close(value, original, rtol=0, atol=0)
    with pytest.raises(ValueError, match="op"):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x, op="trans")
    small = _new_prepared(a, i, p, shape, alg,
                          config=dict(config, workspace_limit_bytes=1))
    with pytest.raises(ValueError, match="workspace"):
        spmv_mod.flagsparse_spmv_csr_run(small, x, out=out)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.float16, torch.float16), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32), (torch.float64, torch.float64),
    (torch.complex64, torch.complex64), (torch.complex128, torch.complex128),
], ids=lambda d: str(d).removeprefix("torch."))
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("config", [None,
    dict(block_nnz=128, owner_search="full", single_row_fastpath=False, atomic_mode="all"),
    dict(block_nnz=512, owner_search="bounded", single_row_fastpath=False),
    dict(block_nnz=1024, atomic_mode="all"),
    dict(block_nnz=128, owner_search="full", single_row_fastpath=True),
], ids=["default", "full-scan-all", "bounded-scan", "fast-all", "full-fast-boundary"])
@pytest.mark.parametrize("index_pair", [(torch.int64, torch.int32)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64),
    (torch.int64, torch.int32), (torch.int64, torch.int64),
])
def test_spmv_csr_nnz_local_native(dtype, output_dtype, op, config, index_pair, monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    alg = "csr_nnz_local_reduce_atomic"
    def forbidden(*args, **kwargs):
        raise AssertionError("NNZ local reduction must not build a split/bucket plan")
    monkeypatch.setattr(kernels, "build_plan", forbidden)
    lengths = [0, 0, 128, 0, 127, 1, 129, 256, 257, 0, 1, 4097, 0, 0]
    if not _MIXED_QUICK_MODE:
        lengths += [65537] + [0] * 129 + [1, 1023, 1024, 1025]
    a, i, p, _, shape = _native_case(lengths, dtype, *index_pair, n=19)
    # Exact binary fractions isolate partition/atomic coverage from random cancellation.
    values = (torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16
    if dtype.is_complex:
        values = torch.complex(values, values.flip(0) / 2)
    a.copy_(values.to(dtype))
    inner, outer = (shape[1], shape[0]) if op == "non" else (shape[0], shape[1])
    x_store = torch.empty(inner * 2, dtype=dtype, device=a.device)
    x = x_store[::2]
    x.copy_(((torch.arange(inner, device=a.device) % 5 - 2).float() / 8).to(dtype))
    if dtype.is_complex:
        x.add_(0.25j)
    saved = [t.clone() for t in (a, i, p, x)]
    backing = torch.full((outer * 2,), float("nan"), dtype=output_dtype, device=a.device)
    out = backing[::2]
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           output_dtype=str(output_dtype), opA=op, opB="non",
                           compute_dtype="float64" if dtype in (torch.float32, torch.float64, torch.complex128) else "float32").items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, op=op, config=config)
        for sign in (1, -1):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x * sign, out=out, return_meta=True, timing=True)
            ref_type = torch.complex128 if dtype.is_complex else torch.float64
            expected = golden_csr(a.to(ref_type), i, p, (x * sign).to(ref_type), shape, op).to(output_dtype)
            rtol, atol = close_tolerances(output_dtype)
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
            assert actual is out and meta["alg_resolved"] == alg
            assert meta["plan_strategy"] == "none" and meta["descriptor_peak_bytes"] == 0
            assert meta["ms"] == meta["process_cpu_ms"] + meta["gpu_ms"]
            assert meta["process_cpu_ms"] == 0
        direct = spmv_mod.flagsparse_spmv_csr(a, i, p, -x, shape, op=op, alg=alg, config=config, out_dtype=output_dtype)
        torch.testing.assert_close(direct, out, rtol=rtol, atol=atol)
        with pytest.raises(ValueError, match="op"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, op="trans" if op == "non" else "non")
        with pytest.raises(ValueError, match="overlap"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=a[:outer])
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    assert torch.isnan(backing[1::2]).all()
    for value, original in zip((a, i, p, x), saved):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.bfloat16, torch.float32), (torch.complex128, torch.complex128),
], ids=["bf16-wide", "complex128"])
@pytest.mark.parametrize("owner_search", ["bounded", "full"])
@pytest.mark.parametrize("atomic_mode", ["boundary", "all"])
def test_spmv_csr_nnz_local_branch_regression(dtype, output_dtype, owner_search, atomic_mode, record_property):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    # T=128: full single-owner tile; mixed 1+127 tile; one row spanning three
    # tiles; padded final single-owner tile. Empty rows exercise upper_bound.
    lengths = [0, 128, 0, 1, 127, 0, 384, 0, 17, 0]
    a, i, p, x, shape = _native_case(lengths, dtype, torch.int64, torch.int32, n=19)
    values = (torch.arange(a.numel(), device=a.device) % 5 + 1).float() / 16
    a.copy_((torch.complex(values, values / 2) if dtype.is_complex else values).to(dtype))
    x.fill_(0.5 + 0.25j if dtype.is_complex else 0.5)
    alg = "csr_nnz_local_reduce_atomic"
    config = dict(block_nnz=128, single_row_fastpath=True,
                  owner_search=owner_search, atomic_mode=atomic_mode)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           output_dtype=str(output_dtype), opA="non", opB="non",
                           compute_dtype="float64" if dtype == torch.complex128 else "float32",
                           config=config, implementation_version=2).items():
        record_property(key, value)
    backing = torch.full((2 * shape[0],), float("nan"), dtype=output_dtype, device=a.device)
    out = backing[::2]
    ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
    expected = golden_csr(a.to(ref_dtype), i, p, x.to(ref_dtype), shape).to(output_dtype)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=config)
        for sign in (1, -1):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x * sign, out=out, return_meta=True)
            rtol, atol = close_tolerances(output_dtype)
            torch.testing.assert_close(actual.cpu(), expected * sign, rtol=rtol, atol=atol)
            assert actual is out and meta["alg_resolved"] == alg
            assert meta["implementation_version"] == 2
            assert meta["config"]["single_row_fastpath"] is True
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    assert torch.isnan(backing[1::2]).all()


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.float16, torch.float16), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32), (torch.float64, torch.float64),
    (torch.complex64, torch.complex64), (torch.complex128, torch.complex128),
], ids=lambda d: str(d).removeprefix("torch."))
@pytest.mark.parametrize("grid_blocks", [1, 8, 256] if _MIXED_QUICK_MODE else [1, 8, 256, 1024])
@pytest.mark.parametrize("case", ["zero", "one", "before", "exact", "after", "rounds"])
def test_spmv_csr_rowqueue_strided_grid_boundaries(dtype, output_dtype, grid_blocks, case,
                                                monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    alg = "csr_short_rowqueue_strided_vector"
    queued = {"zero": 0, "one": 1, "before": grid_blocks - 1, "exact": grid_blocks,
              "after": grid_blocks + 1, "rounds": 2 * grid_blocks + 3}[case]
    # Even zero queued rows have positive capacity greater than the grid limit.
    # Varied row lengths/signs expose accumulator leakage across consumer rounds.
    lengths = [0, 1, 7, 32] * (grid_blocks + 2)
    lengths += [33 + 64 * (j % 3) for j in range(queued)]
    a, i, p, x, shape = _native_case(lengths, dtype, torch.int64, torch.int32, n=19)
    values = (torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16
    a.copy_((torch.complex(values, values / 2) if dtype.is_complex else values).to(dtype))
    x_storage = torch.ones(x.numel() * 3, dtype=dtype, device=x.device)
    vector = x_storage[::3]
    vector.fill_(0.5 + 0.25j if dtype.is_complex else 0.5)
    originals = [v.clone() for v in (a, i, p)]
    backing = torch.full((shape[0] * 3,), float("nan"), dtype=output_dtype, device=a.device)
    out = backing[::3]
    config = dict(grid_blocks=grid_blocks, short_row_threshold=32, block_nnz=64)
    captures = []
    consumer = kernels.short_rowqueue_strided_vector_kernel
    class CaptureLaunch:
        def __getitem__(self, grid):
            launch = consumer[grid]
            def call(*args, **kwargs):
                captures.append((grid, args[5], args[6]))
                return launch(*args, **kwargs)
            return call
    monkeypatch.setattr(kernels, "short_rowqueue_strided_vector_kernel", CaptureLaunch())
    def forbidden(*args, **kwargs):
        raise AssertionError("bounded row queue must not enter split/global-plan paths")
    monkeypatch.setattr(kernels, "build_plan", forbidden)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           compute_dtype="float64" if dtype in (torch.float32, torch.float64, torch.complex128) else "float32",
                           opA="non", config=config, expected_queued_rows=queued).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=config)
        for diagnostic in (False, True):
            launches_before = len(captures)
            out.fill_(float("nan"))
            vector.neg_()
            operand_before = vector.clone()
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=out,
                                                          timing=diagnostic, return_meta=True)
            ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
            expected = golden_csr(a.to(ref_dtype), i, p, vector.to(ref_dtype), shape).to(output_dtype)
            rtol, atol = close_tolerances(output_dtype)
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
            assert actual is out and meta["alg_resolved"] == alg
            assert len(captures) - launches_before == 1 + int(diagnostic)
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert meta["consumer_grid_blocks"] == min(meta["row_queue_capacity"], grid_blocks)
            assert meta["consumer_grid_blocks"] == grid_blocks
            assert meta["consumer_grid_limit"] == grid_blocks
            assert meta["consumer_rounds_capacity"] == (meta["row_queue_capacity"] + grid_blocks - 1) // grid_blocks
            assert meta["task_acquisition"] == "static_grid_stride"
            assert meta["queue_count_readback"] is False and meta["floating_point_atomic"] is False
            assert meta["numeric_workspace_bytes"] == 0
            assert meta["x_stride"] == (3,) and meta["y_stride"] == (3,)
            torch.testing.assert_close(vector, operand_before, rtol=0, atol=0)
            # Test-only readback, after run; never part of the runtime or benchmark.
            grid, count, row_ids = captures[-1]
            assert grid == (grid_blocks,) and int(count.item()) == queued
            actual_ids = row_ids[:queued].cpu().sort().values
            expected_ids = torch.tensor([r for r, length in enumerate(lengths) if length > 32], dtype=torch.int64)
            torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)
        assert len(captures) == 3  # One full run, then full run + separate diagnostic.
        assert len({id(v[1]) for v in captures}) == 3 and len({id(v[2]) for v in captures}) == 3
        with pytest.raises(ValueError, match="op"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, op="trans")
        with pytest.raises(ValueError, match="overlap"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=a[:shape[0]], out_dtype=dtype)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    for value, original in zip((a, i, p), originals):
        torch.testing.assert_close(value, original, rtol=0, atol=0)
    assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
    assert torch.equal(x_storage[1::3], torch.ones_like(x_storage[1::3]))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.float16, torch.float16), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32), (torch.float64, torch.float64),
    (torch.complex64, torch.complex64), (torch.complex128, torch.complex128),
], ids=lambda d: str(d).removeprefix("torch."))
@pytest.mark.parametrize("parts", [1, 4, 8] if _MIXED_QUICK_MODE else [1, 2, 4, 8, 16])
@pytest.mark.parametrize("case", ["empty", "zero_cols", "no_queue", "single", "many", "partition_edges"])
@pytest.mark.parametrize("index_pair", [(torch.int64, torch.int32)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64), (torch.int64, torch.int32), (torch.int64, torch.int64)])
def test_spmv_csr_longrow_cooperative_native(dtype, output_dtype, parts, case, index_pair,
                                           monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable, cooperative_queue_capacity

    alg = "csr_longrow_cooperative_reduce"
    lengths = {
        "empty": [], "zero_cols": [0] * 11, "no_queue": [0, 1, 7, 31, 32] * 3,
        "single": [0, 1, 32 * (parts * 4 + 1) + 1, 0, 7],
        "many": [0, 32, 33, 1, 32 * parts + 1] * 7,
        "partition_edges": [0, 31, 32, 33, 63, 64, 65, 32 * parts - 1, 32 * parts, 32 * parts + 1],
    }[case]
    config = dict(long_row_threshold=32, cooperative_parts=parts, block_nnz=32,
                  grid_blocks=3, rows_per_program=4, lanes_per_row=8)
    a, i, p, x, shape = _native_case(lengths, dtype, *index_pair, n=0 if case == "zero_cols" else 19)
    # Binary-exact signed products permit inspection of every independent part,
    # including empty parts. Existing cancellation tests retain the shared oracle.
    values = ((torch.arange(a.numel(), device=a.device) % 7) - 3).float() / 16
    a.copy_((torch.complex(values, -values / 2) if dtype.is_complex else values).to(dtype))
    storage = torch.ones(x.numel() * 3, dtype=dtype, device=x.device)
    vector = storage[::3]
    vector.fill_(0.5 + 0.25j if dtype.is_complex else 0.5)
    saved = [v.clone() for v in (a, i, p, vector)]
    backing = torch.full((shape[0] * 3,), float("nan"), device=x.device, dtype=output_dtype)
    out = backing[::3]
    captures = []
    consumer = kernels.cooperative_row_consumer_kernel
    class CaptureLaunch:
        def __getitem__(self, grid):
            launch = consumer[grid]
            def call(*args, **kwargs):
                # Test-only poisoning: all consumed slots must be explicitly
                # written by their owner, including parts with no NNZ.
                args[6].fill_(float("nan"))
                captures.append((grid, args[4], args[5], args[6]))
                return launch(*args, **kwargs)
            return call
    monkeypatch.setattr(kernels, "cooperative_row_consumer_kernel", CaptureLaunch())
    def forbidden(*args, **kwargs):
        raise AssertionError("cooperative rows must not use segment descriptors or another algorithm")
    for name in ("build_plan", "run_longrow_queue", "run_longrow_grid", "run_short_rowqueue_strided"):
        monkeypatch.setattr(kernels, name, forbidden)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype),
                           component_dtype="float64" if dtype in (torch.float32, torch.float64, torch.complex128) else "float32",
                           opA="non", config=config, implementation_version=1).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=config)
        stats = cooperative_queue_capacity(shape[0], a.numel(), prepared.config, dtype)
        grid = min(stats["row_queue_capacity"], config["grid_blocks"])
        ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
        expected = golden_csr(a.to(ref_dtype), i, p, vector.to(ref_dtype), shape).to(output_dtype)
        rtol, atol = close_tolerances(output_dtype)
        for diagnostic in (False, True):
            before = len(captures)
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=out,
                                                          out_dtype=output_dtype, timing=diagnostic, return_meta=True)
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
            assert actual is out and meta["alg_resolved"] == alg
            assert len(captures) - before == (1 + int(diagnostic)) * bool(grid)
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert meta["cooperative_parts"] == parts and meta["row_grid_blocks"] == grid
            assert meta["consumer_grid_blocks"] == grid * parts
            assert meta["floating_point_atomic"] is False and meta["queue_count_readback"] is False
            assert meta["task_acquisition"] == "static_grid_stride_parts"
            assert meta["plan_strategy"] == "per_run_row_ids_fixed_parts"
            for key, value in stats.items():
                assert meta[key] == value
            if grid:
                launch_grid, count, row_ids, partial = captures[-1]
                assert launch_grid == (grid, parts)
                q = int(count.item())  # Accuracy-only reads after run.
                expected_ids = [r for r, length in enumerate(lengths) if length > 32]
                ids = row_ids[:q].cpu().tolist()
                assert sorted(ids) == expected_ids and q == len(expected_ids)
                used = partial[:q * parts * (2 if dtype.is_complex else 1)].cpu()
                assert torch.isfinite(used).all()
                if dtype.is_complex:
                    used = torch.view_as_complex(used.reshape(q, parts, 2))
                else:
                    used = used.reshape(q, parts)
                ptr_cpu, values_cpu, col_cpu, rhs_cpu = p.cpu(), a.to(ref_dtype).cpu(), i.long().cpu(), vector.to(ref_dtype).cpu()
                for slot, row in enumerate(ids):
                    start, stop = int(ptr_cpu[row]), int(ptr_cpu[row + 1])
                    chunks = (stop - start + 31) // 32
                    for part in range(parts):
                        begin = min(stop, start + (chunks * part // parts) * 32)
                        end = min(stop, start + (chunks * (part + 1) // parts) * 32)
                        reference = (values_cpu[begin:end] * rhs_cpu[col_cpu[begin:end]]).sum().to(used.dtype)
                        torch.testing.assert_close(used[slot, part], reference, rtol=0, atol=0)
        # High-level prepared call reaches the same implementation and output.
        actual = spmv_mod.flagsparse_spmv_csr(prepared=prepared, x=vector, out=out, out_dtype=output_dtype)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        if grid:
            assert len(captures) == 4
            for position in (1, 2, 3):
                assert len({id(record[position]) for record in captures}) == 4
        with pytest.raises(ValueError, match="op"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, op="trans")
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, config={"cooperative_parts": 2 if parts != 2 else 4})
        if a.numel() >= shape[0] > 0:
            with pytest.raises(ValueError, match="overlap"):
                spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=a[:shape[0]], out_dtype=dtype)
        too_small = dict(config, workspace_limit_bytes=stats["workspace_peak_bytes"] - 1)
        small = _new_prepared(a, i, p, shape, alg, config=too_small)
        with pytest.raises(ValueError, match="workspace"):
            spmv_mod.flagsparse_spmv_csr_run(small, vector, out=out, out_dtype=output_dtype)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    for original, snapshot in zip((a, i, p, vector), saved):
        torch.testing.assert_close(original, snapshot, rtol=0, atol=0)
    assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.float32, torch.float32, id="regular_f32"),
    pytest.param(torch.float64, torch.float64, id="regular_f64"),
    pytest.param(torch.complex64, torch.complex64, id="regular_c32"),
    pytest.param(torch.complex128, torch.complex128, id="regular_c64"),
    pytest.param(torch.float16, torch.float16, id="mixed_f16_f16"),
    pytest.param(torch.float16, torch.float32, id="mixed_f16_f32"),
    pytest.param(torch.bfloat16, torch.bfloat16, id="mixed_bf16_bf16"),
    pytest.param(torch.bfloat16, torch.float32, id="mixed_bf16_f32"),
])
@pytest.mark.parametrize("alg,medium_grid", [
    pytest.param("csr_three_tier_queue_reduce", None, id="capacity"),
    pytest.param("csr_three_tier_bounded_reduce", 1, id="bounded_G1"),
    pytest.param("csr_three_tier_bounded_reduce", 4, id="bounded_G4"),
])
@pytest.mark.parametrize("parts", [1, 4] if _MIXED_QUICK_MODE else [1, 4, 16])
@pytest.mark.parametrize("case", ["empty", "zero_cols", "short_only", "medium_only", "long_only", "mixed", "tail"])
@pytest.mark.parametrize("index_pair", [(torch.int64, torch.int32)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64), (torch.int64, torch.int32), (torch.int64, torch.int64)])
def test_spmv_csr_three_tier_native(dtype, output_dtype, parts, case, index_pair, alg, medium_grid,
                                   monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable, three_tier_queue_capacity

    lengths = {
        "empty": [], "zero_cols": [0] * 35, "short_only": [0, 1, 7, 8] * 9,
        "medium_only": [9, 63, 64] * 13, "long_only": [65, 129, 1025] * 3,
        "mixed": [0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 513] * 3,
        "tail": [0] * 128 + [8, 64, 64 * (parts * 3 + 1) + 1],
    }[case]
    cfg = dict(short_row_threshold=8, long_row_threshold=64, rows_per_program=128,
               block_nnz=64, cooperative_parts=parts, long_grid_blocks=2)
    if medium_grid is not None:
        cfg["medium_grid_blocks"] = medium_grid
    a, i, p, x, shape = _native_case(lengths, dtype, *index_pair, n=0 if case == "zero_cols" else 19)
    values = ((torch.arange(a.numel(), device=a.device) % 7) - 3).float() / 16
    a.copy_((torch.complex(values, values / 2) if dtype.is_complex else values).to(dtype))
    storage = torch.ones(x.numel() * 3, device=x.device, dtype=dtype)
    vector = storage[::3]
    values_x = (torch.arange(x.numel(), device=x.device) % 5).float() / 8
    vector.copy_((torch.complex(values_x, values_x / 2) if dtype.is_complex else values_x).to(dtype))
    originals = [v.clone() for v in (a, i, p, vector)]
    backing = torch.full((shape[0] * 3,), float("nan"), device=x.device, dtype=output_dtype)
    out = backing[::3]
    captures, partials, medium_launches = [], [], []
    medium_kernel = kernels.short_rowqueue_strided_vector_kernel
    class CaptureMedium:
        def __getitem__(self, grid):
            medium_launches.append(grid)
            return medium_kernel[grid]
    monkeypatch.setattr(kernels, "short_rowqueue_strided_vector_kernel", CaptureMedium())
    producer, consumer = kernels.three_tier_producer_kernel, kernels.cooperative_row_consumer_kernel
    class CaptureProducer:
        def __getitem__(self, grid):
            launch = producer[grid]
            def call(*args, **kwargs):
                captures.append((args[5], args[6], args[7]))
                return launch(*args, **kwargs)
            return call
    class CaptureLong:
        def __getitem__(self, grid):
            launch = consumer[grid]
            def call(*args, **kwargs):
                args[6].fill_(float("nan"))  # Only accuracy tests poison partial storage.
                partials.append((args[4], args[6]))
                return launch(*args, **kwargs)
            return call
    monkeypatch.setattr(kernels, "three_tier_producer_kernel", CaptureProducer())
    monkeypatch.setattr(kernels, "cooperative_row_consumer_kernel", CaptureLong())
    def forbidden(*args, **kwargs):
        raise AssertionError("three-tier route must not call another algorithm or build segment plans")
    for name in ("build_plan", "run_short_rowqueue", "run_short_rowqueue_strided", "run_longrow_cooperative", "run_longrow_queue"):
        monkeypatch.setattr(kernels, name, forbidden)
    other_route = "run_three_tier_queue" if medium_grid is not None else "run_three_tier_bounded"
    monkeypatch.setattr(kernels, other_route, forbidden)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype), opA="non", config=cfg).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=cfg)
        stats = three_tier_queue_capacity(shape[0], a.numel(), prepared.config, dtype)
        ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
        expected = golden_csr(a.to(ref_dtype), i, p, vector.to(ref_dtype), shape).to(output_dtype)
        rtol, atol = close_tolerances(output_dtype)
        for diagnostic in (False, True):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=out, out_dtype=output_dtype,
                                                          timing=diagnostic, return_meta=True)
            assert actual is out and meta["alg_resolved"] == alg
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert not meta["queue_count_readback"] and not meta["floating_point_atomic"]
            assert meta["plan_strategy"] == "per_run_three_tier_row_ids"
            for key, value in stats.items():
                assert meta[key] == value
            if medium_grid is not None:
                grid = min(stats["medium_queue_capacity"], medium_grid)
                assert meta["medium_grid_blocks"] == grid and meta["medium_grid_limit"] == medium_grid
                assert meta["medium_rounds_capacity"] == ((stats["medium_queue_capacity"] + grid - 1) // grid if grid else 0)
                assert meta["task_acquisition"] == "medium_bounded_grid_stride_long_fixed_parts"
                if grid:
                    assert medium_launches[-1] == (grid,)
                else:
                    assert not medium_launches
            else:
                assert not medium_launches
            if diagnostic:
                assert meta["consumer_ms"] == meta["medium_consumer_ms"] + meta["long_consumer_ms"]
            if shape[0]:
                count, mids, longs = captures[-1]
                qm, ql = count.cpu().tolist()  # Test-only ownership audit.
                assert sorted(mids[:qm].cpu().tolist()) == [r for r, n in enumerate(lengths) if 8 < n <= 64]
                assert sorted(longs[:ql].cpu().tolist()) == [r for r, n in enumerate(lengths) if n > 64]
            if partials:
                count, partial = partials[-1]
                q = int(count.item())
                assert torch.isfinite(partial[:q * parts * (2 if dtype.is_complex else 1)]).all()
        actual = spmv_mod.flagsparse_spmv_csr(prepared=prepared, x=vector, out=out, out_dtype=output_dtype)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        if shape[0]:
            assert len(captures) == 4  # full, full+diagnostic, high-level call
            for position in range(3):
                assert len({id(c[position]) for c in captures}) == 4
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, alg=("csr_three_tier_queue_reduce" if medium_grid is not None else "csr_three_tier_bounded_reduce"))
        with pytest.raises(ValueError, match="op"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, op="trans")
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, config={"short_row_threshold": 16})
        if a.numel() >= shape[0] > 0:
            with pytest.raises(ValueError, match="overlap"):
                spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=a[:shape[0]], out_dtype=dtype)
        small = _new_prepared(a, i, p, shape, alg, config=dict(cfg, workspace_limit_bytes=stats["workspace_peak_bytes"] - 1))
        with pytest.raises(ValueError, match="workspace"):
            spmv_mod.flagsparse_spmv_csr_run(small, vector, out=out, out_dtype=output_dtype)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    for value, snapshot in zip((a, i, p, vector), originals):
        torch.testing.assert_close(value, snapshot, rtol=0, atol=0)
    assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
    assert torch.equal(storage[1::3], torch.ones_like(storage[1::3]))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("alg", spmv_mod._csr_config.THREE_TIER_ALGORITHMS)
def test_spmv_csr_three_tier_mixed_wide_output(dtype, alg, record_property):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    a, i, p, x, shape = _native_case([2, 64, 2049], dtype, torch.int64, torch.int32, n=19)
    a.zero_()
    delta = 2 ** (-11 if dtype == torch.float16 else -9)
    for start, end in ((0, 2), (2, 66), (66, 2115)):
        a[start], a[end - 1] = 1, delta
    x.fill_(1)
    for k, v in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), compute_dtype="float32",
                     output_dtype="float32", opA="non").items():
        record_property(k, v)
    try:
        route = _new_prepared(a, i, p, shape, alg)
        actual = spmv_mod.flagsparse_spmv_csr_run(route, x, out_dtype=torch.float32)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    expected = torch.full((3,), 1 + delta, dtype=torch.float32, device=x.device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, actual.to(dtype).float())


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("alg", spmv_mod._csr_config.THREE_TIER_ALGORITHMS)
def test_spmv_csr_three_tier_mixed_index_fallback(dtype, wide, alg, monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    a, i, p, x, shape = _native_case([2, 64, 2049], dtype, torch.int64, torch.int64, n=19)
    a.fill_(0.125)
    x.fill_(0.5)
    output_dtype = torch.float32 if wide else dtype
    out = torch.full((shape[0],), float("nan"), dtype=output_dtype, device=x.device)
    run_name = {"csr_three_tier_queue_reduce": "run_three_tier_queue",
                "csr_three_tier_bounded_reduce": "run_three_tier_bounded",
                "csr_three_tier_ticket_reduce": "run_three_tier_ticket",
                "csr_three_tier_fused_static_reduce": "run_three_tier_fused_static"}[alg]
    implementation = getattr(kernels, run_name)
    calls = []
    def inject(route, vector, target, timing, phase):
        calls.append(route.kernel_indices.dtype)
        assert route.alg == alg and target is out and target.dtype == output_dtype
        if route.kernel_indices.dtype == torch.int64:
            raise RuntimeError("unsupported int64 kernel indices")
        return implementation(route, vector, target, timing, phase)
    monkeypatch.setattr(kernels, run_name, inject)
    for k, v in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                     compute_dtype="float32", opA="non").items():
        record_property(k, v)
    try:
        route = _new_prepared(a, i, p, shape, alg)
        actual, meta = spmv_mod.flagsparse_spmv_csr_run(route, x, out=out, out_dtype=output_dtype, return_meta=True)
        assert actual is out and calls == [torch.int64, torch.int32]
        assert meta["index_fallback_applied"] and meta["alg_resolved"] == alg
        assert meta["config"] == route.config and meta["output_dtype"] == str(output_dtype).removeprefix("torch.")
        expected = golden_csr(a.double(), i, p, x.double(), shape).to(output_dtype)
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        route.index_fallback_policy = "strict"
        with pytest.raises(RuntimeError, match="unsupported int64"):
            spmv_mod.flagsparse_spmv_csr_run(route, x, out=out, out_dtype=output_dtype)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.float32, torch.float32, id="regular_f32"),
    pytest.param(torch.float64, torch.float64, id="regular_f64"),
    pytest.param(torch.complex64, torch.complex64, id="regular_c64"),
    pytest.param(torch.complex128, torch.complex128, id="regular_c128"),
    pytest.param(torch.float16, torch.float16, id="mixed_f16_f16"),
    pytest.param(torch.float16, torch.float32, id="mixed_f16_f32"),
    pytest.param(torch.bfloat16, torch.bfloat16, id="mixed_bf16_bf16"),
    pytest.param(torch.bfloat16, torch.float32, id="mixed_bf16_f32"),
])
@pytest.mark.parametrize("schedule,batch", [("static", 1), ("ticket", 1), ("ticket", 4)],
                         ids=["static", "ticket_B1", "ticket_B4"])
@pytest.mark.parametrize("parts", [1, 8] if _MIXED_QUICK_MODE else [1, 8, 16])
@pytest.mark.parametrize("case", ["empty", "zero_tasks", "below", "equal", "above", "batch_tail", "mixed"]
                         if _MIXED_QUICK_MODE else
                         ["empty", "zero_tasks", "below", "equal", "above", "batch_tail", "mixed", "reverse", "empty_parts", "many"])
@pytest.mark.parametrize("index_pair", [(torch.int64, torch.int32)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64), (torch.int64, torch.int32), (torch.int64, torch.int64)])
def test_spmv_csr_ticket_native(dtype, output_dtype, schedule, batch, parts, case, index_pair,
                                monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable, ticket_queue_capacity

    alg = "csr_three_tier_ticket_reduce"
    q = {"below": 32 // parts - 1, "equal": 32 // parts,
         "above": 32 // parts + 1, "batch_tail": 32 // parts + 3}.get(case)
    if q is not None:
        lengths = [257] * q
    elif case == "empty":
        lengths = []
    elif case == "zero_tasks":
        lengths = [0, 8, 9, 64] * 33
    elif case == "empty_parts":
        lengths = [65] * 41
    else:
        lengths = [0, 1, 8, 9, 64] + [65, 129, 4097] * (43 if case == "many" else 13)
        if case == "reverse":
            lengths.reverse()
    cfg = dict(short_row_threshold=8, long_row_threshold=64, rows_per_program=128,
               block_nnz=64, cooperative_parts=parts, medium_grid_blocks=4, long_grid_blocks=2,
               long_worker_programs=32, long_schedule=schedule, ticket_batch=batch)
    a, i, p, x, shape = _native_case(lengths, dtype, *index_pair, n=19)
    values = ((torch.arange(a.numel(), device=a.device) % 7) - 3).float() / 16
    a.copy_((torch.complex(values, values / 2) if dtype.is_complex else values).to(dtype))
    backing_x = torch.ones(x.numel() * 3, dtype=dtype, device=x.device)
    vector = backing_x[::3]
    values_x = (torch.arange(x.numel(), device=x.device) % 5).float() / 8
    vector.copy_((torch.complex(values_x, values_x / 2) if dtype.is_complex else values_x).to(dtype))
    originals = [t.clone() for t in (a, i, p, vector)]
    backing = torch.full((shape[0] * 3,), float("nan"), dtype=output_dtype, device=x.device)
    out = backing[::3]
    captures = []
    consumer = kernels.three_tier_ticket_consumer_kernel
    class Capture:
        def __getitem__(self, grid):
            launch = consumer[grid]
            def call(*args, **kwargs):
                # Accuracy-only poisoning, outside the production implementation.
                args[6].fill_(float("nan"))
                captures.append((args[4], args[5], args[6], grid))
                return launch(*args, **kwargs)
            return call
    monkeypatch.setattr(kernels, "three_tier_ticket_consumer_kernel", Capture())
    def forbidden(*args, **kwargs):
        raise AssertionError("ticket route must not invoke an old algorithm or segment plan")
    for name in ("run_three_tier_queue", "run_three_tier_bounded", "run_longrow_queue", "build_plan"):
        monkeypatch.setattr(kernels, name, forbidden)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype), opA="non", config=cfg).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=cfg)
        stats = ticket_queue_capacity(shape[0], a.numel(), prepared.config, dtype)
        ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
        expected = golden_csr(a.to(ref_dtype), i, p, vector.to(ref_dtype), shape).to(output_dtype)
        rtol, atol = close_tolerances(output_dtype)
        for diagnostic in (False, True):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(
                prepared, vector, out=out, out_dtype=output_dtype, timing=diagnostic, return_meta=True)
            assert actual is out and meta["alg_resolved"] == alg
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert meta["long_schedule"] == schedule and meta["ticket_batch"] == batch
            assert not meta["floating_point_atomic"] and not meta["queue_count_readback"]
            for key, value in stats.items():
                assert meta[key] == value
            if captures:
                counts, owners, partial, grid = captures[-1]
                qm, ql, ticket = counts.cpu().tolist()
                assert qm == sum(8 < n <= 64 for n in lengths)
                assert sorted(owners[:ql].cpu().tolist()) == [r for r, n in enumerate(lengths) if n > 64]
                workers, total = stats["long_worker_programs"], ql * parts
                claims = ((total - workers + batch - 1) // batch + workers
                          if schedule == "ticket" and total > workers else 0)
                assert ticket == batch * claims
                assert ticket <= stats["ticket_counter_max_bound"]
                assert grid == (workers,)
                assert torch.isfinite(partial[:total * (2 if dtype.is_complex else 1)]).all()
        actual = spmv_mod.flagsparse_spmv_csr(prepared=prepared, x=vector, out=out, out_dtype=output_dtype)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        if stats["long_worker_programs"]:
            assert len(captures) == 4  # full, full+diagnostic, high-level
            assert len({id(c[0]) for c in captures}) == 4
        for op in ("trans", "conj"):
            with pytest.raises(ValueError):
                spmv_mod.flagsparse_spmv_csr_run(prepared, vector, op=op, out=out)
            with pytest.raises(NotImplementedError):
                _new_prepared(a, i, p, shape, alg, config=cfg, op=op)
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, alg="csr_three_tier_bounded_reduce")
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, config=dict(cfg, medium_grid_blocks=8))
        if a.numel() >= shape[0] > 0:
            with pytest.raises(ValueError, match="overlap"):
                spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=a[:shape[0]], out_dtype=dtype)
        if dtype != output_dtype:
            with pytest.raises(ValueError):
                spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=out, out_dtype=dtype)
        small = _new_prepared(a, i, p, shape, alg, config=dict(cfg, workspace_limit_bytes=stats["workspace_peak_bytes"] - 1))
        with pytest.raises(ValueError, match="workspace"):
            spmv_mod.flagsparse_spmv_csr_run(small, vector, out=out, out_dtype=output_dtype)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    for value, snapshot in zip((a, i, p, vector), originals):
        torch.testing.assert_close(value, snapshot, rtol=0, atol=0)
    assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
    assert torch.equal(backing_x[1::3], torch.ones_like(backing_x[1::3]))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("schedule,batch", [("static", 1), ("ticket", 1), ("ticket", 4)])
@pytest.mark.parametrize("parts", [8, 16])
def test_spmv_csr_ticket_mixed_wide_dynamic(dtype, schedule, batch, parts, record_property):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    alg = "csr_three_tier_ticket_reduce"
    a, i, p, x, shape = _native_case([2049] * 41, dtype, torch.int64, torch.int32, n=19)
    a.zero_()
    delta = 2 ** (-11 if dtype == torch.float16 else -9)
    a[::2049] = 1
    a[2048::2049] = delta
    x.fill_(1)
    cfg = dict(cooperative_parts=parts, long_worker_programs=32, long_schedule=schedule, ticket_batch=batch)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype="float32",
                           compute_dtype="float32", opA="non", config=cfg).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=cfg)
        y = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=torch.float32)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    expected = torch.full((41,), 1 + delta, dtype=torch.float32, device=x.device)
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    assert not torch.equal(y, y.to(dtype).float())


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("alg", ["csr_three_tier_ticket_reduce", "csr_three_tier_fused_static_reduce"])
def test_spmv_csr_ticket_regular_index_fallback(dtype, alg, monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    a, i, p, x, shape = _native_case([2, 64, 2049], dtype, torch.int64, torch.int64, n=19)
    a.fill_(0.125)
    x.fill_(0.5)
    out = torch.empty(shape[0], dtype=dtype, device=x.device)
    run_name = "run_three_tier_ticket" if alg == "csr_three_tier_ticket_reduce" else "run_three_tier_fused_static"
    implementation = getattr(kernels, run_name)
    calls = []
    def inject(route, vector, target, timing, phase):
        calls.append(route.kernel_indices.dtype)
        assert route.alg == alg and target is out
        if route.kernel_indices.dtype == torch.int64:
            raise RuntimeError("unsupported int64 kernel indices")
        return implementation(route, vector, target, timing, phase)
    monkeypatch.setattr(kernels, run_name, inject)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype), opA="non").items():
        record_property(key, value)
    try:
        cfg = {"long_schedule": "ticket", "ticket_batch": 4} if alg == "csr_three_tier_ticket_reduce" else {"medium_grid_blocks": 4}
        prepared = _new_prepared(a, i, p, shape, alg, config=cfg)
        result, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True)
        assert result is out and calls == [torch.int64, torch.int32]
        assert meta["index_fallback_applied"] and meta["alg_resolved"] == alg
        assert meta["config"] == prepared.config
        if alg == "csr_three_tier_ticket_reduce":
            assert meta["ticket_batch"] == 4
        ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
        expected = golden_csr(a.to(ref_dtype), i, p, x.to(ref_dtype), shape).to(dtype)
        rtol, atol = close_tolerances(dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
        prepared.index_fallback_policy = "strict"
        with pytest.raises(RuntimeError, match="unsupported int64"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.float32, torch.float32, id="regular_f32"),
    pytest.param(torch.float64, torch.float64, id="regular_f64"),
    pytest.param(torch.complex64, torch.complex64, id="regular_c64"),
    pytest.param(torch.complex128, torch.complex128, id="regular_c128"),
    pytest.param(torch.float16, torch.float16, id="mixed_f16_f16"),
    pytest.param(torch.float16, torch.float32, id="mixed_f16_f32"),
    pytest.param(torch.bfloat16, torch.bfloat16, id="mixed_bf16_bf16"),
    pytest.param(torch.bfloat16, torch.float32, id="mixed_bf16_f32"),
])
@pytest.mark.parametrize("parts,gm,gl", [(8, 4, 2), (16, 4, 2)] if _MIXED_QUICK_MODE else
                         [(1, 1, 2), (8, 4, 2), (16, 7, 1), (16, 1024, 128)])
@pytest.mark.parametrize("case", ["empty", "zero_capacity", "short", "medium_small", "medium", "long", "interleaved"] if _MIXED_QUICK_MODE else
                         ["empty", "zero_capacity", "short", "medium_small", "medium", "long", "interleaved", "reverse", "many", "empty_parts"])
@pytest.mark.parametrize("index_pair", [(torch.int64, torch.int32)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64), (torch.int64, torch.int32), (torch.int64, torch.int64)])
def test_spmv_csr_fused_static_native(dtype, output_dtype, parts, gm, gl, case, index_pair,
                                      monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable, fused_static_queue_capacity

    alg = "csr_three_tier_fused_static_reduce"
    lengths = {"empty": [], "zero_capacity": [0] * 35, "short": [0, 1, 8] * 13,
               "medium_small": [0, 9, 9], "medium": [9, 33, 64] * 13, "long": [65, 129, 4097] * 13,
               "empty_parts": [65] * 41}.get(case, [0, 1, 8, 9, 64, 65, 129, 4097] * (47 if case == "many" else 13))
    if case == "reverse":
        lengths = lengths[::-1]
    cfg = dict(short_row_threshold=8, long_row_threshold=64, block_nnz=64,
               cooperative_parts=parts, medium_grid_blocks=gm, long_grid_blocks=gl)
    a, i, p, x, shape = _native_case(lengths, dtype, *index_pair, n=19)
    values = ((torch.arange(a.numel(), device=a.device) % 7) - 3).float() / 16
    a.copy_((torch.complex(values, values / 2) if dtype.is_complex else values).to(dtype))
    backing_x = torch.ones(x.numel() * 3, dtype=dtype, device=x.device)
    vector = backing_x[::3]
    vector_values = (torch.arange(x.numel(), device=x.device) % 5).float() / 8
    vector.copy_((torch.complex(vector_values, vector_values / 2) if dtype.is_complex else vector_values).to(dtype))
    originals = [v.clone() for v in (a, i, p, vector)]
    backing = torch.full((shape[0] * 3,), float("nan"), dtype=output_dtype, device=x.device)
    out = backing[::3]
    captured = []
    consumer = kernels.three_tier_fused_static_consumer_kernel
    class Capture:
        def __getitem__(self, grid):
            launch = consumer[grid]
            def call(*args, **kwargs):
                args[8].fill_(float("nan"))
                captured.append((args[5], args[8], grid, kwargs))
                return launch(*args, **kwargs)
            return call
    monkeypatch.setattr(kernels, "three_tier_fused_static_consumer_kernel", Capture())
    def forbidden(*args, **kwargs):
        raise AssertionError("fused route must not call an old run or split consumer")
    for name in ("run_three_tier_ticket", "run_three_tier_bounded", "run_three_tier_queue", "build_plan"):
        monkeypatch.setattr(kernels, name, forbidden)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype), opA="non", config=cfg).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=cfg)
        stats = fused_static_queue_capacity(shape[0], a.numel(), prepared.config, dtype)
        ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
        expected = golden_csr(a.to(ref_dtype), i, p, vector.to(ref_dtype), shape).to(output_dtype)
        rtol, atol = close_tolerances(output_dtype)
        for diagnostic in (False, True):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=out, out_dtype=output_dtype,
                                                          timing=diagnostic, return_meta=True)
            assert actual is out and meta["alg_resolved"] == alg
            assert meta["consumer_timing_scope"] == "joint_medium_long"
            assert meta["consumer_grid_blocks"] == stats["consumer_grid_blocks"]
            assert meta["process_cpu_ms"] == 0 and meta["ms"] == meta["gpu_ms"]
            if diagnostic:
                assert meta["medium_consumer_ms"] is None and meta["long_consumer_ms"] is None
                assert meta["consumer_fused_ms"] == meta["consumer_ms"]
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        actual = spmv_mod.flagsparse_spmv_csr(prepared=prepared, x=vector, out=out, out_dtype=output_dtype)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        if stats["consumer_grid_blocks"]:
            assert len(captured) == 4 and len({id(c[0]) for c in captured}) == 4
        for counts, partial, grid, launch in captured:
            qm, ql, unused = counts.cpu().tolist()
            assert unused == 0 and qm == sum(8 < n <= 64 for n in lengths)
            assert ql == sum(n > 64 for n in lengths)
            assert grid == (launch["GM"] + launch["WORKERS"],)
            assert launch["GM"] == min(stats["medium_queue_capacity"], gm)
            assert torch.isfinite(partial[:ql * parts * (2 if dtype.is_complex else 1)]).all()
        for op in ("trans", "conj"):
            with pytest.raises(NotImplementedError):
                _new_prepared(a, i, p, shape, alg, config=cfg, op=op)
            with pytest.raises(ValueError):
                spmv_mod.flagsparse_spmv_csr_run(prepared, vector, op=op)
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, alg="csr_three_tier_bounded_reduce")
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, vector, config=dict(cfg, cooperative_parts=2 if parts != 2 else 1))
        if a.numel() >= shape[0] > 0:
            with pytest.raises(ValueError, match="overlap"):
                spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=a[:shape[0]], out_dtype=dtype)
        if dtype != output_dtype:
            with pytest.raises(ValueError):
                spmv_mod.flagsparse_spmv_csr_run(prepared, vector, out=out, out_dtype=dtype)
        small = _new_prepared(a, i, p, shape, alg, config=dict(cfg, workspace_limit_bytes=stats["workspace_peak_bytes"] - 1))
        with pytest.raises(ValueError, match="workspace"):
            spmv_mod.flagsparse_spmv_csr_run(small, vector, out=out, out_dtype=output_dtype)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    for value, original in zip((a, i, p, vector), originals):
        torch.testing.assert_close(value, original, rtol=0, atol=0)
    assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [pytest.param(torch.float32, torch.float32, id="regular"),
                                              pytest.param(torch.bfloat16, torch.float32, id="mixed")])
@pytest.mark.parametrize("alg,schedule,batch", [
    ("csr_three_tier_bounded_reduce", None, 1), ("csr_three_tier_fused_static_reduce", None, 1),
    ("csr_three_tier_ticket_reduce", "static", 1), ("csr_three_tier_ticket_reduce", "ticket", 1),
    ("csr_three_tier_ticket_reduce", "ticket", 4)])
def test_spmv_csr_fused_task_diagnostics(dtype, output_dtype, alg, schedule, batch, record_property):
    from tests.benchmark_utils import collect_csr_task_diagnostics
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    a, i, p, x, shape = _native_case([0, 8, 9, 64] * 3 + [65, 129, 4097] * 13,
                                    dtype, torch.int64, torch.int32, n=19)
    a.fill_(0.125)
    x.fill_(0.5)
    cfg = dict(short_row_threshold=8, long_row_threshold=64, block_nnz=64, cooperative_parts=8,
               medium_grid_blocks=4, long_grid_blocks=2)
    if schedule:
        cfg.update(long_schedule=schedule, ticket_batch=batch, long_worker_programs=32)
    before = (kernels.three_tier_producer_kernel, kernels.three_tier_ticket_consumer_kernel)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), compute_dtype="float32" if dtype == torch.bfloat16 else "float64",
                           output_dtype=str(output_dtype), opA="non").items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=cfg)
        expected = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=output_dtype)
        result = collect_csr_task_diagnostics(prepared, x, expected, repeats=2)
        assert result["status"] == "collected" and len(result["repetitions"]) == 2
        for repetition in result["repetitions"]:
            assert repetition["task_count"] == 39 * 8 and repetition["output_matches_uninstrumented"]
            assert sorted(repetition["long_row_ids"]) == list(range(12, 51))
        # Restoration must also work after a diagnostic assertion fails.
        with pytest.raises(AssertionError):
            collect_csr_task_diagnostics(prepared, x, expected + 1)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    assert before == (kernels.three_tier_producer_kernel, kernels.three_tier_ticket_consumer_kernel)


_WINDOW_MERGE_TYPES = [
    pytest.param(torch.float16, torch.float16, id="mixed-f16-f16"),
    pytest.param(torch.float16, torch.float32, id="mixed-f16-f32"),
    pytest.param(torch.bfloat16, torch.bfloat16, id="mixed-bf16-bf16"),
    pytest.param(torch.bfloat16, torch.float32, id="mixed-bf16-f32"),
    pytest.param(torch.float32, torch.float32, id="regular-f32"),
    pytest.param(torch.float64, torch.float64, id="regular-f64"),
    pytest.param(torch.complex64, torch.complex64, id="regular-c64"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
]
_WINDOW_MERGE_CONFIGS = [
    pytest.param("csr_window_grouped_reduce", None, id="window-default"),
    pytest.param("csr_window_grouped_reduce", dict(row_order="original"), id="window-original"),
    pytest.param("csr_window_grouped_reduce", dict(window_rows=16, rows_per_group=16), id="window-onegroup"),
    pytest.param("csr_merge_event_atomic", None, id="merge-default"),
    pytest.param("csr_merge_event_atomic", dict(strips_per_program=128, events_per_strip=2), id="merge-c128-l2"),
    pytest.param("csr_merge_event_atomic", dict(strips_per_program=32, events_per_strip=8), id="merge-c32-l8"),
]
if not _MIXED_QUICK_MODE:
    _WINDOW_MERGE_CONFIGS += [
        pytest.param("csr_window_grouped_reduce", dict(window_rows=128, rows_per_group=4, lanes_per_row=16), id="window-large"),
        pytest.param("csr_merge_event_atomic", dict(strips_per_program=32, events_per_strip=2), id="merge-small"),
        pytest.param("csr_merge_event_atomic", dict(strips_per_program=128, events_per_strip=8), id="merge-large"),
    ]


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", _WINDOW_MERGE_TYPES)
@pytest.mark.parametrize("alg,config", _WINDOW_MERGE_CONFIGS)
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("case", ["boundary", "zero_rows", "zero_cols", "empty_rows"])
@pytest.mark.parametrize("index_pair", [(torch.int64, torch.int32)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int64, torch.int32),
    (torch.int32, torch.int64), (torch.int64, torch.int64),
])
def test_spmv_csr_window_merge_native(dtype, output_dtype, alg, config, op, case, index_pair,
                                      monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    def forbidden(*args, **kwargs):
        raise AssertionError("window/merge must not create a global split/bucket/queue plan")
    for name in ("build_plan", "run_nnz_local_reduce", "run_three_tier_fused_static"):
        monkeypatch.setattr(kernels, name, forbidden)
    lengths = ([0] * 17 + [1, 2, 3, 4, 7, 8, 9, 31, 63, 64, 127, 128, 255, 256, 257, 2049, 0, 1]
               if case == "boundary" else [] if case == "zero_rows" else [0] * 35)
    if case == "boundary" and not _MIXED_QUICK_MODE:
        lengths += [65537] + [0] * 129 + [1, 257, 0, 1]
    a, i, p, _, shape = _native_case(lengths, dtype, *index_pair, n=0 if case == "zero_cols" else 19)
    values = (torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16
    a.copy_((torch.complex(values, values.flip(0) / 2) if dtype.is_complex else values).to(dtype))
    inner, outer = (shape[1], shape[0]) if op == "non" else (shape[0], shape[1])
    x_storage = torch.empty(inner * 3, dtype=dtype, device=a.device)
    x = x_storage[::3]
    xv = (torch.arange(inner, device=a.device) % 5 - 2).float() / 8
    x.copy_((torch.complex(xv, xv.flip(0) / 2 + .25) if dtype.is_complex else xv).to(dtype))
    originals = [t.clone() for t in (a, i, p, x)]
    backing = torch.full((outer * 3,), float("nan"), dtype=output_dtype, device=a.device)
    out = backing[::3]
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype), opA=op, opB="non", config=config).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, op=op, config=config)
        rtol, atol = close_tolerances(output_dtype)
        ref_type = torch.complex128 if dtype.is_complex else torch.float64
        for timing in (False, True):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, timing=timing, return_meta=True)
            expected = golden_csr(a.to(ref_type), i, p, x.to(ref_type), shape, op).to(output_dtype)
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
            assert actual is out and meta["alg_resolved"] == alg
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert meta["process_cpu_ms"] == 0 and meta["descriptor_peak_bytes"] == 0
            assert meta["y_stride"] == (3,)
            if op == "non" and timing:
                assert meta["process_gpu_ms"] == 0
            if alg == "csr_merge_event_atomic":
                assert meta["event_count"] == outer + a.numel()
                assert meta["atomic_scope"] == "cross_program_row_fragments"
            else:
                assert meta["workspace_peak_bytes"] == 0
                assert meta["local_ordering_scope"] == "inside_compute_kernel"
        direct = spmv_mod.flagsparse_spmv_csr(a, i, p, x, shape, alg=alg, config=config, op=op, out_dtype=output_dtype)
        torch.testing.assert_close(direct, out, rtol=rtol, atol=atol)
        with pytest.raises(ValueError, match="op"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, op="non" if op != "non" else "trans")
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, alg="row_vector")
        if outer and a.numel() >= outer:
            with pytest.raises(ValueError, match="overlap"):
                spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=a[:outer])
        if case == "boundary":
            # Reuse prepared with changed values: there is no cached ordering or event plan.
            a.neg_()
            changed = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=output_dtype)
            torch.testing.assert_close(changed, -out, rtol=rtol, atol=atol)
            a.neg_()
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
    for value, original in zip((a, i, p, x), originals):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", ["csr_window_grouped_reduce", "csr_merge_event_atomic"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["mixed-f16", "mixed-bf16"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_csr_window_merge_wide_output(alg, dtype, op, record_property):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    a, i, p, x, shape = _native_case([2, 0, 33], dtype, torch.int64, torch.int32, n=3)
    increment = 2.0 ** (-12 if dtype == torch.float16 else -8)
    a.zero_(); i.zero_(); x.fill_(1)
    a[0], a[1], a[2], a[3] = 1, increment, 1, increment
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype="torch.float32",
                           compute_dtype="float32", opA=op, opB="non").items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, op=op)
        actual = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=torch.float32)
        expected = golden_csr(a.double(), i, p, x.double(), shape, op).float()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        assert bool((actual != actual.to(dtype).float()).any())
        with pytest.raises(ValueError, match="out"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=actual, out_dtype=dtype)
        if alg == "csr_merge_event_atomic":
            limited = _new_prepared(a, i, p, shape, alg, op=op, config=dict(workspace_limit_bytes=1))
            with pytest.raises(ValueError, match="workspace"):
                spmv_mod.flagsparse_spmv_csr_run(limited, x)  # half output needs FP32 scratch
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("lengths", [[], [0, 0, 0], [0, 1, 0, 0, 3, 0], [1, 7, 2, 0, 17]])
def test_spmv_csr_window_merge_corank_oracle(lengths):
    import triton
    import triton.language as tl
    from flagsparse.sparse_operations._spmv_csr_kernels import _merge_event_corank

    # Check the helper against explicit stable event enumeration, not a copy of its search.
    if spmv_mod._backend_name() not in ("cuda", "rocm"):
        pytest.skip("window/merge launch profiles are CUDA/ROCm only")
    @triton.jit
    def probe(P, R, N, M: tl.constexpr, Z: tl.constexpr, K: tl.constexpr):
        d = tl.arange(0, K).to(tl.int64)
        row, pos = _merge_event_corank(P, tl.minimum(d, M + Z), M, Z, K)
        tl.store(R + d, row, d <= M + Z)
        tl.store(N + d, pos, d <= M + Z)
    ptr = [0]
    for length in lengths:
        ptr.append(ptr[-1] + length)
    events = sorted([(end, 0) for end in ptr[1:]] + [(j, 1) for j in range(ptr[-1])])
    rows, positions = [0], [0]
    for _, kind in events:
        rows.append(rows[-1] + (kind == 0))
        positions.append(positions[-1] + (kind == 1))
    device = accelerator_device()
    p = torch.tensor(ptr, dtype=torch.int64, device=device)
    r = torch.empty(len(events) + 1, dtype=torch.int64, device=device)
    n = torch.empty_like(r)
    probe[(1,)](p, r, n, len(lengths), ptr[-1], triton.next_power_of_2(len(events) + 1), num_warps=1)
    assert r.cpu().tolist() == rows and n.cpu().tolist() == positions



@pytest.mark.spmv_csr
@pytest.mark.parametrize("width", [16, 32, 64, 128])
def test_spmv_csr_window_merge_order_oracle(width):
    import triton
    import triton.language as tl
    from flagsparse.sparse_operations._spmv_csr_kernels import _window_order
    if spmv_mod._backend_name() not in ("cuda", "rocm"):
        pytest.skip("window/merge launch profiles are CUDA/ROCm only")
    @triton.jit
    def probe(Lengths, Order, W: tl.constexpr, LOG_W: tl.constexpr):
        lane = tl.arange(0, W)
        order = _window_order(tl.load(Lengths + lane), lane, W, LOG_W)
        tl.store(Order + lane, order)
    lengths = [(i * 13) % 7 for i in range(width - 3)] + [-1] * 3
    source = torch.tensor(lengths, dtype=torch.int64, device=accelerator_device())
    order = torch.empty(width, dtype=torch.int32, device=source.device)
    probe[(1,)](source, order, width, width.bit_length() - 1, num_warps=2)
    assert order.cpu().tolist() == sorted(range(width), key=lambda i: (-lengths[i], i))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", ["csr_window_grouped_reduce", "csr_merge_event_atomic"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["mixed-f16", "mixed-bf16"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_csr_window_merge_mixed_fallback(alg, dtype, op, monkeypatch):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    a, i, p, _, shape = _native_case([0, 7, 65], dtype, torch.int64, torch.int64, n=19)
    x = torch.full((shape[1] if op == "non" else shape[0],), .25, dtype=dtype, device=a.device)
    a.fill_(.125)
    outer = shape[0] if op == "non" else shape[1]
    out = torch.empty(2 * outer, dtype=torch.float32, device=a.device)[::2]
    original = kernels.run_window_or_merge
    def require_i32(route, vector, output, timing, phase):
        if route.kernel_indices.dtype == torch.int64:
            raise RuntimeError("unsupported int64 kernel indices")
        assert route.alg == alg and route.config == prepared.config
        assert output is out and output.dtype == torch.float32
        return original(route, vector, output, timing, phase)
    monkeypatch.setattr(kernels, "run_window_or_merge", require_i32)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, op=op)
        result, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True)
        assert result is out and meta["alg_resolved"] == alg and meta["index_fallback_applied"]
        expected = golden_csr(a.double(), i, p, x.double(), shape, op).float()
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        prepared.index_fallback_policy = "strict"
        with pytest.raises(RuntimeError, match="unsupported int64"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


_ABC_CONFIGS = [
    pytest.param("csr_aligned_vector_reduce", None, id="abc_a-aligned"),
    pytest.param("csr_merge_classified_atomic", None, id="abc_a-classified"),
    pytest.param("csr_rowwindow_smem_reduce", None, id="abc_b-rowwindow"),
    pytest.param("csr_flat_smem_atomic", None, id="abc_b-flat"),
    pytest.param("csr_vector_layout_reduce", None, id="abc_c-vector"),
    pytest.param("csr_static_layout_reduce", None, id="abc_c-static"),
    pytest.param("csr_merge_smem_atomic", None, id="abc_c-merge"),
    # Compile and execute both classification modes in quick, before long batches.
    pytest.param("csr_merge_classified_atomic", dict(single_row_fastpath=False), id="abc_a-no-fastpath"),
    pytest.param("csr_merge_smem_atomic", dict(single_row_fastpath=False), id="abc_c-no-fastpath"),
    # Compile the control layouts in quick too, so an explicit-layout failure
    # can be isolated without starting the full normal matrix of cases.
    pytest.param("csr_vector_layout_reduce", dict(layout_mode="compiler"), id="abc_c-vector-compiler"),
    pytest.param("csr_static_layout_reduce", dict(layout_mode="compiler"), id="abc_c-static-compiler"),
]
if not _MIXED_QUICK_MODE:
    _ABC_CONFIGS += [
        pytest.param("csr_aligned_vector_reduce", dict(alignment_nnz=1), id="abc_a-unaligned"),
        pytest.param("csr_aligned_vector_reduce", dict(block_nnz=512, alignment_nnz=64), id="abc_a-aligned-wide"),
        pytest.param("csr_merge_classified_atomic", dict(strips_per_program=32, events_per_strip=8), id="abc_a-c32-l8"),
        pytest.param("csr_rowwindow_smem_reduce", dict(block_nnz=128, rows_per_group=16, lanes_per_row=4), id="abc_b-rowwindow-small"),
        pytest.param("csr_flat_smem_atomic", dict(block_nnz=512, rows_per_group=4, lanes_per_row=16), id="abc_b-flat-large"),
        pytest.param("csr_static_layout_reduce", dict(rows_per_group=4, lanes_per_row=32), id="abc_c-static-wide"),
        pytest.param("csr_merge_smem_atomic", dict(strips_per_program=32, events_per_strip=8), id="abc_c-c32-l8"),
    ]


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", _WINDOW_MERGE_TYPES)
@pytest.mark.parametrize("alg,config", [
    pytest.param("csr_vector_layout_reduce", dict(block_nnz=128, num_warps=2), id="abc_c-vector"),
    pytest.param("csr_static_layout_reduce", dict(rows_per_group=4, lanes_per_row=4), id="abc_c-static-equal"),
    pytest.param("csr_static_layout_reduce", dict(rows_per_group=4, lanes_per_row=8), id="abc_c-static-unequal"),
])
@pytest.mark.parametrize("layout_mode", ["compiler", "explicit"])
def test_spmv_csr_abc_layout_memory(dtype, output_dtype, alg, config, layout_mode, record_property):
    """Isolate layout inference, final casts and strided stores on a small case."""
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    reason = spmv_mod._csr_config.abc_tle_reason(alg, backend=spmv_mod._backend_name())
    if reason:
        pytest.skip(reason)
    a, i, p, x, shape = _native_case([0, 1, 3, 4, 5, 129, 0], dtype,
                                    torch.int64, torch.int32, n=17)
    config = dict(config, layout_mode=layout_mode)
    backing = torch.full((3 * shape[0],), float("nan"), dtype=output_dtype, device=a.device)
    out = backing[::3]
    originals = [t.clone() for t in (a, i, p, x)]
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype),
                           output_dtype=str(output_dtype), opA="non", config=config).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, config=config)
        result = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    ref_type = torch.complex128 if dtype.is_complex else torch.float64
    expected = golden_csr(a.to(ref_type), i, p, x.to(ref_type), shape, "non").to(output_dtype)
    rtol, atol = close_tolerances(output_dtype)
    torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
    assert result is out
    assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
    for value, original in zip((a, i, p, x), originals):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", _WINDOW_MERGE_TYPES)
@pytest.mark.parametrize("alg,config", _ABC_CONFIGS)
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("case", ["boundary", "event_gap", "empty_rows"] if _MIXED_QUICK_MODE else ["boundary", "event_gap", "zero_rows", "zero_cols", "empty_rows"])
@pytest.mark.parametrize("index_pair", [(torch.int64, torch.int32)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int64, torch.int32),
    (torch.int32, torch.int64), (torch.int64, torch.int64),
])
def test_spmv_csr_abc_native(dtype, output_dtype, alg, config, op, case, index_pair,
                                      monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    reason = spmv_mod._csr_config.abc_tle_reason(alg, backend=spmv_mod._backend_name())
    if reason:
        pytest.skip(reason)
    if spmv_mod._backend_name() not in spmv_mod.get_spmv_csr_algorithm_spec(alg)["backends"]:
        pytest.skip("ABC backend profile unavailable")

    def forbidden(*args, **kwargs):
        raise AssertionError("window/merge must not create a global split/bucket/queue plan")
    for name in ("build_plan", "run_nnz_local_reduce", "run_three_tier_fused_static", "run_window_or_merge"):
        monkeypatch.setattr(kernels, name, forbidden)
    lengths = ([0] * 17 + [1, 2, 3, 4, 7, 8, 9, 31, 63, 64, 127, 128, 255, 256, 257, 2049, 0, 1]
               if case == "boundary" else [] if case == "zero_rows" else [0] * 35)
    # HCU's classified fragment path previously failed only on this long row.
    # Keep it in quick for both default and no-fastpath classified runs; CUDA's
    # quick matrix and every tolerance retain their existing coverage/contract.
    hcu_classified_boundary = (
        _MIXED_QUICK_MODE and case == "boundary"
        and alg == "csr_merge_classified_atomic"
        and spmv_mod._csr_config.is_hcu_caps(
            spmv_mod._spmv_backend_caps(accelerator_device()))
    )
    if case == "boundary" and (not _MIXED_QUICK_MODE or hcu_classified_boundary):
        lengths += [65537] + [0] * 129 + [1, 257, 0, 1]
    if case == "event_gap":
        # Empty event tiles, a mixed-owner tile spanning empty rows, and a long
        # row crossing tiles must all work in fast and forced-consumer modes.
        lengths = [1] + [0] * (513 if _MIXED_QUICK_MODE else 4097) + [1, 2, 513, 0]
    a, i, p, _, shape = _native_case(lengths, dtype, *index_pair, n=0 if case == "zero_cols" else 19)
    values = (torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16
    a.copy_((torch.complex(values, values.flip(0) / 2) if dtype.is_complex else values).to(dtype))
    inner, outer = (shape[1], shape[0]) if op == "non" else (shape[0], shape[1])
    x_storage = torch.empty(inner * 3, dtype=dtype, device=a.device)
    x = x_storage[::3]
    xv = (torch.arange(inner, device=a.device) % 5 - 2).float() / 8
    x.copy_((torch.complex(xv, xv.flip(0) / 2 + .25) if dtype.is_complex else xv).to(dtype))
    originals = [t.clone() for t in (a, i, p, x)]
    backing = torch.full((outer * 3,), float("nan"), dtype=output_dtype, device=a.device)
    out = backing[::3]
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype), opA=op, opB="non", config=config).items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, op=op, config=config)
        spec = spmv_mod.get_spmv_csr_algorithm_spec(alg)
        assert prepared.compiler_environment["compiler_tier"] == spec["compiler_tier"]
        explicit_layout = prepared.config.get("layout_mode") == "explicit"
        assert (prepared.thread_layout is not None) == explicit_layout
        environment = dict(prepared.compiler_environment)
        layout = prepared.thread_layout
        run_candidate = kernels.run_abc

        def check_execution_metadata(route, vector, output, measure, phase):
            # Includes per-run transpose copies, not only the original prepared.
            assert route.compiler_environment == environment
            assert route.thread_layout is layout
            return run_candidate(route, vector, output, measure, phase)

        monkeypatch.setattr(kernels, "run_abc", check_execution_metadata)
        rtol, atol = close_tolerances(output_dtype)
        ref_type = torch.complex128 if dtype.is_complex else torch.float64
        for timing in (False, True):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, timing=timing, return_meta=True)
            expected = golden_csr(a.to(ref_type), i, p, x.to(ref_type), shape, op).to(output_dtype)
            actual_host = actual.cpu()
            try:
                torch.testing.assert_close(actual_host, expected, rtol=rtol, atol=atol)
            except AssertionError:
                diagnostic = dict(timing=timing, config=dict(prepared.config),
                                  actual_shape=list(actual_host.shape), expected_shape=list(expected.shape))
                if actual_host.shape == expected.shape:
                    mismatches = (~torch.isclose(actual_host, expected, rtol=rtol, atol=atol)).nonzero().flatten()
                    indices = mismatches[:8].tolist()
                    diagnostic.update(mismatch_count=mismatches.numel(), indices=indices,
                                      actual=actual_host[indices].tolist(), expected=expected[indices].tolist())
                record_property("abc_failure", diagnostic)
                raise
            assert actual is out and meta["alg_resolved"] == alg
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert meta["process_cpu_ms"] == 0 and meta["descriptor_peak_bytes"] == 0
            assert meta["y_stride"] == (3,)
            if op == "non" and timing:
                assert meta["process_gpu_ms"] == 0
            spec = spmv_mod.get_spmv_csr_algorithm_spec(alg)
            assert meta["compiler_tier"] == spec["compiler_tier"]
            assert meta["execution_path"] == "native_" + alg
            assert meta["validation"] == "hardware_unverified"
            if spec["uses_tle"]:
                assert meta["flagtree_version"] and meta["tle_module_path"]
            if alg not in spmv_mod._csr_config.ABC_ATOMIC_ALGORITHMS:
                assert meta["workspace_peak_bytes"] == 0 and meta["atomic_scope"] == "none"
        # A fresh high-level prepare legitimately creates its own layout object.
        monkeypatch.setattr(kernels, "run_abc", run_candidate)
        direct = spmv_mod.flagsparse_spmv_csr(a, i, p, x, shape, alg=alg, config=config, op=op, out_dtype=output_dtype)
        torch.testing.assert_close(direct, out, rtol=rtol, atol=atol)
        with pytest.raises(ValueError, match="op"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, op="non" if op != "non" else "trans")
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, alg="row_vector")
        if outer and a.numel() >= outer:
            with pytest.raises(ValueError, match="overlap"):
                spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=a[:outer])
        if case == "boundary":
            # Reuse prepared with changed values: there is no cached ordering or event plan.
            a.neg_()
            changed = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=output_dtype)
            torch.testing.assert_close(changed, -out, rtol=rtol, atol=atol)
            a.neg_()
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
    for value, original in zip((a, i, p, x), originals):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


@triton.jit
def _hcu_merge_writeback_probe(A, I, P, X, Y, M, Z, XS, YS,
                                PAD: tl.constexpr, MODE: tl.constexpr,
                                ALG: tl.constexpr, SCOPE: tl.constexpr):
    # Execute the production kernel body. MODE 0 isolates every CTA's output;
    # 1/2 serialize the unique mixed CTA and the remaining CTAs at kernel boundaries.
    pid = tl.program_id(0)
    target = Y + pid.to(tl.int64) * PAD if MODE == 0 else Y
    active = (MODE == 0) | ((MODE == 1) & (pid == 25)) | ((MODE == 2) & (pid != 25))
    if active:
        if ALG == "csr_merge_classified_atomic":
            _hcu_probe_kernels.abc_merge_classified_kernel(
                A, I, P, X, target, M, Z, XS, YS,
                64, 2, True, False, False, tl.float64, SCOPE, False)
        else:
            _hcu_probe_kernels.abc_merge_smem_kernel(
                A, I, P, X, target, M, Z, XS, YS,
                64, 2, True, False, tl.float64, SCOPE, False)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", ["csr_nnz_local_reduce_atomic", "csr_merge_classified_atomic",
                                 "csr_flat_smem_atomic", "csr_merge_smem_atomic"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vector_write", [
    pytest.param(None, id="default"),
    pytest.param(True, id="vector"),
    *([pytest.param(False, id="original")] if os.getenv("FLAGSPARSE_HCU_COMPARE_ORIGINAL") == "1" else []),
])
def test_spmv_csr_hcu_long_row_writes(alg, dtype, vector_write):
    """Exercise mixed and single-owner CTAs on the same row with exact binary sums."""
    caps = spmv_mod._spmv_backend_caps(accelerator_device())
    if not spmv_mod._csr_config.is_hcu_caps(caps):
        pytest.skip("requires HCU")
    from tests.pytest.param_shapes import QUICK_MODE

    lengths = [1, 1025, 0, 511, 256, 257, 0] * (4 if QUICK_MODE else 512) + [65537]
    a, i, p, x, shape = _native_case(lengths, dtype, torch.int32, torch.int32, n=19)
    a.fill_(1 / 16)
    x.fill_(1 / 8)
    expected = torch.tensor(lengths, device=x.device, dtype=torch.float64) / 128
    # Keep the final store wide enough to see even a single missing partial.
    expected = expected.to(torch.float64 if dtype == torch.float64 else torch.float32)
    config = None if vector_write is None else {"hcu_vector_write": vector_write}
    plan = _new_prepared(a, i, p, shape, alg, config=config)
    expected_mode = spmv_mod._csr_config.has_gfx936_profile(caps) if vector_write is None else vector_write
    assert plan.config["hcu_vector_write"] is expected_mode
    out = torch.empty_like(expected)
    errors = []
    for j in range(2 if QUICK_MODE else 16):
        x.neg_()
        out.fill_(float("nan"))
        actual = spmv_mod.flagsparse_spmv_csr_run(plan, x, out=out)
        match = actual == (-expected if j % 2 == 0 else expected)
        errors.append(int((~match).sum().item()))
    assert not any(errors), (alg, dtype, vector_write, errors)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("algorithm", ["csr_merge_classified_atomic", "csr_merge_smem_atomic"])
def test_spmv_csr_hcu_atomic_writeback(algorithm, monkeypatch, record_property, tmp_path):
    """Fixed Q128/FP64/wave64 diagnostic; neither scope's failures are accepted.

    Probe wrappers recompile the production body with different pointers/control
    flow. Their results are observations, not proof of a particular failing pass.
    """
    import bisect
    import hashlib
    import re

    caps = spmv_mod._spmv_backend_caps(accelerator_device())
    if not spmv_mod._csr_config.is_hcu_caps(caps):
        pytest.skip("HCU merge writeback regression")
    lengths = [0] * 17 + [1, 2, 3, 4, 7, 8, 9, 31, 63, 64, 127, 128,
                           255, 256, 257, 2049, 0, 1, 65537] + [0] * 129 + [1, 257, 0, 1]
    a, i, p, _, shape = _native_case(lengths, torch.float64, torch.int32, torch.int32, n=19)
    a.copy_((torch.arange(a.numel(), device=a.device) % 7 - 3).double() / 16)
    xs = torch.empty(19 * 3, dtype=torch.float64, device=a.device)
    x = xs[::3]
    x.copy_((torch.arange(19, device=a.device) % 5 - 2).double() / 8)
    m, z = shape[0], a.numel()
    grid, pad = triton.cdiv(m + z, 128), m * 3
    expected = golden_csr(a, i, p, x, shape, "non")
    assert expected[35].item() == 7 / 128
    ptr = p.cpu().tolist()
    event_ends = [ptr[r + 1] + r for r in range(m)]
    products = [(n % 7 - 3) * ((n % 19) % 5 - 2) for n in range(z)]
    pieces = []
    for pid in range(grid):
        lo, hi = pid * 128, min((pid + 1) * 128, m + z)
        begin, end = lo - bisect.bisect_left(event_ends, lo), hi - bisect.bisect_left(event_ends, hi)
        pieces.append(sum(products[max(begin, ptr[35]):min(end, ptr[36])]) / 128
                      if max(begin, ptr[35]) < min(end, ptr[36]) else 0.0)
    assert pieces[25] == -4 / 128 and sum(pieces) == 7 / 128
    phase = "quick" if _MIXED_QUICK_MODE else "normal"
    destination = Path(os.getenv("HCU_WRITEBACK_REPORT_DIR", str(tmp_path))) / phase / algorithm
    destination.mkdir(parents=True, exist_ok=True)
    reports, compiled_info, failures = {}, {}, []

    def save_compiled(kernel, label):
        if label in compiled_info:
            return
        info = dict(shared_bytes=getattr(kernel.metadata, "shared", None), files={})
        for ext in ("ttir", "ttgir", "llir", "amdgcn"):
            source = kernel.asm.get(ext)
            if source is None:
                continue
            source = re.sub(r"(https?://)[^\s/@]+@", r"\1<redacted>@", str(source))
            path = destination / f"{label}.{ext}"
            path.write_text(source, encoding="utf-8")
            info["files"][ext] = dict(name=path.name, sha256=hashlib.sha256(source.encode()).hexdigest())
            if ext == "amdgcn":
                info["atomic_instructions"] = sorted(set(re.findall(r"\b(?:global|flat|buffer)_atomic_\w+", source)))
        compiled_info[label] = info

    native_name = "abc_merge_classified_kernel" if algorithm == "csr_merge_classified_atomic" else "abc_merge_smem_kernel"
    native = getattr(_hcu_probe_kernels, native_name)
    try:
        for scope in ("gpu", "sys"):
            config = dict(strips_per_program=64, events_per_strip=2, num_warps=1,
                          single_row_fastpath=True, hcu_atomic_scope=scope, hcu_vector_write=False)
            if algorithm == "csr_merge_classified_atomic":
                config["hcu_fragment_merge"] = "cta_segmented_scan"
            prepared = _new_prepared(a, i, p, shape, algorithm, config=config)
            result = reports[scope] = dict(config=prepared.config, full=[])

            class Capture:
                def __getitem__(self, launch_grid):
                    def launch(*args, **kwargs):
                        kernel = native[launch_grid](*args, **kwargs)
                        save_compiled(kernel, scope + "_production")
                        return kernel
                    return launch

            backing = torch.full((pad,), float("nan"), dtype=a.dtype, device=a.device)
            out = backing[::3]
            with monkeypatch.context() as patch:
                patch.setattr(_hcu_probe_kernels, native_name, Capture())
                for repetition in range(1 if _MIXED_QUICK_MODE else 8):
                    for timing in (False, True):
                        actual, meta = spmv_mod.flagsparse_spmv_csr_run(
                            prepared, x, out=out, timing=timing, return_meta=True)
                        host = actual.cpu()
                        result["full"].append(dict(repetition=repetition, timing=timing,
                            row35=host[35].item(), matches=torch.equal(host, expected)))
                        assert meta["atomic_memory_scope"] == scope
                assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()

            # The wrapper invokes the same native JIT body, with no replacement math.
            partial = torch.zeros((grid, pad), dtype=a.dtype, device=a.device)
            kernel = _hcu_merge_writeback_probe[(grid,)](
                a, i, p, x, partial, m, z, 3, 3, PAD=pad, MODE=0, ALG=algorithm, SCOPE=scope,
                num_warps=1, num_stages=1, enable_fp_fusion=False)
            save_compiled(kernel, scope + "_isolated")
            host = partial[:, ::3].cpu()
            result["isolated"] = dict(row35=host[:, 35].tolist(), expected_row35=pieces,
                pieces_match=host[:, 35].tolist() == pieces,
                sum_matches=torch.equal(host.sum(0), expected))
            result["serialized"] = []
            for order in ((1, 2), (2, 1)):
                out.zero_()
                for mode in order:
                    kernel = _hcu_merge_writeback_probe[(grid,)](
                        a, i, p, x, out, m, z, 3, 3, PAD=pad, MODE=mode, ALG=algorithm, SCOPE=scope,
                        num_warps=1, num_stages=1, enable_fp_fusion=False)
                    save_compiled(kernel, f"{scope}_stage{mode}")
                host = out.cpu()
                result["serialized"].append(dict(order=order, row35=host[35].item(),
                                                 matches=torch.equal(host, expected)))
            if not all(r["matches"] for r in result["full"]):
                failures.append(f"{scope}: production output")
            if not result["isolated"]["pieces_match"] or not result["isolated"]["sum_matches"]:
                failures.append(f"{scope}: isolated probe output")
            if not all(r["matches"] for r in result["serialized"]):
                failures.append(f"{scope}: serialized probe output")
            if scope == "sys":
                opcodes = compiled_info["sys_production"].get("atomic_instructions", [])
                if any(op.startswith("buffer_atomic_add_f") for op in opcodes):
                    failures.append("system-scope unexpectedly lowered to buffer floating atomic")
                if not any(op.startswith(("global_atomic_", "flat_atomic_")) for op in opcodes):
                    failures.append("global atomic machine-code evidence missing")
    finally:
        original = reports.get("gpu", {})
        if not original.get("full") or "serialized" not in original:
            stage = "incomplete"
        elif all(r["matches"] for r in original["full"]):
            stage = "original_failure_not_reproduced"
        elif not original["isolated"]["pieces_match"] or not original["isolated"]["sum_matches"]:
            stage = "isolated_probe_also_incorrect"
        elif not all(r["matches"] for r in original["serialized"]):
            stage = "serialized_probe_also_incorrect"
        else:
            stage = "original_fails_isolated_and_serialized_probes_pass"
        report = dict(algorithm=algorithm, original_failure_stage=stage,
                      root_cause_confirmed=False,
                      scope_results=reports, compiled=compiled_info, failures=failures)
        (destination / "writeback.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        record_property("hcu_writeback_report", json.dumps(report, sort_keys=True))
        record_property("hcu_writeback_artifact_dir", str(destination))
    assert not failures, f"{failures}; details and actual kernel IR: {destination}"


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", _WINDOW_MERGE_TYPES[:6])
@pytest.mark.parametrize("alg,strategy", [
    pytest.param("csr_merge_classified_atomic", "cta_segmented_scan", id="classified-scan"),
    pytest.param("csr_merge_classified_atomic", "strip_atomics", id="classified-strip"),
    pytest.param("csr_merge_smem_atomic", "smem", id="tle-smem"),
])
@pytest.mark.parametrize("strips,events", [
    pytest.param(64, 4, id="q256-c64-l4"),
    pytest.param(64, 2, id="q128-c64-l2"),
    pytest.param(32, 4, id="q128-c32-l4"),
    pytest.param(32, 2, id="q64-c32-l2"),
])
@pytest.mark.parametrize("warps", [pytest.param(1, id="w1"), pytest.param(2, id="w2")])
@pytest.mark.parametrize("fast", [pytest.param(True, id="fast-on"), pytest.param(False, id="fast-off")])
def test_spmv_csr_hcu_merge_block_sweep(dtype, output_dtype, alg, strategy,
                                      strips, events, warps, fast, record_property):
    """Compare production HCU merge routes at fixed inputs and precision.

    These are compilation and repeated accuracy checks, not performance samples.
    Failures remain failures so every launch geometry can be compared in JUnit.
    """
    caps = spmv_mod._spmv_backend_caps(accelerator_device())
    if not spmv_mod._csr_config.is_hcu_caps(caps):
        pytest.skip("HCU wave64 block-size diagnostic")
    config = dict(strips_per_program=strips, events_per_strip=events,
                  num_warps=warps, single_row_fastpath=fast)
    if alg == "csr_merge_classified_atomic":
        config["hcu_fragment_merge"] = strategy
    lengths = [0] * 17 + [1, 2, 3, 4, 7, 8, 9, 31, 63, 64, 127, 128,
                           255, 256, 257, 2049, 0, 1]
    if not _MIXED_QUICK_MODE:
        lengths += [65537] + [0] * 129 + [1, 257, 0, 1]
    repetitions = 1 if _MIXED_QUICK_MODE else 3
    case = dict(algorithm=alg, strategy=strategy, mode="quick" if _MIXED_QUICK_MODE else "normal",
                config=config, single_row_fastpath=fast, events_per_program=strips * events,
                threads_per_program=warps * caps.subgroup_width,
                a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype),
                index_dtype="int32", indptr_dtype="int32", op="non", x_stride=3, y_stride=3,
                backend=caps.backend, compiler_backend=caps.compiler_backend, arch=caps.arch,
                subgroup_width=caps.subgroup_width, shape=[len(lengths), 19],
                nnz=sum(lengths), longest_row=max(lengths), repetitions=repetitions)
    record_property("block_sweep_case", json.dumps(case, sort_keys=True))
    reason = spmv_mod._csr_config.abc_tle_reason(alg, backend=spmv_mod._backend_name())
    if reason:
        pytest.skip(reason)

    a, i, p, _, shape = _native_case(lengths, dtype, torch.int32, torch.int32, n=19)
    a.copy_(((torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16).to(dtype))
    x_storage = torch.empty(shape[1] * 3, dtype=dtype, device=a.device)
    x = x_storage[::3]
    x.copy_(((torch.arange(shape[1], device=a.device) % 5 - 2).float() / 8).to(dtype))
    backing = torch.full((shape[0] * 3,), float("nan"), dtype=output_dtype, device=a.device)
    out = backing[::3]
    originals = [value.clone() for value in (a, i, p, x)]
    prepared = _new_prepared(a, i, p, shape, alg, config=config)
    record_property("block_sweep_resolved", json.dumps(prepared.config, sort_keys=True))
    assert prepared.config["strips_per_program"] == strips
    assert prepared.config["events_per_strip"] == events and prepared.config["num_warps"] == warps
    assert prepared.config["single_row_fastpath"] is fast
    expected = golden_csr(a.double(), i, p, x.double(), shape, "non").to(output_dtype)
    # Products are multiples of 1/128 and even the longest row's sum of
    # absolute products is exactly representable in the accumulation dtype.
    # Compare the final cast exactly so low-precision tolerances cannot hide
    # missing/duplicated atomic contributions in this diagnostic.
    rtol, atol = 0, 0
    runs = []
    try:
        for repetition in range(repetitions):
            for timing in (False, True):
                run = dict(repetition=repetition, timing=timing, status="ERROR")
                runs.append(run)
                out.fill_(float("nan"))
                actual, meta = spmv_mod.flagsparse_spmv_csr_run(
                    prepared, x, out=out, timing=timing, return_meta=True)
                run["fragment_merge_strategy"] = meta.get("fragment_merge_strategy")
                actual_host = actual.cpu()
                mismatch = (~torch.isclose(actual_host, expected, rtol=rtol, atol=atol)).nonzero().flatten()
                indices = mismatch[:8].tolist()
                run.update(mismatch_count=mismatch.numel(), indices=indices,
                           actual=actual_host[indices].tolist(), expected=expected[indices].tolist())
                if not _MIXED_QUICK_MODE:
                    run.update(long_row_actual=actual_host[35].item(), long_row_expected=expected[35].item())
                run["status"] = "FAIL"
                try:
                    torch.testing.assert_close(actual_host, expected, rtol=rtol, atol=atol)
                    assert actual is out and meta["alg_resolved"] == alg
                    assert meta["execution_path"] == "native_" + alg
                    if alg == "csr_merge_classified_atomic":
                        assert meta["fragment_merge_strategy"] == strategy
                    assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
                    for value, original in zip((a, i, p, x), originals):
                        torch.testing.assert_close(value, original, rtol=0, atol=0)
                except AssertionError as exc:
                    # Preserve repeated failures/successes of the same launch
                    # shape, instead of hiding intermittent errors after run 1.
                    run.update(error_type=type(exc).__name__, error=str(exc)[:2000])
                else:
                    run["status"] = "PASS"
    except Exception as exc:
        if runs:
            runs[-1].update(error_type=type(exc).__name__, error=str(exc)[:2000])
        raise
    finally:
        record_property("block_sweep_runs", json.dumps(runs, sort_keys=True))
    failed = sum(run["status"] != "PASS" for run in runs)
    if failed:
        pytest.fail(f"{failed}/{len(runs)} block-sweep runs failed; see block_sweep_runs JUnit property")


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", [pytest.param(a, id="abc_" + spmv_mod.get_spmv_csr_algorithm_spec(a)["compiler_tier"].lower() + "-" + a) for a in spmv_mod._csr_config.ABC_ALGORITHMS])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["mixed-f16", "mixed-bf16"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_csr_abc_wide_output(alg, dtype, op, record_property):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    reason = spmv_mod._csr_config.abc_tle_reason(alg, backend=spmv_mod._backend_name())
    if reason:
        pytest.skip(reason)
    if spmv_mod._backend_name() not in spmv_mod.get_spmv_csr_algorithm_spec(alg)["backends"]:
        pytest.skip("ABC backend profile unavailable")
    a, i, p, x, shape = _native_case([2, 0, 33], dtype, torch.int64, torch.int32, n=3)
    increment = 2.0 ** (-12 if dtype == torch.float16 else -8)
    a.zero_(); i.zero_(); x.fill_(1)
    a[0], a[1], a[2], a[3] = 1, increment, 1, increment
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype="torch.float32",
                           compute_dtype="float32", opA=op, opB="non").items():
        record_property(key, value)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, op=op)
        actual = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=torch.float32)
        expected = golden_csr(a.double(), i, p, x.double(), shape, op).float()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        assert bool((actual != actual.to(dtype).float()).any())
        with pytest.raises(ValueError, match="out"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=actual, out_dtype=dtype)
        if alg in spmv_mod._csr_config.ABC_ATOMIC_ALGORITHMS:
            limited = _new_prepared(a, i, p, shape, alg, op=op, config=dict(workspace_limit_bytes=1))
            with pytest.raises(ValueError, match="workspace"):
                spmv_mod.flagsparse_spmv_csr_run(limited, x)  # half output needs FP32 scratch
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", [pytest.param(a, id="abc_" + spmv_mod.get_spmv_csr_algorithm_spec(a)["compiler_tier"].lower() + "-" + a) for a in spmv_mod._csr_config.ABC_ALGORITHMS])
@pytest.mark.parametrize("dtype,output_dtype", _WINDOW_MERGE_TYPES)
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_csr_abc_index_fallback(alg, dtype, output_dtype, op, monkeypatch):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    reason = spmv_mod._csr_config.abc_tle_reason(alg, backend=spmv_mod._backend_name())
    if reason:
        pytest.skip(reason)
    if spmv_mod._backend_name() not in spmv_mod.get_spmv_csr_algorithm_spec(alg)["backends"]:
        pytest.skip("ABC backend profile unavailable")
    a, i, p, _, shape = _native_case([0, 7, 65], dtype, torch.int64, torch.int64, n=19)
    x = torch.full((shape[1] if op == "non" else shape[0],), .25, dtype=dtype, device=a.device)
    a.fill_(.125)
    outer = shape[0] if op == "non" else shape[1]
    out = torch.empty(2 * outer, dtype=output_dtype, device=a.device)[::2]
    original = kernels.run_abc
    def require_i32(route, vector, output, timing, phase):
        if route.kernel_indices.dtype == torch.int64:
            raise RuntimeError("unsupported int64 kernel indices")
        assert route.alg == alg and route.config == prepared.config
        assert route.compiler_environment == prepared.compiler_environment
        assert route.thread_layout is prepared.thread_layout
        assert route.original_inputs is prepared.original_inputs
        assert output is out and output.dtype == output_dtype
        return original(route, vector, output, timing, phase)
    monkeypatch.setattr(kernels, "run_abc", require_i32)
    try:
        prepared = _new_prepared(a, i, p, shape, alg, op=op)
        result, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True)
        assert result is out and meta["alg_resolved"] == alg and meta["index_fallback_applied"]
        ref_type = torch.complex128 if dtype.is_complex else torch.float64
        expected = golden_csr(a.to(ref_type), i, p, x.to(ref_type), shape, op).to(output_dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        prepared.index_fallback_policy = "strict"
        with pytest.raises(RuntimeError, match="unsupported int64"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", [pytest.param(a, id="abc-" + a) for a in spmv_mod._csr_config.ABC_ALGORITHMS])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["regular-f32", "mixed-f16"])
def test_spmv_csr_compiler_metadata_rebind(alg, dtype):
    from copy import copy
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    reason = spmv_mod._csr_config.abc_tle_reason(alg, backend=spmv_mod._backend_name())
    if reason:
        pytest.skip(reason)
    if spmv_mod._backend_name() not in spmv_mod.get_spmv_csr_algorithm_spec(alg)["backends"]:
        pytest.skip("compiler candidate backend profile unavailable")
    a, i, p, _, shape = _native_case([0, 3, 7], dtype, torch.int64, torch.int64, n=11)
    try:
        prepared = _new_prepared(a, i, p, shape, alg)
        environment, layout = dict(prepared.compiler_environment), prepared.thread_layout
        old_config = dict(prepared.config)
        legacy = spmv_mod._configure_spmv_route(copy(prepared), "row_vector")
        assert legacy.compiler_environment == {} and legacy.thread_layout is None
        assert prepared.compiler_environment == environment and prepared.thread_layout is layout
        assert prepared.config == old_config and prepared.alg == alg
        rebound = spmv_mod._configure_spmv_route(copy(legacy), alg)
        assert rebound.compiler_environment == environment and rebound.config == old_config
        fallback = spmv_mod._spmv_prepared_with_int32_indices(prepared, "unsupported int64 kernel indices")
        assert fallback.compiler_environment == environment
        assert fallback.compiler_environment is not prepared.compiler_environment
        assert fallback.thread_layout is layout
        assert fallback.original_inputs is prepared.original_inputs
        if alg in ("csr_vector_layout_reduce", "csr_static_layout_reduce"):
            implicit = spmv_mod._configure_spmv_route(copy(prepared), alg, {"layout_mode": "compiler"})
            assert implicit.thread_layout is None and prepared.thread_layout is layout
            explicit = spmv_mod._configure_spmv_route(copy(implicit), alg, {"layout_mode": "explicit"})
            assert explicit.thread_layout is not None
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["regular-f32", "regular-f64"])
def test_spmv_csr_abc_b_shared_exchange(dtype):
    """Different producer/consumer indices across warps, including buffer reuse."""
    import triton
    import triton.language as tl
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    caps = spmv_mod._spmv_backend_caps(accelerator_device())
    if caps.backend not in ("cuda", "rocm"):
        pytest.skip("TLE shared exchange requires CUDA or HCU")
    try:
        kernels.prepare_compiler_environment("csr_rowwindow_smem_reduce",
                                             caps=caps if caps.backend == "rocm" else None)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    import triton.experimental.tle.language as tle

    @triton.jit
    def exchange(Y, FP64: tl.constexpr):
        if FP64:
            buf = tle.gpu.alloc([256], tl.float64, scope=tle.gpu.smem, nv_mma_shared_layout=False)
        else:
            buf = tle.gpu.alloc([256], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False)
        lane = tl.arange(0, 256)
        for iteration in range(3):
            tl.store(tle.gpu.local_ptr(buf, [lane]), lane + iteration * 1024)
            tl.debug_barrier()
            other = (lane * 17 + 53) % 256
            value = tl.load(tle.gpu.local_ptr(buf, [other]))
            tl.store(Y + iteration * 256 + lane, value)
            tl.debug_barrier()
    result = torch.empty(3 * 256, dtype=dtype, device=accelerator_device())
    exchange[(1,)](result, dtype == torch.float64, num_warps=4, num_stages=1)
    expected = torch.cat([((torch.arange(256) * 17 + 53) % 256) + k * 1024 for k in range(3)]).to(dtype)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


_ALPHA_CSR_ROUTES = _csr_mark_raw(tuple(
    (alg, op) for alg in spmv_mod._csr_config.ALPHA_ALGORITHMS
    for op in spmv_mod.get_spmv_csr_algorithm_spec(alg)["ops"]
))

_CUDA_FP32_FP64 = pytest.param(
    torch.float32, torch.float64, id="mixed-f32-f64",
    marks=pytest.mark.skipif(spmv_mod._backend_name() != "cuda", reason="FP32 to FP64 requires CUDA"),
)
_CUDA_FP32_WIDE = pytest.param(
    torch.float32, id="mixed-f32-f64",
    marks=pytest.mark.skipif(spmv_mod._backend_name() != "cuda", reason="FP32 to FP64 requires CUDA"),
)


def _raw_fp64_sum_inputs(a, ptr, x):
    """Exact dyadic sums retain low bits that a final FP32-to-FP64 cast loses."""
    a.fill_(2.0 ** -30)
    nonempty = ptr[1:] > ptr[:-1]
    a[ptr[:-1][nonempty].long()] = 1
    x.fill_(1)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _csr_mark_raw((
    "csr_owner_selective_tle_atomic", "csr_owner_selective_raw_atomic",
    "csr_alpha_vector_raw", "csr_alpha_partition_raw",
)))
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.float16, torch.float32, id="mixed-f16-f32"),
    pytest.param(torch.bfloat16, torch.float32, id="mixed-bf16-f32"),
    pytest.param(torch.float64, torch.float64, id="regular-f64"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
])
def test_spmv_csr_alpha_hcu_wave64(alg, dtype, output_dtype, record_property):
    """Production kernels: upper-half lanes, partial waves, long-row carry."""
    from tests.pytest.param_shapes import QUICK_MODE
    caps = spmv_mod._spmv_backend_caps(accelerator_device())
    if not spmv_mod._csr_config.is_hcu_caps(caps):
        pytest.skip("HCU wave64 boundary coverage")
    records = []
    for lengths in ([33] * 133,
                    [31, 1, 1, 30, 1, 1, 0, 63, 64, 65, 127, 128, 129]
                    + [0] * 65 + [65537, 1, 0]):
        a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int64, torch.int32, n=7)
        a.fill_(1 / 16)
        x.fill_(1 / 8)
        expected = torch.tensor(lengths, dtype=torch.float64, device=a.device).div(128).to(output_dtype)
        for warps in ((1, 2) if QUICK_MODE else (1, 2, 4, 8)):
            if "selective" in alg:
                choices = [dict(nnz_per_warp=128, search_mode="predictive", flush_mode="selective")]
                if not QUICK_MODE:
                    choices += [dict(nnz_per_warp=256, search_mode="upper_bound", flush_mode="all")]
            else:
                choices = [dict(lanes_per_row=v) for v in (0, 32, 64)]
            for extra in choices:
                cfg = dict(num_warps=warps, **extra)
                route = _new_prepared(a, col, ptr, shape, alg, config=cfg)
                # Exact dyadic products: any discrepancy is not justified by
                # floating-point reassociation. Repeat to expose stale state.
                for _ in range(2):
                    actual, meta = spmv_mod.flagsparse_spmv_csr_run(
                        route, x, out_dtype=output_dtype, return_meta=True)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                records.append(dict(config=meta["config"], nnz=a.numel(),
                    raw_tile_capacity=meta.get("raw_tile_capacity"),
                    raw_shared_capacity_bytes=meta.get("raw_shared_capacity_bytes"),
                    raw_cache_key=meta.get("raw_cache_key")))
    record_property("hcu_wave64_cases", records)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", _ALPHA_CSR_ROUTES)
@pytest.mark.parametrize("dtype,output_dtype", [
    _CUDA_FP32_FP64,
    pytest.param(torch.float16, torch.float16, id="mixed-f16-f16"),
    pytest.param(torch.float16, torch.float32, id="mixed-f16-f32"),
    pytest.param(torch.bfloat16, torch.bfloat16, id="mixed-bf16-bf16"),
    pytest.param(torch.bfloat16, torch.float32, id="mixed-bf16-f32"),
    pytest.param(torch.float32, torch.float32, id="regular-f32"),
    pytest.param(torch.float64, torch.float64, id="regular-f64"),
    pytest.param(torch.complex64, torch.complex64, id="regular-c64"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
])
def test_spmv_csr_alpha_csr_native(alg, op, dtype, output_dtype, monkeypatch, record_property, request):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from tests.pytest.param_shapes import QUICK_MODE

    def forbidden(*args, **kwargs):
        raise AssertionError("Alpha family silently entered an old computation")

    for name in ("run_abc", "run_portfolio", "run_nonraw_spmv", "run_window_or_merge", "compute"):
        monkeypatch.setattr(kernels, name, forbidden)
    pairs = [(torch.int64, torch.int32)] if QUICK_MODE else list(itertools.product(
        (torch.int32, torch.int64), repeat=2))
    for col_type, ptr_type in pairs:
        lengths = [0, 1, 5, 2, 31, 32, 33, 0, 63, 65, 127, 129, 255, 256, 257, 1025, 0]
        if not QUICK_MODE:
            lengths += [0] * 513 + [8193, 1, 257, 0]
        a, col, ptr, _, shape = _native_case(lengths, dtype, col_type, ptr_type, n=23)
        values = (torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16
        a.copy_((torch.complex(values, values.flip(0) / 2) if dtype.is_complex else values).to(dtype))
        inner, outer = (shape[1], shape[0]) if op == "non" else (shape[0], shape[1])
        backing = torch.zeros(inner * 3, dtype=dtype, device=a.device)
        x = backing[::3]
        v = (torch.arange(inner, device=a.device) % 5 - 2).float() / 8
        x.copy_((torch.complex(v, v.flip(0) + .25) if dtype.is_complex else v).to(dtype))
        if dtype == torch.float32 and output_dtype == torch.float64:
            _raw_fp64_sum_inputs(a, ptr, x)
        before = [t.clone() for t in (a, col, ptr, x)]
        storage = torch.full((outer * 3,), float("nan"), dtype=output_dtype, device=a.device)
        out = storage[::3]
        route = _new_prepared(a, col, ptr, shape, alg, op=op, request=request)
        ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
        expected = golden_csr(a.to(ref_dtype), col, ptr, x.to(ref_dtype), shape, op).to(output_dtype)
        rtol, atol = close_tolerances(output_dtype)
        if dtype == torch.float32 and output_dtype == torch.float64:
            rtol = atol = 0
            assert not torch.equal(expected, expected.float().double())
        for timing in (False, True):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(route, x, out=out, timing=timing, return_meta=True)
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
            assert actual is out and meta["alg_resolved"] == alg
            assert meta["ms"] == meta["process_cpu_ms"] + meta["gpu_ms"]
            assert meta["process_cpu_ms"] == 0 and meta["y_stride"] == (3,)
            assert meta["uses_tle_raw"] == (alg in spmv_mod._csr_config.ALPHA_MODES)
            assert meta["compute_dtype"] == spmv_mod.get_spmv_csr_algorithm_spec(alg)["compute_dtype_by_input"][str(dtype).removeprefix("torch.")]
            assert meta["output_dtype"] == str(output_dtype).removeprefix("torch.")
        high = spmv_mod.flagsparse_spmv_csr(a, col, ptr, x, shape, alg=alg, op=op, out_dtype=output_dtype)
        torch.testing.assert_close(high, out, rtol=rtol, atol=atol)
        for original, saved in zip((a, col, ptr, x), before):
            assert torch.equal(original, saved)
        record_property("alpha_contract", dict(algorithm=alg, op=op, a_dtype=str(dtype),
            rhs_dtype=str(dtype), compute_dtype=meta["compute_dtype"], output_dtype=str(output_dtype),
            implementation=meta["execution_path"], config=meta["config"]))
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           compute_dtype=meta["compute_dtype"], output_dtype=str(output_dtype),
                           opA=op, opB="non").items():
        record_property(key, value)


_ALPHA_VARIANTS = [
    ("csr_alpha_scalar_raw", {"unroll": v}) for v in (1, 2, 4, 8)
] + [
    ("csr_alpha_vector_raw", {"lanes_per_row": v, "aligned": aligned})
    for v in (2, 8, 32) for aligned in (False, True)
] + [
    (name, {"search_mode": search, "flush_mode": flush})
    for name in ("csr_owner_selective_raw_atomic", "csr_owner_selective_tle_atomic")
    for search in ("upper_bound", "predictive") for flush in ("all", "selective")
] + [
    (name, {"reducer": reducer, "lanes_per_row": v})
    for name in ("csr_alpha_line_raw", "csr_alpha_flat_raw", "csr_alpha_adaptive_raw")
    for reducer, v in (("direct", 1), ("vector", 4), ("coalesced", 8))
] + [
    ("csr_alpha_partition_raw", {"grid_blocks": 32}),
    ("csr_alpha_merge_atomic_raw", {"events_per_thread": 4}),
    ("csr_alpha_merge_boundary_raw", {"events_per_thread": 4, "workspace_limit_bytes": 4096}),
    ("csr_alpha_bucket_raw", {"long_threshold": 256, "segment_nnz": 256}),
    ("csr_owner_selective_tle_atomic", {"layout_mode": "compiler"}),
]


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,config", _csr_mark_raw(tuple(_ALPHA_VARIANTS)))
@pytest.mark.parametrize("dtype,output_dtype", [
    _CUDA_FP32_FP64,
    pytest.param(torch.float16, torch.float32, id="mixed-f16-f32"),
    pytest.param(torch.bfloat16, torch.float32, id="mixed-bf16-f32"),
    pytest.param(torch.float64, torch.float64, id="regular-f64"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
])
def test_spmv_csr_alpha_csr_variants(alg, config, dtype, output_dtype, request):
    # A,B,B,B -> B,B,C,C, empty row gaps, tile/event exact boundaries,
    # single long row, row-window tails and forced boundary batches.
    lengths = [1, 5, 2, 0, 32, 0, 256, 33] + [0] * 35 + [4097, 1, 0]
    a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int32, torch.int64, n=7)
    a.fill_(1 / 16)
    x.fill_(1 / 8)
    if dtype == torch.float32 and output_dtype == torch.float64:
        _raw_fp64_sum_inputs(a, ptr, x)
    cfg = dict(config)
    if alg == "csr_alpha_merge_boundary_raw":
        # One resident CTA plus output, with several batches for this input.
        comp = 16 if dtype == torch.complex128 else 8 if output_dtype == torch.float64 else 4
        cfg["workspace_limit_bytes"] = 2 * comp
    route = _new_prepared(a, col, ptr, shape, alg, config=cfg, request=request)
    actual, meta = spmv_mod.flagsparse_spmv_csr_run(route, x, out_dtype=output_dtype, return_meta=True)
    ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
    expected = golden_csr(a.to(ref_dtype), col, ptr, x.to(ref_dtype), shape, "non").to(output_dtype)
    rtol, atol = close_tolerances(output_dtype)
    if dtype == torch.float32 and output_dtype == torch.float64:
        rtol = atol = 0
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
    if dtype == torch.float32 and output_dtype == torch.float64:
        assert meta["compute_dtype"] == meta["output_dtype"] == "float64"
        assert not torch.equal(expected, expected.float().double())
    if alg == "csr_alpha_merge_boundary_raw":
        assert meta["boundary_batches"] > 1
        assert meta["workspace_peak_bytes"] <= cfg["workspace_limit_bytes"]


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,op", _ALPHA_CSR_ROUTES)
@pytest.mark.parametrize("dtype", [pytest.param(torch.float16, id="mixed-f16"),
                                   pytest.param(torch.bfloat16, id="mixed-bf16"), _CUDA_FP32_WIDE])
def test_spmv_csr_alpha_csr_wide_and_empty(alg, op, dtype, request):
    device = accelerator_device()
    wide_dtype = torch.float64 if dtype == torch.float32 else torch.float32
    delta = 2 ** ({torch.float16: -11, torch.bfloat16: -9, torch.float32: -30}[dtype])
    data = torch.zeros(2049, dtype=dtype, device=device)
    data[0], data[-1] = 1, delta
    if op != "non":
        shape = (2049, 1)
        ptr = torch.arange(2050, dtype=torch.int64, device=device)
        col = torch.zeros(2049, dtype=torch.int32, device=device)
        x = torch.ones(2049, dtype=dtype, device=device)
    else:
        shape = (1, 2)
        ptr = torch.tensor([0, 2049], dtype=torch.int64, device=device)
        col = torch.zeros(2049, dtype=torch.int32, device=device)
        col[-1] = 1
        x = torch.ones(2, dtype=dtype, device=device)
    route = _new_prepared(data, col, ptr, shape, alg, op=op, request=request)
    actual = spmv_mod.flagsparse_spmv_csr_run(route, x, out_dtype=wide_dtype)
    expected = torch.tensor([1 + delta], dtype=wide_dtype, device=device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, actual.to(dtype).to(wide_dtype))
    for shape in ((0, 7), (7, 0), (7, 5)):
        a = torch.empty(0, dtype=dtype, device=device)
        col = torch.empty(0, dtype=torch.int32, device=device)
        ptr = torch.zeros(shape[0] + 1, dtype=torch.int64, device=device)
        inner, outer = shape[::-1] if op == "non" else shape
        x = torch.ones(inner, dtype=dtype, device=device)
        route = _new_prepared(a, col, ptr, shape, alg, op=op, request=request)
        for output_dtype in (dtype, wide_dtype):
            storage = torch.full((outer * 3,), float("nan"), dtype=output_dtype, device=device)
            out = storage[::3]
            actual = spmv_mod.flagsparse_spmv_csr_run(route, x, out=out)
            assert actual is out
            torch.testing.assert_close(actual, torch.zeros_like(out), rtol=0, atol=0)


@pytest.mark.spmv_csr
@pytest.mark.tle_raw
@pytest.mark.parametrize("alg,config,lengths", (
    ("csr_alpha_line_raw", {"rows_per_window": 16, "block_nnz": 128,
                            "lanes_per_row": 8, "reducer": "coalesced"},
     [0, 129, 1, 511, 0, 7, 1025, 2] * 2 + [3]),
    ("csr_alpha_flat_raw", {"block_nnz": 128, "lanes_per_row": 8, "reducer": "coalesced"},
     [1] + [0] * 1025 + [127, 0, 129, 1]),
    ("csr_alpha_adaptive_raw", {"rows_per_window": 16, "block_nnz": 128,
                                "lanes_per_row": 8, "reducer": "coalesced"},
     [1, 2, 128, 1, 3, 129, 127, 128, 0, 1025, 2, 1, 128, 2, 5, 257, 1]),
    ("csr_alpha_bucket_raw", {"short_threshold": 4, "long_threshold": 256,
                              "segment_nnz": 256},
     [0, 1, 3, 4, 255, 256, 257, 1025, 0]),
), ids=("line-multiple-rounds", "flat-empty-row-span", "adaptive-arena-reuse", "bucket-whole-row"))
@pytest.mark.parametrize("dtype,output_dtype", [
    _CUDA_FP32_FP64,
    pytest.param(torch.float16, torch.float16, id="mixed-f16-f16"),
    pytest.param(torch.float16, torch.float32, id="mixed-f16-f32"),
    pytest.param(torch.bfloat16, torch.bfloat16, id="mixed-bf16-bf16"),
    pytest.param(torch.bfloat16, torch.float32, id="mixed-bf16-f32"),
    pytest.param(torch.float64, torch.float64, id="regular-f64"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
])
def test_spmv_csr_alpha_csr_shared_lifecycle(alg, config, lengths, dtype, output_dtype, request):
    # Exercise repeated producer rounds, cross-warp output compaction, many
    # empty-row strips and reuse of the same arena by different row-blocks.
    a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int64, torch.int32, n=7)
    a.fill_(complex(1 / 16, 1 / 32) if dtype.is_complex else 1 / 16)
    x.fill_(complex(1 / 8, -1 / 16) if dtype.is_complex else 1 / 8)
    if dtype == torch.float32 and output_dtype == torch.float64:
        _raw_fp64_sum_inputs(a, ptr, x)
    route = _new_prepared(a, col, ptr, shape, alg, config=config, request=request)
    ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
    expected = golden_csr(a.to(ref_dtype), col, ptr, x.to(ref_dtype), shape, "non").to(output_dtype)
    storage = torch.full((shape[0] * 3,), float("nan"), dtype=output_dtype, device=a.device)
    out = storage[::3]
    rtol, atol = close_tolerances(output_dtype)
    if dtype == torch.float32 and output_dtype == torch.float64:
        rtol = atol = 0
    for _ in range(3):
        out.fill_(float("nan"))
        result, meta = spmv_mod.flagsparse_spmv_csr_run(route, x, out=out, return_meta=True)
        assert result is out
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
    if dtype == torch.float32 and output_dtype == torch.float64:
        assert meta["compute_dtype"] == meta["output_dtype"] == "float64"
        assert not torch.equal(expected, expected.float().double())
    if alg in ("csr_alpha_line_raw", "csr_alpha_bucket_raw"):
        assert not meta["floating_point_atomic"]
        assert meta["initialization"] == "kernel_writes_all_rows"
        assert meta["workspace_peak_bytes"] == 0
    if alg == "csr_alpha_bucket_raw":
        assert meta["long_task_kind"] == "whole_row"
        assert meta["long_task_count"] == sum(n > config["long_threshold"] for n in lengths)
    if alg == "csr_alpha_adaptive_raw":
        assert meta["long_task_kind"] == "segment"
        assert meta["long_task_count"] == sum((n + 127) // 128 for n in lengths if n > 128)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _csr_mark_raw(spmv_mod._csr_config.ALPHA_ALGORITHMS))
@pytest.mark.parametrize("dtype", [pytest.param(torch.float16, id="mixed-f16"),
                                   pytest.param(torch.bfloat16, id="mixed-bf16"), _CUDA_FP32_WIDE])
def test_spmv_csr_alpha_csr_wide_fallback(alg, dtype, monkeypatch, request):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels

    class InjectedIndexCompatibilityError(RuntimeError):
        pass

    a, col, ptr, x, shape = _native_case([2], dtype, torch.int64, torch.int64, n=1)
    wide_dtype = torch.float64 if dtype == torch.float32 else torch.float32
    delta = 2 ** ({torch.float16: -11, torch.bfloat16: -9, torch.float32: -30}[dtype])
    a.copy_(torch.tensor([1, delta], dtype=dtype, device=a.device))
    col.zero_()
    x.fill_(1)
    op = "conj" if alg == "csr_alpha_transpose_raw" else "non"
    prepared = _new_prepared(a, col, ptr, shape, alg, op=op, request=request)
    out = torch.full((3,), float("nan"), dtype=wide_dtype, device=a.device)[::3]
    original = kernels.run_alpha_spmv

    def require_i32(route, vector, output, timing, phase):
        assert route.alg == alg and route.config == prepared.config and route.op == prepared.op
        assert route.raw_function is prepared.raw_function
        assert route.thread_layout is prepared.thread_layout
        assert route.compiler_environment == prepared.compiler_environment
        assert output is out
        if route.kernel_indices.dtype == torch.int64:
            raise InjectedIndexCompatibilityError("unsupported int64 kernel indices")
        return original(route, vector, output, timing, phase)

    monkeypatch.setattr(kernels, "run_alpha_spmv", require_i32)
    actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True)
    assert actual is out and meta["index_fallback_applied"]
    torch.testing.assert_close(actual, a.to(wide_dtype).sum().reshape(1), rtol=0, atol=0)
    assert not torch.equal(actual, actual.to(dtype).to(wide_dtype))
    assert meta["compute_dtype"] == meta["output_dtype"] == str(wide_dtype).removeprefix("torch.")
    prepared.index_fallback_policy = "strict"
    with pytest.raises(InjectedIndexCompatibilityError, match="unsupported int64"):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)


_PORTFOLIO_CSR_ALGORITHMS = _csr_mark_raw((
    "csr_storage_layout_reduce", "csr_warp_private_reduce", "csr_cursor_stream_atomic",
))
_PORTFOLIO_CSR_TYPES = [
    pytest.param(torch.float16, torch.float16, id="mixed-f16-f16"),
    pytest.param(torch.float16, torch.float32, id="mixed-f16-f32"),
    pytest.param(torch.bfloat16, torch.bfloat16, id="mixed-bf16-bf16"),
    pytest.param(torch.bfloat16, torch.float32, id="mixed-bf16-f32"),
    pytest.param(torch.float32, torch.float32, id="regular-f32"),
    pytest.param(torch.float64, torch.float64, id="regular-f64"),
    pytest.param(torch.complex64, torch.complex64, id="regular-c64"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
]


def _portfolio_csr_prepare(a, col, ptr, shape, alg, request=None, **kwargs):
    policy = spmv_mod._csr_config
    reason = policy.portfolio_tle_reason(alg, backend=spmv_mod._backend_name())
    if reason:
        if (request is not None and spmv_mod._backend_name() == "cuda"
                and request.config.getoption("require_flagtree", default=False)
                and policy.algorithm_spec(alg).get("uses_tle_raw")):
            pytest.fail(f"Required CUDA TLE route {alg} is unavailable: {reason}")
        pytest.skip(reason)
    if spmv_mod._backend_name() not in policy.algorithm_spec(alg)["backends"]:
        pytest.skip("native CUDA portfolio profile unavailable")
    return _new_prepared(a, col, ptr, shape, alg, request=request, **kwargs)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _PORTFOLIO_CSR_ALGORITHMS)
@pytest.mark.parametrize("dtype,output_dtype", _PORTFOLIO_CSR_TYPES + [_CUDA_FP32_FP64])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_csr_portfolio_native(alg, dtype, output_dtype, op, monkeypatch, record_property, request):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from tests.pytest.param_shapes import QUICK_MODE

    def forbidden(*args, **kwargs):
        raise AssertionError("independent portfolio route entered an old kernel/plan")

    for name in ("run_abc", "build_plan", "run_nnz_local_reduce", "run_window_or_merge"):
        monkeypatch.setattr(kernels, name, forbidden)
    pairs = [(torch.int64, torch.int32)] if QUICK_MODE else list(itertools.product(
        (torch.int32, torch.int64), repeat=2))
    lengths = [0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1025, 0]
    if not QUICK_MODE:
        lengths += [0] * 257 + [8193, 1, 0, 2]
    for col_dtype, ptr_dtype in pairs:
        a, col, ptr, _, shape = _native_case(lengths, dtype, col_dtype, ptr_dtype, n=19)
        # Dyadic values isolate indexing/collective defects from oracle rounding.
        ar = (torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16
        a.copy_((torch.complex(ar, ar.flip(0) / 2) if dtype.is_complex else ar).to(dtype))
        inner, outer = (shape[1], shape[0]) if op == "non" else (shape[0], shape[1])
        storage = torch.empty(inner * 3, dtype=dtype, device=a.device)
        x = storage[::3]
        xr = (torch.arange(inner, device=a.device) % 5 - 2).float() / 8
        x.copy_((torch.complex(xr, xr.flip(0) / 2 + .25) if dtype.is_complex else xr).to(dtype))
        if dtype == torch.float32 and output_dtype == torch.float64:
            _raw_fp64_sum_inputs(a, ptr, x)
        originals = [t.clone() for t in (a, col, ptr, x)]
        backing = torch.full((outer * 3,), float("nan"), dtype=output_dtype, device=a.device)
        out = backing[::3]
        prepared = _portfolio_csr_prepare(a, col, ptr, shape, alg, op=op, request=request)
        rtol, atol = close_tolerances(output_dtype)
        reference_dtype = torch.complex128 if dtype.is_complex else torch.float64
        expected = golden_csr(a.to(reference_dtype), col, ptr, x.to(reference_dtype), shape, op).to(output_dtype)
        if dtype == torch.float32 and output_dtype == torch.float64:
            rtol = atol = 0
            assert not torch.equal(expected, expected.float().double())
        for timing in (False, True):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, timing=timing, return_meta=True)
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
            assert actual is out and meta["alg_resolved"] == alg
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert meta["process_cpu_ms"] == 0 and meta["descriptor_peak_bytes"] == 0
            assert meta["y_stride"] == (3,)
            assert meta["output_dtype"] == str(output_dtype).removeprefix("torch.")
            assert meta["plan_strategy"] == "no_runtime_plan"
            assert meta["transpose_strategy"] == ("none" if op == "non" else "per_run_csr_rebuild")
        high = spmv_mod.flagsparse_spmv_csr(a, col, ptr, x, shape, alg=alg, op=op, out_dtype=output_dtype)
        torch.testing.assert_close(high, out, rtol=rtol, atol=atol)
        with pytest.raises(ValueError, match="op"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, op="trans" if op == "non" else "non")
        with pytest.raises(ValueError):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, alg="row_vector")
        with pytest.raises(ValueError, match="overlap"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=a[:outer])
        assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
        for value, before in zip((a, col, ptr, x), originals):
            torch.testing.assert_close(value, before, rtol=0, atol=0)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype),
                           output_dtype=str(output_dtype), opA=op, opB="non").items():
        record_property(key, value)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _PORTFOLIO_CSR_ALGORITHMS)
@pytest.mark.parametrize("dtype", [pytest.param(torch.float16, id="mixed-f16"),
                                   pytest.param(torch.bfloat16, id="mixed-bf16"), _CUDA_FP32_WIDE])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_csr_portfolio_wide_fallback(alg, dtype, op, monkeypatch, record_property, request):
    from copy import copy
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels

    a, col, ptr, _, shape = _native_case([2], dtype, torch.int64, torch.int64, n=1)
    col.zero_()
    wide_dtype = torch.float64 if dtype == torch.float32 else torch.float32
    delta = 2 ** ({torch.float16: -12, torch.bfloat16: -8, torch.float32: -30}[dtype])
    a.copy_(torch.tensor([1, delta], dtype=dtype, device=a.device))
    x = torch.ones(1, dtype=dtype, device=a.device)
    out = torch.full((3,), float("nan"), dtype=wide_dtype, device=a.device)[::3]
    prepared = _portfolio_csr_prepare(a, col, ptr, shape, alg, op=op, request=request)
    original = kernels.run_portfolio

    def require_i32(route, vector, output, timing, phase):
        assert route.alg == alg and route.config == prepared.config
        assert route.raw_function is prepared.raw_function
        assert route.thread_layout is prepared.thread_layout
        assert route.compiler_environment == prepared.compiler_environment
        assert output is out
        if route.kernel_indices.dtype == torch.int64:
            raise RuntimeError("unsupported int64 kernel indices")
        return original(route, vector, output, timing, phase)

    monkeypatch.setattr(kernels, "run_portfolio", require_i32)
    result, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True)
    expected = a.to(wide_dtype).sum().reshape(1)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert result is out and meta["index_fallback_applied"]
    assert not torch.equal(result, expected.to(dtype).to(wide_dtype))
    assert meta["compute_dtype"] == meta["output_dtype"] == str(wide_dtype).removeprefix("torch.")
    prepared.index_fallback_policy = "strict"
    with pytest.raises(RuntimeError, match="unsupported int64"):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)
    old = spmv_mod._configure_spmv_route(copy(prepared), "row_vector")
    assert old.raw_function is None and old.thread_layout is None and old.compiler_environment == {}
    assert prepared.alg == alg
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           compute_dtype=meta["compute_dtype"], output_dtype=str(wide_dtype), opA=op, opB="non").items():
        record_property(key, value)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,config", [
    ("csr_storage_layout_reduce", {"layout_mode": "compiler", "elements_per_lane": 1}),
    ("csr_storage_layout_reduce", {"layout_mode": "explicit", "elements_per_lane": 4}),
    pytest.param("csr_warp_private_reduce", {"num_warps": 2, "grid_blocks": 64}, marks=pytest.mark.tle_raw),
    pytest.param("csr_warp_private_reduce", {"num_warps": 8, "grid_blocks": 256}, marks=pytest.mark.tle_raw),
    pytest.param("csr_cursor_stream_atomic", {"nnz_per_warp": 128, "owner_reuse": False}, marks=pytest.mark.tle_raw),
    pytest.param("csr_cursor_stream_atomic", {"nnz_per_warp": 512, "flush_mode": "chunk"}, marks=pytest.mark.tle_raw),
])
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.float16, torch.float32, id="mixed-f16-f32"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
    _CUDA_FP32_FP64,
])
def test_spmv_csr_portfolio_config_and_empty(alg, config, dtype, output_dtype, record_property, request):
    for lengths, n in (([], 7), ([0] * 9, 0), ([0] * 9, 7), ([0, 1, 33, 512, 0, 513], 7)):
        a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int32, torch.int64, n=n)
        # Integer-valued products are exact even when half-output cancellation occurs.
        a.fill_(1)
        x.fill_(1)
        prepared = _portfolio_csr_prepare(a, col, ptr, shape, alg, config=config, request=request)
        result, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=output_dtype, return_meta=True)
        expected = torch.tensor(lengths, dtype=output_dtype, device=result.device)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert all(prepared.config[key] == value for key, value in config.items())
        assert meta["alg_resolved"] == alg
    record_property("algorithm", alg)
    record_property("config", config)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.bfloat16, torch.float32, id="mixed-bf16-f32"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
    _CUDA_FP32_FP64,
])
@pytest.mark.parametrize("flush_mode,expected_flushes", [("change", 1), ("chunk", 8)])
@pytest.mark.tle_raw
def test_spmv_csr_portfolio_diagnostic_counter_isolation(dtype, output_dtype, flush_mode, expected_flushes, request):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    a, col, ptr, x, shape = _native_case([256], dtype, torch.int32, torch.int32, n=1)
    a.fill_(1)
    x.fill_(1)
    plan = _portfolio_csr_prepare(a, col, ptr, shape, "csr_cursor_stream_atomic",
                                  config={"nnz_per_warp": 256, "flush_mode": flush_mode}, request=request)
    collected = []
    with kernels._portfolio_diagnostics(counter_hook=lambda tensor, label: collected.append((tensor, label))):
        diagnostic = spmv_mod.flagsparse_spmv_csr_run(plan, x, out_dtype=output_dtype)
    plain = spmv_mod.flagsparse_spmv_csr_run(plan, x, out_dtype=output_dtype)
    torch.testing.assert_close(plain, diagnostic, rtol=0, atol=0)
    assert len(collected) == 1 and collected[0][1] == "csr_stream"
    components = 2 if dtype.is_complex else 1
    wave = plan.backend_caps.subgroup_width
    chunks = 256 // wave
    expected_flushes = 1 if flush_mode == "change" else chunks
    assert collected[0][0].cpu().tolist() == [wave, chunks, expected_flushes, expected_flushes,
                                             expected_flushes * components, 256 - wave]
    assert kernels._portfolio_counter_hook is None
    with pytest.raises(RuntimeError, match="diagnostic sentinel"):
        with kernels._portfolio_diagnostics(counter_hook=lambda *args: None):
            raise RuntimeError("diagnostic sentinel")
    assert kernels._portfolio_counter_hook is None


_NONRAW_CSR_CASES = [
    pytest.param("csr_owner_state_stream_atomic", id="nonraw_owner"),
    pytest.param("csr_rowboundary_stream_reduce", id="nonraw_rowboundary"),
]


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,dtype,output_dtype", [
    pytest.param(alg, *case.values, id=f"{case.id}-{alg}",
                 marks=pytest.mark.tle_raw if spmv_mod.get_spmv_csr_algorithm_spec(alg).get("uses_tle_raw") else ())
    for alg in spmv_mod._csr_config.HCU_NON_VARIANTS
    for case in _PORTFOLIO_CSR_TYPES[:4 if alg in spmv_mod._csr_config.HCU_LOW_PRECISION else 6]
])
def test_spmv_csr_hcu_non_specialized(alg, dtype, output_dtype):
    """Short groups, a partial final group, empty rows and a many-CTA boundary run."""
    if not spmv_mod._csr_config.is_hcu_caps(spmv_mod._spmv_backend_caps(accelerator_device())):
        pytest.skip("HCU Non specialization")
    from tests.pytest.param_shapes import QUICK_MODE

    base = spmv_mod._csr_config.HCU_NON_VARIANTS[alg]
    registered = spmv_mod.list_spmv_csr_algorithms(
        op="non", backend="rocm", dtype=dtype, rhs_dtype=dtype, out_dtype=output_dtype)
    assert base in registered and alg in registered
    cases = [[0] * 16 + [5] * 1023 + [1, 0]]
    if not QUICK_MODE:
        cases.append([0, 1, 8, 9, 15, 16, 31, 32, 63, 64, 65, 257] * 32 + [0, 65537, 0] + [0] * 512)
        if alg in ("csr_alpha_vector_wave_raw", "csr_alpha_pair_raw"):
            # One elected owner, two owners (subgroup fallback) and a partial
            # final wave. Plenty of short rows keep the vector width below 64.
            cases.append([3, 513] + [1] * 254 + [512, 514] + [2] * 255 + [1025])
        if alg in ("csr_row_tile_dual", "csr_row_subgroup_dual", "csr_row_vector_packed"):
            cases.append([0, 1, 4, 5, 7, 9, 12, 13] * 7 + [3])
        if alg in ("csr_alpha_nnz_wave_raw", "csr_alpha_nnz_batch_raw"):
            cases.extend(([17, 1] + [0] * 4096 + [238, 255, 256, 257, 19], [0] * 41))
            if alg == "csr_alpha_nnz_batch_raw":
                cases.append([256] * 63 + [257, 0, 65537, 1, 1025, 0, 5])
                # With 256 entries per wave the first tile has run heads
                # 1, 5, ..., 125. Re-enter the long-run loop in both halves
                # of the tile, as in soc-LiveJournal1 and wikipedia-20070206.
                cases.append([1] + [512] * 32 + [255])
        if alg == "csr_row_register_tle":
            cases.extend(([0, 8, 12, 16, 17, 24, 31, 32] * 5 + [1], [0, 33, 0]))
        if alg in spmv_mod._csr_config.HCU_LOW_PRECISION:
            cases.extend(([0, 1, 2, 3, 4, 15, 16, 17, 33, 47] * 9 + [1], [65, 72, 0, 191, 32], [0] * 5))
    for index, lengths in enumerate(cases):
        a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int32,
                                             torch.int64 if index == 1 else torch.int32, n=127)
        if alg == "csr_alpha_pair_raw" and index == 2:
            a = torch.empty(a.numel() + 1, device=a.device, dtype=dtype)[1:]
            col = col.long()
        # Exact binary fractions distinguish missed lanes from tolerance effects.
        a.fill_(1 / 16)
        x.copy_(((torch.arange(127, device=x.device) % 7) - 3).to(dtype) / 8)
        prepared = _new_prepared(a, col, ptr, shape, alg)
        original = _new_prepared(a, col, ptr, shape, base)
        assert original.alg == base and prepared.alg == alg
        if alg not in spmv_mod._csr_config.HCU_LOW_PRECISION:
            assert prepared.config == original.config
        else:
            assert prepared.compiler_environment["hcu_variant_path"].startswith("pair_")
        assert not {"hcu_variant_base", "hcu_non_mode", "hcu_tile_steps", "hcu_single_window"}.intersection(
            original.compiler_environment)
        env = prepared.compiler_environment
        if alg == "csr_row_register_tle":
            assert bool(env.get("hcu_register_tile")) == (max(lengths) <= 32)
        if base == "csr_rowwindow_smem_reduce":
            assert bool(env.get("hcu_single_window")) == (max(lengths) == 5)
        if base in spmv_mod._csr_config.ALPHA_MODES:
            assert env["hcu_non_mode"] == spmv_mod._csr_config.ALPHA_MODES[base]
            assert env["raw_cache_key"] != original.compiler_environment["raw_cache_key"]
        products = x.cpu().double()[col.cpu().long()] / 16
        prefix = torch.cat((torch.zeros(1, dtype=torch.float64), products.cumsum(0)))
        offsets = ptr.cpu().long()
        expected = (prefix[offsets[1:]] - prefix[offsets[:-1]]).to(device=x.device, dtype=output_dtype)
        out = torch.full_like(expected, float("nan"))
        run = spmv_mod.flagsparse_spmv_csr_run
        for plan in (original, prepared):
            out.fill_(float("nan"))
            assert run(plan, x, out=out) is out
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            cache = getattr(plan, "_hcu_launch", None)
            if (hasattr(cache, "native_checks") and index == 0 and plan is prepared
                    and alg in ("csr_alpha_nnz_batch_raw", "csr_alpha_vector_wave_raw",
                                "csr_row_register_tle", "csr_row_subgroup_dual",
                                *spmv_mod._csr_config.HCU_LOW_PRECISION)):
                assert cache.native_checks > 0
                with pytest.raises(ValueError, match="overlap"):
                    run(plan, x, out=a[:shape[0]])
            if (index == 0 and base == "csr_alpha_merge_boundary_raw"
                    and hasattr(cache, "merge_main")):
                # Check routing in quick too, before the normal multi-batch test.
                assert cache.merge_main.misses > 0, (plan.alg, "Merge main was bypassed")
                if plan is prepared:
                    assert cache.merge_fixup.misses > 0, (plan.alg, "Merge fixup was bypassed")
            if (cache is not None and index == 0 and
                    (base in ("row_tile", "row_vector", "row_subgroup_stream", "csr_alpha_vector_raw")
                     or plan.compiler_environment.get("hcu_single_window")
                     or plan.compiler_environment.get("hcu_register_tile"))):
                # A real hit must see updated values, current stream and the
                # same output allocation. An offset view requires a new bind.
                stream = torch.cuda.Stream(device=x.device)
                stream.wait_stream(torch.cuda.current_stream(x.device))
                before = cache.hits
                with torch.cuda.stream(stream):
                    x.neg_()
                    out.fill_(float("nan"))
                    assert run(plan, x, out=out) is out
                torch.cuda.current_stream(x.device).wait_stream(stream)
                assert cache.hits == before + 1, (plan.alg, cache.misses, cache.ineligible)
                torch.testing.assert_close(out, -expected, rtol=0, atol=0)
                x.neg_()
                other = torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)[1:]
                other.copy_(x)
                misses = cache.misses
                assert run(plan, other, out=out) is out
                assert cache.misses == misses + 1
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                if hasattr(cache, "prebound_hits"):
                    # Both signatures must stay usable after changing RHS
                    # address. Re-reading live data must work on either stream.
                    before = cache.prebound_hits
                    for rhs, sign in ((x, -1), (other, 1)):
                        if sign < 0:
                            rhs.neg_()
                        out.fill_(float("nan"))
                        assert run(plan, rhs, out=out) is out
                        torch.testing.assert_close(out, expected * sign, rtol=0, atol=0)
                        if sign < 0:
                            rhs.neg_()
                    assert cache.prebound_hits == before + 2, (plan.alg, cache.ineligible)
                    if hasattr(cache, "fused_checks"):
                        assert cache.fused_checks >= 2
                    if dtype == output_dtype:
                        with pytest.raises(ValueError, match="overlap"):
                            run(plan, x, out=a[:len(lengths)])
            check, meta = run(plan, -x, out_dtype=output_dtype, return_meta=True)
            assert meta["alg_resolved"] == meta["alg_requested"] == plan.alg
            assert meta.get("hcu_variant_base") == (base if plan is prepared else None)
            torch.testing.assert_close(check, -expected, rtol=0, atol=0)
        assert meta["hcu_variant_path"]
        if base == "csr_alpha_merge_boundary_raw":
            paths = {"csr_alpha_merge_grid_raw": "grid_boundary_runs",
                     "csr_alpha_nnz_batch_raw": "nnz_wave_batch128" if a.numel() else "empty_csr",
                     "csr_alpha_nnz_wave_raw": "nnz_wave_segments" if a.numel() else "empty_csr"}
            assert meta["hcu_variant_path"] == paths.get(alg, "boundary_runs")
            if alg in paths and not QUICK_MODE and index == 0:
                # Exercise the implicit first header AND explicit later offsets.
                component = torch.float64 if dtype in (torch.float32, torch.float64) else torch.float32
                width = 8 if component == torch.float64 else 4
                extra = len(lengths) * width if output_dtype != component else 0
                limited = _new_prepared(a, col, ptr, shape, alg,
                                        config={"workspace_limit_bytes": extra + max(4, 2 * prepared.config["num_warps"]) * width})
                out.fill_(float("nan"))
                value, info = run(limited, x, out=out, return_meta=True)
                assert info["boundary_batches"] > 1
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
                if hasattr(limited._hcu_launch, "merge_main"):
                    for _ in range(2):
                        out.fill_(float("nan"))
                        assert run(limited, x, out=out) is out
                        torch.testing.assert_close(out, expected, rtol=0, atol=0)
                    assert limited._hcu_launch.merge_main.misses > 0
        with pytest.raises(ValueError, match="does not match"):
            run(prepared, x, alg=base)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _csr_mark_raw((
    "legacy_rowpar", "legacy_segbin", "row_tile", "row_vector", "row_subgroup_stream",
    "csr_rowgroup_stream_reduce", "csr_row_refill_reduce", "csr_row_scalar_strip",
    "csr_row_static_tile", "csr_row_scalar_bound", "csr_row_scalar_tail_reduce",
    "csr_rowwindow_smem_reduce",
    "csr_alpha_scalar_raw", "csr_alpha_vector_raw", "csr_alpha_partition_raw", "csr_alpha_line_raw",
)))
@pytest.mark.parametrize("dtype,output_dtype", _PORTFOLIO_CSR_TYPES[:6])
def test_spmv_csr_hcu_non_submission(alg, dtype, output_dtype):
    """Check the timed public path and diagnostics independently on an irregular CSR."""
    if not spmv_mod._csr_config.is_hcu_caps(spmv_mod._spmv_backend_caps(accelerator_device())):
        pytest.skip("HCU Non submission")
    lengths = [0, 1, 5, 63, 64, 65, 255, 256, 257, 4097, 0]
    a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int32, torch.int32, n=17)
    a.fill_(1 / 16)
    x.fill_(1 / 8)
    prepared = _new_prepared(a, col, ptr, shape, alg)
    run = spmv_mod.flagsparse_spmv_csr_run
    expected = (torch.tensor(lengths, device=x.device, dtype=torch.float64) / 128).to(output_dtype)
    out = torch.full_like(expected, float("nan"))
    assert run(prepared, x, out=out) is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    x.neg_()
    assert run(prepared, x, out=out) is out
    torch.testing.assert_close(out, -expected, rtol=0, atol=0)
    check, meta = run(prepared, x, out_dtype=output_dtype, return_meta=True)
    assert meta["alg_resolved"] == alg
    torch.testing.assert_close(check, out, rtol=0, atol=0)


@pytest.mark.spmv_csr
@pytest.mark.skipif(os.environ.get("FLAGSPARSE_HCU_CSR_V5") != "1", reason="opt-in HCU V5")
@pytest.mark.parametrize("alg", ["row_subgroup_stream", "row_tile", "row_vector"])
@pytest.mark.parametrize("dtype,output_dtype", _PORTFOLIO_CSR_TYPES[:6])
def test_spmv_csr_hcu_v5_replay(alg, dtype, output_dtype):
    """Actual runner, two streams, live values, displaced views and slot replacement."""
    if not spmv_mod._csr_config.is_hcu_caps(spmv_mod._spmv_backend_caps(accelerator_device())):
        pytest.skip("HCU V5 only")
    lengths = [0, 1, 3, 9, 63, 64, 65, 0, 257, 11, 5, 2, 1, 0, 7, 12, 8]
    a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int32, torch.int32, n=17)
    a.fill_(1 / 16)
    x.fill_(1 / 8)
    prepared = _new_prepared(a, col, ptr, shape, alg)
    cache = prepared._hcu_launch
    run = spmv_mod.flagsparse_spmv_csr_run
    rhs = [x, -x, x.clone()]
    buffers = [torch.full((19,), -9, dtype=output_dtype, device=x.device) for _ in rhs]
    outputs = [b[1:-1] for b in buffers]
    expected = (torch.tensor(lengths, device=x.device, dtype=torch.float64) / 128).to(output_dtype)
    streams = [torch.cuda.Stream(device=x.device) for _ in range(2)]
    torch.cuda.synchronize(x.device)
    for j in (0, 1, 0, 1, 2, 1, 2):
        stream = streams[j % 2]
        with torch.cuda.stream(stream):
            assert run(prepared, rhs[j], out=outputs[j]) is outputs[j]
    torch.cuda.synchronize(x.device)
    for j, buf in enumerate(buffers):
        torch.testing.assert_close(outputs[j], -expected if j == 1 else expected, rtol=0, atol=0)
        assert buf[0].item() == buf[-1].item() == -9
    assert cache.light_hits >= 4 and cache.light_binds == 3
    rhs[2].neg_()
    torch.testing.assert_close(run(prepared, rhs[2], out=outputs[2]), -expected, rtol=0, atol=0)
    a.neg_()
    torch.testing.assert_close(run(prepared, rhs[2], out=outputs[2]), expected, rtol=0, atol=0)
    before = cache.light_hits
    rhs[2].set_(rhs[0])
    torch.testing.assert_close(run(prepared, rhs[2], out=outputs[2]), -expected, rtol=0, atol=0)
    assert cache.light_hits == before
    with pytest.raises(ValueError, match="overlap"):
        run(prepared, x, out=x)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", [*_NONRAW_CSR_CASES, "csr_owner_selective_tle_atomic"])
@pytest.mark.parametrize("dtype,output_dtype", _PORTFOLIO_CSR_TYPES[:6])
def test_spmv_csr_hcu_prepared_submission(alg, dtype, output_dtype, monkeypatch):
    """Exercise the ordinary, no-metadata call on changing views of the same plan."""
    if not spmv_mod._csr_config.is_hcu_caps(spmv_mod._spmv_backend_caps(accelerator_device())):
        pytest.skip("HCU ordinary submission")
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels

    lengths = [0, 1, 64, 65, 127, 128, 257, 0]
    a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int32, torch.int32, n=len(lengths))
    a.fill_(1 / 16)
    x.fill_(1 / 8)
    prepared = _new_prepared(a, col, ptr, shape, alg)
    run = spmv_mod.flagsparse_spmv_csr_run
    name = "run_alpha_spmv" if alg == "csr_owner_selective_tle_atomic" else "run_nonraw_spmv"
    original = getattr(kernels, name)
    submissions = []

    def observe(*args, **kwargs):
        submissions.append(kwargs.get("hcu_output_only", False))
        return original(*args, **kwargs)

    monkeypatch.setattr(kernels, name, observe)
    expected = (torch.tensor(lengths, device=x.device, dtype=torch.float64) / 128).to(output_dtype)
    backing = torch.full((2 * len(lengths),), float("nan"), device=x.device, dtype=output_dtype)
    out = backing[1::2]
    assert run(prepared, x, out=out) is out
    torch.testing.assert_close(out, expected)
    assert torch.isnan(backing[::2]).all()
    x.neg_()
    torch.testing.assert_close(run(prepared, x, out_dtype=output_dtype), -expected)
    assert submissions == [True, True]
    with pytest.raises(ValueError, match="overlap"):
        run(prepared, x, out=x)
    with pytest.raises(ValueError, match="overlap"):
        run(prepared, x, out=a[1:1 + len(lengths)])
    with pytest.raises(ValueError, match="stride"):
        run(prepared, x, out=out[:1].expand(len(lengths)))
    with pytest.raises(ValueError, match="length"):
        run(prepared, x[:-1], out=out)
    with pytest.raises(ValueError, match="conflicts"):
        run(prepared, x, out=out, out_dtype=torch.int32)
    assert len(submissions) == 2
    result, meta = run(prepared, x, out=out, return_meta=True)
    torch.testing.assert_close(result, -expected)
    assert not submissions[-1] and meta["alg_resolved"] == alg


def _nonraw_csr_prepare(a, col, ptr, shape, alg, **kwargs):
    if spmv_mod._backend_name() not in spmv_mod.get_spmv_csr_algorithm_spec(alg)["backends"]:
        pytest.skip("native non-Raw CSR launch profile unavailable")
    return _new_prepared(a, col, ptr, shape, alg, **kwargs)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _NONRAW_CSR_CASES)
@pytest.mark.parametrize("dtype,output_dtype", _PORTFOLIO_CSR_TYPES)
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_csr_nonraw_native_contract(alg, dtype, output_dtype, op, monkeypatch, record_property):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from tests.pytest.param_shapes import QUICK_MODE

    def forbidden(*args, **kwargs):
        raise AssertionError("non-Raw candidate entered an old compute/plan or Raw preparation")

    # The original transpose rebuild (including its sort) remains legal.
    for name in ("run_nnz_local_reduce", "run_portfolio", "run_abc", "run_window_or_merge",
                 "build_plan", "compute", "prepare_w1_raw", "prepare_portfolio_layout",
                 "rowgroup_stream_reduce_kernel"):
        monkeypatch.setattr(kernels, name, forbidden)
    lengths = [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 0, 513, 0]
    if not QUICK_MODE:
        lengths += [0] * 257 + [8193, 1, 0, 2]
    pairs = [(torch.int64, torch.int32)] if QUICK_MODE else list(itertools.product(
        (torch.int32, torch.int64), repeat=2))
    for col_dtype, ptr_dtype in pairs:
        a, col, ptr, _, shape = _native_case(lengths, dtype, col_dtype, ptr_dtype, n=19)
        ar = (torch.arange(a.numel(), device=a.device) % 7 - 3).float() / 16
        a.copy_((torch.complex(ar, ar.flip(0) / 2) if dtype.is_complex else ar).to(dtype))
        inner, outer = (shape[1], shape[0]) if op == "non" else (shape[0], shape[1])
        storage = torch.empty(inner * 3, dtype=dtype, device=a.device)
        x = storage[::3]
        xr = (torch.arange(inner, device=a.device) % 5 - 2).float() / 8
        x.copy_((torch.complex(xr, xr.flip(0) / 2 + .25) if dtype.is_complex else xr).to(dtype))
        originals = [t.clone() for t in (a, col, ptr, x)]
        backing = torch.full((outer * 3,), float("nan"), dtype=output_dtype, device=a.device)
        out = backing[::3]
        prepared = _nonraw_csr_prepare(a, col, ptr, shape, alg, op=op)
        reference_dtype = torch.complex128 if dtype.is_complex else torch.float64
        expected = golden_csr(a.to(reference_dtype), col, ptr, x.to(reference_dtype), shape, op).to(output_dtype)
        rtol, atol = close_tolerances(output_dtype)
        for timing in (False, True):
            out.fill_(float("nan"))
            actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True, timing=timing)
            torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
            assert actual is out and meta["alg_resolved"] == alg
            assert meta["compute_dtype"] == spmv_mod._csr_config.compute_dtype(alg, dtype)
            assert not meta["uses_tle"] and not meta["uses_tle_raw"]
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert meta["process_cpu_ms"] == 0 and meta["descriptor_peak_bytes"] == 0
            assert meta["diagnostic_workspace_bytes"] == 0
            assert meta["y_stride"] == (3,) and meta["plan_strategy"] == "no_runtime_plan"
            assert meta["transpose_strategy"] == ("none" if op == "non" else "per_run_csr_rebuild")
        high = spmv_mod.flagsparse_spmv_csr(a, col, ptr, x, shape, alg=alg, op=op, out_dtype=output_dtype)
        torch.testing.assert_close(high, out, rtol=rtol, atol=atol)
        for invalid in ({"op": "trans" if op == "non" else "non"}, {"alg": "row_vector"},
                        {"config": {"block_nnz": 32 if alg.endswith("reduce") else 128}}):
            with pytest.raises(ValueError):
                spmv_mod.flagsparse_spmv_csr_run(prepared, x, **invalid)
        with pytest.raises(ValueError, match="overlap"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=a[:outer])
        with pytest.raises(ValueError, match="stride"):
            spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=backing[:1].expand(outer))
        # Writable lazy views are rejected before native pointers can bypass
        # their conjugate/negative semantics, including on a strided output.
        saved_out = out.clone()
        lazy_outputs = [torch._neg_view(out)]
        if out.is_complex():
            lazy_outputs += [out.conj(), torch._neg_view(out.conj())]
        for lazy_out in lazy_outputs:
            assert lazy_out.is_conj() or lazy_out.is_neg()
            with pytest.raises(ValueError, match="lazy conjugate or negative view"):
                spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=lazy_out)
        torch.testing.assert_close(out, saved_out, rtol=0, atol=0)
        assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
        for value, before in zip((a, col, ptr, x), originals):
            torch.testing.assert_close(value, before, rtol=0, atol=0)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           compute_dtype=spmv_mod._csr_config.compute_dtype(alg, dtype),
                           output_dtype=str(output_dtype), opA=op, opB="non").items():
        record_property(key, value)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _NONRAW_CSR_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["mixed-f16", "mixed-bf16"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_csr_nonraw_wide_fallback(alg, dtype, op, monkeypatch):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    a, col, ptr, _, shape = _native_case([2], dtype, torch.int64, torch.int64, n=1)
    a.copy_(torch.tensor([1, 2 ** (-12 if dtype == torch.float16 else -8)], dtype=dtype, device=a.device))
    x = torch.ones(1, dtype=dtype, device=a.device)
    out = torch.full((3,), float("nan"), dtype=torch.float32, device=a.device)[::3]
    prepared = _nonraw_csr_prepare(a, col, ptr, shape, alg, op=op)
    original = kernels.run_nonraw_spmv

    class InjectedIndexCompatibilityError(RuntimeError):
        pass

    def require_i32(route, vector, output, timing, phase):
        assert route.alg == alg and route.config == prepared.config and output is out
        assert route.raw_function is None and route.thread_layout is None
        if route.kernel_indices.dtype == torch.int64:
            raise InjectedIndexCompatibilityError("unsupported int64 kernel indices")
        return original(route, vector, output, timing, phase)

    monkeypatch.setattr(kernels, "run_nonraw_spmv", require_i32)
    actual, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True)
    expected = a.float().sum().reshape(1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual is out and meta["index_fallback_applied"] and meta["alg_resolved"] == alg
    assert not torch.equal(actual, expected.to(dtype).float())
    prepared.index_fallback_policy = "strict"
    with pytest.raises(InjectedIndexCompatibilityError, match="unsupported int64"):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg,config", [
    pytest.param("csr_owner_state_stream_atomic", {"block_nnz": 32, "blocks_per_program": 8}, id="nonraw_owner-T32"),
    pytest.param("csr_owner_state_stream_atomic", {"block_nnz": 64, "blocks_per_program": 4, "owner_reuse": False}, id="nonraw_owner-research"),
    pytest.param("csr_owner_state_stream_atomic", {"block_nnz": 128, "blocks_per_program": 2, "flush_mode": "chunk"}, id="nonraw_owner-chunk"),
    pytest.param("csr_owner_state_stream_atomic", {"block_nnz": 64, "blocks_per_program": 1}, id="nonraw_owner-one-round"),
    pytest.param("csr_rowboundary_stream_reduce", {"rows_per_program": 8, "block_nnz": 64}, id="nonraw_rowboundary-R8"),
    pytest.param("csr_rowboundary_stream_reduce", {"rows_per_program": 32, "block_nnz": 256}, id="nonraw_rowboundary-R32"),
])
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.float16, torch.float32, id="mixed-f16-f32"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
])
def test_spmv_csr_nonraw_empty_and_tail_states(alg, config, dtype, output_dtype):
    from tests.pytest.param_shapes import QUICK_MODE

    t = config["block_nnz"]
    q = t * config.get("blocks_per_program", 1)
    cases = [([], 7), ([0] * 9, 7), ([0] * 9, 0)]
    # A partial final round changes validity without changing the valid owners.
    cases += [([0, count, 0], 7) for count in sorted({0, 1, t - 1, t, t + 1, q - 1, q, q + 1})]
    cases += [([t + 1, t - 1, 1, 0, 2 * q + 1, 0, 3], 7)]
    for lengths, n in cases:
        a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int32, torch.int64, n=n)
        a.fill_(1)
        x.fill_(1)
        prepared = _nonraw_csr_prepare(a, col, ptr, shape, alg, config=config)
        actual = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=output_dtype)
        expected = torch.tensor(lengths, dtype=output_dtype, device=a.device)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Keep the collected quick cases unchanged. Normal mode adds one boundary
    # matrix per legal nondefault warp count, only for one base case per route.
    representative = (
        alg == "csr_owner_state_stream_atomic" and config.get("owner_reuse") is False
    ) or (
        alg == "csr_rowboundary_stream_reduce" and config["rows_per_program"] == 8
    )
    if not QUICK_MODE and representative:
        caps = prepared.backend_caps
        varied = dict(config)
        if alg == "csr_rowboundary_stream_reduce":
            varied.update(rows_per_program=16, block_nnz=128)
        tile = varied["block_nnz"]
        span = tile * varied.get("blocks_per_program", 1)
        # First complete row window is empty; the final window has one row.
        # Nonempty rows cross both tile and program boundaries.
        lengths = [0] * 17 + [tile - 1, tile, tile + 1, 0, 2 * span + 1] + [0] * 11
        a, col, ptr, _, shape = _native_case(lengths, dtype, torch.int64, torch.int32, n=7)
        a.fill_(1 + .5j if dtype.is_complex else 1)
        x_storage = torch.full((21,), float("nan"), dtype=dtype, device=a.device)
        x = x_storage[::3]
        x.fill_(1 - .25j if dtype.is_complex else 1)
        factor = 1.125 + .25j if dtype.is_complex else 1
        expected = torch.tensor(lengths, dtype=output_dtype, device=a.device) * factor
        backing = torch.full((shape[0] * 3,), float("nan"), dtype=output_dtype, device=a.device)
        out = backing[::3]
        for warps in (1, 4, 8):
            if warps * caps.subgroup_width > caps.max_threads_per_block:
                continue
            selected = dict(varied, num_warps=warps)
            route = _nonraw_csr_prepare(a, col, ptr, shape, alg, config=selected)
            out.fill_(float("nan"))
            actual = spmv_mod.flagsparse_spmv_csr_run(route, x, out=out)
            assert actual is out and route.config["num_warps"] == warps
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.bfloat16, torch.float32, id="mixed-bf16-f32"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
])
@pytest.mark.parametrize("reuse,flush,searches,flushes", [
    (True, "change", 64, 1), (False, "change", 256, 1),
    (True, "chunk", 64, 4), (False, "chunk", 256, 4),
])
def test_spmv_csr_nonraw_owner_diagnostics(dtype, output_dtype, reuse, flush, searches, flushes):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    a, col, ptr, x, shape = _native_case([256], dtype, torch.int32, torch.int32, n=1)
    a.fill_(1)
    x.fill_(1)
    prepared = _nonraw_csr_prepare(a, col, ptr, shape, "csr_owner_state_stream_atomic",
                                  config={"owner_reuse": reuse, "flush_mode": flush})
    records = []
    with kernels._portfolio_diagnostics(counter_hook=lambda tensor, label: records.append((tensor, label))):
        detailed = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=output_dtype)
    plain = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=output_dtype)
    torch.testing.assert_close(plain, detailed, rtol=0, atol=0)
    assert len(records) == 1 and records[0][1] == "csr_owner_state_stream_atomic"
    assert records[0][0].cpu().tolist() == [[searches, 4, flushes, flushes,
                                           flushes * (2 if dtype.is_complex else 1), 256 - searches]]
    assert kernels._portfolio_counter_hook is None


@pytest.mark.spmv_csr
@pytest.mark.parametrize("lengths,base,stop", [
    ([0, 0, 0], 0, 0), ([0, 2, 0, 3], 0, 5),
    ([0, 2, 0, 70, 0, 1], 0, 64), ([0, 2, 0, 70, 0, 1], 64, 73),
], ids=["regular-empty", "regular-repeated-boundary", "regular-first-tile", "regular-tail-tile"])
def test_spmv_csr_nonraw_rowboundary_heads(lengths, base, stop):
    import triton
    import triton.language as tl
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    a, col, ptr, _, shape = _native_case(lengths, torch.float32, torch.int32, torch.int64, n=7)
    _nonraw_csr_prepare(a, col, ptr, shape, "csr_rowboundary_stream_reduce")

    @triton.jit
    def inspect_heads(P, H, Picks, Active, M, BEGIN: tl.constexpr, STOP: tl.constexpr):
        row = tl.arange(0, 8)
        valid = row < M
        start = tl.load(P + row, valid, 0).to(tl.int64)
        end = tl.load(P + row + 1, valid, 0).to(tl.int64)
        head, pick, active = kernels._rowboundary_heads(start, end, valid, BEGIN, STOP, 64)
        tl.store(H + tl.arange(0, 64), head.to(tl.int32))
        tl.store(Picks + row, pick)
        tl.store(Active + row, active.to(tl.int32))

    head = torch.empty(64, dtype=torch.int32, device=a.device)
    picks = torch.empty(8, dtype=torch.int32, device=a.device)
    active = torch.empty(8, dtype=torch.int32, device=a.device)
    inspect_heads[(1,)](ptr, head, picks, active, len(lengths), base, stop, num_warps=2)
    expected_head, expected_pick, expected_active = [0] * 64, [], []
    cursor = 0
    for row in range(8):
        start = cursor if row < len(lengths) else 0
        end = cursor + lengths[row] if row < len(lengths) else 0
        lo, hi = max(start, base), min(end, stop)
        live = row < len(lengths) and lo < hi
        if live:
            expected_head[lo - base] = 1
        expected_pick.append(min(max(hi - base - 1, 0), 63))
        expected_active.append(int(live))
        cursor = end
    assert head.cpu().tolist() == expected_head
    assert picks.cpu().tolist() == expected_pick
    assert active.cpu().tolist() == expected_active


@pytest.mark.spmv_csr
@pytest.mark.parametrize("alg", _NONRAW_CSR_CASES)
@pytest.mark.parametrize("dtype", [torch.float32], ids=["regular-f32"])
def test_spmv_csr_nonraw_fp32_accumulates_fp64(alg, dtype):
    a, col, ptr, x, shape = _native_case([3, 0, 3], dtype, torch.int32, torch.int64, n=1)
    a.copy_(torch.tensor([2 ** 24, 1, -(2 ** 24), -(2 ** 24), -1, 2 ** 24],
                         dtype=dtype, device=a.device))
    x.fill_(1)
    prepared = _nonraw_csr_prepare(a, col, ptr, shape, alg)
    actual = spmv_mod.flagsparse_spmv_csr_run(prepared, x)
    torch.testing.assert_close(actual, torch.tensor([1, 0, -1], dtype=dtype, device=a.device), rtol=0, atol=0)


@pytest.mark.spmv_csr
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.float16, torch.float32, id="mixed-f16-f32"),
    pytest.param(torch.complex128, torch.complex128, id="regular-c128"),
])
def test_spmv_csr_nonraw_rowboundary_diagnostics(dtype, output_dtype):
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    lengths = [0, 2, 0, 70, 0, 1]
    a, col, ptr, x, shape = _native_case(lengths, dtype, torch.int32, torch.int64, n=1)
    a.fill_(1)
    x.fill_(1)
    prepared = _nonraw_csr_prepare(a, col, ptr, shape, "csr_rowboundary_stream_reduce",
                                  config={"block_nnz": 64})
    records = []
    with kernels._portfolio_diagnostics(counter_hook=lambda tensor, label: records.append((tensor, label))):
        detailed = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=output_dtype)
    plain = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out_dtype=output_dtype)
    torch.testing.assert_close(plain, detailed, rtol=0, atol=0)
    assert len(records) == 1 and records[0][1] == "csr_rowboundary_stream_reduce"
    assert records[0][0].cpu().tolist() == [[2, 4, 73, 6, 3, 128]]
    assert kernels._portfolio_counter_hook is None


def _hip_spmv_auto_case(kind, dtype, index_dtype):
    lengths = {"short": [0, 1, 2, 7, 3, 15, 31],
               "long": [0, 127, 257, 513, 131, 64, 512],
               "empty": [0]}[kind]
    lengths = torch.tensor((lengths * 11)[:73], dtype=torch.int64)
    rows, cols = len(lengths), 521
    ptr = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    owner = torch.repeat_interleave(torch.arange(rows), lengths)
    # Unsorted duplicate columns and explicit zeros are retained in native CSR.
    col = (torch.arange(int(ptr[-1])) * 17 + 3) % cols
    real = ((torch.arange(col.numel()) % 19) - 9).to(torch.float64) / 16
    values = torch.complex(real, real.flip(0) / 4) if dtype.is_complex else real
    values = values.to(dtype)
    ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
    dense = torch.zeros((rows, cols), dtype=ref_dtype)
    dense.index_put_((owner, col), values.to(ref_dtype), accumulate=True)
    device = accelerator_device()
    return (values.to(device), col.to(device=device, dtype=index_dtype),
            ptr.to(device=device, dtype=index_dtype), dense)


@pytest.mark.spmv_csr
@pytest.mark.skipif(not common._is_rocm_runtime(), reason="requires the HIP backend")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("kind", ["short", "long", "empty"])
def test_spmv_csr_hip_auto_prepared_and_direct(dtype, index_dtype, op, kind):
    data, col, ptr, dense = _hip_spmv_auto_case(kind, dtype, index_dtype)
    matrix = dense if op == "non" else dense.T if op == "trans" else dense.mH
    size = matrix.shape[1]
    real = ((torch.arange(size) % 11) - 5).to(torch.float64) / 8
    rhs = (torch.complex(real, real / 2) if dtype.is_complex else real).to(dtype)
    x = rhs.to(data.device)
    prepared = spmv_mod.prepare_spmv_csr(data, col, ptr, dense.shape, op=op, alg="auto", index_fallback_policy="strict")
    y, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, return_meta=True, timing=True)
    direct = spmv_mod.flagsparse_spmv_csr(data, col, ptr, x, dense.shape, op=op, alg="auto", index_fallback_policy="strict")
    reference = (matrix @ rhs.to(matrix.dtype)).to(dtype)
    rtol, atol = close_tolerances(dtype)
    torch.testing.assert_close(y.cpu(), reference, rtol=rtol, atol=atol)
    torch.testing.assert_close(direct, y, rtol=rtol, atol=atol)
    assert meta["backend"] == "rocm" and meta["target"] == "hip"
    assert meta["alg_resolved"] == prepared.alg and meta["subgroup_width"] in (32, 64)
    expected_alg = spmv_mod._csr_config.select_auto_algorithm(
        prepared.backend_caps, mean_row_nnz=data.numel() / max(dense.shape[0], 1),
        transpose=op != "non", legacy_default="legacy_rowpar",
    )
    assert prepared.alg == expected_alg and meta["alg_requested"] == "auto"
    assert meta["process_cpu_ms"] >= 0 and meta["op_gpu_ms"] >= 0
    with pytest.raises(ValueError):
        spmv_mod.flagsparse_spmv_csr_run(prepared, x, op="trans" if op == "non" else "non")


@pytest.mark.spmv_csr
@pytest.mark.skipif(not common._is_rocm_runtime(), reason="requires the HIP backend")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_spmv_csr_hip_auto_wide_output_keeps_registered_mixed_semantics(dtype, index_dtype):
    data, col, ptr, dense = _hip_spmv_auto_case("long", dtype, index_dtype)
    x = torch.full((dense.shape[1],), 0.25, dtype=dtype, device=data.device)
    prepared = spmv_mod.prepare_spmv_csr(data, col, ptr, dense.shape, alg="auto")
    out = torch.empty((dense.shape[0],), dtype=torch.float32, device=data.device)
    actual = spmv_mod.flagsparse_spmv_csr_run(prepared, x, out=out)
    assert actual is out and actual.dtype == torch.float32
    rtol, atol = close_tolerances(torch.float32)
    torch.testing.assert_close(actual.cpu(), (dense @ x.cpu().double()).float(), rtol=rtol, atol=atol)


@pytest.mark.spmv_csr
@pytest.mark.skipif(not common._is_rocm_runtime(), reason="requires the HIP backend")
def test_spmv_csr_hip_noncurrent_device_prepare_run_and_benchmark():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two HIP devices")
    from flagsparse.sparse_operations._spmv_csr_benchmark import measure_route

    original = torch.cuda.current_device()
    device = torch.device("cuda", (original + 1) % torch.cuda.device_count())
    data = torch.tensor([0.5, -0.25], dtype=torch.float16, device=device)
    col = torch.tensor([0, 1], dtype=torch.int64, device=device)
    ptr = torch.tensor([0, 2], dtype=torch.int32, device=device)
    x = torch.ones(2, dtype=torch.float16, device=device)
    assert torch.cuda.current_device() == original
    prepared = spmv_mod.prepare_spmv_csr(data, col, ptr, (1, 2), alg="auto")
    assert torch.cuda.current_device() == original
    y, meta = spmv_mod.flagsparse_spmv_csr_run(prepared, x, return_meta=True, timing=True)
    assert y.device == device and meta["op_gpu_ms"] >= 0
    assert torch.cuda.current_device() == original
    measured, stats = measure_route(prepared, x, warmup=1, iters=2, timing=True)
    assert measured.device == device and stats["op_gpu_ms"] >= 0
    assert torch.cuda.current_device() == original
    wide = spmv_mod.flagsparse_spmv_csr(data, col, ptr, x, (1, 2), out_dtype=torch.float32)
    torch.testing.assert_close(wide.cpu(), torch.tensor([0.25]))
    torch.testing.assert_close(y.cpu(), torch.tensor([0.25], dtype=torch.float16))
    torch.testing.assert_close(measured, y)
    assert wide.device == device and torch.cuda.current_device() == original
