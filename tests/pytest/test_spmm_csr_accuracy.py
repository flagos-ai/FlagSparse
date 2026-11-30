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

import pytest
import torch

from flagsparse import (
    flagsparse_spmm_csr,
    flagsparse_spmm_csr_opt,
    prepare_spmm_csr_opt,
)
from flagsparse.sparse_operations import _common as common
from tests import reference_utils


from tests.pytest.param_shapes import (
    MNK_SHAPES,
    SPMM_FLOAT_DTYPES,
    SPMM_FLOAT_DTYPE_IDS,
    SPMM_OPT_DTYPES,
    SPMM_OPT_DTYPE_IDS,
)
from tests.pytest.accuracy_utils import (
    ACCELERATOR_REQUIRED,
    accelerator_available,
    accelerator_device,
    close_tolerances,
    golden_device,
)

pytestmark = pytest.mark.skipif(not accelerator_available(), reason=ACCELERATOR_REQUIRED)

_SYNTHETIC_VALUE_SCALE = 0.125


@pytest.mark.spmm_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("load,accumulators", [(1, 2), (4, 1), (4, 2), (8, 4)])
@pytest.mark.parametrize("n", [7, 33])
def test_spmm_csr_panel_sparse_load_tails(dtype, wide, load, accumulators, n):
    import importlib
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
    device = accelerator_device()
    lengths = torch.tensor([0, 1, 3, 4, 7, 8, 9, 17, 0], dtype=torch.int64)
    ptr_cpu = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    count = int(ptr_cpu[-1])
    cols_cpu = (torch.arange(count) * 13) % 19
    values_cpu = ((torch.arange(count) % 5 - 2).double() / 16).to(dtype)
    values = values_cpu.to(device)
    matrix = torch.zeros((9, 19), dtype=torch.float64)
    matrix.index_put_((torch.repeat_interleave(torch.arange(9), lengths), cols_cpu),
                      values_cpu.double(), accumulate=True)
    rhs_cpu = ((torch.arange(19 * n).reshape(19, n) % 7 - 3).double() / 8).to(dtype)
    rhs = rhs_cpu.to(device).T.contiguous().T
    output_dtype = torch.float32 if wide else dtype
    out = torch.full((9, 2 * n), float("nan"), dtype=output_dtype, device=device)[:, ::2]
    config = dict(panel_load_nnz=load, panel_accumulators=accumulators,
                  tile_rows=4, tile_n=16)
    try:
        prepared = module.prepare_spmm_csr_route(
            values, cols_cpu.to(device), ptr_cpu.to(device), (9, 19),
            alg="csr_row_panel", config=config)
        actual, meta = module.flagsparse_spmm_csr_run(prepared, rhs, out=out, return_meta=True)
        assert actual is out
        assert meta["config"]["panel_load_nnz"] == load
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(actual.cpu(), (matrix @ rhs_cpu.double()).to(output_dtype),
                                   rtol=rtol, atol=atol)
        torch.testing.assert_close(values.cpu(), values_cpu, rtol=0, atol=0)
        torch.testing.assert_close(rhs.cpu(), rhs_cpu, rtol=0, atol=0)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmm_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("n", [0, 1, 7, 33])
@pytest.mark.parametrize("plan_mode", ["compact", "fixed"])
@pytest.mark.parametrize("workspace", [512, 16384])
def test_spmm_csr_nnz_panels_bounded_workspace(plan_mode, workspace, dtype, wide, n):
    import importlib
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
    device = accelerator_device()
    lengths = torch.tensor([0, 1, 7, 8, 9, 0, 513, 2, 0], dtype=torch.int64)
    ptr_cpu = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    count = int(ptr_cpu[-1])
    cols_cpu = (torch.arange(count) * 13) % 37
    values = torch.full((count,), 0.125, dtype=dtype, device=device)
    cols, ptr = cols_cpu.to(device), ptr_cpu.to(device)
    B = torch.full((n, 37), 0.5, dtype=dtype, device=device).T
    output_dtype = torch.float32 if wide else dtype
    out = torch.full((9, 2 * n), float("nan"), dtype=output_dtype, device=device)[:, ::2]
    cfg = dict(block_k=8, block_n=4, reduce_block_size=4, workspace_bytes=workspace, plan_mode=plan_mode)
    try:
        prepared = module.prepare_spmm_csr_route(values, cols, ptr, (9, 37), alg="csr_nnz_panel_reduce", config=cfg)
        for _ in range(2):
            out.fill_(float("nan"))
            result, meta = module.flagsparse_spmm_csr_run(prepared, B, out=out, return_meta=True)
            expected = (lengths.double()[:, None] * 0.0625).expand(9, n).to(output_dtype)
            assert result is out
            rtol, atol = close_tolerances(output_dtype)
            torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
            assert meta["workspace_peak_bytes"] <= cfg["workspace_bytes"]
            assert meta["plan_builds"] == 1
            assert meta["plan_mode"] == plan_mode
            if plan_mode == "fixed":
                assert "boundary_record_count" not in meta
                assert meta["boundary_slot_capacity"] >= 0
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))



def _random_csr_mk(M, K, dtype, device, value_scale=_SYNTHETIC_VALUE_SCALE):
    denom = max(M * K, 1)
    p = min(0.25, max(0.06, 32.0 / denom))
    mask = torch.rand(M, K, device=device) < p
    if int(mask.sum().item()) == 0:
        mask[0, 0] = True
    vals = (
        torch.randn(M, K, dtype=dtype, device=device)
        * value_scale
        * mask.to(dtype=dtype)
    )
    return vals.to_sparse_csr()


def _plain_sparse_values(sparse_tensor):
    return sparse_tensor.values().clone()


def _csr_arrays(Asp, device, index_dtype=None):
    """Operator inputs on ``device`` from a CPU-side sparse CSR tensor.

    ``Asp`` itself stays on CPU: torch.sparse has no working matmul on MUSA
    (``aten::empty.memory_format`` is unregistered for ``SparseCsrmusa``), so the
    references in this file must be evaluated there.  See ``golden_device()``.
    """
    data = _plain_sparse_values(Asp)
    indices = Asp.col_indices()
    indptr = Asp.crow_indices()
    if index_dtype is not None:
        indices = indices.to(index_dtype)
        indptr = indptr.to(index_dtype)
    return data.to(device), indices.to(device), indptr.to(device)


def _random_dense(shape, dtype, device, value_scale=_SYNTHETIC_VALUE_SCALE):
    if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return torch.randn(shape, dtype=dtype, device=device) * value_scale
    if dtype == torch.complex64:
        real = torch.randn(shape, dtype=torch.float32, device=device) * value_scale
        imag = torch.randn(shape, dtype=torch.float32, device=device) * value_scale
        return torch.complex(real, imag)
    if dtype == torch.complex128:
        real = torch.randn(shape, dtype=torch.float64, device=device) * value_scale
        imag = torch.randn(shape, dtype=torch.float64, device=device) * value_scale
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


def _apply_dense_op(dense, op):
    if op == "non":
        return dense
    if op == "trans":
        return dense.t()
    if op == "conj":
        return dense.conj().t()
    raise ValueError(f"unsupported op: {op}")


def _tol(dtype):
    return close_tolerances(dtype)


SPMM_OP_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
SPMM_OP_DTYPE_IDS = ("float32", "float64", "complex64", "complex128")


@pytest.mark.spmm_csr
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("dtype", SPMM_FLOAT_DTYPES, ids=SPMM_FLOAT_DTYPE_IDS)
def test_spmm_csr_matches_torch(M, N, K, dtype):
    device = accelerator_device()
    golden = golden_device()
    Asp = _random_csr_mk(M, K, dtype, golden)
    B = _random_dense((K, N), dtype, golden)
    # Reference on CPU. This also subsumes the former MACA special case here: that
    # branch existed because the fp32 CSR reference ran on the card with int64
    # indices, which is exactly what no longer happens.
    if common._use_scipy_accuracy_reference():
        ref_dtype = _reference_dtype(dtype)
        matrix = reference_utils.scipy_csr(
            _plain_sparse_values(Asp), Asp.col_indices(), Asp.crow_indices(), (M, K), ref_dtype
        )
        ref = reference_utils.as_torch(
            reference_utils.spmm(matrix, B, ref_dtype), ref_dtype, golden
        ).to(dtype)
    elif dtype == torch.float32:
        Asp64 = torch.sparse_csr_tensor(
            crow_indices=Asp.crow_indices(),
            col_indices=Asp.col_indices(),
            values=_plain_sparse_values(Asp).double(),
            size=(M, K),
            dtype=torch.float64,
            device=golden,
        )
        ref = torch.sparse.mm(Asp64, B.double()).float()
    else:
        ref = torch.sparse.mm(Asp, B)
    data, indices, indptr = _csr_arrays(Asp, device)
    out = flagsparse_spmm_csr(data, indices, indptr, B.to(device), (M, K))
    rtol, atol = _tol(dtype)
    assert torch.allclose(out.to(ref.device), ref, rtol=rtol, atol=atol)


@pytest.mark.spmm_csr
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("dtype", SPMM_OP_DTYPES, ids=SPMM_OP_DTYPE_IDS)
@pytest.mark.parametrize(
    "index_dtype", [torch.int32, torch.int64], ids=["int32", "int64"]
)
@pytest.mark.parametrize("op", ["non", "trans", "conj"], ids=["non", "trans", "conj"])
def test_spmm_csr_op_matches_dense_reference(M, N, K, dtype, index_dtype, op):
    device = accelerator_device()
    golden = golden_device()
    Asp = _random_csr_mk(M, K, dtype, golden)
    data, indices, indptr = _csr_arrays(Asp, device, index_dtype)
    dense = Asp.to_dense()
    effective_cols = M if op in ("trans", "conj") else K
    B = _random_dense((effective_cols, N), dtype, golden)
    ref_dtype = _reference_dtype(dtype)
    if common._use_scipy_accuracy_reference():
        matrix = reference_utils.scipy_csr(
            _plain_sparse_values(Asp), Asp.col_indices(), Asp.crow_indices(), (M, K), ref_dtype
        )
        ref = reference_utils.as_torch(
            reference_utils.spmm(matrix, B, ref_dtype, op=op), ref_dtype, golden
        ).to(dtype)
    else:
        ref = (_apply_dense_op(dense, op).to(ref_dtype) @ B.to(ref_dtype)).to(dtype)
    out = flagsparse_spmm_csr(data, indices, indptr, B.to(device), (M, K), op=op)
    rtol, atol = _tol(dtype)
    assert torch.allclose(out.to(ref.device), ref, rtol=rtol, atol=atol)


@pytest.mark.spmm_csr
def test_spmm_csr_return_meta_times_transpose_path():
    device = accelerator_device()
    Asp = _random_csr_mk(8, 12, torch.float32, golden_device())
    data, indices, indptr = _csr_arrays(Asp, device, torch.int64)
    B = torch.randn(8, 4, dtype=torch.float32, device=golden_device()).to(device)
    out, elapsed_ms, meta = flagsparse_spmm_csr(
        data,
        indices,
        indptr,
        B,
        (8, 12),
        op="trans",
        return_time=True,
        return_meta=True,
    )
    assert out.shape == (12, 4)
    assert meta["op"] == "trans"
    assert meta["symbolic_ms"] >= 0.0
    assert meta["compute_ms"] >= 0.0
    assert elapsed_ms == pytest.approx(meta["op_total_ms"])
    assert meta["op_total_ms"] == pytest.approx(
        meta["symbolic_ms"] + meta["compute_ms"]
    )


@pytest.mark.spmm_csr
def test_spmm_csr_non_meta_has_zero_symbolic_time():
    device = accelerator_device()
    Asp = _random_csr_mk(8, 12, torch.float32, golden_device())
    data, indices, indptr = _csr_arrays(Asp, device)
    B = torch.randn(12, 4, dtype=torch.float32, device=golden_device()).to(device)
    out, meta = flagsparse_spmm_csr(
        data,
        indices,
        indptr,
        B,
        (8, 12),
        op="non",
        return_meta=True,
    )
    assert out.shape == (8, 4)
    assert meta["op"] == "non"
    assert meta["symbolic_ms"] == 0.0


@pytest.mark.spmm_csr
def test_spmm_csr_op_validation_errors():
    device = accelerator_device()
    Asp = _random_csr_mk(8, 12, torch.float32, golden_device())
    data, indices, indptr = _csr_arrays(Asp, device)
    B_non = torch.randn(12, 4, dtype=torch.float32, device=golden_device()).to(device)
    B_trans = torch.randn(8, 4, dtype=torch.float32, device=golden_device()).to(device)
    with pytest.raises(ValueError, match="op must be one of"):
        flagsparse_spmm_csr(data, indices, indptr, B_non, (8, 12), op="bad")
    with pytest.raises(ValueError, match="transpose conflicts with op"):
        flagsparse_spmm_csr(
            data, indices, indptr, B_non, (8, 12), op="non", transpose=True
        )
    with pytest.raises(ValueError, match="transpose conflicts with op"):
        flagsparse_spmm_csr(
            data, indices, indptr, B_trans, (8, 12), op="trans", transpose=False
        )
    with pytest.raises(ValueError, match="B.shape\\[0\\] must be n_cols=8"):
        flagsparse_spmm_csr(data, indices, indptr, B_non, (8, 12), op="trans")
    with pytest.raises(ValueError, match="out shape/dtype must match result"):
        flagsparse_spmm_csr(
            data,
            indices,
            indptr,
            B_trans,
            (8, 12),
            op="trans",
            out=torch.empty((8, 4), dtype=torch.float32, device=device),
        )


@pytest.mark.spmm_csr_opt_alg1
@pytest.mark.spmm_csr_opt
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("dtype", SPMM_OPT_DTYPES, ids=SPMM_OPT_DTYPE_IDS)
@pytest.mark.parametrize(
    "index_dtype", [torch.int32, torch.int64], ids=["int32", "int64"]
)
def test_spmm_csr_opt_matches_torch(M, N, K, dtype, index_dtype):
    device = accelerator_device()
    golden = golden_device()
    Asp = _random_csr_mk(M, K, dtype, golden)
    B = torch.randn(K, N, dtype=dtype, device=golden)
    if common._use_scipy_accuracy_reference():
        ref_dtype = _reference_dtype(dtype)
        matrix = reference_utils.scipy_csr(
            _plain_sparse_values(Asp), Asp.col_indices(), Asp.crow_indices(), (M, K), ref_dtype
        )
        ref = reference_utils.as_torch(
            reference_utils.spmm(matrix, B, ref_dtype), ref_dtype, golden
        ).to(dtype)
    elif dtype == torch.float32:
        Asp64 = torch.sparse_csr_tensor(
            crow_indices=Asp.crow_indices(),
            col_indices=Asp.col_indices(),
            values=_plain_sparse_values(Asp).double(),
            size=(M, K),
            dtype=torch.float64,
            device=golden,
        )
        ref = torch.sparse.mm(Asp64, B.double()).float()
    else:
        ref = torch.sparse.mm(Asp, B)
    data, indices, indptr = _csr_arrays(Asp, device, index_dtype)
    prepared = prepare_spmm_csr_opt(data, indices, indptr, (M, K))
    out = flagsparse_spmm_csr_opt(B=B.to(device), prepared=prepared)
    rtol, atol = _tol(dtype)
    assert torch.allclose(out.to(ref.device), ref, rtol=rtol, atol=atol)


# Explicit migrated algorithms share this operator's marker, golden and tolerance.
_MIGRATED_ROUTES = (('csr_row_tile', 'non'), ('csr_row_tile', 'trans'), ('csr_row_tile', 'conj'), ('csr_row_kparallel', 'non'), ('csr_row_kparallel', 'trans'), ('csr_row_kparallel', 'conj'), ('csr_row_panel', 'non'), ('csr_row_panel', 'trans'), ('csr_row_panel', 'conj'), ('csr_split_nnz_reduce', 'non'), ('csr_split_nnz_reduce', 'trans'), ('csr_split_nnz_reduce', 'conj'), ('csr_adaptive_tile_split', 'non'), ('csr_adaptive_tile_split', 'trans'), ('csr_adaptive_tile_split', 'conj'))


@pytest.mark.spmm_csr
@pytest.mark.parametrize("alg,op", _MIGRATED_ROUTES, ids=[f"{a}-{o}" for a, o in _MIGRATED_ROUTES])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.complex64, torch.complex128], ids=["float16", "float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])
@pytest.mark.parametrize("layout", ["row", "col"])
def test_spmm_csr_migrated_routes(alg, op, dtype, index_dtype, layout):
    import importlib
    from tests.pytest.conftest import QUICK_MODE

    module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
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
    n = 7 if QUICK_MODE else 33
    operand = (torch.arange(input_rows * n, dtype=torch.float64).reshape(input_rows, n) % 11 - 5) / 8
    if dtype.is_complex:
        operand = torch.complex(operand, operand.flip(0) / 2)
    operand = operand.to(dtype)
    expected_matrix = dense if op == "non" else dense.T.conj() if op == "conj" else dense.T
    expected = (expected_matrix @ operand.to(reference_dtype)).to(dtype)
    operand = operand.to(device)
    if layout == "col":
        operand = operand.T.contiguous().T
    try:
        prepared = module.prepare_spmm_csr_route(data, first, second, shape, op=op, alg=alg)
        backing = torch.full((expected.shape[0], expected.shape[1] * 2), float("nan"), dtype=dtype, device=device)
        out = backing[:, ::2]
        result = module.flagsparse_spmm_csr_run(prepared, operand, out=out)
        direct = module.flagsparse_spmm_csr(data, first, second, operand.T, shape, op=op, op_b="trans", out_dtype=dtype, alg=alg)
    except NotImplementedError as exc:
        pytest.skip(f"backend capability unavailable: {exc}")
    assert result is out
    rtol, atol = close_tolerances(dtype)
    torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(direct.cpu(), expected, rtol=rtol, atol=atol)
    with pytest.raises(ValueError, match="op"):
        module.flagsparse_spmm_csr_run(prepared, operand, op="trans" if op == "non" else "non")


@pytest.mark.spmm_csr
@pytest.mark.parametrize("dtype,output_dtype", [(torch.complex128, torch.complex128), (torch.float16, torch.float16), (torch.float16, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)])
def test_spmm_csr_split_bounded_workspace(dtype, output_dtype):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    try:
        import importlib

        module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
        device = accelerator_device()
        counts = torch.tensor([0, 1, 73, 8, 0], dtype=torch.int64)
        ptr = torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0)))
        index = torch.arange(int(ptr[-1])) % 19
        data = torch.ones(index.numel(), dtype=dtype)
        if dtype.is_complex:
            data = data * (1 + 0.5j)
        outer = torch.repeat_interleave(torch.arange(5), counts)
        golden_dtype = torch.complex128 if dtype.is_complex else torch.float64
        matrix = torch.zeros((5, 19), dtype=golden_dtype)
        matrix.index_put_((outer, index), data.to(golden_dtype), accumulate=True)
        operand = torch.ones((19, 7), dtype=golden_dtype)
        operand = operand.to(dtype)
        expected = (matrix @ operand.to(golden_dtype)).to(output_dtype)
        cfg = dict(segment_nnz=8, reduce_block_size=2, workspace_bytes=256, block_k=8, block_n=4)
        from flagsparse.sparse_operations._common import _backend_name
        if 'csr_split_nnz_reduce' not in module.list_spmm_csr_algorithms(
            op='non', dtype=dtype, rhs_dtype=dtype, out_dtype=output_dtype, backend=_backend_name()
        ):
            pytest.skip("algorithm does not declare this type/op/backend combination")
        prepared = module.prepare_spmm_csr_route(data.to(device), index.to(device), ptr.to(device), (5, 19),
            op="non", alg="csr_split_nnz_reduce", config=cfg)
        actual, meta = module.flagsparse_spmm_csr_run(prepared, operand.to(device), out_dtype=output_dtype, return_meta=True, timing=True)
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        assert meta["workspace_peak_bytes"] <= cfg["workspace_bytes"]
        assert meta["segment_batches"] > 1
        assert meta["reduction_levels"] >= 0
        wider = dict(cfg, workspace_bytes=65536)
        again, wider_meta = module.flagsparse_spmm_csr_run(prepared, operand.to(device), config=wider, out_dtype=output_dtype, return_meta=True)
        torch.testing.assert_close(again.cpu(), expected, rtol=rtol, atol=atol)
        assert wider_meta["reduction_levels"] > 1
        assert meta["process_cpu_ms"] == 0
        assert meta["operator_ms"] == meta["gpu_ms"]
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmm_csr
@pytest.mark.parametrize("alg,op", _MIGRATED_ROUTES)
@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 5), (3, 5)])
def test_spmm_csr_migrated_empty(alg, op, shape):
    import importlib

    module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
    device = accelerator_device()
    data = torch.empty(0, dtype=torch.float32, device=device)
    first = torch.empty(0, dtype=torch.int64, device=device)
    second = torch.zeros(shape[0] + 1, dtype=torch.int32, device=device)
    input_rows, output_rows = shape[1], shape[0]
    if op != "non":
        input_rows, output_rows = output_rows, input_rows
    operand = torch.ones((input_rows, 7), device=device)
    out = torch.full((output_rows, 7), float("nan"), device=device)
    try:
        prepared = module.prepare_spmm_csr_route(data, first, second, shape, op=op, alg=alg)
        result = module.flagsparse_spmm_csr_run(prepared, operand, out=out)
    except NotImplementedError as exc:
        pytest.skip(str(exc))
    assert result is out
    assert torch.equal(result.cpu(), torch.zeros_like(result.cpu()))


from tests.pytest.conftest import QUICK_MODE as _MIXED_QUICK_MODE


@pytest.mark.parametrize("index_pair", [(torch.int32, torch.int64)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64),
    (torch.int64, torch.int32), (torch.int64, torch.int64),
], ids=lambda pair: "/".join(str(dtype).removeprefix("torch.") for dtype in pair))
@pytest.mark.spmm_csr
@pytest.mark.parametrize("alg,config", [(name, None) for name in [
    "csr_nnz_segment_panel_atomic",
    "csr_row_tile", "csr_row_kparallel", "csr_row_panel", "csr_panel_staged_mixed",
    "csr_nnz_panel_reduce",
    "csr_split_nnz_reduce", "csr_adaptive_tile_split",
    "csr_base", "csr_base_accuracy", "spmm_csr_alg1", "spmm_csr_alg2",
    "spmm_csr_alg2_accuracy", "spmm_csr_alg2_accuracy_hp",
]] + [
    pytest.param("csr_nnz_panel_reduce", {"plan_mode": "fixed"}, id="nnz-fixed"),
    pytest.param("csr_row_panel", {"panel_load_nnz": 4}, id="panel-load4"),
    pytest.param("csr_row_panel", {"panel_load_nnz": 8, "panel_accumulators": 4}, id="panel-load8-acc4"),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("op_b", ["non", "trans", "conj"])
@pytest.mark.parametrize("wide", [False, True], ids=["same_out", "f32_out"])
@pytest.mark.parametrize("layout", ["row", "col"])
def test_spmm_csr_registered_wide_output(alg, config, dtype, op, op_b, wide, layout, index_pair):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    try:
        import importlib

        module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
        output_dtype = torch.float32 if wide else dtype
        device = accelerator_device()
        values = torch.tensor([1, 0.00390625, -0.125, 0.5], dtype=dtype, device=device)
        cols = torch.tensor([0, 0, 1, 2], dtype=index_pair[0], device=device)
        ptr = torch.tensor([0, 3, 3, 4], dtype=index_pair[1], device=device)
        matrix = torch.zeros((3, 4), dtype=torch.float64)
        matrix.index_put_(
            (torch.tensor([0, 0, 0, 2]), cols.cpu().long()),
            values.cpu().double(), accumulate=True,
        )
        n = 7 if _MIXED_QUICK_MODE else 33
        inner = 4 if op == "non" else 3
        effective_b = torch.full((inner, n), 1.0078125, dtype=dtype, device=device)
        if layout == "col":
            effective_b = effective_b.T.contiguous().T
        B = effective_b if op_b == "non" else effective_b.T
        expected = ((matrix if op == "non" else matrix.T) @ effective_b.cpu().double()).to(output_dtype)
        backing = torch.full((expected.shape[0], 2 * n), float("nan"), dtype=output_dtype, device=device)
        out = backing[:, ::2]
        from flagsparse.sparse_operations._common import _backend_name
        if alg not in module.list_spmm_csr_algorithms(
            op=op, dtype=dtype, rhs_dtype=dtype, out_dtype=output_dtype, backend=_backend_name()
        ):
            pytest.skip("algorithm does not declare this type/op/backend combination")
        prepared = module.prepare_spmm_csr_route(values, cols, ptr, (3, 4), op=op, alg=alg, config=config)
        result = module.flagsparse_spmm_csr_run(
            prepared, B, op_b=op_b, dense_layout=layout, out=out, out_dtype=output_dtype
        )
        assert result is out
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
        direct = module.flagsparse_spmm_csr(
            values, cols, ptr, B, (3, 4), alg=alg, config=config, op=op,
            op_b=op_b, dense_layout=layout, out_dtype=output_dtype,
        )
        torch.testing.assert_close(direct, result, rtol=rtol, atol=atol)
        with pytest.raises(ValueError, match="conflicts"):
            module.flagsparse_spmm_csr_run(
                prepared, B, op_b=op_b, dense_layout=layout, out=out, out_dtype=dtype if wide else torch.float32
            )
        with pytest.raises(ValueError, match="overlap"):
            module.flagsparse_spmm_csr_run(prepared, B, out=values, op_b=op_b)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmm_csr
@pytest.mark.parametrize("config", [None, {'panel_load_nnz': 1, 'panel_accumulators': 4}, {'panel_load_nnz': 8, 'panel_accumulators': 2, 'value_stage': 'compute'}], ids=lambda c: "default" if c is None else str(c))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("wide", [False, True], ids=["same_out", "f32_out"])
@pytest.mark.parametrize("case", ["empty", "tails", "unordered", "zero_axis"])
@pytest.mark.parametrize("n", [7, 33] if _MIXED_QUICK_MODE else [1, 8, 16, 31, 32, 33, 64, 65, 128, 256])
def test_spmm_csr_independent_mixed_boundaries(config, dtype, wide, case, n):
    from importlib import import_module
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    module = import_module("flagsparse.sparse_operations.spmm_csr")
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
    rhs = ((torch.arange(effective.shape[1] * n).reshape(effective.shape[1], n) % 5 - 2).float() / 8).to(dtype)
    operand = rhs.to(device).T.contiguous().T
    expected = (effective @ rhs.double()).to(output_dtype)
    backing = torch.full((*expected.shape[:-1], expected.shape[-1] * 2), float("nan"), dtype=output_dtype, device=device)
    out = backing[..., ::2]
    originals = [v.clone() for v in (values, first, second, operand)]
    try:
        prepared = module.prepare_spmm_csr_route(values, first, second, shape, op=op, alg="csr_panel_staged_mixed", config=config)
        result, meta = module.flagsparse_spmm_csr_run(prepared, operand, out=out, out_dtype=output_dtype, return_meta=True)
        assert result is out
        if config is None and case == "tails":
            measured, elapsed, diagnostic = module.flagsparse_spmm_csr_run(
                prepared, operand, out=out, out_dtype=output_dtype,
                return_meta=True, return_time=True, timing=True)
            assert measured is out
            assert elapsed == pytest.approx(diagnostic["gpu_ms"] + diagnostic.get("process_cpu_ms", 0.0))
            assert diagnostic["compute_ms"] >= 0
            assert diagnostic["process_gpu_ms"] >= 0
            with pytest.raises(ValueError, match="op|prepared"):
                module.flagsparse_spmm_csr_run(prepared, operand, op="non" if op == "trans" else "trans")
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
        for actual, original in zip((values, first, second, operand), originals):
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
        assert meta.get("alg_resolved", meta.get("algorithm")) == "csr_panel_staged_mixed"
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmm_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("op_b", ["non", "trans", "conj"])
@pytest.mark.parametrize("layout", ["row", "col"])
@pytest.mark.parametrize("index_pair", [(torch.int32, torch.int64)] if _MIXED_QUICK_MODE else [(torch.int32, torch.int32), (torch.int32, torch.int64), (torch.int64, torch.int32), (torch.int64, torch.int64)])
def test_csr_nnz_atomic_panel_contract(dtype, op, op_b, layout, record_property, index_pair):
    import importlib
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
    device = accelerator_device()
    lengths = torch.tensor([0, 32, 0, 1, 31, 33, 0, 257, 2, 0])
    ptr = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    ids = torch.arange(int(ptr[-1]))
    cols = (ids * 7 % 13).to(torch.int32)
    raw = (ids % 5 - 2).double() / 32
    if dtype.is_complex:
        raw = raw + 1j * (ids % 7 - 3).double() / 32
    values = raw.to(dtype)
    golden_dtype = torch.complex128 if dtype.is_complex else torch.float64
    matrix = torch.zeros((10, 13), dtype=golden_dtype)
    matrix.index_put_((torch.repeat_interleave(torch.arange(10), lengths), cols.long()),
                      values.to(golden_dtype), accumulate=True)
    effective = matrix if op == "non" else matrix.T if op == "trans" else matrix.mH
    n = 7 if _MIXED_QUICK_MODE else 33
    b_cpu = ((torch.arange(effective.shape[1] * n).reshape(-1, n) % 7 - 3).double() / 8)
    if dtype.is_complex:
        b_cpu = b_cpu + 0.125j
    b_cpu = b_cpu.to(dtype)
    b = b_cpu.to(device)
    # Construct the raw operand so op_b yields the same mathematical RHS.
    raw_b = b if op_b == "non" else b.T if op_b == "trans" else b.mH.resolve_conj()
    raw_b = raw_b.contiguous() if layout == "row" else raw_b.T.contiguous().T
    a, idx, p = values.to(device), cols.to(device=device, dtype=index_pair[0]), ptr.to(device=device, dtype=index_pair[1])
    original_a, original_b = a.clone(), raw_b.clone()
    record_property("algorithm", "csr_nnz_segment_panel_atomic")
    record_property("a_dtype", str(dtype))
    record_property("rhs_dtype", str(dtype))
    record_property("output_dtypes", [str(dtype), "torch.float32"] if dtype in (torch.float16, torch.bfloat16) else [str(dtype)])
    record_property("compute_dtype", "float64" if dtype in (torch.float64, torch.complex128) else "float32")
    record_property("opA", op)
    record_property("opB", op_b)
    try:
        for mode in ("boundary", "all"):
            prepared = module.prepare_spmm_csr_route(a, idx, p, (10, 13), op=op,
                alg="csr_nnz_segment_panel_atomic", config={"atomic_mode": mode})
            output_types = [dtype, torch.float32] if dtype in (torch.float16, torch.bfloat16) else [dtype]
            for output_dtype in output_types:
                out = torch.full((effective.shape[0], 2 * n), float("nan"), dtype=output_dtype, device=device)[:, ::2]
                y, ms, meta = module.flagsparse_spmm_csr_run(prepared, raw_b, op_b=op_b,
                    out=out, out_dtype=output_dtype, return_time=True, return_meta=True, timing=True)
                assert y is out
                assert ms == pytest.approx(meta["gpu_ms"] + meta["process_cpu_ms"])
                assert meta["atomic_mode"] == mode
                assert meta["descriptor_peak_bytes_estimate"] == 0
                assert meta["process_cpu_ms"] == 0
                rtol, atol = close_tolerances(output_dtype)
                expected = (effective @ b_cpu.to(golden_dtype)).to(output_dtype)
                torch.testing.assert_close(y.cpu(), expected, rtol=rtol, atol=atol)
            with pytest.raises(ValueError):
                module.flagsparse_spmm_csr_run(prepared, raw_b, op="trans" if op == "non" else "non", op_b=op_b)
        torch.testing.assert_close(a, original_a, rtol=0, atol=0)
        torch.testing.assert_close(raw_b, original_b, rtol=0, atol=0)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmm_csr
@pytest.mark.parametrize("shape,n", [((0, 3), 7), ((3, 0), 7), ((3, 4), 0), ((3, 4), 7)])
def test_csr_nnz_atomic_empty_output(shape, n):
    import importlib
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
    device = accelerator_device()
    a = torch.empty(0, device=device)
    idx = torch.empty(0, dtype=torch.int32, device=device)
    ptr = torch.zeros(shape[0] + 1, dtype=torch.int64, device=device)
    b = torch.ones((shape[1], n), device=device)
    out = torch.full((shape[0], n), float("nan"), device=device)
    try:
        prepared = module.prepare_spmm_csr_route(a, idx, ptr, shape, alg="csr_nnz_segment_panel_atomic")
        y = module.flagsparse_spmm_csr_run(prepared, b, out=out)
        assert y is out
        torch.testing.assert_close(y, torch.zeros_like(y), rtol=0, atol=0)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmm_csr
@pytest.mark.parametrize("block_nnz", [32, 64, 128])
@pytest.mark.parametrize("atomic_mode", ["boundary", "all"])
def test_csr_nnz_atomic_owner_bounds(block_nnz, atomic_mode):
    """Scalar endpoints and vector owners must skip repeated CSR pointers."""
    import importlib
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
    device = accelerator_device()
    t = block_nnz
    ptr = torch.tensor([0, 0, 0, t, t, t + 3, t + 3, 3 * t + 5, 3 * t + 5],
                       dtype=torch.int64, device=device)
    nnz = 3 * t + 5
    values = torch.ones(nnz, device=device)
    indices = (torch.arange(nnz, device=device) % 7).to(torch.int32)
    b = torch.ones((7, 9), device=device)
    out = torch.full((8, 18), float("nan"), device=device)[:, ::2]
    try:
        prepared = module.prepare_spmm_csr_route(
            values, indices, ptr, (8, 7), alg="csr_nnz_segment_panel_atomic",
            config={"block_nnz": t, "atomic_mode": atomic_mode},
        )
        actual = module.flagsparse_spmm_csr_run(prepared, b, out=out)
        expected = (ptr[1:] - ptr[:-1]).float()[:, None].expand(8, 9)
        assert actual is out
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmm_csr
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32,
                                   torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("n", [1, 7])
def test_csr_nnz_atomic_single_execution_row(dtype, op, n):
    """M=1 and unit strides must compile after scalar specialization."""
    import importlib
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable

    module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
    device = accelerator_device()
    shape = (1, 2) if op == "non" else (2, 1)
    values = torch.tensor([0.25, -0.125], dtype=dtype, device=device)
    if dtype.is_complex:
        values = values + 0.125j
    idx = torch.tensor([0, 1] if op == "non" else [0, 0], dtype=torch.int32, device=device)
    ptr = torch.tensor([0, 2] if op == "non" else [0, 1, 2], dtype=torch.int64, device=device)
    b_cpu = (torch.arange(2 * n).reshape(2, n).double() / 8 + 0.25).to(dtype)
    if dtype.is_complex:
        b_cpu = b_cpu + 0.25j
    b = b_cpu.to(device)
    ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
    row = values.cpu().to(ref_dtype)
    if op == "conj":
        row = row.conj()
    reference = row.reshape(1, 2) @ b_cpu.to(ref_dtype)
    try:
        for mode in ("boundary", "all"):
            prepared = module.prepare_spmm_csr_route(values, idx, ptr, shape, op=op,
                alg="csr_nnz_segment_panel_atomic", config={"atomic_mode": mode})
            output_types = [dtype, torch.float32] if dtype in (torch.float16, torch.bfloat16) else [dtype]
            for output_dtype in output_types:
                out = torch.full((1, n), float("nan"), dtype=output_dtype, device=device)
                actual = module.flagsparse_spmm_csr_run(prepared, b, out=out, out_dtype=output_dtype)
                assert actual is out
                rtol, atol = close_tolerances(output_dtype)
                torch.testing.assert_close(actual.cpu(), reference.to(output_dtype), rtol=rtol, atol=atol)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmm_csr
@pytest.mark.parametrize("alg", ["csr_base", "spmm_csr_alg2"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64,
                                  torch.complex64, torch.complex128],
                         ids=["f16", "bf16", "f32", "f64", "c64", "c128"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("view_kind", ["negative", "conjugate", "negative_conjugate"])
def test_spmm_csr_registered_lazy_sparse_values(alg, dtype, op, view_kind, record_property):
    from importlib import import_module
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    module = import_module("flagsparse.sparse_operations.spmm_csr")
    device = accelerator_device()
    source = torch.tensor([1, -.5, 2, .25], dtype=dtype, device=device)
    if dtype.is_complex:
        source += torch.tensor([.5j, 1j, -.25j, 2j], dtype=dtype, device=device)
    values = source.conj() if "conjugate" in view_kind else source
    if "negative" in view_kind:
        values = torch._neg_view(values)
    indices = torch.tensor([0, 2, 1, 3], dtype=torch.int32, device=device)
    ptr = torch.tensor([0, 2, 2, 4], dtype=torch.int32, device=device)
    inner, outer = (4, 3) if op == "non" else (3, 4)
    B = (torch.arange(inner * 7, device=device).reshape(inner, 7).to(dtype) + 1) / 16
    if dtype.is_complex:
        B = B + .25j
    ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
    matrix = torch.zeros((3, 4), dtype=ref_dtype)
    matrix.index_put_((torch.tensor([0, 0, 2, 2]), indices.cpu().long()),
                      values.resolve_conj().resolve_neg().cpu().to(ref_dtype), accumulate=True)
    matrix = matrix if op == "non" else matrix.T if op == "trans" else matrix.mH
    output_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    expected = (matrix @ B.cpu().to(ref_dtype)).to(output_dtype)
    out = torch.full((outer, 14), float("nan"), dtype=output_dtype, device=device)[:, ::2]
    original = source.clone()
    try:
        plan = module.prepare_spmm_csr_route(values, indices, ptr, (3, 4), alg=alg, op=op)
        result = module.flagsparse_spmm_csr_run(plan, B, out=out)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    assert result is out
    rtol, atol = close_tolerances(output_dtype)
    torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(source, original, rtol=0, atol=0)
    # Preparing/running must not clear view bits on the user's tensor.
    assert values.is_neg() == ("negative" in view_kind)
    assert values.is_conj() == ("conjugate" in view_kind and dtype.is_complex)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           output_dtype=str(output_dtype), opA=op, opB="non").items():
        record_property(key, value)
