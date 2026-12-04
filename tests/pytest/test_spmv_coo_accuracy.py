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
    flagsparse_spmv_coo,
    flagsparse_spmv_coo_tocsr,
    prepare_spmv_coo,
    prepare_spmv_coo_tocsr,
)
import flagsparse.sparse_operations.spmv_coo as spmv_coo_mod
from flagsparse.sparse_operations import _common as common
from tests import reference_utils

from tests.pytest.accuracy_utils import (
    ACCELERATOR_REQUIRED,
    accelerator_available,
    accelerator_device,
    close_tolerances,
    golden_device,
)
from tests.pytest.param_shapes import (
    SPMV_COO_DTYPES,
    SPMV_COO_DTYPE_IDS,
    SPMV_MN_SHAPES,
)

pytestmark = pytest.mark.skipif(not accelerator_available(), reason=ACCELERATOR_REQUIRED)


_TOCSR_DTYPES = (torch.float32, torch.float64)
_TOCSR_DTYPE_IDS = ("float32", "float64")


def _random_dense(shape, dtype, device):
    if dtype in (torch.float32, torch.float64):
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
    if dtype == torch.float32:
        return torch.float64
    if dtype == torch.complex64:
        return torch.complex128
    return dtype


def _random_coo_mn(M, N, dtype, device):
    """COO arrays on ``device``, dense oracle copy on CPU.

    Built on the golden device with only the operator's inputs copied over:
    ``torch.where`` has no muDNN kernel for float64/complex on Moore Threads.  The
    sparse tensor stays on CPU too -- torch.sparse has no working matmul on MUSA, so
    a reference that needs it (``test_spmv_coo_tocsr_*``) must evaluate there.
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
    sp = dense.to_sparse_coo().coalesce()
    return sp.values().to(device), sp.indices().to(device), dense


def _tol(dtype):
    # Same policy as test_spmv_csr_accuracy: fp32 and complex64 accumulate in
    # fp32-precision components and carry ordinary order-dependent fp32 SpMV error.
    # The golden reference now runs on CPU in fp64, so it no longer happens to share
    # the kernel's summation order -- a 1.3e-6 tolerance turned that into a flake at
    # 160x1024. fp64 and complex128 accumulate in fp64 and keep the strict tolerance.
    if dtype in (torch.float32, torch.float16, torch.bfloat16, torch.complex64):
        return 1e-3, 1e-3
    return close_tolerances(dtype)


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
    """Compare on the golden device; the reference never leaves CPU."""
    rtol, atol = _tol(dtype)
    ref_dtype = _reference_dtype(dtype)
    golden = golden_device()
    assert torch.allclose(
        actual.to(device=golden, dtype=ref_dtype),
        expected.to(device=golden, dtype=ref_dtype),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.spmv_coo
@pytest.mark.parametrize("M, N", SPMV_MN_SHAPES)
@pytest.mark.parametrize("dtype", SPMV_COO_DTYPES, ids=SPMV_COO_DTYPE_IDS)
@pytest.mark.parametrize(
    "index_dtype", [torch.int32, torch.int64], ids=["int32", "int64"]
)
@pytest.mark.parametrize("op", ["non", "trans", "conj"], ids=["non", "trans", "conj"])
def test_spmv_coo_matches_dense_reference(M, N, dtype, index_dtype, op):
    device = accelerator_device()
    data, indices, dense = _random_coo_mn(M, N, dtype, device)
    row = indices[0].to(index_dtype).contiguous()
    col = indices[1].to(index_dtype).contiguous()
    x_len = M if _op_transposes(op) else N
    x = _make_x(x_len, dtype, golden_device())
    ref_dtype = _reference_dtype(dtype)
    if common._use_scipy_accuracy_reference():
        matrix = reference_utils.scipy_coo(
            data, indices[0], indices[1], (M, N), ref_dtype
        )
        ref = reference_utils.as_torch(
            reference_utils.spmv(matrix, x, ref_dtype, op=op), ref_dtype, golden_device()
        ).to(dtype)
    else:
        ref = (_apply_dense_op(dense, op).to(ref_dtype) @ x.to(ref_dtype)).to(dtype)
    out = flagsparse_spmv_coo(data, row, col, x.to(device), shape=(M, N), op=op)
    _assert_close(out, ref, dtype)


@pytest.mark.spmv_coo
def test_spmv_coo_prepared_reuses_structure_across_ops():
    device = accelerator_device()
    data, indices, dense = _random_coo_mn(8, 10, torch.complex64, device)
    row = indices[0].to(torch.int32).contiguous()
    col = indices[1].to(torch.int32).contiguous()
    prepared = prepare_spmv_coo(data, row, col, (8, 10))

    x_non = _make_x(10, torch.complex64, golden_device())
    ref_non = dense.to(torch.complex128) @ x_non.to(torch.complex128)
    out_non = flagsparse_spmv_coo(x=x_non.to(device), prepared=prepared, op="non")
    _assert_close(out_non, ref_non.to(torch.complex64), torch.complex64)

    x_trans = _make_x(8, torch.complex64, golden_device())
    ref_trans = dense.t().to(torch.complex128) @ x_trans.to(torch.complex128)
    out_trans = flagsparse_spmv_coo(x=x_trans.to(device), prepared=prepared, op="trans")
    _assert_close(out_trans, ref_trans.to(torch.complex64), torch.complex64)

    ref_conj = dense.conj().t().to(torch.complex128) @ x_trans.to(torch.complex128)
    out_conj = flagsparse_spmv_coo(x=x_trans.to(device), prepared=prepared, op="conj")
    _assert_close(out_conj, ref_conj.to(torch.complex64), torch.complex64)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("op", ["trans", "conj"], ids=["trans", "conj"])
def test_spmv_coo_runtime_launch_matches_public_api_for_ops(op):
    device = accelerator_device()
    data, indices, _dense = _random_coo_mn(7, 9, torch.complex64, device)
    row = indices[0].to(torch.int32).contiguous()
    col = indices[1].to(torch.int32).contiguous()
    x = _make_x(7, torch.complex64, golden_device()).to(device)

    expected = flagsparse_spmv_coo(data, row, col, x, shape=(7, 9), op=op)
    launch = spmv_coo_mod._prepare_spmv_coo_launch_from_raw(
        data=data,
        row=row,
        col=col,
        shape=(7, 9),
        sort_by_row=True,
        op=op,
    )
    actual = spmv_coo_mod._run_spmv_coo_prepared_with_fallback(
        launch,
        x,
        block_size=256,
        num_warps=4,
        block_inner=128,
    )
    _assert_close(actual, expected, torch.complex64)


@pytest.mark.spmv_coo
def test_spmv_coo_prepared_explicit_transpose_conflict_rejected():
    device = accelerator_device()
    data, indices, _dense = _random_coo_mn(8, 10, torch.float32, device)
    row = indices[0].to(torch.int32).contiguous()
    col = indices[1].to(torch.int32).contiguous()
    prepared = prepare_spmv_coo(data, row, col, (8, 10), transpose=True)
    x = torch.randn(10, dtype=torch.float32, device=golden_device()).to(device)
    with pytest.raises(ValueError, match="transpose conflicts with op"):
        flagsparse_spmv_coo(x=x, prepared=prepared, op="non", transpose=True)


@pytest.mark.spmv_coo
def test_spmv_coo_int64_auto_fallback_to_int32(monkeypatch):
    if spmv_coo_mod._is_ascend_runtime():
        pytest.skip("Ascend uses the index_add path instead of the Triton fallback")
    device = accelerator_device()
    data, indices, dense = _random_coo_mn(12, 9, torch.float32, device)
    row = indices[0].to(torch.int64).contiguous()
    col = indices[1].to(torch.int64).contiguous()
    x = torch.randn(9, dtype=torch.float32, device=golden_device())
    ref = dense.to(torch.float64) @ x.to(torch.float64)
    x = x.to(device)
    state = {"forced_once": False}
    original = spmv_coo_mod._triton_spmv_coo_kernel

    def fail_int64_once(prepared, x_in, block_size, num_warps, block_inner):
        if prepared.row.dtype == torch.int64 and not state["forced_once"]:
            state["forced_once"] = True
            raise RuntimeError("forced int64 launch failure")
        return original(prepared, x_in, block_size, num_warps, block_inner)

    monkeypatch.setattr(spmv_coo_mod, "_triton_spmv_coo_kernel", fail_int64_once)
    out = flagsparse_spmv_coo(
        data,
        row,
        col,
        x,
        shape=(12, 9),
        index_fallback_policy="auto",
    )
    assert state["forced_once"]
    rtol, atol = _tol(torch.float32)
    assert torch.allclose(
        out.to(device=ref.device, dtype=torch.float64), ref, rtol=rtol, atol=atol
    )


@pytest.mark.spmv_coo_tocsr
@pytest.mark.parametrize("M, N", SPMV_MN_SHAPES)
@pytest.mark.parametrize("dtype", _TOCSR_DTYPES, ids=_TOCSR_DTYPE_IDS)
def test_spmv_coo_tocsr_matches_torch(M, N, dtype):
    device = accelerator_device()
    data, indices, dense = _random_coo_mn(M, N, dtype, device)
    row = indices[0].contiguous()
    col = indices[1].contiguous()
    x = _random_dense((N,), dtype, golden_device())
    # torch.sparse stays the reference this test is named for, but evaluated on CPU:
    # it has no working matmul on MUSA (aten::addmm is unregistered for Sparsemusa).
    Asp = dense.to_sparse_coo().coalesce()
    ref = torch.sparse.mm(Asp, x.unsqueeze(1)).squeeze(1)
    out = flagsparse_spmv_coo_tocsr(data, row, col, x.to(device), shape=(M, N))
    rtol, atol = _tol(dtype)
    assert torch.allclose(out.to(ref.device), ref, rtol=rtol, atol=atol)


@pytest.mark.spmv_coo_tocsr
def test_spmv_coo_tocsr_prepared_path_matches_torch():
    device = accelerator_device()
    M, N = 8, 10
    dtype = torch.float32
    data, indices, dense = _random_coo_mn(M, N, dtype, device)
    row = indices[0].contiguous()
    col = indices[1].contiguous()
    x = _random_dense((N,), dtype, golden_device())
    prepared = prepare_spmv_coo_tocsr(data, row, col, (M, N))
    Asp = dense.to_sparse_coo().coalesce()
    ref = torch.sparse.mm(Asp, x.unsqueeze(1)).squeeze(1)
    out = flagsparse_spmv_coo_tocsr(x=x.to(device), prepared=prepared)
    rtol, atol = _tol(torch.float32)
    assert torch.allclose(out.to(ref.device), ref, rtol=rtol, atol=atol)


# Explicit migrated algorithms share this operator's marker, golden and tolerance.
@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.float16, torch.float16), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32), (torch.float64, torch.float64),
    (torch.complex64, torch.complex64), (torch.complex128, torch.complex128),
], ids=["f16", "f16_f32", "bf16", "bf16_f32", "f32", "f64", "c64", "c128"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("mode", ["classify", "segment", "none"])
def test_spmv_coo_runclass_native(dtype, output_dtype, op, mode, record_property):
    import importlib
    from flagsparse.sparse_operations._spmm_csr_config import BackendCapabilityUnavailable

    module = importlib.import_module("flagsparse.sparse_operations.spmv_coo")
    device = accelerator_device()
    tile = 128
    # Single-owner block, nonadjacent duplicates, mixed runs, deceptive tail.
    owner = torch.cat((torch.ones(tile, dtype=torch.int64),
                       (torch.arange(tile) % 2) * 4 + 3,
                       (torch.arange(tile) // 2 % 2) * 4 + 3,
                       torch.tensor([3, 7, 3])))
    other = torch.arange(owner.numel()) % 11
    row, col = (owner, other) if op == "non" else (other, owner)
    shape = (9, 13) if op == "non" else (13, 9)
    values = (torch.arange(owner.numel(), dtype=torch.float64) % 9 - 4) / 64
    if dtype.is_complex:
        values = torch.complex(values, values.flip(0) / 2)
    values = values.to(dtype)
    golden_dtype = torch.complex128 if dtype.is_complex else torch.float64
    matrix = torch.zeros(shape, dtype=golden_dtype)
    matrix.index_put_((row, col), values.to(golden_dtype), accumulate=True)
    effective = matrix if op == "non" else matrix.T.conj() if op == "conj" else matrix.T
    x = ((torch.arange(13, dtype=torch.float64) % 5 - 2) / 8).to(dtype)
    if dtype.is_complex:
        x = torch.complex(x.real, x.real.flip(0) / 2)
    expected = (effective @ x.to(golden_dtype)).to(output_dtype)
    from tests.pytest.conftest import QUICK_MODE
    index_pairs = [(torch.int32, torch.int64)] if QUICK_MODE else [
        (torch.int32, torch.int32), (torch.int32, torch.int64),
        (torch.int64, torch.int32), (torch.int64, torch.int64)]
    record_property("algorithm", "coo_runclass_atomic")
    record_property("compute_dtype", str(torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype))
    for key, value in dict(a_dtype=str(dtype), rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           op_a=op, op_b="non").items():
        record_property(key, value)
    for ri, ci in index_pairs:
        args = values.to(device), row.to(device=device, dtype=ri), col.to(device=device, dtype=ci)
        rhs = torch.empty(26, device=device, dtype=dtype)[::2]
        rhs.copy_(x.to(device))
        snapshots = [t.clone() for t in (*args, rhs)]
        out = torch.full((18,), float("nan"), device=device, dtype=output_dtype)[::2]
        try:
            prepared = module.prepare_spmv_coo(*args, shape, op=op,
                alg="coo_runclass_atomic", config={"local_reduce": mode})
            result, meta = module.flagsparse_spmv_coo_run(prepared, rhs, out=out,
                out_dtype=output_dtype, return_meta=True, timing=True)
        except BackendCapabilityUnavailable as exc:
            pytest.skip(str(exc))
        assert result is out
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
        assert meta["alg_resolved"] == "coo_runclass_atomic"
        assert meta["local_reduce"] == mode
        assert meta["operator_ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
        for current, saved in zip((*args, rhs), snapshots):
            torch.testing.assert_close(current, saved, rtol=0, atol=0)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("shape,count", [((9, 11), 257), ((9, 11), 0), ((0, 0), 0), ((0, 11), 0)])
def test_spmv_coo_runclass_empty_and_single_tail(op, shape, count):
    import importlib
    from flagsparse.sparse_operations._spmm_csr_config import BackendCapabilityUnavailable

    module = importlib.import_module("flagsparse.sparse_operations.spmv_coo")
    device = accelerator_device()
    values = torch.ones(count, device=device)
    indices = torch.zeros(count, dtype=torch.int32, device=device)
    inner, outer = (shape[1], shape[0]) if op == "non" else (shape[0], shape[1])
    out = torch.full((outer,), float("nan"), device=device)
    try:
        result = module.flagsparse_spmv_coo(values, indices, indices, torch.ones(inner, device=device),
            shape, alg="coo_runclass_atomic", op=op, out=out)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    expected = torch.zeros(outer)
    if count:
        expected[0] = count
    assert result is out
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("policy", ["auto", "strict"])
def test_spmv_coo_runclass_fallback_and_isolation(policy, monkeypatch):
    import importlib
    from flagsparse.sparse_operations._spmm_csr_config import BackendCapabilityUnavailable

    module = importlib.import_module("flagsparse.sparse_operations.spmv_coo")
    device = accelerator_device()
    data = torch.tensor([1, .00390625], dtype=torch.float16, device=device)
    row = torch.zeros(2, dtype=torch.int64, device=device)
    col = row.clone()
    x = torch.tensor([1.0078125], dtype=data.dtype, device=device)
    out = torch.full((2,), float("nan"), device=device)[::2]
    def forbidden(*args, **kwargs):
        raise AssertionError("runclass must not sort/build a row-run plan")
    monkeypatch.setattr(module, "_coo_sorted_runs", forbidden)
    original = module._launch_coo_extension
    calls = []

    class InjectedIndexCompatibilityError(RuntimeError):
        """Only the injected launch failure satisfies the strict-policy check."""

    def inject(a, r, c, starts, rhs, shape, alg, cfg, conj=False, compute_dtype=None, out=None):
        calls.append((r.dtype, alg, dict(cfg), compute_dtype))
        assert starts is None and alg == "coo_runclass_atomic"
        assert "blocks_per_program" not in cfg
        if r.dtype == torch.int64:
            raise InjectedIndexCompatibilityError("int64 indices unsupported (injected compatibility failure)")
        return original(a, r, c, starts, rhs, shape, alg, cfg, conj, compute_dtype, out)
    monkeypatch.setattr(module, "_launch_coo_extension", inject)
    try:
        # Deliberately bind stream-only config to the prepared object. Selecting
        # runclass without config must resolve its own defaults.
        prepared = module.prepare_spmv_coo(data, row, col, (1, 1),
            alg="coo_segmented_stream_atomic", config={"blocks_per_program": 4},
            index_fallback_policy=policy)
        if policy == "strict":
            with pytest.raises(InjectedIndexCompatibilityError, match="int64 indices unsupported"):
                module.flagsparse_spmv_coo_run(prepared, x, alg="coo_runclass_atomic", out=out)
            assert len(calls) == 1
            return
        result, meta = module.flagsparse_spmv_coo_run(prepared, x, alg="coo_runclass_atomic",
                                                    out=out, out_dtype=torch.float32, return_meta=True)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    assert result is out
    assert [call[0] for call in calls] == [torch.int64, torch.int32]
    assert all(call[3] == torch.float32 for call in calls)
    assert meta["fallback_reason"] and meta["alg_resolved"] == "coo_runclass_atomic"
    expected = (data.cpu().double().sum() * x.cpu().double()).float()
    rtol, atol = close_tolerances(torch.float32)
    torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
    assert not torch.equal(expected, expected.half().float())


_MIGRATED_ROUTES = (('coo_segmented_atomic', 'non'), ('coo_segmented_atomic', 'trans'), ('coo_segmented_atomic', 'conj'), ('coo_rowrun_subgroup', 'non'), ('coo_rowrun_subgroup', 'trans'), ('coo_rowrun_subgroup', 'conj'), ('coo_segmented_stream_atomic', 'non'), ('coo_segmented_stream_atomic', 'trans'), ('coo_segmented_stream_atomic', 'conj'))


@pytest.mark.spmv_coo
@pytest.mark.parametrize("alg,op", _MIGRATED_ROUTES, ids=[f"{a}-{o}" for a, o in _MIGRATED_ROUTES])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.complex64, torch.complex128], ids=["float16", "float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])

def test_spmv_coo_migrated_routes(alg, op, dtype, index_dtype):
    import importlib
    from tests.pytest.conftest import QUICK_MODE

    module = importlib.import_module("flagsparse.sparse_operations.spmv_coo")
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
    first, second = rows.to(device=device, dtype=index_dtype), cols.to(device=device, dtype=index_dtype)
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
        prepared = module.prepare_spmv_coo(data, first, second, shape, op=op, alg=alg)
        backing = torch.full((expected.numel() * 2,), float("nan"), dtype=dtype, device=device)
        out = backing[::2]
        result = module.flagsparse_spmv_coo_run(prepared, operand, out=out)
        direct = module.flagsparse_spmv_coo(data, first, second, operand, shape, op=op, alg=alg)
    except NotImplementedError as exc:
        pytest.skip(f"backend capability unavailable: {exc}")
    assert result is out
    rtol, atol = close_tolerances(dtype)
    torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(direct.cpu(), expected, rtol=rtol, atol=atol)
    with pytest.raises(ValueError, match="op"):
        module.flagsparse_spmv_coo_run(prepared, operand, op="trans" if op == "non" else "non")


    with pytest.raises(ValueError, match="sort_by_row"):
        module.prepare_spmv_coo(data, first, second, shape, op=op, alg=alg,
                                sort_by_row=alg != "coo_rowrun_subgroup")

@pytest.mark.spmv_coo
@pytest.mark.parametrize("blocks,reduce", [(1, "segment"), (2, "segment"), (4, "segment"), (8, "segment"), (2, "none")])
@pytest.mark.parametrize("dtype,output_dtype", [(torch.float32, torch.float32), (torch.complex64, torch.complex64), (torch.float16, torch.float16), (torch.float16, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_coo_stream_carry_boundaries(blocks, reduce, dtype, output_dtype, op):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    try:
        import importlib

        module = importlib.import_module("flagsparse.sparse_operations.spmv_coo")
        device = accelerator_device()
        count = 521
        # A long adjacent run crosses both block and program boundaries; remaining
        # coordinates revisit the same output non-contiguously, including a tail.
        rows = torch.cat((torch.zeros(401, dtype=torch.int64), torch.arange(120) % 5))
        cols = torch.arange(count) % 7
        data = (torch.arange(count, dtype=torch.float64) % 9 - 4) / 16
        if dtype.is_complex:
            data = torch.complex(data, data.flip(0) / 2)
        data = data.to(dtype)
        shape = (5, 7)
        golden_dtype = torch.complex128 if dtype.is_complex else torch.float64
        matrix = torch.zeros(shape, dtype=golden_dtype)
        matrix.index_put_((rows, cols), data.to(golden_dtype), accumulate=True)
        matrix = matrix if op == "non" else matrix.T.conj() if op == "conj" else matrix.T
        operand = torch.ones(matrix.shape[1], dtype=golden_dtype)
        operand = operand.to(dtype)
        expected = (matrix @ operand.to(golden_dtype)).to(output_dtype)
        cfg = dict(block_nnz=32, blocks_per_program=blocks, local_reduce=reduce)
        from flagsparse.sparse_operations._common import _backend_name
        if 'coo_segmented_stream_atomic' not in module.list_spmv_coo_algorithms(
            op=op, dtype=dtype, rhs_dtype=dtype, out_dtype=output_dtype, backend=_backend_name()
        ):
            pytest.skip("algorithm does not declare this type/op/backend combination")
        prepared = module.prepare_spmv_coo(data.to(device), rows.to(device), cols.to(device), shape,
            op=op, alg="coo_segmented_stream_atomic", config=cfg)
        out = torch.full((expected.shape[0] * 2,), float("nan"), dtype=output_dtype, device=device)[::2]
        actual, meta = module.flagsparse_spmv_coo_run(prepared, operand.to(device), out=out, out_dtype=output_dtype, return_meta=True, timing=True)
        assert actual is out
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        assert meta["operator_ms"] == meta["gpu_ms"]
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_coo
@pytest.mark.parametrize("alg,op", _MIGRATED_ROUTES)
@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 5), (3, 5)])
def test_spmv_coo_migrated_empty(alg, op, shape):
    import importlib

    module = importlib.import_module("flagsparse.sparse_operations.spmv_coo")
    device = accelerator_device()
    data = torch.empty(0, dtype=torch.float32, device=device)
    first = torch.empty(0, dtype=torch.int64, device=device)
    second = first
    input_rows, output_rows = shape[1], shape[0]
    if op != "non":
        input_rows, output_rows = output_rows, input_rows
    operand = torch.ones((input_rows,), device=device)
    out = torch.full((output_rows,), float("nan"), device=device)
    try:
        prepared = module.prepare_spmv_coo(data, first, second, shape, op=op, alg=alg)
        result = module.flagsparse_spmv_coo_run(prepared, operand, out=out)
    except NotImplementedError as exc:
        pytest.skip(str(exc))
    assert result is out
    assert torch.equal(result.cpu(), torch.zeros_like(result.cpu()))


from tests.pytest.conftest import QUICK_MODE as _MIXED_QUICK_MODE


@pytest.mark.parametrize("index_pair", [(torch.int32, torch.int64)] if _MIXED_QUICK_MODE else [
    (torch.int32, torch.int32), (torch.int32, torch.int64),
    (torch.int64, torch.int32), (torch.int64, torch.int64),
], ids=lambda pair: "/".join(str(dtype).removeprefix("torch.") for dtype in pair))
@pytest.mark.spmv_coo
@pytest.mark.parametrize("alg,op", [('coo_stream_prefetch_mixed', 'non'), ('coo_stream_prefetch_mixed', 'trans'), ('coo_stream_prefetch_mixed', 'conj'),
    ('coo_runclass_atomic', 'non'), ('coo_runclass_atomic', 'trans'), ('coo_runclass_atomic', 'conj'),
    ('coo_segmented_atomic', 'non'),
    ('coo_segmented_atomic', 'trans'),
    ('coo_segmented_atomic', 'conj'),
    ('coo_rowrun_subgroup', 'non'),
    ('coo_rowrun_subgroup', 'trans'),
    ('coo_rowrun_subgroup', 'conj'),
    ('coo_segmented_stream_atomic', 'non'),
    ('coo_segmented_stream_atomic', 'trans'),
    ('coo_segmented_stream_atomic', 'conj'),
    ('coo_rowrun', 'non'),
    ('coo_rowrun', 'trans'),
    ('coo_rowrun', 'conj'),
    ('coo_atomic', 'non'),
    ('coo_atomic', 'trans'),
    ('coo_atomic', 'conj'),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["f16", "bf16"])
@pytest.mark.parametrize("wide", [False, True], ids=["same_out", "f32_out"])
def test_spmv_coo_registered_half_combinations(alg, op, dtype, wide, index_pair):
    """Exercise the selected kernel, including a result not exactly representable in half."""
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    try:
        import importlib

        module = importlib.import_module("flagsparse.sparse_operations.spmv_coo")
        device = accelerator_device()
        values = torch.tensor([1, 0.00390625, -0.125, 0.5], dtype=dtype, device=device)
        first = torch.tensor([0, 0, 0, 2], dtype=index_pair[0], device=device)
        second = torch.tensor([0, 0, 1, 2], dtype=index_pair[1], device=device)
        matrix = torch.zeros((3, 4), dtype=torch.float64)
        matrix.index_put_(
            (torch.tensor([0, 0, 0, 2]), torch.tensor([0, 0, 1, 2])),
            values.cpu().double(), accumulate=True,
        )
        inner = 4 if op == "non" else 3
        effective = torch.full((inner,), 1.0078125, dtype=dtype, device=device)
        operand = effective
        extra = {}
        output_dtype = torch.float32 if wide else dtype
        expected = ((matrix if op == "non" else matrix.T) @ effective.cpu().double()).to(output_dtype)
        backing = torch.full((*expected.shape[:-1], expected.shape[-1] * 2),
                             float("nan"), dtype=output_dtype, device=device)
        out = backing[..., ::2]
        originals = [tensor.clone() for tensor in (values, first, second, operand)]
        from flagsparse.sparse_operations._common import _backend_name
        if alg not in module.list_spmv_coo_algorithms(
            op=op, dtype=dtype, rhs_dtype=dtype, out_dtype=output_dtype, backend=_backend_name()
        ):
            pytest.skip("algorithm does not declare this type/op/backend combination")
        prepared = module.prepare_spmv_coo(values, first, second, (3, 4), op=op, alg=alg)
        result = module.flagsparse_spmv_coo_run(
            prepared, operand, out=out, out_dtype=output_dtype, **extra
        )
        assert result is out
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
        direct = module.flagsparse_spmv_coo(
            values, first, second, operand, (3, 4), alg=alg, op=op,
            out_dtype=output_dtype, **extra,
        )
        torch.testing.assert_close(direct, result, rtol=rtol, atol=atol)
        for actual, original in zip((values, first, second, operand), originals):
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
        conflicting = dtype if wide else torch.float32
        with pytest.raises(ValueError, match="conflicts"):
            module.flagsparse_spmv_coo_run(
                prepared, operand, out=out, out_dtype=conflicting, **extra
            )
        with pytest.raises(ValueError, match="overlap"):
            module.flagsparse_spmv_coo_run(prepared, operand, out=values)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("sort_by_row", [False, True])
def test_spmv_coo_legacy_prepared_wide_output(dtype, op, sort_by_row):
    device = accelerator_device()
    values = torch.tensor([1, 0.00390625], dtype=dtype, device=device)
    row = torch.tensor([0, 0], dtype=torch.int32, device=device)
    col = torch.tensor([0, 0], dtype=torch.int64, device=device)
    prepared = prepare_spmv_coo(values, row, col, (2, 3), sort_by_row=sort_by_row, op=op)
    vector = torch.full((3 if op == "non" else 2,), 1.0078125, dtype=dtype, device=device)
    expected = torch.zeros(2 if op == "non" else 3, dtype=torch.float32)
    expected[0] = (values.cpu().double().sum() * vector[0].cpu().double()).float()
    out = torch.full(expected.shape, float("nan"), device=device)
    result = spmv_coo_mod.flagsparse_spmv_coo_run(prepared, vector, out=out, out_dtype=torch.float32)
    assert result is out
    rtol, atol = close_tolerances(torch.float32)
    torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("config", [None, {'prefetch_blocks': 1, 'blocks_per_program': 1}, {'local_reduce': 'none', 'blocks_per_program': 4}], ids=lambda c: "default" if c is None else str(c))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("wide", [False, True], ids=["same_out", "f32_out"])
@pytest.mark.parametrize("case", ["empty", "tails", "unordered", "zero_axis"])
def test_spmv_coo_independent_mixed_boundaries(config, dtype, wide, case):
    from importlib import import_module
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    module = import_module("flagsparse.sparse_operations.spmv_coo")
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
        # COO does not require sorted owners.
        rows, cols, vals = rows[order], cols[order], vals[order]
    matrix = torch.zeros(shape, dtype=torch.float64)
    matrix.index_put_((rows.long(), cols.long()), vals.double(), accumulate=True)
    values = vals.to(device)
    first, second = rows.to(device=device, dtype=torch.int32), cols.to(device=device, dtype=torch.int64)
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
        prepared = module.prepare_spmv_coo(values, first, second, shape, op=op, alg="coo_stream_prefetch_mixed", config=config)
        result, meta = module.flagsparse_spmv_coo_run(prepared, operand, out=out, out_dtype=output_dtype, return_meta=True)
        assert result is out
        if config is None and case == "tails":
            measured, elapsed, diagnostic = module.flagsparse_spmv_coo_run(
                prepared, operand, out=out, out_dtype=output_dtype,
                return_meta=True, return_time=True, timing=True)
            assert measured is out
            assert elapsed == pytest.approx(diagnostic["gpu_ms"] + diagnostic.get("process_cpu_ms", 0.0))
            assert diagnostic["compute_ms"] >= 0
            assert diagnostic["process_gpu_ms"] >= 0
            with pytest.raises(ValueError, match="op|prepared"):
                module.flagsparse_spmv_coo_run(prepared, operand, op="non" if op == "trans" else "trans")
        rtol, atol = close_tolerances(output_dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
        for actual, original in zip((values, first, second, operand), originals):
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
        assert meta.get("alg_resolved", meta.get("algorithm")) == "coo_stream_prefetch_mixed"
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_coo
@pytest.mark.parametrize("alg", ["coo_rowrun", "coo_atomic", "coo_segmented_stream_atomic"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64],
                         ids=["f16", "bf16", "f32", "f64"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_coo_registered_strided_rhs(alg, dtype, op, record_property):
    """Legacy kernels have no RHS stride parameter; extensions do."""
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    device = accelerator_device()
    values = torch.tensor([2, -.5, 1.5, 3], device=device, dtype=dtype)
    row = torch.tensor([0, 0, 2, 3], device=device, dtype=torch.int32)
    col = torch.tensor([0, 3, 1, 4], device=device, dtype=torch.int64)
    inner, outer = (5, 4) if op == "non" else (4, 5)
    storage = torch.full((inner * 3,), 1000, device=device, dtype=dtype)
    rhs = storage[::3]
    rhs.copy_((torch.arange(inner, device=device) + 1).to(dtype) / 8)
    snapshot = storage.clone()
    matrix = torch.zeros((4, 5), dtype=torch.float64)
    matrix.index_put_((row.cpu().long(), col.cpu().long()), values.cpu().double(), accumulate=True)
    output_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    expected = ((matrix if op == "non" else matrix.T) @ rhs.cpu().double()).to(output_dtype)
    out = torch.full((outer * 2,), float("nan"), device=device, dtype=output_dtype)[::2]
    try:
        plan = spmv_coo_mod.prepare_spmv_coo(values, row, col, (4, 5), alg=alg, op=op)
        actual = spmv_coo_mod.flagsparse_spmv_coo_run(plan, rhs, out=out)
        direct = spmv_coo_mod.flagsparse_spmv_coo(values, row, col, rhs, (4, 5),
                                                alg=alg, op=op, out_dtype=output_dtype)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    rtol, atol = close_tolerances(output_dtype)
    assert actual is out
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(direct.cpu(), expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(storage, snapshot, rtol=0, atol=0)
    for key, value in dict(algorithm=alg, a_dtype=str(dtype), rhs_dtype=str(dtype),
                           output_dtype=str(output_dtype), opA=op, opB="non").items():
        record_property(key, value)


def _check_coo_owner_portfolio(dtype, output_dtype, op, flush_mode, monkeypatch, record_property):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    from tests.pytest.conftest import QUICK_MODE

    device = accelerator_device()
    # Stable chunks followed by a one-lane owner change, then A/B/A owners.
    # The same owner also crosses warp and CTA boundaries; every update must
    # remain atomic even when a whole warp interval belongs to one owner.
    owners = torch.cat((torch.full((512,), 3, dtype=torch.int64),
                        torch.tensor([3] * 31 + [7], dtype=torch.int64),
                        torch.full((256,), 3, dtype=torch.int64),
                        torch.tensor([3, 7, 3, 1, 7, 3, 0] * 31 + [3, 7, 3])))
    others = (torch.arange(owners.numel()) * 7) % 13
    rows, cols = (owners, others) if op == "non" else (others, owners)
    shape = (9, 13) if op == "non" else (13, 9)
    values = (torch.arange(owners.numel(), dtype=torch.float64) % 11 - 5) / 64
    if dtype.is_complex:
        values = torch.complex(values, values.flip(0) / 2)
    values = values.to(dtype)
    golden_dtype = torch.complex128 if dtype.is_complex else torch.float64
    dense = torch.zeros(shape, dtype=golden_dtype)
    dense.index_put_((rows, cols), values.to(golden_dtype), accumulate=True)
    effective = dense if op == "non" else dense.T.conj() if op == "conj" else dense.T
    rhs_cpu = (torch.arange(13, dtype=torch.float64) % 7 - 3) / 8
    if dtype.is_complex:
        rhs_cpu = torch.complex(rhs_cpu, rhs_cpu.flip(0) / 2)
    rhs_cpu = rhs_cpu.to(dtype)
    expected = (effective @ rhs_cpu.to(golden_dtype)).to(output_dtype)

    def forbidden(*args, **kwargs):
        raise AssertionError("owner-stream must not sort or build a row-run plan")
    monkeypatch.setattr(spmv_coo_mod, "_coo_sorted_runs", forbidden)
    index_pairs = [(torch.int32, torch.int64)] if QUICK_MODE else [
        (torch.int32, torch.int32), (torch.int32, torch.int64),
        (torch.int64, torch.int32), (torch.int64, torch.int64)]
    lengths = [256] if QUICK_MODE else [128, 256, 512]
    compute_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    for key, value in dict(algorithm="coo_owner_stream_atomic", a_dtype=str(dtype),
                           rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           compute_dtype=str(compute_dtype), opA=op, opB="non",
                           flush_mode=flush_mode).items():
        record_property(key, value)
    for q in lengths:
        for ri, ci in index_pairs:
            args = values.to(device), rows.to(device=device, dtype=ri), cols.to(device=device, dtype=ci)
            rhs_storage = torch.full((39,), 100, dtype=dtype, device=device)
            rhs = rhs_storage[::3]
            rhs.copy_(rhs_cpu.to(device))
            output_storage = torch.full((18,), float("nan"), dtype=output_dtype, device=device)
            out = output_storage[::2]
            originals = [tensor.clone() for tensor in (*args, rhs_storage)]
            try:
                plan = spmv_coo_mod.prepare_spmv_coo(*args, shape, op=op,
                    alg="coo_owner_stream_atomic", config={"nnz_per_warp": q, "flush_mode": flush_mode})
                result, meta = spmv_coo_mod.flagsparse_spmv_coo_run(
                    plan, rhs, out=out, out_dtype=output_dtype, return_meta=True, timing=True)
                direct = spmv_coo_mod.flagsparse_spmv_coo(*args, rhs, shape, op=op,
                    alg="coo_owner_stream_atomic", config={"nnz_per_warp": q, "flush_mode": flush_mode},
                    out_dtype=output_dtype)
            except BackendCapabilityUnavailable as exc:
                pytest.skip(str(exc))
            assert result is out
            rtol, atol = close_tolerances(output_dtype)
            torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
            torch.testing.assert_close(direct.cpu(), expected, rtol=rtol, atol=atol)
            assert torch.isnan(output_storage[1::2]).all()
            assert meta["alg_resolved"] == "coo_owner_stream_atomic"
            expected_path = ("tle_raw_hcu_owner_stream" if (meta.get("compiler_environment") or {}).get("raw_subgroup_width") == 64
                             else "tle_raw_cuda_owner_stream")
            assert meta["implementation_path"] == expected_path
            assert meta["nnz_per_warp"] == q and meta["flush_mode"] == flush_mode
            assert meta["compute_dtype"] == str(compute_dtype)
            assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            assert meta["process_gpu_ms"] >= 0 and meta["compute_ms"] >= 0
            for current, original in zip((*args, rhs_storage), originals):
                torch.testing.assert_close(current, original, rtol=0, atol=0)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128],
                         ids=["f32", "f64", "c64", "c128"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("flush_mode", ["change", "chunk"])
@pytest.mark.tle_raw
def test_spmv_coo_portfolio_regular(dtype, op, flush_mode, monkeypatch, record_property):
    _check_coo_owner_portfolio(dtype, dtype, op, flush_mode, monkeypatch, record_property)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.float16, torch.float16), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32),
], ids=["f16_f16", "f16_f32", "bf16_bf16", "bf16_f32"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("flush_mode", ["change", "chunk"])
@pytest.mark.tle_raw
def test_spmv_coo_portfolio_mixed(dtype, output_dtype, op, flush_mode, monkeypatch, record_property):
    _check_coo_owner_portfolio(dtype, output_dtype, op, flush_mode, monkeypatch, record_property)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype,output_dtype", [(torch.float32, torch.float32), (torch.float16, torch.float32)],
                         ids=["regular_f32", "mixed_f16_f32"])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("shape,count", [((9, 11), 0), ((0, 0), 0), ((0, 11), 0), ((9, 0), 0), ((9, 11), 1025)])
@pytest.mark.tle_raw
def test_spmv_coo_portfolio_empty_and_warp_tail(op, shape, count, dtype, output_dtype):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    device = accelerator_device()
    values = torch.ones(count, dtype=dtype, device=device)
    indices = torch.zeros(count, dtype=torch.int32, device=device)
    inner, outer = (shape[1], shape[0]) if op == "non" else (shape[0], shape[1])
    out = torch.full((outer * 2,), float("nan"), dtype=output_dtype, device=device)[::2]
    try:
        result = spmv_coo_mod.flagsparse_spmv_coo(values, indices, indices,
            torch.ones(inner, dtype=dtype, device=device), shape, op=op,
            alg="coo_owner_stream_atomic", out=out, out_dtype=output_dtype)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    assert result is out
    expected = torch.zeros(outer)
    if count:
        expected[0] = count
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("policy", ["auto", "strict"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["f16", "bf16"])
@pytest.mark.tle_raw
def test_spmv_coo_portfolio_mixed_fallback_and_contract(policy, dtype, monkeypatch):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    device = accelerator_device()
    values = torch.tensor([1, .00390625], dtype=dtype, device=device)
    row = torch.zeros(2, dtype=torch.int64, device=device)
    col = row.clone()
    rhs = torch.tensor([1.0078125], dtype=dtype, device=device)
    out = torch.full((2,), float("nan"), dtype=torch.float32, device=device)[::2]
    original_launch = spmv_coo_mod._launch_coo_owner_stream
    calls = []

    class InjectedIndexCompatibilityError(RuntimeError):
        """Distinguish the injected index error from missing Raw capabilities."""

    def inject(raw_function, data, r, c, x, shape, cfg, conj=False, compute_dtype=None, out=None):
        calls.append((r.dtype, dict(cfg), compute_dtype))
        assert "blocks_per_program" not in cfg
        if r.dtype == torch.int64:
            raise InjectedIndexCompatibilityError("int64 indices unsupported (injected compatibility failure)")
        return original_launch(raw_function, data, r, c, x, shape, cfg, conj, compute_dtype, out)

    monkeypatch.setattr(spmv_coo_mod, "_launch_coo_owner_stream", inject)
    try:
        prepared = spmv_coo_mod.prepare_spmv_coo(values, row, col, (1, 1),
            alg="coo_segmented_stream_atomic", config={"blocks_per_program": 4},
            index_fallback_policy=policy)
        if policy == "strict":
            with pytest.raises(InjectedIndexCompatibilityError, match="int64 indices unsupported"):
                spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs, alg="coo_owner_stream_atomic", out=out)
            assert len(calls) == 1
            return
        result, meta = spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs,
            alg="coo_owner_stream_atomic", out=out, out_dtype=torch.float32, return_meta=True)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    expected = (values.cpu().double().sum() * rhs.cpu().double()).float()
    assert result is out
    assert [call[0] for call in calls] == [torch.int64, torch.int32]
    assert all(call[2] == torch.float32 for call in calls)
    assert meta["fallback_reason"] and meta["alg_resolved"] == "coo_owner_stream_atomic"
    assert not torch.equal(expected, expected.to(dtype).float())
    rtol, atol = close_tolerances(torch.float32)
    torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
    assert prepared.raw_function is None and prepared.config == {"blocks_per_program": 4}
    with pytest.raises(ValueError, match="op|prepared"):
        spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs, op="trans", alg="coo_owner_stream_atomic")
    with pytest.raises(ValueError, match="conflicts"):
        spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs, alg="coo_owner_stream_atomic", out=out, out_dtype=dtype)
    with pytest.raises(ValueError, match="overlap"):
        spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs, alg="coo_owner_stream_atomic", out=values[:1])


_NONRAW_OWNER_TYPES = [
    pytest.param(torch.float16, torch.float16, id="nonraw_owner-mixed-f16-f16"),
    pytest.param(torch.float16, torch.float32, id="nonraw_owner-mixed-f16-f32"),
    pytest.param(torch.bfloat16, torch.bfloat16, id="nonraw_owner-mixed-bf16-bf16"),
    pytest.param(torch.bfloat16, torch.float32, id="nonraw_owner-mixed-bf16-f32"),
    pytest.param(torch.float32, torch.float32, id="nonraw_owner-regular-f32"),
    pytest.param(torch.float64, torch.float64, id="nonraw_owner-regular-f64"),
    pytest.param(torch.complex64, torch.complex64, id="nonraw_owner-regular-c64"),
    pytest.param(torch.complex128, torch.complex128, id="nonraw_owner-regular-c128"),
]


def _prepare_nonraw_owner(values, row, col, shape, **kwargs):
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    try:
        return spmv_coo_mod.prepare_spmv_coo(values, row, col, shape,
            alg="coo_owner_state_stream_atomic", **kwargs)
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype,output_dtype", _NONRAW_OWNER_TYPES)
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
@pytest.mark.parametrize("flush_mode", ["change", "chunk"])
def test_spmv_coo_nonraw_owner_native(dtype, output_dtype, op, flush_mode, monkeypatch, record_property):
    from tests.pytest.param_shapes import QUICK_MODE
    device = accelerator_device()
    # Stable state crosses programs, one lane changes, then nonmonotone A/B/A.
    # The final partial chunk must flush the previously valid lanes first.
    owners = torch.cat((torch.full((512,), 3, dtype=torch.int64),
                        torch.tensor([3] * 63 + [7]), torch.full((192,), 3, dtype=torch.int64),
                        torch.tensor([3, 7, 3, 0, 7, 3, 1] * 31 + [3, 7, 3])))
    others = torch.arange(owners.numel(), dtype=torch.int64) * 7 % 13
    rows, cols = (owners, others) if op == "non" else (others, owners)
    shape = (9, 13) if op == "non" else (13, 9)
    values = (torch.arange(owners.numel(), dtype=torch.float64) % 9 - 4) / 32
    if dtype.is_complex:
        values = torch.complex(values, values.flip(0) / 2)
    values = values.to(dtype)
    golden_dtype = torch.complex128 if dtype.is_complex else torch.float64
    dense = torch.zeros(shape, dtype=golden_dtype)
    dense.index_put_((rows, cols), values.to(golden_dtype), accumulate=True)
    dense = dense if op == "non" else dense.T.conj() if op == "conj" else dense.T
    rhs_cpu = (torch.arange(13, dtype=torch.float64) % 7 - 3) / 8
    if dtype.is_complex:
        rhs_cpu = torch.complex(rhs_cpu, rhs_cpu.flip(0) / 2)
    rhs_cpu = rhs_cpu.to(dtype)
    expected = (dense @ rhs_cpu.to(golden_dtype)).to(output_dtype)

    def forbidden(*args, **kwargs):
        raise AssertionError("nonraw owner state entered sorting, Raw or an old computation")
    for name in ("_coo_sorted_runs", "_prepare_coo_owner_raw", "_launch_coo_owner_stream", "_launch_coo_extension"):
        monkeypatch.setattr(spmv_coo_mod, name, forbidden)
    index_pairs = [(torch.int64, torch.int32)] if QUICK_MODE else [
        (torch.int32, torch.int32), (torch.int32, torch.int64),
        (torch.int64, torch.int32), (torch.int64, torch.int64)]
    configs = [(64, 4)] if QUICK_MODE else [(32, 8), (64, 4), (128, 2), (64, 1)]
    compute_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    for block_nnz, blocks in configs:
        cfg = dict(block_nnz=block_nnz, blocks_per_program=blocks, flush_mode=flush_mode)
        for row_dtype, col_dtype in index_pairs:
            args = values.to(device), rows.to(device=device, dtype=row_dtype), cols.to(device=device, dtype=col_dtype)
            rhs_backing = torch.full((39,), 100, device=device, dtype=dtype)
            rhs = rhs_backing[::3]
            rhs.copy_(rhs_cpu.to(device))
            backing = torch.full((27,), float("nan"), dtype=output_dtype, device=device)
            out = backing[::3]
            originals = [tensor.clone() for tensor in (*args, rhs_backing)]
            prepared = _prepare_nonraw_owner(*args, shape, op=op, config=cfg)
            for timing in (False, True):
                out.fill_(float("nan"))
                result, meta = spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs,
                    out=out, return_meta=True, timing=timing)
                assert result is out
                rtol, atol = close_tolerances(output_dtype)
                torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
                assert meta["implementation_path"] == "triton_owner_state_stream"
                assert meta["uses_tle_raw"] is False and prepared.raw_function is None
                assert meta["compute_dtype"] == str(compute_dtype)
                assert meta["flush_mode"] == flush_mode and meta["blocks_per_program"] == blocks
                assert meta["ms"] == meta["gpu_ms"] + meta["process_cpu_ms"]
            direct = spmv_coo_mod.flagsparse_spmv_coo(*args, rhs, shape, op=op,
                alg="coo_owner_state_stream_atomic", config=cfg, out_dtype=output_dtype)
            torch.testing.assert_close(direct.cpu(), expected, rtol=rtol, atol=atol)
            assert torch.isnan(backing[1::3]).all() and torch.isnan(backing[2::3]).all()
            for current, original in zip((*args, rhs_backing), originals):
                torch.testing.assert_close(current, original, rtol=0, atol=0)
    for key, value in dict(algorithm="coo_owner_state_stream_atomic", a_dtype=str(dtype),
                           rhs_dtype=str(dtype), output_dtype=str(output_dtype),
                           compute_dtype=str(compute_dtype), opA=op, opB="non").items():
        record_property(key, value)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype,output_dtype", _NONRAW_OWNER_TYPES)
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_coo_nonraw_owner_empty_config(dtype, output_dtype, op):
    device = accelerator_device()
    for shape, count in (((0, 0), 0), ((0, 7), 0), ((9, 0), 0), ((9, 7), 0), ((9, 7), 65)):
        values = torch.ones(count, dtype=dtype, device=device)
        indices = torch.zeros(count, dtype=torch.int64, device=device)
        inner, outer = (shape[1], shape[0]) if op == "non" else shape
        rhs = torch.ones(inner, dtype=dtype, device=device)
        backing = torch.full((outer * 2,), float("nan"), dtype=output_dtype, device=device)
        out = backing[::2]
        plan = _prepare_nonraw_owner(values, indices, indices, shape, op=op)
        actual = spmv_coo_mod.flagsparse_spmv_coo_run(plan, rhs, out=out)
        expected = torch.zeros(outer, dtype=output_dtype)
        if count:
            expected[0] = count
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected)
        assert torch.isnan(backing[1::2]).all()
    for invalid in ({"block_nnz": 16}, {"block_nnz": True}, {"blocks_per_program": 3},
                    {"num_stages": 2}, {"num_warps": 0}, {"owner_reuse": True},
                    {"nnz_per_warp": 256}, {"flush_mode": "invalid"}):
        with pytest.raises(ValueError):
            _prepare_nonraw_owner(values, indices, indices, shape, op=op, config=invalid)


@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["nonraw_owner-mixed-f16", "nonraw_owner-mixed-bf16"])
@pytest.mark.parametrize("policy", ["auto", "strict"])
def test_spmv_coo_nonraw_owner_fallback_out(dtype, policy, monkeypatch):
    device = accelerator_device()
    values = torch.tensor([1, .00390625], dtype=dtype, device=device)
    indices = torch.zeros(2, dtype=torch.int64, device=device)
    rhs = torch.tensor([1.0078125], dtype=dtype, device=device)
    out = torch.full((3,), float("nan"), dtype=torch.float32, device=device)[::3]
    cfg = dict(block_nnz=32, blocks_per_program=8, flush_mode="chunk")
    prepared = _prepare_nonraw_owner(values, indices, indices, (1, 1), config=cfg,
                                     index_fallback_policy=policy)
    original = spmv_coo_mod._launch_coo_owner_state
    calls = []

    class InjectedIndexCompatibilityError(RuntimeError):
        pass

    def launch(data, row, col, x, shape, config, conj=False, compute_dtype=None, out=None):
        calls.append((row.dtype, col.dtype, dict(config), compute_dtype, out))
        if row.dtype == torch.int64:
            raise InjectedIndexCompatibilityError("int64 indices unsupported (injected compatibility failure)")
        return original(data, row, col, x, shape, config, conj, compute_dtype, out)
    monkeypatch.setattr(spmv_coo_mod, "_launch_coo_owner_state", launch)
    if policy == "strict":
        with pytest.raises(InjectedIndexCompatibilityError, match="int64 indices unsupported"):
            spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs, out=out)
        assert len(calls) == 1
        return
    result, meta = spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs, out=out, return_meta=True)
    assert result is out and meta["fallback_reason"]
    assert [call[0] for call in calls] == [torch.int64, torch.int32]
    assert all(call[3] == torch.float32 and call[4] is out for call in calls)
    assert all(all(call[2][key] == value for key, value in cfg.items()) for call in calls)
    expected = (values.cpu().double().sum() * rhs.cpu().double()).float()
    assert not torch.equal(expected, expected.to(dtype).float())
    torch.testing.assert_close(result.cpu(), expected, rtol=close_tolerances(torch.float32)[0], atol=close_tolerances(torch.float32)[1])
    with pytest.raises(ValueError, match="op|prepared"):
        spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs, op="trans")
    with pytest.raises(ValueError, match="conflicts"):
        spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs, out=out, out_dtype=dtype)
    with pytest.raises(ValueError, match="overlap"):
        spmv_coo_mod.flagsparse_spmv_coo_run(prepared, rhs, out=values[:1])


@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype,output_dtype", [
    pytest.param(torch.bfloat16, torch.float32, id="nonraw_owner-mixed-bf16-f32"),
    pytest.param(torch.complex128, torch.complex128, id="nonraw_owner-regular-c128"),
])
@pytest.mark.parametrize("flush_mode,flushes", [("change", 1), ("chunk", 4)])
def test_spmv_coo_nonraw_owner_diagnostics(dtype, output_dtype, flush_mode, flushes):
    from flagsparse.sparse_operations import _spmv_csr_kernels as hooks
    device = accelerator_device()
    values = torch.ones(256, dtype=dtype, device=device)
    indices = torch.zeros(256, dtype=torch.int32, device=device)
    rhs = torch.ones(1, dtype=dtype, device=device)
    plan = _prepare_nonraw_owner(values, indices, indices, (1, 1), config={"flush_mode": flush_mode})
    collected = []
    with hooks._portfolio_diagnostics(counter_hook=lambda counters, label: collected.append((counters, label))):
        counted = spmv_coo_mod.flagsparse_spmv_coo_run(plan, rhs, out_dtype=output_dtype)
    plain = spmv_coo_mod.flagsparse_spmv_coo_run(plan, rhs, out_dtype=output_dtype)
    torch.testing.assert_close(counted, plain, rtol=0, atol=0)
    assert len(collected) == 1 and collected[0][1] == "coo_owner_state_stream_atomic"
    assert collected[0][0].shape == (1, 6)
    assert collected[0][0].cpu().sum(0).tolist() == [0, 4, flushes, flushes, flushes * (2 if dtype.is_complex else 1), 0]
    assert hooks._portfolio_counter_hook is None


@pytest.mark.spmv_coo
@pytest.mark.parametrize("dtype,view_kind", [
    pytest.param(torch.float32, "negative", id="nonraw_owner-regular-f32-negative-out"),
    pytest.param(torch.float64, "negative", id="nonraw_owner-regular-f64-negative-out"),
    pytest.param(torch.complex64, "conjugate", id="nonraw_owner-regular-c64-conjugate-out"),
    pytest.param(torch.complex128, "conjugate", id="nonraw_owner-regular-c128-conjugate-out"),
])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_coo_nonraw_owner_lazy_output(dtype, view_kind, op, monkeypatch):
    device = accelerator_device()
    row_cpu = torch.tensor([2, 0, 2, 1, 0], dtype=torch.int64)
    col_cpu = torch.tensor([1, 2, 1, 0, 1], dtype=torch.int64)
    values_cpu = torch.tensor([1, -.5, 2, .25, -1], dtype=dtype)
    rhs_cpu = torch.tensor([1, 2, -3], dtype=dtype)
    if dtype.is_complex:
        values_cpu += torch.tensor([.5j, 1j, -.25j, 2j, -.5j], dtype=dtype)
        rhs_cpu += torch.tensor([.5j, -.5j, .25j], dtype=dtype)
    values = values_cpu.to(device)
    row, col = row_cpu.to(device), col_cpu.to(device)
    rhs_backing = torch.full((6,), 77, dtype=dtype, device=device)
    rhs_backing[::2].copy_(rhs_cpu.to(device))
    # _neg_view is already used by the repository's lazy-input regressions.
    rhs = (torch._neg_view(rhs_backing[::2]) if view_kind == "negative"
           else rhs_backing[::2].conj())
    backing = torch.full((6,), float("nan"), dtype=dtype, device=device)
    out = torch._neg_view(backing[::2]) if view_kind == "negative" else backing[::2].conj()
    expected_rhs = -rhs_cpu if view_kind == "negative" else rhs_cpu.conj()
    reference_dtype = torch.complex128 if dtype.is_complex else torch.float64
    dense = torch.zeros((3, 3), dtype=reference_dtype)
    dense.index_put_((row_cpu, col_cpu), values_cpu.to(reference_dtype), accumulate=True)
    dense = dense if op == "non" else dense.T if op == "trans" else dense.mH
    expected = (dense @ expected_rhs.to(reference_dtype)).to(dtype)
    originals = [tensor.clone() for tensor in (values, row, col, rhs_backing)]
    prepared = _prepare_nonraw_owner(values, row, col, (3, 3), op=op)
    original = spmv_coo_mod._launch_coo_owner_state
    calls = []

    def inspect_output(data, row, col, x, shape, config, conj=False, compute_dtype=None, out=None):
        assert not x.is_conj() and not x.is_neg()
        assert out is None  # logical output views cannot be atomic destinations
        calls.append(compute_dtype)
        return original(data, row, col, x, shape, config, conj, compute_dtype, out)

    monkeypatch.setattr(spmv_coo_mod, "_launch_coo_owner_state", inspect_output)
    for timing in (False, True):
        result, meta = spmv_coo_mod.flagsparse_spmv_coo_run(
            prepared, rhs, out=out, return_meta=True, timing=timing)
        assert result is out and meta["output_buffer"] == "compute_buffer"
        rtol, atol = close_tolerances(dtype)
        torch.testing.assert_close(result.resolve_conj().resolve_neg().cpu(), expected, rtol=rtol, atol=atol)
    assert calls and all(compute_dtype == dtype for compute_dtype in calls)
    assert out.is_neg() == (view_kind == "negative")
    assert out.is_conj() == (view_kind == "conjugate")
    assert rhs.is_neg() == (view_kind == "negative")
    assert rhs.is_conj() == (view_kind == "conjugate")
    assert torch.isnan(backing[1::2]).all()
    for tensor, before in zip((values, row, col, rhs_backing), originals):
        torch.testing.assert_close(tensor, before, rtol=0, atol=0)


@pytest.mark.spmv_coo
@pytest.mark.tle_raw
@pytest.mark.parametrize("dtype,view_kind", [
    pytest.param(torch.float32, "negative", id="hcu_raw-f32-negative-out"),
    pytest.param(torch.float64, "negative", id="hcu_raw-f64-negative-out"),
    pytest.param(torch.complex64, "conjugate", id="hcu_raw-c64-conjugate-out"),
    pytest.param(torch.complex128, "conjugate", id="hcu_raw-c128-conjugate-out"),
])
@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_spmv_coo_hcu_raw_lazy_output(dtype, view_kind, op, monkeypatch):
    from flagsparse.sparse_operations._hcu import is_hcu_runtime
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    if not is_hcu_runtime():
        pytest.skip("requires the reviewed HCU Raw compiler")
    device = accelerator_device()
    row_cpu = torch.tensor([2, 0, 2, 1, 0], dtype=torch.int64)
    col_cpu = torch.tensor([1, 2, 1, 0, 1], dtype=torch.int64)
    values_cpu = torch.tensor([1, -.5, 2, .25, -1], dtype=dtype)
    rhs_cpu = torch.tensor([1, 2, -3], dtype=dtype)
    if dtype.is_complex:
        values_cpu += torch.tensor([.5j, 1j, -.25j, 2j, -.5j], dtype=dtype)
        rhs_cpu += torch.tensor([.5j, -.5j, .25j], dtype=dtype)
    values, row, col = values_cpu.to(device), row_cpu.to(device), col_cpu.to(device)
    rhs_backing = torch.full((6,), 77, dtype=dtype, device=device)
    rhs_backing[::2].copy_(rhs_cpu.to(device))
    rhs = (torch._neg_view(rhs_backing[::2]) if view_kind == "negative"
           else rhs_backing[::2].conj())
    backing = torch.full((6,), float("nan"), dtype=dtype, device=device)
    out = torch._neg_view(backing[::2]) if view_kind == "negative" else backing[::2].conj()
    reference_dtype = torch.complex128 if dtype.is_complex else torch.float64
    dense = torch.zeros((3, 3), dtype=reference_dtype)
    dense.index_put_((row_cpu, col_cpu), values_cpu.to(reference_dtype), accumulate=True)
    matrix = dense if op == "non" else dense.T if op == "trans" else dense.mH
    expected_rhs = -rhs_cpu if view_kind == "negative" else rhs_cpu.conj()
    expected = (matrix @ expected_rhs.to(reference_dtype)).to(dtype)
    originals = [tensor.clone() for tensor in (values, row, col, rhs_backing)]
    try:
        prepared = spmv_coo_mod.prepare_spmv_coo(values, row, col, (3, 3), op=op,
                                                 alg="coo_owner_stream_atomic")
    except BackendCapabilityUnavailable as exc:
        pytest.skip(str(exc))
    original = spmv_coo_mod._launch_coo_owner_stream
    calls = []

    def inspect_output(raw, a, r, c, x, shape, config, conj=False, compute_dtype=None, out=None):
        assert out is None
        assert not x.is_conj() and not x.is_neg()
        calls.append(compute_dtype)
        return original(raw, a, r, c, x, shape, config, conj, compute_dtype, out)

    monkeypatch.setattr(spmv_coo_mod, "_launch_coo_owner_stream", inspect_output)
    for timing in (False, True):
        result, meta = spmv_coo_mod.flagsparse_spmv_coo_run(
            prepared, rhs, out=out, return_meta=True, timing=timing)
        assert result is out and meta["output_buffer"] == "compute_buffer"
        assert meta["implementation_path"] == "tle_raw_hcu_owner_stream"
        rtol, atol = close_tolerances(dtype)
        torch.testing.assert_close(result.resolve_conj().resolve_neg().cpu(), expected, rtol=rtol, atol=atol)
    direct = spmv_coo_mod.flagsparse_spmv_coo(values, row, col, rhs, (3, 3), op=op,
                                             alg="coo_owner_stream_atomic", out=out)
    assert direct is out
    torch.testing.assert_close(direct.resolve_conj().resolve_neg().cpu(), expected, rtol=rtol, atol=atol)
    assert calls and all(compute == dtype for compute in calls)
    assert out.is_neg() == (view_kind == "negative")
    assert out.is_conj() == (view_kind == "conjugate")
    assert torch.isnan(backing[1::2]).all()
    for tensor, before in zip((values, row, col, rhs_backing), originals):
        torch.testing.assert_close(tensor, before, rtol=0, atol=0)


@pytest.mark.spmv_coo
@pytest.mark.tle_raw
@pytest.mark.parametrize("prepared_alg", ["coo_owner_stream_atomic", "coo_segmented_stream_atomic"])
def test_spmv_coo_hcu_raw_noncurrent_device_and_timing(prepared_alg, monkeypatch):
    from flagsparse.sparse_operations._hcu import is_hcu_runtime
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    if not is_hcu_runtime():
        pytest.skip("requires the reviewed HCU Raw compiler")
    accelerator = common._ACCEL
    if accelerator.device_count() < 2:
        pytest.skip("requires at least two visible HCU devices")
    with accelerator.device(0):
        target = torch.device(accelerator_device().type, 1)
        values_cpu = torch.tensor([1 + .5j, 2 - .25j, -.5 + 1j], dtype=torch.complex64)
        row_cpu, col_cpu = torch.tensor([1, 0, 1]), torch.tensor([0, 1, 1])
        rhs_cpu = torch.tensor([2 - .5j, -1 + .25j], dtype=torch.complex64)
        values, row, col, rhs = (t.to(target) for t in (values_cpu, row_cpu, col_cpu, rhs_cpu))
        reference = torch.zeros((2, 2), dtype=torch.complex128)
        reference.index_put_((row_cpu, col_cpu), values_cpu.to(torch.complex128), accumulate=True)
        expected = (reference.mH @ rhs_cpu.to(torch.complex128)).to(torch.complex64)
        try:
            prepared = spmv_coo_mod.prepare_spmv_coo(values, row, col, (2, 2), op="conj", alg=prepared_alg)
        except BackendCapabilityUnavailable as exc:
            pytest.skip(str(exc))
        assert accelerator.current_device() == 0
        original = spmv_coo_mod._launch_coo_owner_stream
        launches = []

        def inspect_device(*args, **kwargs):
            assert accelerator.current_device() == target.index
            launches.append(accelerator.current_device())
            return original(*args, **kwargs)

        monkeypatch.setattr(spmv_coo_mod, "_launch_coo_owner_stream", inspect_device)
        try:
            result, milliseconds, metadata = spmv_coo_mod.flagsparse_spmv_coo_run(
                prepared, rhs, alg="coo_owner_stream_atomic",
                return_time=True, return_meta=True, timing=True)
        except BackendCapabilityUnavailable as exc:
            pytest.skip(str(exc))
        assert accelerator.current_device() == 0
        assert launches == [target.index, target.index]
        assert result.device == target
        assert milliseconds >= 0 and metadata["compute_ms"] >= 0
        assert metadata["implementation_path"] == "tle_raw_hcu_owner_stream"
        assert metadata["compiler_environment"]["raw_subgroup_width"] == 64
        rtol, atol = close_tolerances(torch.complex64)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
