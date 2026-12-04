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
    build_alpha_spmm_alg1_tle_opt_meta,
    build_alpha_spmm_alg1_tle_opt2_meta,
    flagsparse_alpha_spmm_alg1_tle_opt,
    flagsparse_alpha_spmm_alg1_tle_opt2,
    is_alpha_spmm_alg1_tle_opt_available,
    is_alpha_spmm_alg1_tle_opt2_available,
    prepare_alpha_spmm_alg1_tle_opt,
    prepare_alpha_spmm_alg1_tle_opt2,
)
from tests.pytest.accuracy_utils import (
    ACCELERATOR_REQUIRED,
    accelerator_available,
    accelerator_device,
    close_tolerances,
    golden_device,
)
from tests.pytest.param_shapes import QUICK_MODE

pytestmark = pytest.mark.skipif(not accelerator_available(), reason=ACCELERATOR_REQUIRED)


def _random_csr_mk(M, K, dtype, device):
    """Random sparse CSR matrix on ``device``.

    Tests pass ``golden_device()``: ``_reference`` uses ``torch.sparse.mm``, which
    has no working implementation on MUSA.  See ``accuracy_utils.golden_device()``.
    """
    denom = max(M * K, 1)
    p = min(0.25, max(0.06, 32.0 / denom))
    mask = torch.rand(M, K, device=device) < p
    if int(mask.sum().item()) == 0:
        mask[0, 0] = True
    vals = torch.randn(M, K, dtype=dtype, device=device) * mask.to(dtype=dtype)
    return vals.to_sparse_csr()


def _tol(dtype):
    return close_tolerances(dtype)


def _reference(Asp, B, dtype):
    if dtype == torch.float32:
        Asp64 = torch.sparse_csr_tensor(
            crow_indices=Asp.crow_indices(),
            col_indices=Asp.col_indices(),
            values=Asp.values().double(),
            size=Asp.shape,
            dtype=torch.float64,
            device=Asp.device,
        )
        return torch.sparse.mm(Asp64, B.double()).float()
    return torch.sparse.mm(Asp, B)


@pytest.mark.alpha_spmm_alg1
@pytest.mark.skipif(
    not is_alpha_spmm_alg1_tle_opt_available(), reason="TLEOpt runtime unavailable"
)
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_alpha_spmm_alg1_tle_opt_matches_torch(dtype):
    device = accelerator_device()
    M, K, N = 96, 80, 48
    golden = golden_device()
    Asp = _random_csr_mk(M, K, dtype, golden)
    B = torch.randn(K, N, dtype=dtype, device=golden)
    out = flagsparse_alpha_spmm_alg1_tle_opt(
        Asp.values().to(device),
        Asp.col_indices().to(device),
        Asp.crow_indices().to(device),
        B.to(device),
        (M, K),
    )
    ref = _reference(Asp, B, dtype)
    atol, rtol = _tol(dtype)
    assert torch.allclose(out.to(ref.device), ref, atol=atol, rtol=rtol)


@pytest.mark.alpha_spmm_alg1
@pytest.mark.skipif(
    not is_alpha_spmm_alg1_tle_opt2_available(), reason="TLEOpt2 runtime unavailable"
)
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_alpha_spmm_alg1_tle_opt2_matches_torch(dtype):
    device = accelerator_device()
    M, K, N = 96, 80, 48
    golden = golden_device()
    Asp = _random_csr_mk(M, K, dtype, golden)
    B = torch.randn(K, N, dtype=dtype, device=golden)
    out = flagsparse_alpha_spmm_alg1_tle_opt2(
        Asp.values().to(device),
        Asp.col_indices().to(device),
        Asp.crow_indices().to(device),
        B.to(device),
        (M, K),
    )
    ref = _reference(Asp, B, dtype)
    atol, rtol = _tol(dtype)
    assert torch.allclose(out.to(ref.device), ref, atol=atol, rtol=rtol)


@pytest.mark.alpha_spmm_alg1
@pytest.mark.skipif(
    not is_alpha_spmm_alg1_tle_opt_available(), reason="TLEOpt runtime unavailable"
)
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_alpha_spmm_alg1_tle_opt_prepare_and_meta_match_raw(dtype):
    device = accelerator_device()
    M, K, N = 72, 64, 33
    Asp = _random_csr_mk(M, K, dtype, device)
    B = torch.randn(K, N, dtype=dtype, device=device)
    prepared = prepare_alpha_spmm_alg1_tle_opt(
        Asp.values(), Asp.col_indices(), Asp.crow_indices(), (M, K)
    )
    meta = build_alpha_spmm_alg1_tle_opt_meta(prepared, B)
    raw_out = flagsparse_alpha_spmm_alg1_tle_opt(
        Asp.values(), Asp.col_indices(), Asp.crow_indices(), B, (M, K)
    )
    prepared_out = flagsparse_alpha_spmm_alg1_tle_opt(B=B, prepared=prepared, meta=meta)
    atol, rtol = _tol(dtype)
    assert torch.allclose(raw_out, prepared_out, atol=atol, rtol=rtol)


@pytest.mark.alpha_spmm_alg1
@pytest.mark.skipif(
    not is_alpha_spmm_alg1_tle_opt2_available(), reason="TLEOpt2 runtime unavailable"
)
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_alpha_spmm_alg1_tle_opt2_prepare_and_meta_match_raw(dtype):
    device = accelerator_device()
    M, K, N = 72, 64, 33
    Asp = _random_csr_mk(M, K, dtype, device)
    B = torch.randn(K, N, dtype=dtype, device=device)
    prepared = prepare_alpha_spmm_alg1_tle_opt2(
        Asp.values(), Asp.col_indices(), Asp.crow_indices(), (M, K)
    )
    meta = build_alpha_spmm_alg1_tle_opt2_meta(prepared, B)
    raw_out = flagsparse_alpha_spmm_alg1_tle_opt2(
        Asp.values(), Asp.col_indices(), Asp.crow_indices(), B, (M, K)
    )
    prepared_out = flagsparse_alpha_spmm_alg1_tle_opt2(
        B=B, prepared=prepared, meta=meta
    )
    atol, rtol = _tol(dtype)
    assert torch.allclose(raw_out, prepared_out, atol=atol, rtol=rtol)


@pytest.mark.alpha_spmm_alg1
@pytest.mark.parametrize(
    "dense_cols, expected_warp_size, expected_factor",
    [
        (1, 4, 1),
        (4, 4, 1),
        (5, 8, 1),
        (8, 8, 1),
        (9, 16, 1),
        (16, 16, 1),
        (17, 32, 1),
        (32, 32, 1),
        (33, 32, 2),
        (64, 32, 2),
        (65, 32, 4),
    ],
)
def test_alpha_spmm_alg1_tle_opt_launch_heuristics_match_alphasparse(
    dense_cols,
    expected_warp_size,
    expected_factor,
):
    from flagsparse.sparse_operations import _common as common
    if common._backend_name() != "cuda":
        pytest.skip("this test preserves the original CUDA launch policy")
    if not (
        is_alpha_spmm_alg1_tle_opt_available()
        and is_alpha_spmm_alg1_tle_opt2_available()
    ):
        pytest.skip("TLEOpt runtime unavailable")
    device = accelerator_device()
    dtype = torch.float32
    M, K = 40, 48
    Asp = _random_csr_mk(M, K, dtype, device)
    B = torch.randn(K, dense_cols, dtype=dtype, device=device)

    prepared = prepare_alpha_spmm_alg1_tle_opt(
        Asp.values(), Asp.col_indices(), Asp.crow_indices(), (M, K)
    )
    opt_meta = build_alpha_spmm_alg1_tle_opt_meta(prepared, B)
    assert opt_meta["warp_size"] == expected_warp_size
    assert opt_meta["factor"] == expected_factor
    assert opt_meta["block_cols"] == expected_warp_size * expected_factor
    assert opt_meta["route"] == "alpha_spmm_alg1_tle_opt"
    assert opt_meta["loop_strategy"] == "block_local_row_nnz"
    assert opt_meta["launch_version"] == "p1a_v1"

    prepared2 = prepare_alpha_spmm_alg1_tle_opt2(
        Asp.values(), Asp.col_indices(), Asp.crow_indices(), (M, K)
    )
    opt2_meta = build_alpha_spmm_alg1_tle_opt2_meta(prepared2, B)
    assert opt2_meta["warp_size"] == expected_warp_size
    assert opt2_meta["factor"] == expected_factor
    assert opt2_meta["block_cols"] == expected_warp_size * expected_factor
    assert opt2_meta["route"] == "alpha_spmm_alg1_tle_opt2"
    assert opt2_meta["loop_strategy"] == "block_local_row_nnz"
    assert opt2_meta["launch_version"] == "p1b_shape_bucket_v1"


@pytest.mark.alpha_spmm_alg1
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_alpha_spmm_alg1_tle_opt_family_handles_empty_rows_and_tail_columns(dtype):
    if not (
        is_alpha_spmm_alg1_tle_opt_available()
        and is_alpha_spmm_alg1_tle_opt2_available()
    ):
        pytest.skip("TLEOpt runtime unavailable")
    device = accelerator_device()
    n_rows, n_cols, dense_cols = 5, 9, 17
    data = torch.tensor([1.5, -2.0, 3.0, 4.0], dtype=dtype, device=device)
    indices = torch.tensor([0, 4, 2, 8], dtype=torch.int32, device=device)
    indptr = torch.tensor([0, 2, 2, 3, 3, 4], dtype=torch.int64, device=device)
    B = torch.randn(n_cols, dense_cols, dtype=dtype, device=device)
    Asp = torch.sparse_csr_tensor(
        indptr, indices.to(torch.int64), data, size=(n_rows, n_cols), device=device
    )
    ref = _reference(Asp, B, dtype)
    atol, rtol = _tol(dtype)

    out = flagsparse_alpha_spmm_alg1_tle_opt(data, indices, indptr, B, (n_rows, n_cols))
    assert torch.allclose(out, ref, atol=atol, rtol=rtol)

    out2 = flagsparse_alpha_spmm_alg1_tle_opt2(
        data, indices, indptr, B, (n_rows, n_cols)
    )
    assert torch.allclose(out2, ref, atol=atol, rtol=rtol)


@pytest.mark.alpha_spmm_alg1
@pytest.mark.parametrize("route", ["tle", "tle_opt", "tle_opt2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64] +
                         ([] if QUICK_MODE else [torch.complex64, torch.complex128]))
@pytest.mark.parametrize("n", [7, 65] if QUICK_MODE else [0, 1, 7, 33, 64, 65, 129])
@pytest.mark.parametrize("layout", ["strided"] if QUICK_MODE else ["row", "col", "strided"])
@pytest.mark.parametrize("index_dtype,pointer_dtype", [(torch.int64, torch.int32)] if QUICK_MODE else
                         [(i, p) for i in (torch.int32, torch.int64) for p in (torch.int32, torch.int64)])
def test_alpha_spmm_hcu_explicit_layout(route, dtype, n, layout, index_dtype, pointer_dtype):
    import importlib
    from flagsparse.sparse_operations._hcu import is_hcu_runtime
    if not is_hcu_runtime():
        pytest.skip("HCU explicit-layout route required")
    module = importlib.import_module("flagsparse.sparse_operations.alpha_spmm_alg1")
    reason = module._alpha_tle_unavailable_reason()
    if reason:
        pytest.skip(reason)
    device = accelerator_device()
    lengths = torch.tensor([0, 1, 63, 64, 65, 193, 0], dtype=torch.int64)
    ptr = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    pos = torch.arange(int(ptr[-1]))
    cols = pos.remainder(71)
    real = ((pos % 11).double() - 5) / 32
    values = (torch.complex(real, real.flip(0) / 3) if dtype.is_complex else real).to(dtype)
    ref_dtype = torch.complex128 if dtype.is_complex else torch.float64
    dense = torch.zeros((7, 71), dtype=ref_dtype)
    dense.index_put_((torch.repeat_interleave(torch.arange(7), lengths), cols), values.to(ref_dtype), accumulate=True)
    rhs_real = ((torch.arange(71 * n).reshape(71, n) % 17).double() - 8) / 16
    rhs = (torch.complex(rhs_real, rhs_real.flip(0) / 5) if dtype.is_complex else rhs_real).to(dtype)
    expected = (dense @ rhs.to(ref_dtype)).to(dtype)
    rhs = rhs.to(device)
    if layout == "col":
        rhs = rhs.T.contiguous().T
    elif layout == "strided":
        backing = torch.empty((71, 2 * n), dtype=dtype, device=device)
        backing[:, ::2] = rhs
        rhs = backing[:, ::2]
    data, indices, pointer = values.to(device), cols.to(device=device, dtype=index_dtype), ptr.to(device=device, dtype=pointer_dtype)
    prepared = getattr(module, f"prepare_alpha_spmm_alg1_{route}")(data, indices, pointer, (7, 71))
    run = getattr(module, f"flagsparse_alpha_spmm_alg1_{route}")
    backing_out = torch.full((7, 2 * n), float("nan"), dtype=dtype, device=device)
    out = backing_out[:, ::2]
    rtol, atol = close_tolerances(dtype)
    for _ in range(3):
        result, meta = run(prepared=prepared, B=rhs, out=out, return_meta=True)
        assert result is out
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)
    assert meta["physical_wave_size"] == 64 and meta["num_stages"] == 1
    assert meta["execution_path"] == ("native_complex" if dtype.is_complex else "hcu_explicit_lds")
    assert meta["uses_tle_raw"] is False
    assert torch.isnan(backing_out[:, 1::2]).all()
    direct = run(data, indices, pointer, rhs, (7, 71))
    torch.testing.assert_close(direct.cpu(), expected, rtol=rtol, atol=atol)
    data.mul_(2)
    updated = run(prepared=prepared, B=rhs)
    torch.testing.assert_close(updated.cpu(), (2 * dense @ rhs.cpu().to(ref_dtype)).to(dtype), rtol=rtol, atol=atol)
