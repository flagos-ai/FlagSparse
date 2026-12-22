"""GPU correctness for native FP32 loads with FP64 products, sums and output."""
import importlib

import pytest
import torch

from tests.pytest.accuracy_utils import accelerator_available, accelerator_device, ACCELERATOR_REQUIRED
from tests.pytest.param_shapes import QUICK_MODE

module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
runtime = importlib.import_module("flagsparse.sparse_operations._spmm_csr_runtime")
policy = runtime.policy
ALGORITHMS = module.list_spmm_csr_algorithms(dtype=torch.float32,
                                            rhs_dtype=torch.float32, out_dtype=torch.float64)
pytestmark = [pytest.mark.spmm_csr,
              pytest.mark.skipif(not accelerator_available(), reason=ACCELERATOR_REQUIRED)]


def supported_config(algorithm, device, n, op="non", *, required=False):
    def unavailable(reason):
        if required:
            pytest.fail(f"Required CSR SpMM route {algorithm} is unavailable: {reason}")
        pytest.skip(str(reason))

    if algorithm.startswith("alpha_alg1_tle_"):
        alpha = importlib.import_module("flagsparse.sparse_operations.alpha_spmm_alg1")
        reason = alpha._alpha_tle_unavailable_reason(device)
        if reason:
            unavailable(reason)
    if algorithm not in policy.NEW_ALGORITHMS:
        return None
    overrides = None
    if algorithm in ("csr_split_nnz_reduce", "csr_adaptive_tile_split"):
        # Force several partial/reduction levels and numeric workspace batches.
        overrides = dict(segment_nnz=64, reduce_block_size=4, workspace_bytes=8192)
        if algorithm == "csr_adaptive_tile_split":
            overrides.update(short_row_threshold=16, split_row_threshold=64)
    try:
        policy.resolve_config(algorithm, "float32", n, "row", runtime.backend_caps(device),
                              overrides, op=op, compute_dtype="float64")
    except policy.BackendCapabilityUnavailable as exc:
        unavailable(exc)
    return overrides


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_fp32_fp64_products_are_not_rounded_to_fp32(algorithm, request):
    device = accelerator_device()
    u = 1.0 + 2.0 ** -23
    v = 1.0 + 2.0 ** -22
    # u*u - v is exactly 2**-46 in FP64, but zero after an FP32 product.
    data = torch.tensor([u, -1.], dtype=torch.float32, device=device)
    indices = torch.tensor([0, 1], dtype=torch.int32, device=device)
    indptr = torch.tensor([0, 0, 2, 2], dtype=torch.int32, device=device)
    rhs = torch.tensor([[u] * 32, [v] * 32], dtype=torch.float32, device=device)
    cfg = supported_config(algorithm, device, 32,
                            required=bool(request.config.getoption("require_flagtree", default=False)))
    result, meta = module.flagsparse_spmm_csr(data, indices, indptr, rhs, (3, 2),
                                             alg=algorithm, config=cfg,
                                             out_dtype=torch.float64, return_meta=True)
    expected = torch.zeros(3, 32, dtype=torch.float64)
    expected[1] = 2.0 ** -46
    torch.testing.assert_close(result.cpu(), expected, atol=0., rtol=0.)
    assert str(meta["compute_dtype"]).removeprefix("torch.") == "float64"
    assert result.dtype == torch.float64 and data.dtype == rhs.dtype == torch.float32


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("op,op_b,layout", [
    ("non", "non", "row"), ("trans", "trans", "col"), ("conj", "conj", "strided"),
])
@pytest.mark.parametrize("index_dtype", [torch.int32] if QUICK_MODE else [torch.int32, torch.int64])
def test_fp32_fp64_buckets_splits_ops_and_reused_out(algorithm, op, op_b, layout, index_dtype, request):
    device = accelerator_device()
    lengths = torch.tensor([0, 1, 3, 17, 65, 257, 1025, 4097, 0], dtype=torch.int64)
    pointer = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    generator = torch.Generator().manual_seed(20261207)
    columns = torch.arange(int(pointer[-1])) * 13 % 71
    values = torch.randn(int(pointer[-1]), generator=generator, dtype=torch.float32) * 0.125
    rows = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    dense = torch.zeros(len(lengths), 71, dtype=torch.float64)
    dense.index_put_((rows, columns), values.double(), accumulate=True)
    matrix = dense if op == "non" else dense.T
    n = 7 if QUICK_MODE else 33
    effective = torch.randn(matrix.shape[1], n, generator=generator, dtype=torch.float32) * 0.125
    expected = matrix @ effective.double()
    effective = effective.to(device)
    if layout == "col":
        effective = effective.T.contiguous().T
    elif layout == "strided":
        backing = torch.empty(effective.shape[0], n * 2, dtype=torch.float32, device=device)
        backing[:, ::2] = effective
        effective = backing[:, ::2]
    rhs = effective if op_b == "non" else effective.T
    data = values.to(device)
    indices, indptr = columns.to(device=device, dtype=index_dtype), pointer.to(device=device, dtype=index_dtype)
    cfg = supported_config(algorithm, device, n, op,
                            required=bool(request.config.getoption("require_flagtree", default=False)))
    prepared = module.prepare_spmm_csr_route(data, indices, indptr, tuple(dense.shape),
                                            op=op, alg=algorithm, config=cfg)
    backing_out = torch.full((matrix.shape[0], n * 2), float("nan"), dtype=torch.float64, device=device)
    out = backing_out[:, ::2]
    for scale in (1., 0.5):
        if scale == 0.5:
            rhs.mul_(0.5)
        result = module.flagsparse_spmm_csr_run(prepared, rhs, op_b=op_b, out=out)
        assert result is out
        torch.testing.assert_close(result.cpu(), expected * scale, atol=1e-11, rtol=1e-11)
        assert torch.isnan(backing_out[:, 1::2]).all()
    assert data.dtype == rhs.dtype == torch.float32
