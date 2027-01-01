"""Opt-in CPU execution of production NNZ tiles; not GPU validation.

Run in a fresh process with TRITON_INTERPRET=1. The shared SpMM caller keeps
its default FP32 arithmetic; CSR can explicitly request FP64 arithmetic.
"""

import importlib.util
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

if os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("requires an isolated TRITON_INTERPRET=1 process", allow_module_level=True)

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

SOURCE = Path(__file__).resolve().parents[2] / "src/flagsparse/sparse_operations/_spmv_csr_nnz.py"
spec = importlib.util.spec_from_file_location("_csr_nnz_precision_interpreter", SOURCE)
kernels = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = kernels
spec.loader.exec_module(kernels)

PHASES = SimpleNamespace(measure=lambda label: nullcontext())
DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def config(mode, workspace, panel=1):
    return dict(block_nnz=2, block_n=panel, reduce_block_size=4,
                workspace_bytes=workspace, plan_mode=mode, num_warps=1)


def prepared(values, columns, offsets):
    return SimpleNamespace(data=values, kernel_indices=columns, kernel_indptr=offsets)


def precision(dtype):
    if dtype in (torch.float32, torch.float64):
        return torch.float64, 8, {"compute_dtype": torch.float64}
    # Exercise the unchanged default used by existing half/SpMM callers.
    return torch.float32, 4, {}


@pytest.mark.parametrize("mode", ("compact", "fixed"))
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("workspace,row_limit", [("minimum", None), (512, None), (512, 3)])
def test_nnz_precision_across_batches_and_reduction_levels(mode, dtype, workspace, row_limit):
    compute_dtype, element_bytes, kwargs = precision(dtype)
    limit = 9 * element_bytes if workspace == "minimum" else workspace
    lengths = [0, 9, 1, 0, 63, 2, 0]
    offsets = torch.tensor([0] + lengths, dtype=torch.int64).cumsum(0)
    nnz = int(offsets[-1])
    columns = torch.arange(nnz, dtype=torch.int64) % 7
    values = ((torch.arange(nnz) % 7 - 3) / 16).to(dtype)
    if dtype == torch.float32:
        values[:3] = torch.tensor([2**30, 1, -(2**30)], dtype=dtype)
    if dtype == torch.float64:
        values[3] = 1 + 2**-40
    rhs = torch.ones((7, 2), dtype=dtype)[:, ::2]
    backing = torch.full((len(lengths), 2), float("nan"), dtype=compute_dtype)
    out = backing[:, ::2]
    stats = kernels.run_mixed(prepared(values, columns, offsets), rhs, out,
                              config(mode, limit), PHASES, row_limit=row_limit, **kwargs)
    expected = torch.tensor([
        values[int(offsets[i]):int(offsets[i + 1])].double().sum()
        for i in range(len(lengths))
    ], dtype=compute_dtype)
    # Binary-exact inputs distinguish FP64 partial sums without relaxing tolerances.
    torch.testing.assert_close(out[:, 0], expected, rtol=0, atol=0)
    assert torch.isnan(backing[:, 1]).all()
    assert stats["workspace_peak_bytes"] <= limit
    assert stats["tile_batches"] > 1
    if workspace != "minimum":
        assert stats["reduction_levels"] > 1


@pytest.mark.parametrize("mode", ("compact", "fixed"))
@pytest.mark.parametrize("dtype", DTYPES)
def test_nnz_workspace_minimum_tracks_compute_element_size(mode, dtype):
    compute_dtype, element_bytes, kwargs = precision(dtype)
    matrix = prepared(torch.ones(1, dtype=dtype), torch.tensor([0]), torch.tensor([0, 1]))
    rhs = torch.ones((1, 1), dtype=dtype)
    out = torch.empty((1, 1), dtype=compute_dtype)
    with pytest.raises(ValueError, match="workspace"):
        kernels.run_mixed(matrix, rhs, out, config(mode, 9 * element_bytes - 1), PHASES, **kwargs)


@pytest.mark.parametrize("mode", ("compact", "fixed"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_nnz_multiply_before_any_output_narrowing(mode, dtype):
    value = 1 + 2**(-23 if dtype == torch.float32 else -40)
    values = torch.tensor([value], dtype=dtype)
    matrix = prepared(values, torch.tensor([0], dtype=torch.int32),
                      torch.tensor([0, 1], dtype=torch.int32))
    out = torch.empty((1, 1), dtype=torch.float64)
    kernels.run_mixed(matrix, values[:, None], out, config(mode, 72), PHASES,
                      compute_dtype=torch.float64)
    assert out.item() == float(values[0]) ** 2


@pytest.mark.parametrize("mode", ("compact", "fixed"))
def test_nnz_fp32_output_keeps_fp64_boundary_sums(mode):
    values = torch.tensor([2**30, 1, -(2**30)], dtype=torch.float32)
    matrix = prepared(values, torch.zeros(3, dtype=torch.int32), torch.tensor([0, 3]))
    out = torch.empty((1, 1), dtype=torch.float32)
    kernels.run_mixed(matrix, torch.ones((1, 1)), out, config(mode, 72), PHASES,
                      compute_dtype=torch.float64)
    assert out.item() == 1


@pytest.mark.parametrize("mode", ("compact", "fixed"))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("workspace", (144, 512))
def test_shared_half_spmm_default_precision_and_panel_tail(mode, dtype, workspace):
    lengths = [0, 1, 9, 23, 0]
    offsets = torch.tensor([0] + lengths, dtype=torch.int64).cumsum(0)
    nnz = int(offsets[-1])
    values = ((torch.arange(nnz) % 7 - 3) / 16).to(dtype)
    columns = torch.arange(nnz, dtype=torch.int64) % 7
    rhs = ((torch.arange(35).reshape(7, 5) % 5 - 2) / 8).to(dtype)
    out = torch.empty((5, 5), dtype=torch.float32).t()
    expected = torch.stack([
        (values[int(offsets[i]):int(offsets[i + 1])].float()[:, None]
         * rhs[columns[int(offsets[i]):int(offsets[i + 1])]].float()).sum(0)
        for i in range(len(lengths))
    ])
    stats = kernels.run_mixed(prepared(values, columns, offsets), rhs, out,
                              config(mode, workspace, panel=4), PHASES)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert stats["workspace_peak_bytes"] <= workspace


@pytest.mark.parametrize("mode", ("compact", "fixed"))
@pytest.mark.parametrize("rows,columns", ((0, 1), (3, 1), (3, 0)))
def test_nnz_fp64_empty_axes_and_empty_rows(mode, rows, columns):
    matrix = prepared(torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.int32),
                      torch.zeros(rows + 1, dtype=torch.int64))
    out = torch.full((rows, columns), float("nan"), dtype=torch.float64)
    stats = kernels.run_mixed(matrix, torch.empty((0, columns)), out, config(mode, 72), PHASES,
                              compute_dtype=torch.float64)
    assert torch.equal(out, torch.zeros_like(out))
    assert stats["workspace_peak_bytes"] <= 72
