"""Check CUDA NNZ launch arguments and per-level stage separation on CPU."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from flagsparse.sparse_operations import _spmv_csr_nnz as nnz


@pytest.mark.parametrize("mode", ["fixed", "compact"])
@pytest.mark.parametrize("dtype,acc", [(torch.float16, torch.float32), (torch.float32, torch.float64)])
def test_nnz_stage_bindings(mode, dtype, acc):
    calls = []

    def bind(stage, kernel, grid):
        def submit(*args, **kwargs):
            calls.append(stage)
            assert not any(torch.is_tensor(value) for value in kwargs.values())
            if kernel is nnz._mixed_nnz_panel:
                assert args[4].dtype == acc
                if mode == "fixed":
                    assert torch.is_tensor(args[-2]) and args[-1] is True
                else:
                    assert kwargs["Bounds"] is None and kwargs["FIXED"] is False
                    args[6].zero_()
            if kernel is nnz._compact_boundaries:
                args[2].zero_()
                args[3].zero_()
        return submit

    plan = SimpleNamespace(alg="csr_nnz_tile_reduce", data=torch.ones(16, dtype=dtype),
                           kernel_indices=torch.zeros(16, dtype=torch.int32),
                           kernel_indptr=torch.tensor([0, 16], dtype=torch.int32),
                           _cuda_launch=SimpleNamespace(bind_stage=bind),
                           config=dict(plan_mode=mode, block_nnz=2, reduce_block_size=4,
                                       num_warps=1, workspace_bytes=1024))
    x, y = torch.ones(1, dtype=dtype), torch.empty(1, dtype=acc)
    stats = nnz.run_mixed(plan, x[:, None], y[:, None], plan.config, nnz._UntimedTile, compute_dtype=acc)
    assert stats["reduction_levels"] >= 2
    assert (mode + "_reduce", 0) in calls and (mode + "_reduce", 1) in calls
    first = list(calls)
    calls.clear()
    assert nnz.run_cuda_tile(plan, x, y, False, None, cuda_output_only=True) is y
    assert calls == first
