"""Check the CUDA Raw launch arguments on CPU, before JIT specialization."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from flagsparse.sparse_operations import _spmv_csr_config as policy
from flagsparse.sparse_operations import _spmv_csr_kernels as kernels


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.complex128])
@pytest.mark.parametrize("alg", ["csr_alpha_scalar_raw", "csr_alpha_adaptive_raw"])
def test_alpha_raw_pointer_arguments(monkeypatch, dtype, alg):
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                              scan=True, fp32_atomic=True, fp64_atomic=True)
    config, _ = policy.resolve_config(alg, caps)
    nnz = config.get("block_nnz", 1) + 1
    prepared = SimpleNamespace(
        alg=alg, config=config, backend_caps=caps, compiler_environment={},
        data=torch.ones(nnz, dtype=dtype), n_rows=1, n_cols=nnz, op=0,
        kernel_indices=torch.arange(nnz, dtype=torch.int32),
        kernel_indptr=torch.tensor([0, nnz], dtype=torch.int32),
        raw_function=SimpleNamespace(_flagsparse_raw_family="0.7"),
    )
    kernel = MagicMock()
    monkeypatch.setattr(kernels, "portfolio_raw_kernel", kernel)
    kernels.run_alpha_spmv(prepared, torch.ones(nnz, dtype=dtype), None, False,
                           lambda fn, timing: (fn(), None))
    calls = kernel.__getitem__.return_value.call_args_list
    assert [c.kwargs["MODE"] for c in calls] == ([16] if alg == "csr_alpha_scalar_raw" else [24, 28])
    for call in calls:
        assert not any(arg.is_complex() for arg in call.args[:6])
        target, aux = call.args[4:6]
        if call.kwargs["MODE"] == 28:
            assert aux.dtype == torch.int64 and aux.shape == (2, 3)
        else:
            assert aux.data_ptr() == target.data_ptr() and aux.dtype == target.dtype
