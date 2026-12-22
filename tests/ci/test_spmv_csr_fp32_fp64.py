"""Check mixed CSR dispatch and the pointer types passed to CUDA launches on CPU."""
from contextlib import nullcontext
import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from flagsparse.sparse_operations import _spmv_csr_config as policy
from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
from flagsparse.sparse_operations import mixed_spmx

csr = importlib.import_module("flagsparse.sparse_operations.spmv_csr")
RAW = [alg for alg in policy.ALGORITHMS if policy.algorithm_spec(alg).get("uses_tle_raw")]
CUDA = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                          scan=True, fp32_atomic=True, fp64_atomic=True, int32_atomic=True)


def test_fp64_is_opt_in():
    f, d = torch.float32, torch.float64
    resolve = mixed_spmx.resolve_registered_types
    assert resolve(f, f, allow_fp64_output=True)["output_dtype"] == f
    assert resolve(f, f, out_dtype=d, allow_fp64_output=True)["compute_dtype"] == d
    with pytest.raises(TypeError):
        resolve(f, f, out_dtype=d)
    for lhs, rhs in ((f, d), (torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16)):
        with pytest.raises(TypeError):
            resolve(lhs, rhs, out_dtype=d, allow_fp64_output=True)
    with pytest.raises(ValueError, match="conflicts"):
        resolve(f, f, out=torch.empty(1, dtype=d), out_dtype=f, allow_fp64_output=True)
    assert not csr.list_spmv_csr_algorithms(dtype=f, out_dtype=d, backend="rocm")
    for op in ("non", "trans", "conj"):
        expected = csr.list_spmv_csr_algorithms(op, f, "cuda")
        assert expected == csr.list_spmv_csr_algorithms(op, f, "cuda", rhs_dtype=f, out_dtype=d)
        assert expected == csr.list_spmv_csr_algorithms(op, "float32", "cuda", out_dtype="float64")


@pytest.mark.parametrize("alg", RAW + [policy.ALPHA_TLE_ALGORITHM])
def test_raw_operands_and_output(monkeypatch, alg):
    monkeypatch.setattr(csr, "_is_accel_tensor", lambda v: True)
    monkeypatch.setattr(csr, "_spmv_device_context", lambda device: nullcontext())
    monkeypatch.setattr(csr, "_ACCEL", MagicMock())
    op = "trans" if alg == "csr_alpha_transpose_raw" else "non"
    data = torch.ones(4, dtype=torch.float32)
    col = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    ptr = torch.tensor([0, 2, 4], dtype=torch.int32)
    x = torch.ones(2, dtype=data.dtype)
    p = csr.PreparedCsrSpmv(data, col, ptr, (2, 2), 2, 2, 32, 1, 2, op=op)
    p.alg = p.alg_requested = alg
    p.backend_caps = CUDA
    p.config, p.config_source = policy.resolve_config(alg, CUDA)
    p.raw_function = SimpleNamespace(_flagsparse_raw_family="0.7")
    raw = alg in RAW
    kernel = MagicMock()
    monkeypatch.setattr(kernels, "portfolio_raw_kernel" if raw else "alpha_selective_tle_kernel", kernel)
    monkeypatch.setattr(kernels, "alpha_boundary_fixup", MagicMock())
    out = torch.empty(4, dtype=torch.float64)[::2]
    actual, meta = csr.flagsparse_spmv_csr_run(p, x, out=out, return_meta=True)
    assert actual is out
    assert meta["alg_resolved"] == alg and meta["output_buffer_identity"] == "output"
    assert meta["compute_dtype"] == meta["output_dtype"] == "float64"
    calls = kernel.__getitem__.return_value.call_args_list
    assert calls
    for call in calls:
        assert call.args[0] is data and call.args[3] is x and call.args[4] is out
        if raw:
            assert (call.kwargs["TYPE"], call.kwargs["YTYPE"], call.kwargs["COMPUTE64"]) == (2, 3, True)
        else:
            assert call.kwargs["ACC"] == kernels.tl.float64
    assert csr.flagsparse_spmv_csr_run(p, x, out_dtype=torch.float64).dtype == torch.float64
    assert csr.flagsparse_spmv_csr_run(p, x).dtype == torch.float32
