"""Numerical checks that distinguish FP64 multiply/accumulate from a final cast."""
import pytest
import torch

import flagsparse as fs
from flagsparse.sparse_operations import _common as common
from flagsparse.sparse_operations import _spmv_csr_config as policy


def _cases():
    for alg in ("auto", *policy.ALGORITHMS):
        spec = policy.algorithm_spec(alg) if alg != "auto" else {}
        if "float32" not in spec.get("value_dtypes", ("float32",)):
            continue
        for op in spec.get("ops", ("non", "trans", "conj")):
            yield pytest.param(alg, op, id=f"{alg}-{op}",
                               marks=pytest.mark.tle_raw if spec.get("uses_tle_raw") else ())


@pytest.mark.spmv_csr
@pytest.mark.skipif(not torch.cuda.is_available() or common._backend_name() != "cuda",
                    reason="requires CUDA")
@pytest.mark.parametrize("alg,op", list(_cases()))
def test_spmv_csr_fp32_fp64(alg, op, request):
    # Row 0 needs the low bits of the product, rows 1 and 2 need FP64 addition.
    # The last nonempty row also triggers segmented and bucketed reductions.
    u = 1.0 + 2.0**-23
    tiny = 2.0**-30
    n = 1030
    values = [u, 1., tiny, tiny, 1.] + [tiny] * (n - 3)
    indices = [0, 1, 2, 1, 2, *range(3, n)]
    offsets = [0, 1, 3, 5, 5, len(values)]
    a = torch.tensor(values, device="cuda", dtype=torch.float32)
    ci = torch.tensor(indices, device=a.device, dtype=torch.int32)
    rp = torch.tensor(offsets, device=a.device, dtype=torch.int32)
    x = torch.ones(n if op == "non" else 5, dtype=a.dtype, device=a.device)
    x[0] = u
    expected = [u * u, 1. + tiny, 1. + tiny]
    expected += [0., (n - 3) * tiny] if op == "non" else [tiny] * (n - 3)
    reference = torch.tensor(expected, dtype=torch.float64)
    assert not torch.equal(reference, reference.float().double())
    try:
        prepared = fs.prepare_spmv_csr(a, ci, rp, (5, n), op=op, alg=alg)
    except policy.BackendCapabilityUnavailable as exc:
        if (request.config.getoption("require_flagtree", default=False)
                and alg != "auto" and policy.algorithm_spec(alg).get("uses_tle")):
            pytest.fail(f"Required CUDA TLE route {alg} is unavailable: {exc}")
        pytest.skip(str(exc))
    out = torch.full_like(reference, float("nan"), device=a.device)
    actual, meta = fs.flagsparse_spmv_csr_run(prepared, x, out=out, return_meta=True, timing=True)
    assert actual is out
    assert meta["a_dtype"] == meta["rhs_dtype"] == "float32"
    assert meta["compute_dtype"] == meta["output_dtype"] == "float64"
    assert alg == "auto" or meta["alg_resolved"] == alg
    torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    # The output-only route must retain the same precision and observe changed
    # inputs when the prepared route and output allocation are reused.
    x.neg_()
    out.fill_(float("nan"))
    assert fs.flagsparse_spmv_csr_run(prepared, x, out=out) is out
    torch.testing.assert_close(out.cpu(), -reference, rtol=0, atol=0)
    x.neg_()
    allocated = fs.flagsparse_spmv_csr_run(prepared, x, out_dtype=torch.float64)
    torch.testing.assert_close(allocated.cpu(), reference, rtol=0, atol=0)
    direct = fs.flagsparse_spmv_csr(a, ci, rp, x, (5, n), op=op, alg=alg, out_dtype=torch.float64)
    torch.testing.assert_close(direct.cpu(), reference, rtol=0, atol=0)
    reused = fs.flagsparse_spmv_csr(a, ci, rp, x, (5, n), op=op, alg=alg,
                                   prepared=prepared, out=out)
    assert reused is out
    torch.testing.assert_close(reused.cpu(), reference, rtol=0, atol=0)
