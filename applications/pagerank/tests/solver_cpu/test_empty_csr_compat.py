"""Keep empty-graph products valid on torch versions with strict CSR strides."""

import pytest

torch = pytest.importorskip("torch")
sp = pytest.importorskip("scipy.sparse")

from applications.pagerank.backends.torch_backend import TorchBackend
from applications.pagerank.models import PRECISIONS

pytestmark = pytest.mark.solver_cpu


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("form,batch_size", [("vector", None), ("batch", 1), ("batch", 3)])
def test_empty_csr_keeps_unit_index_stride_and_overwrites_output(monkeypatch, precision, form, batch_size):
    original = torch.sparse_csr_tensor
    calls = []

    def strict_constructor(ptr, cols, values, **kwargs):
        # PyTorch 2.8 checks this unconditionally, including nnz == 0.
        assert cols.stride(-1) == 1, "expected col_indices to be a contiguous tensor per batch"
        assert ptr.stride(-1) == 1
        assert kwargs["check_invariants"] is True
        calls.append((cols.numel(), tuple(kwargs["size"])))
        return original(ptr, cols, values, **kwargs)

    monkeypatch.setattr(torch, "sparse_csr_tensor", strict_constructor)
    product = TorchBackend().bind_product(sp.csr_matrix((4, 4), dtype="float64"),
                                         PRECISIONS[precision], form=form, batch_size=batch_size)
    shape = (4,) if form == "vector" else (4, batch_size)
    rhs = torch.ones(shape, dtype=getattr(torch, PRECISIONS[precision].storage_dtype))
    for value in (1.0, 7.0):
        rhs.fill_(value)
        snapshot = rhs.clone()
        out = torch.full_like(rhs, float("nan"))
        assert product.apply(rhs, out=out) is out
        assert torch.equal(rhs, snapshot)
        assert torch.equal(out, torch.zeros_like(out))
    assert calls == [(0, (4, 4))]
