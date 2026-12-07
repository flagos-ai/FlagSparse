"""Real product smoke; absence of a GPU is a skip, compilation failure is not."""

import pytest

torch = pytest.importorskip("torch", reason="GPU smoke requires target-node torch")
pytest.importorskip("triton", reason="GPU smoke requires target-node Triton/FlagTree")
np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy.sparse", reason="GPU smoke requires SciPy graph setup")

from applications.pagerank.backends import FlagSparseBackend, UnsupportedError
from applications.pagerank.models import PRECISIONS

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA/DCU GPU available")]


def matrix9():
    return sp.csr_matrix((np.array([.3, .7, 1., .25, .75, .5, .5], dtype=np.float64),
                          (np.array([0, 8, 1, 2, 4, 6, 0]), np.array([1, 1, 2, 4, 4, 5, 5]))), shape=(9, 9))


@pytest.mark.parametrize("precision_name", list(PRECISIONS))
@pytest.mark.parametrize("form,batch_size", [("vector", None), ("batch", 1), ("batch", 8), ("batch", 7), ("batch", 33)])
def test_native_products_reused_with_empty_rows_and_tails(precision_name, form, batch_size):
    backend = FlagSparseBackend()
    precision = PRECISIONS[precision_name]
    algorithm = "legacy_segbin" if form == "vector" else "csr_row_panel"
    matrix = matrix9()
    original_values = matrix.data.copy()
    try:
        product = backend.bind_product(matrix, precision, form=form, batch_size=batch_size, algorithm=algorithm)
    except UnsupportedError as exc:
        pytest.skip(f"explicitly undeclared combination: {exc}")
    shape = (9,) if form == "vector" else (9, batch_size)
    storage, output = getattr(torch, precision.storage_dtype), getattr(torch, precision.output_dtype)
    out = torch.empty(shape, dtype=output, device=backend.device)
    # Densification is confined to this 9-node independent reference, never the backend.
    reference_matrix = torch.from_numpy(matrix.toarray()).to(storage).double()
    tolerances = {"float16": (2e-3, 2e-3), "bfloat16": (2e-2, 2e-2),
                  "float32": (2e-5, 2e-6), "float64": (1e-12, 1e-13)}
    for offset in (0, 1, 4):
        source = ((torch.arange(np.prod(shape), dtype=torch.float64).reshape(shape) % 17 + offset + 1) / 19).to(storage)
        rhs = source.to(backend.device)
        snapshot = rhs.clone()
        out.fill_(-987)
        result = product.apply(rhs, out=out)
        backend.synchronize()
        assert result is out
        assert torch.equal(rhs, snapshot)
        golden = (reference_matrix @ source.double()).to(output)
        torch.testing.assert_close(out.cpu(), golden, rtol=tolerances[precision.output_dtype][0],
                                   atol=tolerances[precision.output_dtype][1])
        assert torch.equal(out[3], torch.zeros_like(out[3]))
    np.testing.assert_array_equal(matrix.data, original_values)


def test_actual_adapter_rejects_aliases_and_wrong_dimensions():
    backend = FlagSparseBackend()
    product = backend.bind_product(matrix9(), PRECISIONS["fp32"], form="batch", batch_size=8,
                                   algorithm="csr_row_panel")
    rhs = torch.ones((9, 8), device=backend.device)
    with pytest.raises(ValueError, match="alias"):
        product.apply(rhs, out=rhs)
    with pytest.raises(ValueError, match="shape"):
        product.apply(rhs[:, :1].contiguous(), out=torch.empty_like(rhs))
    with pytest.raises(TypeError, match="dtype"):
        product.apply(rhs.half(), out=torch.empty_like(rhs))


@pytest.mark.parametrize("algorithm", ["csr_row_panel", "csr_panel_staged_mixed"])
@pytest.mark.parametrize("load_nnz,accumulators", [(1, 4), (4, 4), (8, 1)])
def test_panel_compile_time_chunk_and_output(algorithm, load_nnz, accumulators):
    # Exercise both sides and equality of the compile-time chunk selection.
    # The former max(...) lowered to tl.maximum, causing a Triton 3.3 compile
    # error before any output could be computed. No compile errors are skipped.
    backend = FlagSparseBackend(profile={"batch": {"algorithm": algorithm, "config": {
        "panel_load_nnz": load_nnz, "panel_accumulators": accumulators}}})
    # A 17-entry row crosses every tested chunk boundary, plus an empty row
    # and tail row/column panels. This tests loop behavior beyond compilation.
    values = np.zeros((17, 17), dtype=np.float64)
    values[0, :] = np.arange(1, 18) / 32
    values[1, :9] = .25
    values[16, 16] = .5
    matrix = sp.csr_matrix(values)
    product = backend.bind_product(matrix, PRECISIONS["fp16_fp32"], form="batch", batch_size=7,
                                   algorithm=algorithm)
    source = torch.arange(119, dtype=torch.float32).reshape(17, 7).div(128).half()
    rhs = source.to(backend.device)
    out = torch.full((17, 7), float("nan"), dtype=torch.float32, device=backend.device)
    assert product.apply(rhs, out=out) is out
    backend.synchronize()
    reference = torch.from_numpy(matrix.toarray()).half().double() @ source.double()
    torch.testing.assert_close(out.cpu().double(), reference, rtol=2e-3, atol=2e-3)
    assert torch.equal(out[3], torch.zeros_like(out[3]))


@pytest.mark.parametrize("batch_size", [1, 8])
def test_spmm_and_separate_spmv_ppr_steps(batch_size):
    backend = FlagSparseBackend()
    matrix = matrix9()
    vector = backend.bind_product(matrix, PRECISIONS["fp64"], form="vector", algorithm="legacy_segbin")
    batch = backend.bind_product(matrix, PRECISIONS["fp64"], form="batch", batch_size=batch_size,
                                 algorithm="csr_row_panel")
    v = torch.eye(9, dtype=torch.float64, device=backend.device)[:, :batch_size].contiguous()
    dangling = torch.as_tensor(np.asarray(matrix.sum(axis=0)).ravel() == 0, device=backend.device)
    batch_state, scalar_state = v.clone(), v.clone()
    batch_out = torch.empty_like(v)
    one_rhs, one_out = torch.empty(9, dtype=torch.float64, device=backend.device), torch.empty(9, dtype=torch.float64, device=backend.device)
    for _ in range(12):
        batch.apply(batch_state, out=batch_out)
        batch_state = .85 * batch_out + v * (.85 * batch_state[dangling].sum(dim=0) + .15)
        next_columns = []
        for column in range(batch_size):
            one_rhs.copy_(scalar_state[:, column])
            vector.apply(one_rhs, out=one_out)
            next_columns.append(.85 * one_out + v[:, column] * (.85 * one_rhs[dangling].sum() + .15))
        scalar_state = torch.stack(next_columns, dim=1)
    backend.synchronize()
    torch.testing.assert_close(batch_state, scalar_state, rtol=1e-12, atol=1e-13)
