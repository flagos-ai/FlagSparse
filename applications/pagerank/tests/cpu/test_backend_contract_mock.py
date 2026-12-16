"""Adapter wiring and ownership tests that need neither torch nor a GPU."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from applications.pagerank.backends import UnsupportedError
from applications.pagerank.backends import flagsparse_backend as adapter
from applications.pagerank.models import PRECISIONS


class Tensor:
    def __init__(self, shape, dtype="float32", device="cuda:0", storage=None, contiguous=True):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.storage = object() if storage is None else storage
        self.contiguous = contiguous
        self.payload = None

    def is_contiguous(self):
        return self.contiguous

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: id(self.storage))


class FakeTorch:
    float16, bfloat16, float32, float64, int32 = "float16", "bfloat16", "float32", "float64", "int32"
    cuda = SimpleNamespace(device=lambda device: nullcontext())
    is_tensor = staticmethod(lambda value: isinstance(value, Tensor))
    as_tensor = staticmethod(lambda value, *, dtype, device: Tensor((len(value),), dtype, device))


class FakeLibrary:
    __file__ = "test-only-public-api-fake"

    def __init__(self):
        self.queries, self.prepares, self.runs = [], [], []

    def list_spmv_csr_algorithms(self, **kwargs):
        self.queries.append(kwargs)
        return ("legacy_segbin", "other_candidate")

    def list_spmm_csr_algorithms(self, **kwargs):
        self.queries.append(kwargs)
        return ("csr_row_panel", "other_candidate")

    def get_spmv_csr_algorithm_spec(self, algorithm):
        return {"compute_dtype": "float32"}

    get_spmm_csr_algorithm_spec = get_spmv_csr_algorithm_spec

    def prepare_spmv_csr(self, *args, **kwargs):
        self.prepares.append(("vector", args, kwargs))
        return object()

    def prepare_spmm_csr_route(self, *args, **kwargs):
        self.prepares.append(("batch", args, kwargs))
        return object()

    def flagsparse_spmv_csr_run(self, prepared, rhs, **kwargs):
        self.runs.append(kwargs)
        kwargs["out"].payload = rhs.payload
        if kwargs["return_meta"]:
            return kwargs["out"], {"alg": "runtime_resolved", "compute_dtype": "float32"}
        return kwargs["out"]

    flagsparse_spmm_csr_run = flagsparse_spmv_csr_run


@pytest.fixture
def backend(monkeypatch):
    instance = adapter.FlagSparseBackend(profile={
        "vector": {"algorithm": "legacy_segbin", "config": {"example": 1}},
        "batch": {"algorithm": "csr_row_panel", "config": {}},
    })
    instance._torch, instance._fs, instance._backend = FakeTorch(), FakeLibrary(), "cuda"
    monkeypatch.setattr(adapter, "_copy_csr_arrays", lambda matrix: ([1, 2], [0, 1], [0, 1, 1, 2], 3))
    return instance


@pytest.mark.parametrize("form,batch_size,shape", [("vector", None, (3,)), ("batch", 1, (3, 1)), ("batch", 8, (3, 8))])
def test_apply_uses_public_run_once_and_preserves_out(backend, form, batch_size, shape):
    product = backend.bind_product(object(), PRECISIONS["fp16_fp32"], form=form, batch_size=batch_size)
    rhs, out = Tensor(shape, "float16"), Tensor(shape, "float32")
    for value in (1, 5, 9):
        rhs.payload = value
        assert product.apply(rhs, out=out) is out
        assert out.payload == value
    assert len(backend._fs.runs) == 3
    assert all(not kwargs["return_meta"] and not kwargs["return_time"] and not kwargs["timing"]
               for kwargs in backend._fs.runs)
    assert backend._fs.runs[-1]["out_dtype"] == "float32"
    assert backend._fs.prepares[0][2]["alg"] == "auto"
    assert backend._fs.prepares[0][2]["config"] is None
    if form == "batch":
        assert "index_fallback_policy" not in backend._fs.prepares[0][2]
        assert backend._fs.runs[-1]["op_b"] == "non"
    else:
        assert backend._fs.prepares[0][2]["index_fallback_policy"] == "strict"


@pytest.mark.parametrize("form,b", [("vector", None), ("batch", 32)])
def test_hip_mixed_uses_public_rocm_route(backend, form, b):
    backend._backend = "rocm"
    product = backend.bind_product(object(), PRECISIONS["fp16_fp32"], form=form, batch_size=b)
    assert backend._fs.queries[-1]["backend"] == "rocm"
    shape = (3,) if b is None else (3, b)
    out = Tensor(shape, "float32")
    assert product.apply(Tensor(shape, "float16"), out=out) is out
    assert backend._fs.prepares[-1][0] == form
    assert backend._fs.runs[-1]["out_dtype"] == "float32"


def test_list_does_not_hide_unsupported_candidates(backend):
    assert backend.list_algorithms("vector") == ["legacy_segbin", "other_candidate"]
    assert backend._fs.queries[-1] == {}


def test_explicit_algorithm_and_profile_stay_in_adapter(backend):
    product = backend.bind_product(object(), PRECISIONS["fp32"], form="vector", algorithm="legacy_segbin")
    assert backend._fs.prepares[-1][2]["config"] == {"example": 1}
    assert product.report["alg_resolved"] == "unknown"
    assert not hasattr(product, "prepared")
    with pytest.raises(UnsupportedError, match="not declared"):
        backend.bind_product(object(), PRECISIONS["fp32"], form="batch", batch_size=8, algorithm="missing")


@pytest.mark.parametrize("kind", ["shape", "dtype", "device", "alias", "strided"])
def test_invalid_buffers_rejected_before_run(backend, kind):
    product = backend.bind_product(object(), PRECISIONS["fp32"], form="vector")
    rhs, out = Tensor((3,)), Tensor((3,))
    if kind == "shape":
        rhs.shape = (3, 1)
    elif kind == "dtype":
        rhs.dtype = "float16"
    elif kind == "device":
        out.device = "cpu"
    elif kind == "alias":
        out.storage = rhs.storage
    else:
        out.contiguous = False
    with pytest.raises((ValueError, TypeError)):
        product.apply(rhs, out=out)
    assert not backend._fs.runs


def test_diagnostics_are_explicit_and_do_not_claim_verified_compute(backend):
    product = backend.bind_product(object(), PRECISIONS["fp32"], form="vector")
    rhs, out = Tensor((3,)), Tensor((3,))
    meta = backend.diagnostics(product, rhs, out)
    assert meta["alg"] == product.report["alg_resolved"] == "runtime_resolved"
    assert product.report["actual_compute_dtype"] == "unknown"
    assert len(backend._fs.runs) == 1 and backend._fs.runs[0]["return_meta"]


def test_runtime_errors_are_not_converted_to_unsupported(backend, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("compiler failure")
    monkeypatch.setattr(backend._fs, "flagsparse_spmv_csr_run", fail)
    product = backend.bind_product(object(), PRECISIONS["fp32"], form="vector")
    with pytest.raises(RuntimeError, match="compiler failure"):
        product.apply(Tensor((3,)), out=Tensor((3,)))


def test_wrong_return_identity_is_a_contract_failure(backend, monkeypatch):
    monkeypatch.setattr(backend._fs, "flagsparse_spmv_csr_run", lambda *args, **kwargs: Tensor((3,)))
    product = backend.bind_product(object(), PRECISIONS["fp32"], form="vector")
    with pytest.raises(RuntimeError, match="return out"):
        product.apply(Tensor((3,)), out=Tensor((3,)))


@pytest.mark.solver_cpu
@pytest.mark.parametrize("precision_name", ["fp32", "fp64"])
@pytest.mark.parametrize("form,batch_size", [("vector", None), ("batch", 2)])
def test_cpu_sparse_diagnostic_matches_independent_reference(precision_name, form, batch_size):
    torch = pytest.importorskip("torch", reason="CPU sparse diagnostic smoke needs torch")
    sp = pytest.importorskip("scipy.sparse")
    np = pytest.importorskip("numpy")
    from applications.pagerank.backends import TorchBackend

    matrix = sp.csr_matrix(np.array([[0., .25, .75], [0., 0., 0.], [1., 0., 0.]], dtype=np.float64))
    spec = PRECISIONS[precision_name]
    product = TorchBackend().bind_product(matrix, spec, form=form, batch_size=batch_size)
    shape = (3,) if form == "vector" else (3, 2)
    rhs = torch.arange(1, 1 + int(np.prod(shape)), dtype=getattr(torch, spec.storage_dtype)).reshape(shape)
    out = torch.full_like(rhs, -100)
    expected = torch.as_tensor(matrix @ rhs.numpy(), dtype=rhs.dtype)
    assert product.apply(rhs, out=out) is out
    torch.testing.assert_close(out, expected)
    assert product.report["same_device_gpu_baseline"] is False


@pytest.mark.parametrize("algorithm", ["auto", "default"])
def test_cli_tuning_options_cannot_be_silently_ignored_for_auto(algorithm):
    from applications.pagerank.benchmark import _backend
    from applications.pagerank.config import load_config

    with pytest.raises(ValueError, match="explicit|auto|algorithm"):
        cfg = load_config(overrides={"execution": {"algorithm": algorithm,
                                                   "algorithm_config": {"num_warps": 2}}})
        _backend(cfg)


@pytest.mark.solver_cpu
def test_later_repeat_failure_keeps_prior_rows_and_actual_repeat_number(tmp_path, monkeypatch):
    pytest.importorskip("torch", reason="runner regression uses CPU sparse diagnostics")
    pytest.importorskip("scipy.sparse")
    import csv
    import json
    from applications.pagerank import benchmark, pagerank
    from applications.pagerank.config import load_config

    cfg = load_config(overrides={"execution": {"provider": "torch", "device": "cpu"},
                                 "precisions": ["fp64"], "repeat": 3, "warmup_steps": 0})
    monkeypatch.setattr(benchmark, "code_snapshot", lambda provider=None: (
        {"commit": "test-only", "tracked_patch_sha256": "test", "application_source_hash": "test", "application_files": {}}, ""))
    original = pagerank.solve
    calls = 0
    def fail_second_repeat(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated second-repeat failure")
        return original(**kwargs)
    monkeypatch.setattr(pagerank, "solve", fail_second_repeat)
    output = tmp_path / "run"
    args = SimpleNamespace(command="run", output=str(output), save_scores=False, fail_fast=False)
    assert benchmark.run_experiments(cfg, args) == 2
    json_rows = [json.loads(line) for line in (output / "application.jsonl").read_text(encoding="utf-8").splitlines()]
    with (output / "application.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert any(row["repeat"] == 0 and row["status"] == "PASS" for row in json_rows)
    assert any(row["repeat"] == 1 and row["status"] == "ERROR" for row in json_rows)
    assert len({row["repeat"] for row in json_rows}) == len(json_rows)
    assert {(row["case_id"], row["repeat"], row["status"]) for row in json_rows} == {
        (row["case_id"], int(row["repeat"]), row["status"]) for row in csv_rows}
