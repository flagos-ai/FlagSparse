"""Direct PageRank GPU entry points must not bypass the collector's identity gate."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from applications.pagerank.backends import flagsparse_backend as adapter
from tools.ci import flagtree_environment as identity


def runtime(monkeypatch, compiler, *, hip=None, compiler_backend=None, library_path=None):
    device = SimpleNamespace(type="cuda", index=0)
    torch = SimpleNamespace(device=lambda value: device, __version__="test",
                            version=SimpleNamespace(hip=hip, cuda=None if hip else "test"),
                            cuda=SimpleNamespace(is_available=lambda: True,
                                                 get_device_properties=lambda d: SimpleNamespace(gcnArchName="gfx936"),
                                                 get_device_name=lambda d: "test"))
    library = SimpleNamespace(__file__=str(library_path or Path(adapter.__file__).resolve().parents[3] / "src/flagsparse/__init__.py"))
    imported = []

    def load(name):
        imported.append(name)
        return {"torch": torch, "flagsparse": library,
                "triton._flagtree_backend": SimpleNamespace(FLAGTREE_BACKEND=compiler_backend)}[name]

    monkeypatch.setattr(adapter, "import_module", load)
    calls = []
    monkeypatch.setattr(identity, "collect_flagtree_identity", lambda: calls.append(True) or compiler)
    return adapter.FlagSparseBackend(), imported, calls


def test_environment_accepts_external_library_and_records_location(monkeypatch, tmp_path):
    path = tmp_path / "other" / "flagsparse" / "__init__.py"
    backend, _, _ = runtime(monkeypatch, {"status": "PASS", "ownership": {"verified": True}},
                            library_path=path)
    assert backend.environment()["flagsparse_import_path"] == str(path)


def test_selected_operator_location_is_checked(monkeypatch, tmp_path):
    path = tmp_path / "other" / "flagsparse" / "__init__.py"
    monkeypatch.setenv("PAGERANK_FLAGSPARSE_INIT", str(path))
    compiler = {"status": "PASS", "ownership": {"verified": True}}
    backend, _, _ = runtime(monkeypatch, compiler)
    with pytest.raises(RuntimeError, match="FlagSparse import mismatch"):
        backend.environment()


def test_wrong_compiler_rejected_before_importing_flag_sparse_kernels(monkeypatch):
    backend, imported, calls = runtime(monkeypatch, {"status": "FAILED", "errors": ["RECORD hash mismatch"]})
    with pytest.raises(RuntimeError, match="current-environment FlagTree.*RECORD hash mismatch"):
        backend._ensure_runtime()
    assert imported == ["torch"] and calls == [True]
    assert backend._fs is None


def test_valid_flagtree_identity_is_recorded_and_not_checked_per_product_call(monkeypatch):
    compiler = {"status": "PASS", "ownership": {"verified": True}, "triton": {"version": "3.6.0"}}
    backend, imported, calls = runtime(monkeypatch, compiler)
    backend._ensure_runtime()
    report = backend.environment()
    assert imported == ["torch", "flagsparse"] and calls == [True]
    assert report["compiler_identity"] == compiler
    report["compiler_identity"]["triton"]["version"] = "changed by consumer"
    assert backend.environment()["compiler_identity"]["triton"]["version"] == "3.6.0"


@pytest.mark.parametrize("compiler_backend,accelerator", [("hcu", "dcu"), ("amd", "hip")])
def test_hip_uses_rocm_registry_and_records_hcu_separately(monkeypatch, compiler_backend, accelerator):
    compiler = {"status": "PASS", "ownership": {"verified": True}, "triton": {"version": "3.6.0"}}
    backend, _, _ = runtime(monkeypatch, compiler, hip="6.1", compiler_backend=compiler_backend)
    report = backend.environment()
    assert report["platform"] == "rocm" and report["accelerator"] == accelerator
    assert report["compiler_backend"] == compiler_backend and report["gcn_arch"] == "gfx936"
