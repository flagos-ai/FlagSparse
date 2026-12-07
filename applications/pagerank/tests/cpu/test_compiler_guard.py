"""Direct PageRank GPU entry points must not bypass the collector's identity gate."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from applications.pagerank.backends import flagsparse_backend as adapter
from tools.ci import flagtree_environment as identity


def runtime(monkeypatch, compiler):
    device = SimpleNamespace(type="cuda", index=0)
    torch = SimpleNamespace(device=lambda value: device, __version__="test",
                            version=SimpleNamespace(hip=None, cuda="test"),
                            cuda=SimpleNamespace(is_available=lambda: True,
                                                 get_device_properties=lambda d: None,
                                                 get_device_name=lambda d: "test"))
    library = SimpleNamespace(__file__=str(Path(adapter.__file__).resolve().parents[3] / "src/flagsparse/__init__.py"))
    imported = []

    def load(name):
        imported.append(name)
        return {"torch": torch, "flagsparse": library}[name]

    monkeypatch.setattr(adapter, "import_module", load)
    calls = []
    monkeypatch.setattr(identity, "collect_flagtree_identity", lambda: calls.append(True) or compiler)
    return adapter.FlagSparseBackend(), imported, calls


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
