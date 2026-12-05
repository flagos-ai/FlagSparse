"""Application overlays are verified and backed up without changing kernels."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[4] / "tools/install_pagerank_application.py"
spec = importlib.util.spec_from_file_location("pagerank_delivery_installer", path)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def prepare(tmp_path):
    bundle, repo = tmp_path / "bundle", tmp_path / "repo"
    kernel = repo / "src/flagsparse/__init__.py"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("original kernel package")
    payloads = {"applications/__init__.py": "", "applications/pagerank/collect_experiments.py": "new collector"}
    for name, text in payloads.items():
        f = bundle / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    (bundle / "MANIFEST.json").write_text(json.dumps({"schema_version": 1, "files": {
        name: hashlib.sha256((bundle / name).read_bytes()).hexdigest() for name in payloads}}))
    return bundle, repo, kernel


def test_install_backs_up_application_and_preserves_parent_package_and_kernels(tmp_path):
    bundle, repo, kernel = prepare(tmp_path)
    app = repo / "applications"
    (app / "pagerank").mkdir(parents=True)
    (app / "__init__.py").write_text("custom application initialization")
    old = app / "pagerank/collect_experiments.py"
    old.write_text("old collector")
    result = installer.install(bundle, repo)
    assert old.read_text() == "new collector"
    assert (Path(result["backup"]) / "applications/pagerank/collect_experiments.py").read_text() == "old collector"
    assert (app / "__init__.py").read_text() == "custom application initialization"
    assert kernel.read_text() == "original kernel package"
    assert installer.install(bundle, repo, verify_only=True)["status"] == "VERIFIED"
    assert installer.install(bundle, repo)["changed"] == 0


def test_tampered_payload_fails_before_any_application_mutation(tmp_path):
    bundle, repo, _ = prepare(tmp_path)
    (bundle / "applications/pagerank/collect_experiments.py").write_text("changed")
    with pytest.raises(ValueError, match="SHA256"):
        installer.install(bundle, repo)
    assert not (repo / "applications").exists()


@pytest.mark.parametrize("name", ["../outside", "/tmp/outside", "src/flagsparse/__init__.py", "tools/other.py", "C:/outside", "applications/pagerank/../../outside"])
def test_installer_rejects_paths_outside_its_application_scope(name):
    with pytest.raises(ValueError):
        installer.safe_relative(name)
