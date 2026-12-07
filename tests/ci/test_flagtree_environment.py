"""Inspect actual distribution records without requiring Triton or a GPU."""

import base64
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools.ci import flagtree_environment as identity


def make_install(prefix, *, marker="_flagtree_backend.py", version="3.6.0", editable=None):
    site = prefix / "lib" / "site-packages"
    metadata = site / "flagtree-0.7.0.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: flagtree\nVersion: 0.7.0\n", encoding="utf-8")
    package = site / "triton" if editable is None else editable / "python" / "triton"
    package.mkdir(parents=True)
    source = package / "__init__.py"
    source.write_text(f"__version__ = {version!r}\n", encoding="utf-8")
    if marker:
        marker_path = package / marker
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text("FLAGTREE_BACKEND = ''\n", encoding="utf-8")
    if editable is not None:
        (metadata / "direct_url.json").write_text(json.dumps({"url": editable.as_uri(),
                                                              "dir_info": {"editable": True}}), encoding="utf-8")
    write_record(site, metadata)
    return SimpleNamespace(prefix=prefix, site=site, metadata=metadata, package=package, source=source,
                           distribution=importlib.metadata.PathDistribution(metadata), version=version)


def write_record(site, metadata):
    with (metadata / "RECORD").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for path in sorted(site.rglob("*")):
            if path.is_file() and path.name != "RECORD":
                data = path.read_bytes()
                digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                writer.writerow([path.relative_to(site).as_posix(), "sha256=" + digest, len(data)])


def use_install(monkeypatch, install, *, prefix=None, source=None):
    monkeypatch.setattr(identity.sys, "prefix", str(prefix or install.prefix))
    monkeypatch.setattr(identity.sys, "base_prefix", str(install.prefix.parent / "system"))
    monkeypatch.setattr(identity.sys, "executable", str(install.prefix / "bin" / "python"))
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setattr(identity.importlib.metadata, "distribution", lambda name: install.distribution)
    monkeypatch.setattr(identity.importlib, "import_module", lambda name: SimpleNamespace(
        __file__=str(source or install.source), __version__=install.version))


@pytest.mark.parametrize("marker", ["_flagtree_backend.py", "_flagtree_spec.py", "_flagtree_spec/__init__.py"])
def test_wheel_owns_actual_loaded_package_and_marker(monkeypatch, tmp_path, marker):
    install = make_install(tmp_path / "vpy", marker=marker)
    use_install(monkeypatch, install)
    result = identity.collect_flagtree_identity()
    assert result["status"] == "PASS", result
    assert result["ownership"]["kind"] == "wheel_record"
    assert all(row["verified"] for row in result["ownership"]["evidence"])
    assert result["executable"] == str(install.prefix / "bin" / "python")
    assert not identity.flagtree_identity_errors(result, "3.6")


@pytest.mark.parametrize("changed", ["__init__.py", "_flagtree_backend.py"])
def test_upstream_overwrite_does_not_pass_remaining_flagtree_metadata(monkeypatch, tmp_path, changed):
    install = make_install(tmp_path / "vpy")
    (install.package / changed).write_text("# overwritten by another package\n", encoding="utf-8")
    use_install(monkeypatch, install)
    result = identity.collect_flagtree_identity()
    assert result["status"] == "FAILED"
    assert any(r.get("reason") == "record_hash_mismatch" for r in result["ownership"]["evidence"])


def test_record_hash_is_required(monkeypatch, tmp_path):
    install = make_install(tmp_path / "vpy")
    (install.metadata / "RECORD").write_text("triton/__init__.py,,\ntriton/_flagtree_backend.py,,\n", encoding="utf-8")
    use_install(monkeypatch, install)
    result = identity.collect_flagtree_identity()
    assert result["status"] == "FAILED"
    assert result["ownership"]["evidence"][0]["reason"] == "record_hash_missing"


def test_distribution_present_but_loaded_triton_shadowed(monkeypatch, tmp_path):
    install = make_install(tmp_path / "vpy")
    shadow = make_install(tmp_path / "system")
    use_install(monkeypatch, install, source=shadow.source)
    result = identity.collect_flagtree_identity()
    assert result["status"] == "FAILED"
    assert any("outside the current Python prefix" in error for error in result["errors"])
    assert not result["ownership"]["verified"]


def test_system_flagtree_leaking_into_venv_is_rejected(monkeypatch, tmp_path):
    install = make_install(tmp_path / "system")
    use_install(monkeypatch, install, prefix=tmp_path / "vpy")
    result = identity.collect_flagtree_identity()
    assert result["status"] == "FAILED"
    assert any("distribution metadata is outside" in error for error in result["errors"])


def test_flagtree_marker_is_required_even_with_record_ownership(monkeypatch, tmp_path):
    install = make_install(tmp_path / "vpy", marker=None)
    use_install(monkeypatch, install)
    result = identity.collect_flagtree_identity()
    assert result["status"] == "FAILED"
    assert any("no FlagTree-specific marker" in error for error in result["errors"])


def test_activated_environment_mismatch_and_nested_conda(monkeypatch, tmp_path):
    install = make_install(tmp_path / "vpy")
    use_install(monkeypatch, install)
    monkeypatch.setenv("VIRTUAL_ENV", str(install.prefix))
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path / "parent_conda"))
    assert identity.collect_flagtree_identity()["status"] == "PASS"
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "other"))
    result = identity.collect_flagtree_identity()
    assert result["status"] == "FAILED"
    assert any("VIRTUAL_ENV does not match" in error for error in result["errors"])


@pytest.mark.parametrize("directory", ["source with space", "source%20with%25literal"])
def test_verified_editable_uses_current_env_metadata_and_its_source(monkeypatch, tmp_path, directory):
    install = make_install(tmp_path / "vpy", editable=tmp_path / directory)
    use_install(monkeypatch, install)
    result = identity.collect_flagtree_identity()
    assert result["status"] == "PASS", result
    assert result["ownership"]["kind"] == "editable_direct_url"


def simulate_bind_alias(monkeypatch, canonical, alias):
    """Simulate equal inode identity for two separate mount paths on Windows."""
    shutil.copytree(canonical, alias)
    original = Path.samefile

    def samefile(left, right):
        def unalias(value):
            value = Path(value)
            return canonical / value.relative_to(alias) if value.is_relative_to(alias) else value
        return original(unalias(left), unalias(right))

    monkeypatch.setattr(Path, "samefile", samefile)


@pytest.mark.parametrize("prefix_is_alias", [False, True])
def test_bound_mount_aliases_match_venv_record_and_package(monkeypatch, tmp_path, prefix_is_alias):
    install = make_install(tmp_path / "data_run01" / "vpy")
    alias = tmp_path / "data_home" / "vpy"
    simulate_bind_alias(monkeypatch, install.prefix, alias)
    aliased_source = alias / install.source.relative_to(install.prefix)
    use_install(monkeypatch, install, prefix=alias if prefix_is_alias else install.prefix,
                source=aliased_source)
    monkeypatch.setenv("VIRTUAL_ENV", str(install.prefix if prefix_is_alias else alias))
    result = identity.collect_flagtree_identity()
    assert result["status"] == "PASS", result
    assert result["ownership"]["kind"] == "wheel_record"


def test_editable_source_bound_mount_alias_matches_direct_url(monkeypatch, tmp_path):
    source = tmp_path / "run01" / "FlagTree"
    alias = tmp_path / "home" / "FlagTree"
    install = make_install(tmp_path / "vpy", editable=source)
    simulate_bind_alias(monkeypatch, source, alias)
    use_install(monkeypatch, install, source=alias / install.source.relative_to(source))
    result = identity.collect_flagtree_identity()
    assert result["status"] == "PASS", result
    assert result["ownership"]["kind"] == "editable_direct_url"


def test_same_path_falls_back_to_resolved_paths_when_stat_is_unavailable(monkeypatch, tmp_path):
    def inaccessible(left, right):
        raise OSError("stat unavailable")
    monkeypatch.setattr(Path, "samefile", inaccessible)
    assert identity._same_path(tmp_path / "missing", tmp_path / "dir" / ".." / "missing")
    assert not identity._same_path(tmp_path / "missing", tmp_path / "different")


def test_editable_direct_url_does_not_authorize_unrelated_triton(monkeypatch, tmp_path):
    install = make_install(tmp_path / "vpy", editable=tmp_path / "FlagTree")
    other = make_install(tmp_path / "another_install", editable=tmp_path / "unrelated")
    use_install(monkeypatch, install, source=other.source)
    assert identity.collect_flagtree_identity()["status"] == "FAILED"


@pytest.mark.parametrize("actual,expected,ok", [
    ("3.6.0", "3.6", True), ("3.6.0+git123", "3.6", True), ("3.6.1", "3.6", True),
    ("3.60.0", "3.6", False), ("3.3.0", "3.6", False), (None, "3.6", False),
    ("3.6.1", "3.6.0", False), ("3.6.0", "banana", False),
])
def test_version_prefix_has_numeric_component_boundaries(actual, expected, ok):
    metadata = {"status": "PASS", "ownership": {"verified": True}, "triton": {"version": actual}}
    assert (not identity.flagtree_identity_errors(metadata, expected)) == ok


def test_missing_identity_cannot_be_mistaken_for_verified():
    assert identity.flagtree_identity_errors({})


def test_real_import_and_distribution_record_in_subprocess(tmp_path):
    install = make_install(tmp_path / "vpy")
    root = Path(__file__).resolve().parents[2]
    code = """
import json, sys
sys.path.insert(0, sys.argv[1])
sys.prefix = sys.argv[2]
from tools.ci.flagtree_environment import collect_flagtree_identity
print(json.dumps(collect_flagtree_identity()))
"""
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.pop("CONDA_PREFIX", None)
    # Fake package is deliberately pure Python. A GPU import/initialization
    # would fail; this checks real importlib.metadata ownership and real import.
    process = subprocess.run([sys.executable, "-c", code, str(install.site), str(install.prefix)],
                             cwd=root, env=env, capture_output=True, text=True, check=True)
    result = json.loads(process.stdout)
    assert result["status"] == "PASS", result
    assert Path(result["triton"]["module_path"]) == install.source
