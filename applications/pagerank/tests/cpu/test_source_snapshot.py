import hashlib
import shutil
import subprocess

import pytest

from applications.pagerank import source_snapshot


def make_sources(root):
    app = root / "applications" / "pagerank"
    app.mkdir(parents=True)
    (app / "solver.py").write_text("value = 1\n", encoding="utf-8")
    ops = root / "src" / "flagsparse" / "sparse_operations"
    ops.mkdir(parents=True)
    kernel = ops / "kernel.py"
    kernel.write_text("kernel_version = 1\n", encoding="utf-8")
    return kernel


def test_enclosing_repository_is_not_collected(tmp_path, monkeypatch):
    repo = tmp_path / "uploaded"
    make_sources(repo)
    calls = []

    def git(root, *args):
        calls.append(args)
        assert args == ("rev-parse", "--show-toplevel"), "must not query enclosing status or diff"
        return str(tmp_path) + "\n"

    monkeypatch.setattr(source_snapshot, "_git", git)
    snapshot, patch = source_snapshot.build_code_snapshot(repo)
    assert calls == [("rev-parse", "--show-toplevel")]
    assert snapshot["commit"] == "unversioned"
    assert snapshot["git_scope"] == "unversioned"
    assert snapshot["git_unavailable_reason"] == "repository_root_mismatch"
    assert snapshot["status"] == patch == ""
    assert snapshot["application_files"] and snapshot["operator_files"]


@pytest.mark.skipif(shutil.which("git") is None, reason="real repository boundary test requires git")
def test_actual_uploaded_folder_ignores_ancestor_git(tmp_path):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    (tmp_path / "unrelated_private_file.txt").write_text("outside project", encoding="utf-8")
    repo = tmp_path / "uploaded"
    make_sources(repo)
    snapshot, patch = source_snapshot.build_code_snapshot(repo)
    assert snapshot["git_scope"] == "unversioned"
    assert snapshot["status"] == patch == ""
    assert "unrelated_private_file" not in str(snapshot)


def test_operator_edit_changes_identity_without_application_change(tmp_path, monkeypatch):
    kernel = make_sources(tmp_path)
    monkeypatch.setattr(source_snapshot, "_git", lambda *args: None)
    before, _ = source_snapshot.build_code_snapshot(tmp_path)
    content = b"kernel_version = 2\n"
    kernel.write_bytes(content)
    after, _ = source_snapshot.build_code_snapshot(tmp_path)
    assert before["application_source_hash"] == after["application_source_hash"]
    assert before["operator_source_hash"] != after["operator_source_hash"]
    assert after["operator_files"]["src/flagsparse/sparse_operations/kernel.py"] == hashlib.sha256(content).hexdigest()
    assert after["operator_source_available"] is True


def test_own_repository_keeps_commit_and_patch(tmp_path, monkeypatch):
    make_sources(tmp_path)
    values = {("rev-parse", "--show-toplevel"): str(tmp_path) + "\n",
              ("rev-parse", "HEAD"): "abc123\n", ("status", "--short"): " M local.py\n",
              ("diff", "--binary", "HEAD"): "local patch\n"}
    monkeypatch.setattr(source_snapshot, "_git", lambda root, *args: values[args])
    snapshot, patch = source_snapshot.build_code_snapshot(tmp_path)
    assert snapshot["git_scope"] == "repository"
    assert snapshot["commit"] == "abc123"
    assert snapshot["status"] == " M local.py\n"
    assert patch == "local patch\n"


@pytest.mark.parametrize("suffix", [".cu", ".cuh", ".hip", ".cpp", ".cc", ".c", ".h", ".hpp",
                                    ".json", ".yaml", ".yml", ".toml", ".ini"])
def test_native_source_and_config_edits_change_hash_but_caches_do_not(tmp_path, monkeypatch, suffix):
    directory = make_sources(tmp_path).parent
    source = directory / ("native_or_config" + suffix)
    source.write_text("original\n", encoding="utf-8")
    monkeypatch.setattr(source_snapshot, "_git", lambda *args: None)
    before, _ = source_snapshot.build_code_snapshot(tmp_path)
    cache = directory / ".cache"
    cache.mkdir()
    (cache / ("cached" + suffix)).write_text("cache\n", encoding="utf-8")
    (directory / "compiled.so").write_bytes(b"binary")
    unchanged, _ = source_snapshot.build_code_snapshot(tmp_path)
    assert unchanged["operator_source_hash"] == before["operator_source_hash"]
    source.write_text("changed\n", encoding="utf-8")
    after, _ = source_snapshot.build_code_snapshot(tmp_path)
    assert after["operator_source_hash"] != before["operator_source_hash"]
    assert after["application_source_hash"] == before["application_source_hash"]


def test_missing_git_and_operator_sources_are_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(source_snapshot, "_git", lambda *args: None)
    snapshot, patch = source_snapshot.build_code_snapshot(tmp_path)
    assert snapshot["git_scope"] == "unversioned"
    assert snapshot["operator_source_available"] is False
    assert snapshot["operator_files"] == {}
    assert patch == ""


def test_application_directory_cannot_escape_repository(tmp_path):
    with pytest.raises(ValueError, match="inside repository"):
        source_snapshot.build_code_snapshot(tmp_path, tmp_path.parent)


def test_selected_external_kernel_is_hashed_without_collecting_siblings(tmp_path, monkeypatch):
    monkeypatch.setattr(source_snapshot, "_git", lambda *args: None)
    repo = tmp_path / "app"
    local = make_sources(repo)
    external = tmp_path / "environment" / "flagsparse"
    external.mkdir(parents=True)
    kernel = external / "__init__.py"
    kernel.write_text("version = 1")
    (external.parent / "other.py").write_text("unrelated")
    def snapshot():
        return source_snapshot.build_code_snapshot(repo, operator_root=external)[0]
    first = snapshot()
    assert list(first["operator_files"]) == ["__init__.py"]
    local.write_text("other_version = 2")
    assert first["operator_source_hash"] == snapshot()["operator_source_hash"]
    kernel.write_text("version = 2")
    assert first["operator_source_hash"] != snapshot()["operator_source_hash"]
