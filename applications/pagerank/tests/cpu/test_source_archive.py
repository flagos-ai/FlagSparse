import hashlib
import zipfile

import pytest

from applications.pagerank import benchmark


def test_source_archive_contains_exact_snapshotted_bytes(tmp_path, monkeypatch):
    source = tmp_path / "project"
    source.mkdir()
    content = b"answer = 42\n"
    (source / "module.py").write_bytes(content)
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setattr(benchmark, "REPO_ROOT", source)
    snapshot = {"application_files": {"module.py": hashlib.sha256(content).hexdigest()}}
    benchmark.archive_application(output, snapshot)
    with zipfile.ZipFile(output / "application_source.zip") as archive:
        assert archive.read("module.py") == content


def test_changed_source_is_not_silently_archived_under_old_identity(tmp_path, monkeypatch):
    (tmp_path / "module.py").write_text("changed = True\n", encoding="utf-8")
    monkeypatch.setattr(benchmark, "REPO_ROOT", tmp_path)
    snapshot = {"application_files": {"module.py": hashlib.sha256(b"old\n").hexdigest()}}
    with pytest.raises(RuntimeError, match="source changed"):
        benchmark.archive_application(tmp_path, snapshot)
