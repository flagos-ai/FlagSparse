"""Direct pytest must verify compiler identity before GPU tests can skip."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools.ci import pytest_flagtree as plugin


REPO = Path(__file__).resolve().parents[2]


def session(*, required=False, expected=None, reporter=True):
    messages = []
    terminal = SimpleNamespace(write_line=messages.append) if reporter else None
    options = dict(require_flagtree=required, expected_triton_version=expected)
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default),
                             pluginmanager=SimpleNamespace(getplugin=lambda name: terminal))
    return SimpleNamespace(config=config), messages


def test_default_cpu_pytest_does_not_import_compiler_helper(monkeypatch):
    monkeypatch.setattr(plugin, "_identity_helpers", lambda: pytest.fail("compiler gate must be optional for CPU pytest"))
    current, messages = session()
    plugin.pytest_sessionstart(current)
    assert not messages and not hasattr(current.config, "_flagtree_identity")


@pytest.mark.parametrize("required,expected", [(True, None), (False, "3.6"), (True, "3.6.0")])
def test_required_identity_is_checked_and_reported_before_collection(monkeypatch, required, expected):
    identity = dict(executable="/venv/bin/python", triton_version="3.6.0", flagtree_version="0.7.0")
    checked = []

    def validate(value, *, expected_triton_version):
        checked.append((value, expected_triton_version))
        return []

    monkeypatch.setattr(plugin, "_identity_helpers", lambda: (lambda: identity, validate))
    current, messages = session(required=required, expected=expected)
    plugin.pytest_sessionstart(current)
    assert checked == [(identity, expected)]
    assert current.config._flagtree_identity is identity
    assert len(messages) == 1 and json.dumps(identity, sort_keys=True) in messages[0]


def test_wrong_identity_is_usage_error_with_actual_metadata(monkeypatch):
    identity = dict(executable="/usr/bin/python", triton_version="3.3.0", flagtree_version=None)
    monkeypatch.setattr(plugin, "_identity_helpers",
                        lambda: (lambda: identity, lambda value, **kwargs: ["FlagTree missing", "expected 3.6"]))
    current, _ = session(required=True)
    with pytest.raises(pytest.UsageError) as raised:
        plugin.pytest_sessionstart(current)
    text = str(raised.value)
    assert all(value in text for value in ("before collection", "FlagTree missing", "expected 3.6", "/usr/bin/python", "3.3.0"))


def test_identity_collection_exception_is_a_clear_usage_error(monkeypatch):
    def broken():
        raise ImportError("broken FlagTree installation")

    monkeypatch.setattr(plugin, "_identity_helpers", broken)
    current, _ = session(expected="3.6")
    with pytest.raises(pytest.UsageError, match="ImportError: broken FlagTree installation"):
        plugin.pytest_sessionstart(current)


def _isolated_project(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text('pytest_plugins = ["tools.ci.pytest_flagtree"]\n', encoding="utf-8")
    # Force the absence of these packages even on GPU CI nodes that have them.
    # This is test process isolation; production code never edits sys.modules.
    (tmp_path / "sitecustomize.py").write_text('''\
import importlib.metadata
import sys
original_distribution = importlib.metadata.distribution
def distribution(name):
    if name.lower().replace("_", "-") == "flagtree":
        raise importlib.metadata.PackageNotFoundError(name)
    return original_distribution(name)
importlib.metadata.distribution = distribution
sys.modules["triton"] = None
sys.modules["flagtree"] = None
''', encoding="utf-8")
    return dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                PYTHONPATH=os.pathsep.join((str(tmp_path), str(REPO))))


@pytest.mark.parametrize("flags", [["--require-flagtree"], ["--expected-triton-version", "3.6"]])
def test_direct_pytest_without_flagtree_fails_before_module_skip(tmp_path, flags):
    env = _isolated_project(tmp_path)
    (tmp_path / "test_gpu.py").write_text('''\
raise AssertionError("COLLECTION_MUST_NOT_START")
''', encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-c", "pytest.ini", *flags, "test_gpu.py"],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, output
    assert "FlagTree identity check failed before collection" in output
    assert "COLLECTION_MUST_NOT_START" not in output
    assert "skipped" not in output


def test_direct_cpu_pytest_without_flagtree_still_runs(tmp_path):
    env = _isolated_project(tmp_path)
    (tmp_path / "test_cpu.py").write_text("def test_cpu():\n    assert 2 + 2 == 4\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-c", "pytest.ini", "test_cpu.py"],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
