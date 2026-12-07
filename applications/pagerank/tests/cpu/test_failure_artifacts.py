"""Failure logs must retain the nested runner exception, not just assert 2 == 0."""

import os
from pathlib import Path
import subprocess
import sys


def test_pytest_failure_report_includes_runner_artifacts(tmp_path):
    source = Path(__file__).resolve().parents[1] / "conftest.py"
    (tmp_path / "conftest.py").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_nested.py").write_text('''\
import json
def test_runner(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "failures.jsonl").write_text(json.dumps({"reason": "CSR_STRIDE_ROOT_CAUSE", "traceback": "FULL_STACK_SENTINEL"}), encoding="utf-8")
    (run / "startup_failure.json").write_text(json.dumps({"reason": "STARTUP_SENTINEL"}), encoding="utf-8")
    assert 2 == 0
''', encoding="utf-8")
    repo = Path(__file__).resolve().parents[4]
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PYTHONPATH=str(repo) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-c", "pytest.ini", "test_nested.py"],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1, result.stdout + result.stderr
    for expected in ("PageRank failure artifact", "CSR_STRIDE_ROOT_CAUSE", "FULL_STACK_SENTINEL", "STARTUP_SENTINEL"):
        assert expected in result.stdout, result.stdout + result.stderr
