"""Exercise the actual module entry point with tensor runtimes forbidden."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def cpu_only_cli(tmp_path):
    guard = tmp_path / "import_guard"
    guard.mkdir()
    marker = guard / "active.txt"
    (guard / "sitecustomize.py").write_text(
        "import importlib.abc, os, pathlib, sys\n"
        "class NoTensorRuntime(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in {'torch', 'triton', 'flagsparse', 'cupy'}:\n"
        "            raise RuntimeError('CPU command attempted forbidden import: ' + fullname)\n"
        "sys.meta_path.insert(0, NoTensorRuntime())\n"
        "pathlib.Path(os.environ['PAGERANK_IMPORT_GUARD_MARKER']).write_text('active')\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(guard), str(REPO_ROOT), env.get("PYTHONPATH", "")])
    env["PAGERANK_IMPORT_GUARD_MARKER"] = str(marker)
    env["PYTHONUTF8"] = "1"

    def run(*args):
        result = subprocess.run(
            [sys.executable, "-m", "applications.pagerank", *map(str, args)],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
            timeout=60, check=False,
        )
        assert marker.read_text() == "active", "the import guard was not installed"
        assert "forbidden import" not in result.stderr, result.stderr
        return result

    return run


@pytest.mark.parametrize("prefix", [[], ["run"]])
def test_module_help_does_not_require_torch(cpu_only_cli, prefix):
    result = cpu_only_cli(*prefix, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert "--output" in result.stdout if prefix else "reference" in result.stdout


def test_audit_subprocess_without_torch(tmp_path, cpu_only_cli):
    output = tmp_path / "audit"
    result = cpu_only_cli("audit", "--synthetic", "tiny4", "--output", output)
    assert result.returncode == 0, result.stderr
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    graph, = json.loads((output / "graphs.json").read_text(encoding="utf-8"))
    assert run["evidence"] == "CPU_CORE"
    assert run["gpu_validation"] == "NOT_RUN"
    assert graph["n"] == 4 and graph["nnz"] == 4
    assert graph["dangling_count"] == graph["isolated_count"] == 1
    assert not (output / "application.jsonl").exists()


def test_reference_subprocess_without_torch_matches_linear_solution(tmp_path, cpu_only_cli):
    output = tmp_path / "reference"
    result = cpu_only_cli(
        "reference", "--config", "applications/pagerank/configs/pr_cpu_smoke.json",
        "--output", output,
    )
    assert result.returncode == 0, result.stderr
    score_file, = output.glob("*.npy")
    scores = np.load(score_file, allow_pickle=False)
    record = json.loads(score_file.with_suffix(".json").read_text(encoding="utf-8"))
    p = np.array([[0., 0., 1., 0.], [.5, 0., 0., 0.], [.5, 1., 0., 0.], [0., 0., 0., 0.]])
    v = np.full(4, .25)
    stochastic = p + v[:, None] * np.array([0., 0., 0., 1.])[None, :]
    expected = np.linalg.solve(np.eye(4) - .85 * stochastic, .15 * v)
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)
    assert record["status"] == "PASS"
    assert record["trace"][-1]["max_rho_l1"] <= .15e-12
    assert record["input_hash"] and record["graph_hash"]


def test_audit_rejects_invalid_graph_with_nonzero_exit(tmp_path, cpu_only_cli):
    matrix = tmp_path / "negative.mtx"
    matrix.write_text("%%MatrixMarket matrix coordinate real general\n2 2 1\n1 2 -1\n", encoding="utf-8")
    result = cpu_only_cli("audit", "--matrix", matrix, "--output", tmp_path / "bad_audit")
    assert result.returncode != 0
    assert "negative" in result.stderr.lower() or "nonnegative" in result.stderr.lower()

