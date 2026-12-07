"""Standalone delivery entry point works without cwd or installation assumptions."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv


REPO_ROOT = Path(__file__).resolve().parents[4]
LAUNCHER = REPO_ROOT / "tools" / "run_pagerank_experiments.py"


def test_launched_plan_children_stay_in_actual_virtual_environment(tmp_path):
    root = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(root)
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    output = tmp_path / "plan"
    result = subprocess.run([str(python), str(LAUNCHER), "--stage", "gpu-smoke",
                             "--output", str(output), "--dry-run", "--no-archive"],
                            cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    plan = json.loads((output / "commands.json").read_text(encoding="utf-8"))
    interpreters = {c["argv"][0] for c in plan["commands"]}
    assert interpreters == {str(python)}
    child = subprocess.run([interpreters.pop(), "-c", "import sys; print(sys.prefix)"],
                           capture_output=True, text=True, check=True)
    assert Path(child.stdout.strip()) == root


def test_launcher_help_from_unrelated_cwd_overrides_shadow_package(tmp_path):
    shadow = tmp_path / "applications"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("raise RuntimeError('wrong applications package')", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    result = subprocess.run([sys.executable, str(LAUNCHER), "--help"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "--adaptive-candidates" in result.stdout and "--skip-adaptive" in result.stdout


def test_launcher_dry_run_preserves_callers_relative_paths(tmp_path):
    (tmp_path / "flagsparse.py").write_text("raise RuntimeError('wrong flagsparse module')", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    result = subprocess.run([sys.executable, str(LAUNCHER), "--stage", "pr", "--matrix", "graph.mtx",
                             "--output", "bundle", "--dry-run", "--no-archive"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    plan = json.loads((tmp_path / "bundle/commands.json").read_text(encoding="utf-8"))
    selection = plan["sources"][0]["selection"]
    assert selection[selection.index("--matrix") + 1] == str(tmp_path / "graph.mtx")
    assert all(Path(c["cwd"]) == REPO_ROOT for c in plan["commands"])
    inventory = json.loads((tmp_path / "bundle/environment.json").read_text(encoding="utf-8"))
    origin = inventory["packages"]["flagsparse"]["origin"]
    assert Path(origin).is_relative_to(REPO_ROOT / "src"), origin


def test_launcher_reports_missing_sources_in_partial_deployment(tmp_path):
    tools = tmp_path / "partial" / "tools"
    tools.mkdir(parents=True)
    copied = tools / LAUNCHER.name
    shutil.copyfile(LAUNCHER, copied)
    result = subprocess.run([sys.executable, str(copied), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert "incomplete PageRank source deployment" in result.stderr
    assert str(tools.parent / "applications/pagerank/collect_experiments.py") in result.stderr
    assert "entire applications/pagerank directory" in result.stderr
    assert "Traceback" not in result.stderr
