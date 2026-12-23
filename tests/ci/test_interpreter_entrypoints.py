"""Launch boundaries preserve venv entry points and requested compiler guards."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import venv

import pytest

import run_flagsparse_pytest as runner
from tools import run_backend_tests as backend_runner
from tools.ci import run_gpu_benchmark as benchmark_runner


ROOT = Path(__file__).resolve().parents[2]


def test_worker_compiler_probe_uses_original_python_and_each_device_mask(tmp_path, monkeypatch):
    executable = str(tmp_path / "venv" / "bin" / "python")
    calls = []
    monkeypatch.setattr(runner.sys, "executable", executable)
    monkeypatch.setattr(runner, "_base_env", lambda root, gpu: {"DEVICE": str(gpu)})

    def launch(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", launch)
    assert runner._compiler_preflight(ROOT, [1, 3], tmp_path, "3.6") == 0
    assert len(calls) == 2
    for (argv, kwargs), gpu in zip(calls, [1, 3]):
        assert argv[0] == executable
        assert argv[argv.index("--expected-python-prefix") + 1] == sys.prefix
        assert argv[argv.index("--expected-triton-version") + 1] == "3.6"
        assert "--require-flagtree" in argv
        assert kwargs["env"] == {"DEVICE": str(gpu)}


def test_worker_compiler_probe_stops_on_first_failure(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "_base_env", lambda root, gpu: {})

    def launch(argv, **kwargs):
        calls.append(argv)
        kwargs["stdout"].write("wrong compiler\n")
        return SimpleNamespace(returncode=19)

    monkeypatch.setattr(runner.subprocess, "run", launch)
    assert runner._compiler_preflight(ROOT, [0, 1], tmp_path) == 19
    assert len(calls) == 1
    assert "wrong compiler" in (tmp_path / "compiler_environment_0.log").read_text()


def test_shared_runner_gate_failure_never_reaches_test_setup(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["run_flagsparse_pytest", "--ops", "spmv_csr",
                                    "--gpus", "0,1", "--results-dir", str(tmp_path),
                                    "--require-flagtree", "--expected-triton-version", "3.6"])
    monkeypatch.setattr(runner, "warn_if_backend_fell_back", lambda: None)

    def probe(root, gpus, output, expected):
        calls.append((gpus, output, expected))
        return 23

    monkeypatch.setattr(runner, "_compiler_preflight", probe)
    monkeypatch.setattr(runner, "collect_env_info", lambda *a: pytest.fail("test setup after failed compiler gate"))
    assert runner.main() == 23
    assert calls == [([0, 1], tmp_path, "3.6")]


def test_shared_runner_listing_does_not_start_compiler_probe(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_flagsparse_pytest", "--ops", "spmv_csr", "--list-ops",
                                    "--require-flagtree", "--expected-triton-version", "3.6"])
    monkeypatch.setattr(runner, "warn_if_backend_fell_back", lambda: None)
    monkeypatch.setattr(runner, "_compiler_preflight", lambda *a: pytest.fail("listing launched preflight"))
    assert runner.main() == 0


def test_worker_preflight_actual_child_preserves_virtual_environment(tmp_path, monkeypatch):
    environment = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    root = tmp_path / "repo"
    tool = root / "tools/ci/check_gpu_environment.py"
    tool.parent.mkdir(parents=True)
    # A stdlib-only process boundary fixture, not a simulated GPU acceptance.
    tool.write_text(
        "import json,pathlib,sys\n"
        "p=pathlib.Path(sys.argv[sys.argv.index('--metadata')+1])\n"
        "p.write_text(json.dumps(dict(executable=sys.executable,prefix=sys.prefix)))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(runner.sys, "executable", str(python))
    monkeypatch.setattr(runner, "_base_env", lambda root, gpu: os.environ.copy())
    assert runner._compiler_preflight(root, [0], tmp_path) == 0
    metadata = json.loads((tmp_path / "compiler_environment_0.json").read_text())
    assert Path(metadata["prefix"]) == environment
    assert Path(metadata["executable"]) == python


def test_backend_runner_forwards_compiler_requirements_and_prefix(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["run_backend_tests", "--backend", "cuda",
                                    "--require-flagtree", "--expected-triton-version", "3.6"])
    monkeypatch.setattr(runner, "_base_env", lambda *a, **kw: kw["source_env"])

    def launch(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(backend_runner.subprocess, "run", launch)
    assert backend_runner.main() == 0
    assert len(calls) == 2
    assert all(argv[0] == sys.executable for argv in calls)
    assert "--require-flagtree" in calls[0]
    assert calls[0][calls[0].index("--expected-triton-version") + 1] == "3.6"
    assert calls[0][calls[0].index("--expected-python-prefix") + 1] == sys.prefix


def test_backend_dry_run_with_compiler_requirements_launches_nothing(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_backend_tests", "--backend", "cuda", "--dry-run",
                                    "--require-flagtree", "--expected-triton-version", "3.6"])
    monkeypatch.setattr(backend_runner.subprocess, "run", lambda *a, **kw: pytest.fail("launched process"))
    assert backend_runner.main() == 0


def test_synthetic_benchmark_gate_failure_prevents_cases(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["run_gpu_benchmark", "--results-dir", str(tmp_path),
                                    "--require-flagtree", "--expected-triton-version", "3.6"])
    monkeypatch.setattr(benchmark_runner, "_gpu_metadata", lambda: {})

    def launch(name, argv, log):
        calls.append((name, argv))
        return 17

    monkeypatch.setattr(benchmark_runner, "_run_command", launch)
    assert benchmark_runner.main() == 17
    assert len(calls) == 1 and calls[0][0] == "compiler_preflight"
    assert "--require-flagtree" in calls[0][1]
    assert calls[0][1][calls[0][1].index("--expected-triton-version") + 1] == "3.6"


def test_synthetic_child_uses_original_executable(tmp_path, monkeypatch):
    executable = str(tmp_path / "vpy" / "bin" / "python")
    calls = []
    monkeypatch.setattr(benchmark_runner.sys, "executable", executable)

    def launch(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout=[], wait=lambda: 0)

    monkeypatch.setattr(benchmark_runner.subprocess, "Popen", launch)
    assert benchmark_runner._run_command("case", ["case.py"], tmp_path / "case.log") == 0
    assert calls == [[executable, "case.py"]]


def test_shell_and_make_test_entries_keep_selected_interpreter():
    make = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "\n\tpytest " not in make
    assert "$(PYTHON) -m pytest tests/ci -q" in make
    cuda = (ROOT / "tools/run_cuda_tests.sbatch").read_text(encoding="utf-8")
    assert '"$python_command" "$entry" "$@"' in cuda
    assert '--require-cuda --require-flagtree' in cuda
    assert 'venv=${FLAGSPARSE_VENV:-${VIRTUAL_ENV:-/data/home/scwb320/run/gcx/vpy}}' in cuda
    assert '[[ -n "$venv" ]] || die "--venv must name a virtual environment"' in cuda
    hip = (ROOT / "tools/run_hip_tests.sbatch").read_text(encoding="utf-8")
    assert '--require-hcu --require-flagtree' in hip
    musa = (ROOT / "tools/diagnose_musa.sh").read_text(encoding="utf-8")
    assert '1800 "$python_bin"' in musa and '2400 "$python_bin"' in musa
    assert "python3 tools/" not in musa


@pytest.fixture
def cuda_wrapper_shell(tmp_path):
    bash = os.environ.get("FLAGSPARSE_TEST_BASH")
    if not bash and os.name != "nt":
        bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable; Windows may set FLAGSPARSE_TEST_BASH to Git Bash")
    helpers = tmp_path / "helpers"
    helpers.mkdir()
    # Log argv without flattening argument boundaries, then parse the container heredoc.
    for name, body in (("module", '[[ "$*" == "load apptainer/1.2.4" ]]'),
                       ("apptainer", 'printf "ARG=%s\\n" "$@"\nbash -n')):
        path = helpers / name
        path.write_text("#!/usr/bin/env bash\n" + body + "\n", encoding="utf-8", newline="\n")
        path.chmod(0o755)
    env = os.environ.copy()
    for name in ("FLAGSPARSE_VENV", "VIRTUAL_ENV", "FLAGSPARSE_REPO", "FLAGSPARSE_IMAGE",
                 "FLAGSPARSE_RUN_ROOT", "MATRIX_DIR", "FLAGSPARSE_LLVM_ENV", "CLANG", "CUDA_VISIBLE_DEVICES",
                 "SLURM_JOB_ID", "FLAGSPARSE_SPMV_CSR_MTX_DIR", "BASH_ENV", "BASH_FUNC_module%%"):
        env.pop(name, None)
    env["PATH"] = os.pathsep.join((str(helpers), str(Path(bash).parent), env["PATH"]))
    return bash, env


@pytest.mark.parametrize("selection", [
    "default", "empty_env", "active", "override", "explicit",
    "invalid_override", "invalid_explicit", "empty_explicit",
])
def test_cuda_wrapper_selects_default_current_or_explicit_venv(tmp_path, selection, cuda_wrapper_shell):
    bash, env = cuda_wrapper_shell
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "run_flagsparse_pytest.py").write_text("", encoding="utf-8")
    image = tmp_path / "test.sif"
    image.touch()
    environments = {name: tmp_path / name for name in ("default", "active", "override", "explicit")}
    for path in environments.values():
        (path / "bin").mkdir(parents=True)
        (path / "bin/activate").write_text("", encoding="utf-8")
    # Exercise the real selection/validation flow without requiring the cluster's
    # shared directory on CI hosts. Only the built-in pathname is substituted.
    script = tmp_path / "run_cuda_tests.sbatch"
    source = (ROOT / "tools/run_cuda_tests.sbatch").read_text(encoding="utf-8")
    source = source.replace("/data/home/scwb320/run/gcx/vpy", environments["default"].as_posix())
    script.write_text(source, encoding="utf-8", newline="\n")
    args = []
    if selection not in ("default", "empty_env"):
        env["VIRTUAL_ENV"] = str(environments["active"])
    if selection == "empty_env":
        env["FLAGSPARSE_VENV"] = env["VIRTUAL_ENV"] = ""
        env["FLAGSPARSE_RUN_ROOT"] = ""
    if selection in ("override", "explicit", "invalid_explicit", "empty_explicit"):
        env["FLAGSPARSE_VENV"] = str(environments["override"])
    if selection == "explicit":
        args += ["--venv", environments["explicit"].as_posix()]
    if selection == "invalid_override":
        env["FLAGSPARSE_VENV"] = (tmp_path / "missing").as_posix()
    if selection == "invalid_explicit":
        args += ["--venv", (tmp_path / "missing").as_posix()]
    if selection == "empty_explicit":
        args += ["--venv", ""]
    process = subprocess.run([bash, script.as_posix(),
                              "--repo", repo.as_posix(), "--image", image.as_posix(), *args],
                             env=env, capture_output=True, text=True, check=False, timeout=30)
    if selection in ("invalid_override", "invalid_explicit", "empty_explicit"):
        expected_error = "--venv must name a virtual environment" if selection == "empty_explicit" else "Venv not found:"
        assert process.returncode == 2 and expected_error in process.stderr
        assert not (repo / "slurm_results").exists()
    else:
        assert process.returncode == 0, process.stderr
        selected = "default" if selection == "empty_env" else selection
        # Match Bash's physical spelling (including Git Bash /c/... paths).
        selected_dir = subprocess.run(
            [bash, "-c", 'cd -- "$1" && pwd -P', "bash", environments[selected].as_posix()],
            env=env, capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()
        assert f"Venv={selected_dir}" in process.stdout
        assert "ARG=/data:/data" in process.stdout.splitlines()


@pytest.mark.parametrize("external", [False, True])
def test_cuda_wrapper_maps_migrated_storage(tmp_path, cuda_wrapper_shell, external):
    bash, env = cuda_wrapper_shell
    base = subprocess.run([bash, "-c", "pwd -P"], cwd=tmp_path, env=env, capture_output=True,
                          text=True, check=True, timeout=30).stdout.strip()
    root = f"{base}/run tree"
    repo = f"{base}/repo" if external else f"{root}/repo"
    matrix = f"{base}/other" if external else f"{root}/matrix"
    for file in ("run tree/images/flagtree.sif", "run tree/gcx/vpy/bin/activate",
                 "repo/run_flagsparse_pytest.py" if external else "run tree/repo/run_flagsparse_pytest.py"):
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).touch()
    (tmp_path / ("other" if external else "run tree/matrix")).mkdir()
    env.update(FLAGSPARSE_RUN_ROOT=root, VIRTUAL_ENV="/stale/venv", SLURM_JOB_ID="123",
               CUDA_VISIBLE_DEVICES="GPU-abc", CLANG="/container/clang")
    if external:
        env.update(MATRIX_DIR=matrix, FLAGSPARSE_SPMV_CSR_MTX_DIR=matrix)
    proc = subprocess.run([bash, (ROOT / "tools/run_cuda_tests.sbatch").as_posix(), "--repo", repo,
                           "--", "--benchmark-input", matrix, "--pytest-args", "-k 'a or b'"],
                          env=env, capture_output=True, text=True, check=False, timeout=30)
    assert proc.returncode == 0, proc.stderr
    args = [line[4:] for line in proc.stdout.splitlines() if line.startswith("ARG=")]
    assert args[:3] == ["exec", "--nv", "--cleanenv"]
    assert args[args.index("--pwd") + 1] == repo
    binds = [args[i + 1] for i, arg in enumerate(args) if arg == "--bind"]
    expected = [f"{root}:{root}", f"{root}:/data/home/scwb320/run", f"{root}:/data/run01/scwb320"]
    if external:
        expected.extend([f"{repo}:{repo}", f"{matrix}:{matrix}"])
    assert sorted(binds) == sorted(expected)
    forwarded = [args[i + 1] for i, arg in enumerate(args) if arg == "--env"]
    assert {f"MATRIX_DIR={matrix}", f"FLAGSPARSE_RUN_ROOT={root}", "CUDA_VISIBLE_DEVICES=GPU-abc",
            "CLANG=/container/clang", f"FLAGSPARSE_LLVM_ENV={root}/soft/llvm/env.sh"} <= set(forwarded)
    if external:
        assert f"FLAGSPARSE_SPMV_CSR_MTX_DIR={matrix}" in forwarded
    assert f"{root}/images/flagtree.sif" in args and f"{root}/gcx/vpy" in args
    assert args[-6:] == ["--benchmark-input", matrix, "--pytest-args", "-k 'a or b'",
                         "--results-dir", f"{repo}/slurm_results/123/results"]


def test_cuda_csr_clean_container_environment(tmp_path, cuda_wrapper_shell):
    bash, env = cuda_wrapper_shell
    base = subprocess.run([bash, "-c", "pwd -P"], cwd=tmp_path, env=env, capture_output=True,
                          text=True, check=True).stdout.strip()
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    for script in ("run_cuda_tests.sbatch", "run_cuda_csr_non.sh"):
        shutil.copy(ROOT / "tools" / script, repo / "tools")
    for name in ("images/flagtree.sif", "matrix/a.mtx", "lib/libcuda.so",
                 "repo/run_flagsparse_pytest.py", "repo/tools/run_cuda_spmv_csr_raw.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()

    def script(name, body):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8", newline="\n")
        path.chmod(0o755)

    script("helpers/apptainer", """
unset FLAGSPARSE_CUDA_CSR_REPO FLAGSPARSE_RUN_ROOT FLAGSPARSE_VENV CLANG MATRIX_DIR
while [[ $1 != /bin/bash ]]; do
    if [[ $1 == --env ]]; then export "$2"; shift; fi
    shift
done
exec "$@"
""")
    script("soft/llvm/env.sh", "export CLANG=stale LLVM_LOADED=1\n")
    script("soft/llvm/bin/clang-20", '[[ $1 == --version ]]\n')
    script("gcx/vpy/bin/activate", """
[[ $LLVM_LOADED == 1 ]]
export VIRTUAL_ENV="$FLAGSPARSE_VENV" PATH="$FLAGSPARSE_VENV/bin:$PATH"
""")
    script("gcx/vpy/bin/python", """
set -eu
r=$FLAGSPARSE_RUN_ROOT
[[ $PWD == "$r/repo" && $FLAGSPARSE_CUDA_CSR_REPO == "$PWD" ]]
[[ $PYTHONPATH == "$PWD/src:$PWD"* && $PATH == *:/usr/local/cuda/bin:/usr/local/bin ]]
[[ $CLANG == "$r/soft/llvm/bin/clang-20" && $TRITON_LIBCUDA_PATH == "$r/lib" ]]
[[ $TMPDIR == /tmp && $PIP_NO_CACHE_DIR == 1 && $XDG_CACHE_HOME == "$r/zyq/.cache" ]]
[[ $CUDA_CACHE_PATH == "$XDG_CACHE_HOME/cuda" && $CUPY_CACHE_DIR == "$XDG_CACHE_HOME/cupy" ]]
[[ $TRITON_HOME == "$r/zyq/.triton" && $TRITON_CACHE_DIR == "$PWD/slurm_results/123/triton_cache" ]]
echo "verified $1"
""")
    env.pop("FLAGSPARSE_CUDA_SESSION_REPO", None)
    env.update(FLAGSPARSE_RUN_ROOT=base, FLAGSPARSE_LIBCUDA=f"{base}/lib", SLURM_JOB_ID="123")
    proc = subprocess.run([bash, "tools/run_cuda_csr_non.sh", "mixed"], cwd=repo, env=env,
                          capture_output=True, text=True, timeout=40)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "verified tools/ci/check_gpu_environment.py" in proc.stdout
    assert "verified tools/run_cuda_spmv_csr_raw.py" in proc.stdout


def test_cuda_csr_rejects_installed_package(monkeypatch, tmp_path):
    from tools.ci import check_gpu_environment as checker

    monkeypatch.setenv("FLAGSPARSE_CUDA_CSR_REPO", str(ROOT))
    monkeypatch.setitem(sys.modules, "flagsparse", SimpleNamespace(__file__=str(tmp_path / "old.py")))
    with pytest.raises(RuntimeError, match="Unexpected FlagSparse import"):
        checker.cuda_csr_sources()
