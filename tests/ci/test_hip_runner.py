# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HIP test orchestration must work without importing a GPU runtime in CPU CI."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_flagsparse_pytest as runner
from tools import run_backend_tests as backend_runner
from tools.ci import check_gpu_environment as checker


@pytest.fixture
def hip_env(monkeypatch):
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                 "FLAGSPARSE_SLURM_CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FLAGSPARSE_BACKEND", "rocm")


@pytest.mark.parametrize("selector", ["rocm", "hip", "dcu"])
def test_backend_aliases(selector):
    assert backend_runner.resolve_backend(selector) == "rocm"


def test_auto_respects_backend_override(hip_env):
    assert backend_runner.resolve_backend("auto") == "rocm"


def test_runtime_auto_recognizes_hip_cuda_namespace(monkeypatch):
    monkeypatch.delenv("FLAGSPARSE_BACKEND", raising=False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(hip="6.2")))
    assert runner._runner_is_hip()
    assert runner._subprocess_device_id(3) == 0
    monkeypatch.setenv("FLAGSPARSE_BACKEND", "cuda")
    assert not runner._runner_is_hip()


@pytest.mark.parametrize("mask_name", ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"])
def test_child_selects_parent_visible_ordinal(hip_env, monkeypatch, mask_name):
    monkeypatch.setenv(mask_name, "3,5")
    env = runner._base_env(backend_runner.ROOT, 1)
    assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "5"
    assert runner._subprocess_device_id(1) == 0
    with pytest.raises(ValueError, match="outside"):
        runner._base_env(backend_runner.ROOT, 2)


def test_outer_rocr_allocation_preserved(hip_env, monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-first,GPU-second")
    env = runner._base_env(backend_runner.ROOT, 1)
    assert env["ROCR_VISIBLE_DEVICES"] == "GPU-first,GPU-second"
    assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "1"
    with pytest.raises(ValueError, match="outside"):
        runner._base_env(backend_runner.ROOT, 2)


def test_hip_mask_takes_precedence(hip_env, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,6")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert runner._base_env(backend_runner.ROOT, 0)["HIP_VISIBLE_DEVICES"] == "4"


@pytest.mark.parametrize("value", ["", "-1"])
def test_hidden_devices_are_not_reenabled(hip_env, monkeypatch, value):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", value)
    with pytest.raises(ValueError, match="outside"):
        runner._base_env(backend_runner.ROOT, 0)


def _requirements(**kwargs):
    return argparse.Namespace(**dict(dict(require_cuda=False, require_hip=False,
                                        require_gpu=False, require_triton=False,
                                        min_device_count=1), **kwargs))


def test_preflight_distinguishes_cuda_and_hip():
    metadata = dict(backend="rocm", cuda_available=True, cuda_device_count=1,
                    triton={"target": {"backend": "hip", "warp_size": 64}})
    assert not checker.validation_errors(metadata, _requirements(require_hip=True, require_triton=True))
    assert checker.validation_errors(metadata, _requirements(require_cuda=True))
    metadata["triton"]["target"]["backend"] = "cuda"
    assert checker.validation_errors(metadata, _requirements(require_hip=True, require_triton=True))


def test_preflight_missing_runtime_cannot_pass():
    assert checker.validation_errors({}, _requirements(require_hip=True, require_triton=True))


def test_explicit_dry_run_needs_no_runtime(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_backend_tests", "--backend", "dcu", "--dry-run",
                                    "--ops", "spmv_csr,spmm_csr", "--phase", "both"])
    monkeypatch.setattr(backend_runner.subprocess, "run", lambda *a, **k: pytest.fail("dry run launched a process"))
    assert backend_runner.main() == 0
    output = capsys.readouterr().out
    payload = json.loads(output[output.index("{"):])
    assert payload["FLAGSPARSE_BACKEND"] == "rocm"
    assert "spmv_csr,spmm_csr" in payload["command"]


def test_failed_preflight_never_runs_tests(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["run_backend_tests", "--backend", "hip"])
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(backend_runner.subprocess, "run", run)
    assert backend_runner.main() == 1
    assert len(calls) == 1 and "--require-hip" in calls[0]


def test_successful_preflight_runs_selected_suite(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["run_backend_tests", "--backend", "hip"])
    def run(command, **kwargs):
        calls.append((command, kwargs["env"]["FLAGSPARSE_BACKEND"]))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(backend_runner.subprocess, "run", run)
    assert backend_runner.main() == 0
    assert len(calls) == 2 and all(backend == "rocm" for _, backend in calls)


def test_preflight_checks_each_worker_mask(hip_env, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3,5")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-a,GPU-b,GPU-c,GPU-d,GPU-e,GPU-f")
    monkeypatch.setattr(sys, "argv", ["run_backend_tests", "--backend", "hip", "--gpus", "0,1"])
    masks = []
    def run(command, **kwargs):
        masks.append(kwargs["env"]["HIP_VISIBLE_DEVICES"])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(backend_runner.subprocess, "run", run)
    assert backend_runner.main() == 0
    assert masks == ["3", "5", "3,5"]


def test_invalid_unmasked_gpu_cannot_proceed_as_all_skipped(hip_env, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_backend_tests", "--backend", "hip", "--gpus", "999"])
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["env"]["HIP_VISIBLE_DEVICES"] == "999"
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(backend_runner.subprocess, "run", run)
    assert backend_runner.main() == 1
    assert len(calls) == 1 and "--require-hip" in calls[0]


@pytest.mark.parametrize("op", ["spmv_csr", "spmv_coo", "spmv_csc", "spmm_csr", "spmm_coo", "spmm_csc"])
def test_hip_benchmark_routes_include_metrics(hip_env, monkeypatch, tmp_path, op):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return 0, "", "", 0.01, False
    monkeypatch.setattr(runner, "run_subprocess", run)
    runner.run_performance(project_root=backend_runner.ROOT, op=op, gpu_id=0,
                           template=runner.OP_TEST_CONFIGS[op].performance_cmd,
                           op_dir=tmp_path, benchmark_input=None, warmup=1, iters=2,
                           extra_args=[], timeout=30)
    assert len(calls) == 1 and "--perf-metrics" in calls[0]
    if op == "spmm_csr":
        assert Path(calls[0][1]).name == "test_spmm_csr.py"
        assert calls[0][calls[0].index("--alg") + 1] == "auto"


def test_model_metrics_survive_result_conversion():
    record = runner._performance_metric_record(dict(gpu_logical_gbs="123.5", gpu_useful_gflops="20",
                                                    arithmetic_intensity="0.5", metrics_traffic_kind="logical_not_hbm"))
    assert record["metrics"]["gpu_logical_gbs"] == 123.5
    assert record["metrics"]["arithmetic_intensity"] == 0.5
    assert record["metadata"]["metrics_traffic_kind"] == "logical_not_hbm"


def test_cuda_benchmark_default_is_preserved(monkeypatch, tmp_path):
    monkeypatch.setenv("FLAGSPARSE_BACKEND", "cuda")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return 0, "", "", 0.01, False
    monkeypatch.setattr(runner, "run_subprocess", run)
    runner.run_performance(project_root=backend_runner.ROOT, op="spmm_csr", gpu_id=0,
                           template=runner.OP_TEST_CONFIGS["spmm_csr"].performance_cmd,
                           op_dir=tmp_path, benchmark_input=None, warmup=1, iters=2,
                           extra_args=[], timeout=30)
    assert Path(calls[0][1]).name == "test_spmm.py"
    assert "--perf-metrics" not in calls[0]

