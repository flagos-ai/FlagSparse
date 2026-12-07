"""Environment import success must not conceal a broken compiler/driver path."""

import argparse
import json
import sys

import pytest

from tools.ci import check_gpu_environment as checker


def requirements(**overrides):
    values = dict(require_cuda=False, require_hip=False, require_hcu=False,
                  require_gpu=True, require_triton=True, require_hcu_tle=False,
                  require_hcu_raw=False, min_device_count=1, metadata=None)
    values.update(overrides)
    return argparse.Namespace(**values)


def environment(backend="cuda"):
    return dict(backend=backend, cuda_available=True, cuda_device_count=1,
                triton={"target": {"backend": "hip" if backend == "rocm" else "cuda"}})


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_import_and_matching_target_alone_cannot_pass(backend):
    errors = checker.validation_errors(environment(backend), requirements())
    assert len(errors) == 1 and "execution probe missing" in errors[0]


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_native_execution_success_allows_preflight(monkeypatch, backend):
    metadata = environment(backend)
    result = dict(status="PASS", device="cuda:0", jit_launch_verified=True)
    calls = []
    monkeypatch.setattr(checker, "_run_triton_smoke", lambda: calls.append(True) or result)
    metadata["triton_smoke"] = checker._triton_smoke_metadata(metadata, required=True)
    assert calls == [True]
    assert not checker.validation_errors(metadata, requirements())


@pytest.mark.parametrize("message", ["libcuda.so cannot found", "CompilationError: missing builder",
                                    "Native Triton smoke kernel produced incorrect or nonfinite values"])
def test_execution_failures_are_recorded_and_block_preflight(monkeypatch, message):
    def fail():
        raise RuntimeError(message)

    monkeypatch.setattr(checker, "_run_triton_smoke", fail)
    metadata = environment()
    metadata["triton_smoke"] = checker._triton_smoke_metadata(metadata, required=True)
    result = metadata["triton_smoke"]
    assert result["status"] == "FAILED"
    assert message in result["error"] and message in result["traceback"]
    assert any(message in error for error in checker.validation_errors(metadata, requirements()))


@pytest.mark.parametrize("metadata, required", [({}, True), (environment(), False),
                                               ({"cuda_available": True, "triton": {"error": "broken"}}, True)])
def test_unavailable_or_optional_runtime_is_not_launched(monkeypatch, metadata, required):
    monkeypatch.setattr(checker, "_run_triton_smoke", lambda: pytest.fail("unexpected kernel launch"))
    assert checker._triton_smoke_metadata(metadata, required=required)["status"] == "NOT_RUN"


def test_cli_writes_failed_execution_and_actual_interpreter(monkeypatch, tmp_path, capsys):
    path = tmp_path / "environment.json"
    args = requirements(metadata=path)
    metadata = environment()
    monkeypatch.setattr(checker, "_parse_args", lambda: args)
    monkeypatch.setattr(checker, "_torch_cuda_metadata", lambda: {k: v for k, v in metadata.items() if k != "triton"})
    monkeypatch.setattr(checker, "_triton_metadata", lambda available: metadata["triton"])
    monkeypatch.setattr(checker, "_nvidia_smi", lambda: {"available": True})
    monkeypatch.setattr(checker, "_run_triton_smoke", lambda: (_ for _ in ()).throw(RuntimeError("driver missing")))
    assert checker.main() == 1
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["executable"] == sys.executable
    assert record["prefix"] == sys.prefix and record["base_prefix"] == sys.base_prefix
    assert record["triton_smoke"]["status"] == "FAILED"
    assert record["validation_errors"]
    assert "driver missing" in capsys.readouterr().err


def test_flagtree_identity_failure_blocks_jit_before_launch(monkeypatch, tmp_path):
    path = tmp_path / "wrong_compiler.json"
    args = requirements(metadata=path, require_flagtree=True, expected_triton_version="3.6")
    metadata = environment()
    monkeypatch.setattr(checker, "_parse_args", lambda: args)
    monkeypatch.setattr(checker, "_torch_cuda_metadata", lambda: {k: v for k, v in metadata.items() if k != "triton"})
    monkeypatch.setattr(checker, "_triton_metadata", lambda available: metadata["triton"])
    monkeypatch.setattr(checker, "_nvidia_smi", lambda: {"available": True})
    monkeypatch.setattr(checker, "collect_flagtree_identity", lambda: {
        "status": "FAILED", "errors": ["Loaded Triton is outside the current Python prefix"],
        "triton": {"version": "3.3.0"}, "ownership": {"verified": False}})
    monkeypatch.setattr(checker, "_run_triton_smoke", lambda: pytest.fail("must reject wrong compiler before JIT"))
    assert checker.main() == 1
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["triton_smoke"]["status"] == "NOT_RUN"
    assert any("3.6" in message and "3.3.0" in message for message in record["validation_errors"])


def test_expected_parent_prefix_is_not_resolved_to_the_system_interpreter(tmp_path):
    metadata = {**environment(), "prefix": str(tmp_path / "system"), "triton_smoke": {"status": "PASS"}}
    args = requirements(expected_python_prefix=str(tmp_path / "vpy"))
    assert any("prefix changed" in e for e in checker.validation_errors(metadata, args))
