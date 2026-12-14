# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HIP benchmark policy and byte models, runnable without torch or a GPU."""

import argparse
import ast
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


def load_functions(relative, names, **namespace):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("dtype, status", [("float64", "PASS"), ("float32", "FAIL")])
def test_hcu_spmv_native_vendor_preserves_precision_and_gates_timing(tmp_path, monkeypatch, dtype, status):
    from types import SimpleNamespace

    def isolated(payload, *, log_prefix, timeout):
        assert payload["backend"] == "rocm" and payload["fmt"] == "csr" and not payload["matrix"]
        assert payload["compute_dtype"] == payload["output_dtype"] == dtype
        assert payload["arrays"] == ("values", "cols", "ptr") and payload["rhs"] == "x"
        assert timeout == 30 and log_prefix.name == "case_000001"
        return dict(vendor_status=status, vendor_ms=1.5, compute_dtype="vendor_only")

    def tensor(name):
        return SimpleNamespace(dtype=dtype, device=SimpleNamespace(index=0),
                               detach=lambda: SimpleNamespace(cpu=lambda: name))

    monkeypatch.setitem(sys.modules, "tests.cusparse_generic_baseline", SimpleNamespace(benchmark_isolated=isolated))
    run = load_functions("tests/test_spmv_csr.py", ["_hcu_native_vendor"], Path=Path)["_hcu_native_vendor"]
    args = SimpleNamespace(csv_csr=str(tmp_path / "bench.csv"), vendor_timeout=30, iters=10, warmup=2)
    result = run(tensor("values"), tensor("cols"), tensor("ptr"), tensor("x"), (4, 3), "non",
                 SimpleNamespace(shape=(4,)), 1e-6, 1e-6, args, 1)
    assert "compute_dtype" not in result and result["vendor_status"] == status
    assert result["vendor_ms"] == (1.5 if status == "PASS" else None)


def test_hcu_profile_benchmark_only_keeps_nonraw_and_regular_vendor(tmp_path, monkeypatch):
    from tools import run_hcu_profile_checks as runner

    monkeypatch.chdir(tmp_path)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/run_hip_tests.sbatch").touch()
    (tmp_path / "sample.mtx").touch()
    monkeypatch.setattr(sys, "argv", ["runner", "--ops", "spmv", "--benchmark-only", "--skip-mixed-vendor",
                                     "--matrix", "sample.mtx", "--regular", "2", "--mixed", "5"])
    calls = []

    def invoke(folder, gpu, name, entry, options):
        assert entry == "tests/test_spmv_csr.py"
        assert "--exclude-raw" in options and options[options.index("--profile") + 1] == "hipprof"
        assert ("--no-vendor" in options) == (gpu == 5)
        calls.append((gpu, options[options.index("--alg") + 1]))
        count = 4 if gpu == 5 else 2
        vendor = "SKIP" if gpu == 5 else "PASS"
        options[options.index("--csv") + 1].write_text(
            "status,gpu_logical_gbs,vendor_status\n" + f"PASS,10,{vendor}\n" * count)
        for i in range(count):
            case = folder / (name + "_profiles") / str(i)
            case.mkdir(parents=True)
            (case / "summary.json").write_text(
                '{"tools":{"hipprof_trace":{"status":"PROFILE_OK"},"hipprof_pmc":{"status":"PROFILE_OK"}}}')

    monkeypatch.setattr(runner, "invoke", invoke)
    assert runner.main() == 0
    assert sorted(calls) == sorted((gpu, alg) for gpu in (2, 5) for alg in runner.ALGORITHMS["spmv"])


def test_hipprof_replays_real_benchmark_worker_in_separate_passes(tmp_path):
    import shlex
    functions = load_functions("tests/benchmark_utils.py", [
        "_profiler_command", "add_profiler_arguments", "validate_profiler_arguments", "_profile_csv_path"],
        sys=sys, _profile_python_launch_state=lambda: ("bootstrap", {}))
    parser = argparse.ArgumentParser()
    functions["add_profiler_arguments"](parser)
    args = parser.parse_args(["--profile", "hipprof"])
    args.alg, args.csv = "csr_owner_selective_tle_atomic", str(tmp_path / "results.csv")
    for op in ("spmv_csr", "spmm_csr"):
        functions["validate_profiler_arguments"](op, args, parser)
    for phase, options in (("trace", ["--hip-trace", "--output-type", "0"]), ("pmc", ["--pmc", "--pmc-type", "3"])):
        directory = tmp_path / phase
        payload = tmp_path / "run with spaces & quotes'" / "input.pt"
        cmd = functions["_profiler_command"]("hipprof_" + phase, "hipprof", payload, directory)
        assert cmd[1:4] == options
        assert cmd[cmd.index("-d") + 1] == str(directory)
        # Reproduce DTK joining argv before invoking the shell.
        worker = shlex.split(" ".join(cmd[cmd.index("-o") + 2:]))
        assert worker == [sys.executable, "-m", "tests.benchmark_utils", "--_profile-worker", str(payload)]


def test_hipprof_requires_completed_replay_and_matching_target_metrics(tmp_path):
    import json
    from tests.hipprof_utils import inspect_capture
    folder = tmp_path / "reports"
    folder.mkdir()
    worker = tmp_path / "worker.json"
    trace = folder / "result.json"
    pmc = folder / "result.csv"
    def status(phase, code=0, timed_out=False):
        return inspect_capture("hipprof_" + phase, folder, worker, code, timed_out)["status"]
    assert status("trace") == "PROFILE_ERROR"
    worker.write_text(json.dumps(dict(kernel_names=["alpha_selective_tle_kernel"])))
    trace.write_text(json.dumps({"traceEvents": [dict(name="hipLaunchKernel", ph="X", dur=3,
                                                       args=dict(kernel="alpha_selective_tle_kernel"))]}))
    assert status("trace") == "PROFILE_ERROR"
    kernel_csv = folder / "result.csv.kernel.csv"
    header = '"Name","Pars","Calls","TotalDurationNs","AverageNs","Percentage"\n'
    kernel_csv.write_text(header)
    assert status("trace") == "PROFILE_ERROR"
    kernel_csv.write_text(header + '"alpha_selective_tle_kernel","",3,7200,2400,100\n')
    assert status("trace") == "PROFILE_OK"
    kernel_csv.unlink()
    trace.write_text(json.dumps([dict(name="alpha_selective_tle_kernel", ph="X", dur=3)]))
    assert status("trace") == "PROFILE_OK"
    for contents in ("Kernel,SQ_WAVES\n", "Kernel,SQ_WAVES\nother,1\n",
                     "Kernel,Duration\nalpha_selective_tle_kernel,12\n",
                     "Kernel,SQ_WAVES\nalpha_selective_tle_kernel,nan\n"):
        pmc.write_text(contents)
        assert status("pmc") == "PROFILE_ERROR"
    pmc.write_text("Kernel,SQ_WAVES,TCC_HIT\nalpha_selective_tle_kernel,128,20\n")
    assert status("pmc") == "PROFILE_OK"
    assert status("pmc", code=1) == "PROFILE_ERROR"
    assert status("pmc", timed_out=True) == "PROFILE_TIMEOUT"


def test_hipprof_missing_vendor_baseline_still_replays_and_preserves_formal_row(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import json
    from tests import hipprof_utils
    monkeypatch.setattr(hipprof_utils, "find_hipprof", lambda: "hipprof")
    monkeypatch.setitem(sys.modules, "flagsparse.sparse_operations._hcu", SimpleNamespace(is_hcu_runtime=lambda: True))
    saved = {}
    def replay(command, log, timeout):
        target = Path(command[command.index("-d") + 1])
        Path(saved["diagnostics_path"]).write_text(json.dumps(dict(kernel_names=["shared_multipanel_kernel"])))
        if "--hip-trace" in command:
            (target / "result.json").write_text(json.dumps([dict(name="shared_multipanel_kernel", ph="X", dur=2)]))
        else:
            (target / "result.csv").write_text("Kernel,SQ_WAVES\nshared_multipanel_kernel,128\n")
        return 0, False
    scope = load_functions("tests/benchmark_utils.py", [
        "profile_benchmark_case", "_profile_csv_path", "_profiler_command", "_write_benchmark_state",
        "_profiler_summary_status"], Path=Path, sys=sys, _profile_process=replay,
        _profile_python_launch_state=lambda: ("bootstrap", {}), _profile_environment=lambda d: {},
        _profile_snapshot=lambda t: dict(spec={}, sha256="hash"),
        torch=SimpleNamespace(version=SimpleNamespace(hip="6.1"), save=lambda p, path: saved.update(p)))
    row = dict(status="PASS", alg="csr_shared_multipanel", backend="rocm", vendor_status="SKIP",
               vendor_ms=None, ms=0.25, compute_dtype="float32")
    args = SimpleNamespace(profile="hipprof", warmup=2, profile_iters=1, profile_timeout=20, csv=str(tmp_path / "run.csv"))
    original = row.copy()
    rhs = SimpleNamespace(device=SimpleNamespace(index=0, type="cuda"))
    result = scope["profile_benchmark_case"]("spmm_csr", args, row, (1, 2, 3), rhs, (4, 8), {})
    assert result["status"] == "PROFILE_OK" and row == original
    assert set(result["tools"]) == {"hipprof_trace", "hipprof_pmc"}
    assert saved["hipprof"] and saved["alg"] == row["alg"]
    assert result["formal_result"]["vendor_ms"] is None


@pytest.mark.parametrize("storage", ["float16", "bfloat16"])
@pytest.mark.parametrize("output", ["same", "float32"])
def test_hip_low_precision_candidates_require_native_probe(storage, output):
    reason = load_functions("tests/cusparse_generic_baseline.py", ["hipsparse_precision_reason"])["hipsparse_precision_reason"]
    # A candidate is deliberately not advertised as supported by every DCU SDK.
    assert reason(storage, storage, storage if output == "same" else output, "float32") is None


@pytest.mark.parametrize("types", [
    ("float16", "float16", "float16", "float16"),
    ("float16", "bfloat16", "float32", "float32"),
    ("float16", "float32", "float32", "float32"),
    ("float32", "float32", "float16", "float32"),
    ("bfloat16", "bfloat16", "float64", "float32"),
])
def test_unsupported_low_precision_is_not_replaced_by_promoted_baseline(types):
    reason = load_functions("tests/cusparse_generic_baseline.py", ["hipsparse_precision_reason"])["hipsparse_precision_reason"]
    assert "requested " + "/".join(types) in reason(*types)


@pytest.mark.parametrize("status,exception", [(4, NotImplementedError), (8, NotImplementedError),
    (10, NotImplementedError), (3, RuntimeError), (2, RuntimeError), (6, RuntimeError)])
def test_native_probe_retains_version_and_does_not_hide_invalid_or_execution_errors(status, exception):
    from types import SimpleNamespace

    path = ROOT / "tests/cusparse_generic_baseline.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    prepare = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_prepare_registered_generic")
    check = next(node for node in prepare.body if isinstance(node, ast.FunctionDef) and node.name == "check")
    tensor = SimpleNamespace(dtype="float16")
    namespace = dict(capability=dict(vendor_version=301000, vendor_backend="hipsparse"), hip=True,
                     prefix="hipsparse", fmt="csr", arrays=(tensor,), rhs=tensor, out=tensor, op_a="non", op_b="non")
    exec(compile(ast.Module(body=[check], type_ignores=[]), str(path), "exec"), namespace)
    with pytest.raises(exception) as caught:
        namespace["check"](status, "SpMM_bufferSize")
    assert caught.value.vendor_metadata == dict(vendor_version=301000, vendor_backend="hipsparse",
                                               vendor_status_code=status, vendor_probe_stage="SpMM_bufferSize")


@pytest.mark.parametrize("kind", ["spmv", "spmm"])
@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
def test_all_six_regular_clis_accept_metrics_and_explicit_disable(kind, fmt):
    names = ["add_profiler_arguments", "add_type_combo_arguments", "parse_vendor_options",
             "validate_profiler_arguments", "_profile_csv_path", "run_type_combo_benchmark"]
    scope = load_functions("tests/benchmark_utils.py", names, sys=sys)
    parser = argparse.ArgumentParser()
    scope["add_type_combo_arguments"](parser, spmm=kind == "spmm")
    args = parser.parse_args(["--perf-metrics"])
    assert scope["run_type_combo_benchmark"](kind + "_" + fmt, args, parser, argv=[]) is False
    if kind == "spmv" and fmt == "coo":
        assert args.alg == "auto"
    assert parser.parse_args(["--perf-metrics", "--no-perf-metrics"]).perf_metrics is False
    assert parser.parse_args(["--no-perf-metrics", "--perf-metrics"]).perf_metrics is True


def test_hip_rates_use_full_event_time_and_are_never_hbm_measurements():
    work = load_functions("tests/utils.py", ["sparse_work_metrics"])["sparse_work_metrics"]
    row = work(operator="spmm_csc", shape=(3, 5), nnz=7, dense_cols=9,
               a_dtype="bfloat16", rhs_dtype="bfloat16", output_dtype="float32",
               index_dtype="int64", indptr_dtype="int32", op="trans", ms=4.0, gpu_ms=2.0)
    assert row["logical_bytes"] == 7 * (2 + 8) + 6 * 4 + 7 * 9 * 2 + 5 * 9 * 4
    assert row["useful_flops"] == 126
    assert row["gpu_logical_gbs"] == row["logical_bytes"] / 2e6
    assert row["gpu_gnnz_s"] == 7 / 2e6
    assert row["metrics_gpu_time_basis"] == "full_native_run_gpu_event"
    assert "not_measured_hbm" in row["metrics_traffic_kind"]
    assert "atomics" in row["metrics_excludes"]


def test_unavailable_accounting_does_not_turn_accuracy_into_failure():
    metrics = load_functions("tests/benchmark_utils.py", ["regular_sparse_metrics"])["regular_sparse_metrics"]
    original = dict(status="PASS", ms=2.0, gpu_ms=1.0)
    parameters = dict(operator="spmm_csc", shape=(3, 5), nnz=7, dtype="complex64", index_dtype="int32")
    result = metrics(original, **parameters)
    assert result["metrics_model"] == "not_applicable"
    assert "useful_gflops" not in result
    assert original == dict(status="PASS", ms=2.0, gpu_ms=1.0)
    result = metrics(original, **dict(parameters, dtype="float16"), fallback_reason="FP16 promoted to FP32")
    assert result["metrics_reason"] == "FP16 promoted to FP32"
    assert "gpu_logical_gbs" not in result


def test_reference_bandwidth_requires_provenance_and_is_not_utilization():
    metrics = load_functions("tests/benchmark_utils.py", ["regular_sparse_metrics"])["regular_sparse_metrics"]
    arguments = dict(operator="spmv_csr", shape=(3, 5), nnz=7, dtype="float32", index_dtype="int32")
    with pytest.raises(ValueError, match="source"):
        metrics(dict(ms=2.0, gpu_ms=1.0), **arguments, reference_options=dict(reference_gbs=1000.0))
    result = metrics(dict(ms=2.0, gpu_ms=1.0), **arguments,
                     reference_options=dict(reference_gbs=1000.0, bandwidth_source="measured copy benchmark"))
    assert result["gpu_logical_bw_ratio"] == result["gpu_logical_gbs"] / 1000.0
    assert not any("utilization" in key for key in result)
