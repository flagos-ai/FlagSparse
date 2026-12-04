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
