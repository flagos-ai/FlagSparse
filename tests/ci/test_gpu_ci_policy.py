# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Static policy checks for GPU CI wiring.

These tests make the GPU workflow reviewable from CPU-only CI. The workflow
itself still requires a self-hosted CUDA runner to execute.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = PROJECT_ROOT / ".github" / "workflows"
TOOLS_DIR = PROJECT_ROOT / "tools" / "ci"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_gpu_accuracy_workflow_is_self_hosted_and_manual():
    text = _read(WORKFLOWS_DIR / "gpu-ci.yml")
    assert "workflow_dispatch:" in text
    # Runner scale sets (ARC) must be referenced by name alone in `runs-on`;
    # combining it with labels like self-hosted/linux breaks job matching.
    assert "runs-on: test-flagsparse" in text
    assert "actions/setup-python" not in text
    assert "python3.12 --version" in text
    assert "$GITHUB_PATH" not in text
    assert (
        "pip install --upgrade -r tools/ci/requirements-triton-smoke.lock.txt"
        not in text
    )
    assert "python3.12 -m pip show build pytest torch" in text
    assert "python3.12 -m pip uninstall -y triton" in text
    assert "flagtree===0.6.0rc2" in text
    assert "mkdir -p pytest_results" in text
    assert "gpu_ci_metadata.json" in text


def test_gpu_accuracy_workflow_checks_cuda_before_tests():
    text = _read(WORKFLOWS_DIR / "gpu-ci.yml")
    assert "nvidia-smi" in text
    assert "tools/ci/check_gpu_environment.py" in text
    assert "--require-cuda" in text
    assert "run_flagsparse_accuracy.py" in text


def test_gpu_benchmark_workflow_uploads_artifacts():
    text = _read(WORKFLOWS_DIR / "gpu-benchmark.yml")
    assert "runs-on: test-flagsparse" in text
    assert (
        "pip install --upgrade -r tools/ci/requirements-triton-smoke.lock.txt"
        not in text
    )
    assert "python3.12 -m pip show build pytest torch" in text
    assert "python3.12 -m pip uninstall -y triton" in text
    assert "flagtree===0.6.0rc2" in text
    assert "mkdir -p benchmark_results" in text
    assert "run_flagsparse_performance.py" in text
    assert "matrix_dir:" in text
    assert "actions/upload-artifact@v7" in text


def test_gpu_dependency_bundle_leaves_triton_to_flagtree():
    text = _read(TOOLS_DIR / "requirements-triton-smoke.lock.txt")
    assert "torch==2.9.0" in text
    assert "triton==" not in text


def test_gpu_environment_check_can_run_without_gpu():
    text = _read(TOOLS_DIR / "check_gpu_environment.py")
    assert "--require-cuda" in text
    assert "torch.cuda.is_available" in text
    assert "nvidia-smi" in text
    assert "metadata" in text


def test_migrated_algorithms_use_existing_accuracy_files_and_markers():
    for op in ("spmv_csr", "spmm_csr", "spmv_coo", "spmm_coo", "spmv_csc", "spmm_csc"):
        source = _read(PROJECT_ROOT / "tests" / "pytest" / f"test_{op}_accuracy.py")
        assert f"@pytest.mark.{op}" in source
        assert f"def test_{op}_migrated_routes" in source
        assert f"def test_{op}_migrated_empty" in source


def test_nonraw_candidates_remain_in_existing_delivery_and_raw_is_separate():
    candidates = {
        "spmv_csr": ("csr_owner_state_stream_atomic", "csr_rowboundary_stream_reduce"),
        "spmv_coo": ("coo_owner_state_stream_atomic",),
        "spmm_csr": ("csr_shared_multipanel",),
    }
    for op, names in candidates.items():
        accuracy = PROJECT_ROOT / "tests" / "pytest" / f"test_{op}_accuracy.py"
        assert list((PROJECT_ROOT / "tests").rglob(accuracy.name)) == [accuracy]
        source = _read(accuracy)
        assert f"@pytest.mark.{op}" in source and f"def test_{op}_nonraw" in source
        assert all(name in source for name in names)
        benchmark = _read(PROJECT_ROOT / "tests" / f"test_{op}.py")
        assert "exclude_raw" in benchmark and "run_type_combo_benchmark" in benchmark
    assert "tle_raw:" in _read(PROJECT_ROOT / "pytest.ini")
    for op in ("spmv_csr", "spmv_coo"):
        source = _read(PROJECT_ROOT / "tests" / "pytest" / f"test_{op}_accuracy.py")
        assert "pytest.mark.tle_raw" in source


def test_spmm_best_summary_keeps_accuracy_fail_timings_and_operation_axes():
    import ast
    import math
    tree = ast.parse(_read(PROJECT_ROOT / "tests/test_spmm_csr.py"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_best_rows")
    scope = {"math": math}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "spmm-best-policy", "exec"), scope)
    common = dict(matrix="fixture", dtype="float32", index_dtype="int32", op="non", op_b="non",
                  layout="row", dense_cols=32, gpu_ms=1.0, torch_vs_alg_speedup=2.0,
                  cusparse_vs_alg_speedup=3.0)
    rows = [dict(common, alg="accurate", status="PASS", ms=2.0),
            dict(common, alg="numerical_fail", status="FAIL", ms=1.0),
            dict(common, alg="execution_error", status="FAIL", ms=None),
            dict(common, alg="wall_execution_error", status="FAIL", ms=0.1, execution_error=True),
            dict(common, alg="invalid_time", status="FAIL", ms=float("nan")),
            dict(common, alg="other_op_b", status="PASS", ms=3.0, op_b="trans"),
            dict(common, alg="other_pointer_type", status="PASS", ms=0.5, indptr_dtype="int64")]
    result = scope["_best_rows"](rows)
    assert len(result) == 3
    selected = next(row for row in result if row["op_b"] == "non" and row["indptr_dtype"] == "int32")
    assert selected["best_alg"] == "numerical_fail" and selected["best_status"] == "FAIL"
    assert selected["best_ms"] == 1.0


def test_spmm_regular_pointer_types_reach_case_and_preserve_legacy_defaults():
    import ast
    import itertools

    tree = ast.parse(_read(PROJECT_ROOT / "tests/test_spmm_csr.py"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    scope = {"itertools": itertools}
    exec(compile(ast.Module(body=[functions["_index_pairs"]], type_ignores=[]),
                 "spmm-index-policy", "exec"), scope)
    names = ["int32", "int64"]
    assert scope["_index_pairs"](names, None) == [("int32", "int32"), ("int64", "int64")]
    assert scope["_index_pairs"](names, names) == list(itertools.product(names, repeat=2))
    calls = [n for n in ast.walk(functions["main"]) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "run_one_case"]
    assert calls and all(any(k.arg == "indptr_dtype_name" for k in call.keywords) for call in calls)
    case = ast.unparse(functions["run_one_case"])
    assert "indptr.to(INDEX_DTYPE_MAP[indptr_dtype_name])" in case
    assert "row['indptr_dtype'] = indptr_dtype_name" in case


def test_spmm_regular_execution_errors_are_not_algorithm_name_based_skips():
    import ast

    tree = ast.parse(_read(PROJECT_ROOT / "tests/test_spmm_csr.py"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_one_case")
    handlers = [n for n in ast.walk(function) if isinstance(n, ast.ExceptHandler)
                and "failed_row" in ast.unparse(n)]
    assert len(handlers) == 1
    handler = ast.unparse(handlers[0])
    assert "(fs.SpmmCsrAlgorithmUnavailable, BackendCapabilityUnavailable)" in handler
    assert "failed_row['execution_error'] = True" in handler
    assert "traceback.print_exc()" in handler
    assert "if alg in" not in handler


def test_independent_mixed_cases_use_existing_gpu_delivery_files():
    candidates = {
        "spmv_csr": "csr_subgroup_pair_mixed",
        "spmm_csr": "csr_panel_staged_mixed",
        "spmv_coo": "coo_stream_prefetch_mixed",
        "spmm_coo": "coo_stream_panel_prefetch_mixed",
        "spmv_csc": "csc_subgroup_pair_mixed",
        "spmm_csc": "csc_panel_staged_mixed",
    }
    for op, name in candidates.items():
        text = _read(PROJECT_ROOT / "tests" / "pytest" / f"test_{op}_accuracy.py")
        assert name in text
        assert f"@pytest.mark.{op}" in text
        assert f"test_{op}_independent_mixed_boundaries" in text
    benchmark = _read(PROJECT_ROOT / "tests" / "benchmark_utils.py")
    assert '"compare"' in benchmark and "supported = query(" in benchmark
    assert 'row["metadata"] = meta' in benchmark


def test_coo_runclass_candidates_use_existing_delivery():
    for op, algorithm in (("spmv_coo", "coo_runclass_atomic"),
                          ("spmm_coo", "coo_runclass_panel_atomic")):
        accuracy = PROJECT_ROOT / "tests" / "pytest" / f"test_{op}_accuracy.py"
        assert list((PROJECT_ROOT / "tests").rglob(accuracy.name)) == [accuracy]
        text = _read(accuracy)
        assert algorithm in text and f"@pytest.mark.{op}" in text
        assert f"def test_{op}_runclass_native" in text
        benchmark = _read(PROJECT_ROOT / "tests" / f"test_{op}.py")
        assert "run_type_combo_benchmark" in benchmark
        assert f"list_{op}_algorithms" in benchmark
    import ast
    tree = ast.parse(_read(PROJECT_ROOT / "tests" / "test_spmm_coo.py"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    case = functions["run_one_alg_case"]
    assert "config" in {arg.arg for arg in case.args.args}
    prepare = [node for node in ast.walk(case) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Attribute) and node.func.attr == "prepare_spmm_coo_route"
               and any(kw.arg == "config" for kw in node.keywords)]
    assert len(prepare) == 1
    for caller in ("run_all_dtypes_export_csv", "main"):
        calls = [node for node in ast.walk(functions[caller]) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "run_one_alg_case"]
        assert calls and all(any(kw.arg == "config" for kw in node.keywords) for node in calls)


def test_short_csr_and_partition_csc_use_original_delivery():
    for op, names in {
        "spmv_csr": ("csr_row_scalar_strip", "csr_row_static_tile", "csr_row_scalar_bound", "csr_longrow_queue_atomic", "csr_row_scalar_tail_reduce", "csr_nnz_local_reduce_atomic", "csr_longrow_grid_atomic", "csr_short_rowqueue_vector", "csr_short_rowqueue_strided_vector", "csr_longrow_cooperative_reduce", "csr_three_tier_queue_reduce", "csr_three_tier_bounded_reduce", "csr_three_tier_ticket_reduce", "csr_three_tier_fused_static_reduce", "csr_window_grouped_reduce", "csr_merge_event_atomic"),
        "spmv_csc": ("csc_col_scalar_bound", "csc_col_scalar_tail_reduce"),
        "spmm_csc": ("csc_col_partition_panel_atomic",),
    }.items():
        accuracy = PROJECT_ROOT / "tests" / "pytest" / f"test_{op}_accuracy.py"
        assert list((PROJECT_ROOT / "tests").rglob(accuracy.name)) == [accuracy]
        text = _read(accuracy)
        assert f"@pytest.mark.{op}" in text
        for name in names:
            assert name in text
        benchmark = _read(PROJECT_ROOT / "tests" / f"test_{op}.py")
        assert "run_type_combo_benchmark" in benchmark
    # The existing runner and workflows collect the same operator markers.
    assert "run_flagsparse_accuracy.py" in _read(WORKFLOWS_DIR / "gpu-ci.yml")


def test_csc_regular_benchmark_forwards_explicit_configuration():
    import ast
    tree = ast.parse(_read(PROJECT_ROOT / "tests/test_spmm_csc.py"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    prepare = next(node for node in ast.walk(functions["_time_flagsparse_csc"])
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr == "prepare_spmm_csc_route")
    assert any(key.arg == "config" and isinstance(key.value, ast.Name)
               and key.value.id == "config" for key in prepare.keywords)
    call = next(node for node in ast.walk(functions["_run_case"])
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "_time_flagsparse_csc")
    assert any(key.arg == "config" for key in call.keywords)


def test_abc_csr_candidates_use_existing_runner_and_accuracy_marker():
    accuracy = _read(PROJECT_ROOT / "tests/pytest/test_spmv_csr_accuracy.py")
    names = ("csr_aligned_vector_reduce", "csr_merge_classified_atomic",
             "csr_rowwindow_smem_reduce", "csr_flat_smem_atomic",
             "csr_vector_layout_reduce", "csr_static_layout_reduce", "csr_merge_smem_atomic")
    assert all(name in accuracy for name in names)
    assert "test_spmv_csr_abc_native" in accuracy and "@pytest.mark.spmv_csr" in accuracy
    assert "test_spmv_csr_abc_b_shared_exchange" in accuracy
    benchmark = _read(PROJECT_ROOT / "tests/test_spmv_csr.py")
    assert "--exclude-tle" in benchmark and "run_type_combo_benchmark" in benchmark
    runner = _read(PROJECT_ROOT / "run_flagsparse_pytest.py")
    assert '"tests/test_spmv_csr.py"' in runner and '"--csv-csr"' in runner
    assert "--op-benchmark-args" in runner and "--pytest-args" in runner
    assert list((PROJECT_ROOT / "tests").rglob("test_spmv_csr_accuracy.py")) == [PROJECT_ROOT / "tests/pytest/test_spmv_csr_accuracy.py"]
