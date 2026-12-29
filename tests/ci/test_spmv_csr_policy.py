"""CSR route policy tests runnable with stdlib unittest, without GPU imports."""

import ast
import importlib.util
import sys
import types
import unittest
from contextlib import nullcontext
from copy import copy, deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/flagsparse/sparse_operations"


def test_alpha_csr_family_contracts():
    from dataclasses import replace
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                             scan=True, fp32_atomic=True, fp64_atomic=True)
    check = unittest.TestCase()
    assert len(policy.ALPHA_ALGORITHMS) == 12
    assert len(set(policy.ALPHA_MODES.values())) == 11
    for alg in policy.ALPHA_ALGORITHMS:
        spec = policy.algorithm_spec(alg)
        cfg, _ = policy.resolve_config(alg, caps)
        assert cfg["num_stages"] == 1 and cfg["workspace_limit_bytes"] == 268435456
        assert spec["uses_tle_raw"] == (alg in policy.ALPHA_MODES)
        assert spec["compute_dtype_by_input"]["float32"] == "float64"
        assert spec["compute_dtype_by_input"]["bfloat16"] == "float32"
        assert spec["half_output_dtypes"]["float16"] == ("float16", "float32")
        assert not spec["cross_call_plan_cache"]
        assert policy.portfolio_tle_reason(alg, version="0.7.0") is None
        if alg == policy.ALPHA_TLE_ALGORITHM:
            assert policy.portfolio_tle_reason(alg, version="0.6.0")
        else:
            assert policy.portfolio_tle_reason(alg, version="0.6.0") is None
        for op in spec["ops"]:
            for dtype in policy.VALUE_DTYPES:
                policy.validate_support(alg, op, dtype, "int64", "int32", caps)
        for bad in ({"num_warps": True}, {"num_stages": 2}, {"workspace_limit_bytes": 0}, {"ignored": 1}):
            with check.assertRaises(ValueError):
                policy.resolve_config(alg, caps, bad)
        with check.assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support(alg, spec["ops"][0], "float16", "int32", "int32", replace(caps, scan=False))
        if alg in policy.ALPHA_ATOMIC:
            with check.assertRaises(policy.BackendCapabilityUnavailable):
                policy.validate_support(alg, spec["ops"][0], "float32", "int32", "int32", replace(caps, fp64_atomic=None))
    assert "csr_alpha_transpose_raw" not in policy.list_algorithms(op="non")
    for alg, cfg in (("csr_alpha_scalar_raw", {"flush_mode": "all"}),
                     ("csr_alpha_vector_raw", {"lanes_per_row": 64}),
                     ("csr_alpha_merge_atomic_raw", {"num_warps": 8, "events_per_thread": 16}),
                     ("csr_owner_selective_raw_atomic", {"layout_mode": "explicit"})):
        with check.assertRaises(ValueError):
            policy.resolve_config(alg, caps, cfg)


def test_alpha_csr_static_route_and_legacy_abi():
    public = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    declaration = next(n.value for n in public.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "SPMV_CSR_NEW_ALGORITHMS" for t in n.targets))
    assert set(policy.ALPHA_ALGORITHMS) <= set(ast.literal_eval(declaration))
    runtime = (SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8")
    assert "def run_alpha_spmv(" in runtime and "def alpha_selective_tle_kernel(" in runtime
    for filename in ("_spmv_tle_cuda.cu", "_spmv_tle_hcu.hip"):
        source = (SOURCE / filename).read_text(encoding="utf-8")
        assert source.count('extern "C" __device__ void') == 1
        assert "int Mode, int Q, int OwnerReuse, int FlushChunk, int Conjugate, int Diagnostics" in source
        assert "if (Mode >= 16)" in source
        for helper in ("alpha_scalar", "alpha_vector", "alpha_selective", "alpha_merge", "alpha_window", "alpha_long"):
            assert helper in source
    # No constructor-time plan: queue/segments are invocation-local.
    parsed = ast.parse(runtime)
    run = next(n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name == "run_alpha_spmv")
    assert any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in run.body)


def test_alpha_raw_translation_unit_and_whole_row_contracts():
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                             scan=True, fp32_atomic=True, fp64_atomic=True)
    for filename in ("_spmv_tle_cuda.cu", "_spmv_tle_hcu.hip"):
        path = SOURCE / filename
        wrapped = policy._AlphaRawSource(path)
        original = path.read_text(encoding="utf-8")
        assert Path(wrapped) == path and str(wrapped) == str(path)
        assert wrapped.read_text(encoding="utf-8") == "#define FLAGSPARSE_ALPHA_RAW 1\n" + original
        assert path.read_text(encoding="utf-8") == original
        assert original.count("#if defined(FLAGSPARSE_ALPHA_RAW)") == 2
        assert "mode==28 || mode==29" in original
        assert "yt,q,mode==28)" in original
        assert "alpha_line<T,C>" in original
        assert "if(stop-r==1)" in original
    assert "csr_alpha_bucket_raw" not in policy.ALPHA_ATOMIC
    assert "csr_alpha_line_raw" not in policy.ALPHA_ATOMIC
    cfg, _ = policy.resolve_config("csr_alpha_transpose_raw", caps)
    assert cfg["lanes_per_row"] == 1 and not cfg["aligned"]
    with unittest.TestCase().assertRaisesRegex(ValueError, "resident consumer capacity"):
        policy.resolve_config("csr_alpha_line_raw", caps,
                              {"rows_per_window": 128, "lanes_per_row": 8})
    runtime = (SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8")
    assert "launch(28, descriptors.shape[0]" in runtime
    assert "launch(29, descriptors.shape[0]" in runtime
    assert "gpu_length_buckets_whole_rows" in runtime
    public = (SOURCE / "spmv_csr.py").read_text(encoding="utf-8")
    assert "prepare_w1_raw(caps=caps, alpha=True)" in public
    for filename, binder in (("_spmv_csr_kernels.py", "prepare_w1_raw"),
                             ("_spmv_hcu_raw.py", "prepare_hcu_raw")):
        tree = ast.parse((SOURCE / filename).read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == binder)
        assignments = [n for n in ast.walk(function) if isinstance(n, ast.Assign)]
        # Select source before Raw binds immutable code, never rewrite code afterward.
        assert not any(ast.unparse(t) == "function.code" for n in assignments for t in n.targets)
        assert any(ast.unparse(t) == "function.__triton_tle_raw_source_cache_key__"
                   for n in assignments for t in n.targets)


def test_irregular_spmv_profiles_and_capabilities():
    from dataclasses import replace
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                              scan=True, fp32_atomic=True, fp64_atomic=True, int32_atomic=True)
    local, grid = "csr_nnz_local_reduce_atomic", "csr_longrow_grid_atomic"
    assert policy.algorithm_spec(local)["implementation_version"] == 2
    # Fixing the runtime branch typing does not change launch defaults or turn
    # the single-owner shortcut into a different algorithm selection.
    defaults, _ = policy.resolve_config(local, caps)
    assert defaults == dict(block_nnz=256, owner_search="bounded", single_row_fastpath=True,
                            atomic_mode="boundary", num_warps=4, num_stages=1)
    for search in ("bounded", "full"):
        for fast in (False, True):
            supplied = dict(owner_search=search, single_row_fastpath=fast)
            cfg, source = policy.resolve_config(local, caps, supplied)
            assert cfg == dict(defaults, **supplied) and source == "explicit"
            assert supplied == dict(owner_search=search, single_row_fastpath=fast)
    for alg in (local, grid):
        for dtype in policy.VALUE_DTYPES:
            for op in policy.algorithm_spec(alg)["ops"]:
                policy.validate_support(alg, op, dtype, "int64", "int32", caps)
        assert policy.algorithm_spec(alg)["half_output_dtypes"]["bfloat16"] == ("bfloat16", "float32")
        for field in ("scan", "fp32_atomic"):
            with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
                policy.validate_support(alg, "non", "float16", "int32", "int64", replace(caps, **{field: None}))
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support(alg, "non", "float32", "int32", "int32", replace(caps, fp64_atomic=None))
    with unittest.TestCase().assertRaises(NotImplementedError):
        policy.validate_support(grid, "trans", "float16", "int32", "int32", caps)
    for invalid in ({"single_row_fastpath": 1}, {"block_nnz": True}, {"block_nnz": 64},
                    {"owner_search": "guess"}, {"atomic_mode": "invalid"}, {"num_stages": 2},
                    {"worker_programs": 128}):
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config(local, caps, invalid)
    with unittest.TestCase().assertRaises(ValueError):
        policy.resolve_config(grid, caps, {"worker_programs": 128})
    cfg, _ = policy.resolve_config(grid, caps)
    original, _ = policy.resolve_config("csr_longrow_queue_atomic", caps)
    assert cfg == {k: v for k, v in original.items() if k != "worker_programs"}
    with unittest.TestCase().assertRaises(ValueError):
        policy.assert_route_match(local, policy.resolve_config(local, caps)[0], grid, None, caps)


def test_short_rowqueue_policy_capacity_and_no_fp_atomic_requirement():
    from dataclasses import replace
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                              scan=True, fp32_atomic=False, fp64_atomic=False, int32_atomic=True)
    alg = "csr_short_rowqueue_vector"
    assert policy.algorithm_spec(alg)["ops"] == ("non",)
    for dtype in policy.VALUE_DTYPES:
        policy.validate_support(alg, "non", dtype, "int64", "int32", caps)
    for op in ("trans", "conj"):
        with unittest.TestCase().assertRaises(NotImplementedError):
            policy.validate_support(alg, op, "float16", "int32", "int32", caps)
    cfg, _ = policy.resolve_config(alg, caps)
    assert cfg["short_row_threshold"] == 32 and cfg["block_nnz"] == 128
    for invalid in ([], "", 0):
        with unittest.TestCase().assertRaises(TypeError):
            policy.resolve_config(alg, caps, invalid)
    for threshold in (0, 8, 16, 32, 64, 128, 256):
        resolved, _ = policy.resolve_config(alg, caps, {"short_row_threshold": threshold})
        for lengths in ([], [0] * 19, [0, 4, 128, 602, 713, 1024], [threshold + 1] * 129):
            result = policy.short_rowqueue_capacity(len(lengths), sum(lengths), resolved)
            assert sum(n > threshold for n in lengths) <= result["row_queue_capacity"] <= len(lengths)
            assert result["numeric_workspace_bytes"] == 0
            assert result["workspace_peak_bytes"] == result["row_queue_capacity"] * 8 + 4
    for invalid in ({"segment_nnz": 128}, {"worker_programs": 64}, {"short_row_threshold": True},
                    {"short_row_threshold": 33}, {"rows_per_program": 16}, {"block_nnz": 32},
                    {"workspace_limit_bytes": 0}, {"num_stages": 2}):
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config(alg, caps, invalid)
    for feature in ("scan", "int32_atomic"):
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.resolve_config(alg, replace(caps, **{feature: None}))
    with unittest.TestCase().assertRaises(ValueError):
        policy.short_rowqueue_capacity(2**31, (2**31) * 33, cfg)
    with unittest.TestCase().assertRaises(ValueError):
        policy.short_rowqueue_capacity(3, 99, dict(cfg, workspace_limit_bytes=27))
    assert policy.short_rowqueue_capacity(3, 99, dict(cfg, workspace_limit_bytes=28))["row_queue_capacity"] == 3
    with unittest.TestCase().assertRaises(ValueError):
        policy.assert_route_match(alg, cfg, "csr_longrow_queue_atomic", None, caps)


def test_bounded_rowqueue_profile_isolation_and_capabilities():
    from dataclasses import replace
    alg = "csr_short_rowqueue_strided_vector"
    old = "csr_short_rowqueue_vector"
    for caps in (policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                                  scan=True, int32_atomic=True, fp32_atomic=False, fp64_atomic=False),
                 policy.BackendCaps("rocm", "gfx90a", "hip", 64, 1024, True, True, True,
                                  scan=True, int32_atomic=True, fp32_atomic=False, fp64_atomic=False)):
        cfg, source = policy.resolve_config(alg, caps)
        original, _ = policy.resolve_config(old, caps)
        assert cfg == dict(original, short_row_threshold=128, grid_blocks=256)
        assert source == "bounded-rowqueue-conservative-v1"
        assert original["short_row_threshold"] == 32 and "grid_blocks" not in original
        assert policy.algorithm_spec(alg)["ops"] == ("non",)
        assert policy.algorithm_spec(alg)["config_candidates"]["grid_blocks"] == (128, 256, 512, 1024)
        for dtype in policy.VALUE_DTYPES:
            policy.validate_support(alg, "non", dtype, "int64", "int32", caps)
        for op in ("trans", "conj"):
            assert alg not in policy.list_algorithms(op, "float32", caps.backend)
            with unittest.TestCase().assertRaises(NotImplementedError):
                policy.validate_support(alg, op, "float32", "int32", "int32", caps)
        for grid in (1, 3, 128, 256, 512, 1024):
            override = dict(grid_blocks=grid, short_row_threshold=32)
            snapshot = dict(override)
            resolved, origin = policy.resolve_config(alg, caps, override)
            assert resolved == dict(original, **override) and origin == "explicit"
            assert override == snapshot
            for rows, nnz in ((0, 0), (100, 0), (1, 129), (10000, 330000)):
                bounded = policy.short_rowqueue_capacity(rows, nnz, resolved)
                assert bounded == policy.short_rowqueue_capacity(rows, nnz, original)
        for override in ({"grid_blocks": False}, {"grid_blocks": 0}, {"grid_blocks": -1},
                         {"grid_blocks": 1.5}, {"grid_blocks": 1025}, {"grid_blocks": "256"},
                         {"worker_programs": 128}, {"segment_nnz": 128}):
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(alg, caps, override)
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config(old, caps, {"grid_blocks": 256})
        for target in (old, "row_vector"):
            with unittest.TestCase().assertRaises(ValueError):
                policy.assert_route_match(alg, cfg, target, None, caps)
        for feature in ("scan", "int32_atomic"):
            with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
                policy.resolve_config(alg, replace(caps, **{feature: None}))
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support(alg, "non", "float32", "int32", "int32", replace(caps, fp64=False))


def test_cooperative_queue_contract_and_workspace():
    from dataclasses import replace
    alg = "csr_longrow_cooperative_reduce"
    for backend, subgroup in (("cuda", 32), ("rocm", 64)):
        caps = policy.BackendCaps(backend, "unknown", backend, subgroup, 1024, True, True, True,
                                 scan=True, int32_atomic=True, fp32_atomic=False, fp64_atomic=False)
        cfg, source = policy.resolve_config(alg, caps)
        assert cfg["cooperative_parts"] == 8 and cfg["long_row_threshold"] == 1024
        assert source == "longrow-cooperative-conservative-v1"
        spec = policy.algorithm_spec(alg)
        assert spec["ops"] == ("non",) and spec["value_dtypes"] == policy.VALUE_DTYPES
        assert "atomic_by_compute_dtype" not in spec["capability_requirements"]
        for dtype in policy.VALUE_DTYPES:
            policy.validate_support(alg, "non", dtype, "int64", "int32", caps)
            stats = policy.cooperative_queue_capacity(100, 2050, cfg, dtype)
            width = {"float16": 4, "bfloat16": 4, "float32": 8, "float64": 8,
                     "complex64": 8, "complex128": 16}[dtype]
            assert stats["row_queue_capacity"] == 2 and stats["partial_slot_capacity"] == 16
            assert stats["numeric_workspace_bytes"] == 16 * width
            assert stats["descriptor_peak_bytes"] == 20
            assert stats["workspace_peak_bytes"] == 20 + 16 * width
            exact = dict(cfg, workspace_limit_bytes=stats["workspace_peak_bytes"])
            assert policy.cooperative_queue_capacity(100, 2050, exact, dtype) == stats
            with unittest.TestCase().assertRaisesRegex(ValueError, "workspace"):
                policy.cooperative_queue_capacity(100, 2050, dict(exact, workspace_limit_bytes=exact["workspace_limit_bytes"] - 1), dtype)
            for op in ("trans", "conj"):
                assert alg not in policy.list_algorithms(op=op, dtype=dtype, backend=backend)
                with unittest.TestCase().assertRaises(NotImplementedError):
                    policy.validate_support(alg, op, dtype, "int32", "int32", caps)
        assert policy.cooperative_queue_capacity(19, 0, cfg, "float16")["workspace_peak_bytes"] == 4
        with unittest.TestCase().assertRaisesRegex(ValueError, "int32"):
            policy.cooperative_queue_capacity(2**31, 2**31 * 1025, cfg, "float16")
        for bad in ({"cooperative_parts": 3}, {"cooperative_parts": True}, {"grid_blocks": 0},
                    {"grid_blocks": 1025}, {"long_row_threshold": -1}, {"long_row_threshold": 2.5},
                    {"block_nnz": 16}, {"num_stages": 2}, {"rows_per_program": 3},
                    {"workspace_limit_bytes": 0}, {"num_warps": 1024}, {"segment_nnz": 128},
                    {"short_row_threshold": 32}, {"worker_programs": 128}):
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(alg, caps, bad)
        for feature in ("scan", "int32_atomic"):
            with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
                policy.resolve_config(alg, replace(caps, **{feature: None}))
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support(alg, "non", "float32", "int32", "int32", replace(caps, fp64=False))
        for other in policy.ROWQUEUE_ALGORITHMS + policy.LONGROW_ALGORITHMS:
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(other, caps, {"cooperative_parts": 8})
            with unittest.TestCase().assertRaises(ValueError):
                policy.assert_route_match(alg, cfg, other, None, caps)
        supplied = {"cooperative_parts": 1, "long_row_threshold": 0, "grid_blocks": 3}
        resolved, _ = policy.resolve_config(alg, caps, supplied)
        assert resolved == dict(cfg, **supplied) and supplied == {"cooperative_parts": 1, "long_row_threshold": 0, "grid_blocks": 3}


def test_irregular_spmv_execution_has_no_host_plan_reads():
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ("run_nnz_local_reduce", "run_longrow_grid", "run_short_rowqueue", "run_short_rowqueue_strided", "run_longrow_cooperative", "run_three_tier_queue", "run_three_tier_bounded", "run_three_tier_ticket"):
        calls = {n.func.attr for n in ast.walk(functions[name]) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        assert not calls & {"item", "tolist", "nonzero", "cumsum", "repeat_interleave", "unique_consecutive"}
    owner = functions["_nnz_local_owner"]
    assert owner.args.args[-1].arg == "WIDTH"
    assert not any(isinstance(n, ast.Attribute) and n.attr == "shape" for n in ast.walk(owner))
    consumer = ast.unparse(functions["longrow_grid_consumer_kernel"])
    assert "program_id" in consumer and "COUNTERS + 2" not in consumer
    assert "while" not in consumer and "PARTIAL" in consumer
    row_consumer = ast.unparse(functions["short_rowqueue_vector_kernel"])
    assert "atomic_add" not in row_consumer and "store" in row_consumer
    assert "PARTIAL" not in row_consumer and "tl.load(COUNT)" in row_consumer
    launch = ast.unparse(functions["run_short_rowqueue"])
    assert "torch.zeros(1, dtype=torch.int32" in launch
    assert "y.zero_" not in launch and "y.copy_" not in launch
    bounded = functions["short_rowqueue_strided_vector_kernel"]
    body = ast.unparse(bounded)
    assert "atomic" not in body and "tl.num_programs(0).to(tl.int64)" in body
    loop = next(node for node in bounded.body if isinstance(node, ast.While))
    assert ast.unparse(loop.test) == "slot < count"
    assert any(isinstance(node, ast.AugAssign) and ast.unparse(node) == "slot += grid_stride" for node in loop.body)
    for accumulator in ("re", "im"):
        assert any(isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == accumulator for t in node.targets)
                   and "tl.zeros" in ast.unparse(node.value) for node in loop.body)
    launch = ast.unparse(functions["run_short_rowqueue_strided"])
    assert "min(capacity, cfg['grid_blocks'])" in launch
    consumer_launch = next(node for node in ast.walk(functions["run_short_rowqueue_strided"])
                           if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                           and node.value.id == "short_rowqueue_strided_vector_kernel")
    assert isinstance(consumer_launch.slice, ast.Tuple)
    assert [ast.unparse(node) for node in consumer_launch.slice.elts] == ["grid"]
    assert "short_rowqueue_producer_kernel" in launch and "PARTIAL" not in launch
    for name in ("cooperative_row_consumer_kernel", "cooperative_row_finish_kernel"):
        body = ast.unparse(functions[name])
        assert "atomic" not in body and "tl.num_programs(0).to(tl.int64)" in body
        assert "slot < count" in body and "slot += stride" in body
    launch = ast.unparse(functions["run_longrow_cooperative"])
    assert "torch.empty(capacity * parts" in launch
    assert "y.zero_" not in launch and "y.copy_" not in launch
    assert "cooperative_row_producer_kernel" in launch
    assert "cooperative_row_consumer_kernel" in launch and "cooperative_row_finish_kernel" in launch


def test_csr_tile_structure_counts_without_device_imports():
    # Extract only the CPU helper: this policy test must not initialize a device.
    tree = ast.parse((ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "csr_tile_structure")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "csr_structure_policy", "exec"), namespace)
    analyze = namespace["csr_tile_structure"]
    result = analyze([0, 0, 8, 8, 9, 10], tiles=(4,), config={"long_row_threshold": 4, "segment_nnz": 4})
    tile = result["tiles"]["4"]
    assert tile["tile_count"] == 3 and tile["single_owner_tile_count"] == 2
    assert tile["crossing_row_count"] == 1 and tile["full_row_count"] == 2
    assert tile["predicted_boundary_atomic_updates"] == 2
    assert tile["mixed_tile_row_span_p50"] == 2
    assert result["queue"]["expected_jobs"] == 2 and result["queue"]["job_capacity"] == 4
    assert result["row_lengths"]["empty_rows"] == 2 and result["row_lengths"]["maximum"] == 8
    assert result["atomic_count_basis"] == "per_real_component_logical_updates"
    assert result["scalar_groups"]["32"]["scheduled_positions"] == 40
    assert result["scalar_groups"]["32"]["utilization"] == 0.25
    empty = analyze([0, 0], tiles=(4,))["tiles"]["4"]
    assert empty["single_owner_tile_ratio"] is None and empty["ratio_reason"] == "no_nonzeros"
    with unittest.TestCase().assertRaises(ValueError):
        analyze([0, 2, 1])
    row_queue = analyze([0, 0, 8, 8, 9, 10], config={"short_row_threshold": 4,
                        "producer_num_warps": 2, "rows_per_program": 64})["row_queue"]
    assert row_queue["expected_queued_rows"] == 1 and row_queue["row_queue_capacity"] == 2
    assert row_queue["queued_nnz_fraction"] == 0.8
    assert row_queue["expected_active_program_ratio"] == 0.5
    bounded = analyze([0, 0, 8, 8, 9, 10], config={"short_row_threshold": 4,
                       "producer_num_warps": 2, "rows_per_program": 64, "grid_blocks": 1})["row_queue"]
    assert bounded["row_queue_capacity"] == 2 and bounded["consumer_grid_blocks"] == 1
    assert bounded["expected_active_program_ratio"] == 1 and bounded["expected_max_rounds"] == 1
    assert bounded["consumer_rounds_capacity"] == 2
    rounds = analyze([0, 8, 16, 24], config={"short_row_threshold": 4,
                      "producer_num_warps": 2, "rows_per_program": 64, "grid_blocks": 2})["row_queue"]
    assert rounds["expected_max_rounds"] == 2 and rounds["expected_tasks_per_program"] == 1.5
    with unittest.TestCase().assertRaises(ValueError):
        analyze([0, 1], config={"short_row_threshold": 4, "producer_num_warps": 2,
                              "rows_per_program": 64, "grid_blocks": True})
    cooperative = analyze([0, 0, 8, 8, 9, 10], config={"long_row_threshold": 4,
                           "cooperative_parts": 4, "block_nnz": 4, "grid_blocks": 1})["cooperative_queue"]
    assert cooperative["expected_queued_rows"] == 1 and cooperative["row_queue_capacity"] == 2
    assert cooperative["partial_slot_capacity"] == 8 and cooperative["consumer_grid_blocks"] == 4
    assert cooperative["expected_nonempty_part_tasks"] == 2 and cooperative["expected_empty_part_tasks"] == 2
    assert cooperative["queued_nnz_fraction"] == 0.8 and cooperative["consumer_rounds_capacity"] == 2


def test_coo_csc_structure_models_without_device_imports():
    import numpy as np
    tree = ast.parse((ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8"))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("coo_run_structure", "csc_column_structure")]
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "column_structure_policy", "exec"), namespace)
    analyze = namespace["coo_run_structure"]
    # Includes the first==last trap, mixed runs and one-valid-lane padding.
    owners = [1, 1, 1, 3, 7, 3, 2, 2, 3, 4]
    tile = analyze(owners, tiles=(3,))["tiles"]["3"]
    assert tile["counts"] == dict(single_owner=2, no_adjacent_equal=1, segmented=1)
    assert tile["nnz_by_class"] == dict(single_owner=4, no_adjacent_equal=3, segmented=3)
    assert sum(tile["nnz_by_class"].values()) == len(owners)
    assert analyze([], tiles=(3,))["tiles"]["3"]["tile_fraction"]["single_owner"] is None
    # Force multiple bounded chunks and a partial final tile.
    large = analyze(np.ones(2**20 + 1, dtype=np.int64), tiles=(128,))["tiles"]["128"]
    assert large["counts"]["single_owner"] == 8193
    assert large["nnz_by_class"]["single_owner"] == 2**20 + 1
    csc = namespace["csc_column_structure"]([0, 0, 3, 4], [1, 1, 2, 0], 4)
    assert csc["columns"]["empty"] == 1 and csc["columns"]["maximum"] == 3
    assert csc["output_row_contributions"]["maximum"] == 2
    assert "output_row_contributions" not in namespace["csc_column_structure"]([0], [], 0, op="trans")


def test_runclass_configuration_and_capability_contracts():
    from dataclasses import replace
    csr, column = _extension_policies()
    caps = csr.BackendCaps("cuda", "cuda", "80", 32, 1024, (1, 2, 4, 8),
                          True, True, True, True, True, True, True)
    for alg in column.COO_RUNCLASS_ALGORITHMS:
        for dtype in column.DTYPES:
            cfg, _ = column.resolve_coo_config(alg, dtype, caps, n=7)
            assert cfg["local_reduce"] == "classify"
            assert cfg["num_warps"] == 4
            for mode in ("classify", "segment", "none"):
                cfg, _ = column.resolve_coo_config(alg, dtype, caps, {"local_reduce": mode})
                assert cfg["local_reduce"] == mode
        for bad in ({"local_reduce": "auto"}, {"blocks_per_program": 2},
                    {"block_nnz": 16}, {"block_nnz": True}, {"prefetch_blocks": 2},
                    {"num_stages": 2}, {"num_warps": 3}):
            with unittest.TestCase().assertRaises(ValueError):
                column.resolve_coo_config(alg, "float32", caps, bad)
        for capability in ("scan", "reduction", "int64", "fp32_atomic"):
            with unittest.TestCase().assertRaises(csr.BackendCapabilityUnavailable):
                column.resolve_coo_config(alg, "float16", replace(caps, **{capability: None}))
        for capability in ("fp64", "fp64_atomic"):
            with unittest.TestCase().assertRaises(csr.BackendCapabilityUnavailable):
                column.resolve_coo_config(alg, "float64", replace(caps, **{capability: None}))
        column.resolve_coo_config(alg, "float32", replace(caps, scan=None, reduction=None), {"local_reduce": "none"})
        cfg, _ = column.resolve_coo_config(alg, "float32", replace(caps, legal_num_warps=(1, 2)))
        assert cfg["num_warps"] == 2
        cfg, _ = column.resolve_coo_config(alg, "float32", replace(caps, max_threads_per_block=64))
        assert cfg["num_warps"] == 2
        with unittest.TestCase().assertRaises(csr.BackendCapabilityUnavailable):
            column.resolve_coo_config(alg, "float32", replace(caps, max_threads_per_block=0))
    cfg, _ = column.resolve_coo_config("coo_runclass_panel_atomic", "float64", caps, n=7)
    assert cfg["block_n"] == 8 and cfg["conversion_mode"] == "load"
    with unittest.TestCase().assertRaises(ValueError):
        column.resolve_coo_config("coo_runclass_atomic", "float32", caps, {"conversion_mode": "load"})
    with unittest.TestCase().assertRaises(ValueError):
        column.resolve_coo_config("coo_runclass_panel_atomic", "float64", caps, {"block_n": 64})
    with unittest.TestCase().assertRaises(ValueError):
        column.resolve_coo_config("coo_segmented_atomic", "float32", caps, {"local_reduce": "classify"})
    with patch.dict(column.COO_ARCH_PROFILES, {("cuda", "80"): {
            "coo_runclass_panel_atomic": {"block_nnz": 16, "local_reduce": "invalid"}}}):
        cfg, info = column.resolve_coo_config("coo_runclass_panel_atomic", "float64", caps)
        assert cfg["block_nnz"] == 32 and cfg["local_reduce"] == "classify"
        assert len(info["rejected_profiles"]) == 2


def test_runclass_kernel_is_independent_and_has_no_device_plan():
    tree = ast.parse((SOURCE / "spmv_coo.py").read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    kernel = functions["_coo_runclass_panel_kernel"]
    calls = {n.func.attr for n in ast.walk(kernel) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert {"sum", "associative_scan", "atomic_add"} <= calls
    assert not calls & {"argsort", "sort", "unique", "nonzero", "cumsum"}
    launch = ast.unparse(functions["_launch_coo_extension"])
    assert "_coo_runclass_panel_kernel[" in launch
    assert launch.index("_COO_RUNCLASS_ALGORITHMS") < launch.index("_COO_ATOMIC_ALGORITHMS")


def test_fixed_nnz_plan_has_no_dynamic_boundary_compaction():
    tree = ast.parse((SOURCE / "_spmv_csr_nnz.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_run_mixed_fixed")
    calls = {n.func.attr for n in ast.walk(function)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not calls & {"item", "cumsum", "unique_consecutive", "repeat_interleave", "nonzero"}
    # The only host structural read is the existing per-row-wave CSR boundary.
    assert sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "tolist" for n in ast.walk(function)) == 1


def test_panel_static_loop_does_not_redeclare_constexpr():
    tree = ast.parse((SOURCE / "_spmm_csr_kernels.py").read_text(encoding="utf-8"))
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "row_panel_kernel")
    loops = [n for n in ast.walk(kernel) if isinstance(n, ast.For)
             and isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Attribute)
             and n.iter.func.attr == "static_range"]
    assert loops
    for loop in loops:
        assert not any(isinstance(n, ast.AnnAssign)
                       and isinstance(n.annotation, ast.Attribute)
                       and n.annotation.attr == "constexpr" for n in ast.walk(loop))


spec = importlib.util.spec_from_file_location(
    "_csr_policy_test_config", SOURCE / "_spmv_csr_config.py"
)
policy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = policy
spec.loader.exec_module(policy)


class ConfigPolicy(unittest.TestCase):
    def test_targeted_configuration_and_capabilities(self):
        refill, shard = policy.TARGETED_ALGORITHMS
        cfg, _ = policy.resolve_config(refill, self.cuda)
        self.assertEqual((cfg["rows_per_program"], cfg["window_rows"]), (8, 128))
        hip, _ = policy.resolve_config(refill, self.hip)
        self.assertEqual(hip["rows_per_program"], 16)
        for alg, bad in ((refill, {"window_rows": 7}), (refill, {"lanes_per_row": 3}),
                         (refill, {"rows_per_program": 0}), (refill, {"output_shards": 2}),
                         (shard, {"output_shards": 3}), (shard, {"workspace_limit_bytes": 0}),
                         (shard, {"num_stages": 2}), (shard, {"output_shards": True})):
            with self.subTest(alg=alg, config=bad), self.assertRaises(ValueError):
                policy.resolve_config(alg, self.cuda, bad)
        self.assertNotIn(shard, policy.list_algorithms(op="non"))
        with self.assertRaises(NotImplementedError):
            policy.validate_support(shard, "non", "float16", "int32", "int32", self.cuda)
        unknown = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True, scan=True)
        with self.assertRaisesRegex(policy.BackendCapabilityUnavailable, "atomic"):
            policy.validate_support(shard, "trans", "float16", "int32", "int32", unknown)
        fp32_only = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                                      scan=True, fp32_atomic=True, fp64_atomic=False)
        policy.validate_support(shard, "trans", "float16", "int32", "int32", fp32_only)
        with self.assertRaisesRegex(policy.BackendCapabilityUnavailable, "fp64_atomic"):
            policy.validate_support(shard, "trans", "float32", "int32", "int32", fp32_only)
        with self.assertRaises(ValueError):
            policy.assert_route_match(refill, cfg, alg=shard)

    def test_mixed_nnz_type_and_workspace_contract(self):
        caps = policy.BackendCaps("rocm", "gfx936", "hip", 64, 1024, True, True, True)
        spec = policy.algorithm_spec("csr_nnz_tile_reduce")
        self.assertEqual(spec["value_dtypes"], ("float16", "bfloat16", "float32", "float64"))
        cfg, _ = policy.resolve_config("csr_nnz_tile_reduce", caps)
        self.assertEqual(cfg["block_nnz"], 128)
        self.assertEqual(cfg["plan_mode"], "compact")
        fixed, _ = policy.resolve_config("csr_nnz_tile_reduce", caps, {"plan_mode": "fixed"})
        self.assertEqual(fixed["plan_mode"], "fixed")
        for override in ({"plan_mode": "other"}, {"plan_mode": "fixed", "reduce_block_size": 2}):
            with self.assertRaises(ValueError):
                policy.resolve_config("csr_nnz_tile_reduce", caps, override)
        for override in ({"block_nnz": 3}, {"workspace_bytes": 35}, {"num_stages": 2}):
            with self.assertRaises(ValueError):
                policy.resolve_config("csr_nnz_tile_reduce", caps, override)
        with self.assertRaises(NotImplementedError):
            policy.validate_support("csr_nnz_tile_reduce", "non", "complex64", "int32", "int32", caps)

    def setUp(self):
        self.cuda = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True, scan=True, fp32_atomic=True, fp64_atomic=True, int32_atomic=True)
        self.hip = policy.BackendCaps(
            "rocm", "gfx90a", "hip", 64, 1024, True, True, True, scan=True, fp32_atomic=True, fp64_atomic=True, int32_atomic=True
        )

    def test_registry_support(self):
        self.assertEqual(set(policy.list_algorithms()), set(policy.ALGORITHMS))
        for alg in policy.NEW_ALGORITHMS:
            self.assertEqual(alg in policy.list_algorithms("non", "torch.float32", "rocm"),
                             "non" in policy.algorithm_spec(alg)["ops"] and "rocm" in policy.algorithm_spec(alg)["backends"])
            self.assertEqual(alg in policy.list_algorithms("trans", "float32", "cuda"),
                             "trans" in policy.algorithm_spec(alg)["ops"])
            spec = policy.algorithm_spec(alg)
            self.assertEqual(alg in policy.list_algorithms("non", "complex64", "cuda"),
                             "non" in spec["ops"] and "complex64" in spec["value_dtypes"])
            for backend in ("metax", "mthreads", "ascend"):
                self.assertNotIn(alg, policy.list_algorithms(backend=backend))
        with self.assertRaises(ValueError):
            policy.algorithm_spec("auto")
        with self.assertRaises(ValueError):
            policy.normalize_alg("compare")

    def test_all_dtype_ops_and_precision_requirements(self):
        no_fp64 = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, False, True, True, scan=True, fp32_atomic=True, fp64_atomic=True, int32_atomic=True)
        for alg in policy.ALGORITHMS:
            for dtype in policy.algorithm_spec(alg)["value_dtypes"]:
                for op in policy.algorithm_spec(alg)["ops"]:
                    policy.validate_support(alg, op, dtype, "int32", "int64", self.cuda)
            spec = policy.algorithm_spec(alg)
            self.assertEqual(spec["compute_dtype_by_input"]["complex64"], "complex64")
            self.assertEqual(spec["compute_dtype_by_input"]["float16"], "float32")
        for alg in policy.NEW_ALGORITHMS:
            policy.resolve_config(alg, no_fp64)
            op = policy.algorithm_spec(alg)["ops"][0]
            for dtype in ("float16", "bfloat16", "complex64"):
                if dtype in policy.algorithm_spec(alg)["value_dtypes"]:
                    policy.validate_support(alg, op, dtype, "int64", "int32", no_fp64)
            for dtype in ("float32", "float64", "complex128"):
                if dtype not in policy.algorithm_spec(alg)["value_dtypes"]:
                    continue
                with self.assertRaisesRegex(NotImplementedError, "FP64"):
                    policy.validate_support(
                        alg, op, dtype, "int64", "int32", no_fp64
                    )

    def test_backend_profiles_and_mixed_indices(self):
        for caps, rows in ((self.cuda, 8), (self.hip, 16)):
            config, source = policy.resolve_config("row_adaptive_split", caps)
            self.assertEqual(config["row_tile"]["rows_per_program"], rows)
            self.assertEqual(config["row_split_reduce"]["reduce_block_size"], 256)
            self.assertIn(caps.backend, source)
            for col in ("int32", "int64"):
                for ptr in ("int32", "int64"):
                    policy.validate_support(
                        "row_tile", "non", "float64", col, ptr, caps
                    )

    def test_unknown_capabilities_fail_closed(self):
        with self.assertRaises(NotImplementedError):
            policy.validate_support(
                "row_vector",
                "non",
                "float32",
                "int32",
                "int64",
                policy.BackendCaps("cuda"),
            )
        for backend in ("metax", "mthreads", "ascend"):
            with self.assertRaises(NotImplementedError):
                policy.resolve_config("row_tile", policy.BackendCaps(backend))
            policy.validate_support(
                "legacy_rowpar",
                "conj",
                "complex128",
                "int64",
                "int32",
                policy.BackendCaps(backend),
            )

    def test_invalid_explicit_config(self):
        for bad in (
            {"bad": 1},
            {"row_tile": {"lanes_per_row": 3}},
            {"row_vector": {"num_warps": 64}},
            {"short_row_threshold": 1024},
            {"row_split_reduce": {"reduce_block_size": 1}},
            {"row_vector": {"block_nnz": True}},
            {"row_tile": {"lanes_per_row": 64}},
        ):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                policy.resolve_config("row_tile", self.cuda, bad)
        with self.assertRaises(ValueError):
            policy.resolve_config(
                "row_tile", self.hip, {"row_vector": {"num_warps": 16}}
            )

    def test_configuration_is_copied_and_fixed(self):
        override = {"row_vector": {"block_nnz": 64}}
        config, _ = policy.resolve_config("row_vector", self.cuda, override)
        override["row_vector"]["block_nnz"] = 256
        self.assertEqual(config["row_vector"]["block_nnz"], 64)
        policy.assert_route_match(
            "row_vector",
            config,
            config={"row_vector": {"block_nnz": 64}},
            caps=self.cuda,
        )
        with self.assertRaises(ValueError):
            policy.assert_route_match("row_vector", config, "row_tile")
        with self.assertRaises(ValueError):
            policy.assert_route_match(
                "row_vector", config, config=override, caps=self.cuda
            )

    def test_fallback_is_narrow(self):
        self.assertTrue(
            policy.is_index_compatibility_error(
                RuntimeError("unsupported int64 indices")
            )
        )
        for message in (
            "CUDA out of memory",
            "illegal memory access int64",
            "int64 launch failed",
            "unsupported fp64",
        ):
            self.assertFalse(policy.is_index_compatibility_error(RuntimeError(message)))

    def test_bad_builtin_profile_is_rejected_and_recorded(self):
        with patch.dict(
            policy.ARCH_PROFILES, {("cuda", "80"): {"row_vector": {"num_warps": 128}}}
        ):
            config, source, rejections = policy.resolve_config(
                "row_vector", self.cuda, return_rejections=True
            )
        self.assertEqual(config["row_vector"]["num_warps"], 2)
        self.assertEqual(source, "cuda:conservative-v1")
        self.assertEqual(rejections[0]["profile"], "cuda:80")
        limited = policy.BackendCaps("rocm", "test", "hip", 64, 64, True, True, True)
        config, source = policy.resolve_config("row_tile", limited)
        self.assertEqual(config["row_split_reduce"]["reduce_num_warps"], 1)
        self.assertEqual(source, "rocm:resource-conservative-v1:wave64-row-tile-v1")
        with self.assertRaises(ValueError):
            policy.resolve_config("row_tile", limited, {"row_vector": {"num_warps": 2}})


def runtime_namespace():
    """Execute the real Python orchestration functions with an instrumented backend.

    Only imports and JIT kernels are excluded; decisions/timing are production code.
    """
    names = {
        "flagsparse_spmv_csr_run",
        "flagsparse_spmv_csr",
        "_spmv_phase",
        "_execute_spmv_route",
        "_execute_spmv_route_with_fallback",
        "_spmv_execution_matrix",
        "_spmv_transpose_scatter_enabled",
    }
    tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]

    class Prepared:
        def __init__(self):
            self.alg = self.alg_requested = "row_adaptive_split"
            self.op, self.transpose, self.n_rows = 0, False, 3
            self.non_gather_plan = None
            self.shape = (3, 4)
            self.backend_caps = policy.BackendCaps(
                "cuda", "80", "cuda", 32, 1024, True, True, True
            )
            self.config, self.config_source = policy.resolve_config(
                self.alg, self.backend_caps
            )
            self.config_rejections = []
            self.data = types.SimpleNamespace(
                dtype="float32", device="cuda", is_conj=lambda: False, numel=lambda: 7
            )
            self.kernel_indices = types.SimpleNamespace(dtype="int64")
            self.kernel_indptr = types.SimpleNamespace(dtype="int32")
            self._baseline_compute_dtype = "float64"
            self.index_fallback_policy = "auto"
            self.index_fallback_applied, self.index_fallback_reason = False, None

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 7.0

    package = types.ModuleType("_csr_policy_runtime")
    kernels = types.SimpleNamespace(
        build_plan=Mock(side_effect=lambda *args: object()),
        compute=Mock(side_effect=lambda p, x, y, *args: y),
        uses_native_rocm_fp32_accumulation=Mock(return_value=False),
    )
    package._spmv_csr_kernels = kernels
    sys.modules[package.__name__] = package
    mixed = types.ModuleType(package.__name__ + ".mixed_spmx")
    mixed.validate_registered_output_alias = Mock()
    mixed.resolve_registered_types = lambda a_dtype, rhs_dtype, **kwargs: {"output_dtype": a_dtype}
    sys.modules[mixed.__name__] = mixed
    env = {
        "__package__": package.__name__,
        "_csr_config": policy,
        "_CUDA_CSR_ENABLED": False,
        "_mixed_spmx": mixed,
        "copy": copy,
        "deepcopy": deepcopy,
        "asdict": asdict,
        "PreparedCsrSpmv": Prepared,
        "SPMV_CSR_NEW_ALGORITHMS": policy.NEW_ALGORITHMS,
        "torch": types.SimpleNamespace(empty=Mock(return_value=object())),
        "_ACCEL": types.SimpleNamespace(Event=Event, synchronize=lambda: None),
        "_spmv_device_context": lambda device: nullcontext(),
        "_validate_spmv_x": lambda x, p: x,
        "_spmv_check_output": lambda *a: None,
        "get_spmv_csr_algorithm_spec": policy.algorithm_spec,
        "_normalize_spmv_op": lambda op, transpose=False: (
            {"non": 0, "trans": 1, "conj": 2}.get(op, op)
            if op is not None
            else int(transpose)
        ),
        "_spmv_op_transposes": lambda op: op in (1, 2),
        "_spmv_csr_default_backend": lambda: "rowpar",
        "_spmv_uses_int64_indices": lambda p: True,
        "_is_ascend_runtime": lambda: False,
        "_is_rocm_runtime": lambda: False,
    }
    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]), str(SOURCE / "spmv_csr.py"), "exec"
        ),
        env,
    )
    return env, Prepared(), kernels


def runtime_tensor():
    """Minimal tensor surface used by the current prepared/mixed type contract."""
    tensor = types.SimpleNamespace(dtype="float32", device="cuda")
    tensor.resolve_conj = lambda: tensor
    tensor.contiguous = lambda: tensor
    return tensor


class RuntimePolicy(unittest.TestCase):
    def test_each_run_builds_plan_and_diagnostics_are_separate(self):
        env, p, kernels = runtime_namespace()
        run = env["flagsparse_spmv_csr_run"]
        _, plain = run(p, runtime_tensor(), return_meta=True)
        self.assertEqual(kernels.build_plan.call_count, 1)
        _, detailed = run(p, runtime_tensor(), return_meta=True, timing=True)
        self.assertEqual(kernels.build_plan.call_count, 3)
        self.assertEqual(kernels.compute.call_count, 3)
        self.assertEqual(plain["ms"], detailed["ms"])
        self.assertEqual(
            detailed["ms"], detailed["process_cpu_ms"] + detailed["gpu_ms"]
        )
        self.assertNotEqual(
            detailed["ms"], detailed["process_gpu_ms"] + detailed["compute_ms"]
        )
        self.assertEqual(detailed["compute_dtype"], "float64")
        self.assertEqual(detailed["alg_resolved"], p.alg)

    def test_row_routes_have_no_plan_and_out_is_forwarded(self):
        env, p, kernels = runtime_namespace()
        p.alg = p.alg_requested = "row_tile"
        out = object()
        result, meta = env["flagsparse_spmv_csr_run"](
            p, runtime_tensor(), out=out, return_meta=True, timing=True
        )
        self.assertIs(result, out)
        kernels.build_plan.assert_not_called()
        self.assertEqual(meta["process_gpu_ms"], 0)

    def test_prepared_and_legacy_argument_conflicts(self):
        env, p, _ = runtime_namespace()
        for kw in (
            {"op": "trans"},
            {"alg": "row_tile"},
            {"config": {"short_row_threshold": 16}},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                env["flagsparse_spmv_csr_run"](p, runtime_tensor(), **kw)
        for kw in (
            {"alg": "row_tile", "use_opt": True},
            {"use_opt": False},
            {"transpose": True},
            {"shape": (9, 9)},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                env["flagsparse_spmv_csr"](prepared=p, x=runtime_tensor(), **kw)

    def test_unrelated_errors_are_never_retried(self):
        env, p, kernels = runtime_namespace()
        kernels.compute.side_effect = RuntimeError("out of memory")
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            env["flagsparse_spmv_csr_run"](p, runtime_tensor())
        self.assertEqual(kernels.compute.call_count, 1)


def native_fp32_predicate():
    """The production ROCm FP32-accumulation predicate, without GPU imports."""
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "uses_native_rocm_fp32_accumulation"
    ]
    torch = types.SimpleNamespace(float32="float32", float64="float64")
    env = {"torch": torch}
    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]),
            str(SOURCE / "_spmv_csr_kernels.py"),
            "exec",
        ),
        env,
    )
    return env["uses_native_rocm_fp32_accumulation"]


class RocmFp32AccumulationPolicy(unittest.TestCase):
    """auto.mtx's 37-nnz rows broke FP32 on DCU while the limit was 8192.

    Native FP32 accumulation is only accurate enough for rows of at most 32
    non-zeros; nothing pinned the old 8192 limit, so it went unnoticed.
    """

    def setUp(self):
        self.allowed = native_fp32_predicate()

    def prepared(self, max_row_nnz, dtype="float32", backend="rocm"):
        caps = types.SimpleNamespace(backend=backend)
        return types.SimpleNamespace(
            data=types.SimpleNamespace(dtype=dtype),
            backend_caps=caps,
            max_row_nnz=max_row_nnz,
        )

    def test_row_length_boundary(self):
        self.assertTrue(self.allowed(self.prepared(0)))
        self.assertTrue(self.allowed(self.prepared(32)))
        self.assertFalse(self.allowed(self.prepared(33)))
        self.assertFalse(self.allowed(self.prepared(37)))  # auto.mtx
        self.assertFalse(self.allowed(self.prepared(8192)))

    def test_only_rocm_fp32_accumulates_natively(self):
        for backend in ("cuda", "metax", "mthreads", "ascend", None):
            self.assertFalse(self.allowed(self.prepared(1, backend=backend)))
        self.assertFalse(self.allowed(self.prepared(1, dtype="float64")))
        caps_less = self.prepared(1)
        caps_less.backend_caps = None
        self.assertFalse(self.allowed(caps_less))

    def test_production_and_benchmark_share_the_predicate(self):
        kernels = (SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8")
        bench = (SOURCE / "_spmv_csr_benchmark.py").read_text(encoding="utf-8")
        tree = ast.parse(kernels)
        compute = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute")
        predicate = next(n.value for n in compute.body if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "native_rocm_fp32" for t in n.targets))
        # Both subgroup reductions keep their documented FP64 policy.
        self.assertEqual(ast.unparse(predicate),
                         "alg not in ('row_subgroup_stream', 'csr_subgroup_pair_mixed') and "
                         "uses_native_rocm_fp32_accumulation(prepared)")
        self.assertIn("kernels.uses_native_rocm_fp32_accumulation(prepared)", bench)
        self.assertNotIn("max_row_nnz <= 8192", kernels)
        self.assertNotIn("tl.float32 if prepared.data.dtype == torch.float32", bench)


class IntegrationPolicy(unittest.TestCase):
    def test_cli_aliases_and_csv_fields(self):
        from tests.test_spmv_csr import FIELDS, parser

        args = parser().parse_args(
            [
                "--synthetic",
                "--dtype",
                "float64",
                "--index-dtype",
                "int64",
                "--csv",
                "result.csv",
                "--no-cusparse",
                "--timing",
            ]
        )
        self.assertEqual(args.dtypes, "float64")
        self.assertEqual(args.index_dtypes, "int64")
        self.assertEqual(args.csv_csr, "result.csv")
        self.assertTrue(args.no_vendor and args.timing)
        self.assertEqual(len(FIELDS), len(set(FIELDS)))
        for key in (
            "vendor_ms",
            "speedup_vs_vendor",
            "config",
            "alg_resolved",
            "ms",
            "gpu_ms",
        ):
            self.assertIn(key, FIELDS)
        self.assertNotIn("cu_ms", FIELDS)

    def test_single_accuracy_module_and_static_support(self):
        import ops_support

        paths = list((ROOT / "tests").rglob("test_spmv_csr_accuracy.py"))
        self.assertEqual(paths, [ROOT / "tests/pytest/test_spmv_csr_accuracy.py"])
        rows = ops_support.build_rows(SOURCE)
        for alg in policy.NEW_ALGORITHMS:
            cases = [row for row in rows if row["route"] == alg]
            spec = policy.algorithm_spec(alg)
            self.assertEqual(len(cases), len(spec["value_dtypes"]) * len(spec["index_dtypes"]) * len(spec["ops"]))
            self.assertEqual({row["op"] for row in cases}, set(spec["ops"]))
            self.assertEqual({row["status"] for row in cases}, {"UNVERIFIED"})
        tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
        declaration = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == "SPMV_CSR_NEW_ALGORITHMS" for t in n.targets))
        self.assertEqual(set(ast.literal_eval(declaration)), set(policy.NEW_ALGORITHMS))

    def test_runner_preserves_algorithm_identity_and_latency(self):
        import run_flagsparse_pytest as runner

        row = dict(
            matrix="same.mtx",
            dtype="float32",
            index_dtype="int32",
            indptr_dtype="int64",
            alg_resolved="row_tile",
            op="non",
            vendor_ms="3",
            ms="2",
            speedup_vs_vendor="1.5",
        )
        detail = runner._benchmark_json_detail(row, 0)
        self.assertEqual(detail["latency_base"], 3)
        self.assertEqual(detail["latency"], 2)
        self.assertEqual(detail["speedup"], 1.5)
        other = runner._row_shape(dict(row, alg_resolved="row_vector"), 1)
        self.assertNotEqual(detail["shape_detail"], other)


if __name__ == "__main__":
    unittest.main()


def test_stream_configuration_uses_shape_only_and_preserves_explicit_values():
    caps = policy.BackendCaps("rocm", "gfx936", "hip", 64, 1024, True, True, True)
    cfg, _ = policy.resolve_config("row_subgroup_stream", caps, mean_row_nnz=3)
    assert cfg["row_subgroup_stream"]["lanes_per_row"] == 2
    assert cfg["row_subgroup_stream"]["rows_per_program"] == 64
    cfg, _ = policy.resolve_config("row_subgroup_stream", caps,
        {"row_subgroup_stream": {"lanes_per_row": 8, "row_tiles_per_program": 2}}, mean_row_nnz=3)
    assert cfg["row_subgroup_stream"]["lanes_per_row"] == 8
    assert cfg["row_subgroup_stream"]["row_tiles_per_program"] == 2


def _extension_policies():
    # Import only pure Python policy sources; never initialize torch or a driver.
    package = types.ModuleType("_migrated_policy_tests")
    package.__path__ = [str(SOURCE)]
    sys.modules[package.__name__] = package
    result = []
    for filename in ("_spmm_csr_config", "_spmx_column_config"):
        name = f"{package.__name__}.{filename}"
        spec = importlib.util.spec_from_file_location(name, SOURCE / f"{filename}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        if filename == "_spmm_csr_config":
            module.set_known_backends(("cuda", "rocm", "iluvatar"))
        result.append(module)
    return result


def test_migrated_policies_validate_capabilities_and_workspace():
    csr, column = _extension_policies()
    caps = csr.BackendCaps("rocm", "hip", "gfx936", 64, 1024, (1, 2, 4, 8),
                           True, True, True, True, True, True, True)
    for load in (1, 4, 8):
        cfg, _ = csr.resolve_config("csr_row_panel", "float16", 33, "row", caps,
                                    {"panel_load_nnz": load})
        assert cfg["panel_load_nnz"] == load
    for mode in ("compact", "fixed"):
        cfg, _ = csr.resolve_config("csr_nnz_panel_reduce", "bfloat16", 33, "col", caps,
                                    {"plan_mode": mode})
        assert cfg["plan_mode"] == mode
    for algorithm, override in (
        ("csr_row_panel", {"panel_load_nnz": 2}),
        ("csr_row_tile", {"panel_load_nnz": 4}),
        ("csr_row_panel", {"plan_mode": "fixed"}),
        ("csr_nnz_panel_reduce", {"plan_mode": "bad"}),
        ("csr_nnz_panel_reduce", {"plan_mode": "fixed", "reduce_block_size": 2}),
    ):
        with unittest.TestCase().assertRaises(ValueError):
            csr.resolve_config(algorithm, "float16", 33, "row", caps, override)
    for alg in csr.NEW_ALGORITHMS:
        if alg == "csr_shared_multipanel":
            # This independently tested shared/register route has no global
            # split descriptor workspace and a separate reviewed package gate.
            continue
        cfg, info = csr.resolve_config(alg, "float16" if alg in ("csr_nnz_panel_reduce", "csr_panel_staged_mixed") else "complex128", 33, "col", caps)
        assert info["backend_caps"]["backend"] == "rocm"
        assert cfg["workspace_bytes"] == 256 * 1024 * 1024
        assert csr.algorithm_spec(alg)["validation"] == "unverified"
        wave, capacity = csr.workspace_geometry(33, 16, cfg)
        assert 3 * wave * capacity * 16 <= cfg["workspace_bytes"]
    for alg in column.COO_ALGORITHMS:
        if alg in column.COO_OWNER_ALGORITHMS:
            with unittest.TestCase().assertRaises(csr.BackendCapabilityUnavailable):
                column.resolve_coo_config(alg, "float64", caps)
            continue
        cfg, _ = column.resolve_coo_config(alg, "float16" if alg in column.COO_MIXED_ALGORITHMS else "float64", caps)
        assert cfg["num_warps"] in caps.legal_num_warps
    for alg, ops in column.CSC_ALGORITHMS.items():
        cfg, _ = column.resolve_csc_config(alg, "bfloat16" if alg in column.CSC_MIXED_ALGORITHMS else "complex128", 7, caps, op=ops[0],
                                             kind="spmv" if alg in ("csc_col_scalar_bound", "csc_col_scalar_tail_reduce") else "spmm")
        assert cfg["num_warps"] in caps.legal_num_warps
    with unittest.TestCase().assertRaises(NotImplementedError):
        csr.resolve_config("csr_row_panel", "float32", 7, "row", csr.BackendCaps("unknown"))
    with unittest.TestCase().assertRaises(ValueError):
        column.resolve_coo_config("coo_segmented_stream_atomic", "float32", caps, {"blocks_per_program": 3})
    with unittest.TestCase().assertRaises(ValueError):
        column.resolve_csc_config("csc_col_vector", "float32", 1, caps, {"num_warps": 3}, op="trans")


def test_split_config_does_not_require_adaptive_threshold_order():
    csr, _ = _extension_policies()
    csr.set_known_backends(("rocm",))
    caps = csr.BackendCaps("rocm", "hip", "gfx936", 64, 1024, (1, 2, 4, 8),
                           True, True, True, True, True, True, True)
    cfg, _ = csr.resolve_config("csr_split_nnz_reduce", "float16", 7, "row", caps,
                                {"segment_nnz": 8, "reduce_block_size": 2, "workspace_bytes": 256})
    assert cfg["segment_nnz"] == 8
    with unittest.TestCase().assertRaises(ValueError):
        csr.resolve_config("csr_adaptive_tile_split", "float16", 7, "row", caps,
                           {"segment_nnz": 8})


def test_independent_mixed_configuration_contracts():
    csr, column = _extension_policies()
    caps = csr.BackendCaps("rocm", "hip", "gfx936", 64, 1024, (1, 2, 4, 8),
                           True, True, True, True, True, True, True)
    check = unittest.TestCase()
    for load in (1, 4, 8):
        for accumulators in (1, 2, 4):
            for stage in ("storage", "compute"):
                cfg, _ = csr.resolve_config("csr_panel_staged_mixed", "float16", 33, "row", caps,
                    {"panel_load_nnz": load, "panel_accumulators": accumulators, "value_stage": stage})
                assert cfg["panel_load_nnz"] == load and cfg["value_stage"] == stage
                column.resolve_csc_config("csc_panel_staged_mixed", "bfloat16", 33, caps,
                    {"panel_load_nnz": load, "panel_accumulators": accumulators, "value_stage": stage}, op="trans")
    for alg in column.COO_MIXED_ALGORITHMS:
        for prefetch in (1, 2):
            for blocks in (1, 2, 4, 8):
                if blocks % prefetch:
                    with check.assertRaises(ValueError):
                        column.resolve_coo_config(alg, "float16", caps,
                            {"prefetch_blocks": prefetch, "blocks_per_program": blocks})
                else:
                    column.resolve_coo_config(alg, "float16", caps,
                        {"prefetch_blocks": prefetch, "blocks_per_program": blocks})
        with check.assertRaises(TypeError):
            column.resolve_coo_config(alg, "float32", caps)
    for alg in column.CSC_MIXED_ALGORITHMS:
        with check.assertRaises(ValueError):
            column.resolve_csc_config(alg, "float16", 7, caps, op="non")
        with check.assertRaises(TypeError):
            column.resolve_csc_config(alg, "float32", 7, caps, op="trans")
    for alg in ("csr_row_panel", "csr_panel_staged_mixed"):
        with check.assertRaises(ValueError):
            csr.resolve_config(alg, "float16", 7, "row", caps, {"value_stage": "invalid"})
    with check.assertRaises(ValueError):
        column.resolve_coo_config("coo_segmented_stream_atomic", "float16", caps, {"prefetch_blocks": 2})
    with check.assertRaises(ValueError):
        column.resolve_csc_config("csc_col_panel", "float16", 7, caps, {"value_stage": "storage"}, op="trans")
    pcaps = policy.BackendCaps("rocm", "gfx936", "hip", 64, 1024, True, True, True)
    for chunks in (1, 2):
        cfg, _ = policy.resolve_config("csr_subgroup_pair_mixed", pcaps,
            {"csr_subgroup_pair_mixed": {"prefetch_chunks": chunks}})
        assert cfg["csr_subgroup_pair_mixed"]["prefetch_chunks"] == chunks
    with check.assertRaises(ValueError):
        policy.resolve_config("row_subgroup_stream", pcaps, {"csr_subgroup_pair_mixed": {"prefetch_chunks": 2}})
    assert policy.algorithm_spec("csr_subgroup_pair_mixed")["value_dtypes"] == ("float16", "bfloat16", "float32", "float64")


def test_independent_mixed_kernels_are_distinct_and_native():
    expected = {
        "_spmv_csr_kernels.py": ("subgroup_pair_mixed_kernel",),
        "_spmm_csr_kernels.py": ("panel_staged_mixed_kernel",),
        "spmv_coo.py": ("_coo_prefetch_mixed_kernel",),
        "spmv_csc.py": ("_csc_subgroup_pair_mixed_kernel", "_csc_panel_staged_mixed_kernel"),
    }
    for filename, names in expected.items():
        tree = ast.parse((SOURCE / filename).read_text(encoding="utf-8"))
        for name in names:
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            calls = {n.func.id for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            assert not calls & {"row_panel_kernel", "row_subgroup_stream_kernel", "_coo_stream_panel_kernel", "flagsparse_spmv_csr", "flagsparse_spmm_csr"}
            for loop in ast.walk(function):
                if isinstance(loop, ast.For):
                    assert not any(isinstance(n, ast.AnnAssign) for n in ast.walk(loop))


def test_generic_p1_config_and_capabilities():
    import pytest
    from dataclasses import replace

    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True, scan=True, fp32_atomic=True, fp64_atomic=True, int32_atomic=True)
    alg = "csr_rowgroup_stream_reduce"
    cfg, _ = policy.resolve_config(alg, caps)
    assert cfg == dict(rows_per_program=16, block_nnz=128, num_warps=4, num_stages=1)
    for dtype in policy.VALUE_DTYPES:
        policy.validate_support(alg, "conj", dtype, "int64", "int32", caps)
    for bad in ({"rows_per_program": 3}, {"block_nnz": 32}, {"atomic_mode": "all"}, {"num_stages": 2}):
        with pytest.raises(ValueError):
            policy.resolve_config(alg, caps, bad)
    with pytest.raises(policy.BackendCapabilityUnavailable):
        policy.resolve_config(alg, replace(caps, scan=False))
    csr, _ = _extension_policies()
    pcaps = csr.BackendCaps("cuda", "cuda", "80", 32, 1024, (1, 2, 4, 8),
                            True, True, True, True, True, True, True)
    name = "csr_nnz_segment_panel_atomic"
    for dtype in csr.DTYPES:
        cfg, _ = csr.resolve_config(name, dtype, 7, "row", pcaps)
        assert cfg["block_n"] == 8
        assert cfg["atomic_mode"] == "boundary"
    for bad in ({"atomic_mode": "invalid"}, {"block_nnz": 16}, {"panel_load_nnz": 4}):
        with pytest.raises(ValueError):
            csr.resolve_config(name, "float32", 32, "row", pcaps, bad)
    for field, dtype in (("scan", "float32"), ("fp32_atomic", "complex64"), ("fp64_atomic", "complex128")):
        with pytest.raises(csr.BackendCapabilityUnavailable):
            csr.resolve_config(name, dtype, 32, "row", replace(pcaps, **{field: None}))


def test_nnz_owner_search_has_explicit_block_shape():
    tree = ast.parse((SOURCE / "_spmm_csr_kernels.py").read_text(encoding="utf-8"))
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_nnz_owner")
    assert helper.args.args[-1].arg == "WIDTH"
    assert not any(isinstance(n, ast.Attribute) and n.attr in ("shape", "reshape")
                   for n in ast.walk(helper))
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "nnz_segment_panel_atomic_kernel")
    calls = [n for n in ast.walk(kernel) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "_nnz_owner"]
    assert len(calls) == 3
    assert sum(isinstance(n.args[-1], ast.Constant) and n.args[-1].value == 1 for n in calls) == 2
    assert sum(isinstance(n.args[-1], ast.Name) and n.args[-1].id == "T" for n in calls) == 1


def test_csr_spmm_benchmark_uses_four_field_reference_contract():
    tree = ast.parse((ROOT / "tests/test_spmm_csr.py").read_text(encoding="utf-8"))
    assignments = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                   and n.value.func.id == "_build_pytorch_reference"]
    assert len(assignments) == 1
    assert isinstance(assignments[0].targets[0], ast.Tuple)
    assert len(assignments[0].targets[0].elts) == 4


def test_csr_scalar_arguments_use_specialization_safe_casts():
    # Unity dimensions/strides can specialize to Python ints, not tl.tensor.
    cases = {
        "_spmv_csr_kernels.py": {"row_refill_kernel": {"XS", "YS"}},
        "_spmv_csr_transpose.py": {
            "_sharded_scatter": {"XS", "ZS", "N"},
            "_sharded_finish": {"YS", "N"},
        },
        "_spmm_csr_kernels.py": {"nnz_segment_panel_atomic_kernel": {"M"}},
    }
    for filename, functions in cases.items():
        tree = ast.parse((SOURCE / filename).read_text(encoding="utf-8"))
        for name, scalars in functions.items():
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            for node in ast.walk(function):
                assert not (isinstance(node, ast.Attribute) and node.attr == "to"
                            and isinstance(node.value, ast.Name) and node.value.id in scalars), (filename, name)
            casted = {node.args[0].id for node in ast.walk(function)
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and isinstance(node.func.value, ast.Name) and node.func.value.id == "tl"
                      and node.func.attr == "cast" and node.args
                      and isinstance(node.args[0], ast.Name)}
            assert scalars <= casted, (filename, name)


def test_short_row_specs_and_configuration_isolation():
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True)
    for alg, rows in (("csr_row_scalar_strip", 64), ("csr_row_static_tile", 8), ("csr_row_scalar_bound", 64), ("csr_row_scalar_tail_reduce", 64)):
        cfg, _ = policy.resolve_config(alg, caps)
        assert cfg["rows_per_program"] == rows
        assert cfg["num_warps"] == 2 and cfg["num_stages"] == 1
        spec = policy.algorithm_spec(alg)
        assert spec["ops"] == ("non",) and not spec["runtime_process_ops"]
        assert spec["compute_dtype_by_input"]["float32"] == "float64"
        for dtype in policy.VALUE_DTYPES:
            policy.validate_support(alg, "non", dtype, "int64", "int32", caps)
        assert alg in policy.list_algorithms("non", "float16", "cuda")
        assert alg not in policy.list_algorithms("trans", "float16", "cuda")
        with unittest.TestCase().assertRaises(NotImplementedError):
            policy.validate_support(alg, "trans", "float16", "int32", "int32", caps)
        for invalid in ({"num_stages": 2}, {"num_warps": 3}, {"rows_per_program": True},
                        {"rows_per_program": 3}, {"output_shards": 2},
                        {"row_vector": {"block_nnz": 128}}):
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(alg, caps, invalid)
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.resolve_config(alg, policy.BackendCaps("unknown"))
    with unittest.TestCase().assertRaises(ValueError):
        policy.resolve_config("csr_row_scalar_strip", caps, {"block_nnz": 16})
    for k in (8, 16, 32, 64):
        cfg, _ = policy.resolve_config("csr_row_static_tile", caps, {"block_nnz": k})
        assert cfg["block_nnz"] == k


def test_longrow_queue_capacity_and_capabilities():
    from dataclasses import replace
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                              scan=True, fp32_atomic=True, fp64_atomic=True, int32_atomic=True)
    alg = "csr_longrow_queue_atomic"
    cfg, _ = policy.resolve_config(alg, caps)
    assert policy.algorithm_spec(alg)["ops"] == ("non",)
    for dtype in policy.VALUE_DTYPES:
        policy.validate_support(alg, "non", dtype, "int64", "int32", caps)
    for field in ("scan", "int32_atomic", "fp64_atomic"):
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support(alg, "non", "float32", "int32", "int64", replace(caps, **{field: None}))
    for bad in ({"long_row_threshold": 3}, {"segment_nnz": 64}, {"num_stages": 2},
                {"worker_programs": 0}, {"worker_programs": 31}, {"rows_per_program": 32},
                {"workspace_limit_bytes": True}, {"output_shards": 2}):
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config(alg, caps, bad)
    for lengths in ([], [0, 1, 1024], [1025] * 17, [8193], [0, 1025, 8193, 1]):
        capacity = policy.longrow_queue_capacity(len(lengths), sum(lengths), cfg, 8, 2)
        long = [n for n in lengths if n > cfg["long_row_threshold"]]
        jobs = sum((n + cfg["segment_nnz"] - 1) // cfg["segment_nnz"] for n in long)
        assert len(long) <= capacity["long_row_capacity"] and jobs <= capacity["job_capacity"]
        assert capacity["workspace_peak_bytes"] == capacity["descriptor_bytes"] + capacity["numeric_workspace_bytes"]
    with unittest.TestCase().assertRaisesRegex(ValueError, "workspace"):
        policy.longrow_queue_capacity(1, 8193, dict(cfg, workspace_limit_bytes=1), 8, 2)
    with unittest.TestCase().assertRaisesRegex(ValueError, "int32"):
        policy.longrow_queue_capacity(1 << 31, 1 << 50, dict(cfg, workspace_limit_bytes=1 << 62), 4, 1)


def test_native_column_scalar_configuration():
    csr, column = _extension_policies()
    caps = csr.BackendCaps("cuda", "cuda", "80", 32, 1024, (1, 2, 4, 8),
                          True, True, True, True, True, True, True)
    for dtype in csr.DTYPES:
        for op in ("trans", "conj"):
            cfg, _ = column.resolve_csc_config("csc_col_scalar_bound", dtype, 1, caps, op=op, kind="spmv")
            assert cfg == dict(columns_per_program=64, num_warps=2, num_stages=1)
    for invalid in ({"block_nnz": 16}, {"columns_per_program": 16}, {"num_stages": 2}):
        with unittest.TestCase().assertRaises(ValueError):
            column.resolve_csc_config("csc_col_scalar_bound", "float32", 1, caps, invalid, op="trans", kind="spmv")
    with unittest.TestCase().assertRaises(ValueError):
        column.resolve_csc_config("csc_col_scalar_bound", "float32", 1, caps, op="non", kind="spmv")


def test_queue_has_ordered_launches_and_no_host_count_readback():
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    host = functions["run_longrow_queue"]
    calls = {n.func.attr for n in ast.walk(host) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not calls & {"item", "tolist", "nonzero", "argsort", "cumsum", "repeat_interleave"}
    for name in ("row_scalar_bound_kernel",):
        assert not any(isinstance(n, ast.While) for n in ast.walk(functions[name]))
        assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and n.func.attr == "atomic_add" for n in ast.walk(functions[name]))
    consumer = functions["longrow_consumer_kernel"]
    assert "OWNERS" not in {arg.arg for arg in consumer.args.args}
    assert "row_scalar_bound_kernel" in functions


def test_scalar_tail_configuration_contract():
    caps = policy.BackendCaps("rocm", "gfx936", "hip", 64, 1024, True, True, True)
    for steps in (0, 4, 8, 16, 32):
        for width in (8, 16, 32, 64):
            cfg, _ = policy.resolve_config("csr_row_scalar_tail_reduce", caps,
                                           {"scalar_steps": steps, "block_nnz": width})
            assert cfg["scalar_steps"] == steps and cfg["block_nnz"] == width
    for invalid in ({"scalar_steps": -1}, {"scalar_steps": True}, {"scalar_steps": 3},
                    {"block_nnz": 128}, {"segment_nnz": 1024}):
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config("csr_row_scalar_tail_reduce", caps, invalid)
    with unittest.TestCase().assertRaises(ValueError):
        policy.resolve_config("csr_row_scalar_bound", caps, {"scalar_steps": 8})
    csr, column = _extension_policies()
    csc_caps = csr.BackendCaps("cuda", "cuda", "80", 32, 1024, (1, 2, 4, 8),
                              True, True, True, True, True, True, True)
    for dtype in csr.DTYPES:
        for op in ("trans", "conj"):
            cfg, _ = column.resolve_csc_config("csc_col_scalar_tail_reduce", dtype, 1, csc_caps,
                                               {"scalar_steps": 0}, op=op, kind="spmv")
            assert cfg["scalar_steps"] == 0 and cfg["columns_per_program"] == 64
    for invalid in ({"scalar_steps": True}, {"scalar_steps": 3}, {"block_nnz": 128}):
        with unittest.TestCase().assertRaises(ValueError):
            column.resolve_csc_config("csc_col_scalar_tail_reduce", "float32", 1, csc_caps,
                                      invalid, op="trans", kind="spmv")
    for op, kind in (("non", "spmv"), ("trans", "spmm")):
        with unittest.TestCase().assertRaises(ValueError):
            column.resolve_csc_config("csc_col_scalar_tail_reduce", "float32", 1, csc_caps, op=op, kind=kind)


def test_scalar_tail_kernels_keep_native_single_program_ownership():
    for filename, name in (("_spmv_csr_kernels.py", "row_scalar_tail_reduce_kernel"),
                           ("spmv_csc.py", "_csc_col_scalar_tail_reduce_kernel")):
        tree = ast.parse((SOURCE / filename).read_text(encoding="utf-8"))
        kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        calls = [n.func.attr for n in ast.walk(kernel) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        assert "atomic_add" not in calls and "cumsum" not in calls
        assert calls.count("max") == 1
        assert "sum" in calls


def test_column_partition_policy_and_workspace():
    csr, column = _extension_policies()
    caps = csr.BackendCaps("cuda", "cuda", "80", 32, 1024, (1, 2, 4, 8),
                          True, True, True, True, True, True, True)
    alg = "csc_col_partition_panel_atomic"
    for dtype in csr.DTYPES:
        cfg, _ = column.resolve_csc_config(alg, dtype, 33, caps)
        assert cfg["segments_per_column"] == 2 and cfg["output_shards"] == 1
        assert cfg["block_n"] == (8 if dtype == "complex128" else 16)
    for s in (1, 2, 4):
        for h in (1, 2, 4):
            cfg, _ = column.resolve_csc_config(alg, "float16", 7, caps,
                {"segments_per_column": s, "output_shards": h, "workspace_bytes": 101})
            assert cfg["workspace_bytes"] == 101 and cfg["block_n"] == 8
    for invalid in ({"segments_per_column": 3}, {"output_shards": 8},
                    {"workspace_bytes": 0}, {"workspace_bytes": True},
                    {"block_nnz": 8}, {"columns_per_program": 4}, {"num_stages": 2}):
        with unittest.TestCase().assertRaises(ValueError):
            column.resolve_csc_config(alg, "float16", 7, caps, invalid)
    with unittest.TestCase().assertRaises(ValueError):
        column.resolve_csc_config(alg, "float16", 7, caps, op="trans")
    with unittest.TestCase().assertRaises(ValueError):
        column.resolve_csc_config(alg, "float16", 7, caps, kind="spmv")
    from dataclasses import replace
    for capability in ("fp32_atomic", "reduction", "int64"):
        with unittest.TestCase().assertRaises(csr.BackendCapabilityUnavailable):
            column.resolve_csc_config(alg, "float16", 7, replace(caps, **{capability: None}))


def test_targeted_native_kernels_do_not_construct_structural_plans():
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    kernels = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name in ("row_scalar_strip_kernel", "row_static_tile_kernel"):
        calls = {node.func.attr for node in ast.walk(kernels[name])
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        assert "store" in calls and "atomic_add" not in calls
    tree = ast.parse((SOURCE / "spmv_csc.py").read_text(encoding="utf-8"))
    launch = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_launch_csc_partition_panel")
    calls = {node.func.attr for node in ast.walk(launch)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert not calls & {"item", "tolist", "cumsum", "repeat_interleave", "nonzero", "argsort"}
    # Test delivery remains the existing operator marker and registry-driven benchmark.
    for filename, names in (
        ("test_spmv_csr_accuracy.py", ("csr_row_scalar_strip", "csr_row_static_tile")),
        ("test_spmm_csc_accuracy.py", ("csc_col_partition_panel_atomic",)),
    ):
        source = (ROOT / "tests/pytest" / filename).read_text(encoding="utf-8")
        for name in names:
            assert name in source


def test_three_tier_profiles_capacity_and_capabilities():
    from dataclasses import replace
    alg = "csr_three_tier_queue_reduce"
    for backend, subgroup in (("cuda", 32), ("rocm", 64)):
        caps = policy.BackendCaps(backend, "unverified", backend, subgroup, 1024, True, True, True,
                                  scan=True, int32_atomic=True, fp32_atomic=False, fp64_atomic=False)
        cfg, source = policy.resolve_config(alg, caps)
        assert source == "three-tier-conservative-v1"
        assert cfg["short_row_threshold"] == 32 and cfg["long_row_threshold"] == 1024
        assert cfg["cooperative_parts"] == 4 and cfg["rows_per_program"] == 128
        assert policy.algorithm_spec(alg)["ops"] == ("non",)
        assert policy.algorithm_spec(alg)["cross_call_plan_cache"] is False
        for dtype in policy.VALUE_DTYPES:
            policy.validate_support(alg, "non", dtype, "int64", "int32", caps)
            stats = policy.three_tier_queue_capacity(100, 2050, cfg, dtype)
            assert stats["medium_queue_capacity"] == 62 and stats["long_queue_capacity"] == 2
            assert stats["partial_slot_capacity"] == 8
            component = 8 if dtype in ("float32", "float64", "complex128") else 4
            components = 2 if dtype.startswith("complex") else 1
            assert stats["numeric_workspace_bytes"] == 8 * component * components
            assert stats["descriptor_peak_bytes"] == 8 + 8 * 64
            limit = stats["workspace_peak_bytes"]
            assert policy.three_tier_queue_capacity(100, 2050, dict(cfg, workspace_limit_bytes=limit), dtype) == stats
            with unittest.TestCase().assertRaisesRegex(ValueError, "workspace"):
                policy.three_tier_queue_capacity(100, 2050, dict(cfg, workspace_limit_bytes=limit - 1), dtype)
        assert policy.three_tier_queue_capacity(0, 0, cfg, "float16")["workspace_peak_bytes"] == 8
        with unittest.TestCase().assertRaisesRegex(ValueError, "int32"):
            policy.three_tier_queue_capacity(2**31, 2**31 * 1025, cfg, "float16")
        for op in ("trans", "conj"):
            assert alg not in policy.list_algorithms(op=op)
            with unittest.TestCase().assertRaises(NotImplementedError):
                policy.validate_support(alg, op, "float32", "int32", "int32", caps)
        for feature in ("scan", "int32_atomic", "reduction", "int64"):
            with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
                policy.validate_support(alg, "non", "float16", "int32", "int32", replace(caps, **{feature: None}))
        for bad in ({"long_row_threshold": 32}, {"short_row_threshold": -1}, {"cooperative_parts": 3},
                    {"long_grid_blocks": 0}, {"long_grid_blocks": True}, {"rows_per_program": 8},
                    {"num_warps": 3}, {"num_stages": 2}, {"grid_blocks": 128}, {"lanes_per_row": 8}):
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(alg, caps, bad)
        supplied = {"long_grid_blocks": 3, "long_row_threshold": 128, "cooperative_parts": 1}
        snapshot = dict(supplied)
        resolved, source = policy.resolve_config(alg, caps, supplied)
        assert resolved == dict(cfg, **supplied) and supplied == snapshot and source == "explicit"
        with unittest.TestCase().assertRaises(ValueError):
            policy.assert_route_match(alg, cfg, "csr_longrow_cooperative_reduce", None, caps)
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config("csr_longrow_cooperative_reduce", caps, {"long_grid_blocks": 128})


def test_three_tier_structure_model_and_launch_contract():
    tree = ast.parse((ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "csr_tile_structure")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "three_tier_structure_policy", "exec"), namespace)
    stats = namespace["csr_tile_structure"]([0, 0, 2, 6, 11], config={
        "short_row_threshold": 2, "long_row_threshold": 4, "long_grid_blocks": 1,
        "cooperative_parts": 4, "block_nnz": 4, "producer_num_warps": 2, "rows_per_program": 32})
    assert "row_queue" not in stats and "cooperative_queue" not in stats
    q = stats["three_tier_queue"]
    assert (q["expected_short_rows"], q["expected_medium_rows"], q["expected_long_rows"]) == (2, 1, 1)
    assert q["expected_medium_nnz"] == 4 and q["expected_long_nnz"] == 5
    assert q["medium_queue_capacity"] == 3 and q["long_queue_capacity"] == 2
    assert q["expected_nonempty_part_tasks"] == 2 and q["expected_empty_part_tasks"] == 2
    kernels = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name:n for n in kernels.body if isinstance(n, ast.FunctionDef)}
    runtime = ast.unparse(functions["run_three_tier_queue"])
    for name in ("three_tier_producer_kernel", "short_rowqueue_vector_kernel", "cooperative_row_consumer_kernel", "cooperative_row_finish_kernel"):
        assert name in runtime
    assert "run_longrow_cooperative(" not in runtime and "run_short_rowqueue(" not in runtime
    for path in (ROOT / "tests/test_spmv_csr.py", ROOT / "tests/benchmark_utils.py"):
        source = path.read_text(encoding="utf-8")
        for field in ("medium_queue_capacity", "long_queue_capacity", "medium_consumer_ms", "long_consumer_ms"):
            assert field in source


def test_three_tier_bounded_policy_and_schedule():
    from dataclasses import replace
    alg = "csr_three_tier_bounded_reduce"
    for backend, subgroup in (("cuda", 32), ("rocm", 64)):
        caps = policy.BackendCaps(backend, "unverified", backend, subgroup, 1024, True, True, True,
                                  scan=True, int32_atomic=True, fp32_atomic=False, fp64_atomic=False)
        cfg, source = policy.resolve_config(alg, caps)
        old, _ = policy.resolve_config("csr_three_tier_queue_reduce", caps)
        assert cfg == dict(old, medium_grid_blocks=512)
        assert source == "three-tier-bounded-conservative-v1"
        for dtype in policy.VALUE_DTYPES:
            assert alg in policy.list_algorithms(op="non", dtype=dtype, backend=backend)
            policy.validate_support(alg, "non", dtype, "int64", "int32", caps)
            assert policy.three_tier_queue_capacity(100, 2050, cfg, dtype) == policy.three_tier_queue_capacity(100, 2050, old, dtype)
        for op in ("trans", "conj"):
            assert alg not in policy.list_algorithms(op=op)
            with unittest.TestCase().assertRaises(NotImplementedError):
                policy.validate_support(alg, op, "float16", "int32", "int32", caps)
        for feature in ("scan", "int32_atomic", "int64", "reduction"):
            with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
                policy.validate_support(alg, "non", "float16", "int32", "int32", replace(caps, **{feature: None}))
        for value in (0, -1, 1025, True, 1.5, "256"):
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(alg, caps, {"medium_grid_blocks": value})
        for value in (1, 4, 256, 512, 1024):
            supplied = {"medium_grid_blocks": value}
            resolved, _ = policy.resolve_config(alg, caps, supplied)
            assert resolved == dict(cfg, **supplied) and supplied == {"medium_grid_blocks": value}
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config("csr_three_tier_queue_reduce", caps, {"medium_grid_blocks": 256})
        with unittest.TestCase().assertRaises(ValueError):
            policy.assert_route_match(alg, cfg, "csr_three_tier_queue_reduce", None, caps)
    tree = ast.parse((ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "csr_tile_structure")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "bounded_structure_policy", "exec"), namespace)
    stats = namespace["csr_tile_structure"]([0, 0, 2, 6, 10, 14, 19], config={
        "short_row_threshold": 2, "long_row_threshold": 4, "long_grid_blocks": 1,
        "medium_grid_blocks": 2, "cooperative_parts": 4, "block_nnz": 4})["three_tier_queue"]
    assert stats["medium_queue_capacity"] == 6 and stats["medium_grid_blocks"] == 2
    assert stats["expected_medium_rows"] == 3 and stats["expected_medium_max_rounds"] == 2
    assert stats["medium_rounds_capacity"] == 3 and stats["expected_medium_empty_programs"] == 0
    functions = {n.name:n for n in ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)}
    runtime = ast.unparse(functions["run_three_tier_bounded"])
    for name in ("three_tier_producer_kernel", "short_rowqueue_strided_vector_kernel", "cooperative_row_consumer_kernel", "cooperative_row_finish_kernel"):
        assert name in runtime
    assert "short_rowqueue_vector_kernel" not in runtime and "run_three_tier_queue(" not in runtime
    for path in (ROOT / "tests/test_spmv_csr.py", ROOT / "tests/benchmark_utils.py"):
        source = path.read_text(encoding="utf-8")
        assert all(field in source for field in ("medium_grid_limit", "medium_rounds_capacity"))


def test_three_tier_strided_out_validation_regression():
    """Validate both names through the real guard without initializing a GPU."""
    tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_spmv_check_output")
    class Tensor:
        device, dtype, shape = "cuda", "float32", (35,)
        def __init__(self, stride=3, pointer=100):
            self.step, self.pointer = stride, pointer
        def is_contiguous(self):
            return self.step == 1
        def stride(self, axis):
            return self.step
        def numel(self):
            return self.shape[0]
        def is_conj(self):
            return False
        def is_neg(self):
            return False
        def untyped_storage(self):
            return types.SimpleNamespace(data_ptr=lambda: self.pointer)
    namespace = dict(torch=types.SimpleNamespace(is_tensor=lambda v: isinstance(v, Tensor)),
                     _is_accel_tensor=lambda v: True, _csr_config=policy)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "strided_out_policy", "exec"), namespace)
    guard = namespace["_spmv_check_output"]
    for alg in policy.THREE_TIER_ALGORITHMS:
        prepared = types.SimpleNamespace(alg=alg, data=Tensor(pointer=1), kernel_indices=Tensor(pointer=2),
                                         kernel_indptr=Tensor(pointer=3), transpose=False, n_rows=35, n_cols=0)
        vector = Tensor(pointer=4)
        guard(Tensor(), prepared, vector)
        for stride in (0, -1):
            with unittest.TestCase().assertRaisesRegex(ValueError, "positive strides"):
                guard(Tensor(stride=stride), prepared, vector)
        with unittest.TestCase().assertRaisesRegex(ValueError, "overlap"):
            guard(Tensor(pointer=1), prepared, vector)
        with unittest.TestCase().assertRaisesRegex(ValueError, "shape/dtype"):
            guard(Tensor(), prepared, vector, output_dtype="float16")



def test_three_tier_ticket_configuration_capacity_and_overflow():
    from dataclasses import replace
    alg = "csr_three_tier_ticket_reduce"
    for backend, subgroup in (("cuda", 32), ("rocm", 64)):
        caps = policy.BackendCaps(backend, "unverified", backend, subgroup, 1024, True, True, True,
                                  scan=True, int32_atomic=True, fp32_atomic=False, fp64_atomic=False)
        old, _ = policy.resolve_config("csr_three_tier_bounded_reduce", caps)
        cfg, source = policy.resolve_config(alg, caps)
        assert cfg == dict(old, long_schedule="ticket", ticket_batch=1, long_worker_programs=0)
        assert source == "three-tier-ticket-conservative-v1"
        spec = policy.algorithm_spec(alg)
        assert spec["ops"] == ("non",) and not spec["cross_call_plan_cache"]
        assert alg in policy.list_algorithms("non", "float16", backend)
        assert alg not in policy.list_algorithms("trans", "float16", backend)
        for dtype in policy.VALUE_DTYPES:
            policy.validate_support(alg, "non", dtype, "int64", "int32", caps)
            base = policy.three_tier_queue_capacity(100, 2050, old, dtype)
            stats = policy.ticket_queue_capacity(100, 2050, cfg, dtype)
            assert stats["workspace_peak_bytes"] == base["workspace_peak_bytes"] + 4
            assert stats["numeric_workspace_bytes"] == base["numeric_workspace_bytes"]
            assert stats["long_worker_programs"] == 8 and stats["task_capacity"] == 8
            assert stats["ticket_counter_max_bound"] == 0
            with unittest.TestCase().assertRaises(ValueError):
                policy.ticket_queue_capacity(100, 2050, dict(cfg, workspace_limit_bytes=stats["workspace_peak_bytes"] - 1), dtype)
            with unittest.TestCase().assertRaises(NotImplementedError):
                policy.validate_support(alg, "trans", dtype, "int32", "int32", caps)
        assert policy.ticket_queue_capacity(0, 0, cfg, "float16")["workspace_peak_bytes"] == 12
        for invalid in ({"ticket_batch": 2}, {"ticket_batch": True}, {"long_schedule": "dynamic"},
                        {"long_schedule": "static", "ticket_batch": 4}, {"long_worker_programs": 1},
                        {"long_worker_programs": True}, {"long_worker_programs": -32}, {"unknown": 1}):
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(alg, caps, invalid)
        for schedule, batch in (("static", 1), ("ticket", 1), ("ticket", 4)):
            explicit = dict(long_schedule=schedule, ticket_batch=batch, long_worker_programs=32)
            original = dict(explicit)
            resolved, source = policy.resolve_config(alg, caps, explicit)
            assert explicit == original and source == "explicit"
            assert resolved == dict(cfg, **explicit)
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config("csr_three_tier_bounded_reduce", caps, {"long_schedule": "ticket"})
        for feature in ("scan", "int32_atomic", "reduction", "int64"):
            with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
                policy.validate_support(alg, "non", "float16", "int32", "int32", replace(caps, **{feature: None}))
    # Terminal claims must fit too; T <= int32 max alone is insufficient for B4.
    assert policy.ticket_counter_bound(7936, 1024, 1) == 7936
    assert policy.ticket_counter_bound(7936, 1024, 4) == 11008
    assert policy.ticket_counter_bound(32, 32, 4) == 0
    assert policy.ticket_counter_bound(35, 32, 4) == 132
    assert policy.ticket_counter_bound(2**31 - 1, 32, 1) == 2**31 - 1
    assert policy.ticket_counter_bound(2**31 - 128, 32, 4) == 2**31 - 32
    for args in ((2**31 - 1, 32, 4), (1, 0, 1), (0, 1, 1), (32, 32, True)):
        with unittest.TestCase().assertRaises(ValueError):
            policy.ticket_counter_bound(*args)


def test_three_tier_ticket_structure_and_wiring():
    import numpy as np
    source = (ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8")
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "csr_tile_structure")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "ticket_structure_policy", "exec"), namespace)
    config = dict(short_row_threshold=8, long_row_threshold=64, block_nnz=64, cooperative_parts=1,
                  long_grid_blocks=2, medium_grid_blocks=4, long_schedule="ticket", ticket_batch=4, long_worker_programs=32)
    ptr = np.concatenate(([0], np.cumsum([257] * 35)))
    q = namespace["csr_tile_structure"](ptr, config=config)["three_tier_queue"]
    assert q["expected_long_tasks"] == 35 and q["long_consumer_grid_blocks"] == 32
    assert q["predicted_ticket_acquisitions"] == 33 and q["predicted_ticket_final_value"] == 132
    q = namespace["csr_tile_structure"](ptr, config=dict(config, long_schedule="static", ticket_batch=1))["three_tier_queue"]
    assert q["predicted_ticket_acquisitions"] == 0
    functions = {n.name: n for n in ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)}
    runtime = ast.unparse(functions["run_three_tier_ticket"])
    for name in ("ticket_queue_capacity", "three_tier_producer_kernel", "short_rowqueue_strided_vector_kernel",
                 "three_tier_ticket_consumer_kernel", "cooperative_row_finish_kernel"):
        assert name in runtime
    assert "run_three_tier_bounded(" not in runtime and ".item(" not in runtime
    helper = ast.unparse(functions["_ticket_exclusive_part"])
    assert "atomic_add" not in helper
    consumer = ast.unparse(functions["three_tier_ticket_consumer_kernel"])
    assert "total > WORKERS" in consumer and "scope='gpu'" in consumer
    assert "tl.static_range(0, BATCH)" in consumer
    for path in (ROOT / "tests/test_spmv_csr.py", ROOT / "tests/benchmark_utils.py"):
        content = path.read_text(encoding="utf-8")
        assert all(field in content for field in ("ticket_counter_max_bound", "long_schedule", "ticket_batch", "long_worker_limit"))


def test_three_tier_fused_static_policy_and_wiring():
    from dataclasses import replace
    alg = "csr_three_tier_fused_static_reduce"
    for backend, subgroup in (("cuda", 32), ("rocm", 64)):
        caps = policy.BackendCaps(backend, "test", backend, subgroup, 1024, True, True, True,
                                  scan=True, fp32_atomic=True, fp64_atomic=True, int32_atomic=True)
        cfg, source = policy.resolve_config(alg, caps)
        old, _ = policy.resolve_config("csr_three_tier_bounded_reduce", caps)
        assert cfg == old and source == "three-tier-fused-static-conservative-v1"
        assert policy.algorithm_spec(alg)["ops"] == ("non",)
        for dtype in policy.VALUE_DTYPES:
            policy.validate_support(alg, "non", dtype, "int64", "int32", caps)
            base = policy.three_tier_queue_capacity(100, 2050, cfg, dtype)
            stats = policy.fused_static_queue_capacity(100, 2050, cfg, dtype)
            assert stats["workspace_peak_bytes"] == base["workspace_peak_bytes"] + 4
            assert stats["consumer_grid_blocks"] == min(base["medium_queue_capacity"], cfg["medium_grid_blocks"]) + stats["long_worker_programs"]
            with unittest.TestCase().assertRaises(ValueError):
                policy.fused_static_queue_capacity(100, 2050, dict(cfg, workspace_limit_bytes=stats["workspace_peak_bytes"]-1), dtype)
        assert policy.fused_static_queue_capacity(0, 0, cfg, "float16")["workspace_peak_bytes"] == 12
        for invalid in ({"long_schedule": "ticket"}, {"ticket_batch": 1}, {"long_worker_programs": 32},
                        {"medium_grid_blocks": 0}, {"cooperative_parts": 3}):
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(alg, caps, invalid)
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.resolve_config(alg, replace(caps, int32_atomic=None))
        with unittest.TestCase().assertRaises(NotImplementedError):
            policy.validate_support(alg, "trans", "float32", "int32", "int32", caps)
        with unittest.TestCase().assertRaises(ValueError):
            policy.assert_route_match(alg, cfg, "csr_three_tier_ticket_reduce", None, caps)
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    body = functions["three_tier_fused_static_consumer_kernel"]
    assert "slot += GM" in body and "task += WORKERS" in body
    assert "tl.num_programs" not in body and "atomic_add" not in body
    runtime = functions["run_three_tier_fused_static"]
    assert "three_tier_fused_static_consumer_kernel" in runtime and "cooperative_row_finish_kernel" in runtime
    for forbidden in ("short_rowqueue_strided_vector_kernel", "three_tier_ticket_consumer_kernel", ".item(", "run_three_tier_ticket("):
        assert forbidden not in runtime
    assert "medium_consumer_ms=None" in runtime and "long_consumer_ms=None" in runtime
    for path in (ROOT / "tests/test_spmv_csr.py", ROOT / "tests/benchmark_utils.py"):
        text = path.read_text(encoding="utf-8")
        assert "consumer_fused_ms" in text and "write_csr_task_diagnostics" in text


def test_three_tier_diagnostic_work_models_and_boundaries():
    import numpy as np
    tree = ast.parse((ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8"))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("csr_tile_structure", "csr_queue_work_model")]
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "task_work_models", "exec"), namespace)
    ptr = np.concatenate(([0], np.cumsum([0, 8, 9, 64, 65, 129, 4097])))
    cfg = dict(short_row_threshold=8, long_row_threshold=64, block_nnz=64, cooperative_parts=8,
               medium_grid_blocks=4, long_grid_blocks=2)
    structure = namespace["csr_tile_structure"](ptr, config=cfg)["three_tier_queue"]["long_part_chunks"]
    assert structure["tasks"] == 24 and structure["total_chunks"] == 70
    assert structure["zero_tasks"] == 11 and structure["maximum"] == 9
    assert sum(int(k)*v for k,v in structure["histogram"].items()) == 70
    model = namespace["csr_queue_work_model"]
    for mapping in ("flat", "two_dimensional"):
        result = model(ptr, [3,2], [6,4,5], block=64, parts=8, medium_grid=4, workers=16, long_grid=2, mapping=mapping)
        assert result["task_count"] == 24 and result["total_long_chunks"] == 70
        assert sum(result["medium_worker_tasks"]) == 2 and sum(result["medium_worker_chunks"]) == 2
        assert sum(result["long_worker_initial_chunks"]) + sum(result["long_worker_remaining_chunks"]) == 70
        assert result["long_row_ids"] == [6,4,5]
    empty = model([0], [], [], block=64, parts=8, medium_grid=0, workers=0, long_grid=0)
    assert empty["task_count"] == 0 and empty["long_summary"]["max_over_mean"] is None
    for med, long, gm, workers in (([2],[4],0,16), ([2],[4],4,0), ([2],[2],4,16), ([9],[],4,0)):
        with unittest.TestCase().assertRaises(ValueError):
            model(ptr, med, long, block=64, parts=8, medium_grid=gm, workers=workers, long_grid=2)


def test_fused_diagnostics_are_separate_from_runtime_and_sampling():
    runtime = (SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8")
    functions = {n.name: ast.unparse(n) for n in ast.parse(runtime).body if isinstance(n, ast.FunctionDef)}
    for name, body in functions.items():
        if name.startswith("run_"):
            assert "three_tier_ticket_trace_kernel" not in body
    helper = (ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(helper)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    diagnostic = functions["collect_csr_task_diagnostics"]
    restores = [node for node in ast.walk(diagnostic) if isinstance(node, ast.Try) and node.finalbody]
    assert len(restores) == 1
    cleanup = ast.unparse(ast.Module(body=restores[0].finalbody, type_ignores=[]))
    assert "kernels.three_tier_producer_kernel = producer" in cleanup
    assert "kernels.three_tier_ticket_consumer_kernel = ticket" in cleanup
    assert "equal_nan=True" in ast.unparse(diagnostic)
    # There must be no diagnostic launch in an event/wall sampling loop.
    for path, function_name in ((ROOT / "tests/benchmark_utils.py", "run_type_combo_benchmark"),
                                (ROOT / "tests/test_spmv_csr.py", "main")):
        function = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                        if isinstance(n, ast.FunctionDef) and n.name == function_name)
        for node in ast.walk(function):
            if isinstance(node, ast.For) and "args.iters" in ast.unparse(node.iter):
                assert "write_csr_task_diagnostics" not in ast.unparse(node)
    assert "--task-diagnostics" in helper and "--task-diagnostic-repeats" in helper
    public = (SOURCE / "spmv_csr.py").read_text(encoding="utf-8")
    assert '"csr_three_tier_fused_static_reduce"' in public
    for name in ("ops_support.py", "conf/operators.yaml", "tests/ci/test_gpu_ci_policy.py"):
        assert "csr_three_tier_fused_static_reduce" in (ROOT / name).read_text(encoding="utf-8")



def test_window_merge_profiles_and_actual_compute_capabilities():
    from dataclasses import replace
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                              scan=True, fp32_atomic=True, fp64_atomic=True)
    window, merge = policy.EXPERIMENT_ALGORITHMS
    for alg in (window, merge):
        assert policy.normalize_alg(alg) == alg
        spec = policy.algorithm_spec(alg)
        assert spec["ops"] == ("non", "trans", "conj")
        assert spec["value_dtypes"] == policy.VALUE_DTYPES
        assert spec["half_output_dtypes"]["float16"] == ("float16", "float32")
        assert spec["half_output_dtypes"]["bfloat16"] == ("bfloat16", "float32")
        for dtype in policy.VALUE_DTYPES:
            for op in spec["ops"]:
                policy.validate_support(alg, op, dtype, "int64", "int32", caps)
        for invalid in ({"num_stages": 2}, {"num_warps": 3}, {"num_warps": True}, {"unused": 1}):
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(alg, caps, invalid)
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support(alg, "non", "float32", "int32", "int32", replace(caps, fp64=False))
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.resolve_config(alg, replace(caps, subgroup_width=0))
    wc, _ = policy.resolve_config(window, caps)
    mc, _ = policy.resolve_config(merge, caps)
    assert wc == dict(window_rows=64, rows_per_group=8, lanes_per_row=8, row_order="length_desc", num_warps=2, num_stages=1)
    assert mc == dict(strips_per_program=64, events_per_strip=4, workspace_limit_bytes=268435456, num_warps=4, num_stages=1)
    for invalid in ({"window_rows": 48}, {"lanes_per_row": 64}, {"row_order": "random"}, {"events_per_strip": 2}):
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config(window, caps, invalid)
    for invalid in ({"events_per_strip": 1}, {"strips_per_program": 16}, {"workspace_limit_bytes": 0}, {"row_order": "original"}):
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config(merge, caps, invalid)
    cfg, _ = policy.resolve_config(window, caps, dict(window_rows=16, rows_per_group=16))
    assert cfg["window_rows"] == cfg["rows_per_group"]
    for feature in ("scan", "fp32_atomic"):
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support(merge, "non", "float16", "int32", "int64", replace(caps, **{feature: None}))
    with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
        policy.validate_support(merge, "non", "float32", "int32", "int32", replace(caps, fp64_atomic=None))
    policy.validate_support(window, "non", "float32", "int32", "int32", replace(caps, scan=False, fp64_atomic=False))
    with unittest.TestCase().assertRaises(ValueError):
        policy.assert_route_match(window, wc, merge, None, caps)
    for alg in (window, merge):
        tiny, _ = policy.resolve_config(alg, replace(caps, max_threads_per_block=32))
        assert tiny["num_warps"] == 1


def test_window_merge_independent_routes_and_locality_sampling_boundary():
    kernel_tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: ast.unparse(n) for n in kernel_tree.body if isinstance(n, ast.FunctionDef)}
    runtime = functions["run_window_or_merge"]
    for expected in ("window_grouped_reduce_kernel", "merge_event_atomic_kernel", "workspace_limit_bytes"):
        assert expected in runtime
    for forbidden in ("build_plan(", ".item(", "run_nnz_local_reduce(", "run_three_tier", "torch.sort", "nonzero"):
        assert forbidden not in runtime
    assert "atomic" not in functions["window_grouped_reduce_kernel"]
    assert "_merge_event_corank" in functions["merge_event_atomic_kernel"]
    assert "_nnz_local_write" in functions["merge_event_atomic_kernel"]
    public = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    route = ast.unparse(next(n for n in public.body if isinstance(n, ast.FunctionDef) and n.name == "_execute_spmv_route"))
    assert route.index("if needs_process:") < route.index("if alg in _csr_config.EXPERIMENT_ALGORITHMS:")
    assert "run_window_or_merge(execution, x, out, timing, _spmv_phase)" in route
    for path, fname in ((ROOT / "tests/test_spmv_csr.py", "main"),
                         (ROOT / "tests/benchmark_utils.py", "run_type_combo_benchmark")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fname)
        assert "write_csr_locality_diagnostics" in ast.unparse(body)
        for node in ast.walk(body):
            if isinstance(node, ast.For) and "args.iters" in ast.unparse(node.iter):
                assert "write_csr_locality_diagnostics" not in ast.unparse(node)
    for name in ("ops_support.py", "conf/operators.yaml", "tests/ci/test_gpu_ci_policy.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert all(alg in text for alg in policy.EXPERIMENT_ALGORITHMS)


def test_csr_locality_models_preserve_duplicates_and_actual_adjacent_windows():
    import numpy as np
    tree = ast.parse((ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "csr_locality_structure")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "csr_locality_model", "exec"), namespace)
    model = namespace["csr_locality_structure"]
    ptr, col = [0, 2, 2, 4, 5], [0, 1, 1, 2, 0]
    result = model(ptr, col, (4, 3), window_rows=2, rows_per_group=1, lanes_per_row=1)
    assert result["summary"]["total_nnz"] == 5 and result["summary"]["sampled_nnz"] == 5
    assert result["windows"][0]["adjacent_reuse_32"] is None
    assert result["windows"][1]["adjacent_reuse_32"] == 1.0
    assert result["summary"]["scheduled_original"] == result["summary"]["scheduled_grouped"] == 5
    trans = model(ptr, col, (4, 3), op="trans", window_rows=2, rows_per_group=1, lanes_per_row=1)
    assert trans["summary"]["total_nnz"] == 5 and [w["rows"] for w in trans["windows"]] == [2, 1]
    conj = model(ptr, col, (4, 3), op="conj", window_rows=2, rows_per_group=1, lanes_per_row=1)
    assert trans["windows"] == conj["windows"] and trans["supplemental_windows"] == conj["supplemental_windows"]
    # Alternating long/short rows reduce scheduled padded positions after local grouping.
    grouped = model([0, 32, 33, 65, 66], np.zeros(66, dtype=np.int64), (4, 1),
                    window_rows=4, rows_per_group=2, lanes_per_row=8)
    assert grouped["summary"]["scheduled_original"] == 128
    assert grouped["summary"]["scheduled_grouped"] == 80
    sample = model(ptr, col, (4, 3), window_rows=1, rows_per_group=1, lanes_per_row=1, max_windows=2)
    assert sample["summary"]["coverage"] == "deterministic_even_windows_not_unbiased"
    assert [w["window"] for w in sample["windows"]] == [0, 3]
    assert sample["windows"][1]["adjacent_reuse_32"] == 1.0
    empty = model([0], [], (0, 0))
    assert empty["summary"]["sampled_windows"] == 0 and empty["summary"]["grouped_position_ratio"] is None
    with unittest.TestCase().assertRaises(ValueError):
        model([0, 1], [2], (1, 2))



def test_prepared_csr_spmv_slots_cover_route_assignments():
    """Static contract: adding a route field must not bypass the slotted class."""
    tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PreparedCsrSpmv")
    slot_expr = next(n.value for n in cls.body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "__slots__" for t in n.targets))
    # Includes the conditional ROCm extension without executing its condition.
    slots = {n.value for n in ast.walk(slot_expr) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    checked = [(cls, {"self"}), (functions["_configure_spmv_route"], {"prepared"}),
               (functions["_spmv_prepared_with_int32_indices"], {"result"}),
               (functions["_spmv_execution_matrix"], {"execution"})]
    for scope, receivers in checked:
        written = {n.attr for n in ast.walk(scope) if isinstance(n, ast.Attribute)
                   and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)
                   and n.value.id in receivers}
        assert written <= slots, f"{scope.name}: fields missing from __slots__: {written - slots}"
    fields = {"compiler_environment", "thread_layout"}
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    initialized = {n.attr for n in ast.walk(init) if isinstance(n, ast.Attribute)
                   and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == "self"}
    assert fields <= initialized
    fallback = functions["_spmv_prepared_with_int32_indices"]
    copied = {n.attr for n in ast.walk(fallback) if isinstance(n, ast.Attribute)
              and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == "result"}
    assert fields | {"original_inputs"} <= copied
    # Both assignments must also execute for non-TLE/legacy reconfiguration.
    rebound = {t.attr for n in functions["_configure_spmv_route"].body if isinstance(n, ast.Assign)
               for t in n.targets if isinstance(t, ast.Attribute)
               and isinstance(t.value, ast.Name) and t.value.id == "prepared"}
    assert fields <= rebound


def test_abc_contracts_versions_and_configuration_isolation():
    from dataclasses import replace
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                              scan=True, fp32_atomic=True, fp64_atomic=True)
    for alg in policy.ABC_ALGORITHMS:
        spec = policy.algorithm_spec(alg)
        cfg, source = policy.resolve_config(alg, caps)
        assert source == "abc-conservative-v1" and cfg["num_stages"] == 1
        revised = {"csr_merge_classified_atomic", "csr_rowwindow_smem_reduce",
                   "csr_flat_smem_atomic", "csr_merge_smem_atomic", "csr_static_layout_reduce"}
        assert spec["implementation_version"] == (3 if alg == "csr_vector_layout_reduce" else 2 if alg in revised else 1)
        assert spec["ops"] == ("non", "trans", "conj")
        assert spec["value_dtypes"] == policy.VALUE_DTYPES and spec["validation"] == "hardware_unverified"
        for dtype in policy.VALUE_DTYPES:
            for op in spec["ops"]:
                policy.validate_support(alg, op, dtype, "int64", "int32", caps)
        for invalid in ({"num_stages": 2}, {"num_warps": 3}, {"unused": 1}, {"num_warps": True}):
            with unittest.TestCase().assertRaises(ValueError):
                policy.resolve_config(alg, caps, invalid)
        with unittest.TestCase().assertRaises(ValueError):
            policy.assert_route_match(alg, cfg, "row_vector", None, caps)
        with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support(alg, "non", "float32", "int32", "int32", replace(caps, fp64=False))
        if alg in policy.TLE_ALGORITHMS:
            assert policy.abc_tle_reason(alg, version="0.7.0") is None
            assert policy.abc_tle_reason(alg, version="0.8.0")
            assert policy.abc_tle_reason(alg, version="0.4.0")
            if alg in policy.ABC_C_ALGORITHMS:
                assert policy.abc_tle_reason(alg, version="0.5.0")
            else:
                assert policy.abc_tle_reason(alg, version="0.5.0") is None
            with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
                policy.resolve_config(alg, replace(caps, backend="rocm", subgroup_width=64))
        else:
            assert policy.abc_tle_reason(alg, version="no-flagtree") is None
            policy.resolve_config(alg, replace(caps, backend="rocm", subgroup_width=64))
        if alg in policy.ABC_ATOMIC_ALGORITHMS:
            with unittest.TestCase().assertRaises(policy.BackendCapabilityUnavailable):
                policy.validate_support(alg, "non", "float32", "int32", "int32", replace(caps, fp64_atomic=None))
        else:
            policy.validate_support(alg, "non", "float16", "int32", "int32", replace(caps, fp32_atomic=False))
    for alg, invalid in (("csr_aligned_vector_reduce", {"alignment_nnz": 3}),
                         ("csr_merge_classified_atomic", {"single_row_fastpath": 1}),
                         ("csr_flat_smem_atomic", {"workspace_limit_bytes": 0}),
                         ("csr_rowwindow_smem_reduce", {"layout_mode": "explicit"}),
                         ("csr_static_layout_reduce", {"layout_mode": "guess"})):
        with unittest.TestCase().assertRaises(ValueError):
            policy.resolve_config(alg, caps, invalid)


def test_abc_dispatch_lazy_import_and_old_kernel_isolation():
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    runtime = functions["run_abc"]
    for kernel in ("abc_aligned_vector_kernel", "abc_merge_classified_kernel", "abc_rowwindow_smem_kernel",
                   "abc_flat_smem_kernel", "abc_vector_layout_kernel", "abc_static_layout_kernel", "abc_merge_smem_kernel"):
        assert kernel in runtime and kernel in functions
    for forbidden in (".item(", "build_plan(", "run_window_or_merge(", "prepare_compiler_environment("):
        assert forbidden not in runtime
    for name in ("abc_rowwindow_smem_kernel", "abc_flat_smem_kernel", "abc_merge_smem_kernel"):
        assert "tl.debug_barrier()" in functions[name]
        assert "set_layout" not in functions[name]
    assert "_merge_event_scan" in functions["abc_merge_classified_kernel"]
    assert "_abc_tle" not in functions["abc_aligned_vector_kernel"]
    assert "_abc_tle" not in functions["abc_merge_classified_kernel"]
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) and "tle" in ast.unparse(n) for n in tree.body)
    assert "PackageNotFoundError" not in functions["run_abc"]
    public = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    route = ast.unparse(next(n for n in public.body if isinstance(n, ast.FunctionDef) and n.name == "_execute_spmv_route"))
    assert route.index("if needs_process:") < route.index("if alg in _csr_config.ABC_ALGORITHMS:")
    assert "run_abc(execution, x, out, timing, _spmv_phase)" in route
    exports = next(n.value for n in public.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SPMV_CSR_NEW_ALGORITHMS" for t in n.targets))
    assert set(policy.ABC_ALGORITHMS) <= set(ast.literal_eval(exports))
    for path in ("ops_support.py", "conf/operators.yaml", "tests/ci/test_gpu_ci_policy.py"):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert all(alg in text for alg in policy.ABC_ALGORITHMS)


def test_abc_compare_version_exclusion_and_explicit_config_rule():
    # AST extraction of the pure selection helper does not import the benchmark.
    tree = ast.parse((ROOT / "tests/test_spmv_csr.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compare_selection")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "abc_selection", "exec"), namespace)
    specs = [policy.algorithm_spec(name) for name in policy.ABC_ALGORITHMS]
    for spec in specs:
        spec["unavailable_reason"] = policy.abc_tle_reason(spec["name"], version="0.5.0")
    selected, excluded = namespace["compare_selection"](specs, "float16", "non", "cuda", "int32", "int64")
    assert set(selected) == set(policy.ABC_A_ALGORITHMS + policy.ABC_B_ALGORITHMS)
    assert set(excluded) == set(policy.ABC_C_ALGORITHMS)
    selected, _ = namespace["compare_selection"](specs, "float16", "non", "cuda", "int32", "int64", exclude_tle=True)
    assert tuple(selected) == policy.ABC_A_ALGORITHMS
    text = (ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8")
    assert 'getattr(args, "exclude_tle", False)' in text and 'excluded_tle.get(name' in text


def test_abc_event_diagnostic_counts_match_explicit_stable_merge():
    import numpy as np
    tree = ast.parse((ROOT / "tests/benchmark_utils.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "csr_tile_structure")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "abc_structure", "exec"), namespace)
    for lengths in ([], [0] * 9, [0, 3, 0, 0, 11, 0, 1], [37], [1] * 25):
        ptr = np.concatenate(([0], np.cumsum(lengths)))
        events = sorted([(int(end), 0, r) for r, end in enumerate(ptr[1:])] +
                        [(j, 1, int(np.searchsorted(ptr, j, side="right") - 1)) for j in range(int(ptr[-1]))])
        empty = single = single_nnz = 0
        for offset in range(0, len(events), 8):
            owners = [owner for _, kind, owner in events[offset:offset + 8] if kind == 1]
            empty += not owners
            if owners and len(set(owners)) == 1:
                single += 1
                single_nnz += len(owners)
        result = namespace["csr_tile_structure"](ptr, config=dict(strips_per_program=4, events_per_strip=2))
        counts = result["event_classification"]
        assert (counts["empty_programs"], counts["single_owner_programs"], counts["single_owner_nnz"]) == (empty, single, single_nnz)


def test_abc_fast_slow_branches_keep_tensor_scopes_separate():
    """Prevent scalar live-ins from becoming strip/record tensors in a branch.

    These three fast/slow kernels deliberately use disjoint temporary scopes.
    This is a source contract, not a substitute for Triton compilation.
    """
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    def writes(nodes):
        return {n.id for node in nodes for n in ast.walk(node)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

    def check_branch(statements, condition, liveins):
        seen = set(liveins)
        for statement in statements:
            if isinstance(statement, ast.If) and ast.unparse(statement.test) == condition:
                fast, slow = writes(statement.body), writes(statement.orelse)
                assert not (fast & slow), f"branch temporaries overlap: {fast & slow}"
                assert not ((fast | slow) & seen), f"branch overwrites live-ins: {(fast | slow) & seen}"
                return True
            if isinstance(statement, ast.If):
                if check_branch(statement.body, condition, seen):
                    return True
                if check_branch(statement.orelse, condition, seen):
                    return True
            seen |= writes([statement])
        return False

    for name, condition in (("abc_merge_classified_kernel", "one"),
                            ("abc_merge_smem_kernel", "one"),
                            ("abc_flat_smem_kernel", "first == last")):
        fn = functions[name]
        assert check_branch(fn.body, condition, {arg.arg for arg in fn.args.args}), name


def test_abc_launch_arguments_match_jit_signatures():
    """Validate every direct/selected JIT launch without importing GPU code."""
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    runtime = functions["run_abc"]
    assignments = {n.targets[0].id: n.value for n in ast.walk(runtime)
                   if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name)}
    assert isinstance(assignments["args"], ast.Tuple)
    bundled = len(assignments["args"].elts)
    launch_keys = {k.arg for k in assignments["launch"].keywords}
    options = {"num_warps", "num_stages", "enable_fp_fusion"}
    # An invoke local is reused across mutually exclusive algorithms. Pair
    # each assignment with its own call rather than the last assignment.
    bindings = {}
    for branch in (n for n in ast.walk(runtime) if isinstance(n, ast.If)):
        for binding, call in zip(branch.body, branch.body[1:]):
            if isinstance(binding, ast.Assign) and ast.unparse(binding.targets[0]) == "invoke":
                assert isinstance(binding.value, ast.IfExp)
                if isinstance(call, ast.Assign):
                    assert ast.unparse(call.targets[0]) == "compiled"
                else:
                    assert isinstance(call, ast.Expr)
                assert isinstance(call.value, ast.Call)
                assert ast.unparse(call.value.func) == "invoke"
                bindings[call.value] = binding.value
    visited = set()
    for node in ast.walk(runtime):
        if not isinstance(node, ast.Call):
            continue
        target = bindings[node] if ast.unparse(node.func) == "invoke" else node.func
        launch = target.orelse if isinstance(target, ast.IfExp) else target
        if not (isinstance(launch, ast.Subscript) and isinstance(launch.value, ast.Name)):
            continue
        name = launch.value.id
        if isinstance(target, ast.IfExp):
            cache = ast.unparse(target.test)
            assert cache == ("cache" if name.startswith(("abc_hcu_", "hcu_")) else "cuda_launch")
            stage = {"abc_flat_smem_kernel": "flat", "abc_merge_smem_kernel": "merge",
                     "abc_merge_classified_kernel": "classified"}.get(name)
            method = f"bind_stage({stage!r}, " if stage else "bind("
            assert ast.unparse(target.body) == f"{cache}.{method}{name}, {ast.unparse(launch.slice)})"
        if name == "kernel":
            selection = assignments[name]
            assert isinstance(selection, ast.IfExp)
            names = (selection.body.id, selection.orelse.id)
        else:
            names = (name,)
        assert isinstance(node.args[0], ast.Starred) and node.args[0].value.id == "args"
        assert sum(isinstance(arg, ast.Starred) for arg in node.args) == 1
        positional = bundled + len(node.args) - 1
        explicit = {k.arg for k in node.keywords if k.arg is not None}
        unpacked = [k.value for k in node.keywords if k.arg is None]
        if name in ("hcu_row_register_kernel", "hcu_low_pair_kernel"):
            assert not unpacked and options <= explicit
            constexpr = explicit - options
        else:
            assert not explicit & launch_keys
            assert len(unpacked) == 1 and isinstance(unpacked[0], ast.Name) and unpacked[0].id == "launch"
            constexpr = explicit | (launch_keys - options)
        for candidate in names:
            params = [arg.arg for arg in functions[candidate].args.args]
            assert not functions[candidate].args.defaults
            assert set(params[positional:]) == constexpr, candidate
            assert not set(params[:positional]) & explicit, candidate
            visited.add(candidate)
    assert visited == {"hcu_row_register_kernel", "hcu_low_pair_kernel"} | {
        name for name in functions if name.startswith("abc_") and name.endswith("_kernel")
    }


def test_abc_shared_allocation_has_no_mixed_type_fallthrough():
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    allocate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_abc_allocate")
    # The observed FP64 failure was an if-return followed by an FP32 return.
    # Both returns must belong to mutually exclusive constexpr branches.
    assert len(allocate.body) == 1 and isinstance(allocate.body[0], ast.If)
    branch = allocate.body[0]
    assert ast.unparse(branch.test) == "ACC == tl.float64"
    for body, dtype in ((branch.body, "tl.float64"), (branch.orelse, "tl.float32")):
        assert len(body) == 1 and isinstance(body[0], ast.Return)
        assert ast.unparse(body[0].value.args[1]) == dtype


def test_abc_vector_layout_matches_reduction_rank():
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    host = functions["prepare_thread_layout"]
    gpu = types.SimpleNamespace(BlockEncoding=lambda *parts: parts,
                                SlicedEncoding=lambda axis, parent: (axis, parent))
    namespace = {"_abc_tle": types.SimpleNamespace(gpu=gpu)}
    exec(compile(ast.Module(body=[host], type_ignores=[]), "thread_layout", "exec"), namespace)
    for warps in (1, 2, 4, 8):
        layout = namespace["prepare_thread_layout"](
            "csr_vector_layout_reduce", dict(layout_mode="explicit", num_warps=warps))
        parent = ([1, 1], [1, 32], [1, warps], [1, 0])
        assert layout == (parent, (1, parent), (0, parent))
        for lanes in (4, 8, 16, 32):
            static = namespace["prepare_thread_layout"](
                "csr_static_layout_reduce",
                dict(layout_mode="explicit", num_warps=warps, lanes_per_row=lanes))
            parent = ([1, 1], [32 // lanes, lanes], [warps, 1], [1, 0])
            assert static == (parent, (1, parent), (0, parent))
    assert namespace["prepare_thread_layout"](
        "csr_vector_layout_reduce", dict(layout_mode="compiler")) is None
    kernel = functions["abc_vector_layout_kernel"]
    for call in (n for n in ast.walk(kernel) if isinstance(n, ast.Call)):
        if ast.unparse(call.func) == "tl.zeros":
            assert ast.unparse(call.args[0]) == "(1, K)"
        if ast.unparse(call.func) == "tl.sum":
            assert ast.literal_eval(call.args[1]) == 1


def test_abc_layout_memory_operands_and_control_bound_are_explicit():
    """The 0.7 hint pass does not reconcile StoreOp's three operands for us."""
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    store = functions["_abc_layout_store"]
    marked = {ast.unparse(n.args[0]): ast.unparse(n.args[1]) for n in ast.walk(store)
              if isinstance(n, ast.Call) and ast.unparse(n.func) == "_abc_tle.gpu.set_layout"}
    assert marked == {name: "LAYOUT[1]" for name in
                      ("real_ptr", "imag_ptr", "real_value", "imag_value", "valid")}
    for name in ("abc_vector_layout_kernel", "abc_static_layout_kernel"):
        calls = [n for n in ast.walk(functions[name]) if isinstance(n, ast.Call)]
        assert any(ast.unparse(n.func) == "_abc_layout_store" for n in calls)
        assert not any(ast.unparse(n.func) == "tl.max" for n in calls)
    static = functions["abc_static_layout_kernel"]
    marked = {ast.unparse(n.args[0]): ast.unparse(n.args[1]) for n in ast.walk(static)
              if isinstance(n, ast.Call) and ast.unparse(n.func) == "_abc_tle.gpu.set_layout"}
    assert marked["row_ids"] == "LAYOUT[1]" and marked["lane_ids"] == "LAYOUT[2]"
    # The bound uses scalar loads, not a rank-one encoded reduction to scalar.
    control = next(n for n in static.body if isinstance(n, ast.For)
                   and ast.unparse(n.iter) == "tl.static_range(R)")
    assert "tl.load(P + control_row" in ast.unparse(control)
    assert "tl.maximum(max_length, control_stop - control_start)" in ast.unparse(control)


def test_portfolio_coo_owner_configuration_and_precision_capabilities():
    from dataclasses import replace
    csr, column = _extension_policies()
    caps = csr.BackendCaps("cuda", "cuda", "sm80", 32, 1024, (1, 2, 4, 8),
                           True, True, True, True, True, True, True)
    alg = "coo_owner_stream_atomic"
    check = unittest.TestCase()
    assert alg in column.COO_ALGORITHMS and alg in column.COO_OWNER_ALGORITHMS
    defaults = dict(nnz_per_warp=256, num_warps=4, num_stages=1, flush_mode="change")
    for dtype in column.DTYPES:
        cfg, info = column.resolve_coo_config(alg, dtype, caps)
        assert cfg == defaults and info["config_source"] == "conservative"
        assert info["implementation_path"] == "tle_raw_cuda_owner_stream"
        assert info["validation"] == "unverified"
    for q in (128, 256, 512):
        for flush in ("change", "chunk"):
            supplied = {"nnz_per_warp": q, "flush_mode": flush}
            cfg, info = column.resolve_coo_config(alg, "float16", caps, supplied)
            assert cfg == dict(defaults, **supplied) and info["config_source"] == "explicit"
            assert supplied == {"nnz_per_warp": q, "flush_mode": flush}
    for width in (2, 4, 8):
        cfg, _ = column.resolve_coo_config(alg, "bfloat16", caps, {"num_warps": width})
        assert cfg["num_warps"] == width
    for dtype in ("float16", "bfloat16", "float32", "complex64"):
        # COO FP32 remains native FP32; only FP64/complex128 need double atomic.
        column.resolve_coo_config(alg, dtype, replace(caps, fp64=None, fp64_atomic=None))
        with check.assertRaises(csr.BackendCapabilityUnavailable):
            column.resolve_coo_config(alg, dtype, replace(caps, fp32_atomic=None))
    for dtype in ("float64", "complex128"):
        for feature in ("fp64", "fp64_atomic"):
            with check.assertRaises(csr.BackendCapabilityUnavailable):
                column.resolve_coo_config(alg, dtype, replace(caps, **{feature: None}))
    for feature in ("int64", "reduction", "scan"):
        with check.assertRaises(csr.BackendCapabilityUnavailable):
            column.resolve_coo_config(alg, "float16", replace(caps, **{feature: None}))
    for unsupported in (replace(caps, backend="rocm", subgroup_width=64),
                        replace(caps, subgroup_width=0), replace(caps, max_threads_per_block=0),
                        replace(caps, legal_num_warps=())):
        with check.assertRaises(csr.BackendCapabilityUnavailable):
            column.resolve_coo_config(alg, "float16", unsupported)
    for bad in ({"nnz_per_warp": True}, {"nnz_per_warp": 64}, {"num_warps": 1},
                {"num_stages": 2}, {"flush_mode": "none"}, {"owner_reuse": True},
                {"block_nnz": 128}, {"blocks_per_program": 2}):
        with check.assertRaises(ValueError):
            column.resolve_coo_config(alg, "float16", caps, bad)
    with check.assertRaises(TypeError):
        column.resolve_coo_config(alg, "float16", caps, [])
    with check.assertRaises(TypeError):
        column.resolve_coo_config(alg, "int8", caps)
    with check.assertRaises(ValueError):
        column.resolve_coo_config(alg, "float16", caps, n=2)
    cfg, _ = column.resolve_coo_config(alg, "float16", replace(caps, legal_num_warps=(1, 2)))
    assert cfg["num_warps"] == 2
    cfg, _ = column.resolve_coo_config(alg, "float16", replace(caps, max_threads_per_block=64))
    assert cfg["num_warps"] == 2
    with check.assertRaises(ValueError):
        column.resolve_coo_config(alg, "float16", replace(caps, max_threads_per_block=64), {"num_warps": 4})


def test_portfolio_coo_owner_profile_rejection_preserves_explicit_configuration():
    csr, column = _extension_policies()
    caps = csr.BackendCaps("cuda", "cuda", "sm80", 32, 1024, (2, 4, 8),
                           True, True, True, True, True, True, True)
    alg = "coo_owner_stream_atomic"
    with patch.dict(column.COO_BACKEND_PROFILES, {"cuda": {alg: {"nnz_per_warp": 128}}}), \
         patch.dict(column.COO_ARCH_PROFILES, {("cuda", "sm80"): {alg: {"nnz_per_warp": 3}}}):
        cfg, info = column.resolve_coo_config(alg, "float32", caps)
        assert cfg["nnz_per_warp"] == 128 and info["config_source"] == "backend"
        assert len(info["rejected_profiles"]) == 1
        cfg, info = column.resolve_coo_config(alg, "float32", caps, {"nnz_per_warp": 512})
        assert cfg["nnz_per_warp"] == 512 and info["config_source"] == "explicit"
        with unittest.TestCase().assertRaises(ValueError):
            column.resolve_coo_config(alg, "float32", caps, {"nnz_per_warp": 3})


def test_portfolio_csr_dtype_ops_configuration_and_version_contracts():
    from dataclasses import replace
    from importlib.metadata import PackageNotFoundError
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                              scan=True, fp32_atomic=True, fp64_atomic=True)
    check = unittest.TestCase()
    for alg in policy.PORTFOLIO_ALGORITHMS:
        spec = policy.algorithm_spec(alg)
        assert spec["ops"] == ("non", "trans", "conj")
        assert spec["value_dtypes"] == policy.VALUE_DTYPES
        assert spec["backends"] == ("cuda", "rocm") and spec["uses_tle"]
        assert spec["hip_compiler"] == "hcu:0.7.1a1+hcu3.6:wave64"
        assert spec["half_output_dtypes"] == {name: (name, "float32") for name in ("float16", "bfloat16")}
        assert spec["compute_dtype_by_input"]["float32"] == "float64"
        assert spec["compute_dtype_by_input"]["complex64"] == "complex64"
        defaults, _ = policy.resolve_config(alg, caps)
        for key, choices in spec["config_candidates"].items():
            for choice in choices:
                supplied = {key: choice}
                actual, origin = policy.resolve_config(alg, caps, supplied)
                assert actual == dict(defaults, **supplied) and origin == "explicit"
                assert supplied == {key: choice}
        for dtype in policy.VALUE_DTYPES:
            for op in spec["ops"]:
                policy.validate_support(alg, op, dtype, "int64", "int32", caps)
        for invalid in ({"num_stages": 2}, {"num_warps": 1}, {"grid_blocks": True},
                        {"unrelated_field": 1}):
            with check.assertRaises(ValueError):
                policy.resolve_config(alg, caps, invalid)
        with check.assertRaises(TypeError):
            policy.resolve_config(alg, caps, [])
        with check.assertRaises(policy.BackendCapabilityUnavailable):
            policy.resolve_config(alg, replace(caps, backend="rocm", subgroup_width=64))
        for field in ("fp64", "int64", "reduction"):
            with check.assertRaises(policy.BackendCapabilityUnavailable):
                policy.validate_support(alg, "non", "float32", "int32", "int32", replace(caps, **{field: False}))
        assert policy.portfolio_tle_reason(alg, version="0.7.0") is None
        assert policy.portfolio_tle_reason(alg, version="0.5.0")
        assert policy.portfolio_tle_reason(alg, version="0.8.0")
        reason = policy.portfolio_tle_reason(alg, version="0.6.0")
        assert bool(reason) == (alg == "csr_storage_layout_reduce")
    for alg in policy.PORTFOLIO_RAW_ALGORITHMS:
        assert policy.portfolio_tle_reason(alg, version="0.6.0") is None
        assert policy.portfolio_tle_reason(alg, version="0.7.1a1+cuda3.6") is None
        with patch("importlib.metadata.version", side_effect=PackageNotFoundError("flagtree")):
            assert "not installed" in policy.portfolio_tle_reason(alg)
    for dtype, feature in (("float16", "fp32_atomic"), ("bfloat16", "fp32_atomic"),
                           ("float32", "fp64_atomic"), ("complex128", "fp64_atomic")):
        with check.assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support("csr_cursor_stream_atomic", "non", dtype, "int32", "int32",
                                    replace(caps, **{feature: None}))
    policy.validate_support("csr_warp_private_reduce", "non", "float64", "int32", "int32",
                            replace(caps, fp32_atomic=None, fp64_atomic=None))
    with check.assertRaises(ValueError):
        policy.resolve_config("csr_cursor_stream_atomic", caps, {"workspace_limit_bytes": 0})
    with check.assertRaises(ValueError):
        policy.resolve_config("csr_warp_private_reduce", caps, {"owner_reuse": True})
    with check.assertRaises(ValueError):
        policy.resolve_config("csr_storage_layout_reduce", caps, {"nnz_per_warp": 128})


def test_portfolio_prepared_raw_handle_and_native_coo_atomic_route_contract():
    """Regression for dropped prepared fields and accidental sorted COO dispatch."""
    tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    declared = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "SPMV_CSR_NEW_ALGORITHMS" for t in n.targets))
    assert set(policy.PORTFOLIO_ALGORITHMS) <= set(ast.literal_eval(declared))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PreparedCsrSpmv")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    for scope, receiver in ((init, "self"), (functions["_configure_spmv_route"], "prepared"),
                            (functions["_spmv_prepared_with_int32_indices"], "result")):
        fields = {n.attr for n in ast.walk(scope) if isinstance(n, ast.Attribute)
                  and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)
                  and n.value.id == receiver}
        assert {"raw_function", "compiler_environment", "thread_layout"} <= fields
    assert "run_portfolio" in ast.unparse(functions["_execute_spmv_route"])
    coo = ast.parse((SOURCE / "spmv_coo.py").read_text(encoding="utf-8"))
    declarations = {n.targets[0].id: n.value for n in coo.body if isinstance(n, ast.Assign)
                    and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    owner = "coo_owner_stream_atomic"
    assert ast.literal_eval(declarations["_COO_OWNER_ALGORITHMS"]) == (owner,)
    for collection in ("_COO_NEW_ALGORITHMS", "_COO_ATOMIC_ALGORITHMS", "SPMV_COO_ALGORITHMS"):
        assert any(isinstance(n, ast.Name) and n.id == "_COO_OWNER_ALGORITHMS"
                   for n in ast.walk(declarations[collection]))
    coo_functions = {n.name: n for n in coo.body if isinstance(n, ast.FunctionDef)}
    launch = coo_functions["_launch_coo_owner_stream"]
    calls = [n for n in ast.walk(launch) if isinstance(n, ast.Call)]
    raw = next(n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "launch_w1_raw")
    assert ast.literal_eval(next(k.value for k in raw.keywords if k.arg == "mode")) == "coo_stream"
    assert not any("sort" in ast.unparse(n.func) for n in calls)
    run = coo_functions["flagsparse_spmv_coo_run"]
    guarded_sort = [n for n in ast.walk(run) if isinstance(n, ast.If)
                    and ast.unparse(n.test) == "selected not in _COO_ATOMIC_ALGORITHMS"]
    assert len(guarded_sort) == 1 and "_coo_sorted_runs" in ast.unparse(guarded_sort[0])


def test_portfolio_raw_wrapper_launch_and_dialect_contract():
    """Catch ABI argument drift without importing Triton or compiling CUDA."""
    import re
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    kernel = functions["portfolio_raw_kernel"]
    parameters = [arg.arg for arg in kernel.args.args]
    stage = next(n for n in functions["launch_w1_raw"].body if isinstance(n, ast.With))
    dispatch, call = stage.body
    assert isinstance(dispatch, ast.If) and ast.unparse(dispatch.test) == "cuda_launch and (not diagnostics)"
    cached, direct = dispatch.body[0], dispatch.orelse[0]
    assert ast.unparse(cached.targets[0]) == ast.unparse(direct.targets[0]) == "invoke"
    assert isinstance(direct.value, ast.Subscript) and ast.unparse(direct.value.value) == kernel.name
    assert ast.unparse(direct.value.slice) == "(grid,)"
    assert ast.unparse(cached.value.test) == "mode == 'csr_warp'"
    assert ast.unparse(cached.value.body) == f"cuda_launch.bind({kernel.name}, (grid,))"
    assert ast.unparse(cached.value.orelse) == f"cuda_launch.bind_stage('cursor', {kernel.name}, (grid,))"
    launch = call.value
    assert isinstance(launch, ast.Call) and ast.unparse(launch.func) == "invoke"
    launch_options = {"num_warps", "num_stages", "enable_fp_fusion"}
    explicit = {key.arg for key in launch.keywords} - launch_options
    assert set(parameters[len(launch.args):]) == explicit
    raw_args = next(n.value for n in kernel.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "args" for t in n.targets))
    assert isinstance(raw_args, ast.List)
    raw_source = (SOURCE / "_spmv_tle_cuda.cu").read_text(encoding="utf-8")
    entry = re.search(r'extern "C" __device__ void flagsparse_w1_spmv\((.*?)\)\s*\{', raw_source, re.S)
    assert entry is not None
    assert len(raw_args.elts) == len(entry.group(1).split(","))
    branch = next(n for n in kernel.body if isinstance(n, ast.If) and ast.unparse(n.test) == "FAMILY == 7")
    calls_07 = [n for node in branch.body for n in ast.walk(node) if isinstance(n, ast.Call)
                and ast.unparse(n.func) == "_portfolio_raw_language.call"]
    call_06 = next(n for n in ast.walk(branch.orelse[0]) if isinstance(n, ast.Call))
    assert len(calls_07) == 2
    assert all({key.arg for key in call.keywords} == {"output_indices"} for call in calls_07)
    assert {tuple(ast.literal_eval(call.keywords[0].value)) for call in calls_07} == {(4,), (4, 5)}
    assert not call_06.keywords
    # FlagTree 0.6/0.7 raw.call invokes func.make_llvm directly. CodeGenerator
    # passes builtin arguments unchanged, so a constexpr parameter must be
    # unwrapped explicitly; the official global-handle example has no wrapper.
    assert all(ast.unparse(call.args[0]) == "FUNCTION.value"
               for call in [*calls_07, call_06])
    prepare = functions["prepare_w1_raw"]
    dialect_calls = [n for n in ast.walk(prepare) if isinstance(n, ast.Call)
                     and ast.unparse(n.func) == "raw.dialect"]
    assert len(dialect_calls) == 2
    assert sorted("extern_func_name" in {k.arg for k in call.keywords} for call in dialect_calls) == [False, True]
    # A constexpr-bound Raw handle is not visited as a global source
    # dependency. Give ASTSource.hash the existing cache_key protocol instead
    # of falling back to CUDAJITFunction's process-local object address.
    identity = next(n.value for n in ast.walk(prepare) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "compile_identity" for t in n.targets))
    assert {k.arg for k in identity.keywords} >= {
        "source_sha256", "flagtree_version", "triton_version", "compiler_path",
        "compiler_version", "compiler_flags", "entry", "raw_family",
    }
    assert any(isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Attribute) and ast.unparse(t) == "function.cache_key" for t in n.targets
    ) for n in ast.walk(prepare))
    assert "raw_cache_key=function.cache_key" in ast.unparse(prepare)


def test_portfolio_benchmark_only_skips_explicit_capability_errors():
    tree = ast.parse((ROOT / "tests/test_spmv_csr.py").read_text(encoding="utf-8"))
    handler = next(n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)
                   and n.type is not None and ast.unparse(n.type) == "NotImplementedError")
    block = compile(ast.Module(body=handler.body, type_ignores=[]), "benchmark-error-handler", "exec")
    for algorithm, error, status in (
        ("csr_warp_private_reduce", policy.BackendCapabilityUnavailable("missing clang"), "SKIP"),
        ("csr_warp_private_reduce", NotImplementedError("Raw lowering failed"), "ERROR"),
        ("csr_alpha_line_raw", NotImplementedError("Raw lowering failed"), "ERROR"),
        ("csr_owner_selective_tle_atomic", NotImplementedError("layout lowering failed"), "ERROR"),
        ("csr_alpha_bucket_raw", policy.BackendCapabilityUnavailable("missing clang"), "SKIP"),
        ("row_vector", NotImplementedError("legacy unsupported combination"), "SKIP"),
    ):
        trace = Mock()
        namespace = dict(alg=algorithm, exc=error, row={}, failures=0,
                         csr_policy=policy, traceback=trace)
        exec(block, namespace)
        assert namespace["row"] == dict(status=status, reason=str(error))
        assert namespace["failures"] == int(status == "ERROR")
        assert trace.print_exc.call_count == int(status == "ERROR")


def test_coo_injected_index_error_does_not_capture_missing_capability_or_compile_error():
    """Strict fallback checks must not turn a missing compiler into a regex FAIL."""
    tree = ast.parse((ROOT / "tests/pytest/test_spmv_coo_accuracy.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    check = unittest.TestCase()
    for name in ("test_spmv_coo_runclass_fallback_and_isolation",
                 "test_spmv_coo_portfolio_mixed_fallback_and_contract"):
        function = functions[name]
        declaration = next(n for n in function.body if isinstance(n, ast.ClassDef)
                           and n.name == "InjectedIndexCompatibilityError")
        namespace = {}
        exec(compile(ast.Module(body=[declaration], type_ignores=[]), name, "exec"), namespace)
        expected = namespace[declaration.name]
        # Check the actual type chosen by the GPU test's assertion, without
        # importing its GPU module or constructing tensors.
        assertion = next(n for n in ast.walk(function) if isinstance(n, ast.Call)
                         and ast.unparse(n.func) == "pytest.raises"
                         and any(k.arg == "match" and isinstance(k.value, ast.Constant)
                                 and k.value.value == "int64 indices unsupported" for k in n.keywords))
        assert isinstance(assertion.args[0], ast.Name) and assertion.args[0].id == declaration.name
        assert issubclass(expected, RuntimeError)
        assert policy.is_index_compatibility_error(expected("int64 indices unsupported (injected)"))
        for fault in (policy.BackendCapabilityUnavailable("TLE raw CUDA requires clang >= 20"),
                      RuntimeError("Raw CUDA compilation failed")):
            with check.assertRaises(type(fault)) as caught:
                with check.assertRaisesRegex(expected, "int64 indices unsupported"):
                    raise fault
            assert caught.exception is fault


def test_nonraw_csr_specs_precision_and_strict_configuration():
    from dataclasses import replace
    caps = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                              scan=True, fp32_atomic=True, fp64_atomic=True)
    owner, boundary = policy.NONRAW_ALGORITHMS
    defaults = {
        owner: dict(block_nnz=64, blocks_per_program=4, owner_reuse=True, flush_mode="change",
                    num_warps=2, num_stages=1),
        boundary: dict(rows_per_program=8, block_nnz=128, num_warps=2, num_stages=1),
    }
    check = unittest.TestCase()
    for alg in policy.ALGORITHMS:
        assert policy.algorithm_spec(alg)["uses_tle_raw"] == (alg in policy.PORTFOLIO_RAW_ALGORITHMS or alg in policy.ALPHA_MODES)
    for alg in (owner, boundary):
        spec = policy.algorithm_spec(alg)
        assert alg in policy.NEW_ALGORITHMS
        assert spec["ops"] == ("non", "trans", "conj")
        assert spec["value_dtypes"] == policy.VALUE_DTYPES
        assert spec["index_dtypes"] == spec["indptr_dtypes"] == ("int32", "int64")
        assert spec["backends"] == ("cuda", "rocm")
        assert not spec["uses_tle"] and not spec["uses_tle_raw"]
        assert not spec["cross_call_plan_cache"]
        assert spec["transpose_strategy"] == "per_run_csr_rebuild"
        assert spec["validation"] == "hardware_unverified"
        assert spec["compute_dtype_by_input"] == dict(float16="float32", bfloat16="float32",
            float32="float64", float64="float64", complex64="complex64", complex128="complex128")
        assert spec["half_output_dtypes"] == {dt: (dt, "float32") for dt in ("float16", "bfloat16")}
        cfg, source, rejected = policy.resolve_config(alg, caps, return_rejections=True)
        assert cfg == defaults[alg] and source == "nonraw-conservative-v1" and rejected == []
        for key, choices in spec["config_candidates"].items():
            for choice in choices:
                supplied = {key: choice}
                resolved, source = policy.resolve_config(alg, caps, supplied)
                assert resolved == dict(defaults[alg], **supplied) and source == "explicit"
                assert supplied == {key: choice}
        for backend, width in (("cuda", 32), ("rocm", 64)):
            target = replace(caps, backend=backend, subgroup_width=width)
            for dtype in policy.VALUE_DTYPES:
                for op in spec["ops"]:
                    for indices, indptr in (("int32", "int32"), ("int64", "int32"),
                                             ("int32", "int64"), ("int64", "int64")):
                        policy.validate_support(alg, op, dtype, indices, indptr, target)
            assert policy.resolve_config(alg, target)[0] == defaults[alg]
        for feature in ("int64", "reduction", "scan"):
            missing = replace(caps, **{feature: None})
            with check.assertRaises(policy.BackendCapabilityUnavailable):
                policy.resolve_config(alg, missing)
            with check.assertRaises(policy.BackendCapabilityUnavailable):
                policy.validate_support(alg, "non", "float16", "int32", "int32", missing)
        for dtype in ("float32", "float64", "complex128"):
            with check.assertRaises(policy.BackendCapabilityUnavailable):
                policy.validate_support(alg, "non", dtype, "int32", "int64", replace(caps, fp64=False))
        for invalid in ({"block_nnz": True}, {"block_nnz": 48}, {"num_warps": 3},
                        {"num_warps": False}, {"num_stages": 2}, {"unrelated_field": 1},
                        {"workspace_limit_bytes": 0}, {"layout_mode": "compiler"}):
            with check.assertRaises(ValueError):
                policy.resolve_config(alg, caps, invalid)
        for invalid in ([], "", 0):
            with check.assertRaises(TypeError):
                policy.resolve_config(alg, caps, invalid)
        small = replace(caps, subgroup_width=64, max_threads_per_block=64)
        assert policy.resolve_config(alg, small)[0]["num_warps"] == 1
        with check.assertRaises(ValueError):
            policy.resolve_config(alg, small, {"num_warps": 2})
        for missing in (replace(caps, backend="cpu"), replace(caps, subgroup_width=0),
                        replace(caps, max_threads_per_block=0)):
            with check.assertRaises(policy.BackendCapabilityUnavailable):
                policy.resolve_config(alg, missing)
    for dtype, feature in (("float16", "fp32_atomic"), ("bfloat16", "fp32_atomic"),
                           ("complex64", "fp32_atomic"), ("float32", "fp64_atomic"),
                           ("float64", "fp64_atomic"), ("complex128", "fp64_atomic")):
        with check.assertRaises(policy.BackendCapabilityUnavailable):
            policy.validate_support(owner, "non", dtype, "int64", "int32", replace(caps, **{feature: None}))
        policy.validate_support(boundary, "non", dtype, "int64", "int32",
                                replace(caps, fp32_atomic=None, fp64_atomic=None))
    for invalid in ({"owner_reuse": 1}, {"blocks_per_program": True}, {"blocks_per_program": 3},
                    {"flush_mode": "never"}, {"rows_per_program": 8}):
        with check.assertRaises(ValueError):
            policy.resolve_config(owner, caps, invalid)
    for invalid in ({"rows_per_program": True}, {"rows_per_program": 4}, {"block_nnz": 32},
                    {"owner_reuse": True}, {"blocks_per_program": 4}, {"flush_mode": "change"}):
        with check.assertRaises(ValueError):
            policy.resolve_config(boundary, caps, invalid)


def test_nonraw_csr_query_and_native_dispatch_do_not_prepare_raw():
    tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    getter = functions["get_spmv_csr_algorithm_spec"]
    namespace = {"_csr_config": policy}
    exec(compile(ast.Module(body=[getter], type_ignores=[]), "nonraw-spec-query", "exec"), namespace)
    with patch.object(policy, "portfolio_tle_reason", side_effect=AssertionError("Raw probe")), \
         patch.object(policy, "abc_tle_reason", side_effect=AssertionError("TLE probe")):
        for alg in policy.NONRAW_ALGORITHMS:
            assert not namespace[getter.name](alg)["uses_tle_raw"]
    declared = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "SPMV_CSR_NEW_ALGORITHMS" for t in n.targets))
    assert set(policy.NONRAW_ALGORITHMS) <= set(ast.literal_eval(declared))
    dispatch = functions["_execute_spmv_route"]
    native = next(n for n in ast.walk(dispatch) if isinstance(n, ast.If)
                  and ast.unparse(n.test) == "alg in _csr_config.NONRAW_ALGORITHMS")
    assert "run_nonraw_spmv" in ast.unparse(native)
    kernels = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    gpu = {n.name: n for n in kernels.body if isinstance(n, ast.FunctionDef)}
    wrapper = ast.unparse(gpu["run_nonraw_spmv"])
    assert "owner_state_stream_kernel" in wrapper and "rowboundary_stream_kernel" in wrapper
    assert not any(name in wrapper for name in ("run_nnz_local_reduce", "run_abc", "run_portfolio",
                                                 "build_plan", "launch_w1_raw", "prepare_w1_raw"))
    assert "enable_fp_fusion=False" in wrapper
    # Scalar host names and histogram masks must never be used as fake TL APIs.
    heads = gpu["_rowboundary_heads"]
    histograms = [n for n in ast.walk(heads) if isinstance(n, ast.Call)
                  and ast.unparse(n.func) == "tl.histogram"]
    assert len(histograms) == 1
    assert {k.arg: ast.unparse(k.value) for k in histograms[0].keywords} == {"num_bins": "T", "mask": "active"}


def test_nonraw_spmm_multipanel_package_caps_and_storage_contract(monkeypatch):
    from dataclasses import replace
    from importlib.metadata import PackageNotFoundError
    csr, _ = _extension_policies()
    import importlib
    hcu = importlib.import_module(f"{csr.__package__}._hcu")
    checked_reason = hcu.tle_unavailable_reason
    monkeypatch.setattr(hcu, "tle_unavailable_reason", lambda required, **kw:
                        checked_reason(required, **{**kw, "primitives": required}))
    check = unittest.TestCase()
    alg = "csr_shared_multipanel"
    spec = csr.algorithm_spec(alg)
    assert spec["uses_tle"] and not spec["uses_tle_raw"] and spec["validation"] == "unverified"
    assert spec["value_dtypes"] == csr.DTYPES and spec["ops"] == ("non", "trans", "conj")
    assert spec["layouts"] == ("row", "col", "strided") and spec["compute_dtype"] == "native_component"
    assert spec["half_output_dtypes"] == {dt: (dt, "float32") for dt in ("float16", "bfloat16")}
    base = csr.BackendCaps("cuda", "cuda", "sm80", 32, 1024, (1, 2, 4, 8),
                           True, True, True, True, True, True, True, shared_memory_per_block=65536)
    for caps, version in ((base, "0.7.0"),
                          (replace(base, backend="rocm", target="hip", arch="gfx936", subgroup_width=64,
                                   compiler_backend="hcu"),
                           "0.7.1a1+hcu3.6")):
        assert csr.multipanel_tle_reason(caps, version) is None
        assert csr.multipanel_tle_reason(replace(caps, subgroup_width=16), version)
        assert csr.multipanel_tle_reason(caps, "0.7.0+hcu3.6")
        assert csr.multipanel_tle_reason(caps, "0.7.0+triton3.6")
        with patch("importlib.metadata.version", return_value=version):
            for dtype in csr.DTYPES:
                for layout in spec["layouts"]:
                    for op in spec["ops"]:
                        cfg, info = csr.resolve_config(alg, dtype, 33, layout, caps, op=op)
                        expected_panels = 1 if caps.compiler_backend == "hcu" else 2
                        assert cfg == dict(tile_rows=2, block_k=caps.subgroup_width,
                            block_n=caps.subgroup_width, panels=expected_panels, panel_accumulators=2,
                            num_warps=2 * expected_panels, num_stages=1, staging="shared")
                        element_bytes = dict(float16=2, bfloat16=2, float32=4, float64=8,
                                             complex64=8, complex128=16)[dtype]
                        assert info["shared_bytes"] == 2 * caps.subgroup_width * (element_bytes + 4)
                        assert info["hardware_validation"] == "unverified" and not info["uses_tle_raw"]
                        assert "workspace_bytes" not in cfg
            for rows in (1, 2):
                for panels in (1, 2, 4):
                    for staging in ("shared", "register"):
                        cfg, info = csr.resolve_config(alg, "float16", 1, "strided", caps,
                            dict(tile_rows=rows, panels=panels, staging=staging))
                        assert cfg["num_warps"] == rows * panels and info["config_source"] == "explicit"
                        assert bool(info["shared_bytes"]) == (staging == "shared")
            unknown_shared = replace(caps, shared_memory_per_block=0)
            with check.assertRaises(csr.BackendCapabilityUnavailable):
                csr.resolve_config(alg, "float16", 33, "row", unknown_shared)
            cfg, info = csr.resolve_config(alg, "float16", 33, "row", unknown_shared, {"staging": "register"})
            assert info["shared_bytes"] == 0 and cfg["staging"] == "register"
            with check.assertRaises(csr.BackendCapabilityUnavailable):
                csr.resolve_config(alg, "complex128", 33, "row", replace(caps, shared_memory_per_block=1))
            for invalid in ({"workspace_bytes": 256}, {"staging": "async"}, {"tile_rows": True},
                            {"panels": 3}, {"panel_accumulators": 3}, {"block_k": 16},
                            {"block_n": 16}, {"num_warps": 8}, {"num_stages": 2}):
                with check.assertRaises(ValueError):
                    csr.resolve_config(alg, "float16", 33, "row", caps, invalid)
            for feature in ("int64", "reduction", "fp64"):
                with check.assertRaises(csr.BackendCapabilityUnavailable):
                    csr.resolve_config(alg, "complex128", 33, "row", replace(caps, **{feature: None}))
            for feature in ("stable_sort", "scan"):
                with check.assertRaises(csr.BackendCapabilityUnavailable):
                    csr.resolve_config(alg, "float16", 33, "row", replace(caps, **{feature: None}), op="trans")
    with patch("importlib.metadata.version", side_effect=PackageNotFoundError("flagtree")):
        assert csr.multipanel_tle_reason(base)
        with check.assertRaises(csr.BackendCapabilityUnavailable):
            csr.resolve_config(alg, "float16", 33, "row", base)
    with patch("importlib.metadata.version", return_value="0.7.0"), \
         patch.dict(csr.BACKEND_PROFILES, {("cuda", alg): {"panels": 1}}), \
         patch.dict(csr.ARCH_PROFILES, {("cuda", "sm80", alg): {"panels": 3}}):
        cfg, info = csr.resolve_config(alg, "float16", 33, "row", base)
        assert cfg["panels"] == 1 and cfg["num_warps"] == 2 and len(info["config_rejections"]) == 1
        cfg, info = csr.resolve_config(alg, "float16", 33, "row", base, {"panels": 4})
        assert cfg["num_warps"] == 8 and info["config_source"] == "explicit"
