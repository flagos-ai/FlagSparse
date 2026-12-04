"""HIP wave/architecture routing checks without importing torch or a driver."""

import ast
import importlib.util
import sys
from dataclasses import replace
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest


SOURCE = Path(__file__).resolve().parents[2] / "src/flagsparse/sparse_operations"
spec = importlib.util.spec_from_file_location("_hip_spmv_policy", SOURCE / "_spmv_csr_config.py")
policy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = policy
spec.loader.exec_module(policy)


def caps(width=64, arch="gfx90a"):
    return policy.BackendCaps("rocm", arch, "hip", width, 1024, True, True, True)


def configure(target, *, mean=3, maximum=8, config=None, alg="auto", dtype="float64", transpose=False):
    """Execute the actual public prepare-route body with host-only inputs."""
    tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_configure_spmv_route")
    env = {
        "_csr_config": policy,
        "_spmv_backend_caps": lambda device: target,
        "_spmv_csr_default_backend": lambda: "segbin",
        "_spmv_op_to_name": lambda op: op,
        "_is_rocm_runtime": lambda: target.backend == "rocm",
        "_INDEX_LIMIT_INT32": 2**31 - 1,
        "torch": SimpleNamespace(float32="float32", float64="float64"),
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "spmv-route", "exec"), env)
    prepared = SimpleNamespace(
        data=SimpleNamespace(dtype=dtype, device="test", numel=lambda: int(128 * mean)),
        kernel_indices=SimpleNamespace(dtype="int64"),
        kernel_indptr=SimpleNamespace(dtype="int32"),
        n_rows=128, n_cols=256, max_row_nnz=maximum, transpose=transpose,
        op="trans" if transpose else "non", non_gather_plan=None,
    )
    return env[function.name](prepared, alg, config)


@pytest.mark.parametrize("width,arch", [(32, "gfx1100"), (64, "gfx90a"), (64, "gfx-new-dcu")])
def test_auto_uses_detected_wave_and_keeps_gfx936_staging_out(width, arch):
    prepared = configure(caps(width, arch), mean=3, maximum=16)
    tile = prepared.config["row_tile"]
    assert prepared.alg == "row_tile"
    assert tile["rows_per_program"] * tile["lanes_per_row"] == tile["num_warps"] * width
    assert tile["lanes_per_row"] == 8 and tile["loop_num_stages"] == 1
    assert f"wave{width}-row-tile-v1" in prepared.config_source
    long = configure(caps(width, arch), mean=width, maximum=width + 13)
    assert long.alg == "row_vector"
    assert long.config["row_vector"] == dict(block_nnz=2 * width, num_warps=1, loop_num_stages=1)


@pytest.mark.parametrize("arch", ["gfx936", "gfx936:sramecc+:xnack-"])
def test_measured_gfx936_profile_retains_its_selection_and_shape_tuning(arch):
    prepared = configure(caps(64, arch), mean=3, maximum=16)
    assert prepared.alg == "row_tile"
    assert prepared.config["row_tile"] == dict(
        rows_per_program=64, lanes_per_row=4, num_warps=1, loop_num_stages=2)
    assert configure(caps(64, arch), mean=128, maximum=256).alg == "row_tile"
    wrong_width = configure(caps(32, arch), mean=3)
    assert wrong_width.config["row_tile"]["loop_num_stages"] == 1
    assert wrong_width.config["row_tile"]["rows_per_program"] == 8


def test_explicit_configuration_and_transpose_keep_their_route():
    override = {"row_tile": {"rows_per_program": 8, "lanes_per_row": 16, "num_warps": 2}}
    prepared = configure(caps(), mean=256, maximum=512, config=override)
    assert prepared.alg == "row_tile" and prepared.config_source == "explicit"
    assert prepared.config["row_tile"] == dict(override["row_tile"], loop_num_stages=1)
    assert override == {"row_tile": {"rows_per_program": 8, "lanes_per_row": 16, "num_warps": 2}}
    assert configure(caps(), mean=256, maximum=512, transpose=True).alg == "row_tile"
    assert configure(caps(), mean=256, maximum=512, alg="row_tile").alg == "row_tile"
    cuda = replace(caps(), backend="cuda", target="cuda", arch="80", subgroup_width=32)
    old = configure(cuda, mean=256)
    assert old.alg == "legacy_segbin" and old.config_source == "legacy"


@pytest.mark.parametrize("width", [32, 64])
def test_hip_wave_profiles_respect_small_block_limits_and_explicit_validation(width):
    target = replace(caps(width), max_threads_per_block=width)
    cfg, _ = policy.resolve_config("row_tile", target, mean_row_nnz=5)
    assert cfg["row_tile"]["num_warps"] == 1
    assert cfg["row_tile"]["rows_per_program"] * cfg["row_tile"]["lanes_per_row"] == width
    with pytest.raises(ValueError, match="launch limits"):
        policy.resolve_config("row_vector", target, {"row_vector": {"num_warps": 2}})


@pytest.mark.parametrize("pointer_dtype", ["int32", "torch.int32", "int64"])
def test_position_width_checks_include_masked_lanes_and_preserve_int64(pointer_dtype):
    safe = dict(rows=73, nnz=901, max_row_nnz=32, indptr_dtype=pointer_dtype, rows_per_program=64, lanes_per_row=16)
    assert policy.hip_row_tile_uses_int32_positions(**safe) == (pointer_dtype != "int64")
    assert not policy.hip_row_tile_uses_int32_positions(**dict(safe, rows=2**31 - 32))
    assert not policy.hip_row_tile_uses_int32_positions(**dict(safe, nnz=2**31 - 8))
    assert not policy.hip_row_tile_uses_int32_positions(**dict(safe, nnz=-1))
    assert not policy.hip_row_tile_uses_int32_positions(**dict(
        safe, nnz=2**31 - 1 - 32, max_row_nnz=128, lanes_per_row=8))


def test_real_tile_widens_program_id_before_multiplication():
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "row_tile_real_kernel")
    branch = next(n for n in kernel.body if isinstance(n, ast.If) and ast.unparse(n.test) == "POSITION_64")
    assert ast.unparse(branch.body[0].value) == "tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)"
    assert ".to(tl.int64)" not in ast.unparse(branch.orelse[0].value)


@pytest.mark.parametrize("dtype,maximum,mean,expected", [
    ("float32", 8, 3, 1), ("float32", 16, 9, 0),
    ("float32", 32, 12, 4), ("float64", 24, 9, 3), ("float16", 24, 9, 0),
])
def test_fixed_loop_bounds_are_scoped_to_measured_architecture(dtype, maximum, mean, expected):
    options = dict(dtype=dtype, max_row_nnz=maximum, mean_row_nnz=mean, lanes_per_row=8)
    assert policy.hip_row_tile_fixed_steps(caps(64, "gfx936"), **options) == expected
    assert policy.hip_row_tile_fixed_steps(caps(64, "gfx90a"), **options) == 0
    assert policy.hip_row_tile_fixed_steps(caps(32, "gfx936"), **options) == 0


def test_direct_benchmark_and_production_use_same_loop_and_position_policy():
    for filename, function_name in (("_spmv_csr_kernels.py", "compute"),
                                    ("_spmv_csr_benchmark.py", "_prepared_row_tile_op")):
        tree = ast.parse((SOURCE / filename).read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function_name)
        attributes = {n.attr for n in ast.walk(function) if isinstance(n, ast.Attribute)}
        assert {"hip_row_tile_fixed_steps", "hip_row_tile_uses_int32_positions"} <= attributes
        launches = [n for n in ast.walk(function) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Subscript)
                    and (isinstance(n.func.value, ast.Name) and n.func.value.id == "row_tile_real_kernel"
                         or isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "row_tile_real_kernel")]
        assert len(launches) == 1
        fusion = next(k.value for k in launches[0].keywords if k.arg == "enable_fp_fusion")
        assert ast.unparse(fusion) == "prepared.data.dtype == torch.float32"


def test_prepare_run_and_mixed_default_restore_noncurrent_device():
    from tests.ci.test_spmv_csr_policy import runtime_namespace, runtime_tensor

    env, prepared, kernels = runtime_namespace()
    active, observed = [0], []

    @contextmanager
    def device_context(device):
        previous = active[0]
        active[0] = device
        try:
            yield
        finally:
            active[0] = previous

    def probe(stage):
        assert active[0] == 1, stage
        observed.append(stage)

    class Event:
        def __init__(self, **kwargs):
            probe("event_allocate")
        def record(self):
            probe("event_record")
        def synchronize(self):
            probe("event_sync")
        def elapsed_time(self, other):
            probe("event_elapsed")
            return 1.0

    env["_spmv_device_context"] = device_context
    env["_ACCEL"] = SimpleNamespace(Event=Event, synchronize=lambda: probe("device_sync"))
    prepared.data.device = 1
    vector = runtime_tensor()
    vector.device = 1
    def launch(p, x, y, *args):
        probe("kernel")
        return y
    kernels.compute.side_effect = launch
    env["flagsparse_spmv_csr_run"](prepared, vector, return_meta=True, timing=True)
    assert active[0] == 0 and "kernel" in observed and "event_record" in observed

    tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_spmv_csr")
    env["_normalize_spmv_index_fallback_policy"] = lambda p: p
    env["_prepare_spmv_csr_matrix"] = lambda *args, **kwargs: (
        prepared.data, prepared.kernel_indices, prepared.kernel_indptr, 3, 4, None, 7)
    env["PreparedCsrSpmv"] = lambda **kwargs: SimpleNamespace(**kwargs)
    env["_backend_name"] = lambda: "rocm"
    env["_mixed_spmx"].remember_registered_inputs = lambda p, originals: p
    def configure_on_device(p, *args):
        probe("prepare_plan")
        return p
    env["_configure_spmv_route"] = configure_on_device
    exec(compile(ast.Module(body=[function], type_ignores=[]), "prepare-spmv", "exec"), env)
    env["prepare_spmv_csr"](prepared.data, prepared.kernel_indices, prepared.kernel_indptr, (3, 4), op="non")
    assert active[0] == 0 and "prepare_plan" in observed

    env["torch"].is_tensor = lambda value: True
    env["_mixed_spmx"].spmv_needs_mixed = lambda *args: True
    def mixed_on_device(*args, **kwargs):
        probe("mixed_kernel")
        return "result"
    env["_mixed_spmx"].spmv_csr_mixed = mixed_on_device
    assert env["flagsparse_spmv_csr"](prepared.data, prepared.kernel_indices,
        prepared.kernel_indptr, vector, (3, 4)) == "result"
    assert active[0] == 0 and "mixed_kernel" in observed


def test_capability_query_uses_input_device_and_restores_caller():
    active, seen = [0], []
    @contextmanager
    def context(device):
        previous = active[0]
        active[0] = device
        try:
            yield
        finally:
            active[0] = previous
    def target():
        seen.append(active[0])
        return SimpleNamespace(backend="hip", arch=f"gfx-test-{active[0]}", warp_size=64)
    def properties(device):
        assert active[0] == device
        return SimpleNamespace(max_threads_per_block=1024)
    package_name = "_hip_spmv_caps_test"
    import types
    package = types.ModuleType(package_name)
    package.__path__ = []
    shared = types.ModuleType(package_name + "._spmm_csr_runtime")
    shared.backend_caps = lambda device: SimpleNamespace(fp32_atomic=True, fp64_atomic=True, int32_atomic=True,
                                                        shared_memory_per_block=65536)
    hcu = types.ModuleType(package_name + "._hcu")
    hcu.compiler_backend = lambda: "hcu"
    sys.modules[hcu.__name__] = hcu
    sys.modules[package_name], sys.modules[shared.__name__] = package, shared
    tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_spmv_backend_caps")
    env = dict(__package__=package_name, _backend_name=lambda: "rocm", _spmv_device_context=context,
               _csr_config=policy, _ACCEL=SimpleNamespace(get_device_properties=properties),
               triton=SimpleNamespace(runtime=SimpleNamespace(driver=SimpleNamespace(
                   active=SimpleNamespace(get_current_target=target)))))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "caps-spmv", "exec"), env)
    result = env[fn.name](1)
    assert result.arch == "gfx-test-1" and seen == [1] and active[0] == 0


@pytest.mark.parametrize("algorithm", ["row_tile", "row_vector", "row_split_reduce", "row_adaptive_split", "row_subgroup_stream"])
@pytest.mark.parametrize("transpose", [False, True])
def test_runtime_compute_dtype_uses_execution_matrix_and_excludes_subgroup_stream(algorithm, transpose):
    from copy import copy
    from tests.ci.test_spmv_csr_policy import runtime_namespace, runtime_tensor

    env, prepared, kernels = runtime_namespace()
    prepared.alg = prepared.alg_requested = algorithm
    prepared.config, prepared.config_source = policy.resolve_config(algorithm, prepared.backend_caps)
    prepared.n_cols = 4
    prepared.max_row_nnz = 200 if transpose else 16
    prepared.transpose = transpose
    execution = copy(prepared)
    execution.max_row_nnz = 16
    env["_spmv_execution_matrix"] = lambda p: execution
    def actual_accumulator(matrix):
        process = transpose or algorithm in ("row_split_reduce", "row_adaptive_split")
        assert matrix is (execution if process else prepared)
        return matrix.max_row_nnz <= 32
    kernels.uses_native_rocm_fp32_accumulation.side_effect = actual_accumulator
    _, metadata = env["flagsparse_spmv_csr_run"](prepared, runtime_tensor(), return_meta=True, timing=True)
    assert metadata["compute_dtype"] == ("float64" if algorithm == "row_subgroup_stream" else "float32")
    assert metadata["component_dtype"] == metadata["compute_dtype"]
    if algorithm == "row_subgroup_stream":
        kernels.uses_native_rocm_fp32_accumulation.assert_not_called()


def hcu_caps(**overrides):
    return replace(caps(64, "gfx936"), compiler_backend="hcu", scan=True,
                   fp32_atomic=True, fp64_atomic=True, int32_atomic=True,
                   shared_memory_per_block=65536, multiprocessor_count=104, **overrides)


@pytest.mark.parametrize("algorithm", policy.TLE_ALGORITHMS + policy.PORTFOLIO_ALGORITHMS)
def test_hcu_tle_profiles_use_wave64_and_reject_generic_amd(algorithm):
    target = hcu_caps()
    cfg, source = policy.resolve_config(algorithm, target)
    assert source.startswith("hcu-wave64")
    assert cfg["num_warps"] * 64 <= target.max_threads_per_block
    assert cfg["num_warps"] in (1, 2)
    policy.validate_support(algorithm, "non", "float64", "int64", "int32", target)
    policy.validate_hcu_tle_resources(algorithm, cfg, target, "complex128")
    with pytest.raises(policy.BackendCapabilityUnavailable):
        policy.resolve_config(algorithm, replace(target, compiler_backend="amd"))
    with pytest.raises(policy.BackendCapabilityUnavailable):
        policy.resolve_config(algorithm, replace(target, subgroup_width=32))


def test_hcu_shared_product_budget_accounts_for_complex_components():
    target = hcu_caps()
    cfg, _ = policy.resolve_config("csr_rowwindow_smem_reduce", target)
    size = cfg["block_nnz"] * 16  # complex128: two FP64 components
    policy.validate_hcu_tle_resources("csr_rowwindow_smem_reduce", cfg,
                                      replace(target, shared_memory_per_block=size), "complex128")
    with pytest.raises(policy.BackendCapabilityUnavailable, match="LDS"):
        policy.validate_hcu_tle_resources("csr_rowwindow_smem_reduce", cfg,
                                          replace(target, shared_memory_per_block=size - 1), "complex128")


@pytest.mark.parametrize("algorithm,expected", [
    ("csr_owner_state_stream_atomic", 1), ("csr_rowboundary_stream_reduce", 2),
    ("csr_row_scalar_strip", 1), ("csr_row_scalar_bound", 1),
    ("csr_short_rowqueue_vector", 2), ("csr_longrow_queue_atomic", 2),
    ("csr_transpose_sharded_atomic", 2),
])
def test_hcu_pure_triton_launch_fits_the_kernel_working_set(algorithm, expected):
    cfg, _ = policy.resolve_config(algorithm, hcu_caps())
    assert cfg["num_warps"] == expected
    explicit, source = policy.resolve_config(algorithm, hcu_caps(), {"num_warps": 4})
    assert explicit["num_warps"] == 4 and source == "explicit"


def test_hcu_gate_uses_distribution_compiler_and_specific_primitive_set():
    spec = importlib.util.spec_from_file_location("_hcu_capability_test", SOURCE / "_hcu.py")
    hcu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hcu)
    known = dict(package_version=hcu.FLAGTREE_VERSION, compiler_backend="hcu",
                 primitives=hcu.REVIEWED_TLE_PRIMITIVES)
    assert hcu.tle_unavailable_reason(("gpu.alloc", "gpu.set_layout", "raw.call"), **known) is None
    for changes in ({"package_version": "0.7.0+hcu3.6"}, {"compiler_backend": "amd"},
                    {"subgroup_width": 32}, {"target": "cuda"}, {"primitives": ("gpu.alloc",)}):
        assert hcu.tle_unavailable_reason(("gpu.set_layout",), **dict(known, **changes))
    # A multi-backend union cannot enable NVIDIA-only primitives on HCU.
    assert hcu.tle_unavailable_reason(("pipe",), **dict(known, primitives=tuple(known["primitives"]) + ("pipe",)))


def test_hcu_thread_layout_uses_two_full_waves_and_cuda_geometry_is_unchanged():
    import types
    package_name = "_hcu_layout_tests"
    package = types.ModuleType(package_name)
    package.__path__ = []
    sys.modules[package_name] = package
    sys.modules[package_name + "._spmv_csr_config"] = policy
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_thread_layout")
    gpu = SimpleNamespace(BlockEncoding=lambda *args: args, SlicedEncoding=lambda axis, parent: (axis, parent))
    env = dict(__package__=package_name, _abc_tle=SimpleNamespace(gpu=gpu))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "hcu-layout", "exec"), env)
    config = dict(layout_mode="explicit", lanes_per_row=8, num_warps=2)
    assert env[fn.name]("csr_static_layout_reduce", config)[0][1] == [4, 8]
    assert env[fn.name]("csr_static_layout_reduce", config, hcu_caps())[0][1] == [8, 8]
    assert env[fn.name]("csr_vector_layout_reduce", config, hcu_caps())[0][1] == [1, 64]


@pytest.mark.parametrize("algorithm", policy.THREE_TIER_ALGORITHMS + policy.COOPERATIVE_ALGORITHMS)
@pytest.mark.parametrize("limit", [64, 128, 256, 1024])
def test_hcu_cooperative_and_three_tier_default_waves_follow_128_element_tiles(algorithm, limit):
    target = replace(hcu_caps(), max_threads_per_block=limit)
    cfg, _ = policy.resolve_config(algorithm, target)
    assert cfg["producer_num_warps"] == min(2, limit // 64)
    assert cfg["num_warps"] == min(2, limit // 64)
    assert cfg["block_nnz"] == 128
    if algorithm in policy.THREE_TIER_ALGORITHMS:
        assert cfg["rows_per_program"] == 128
    else:
        assert cfg["rows_per_program"] * cfg["lanes_per_row"] == 128


@pytest.mark.parametrize("algorithm", policy.THREE_TIER_ALGORITHMS + policy.COOPERATIVE_ALGORITHMS)
@pytest.mark.parametrize("block_nnz,expected_waves", [(64, 1), (128, 2), (256, 4)])
def test_hcu_cooperative_consumers_follow_final_nnz_tile_without_overriding_tuning(
        algorithm, block_nnz, expected_waves):
    config = {"block_nnz": block_nnz}
    cfg, source = policy.resolve_config(algorithm, hcu_caps(), config)
    assert cfg["num_warps"] == expected_waves
    assert cfg["producer_num_warps"] == 2
    assert source == "explicit" and config == {"block_nnz": block_nnz}
    explicit = dict(config, num_warps=8, producer_num_warps=4)
    tuned, _ = policy.resolve_config(algorithm, hcu_caps(), explicit)
    assert tuned["num_warps"] == 8 and tuned["producer_num_warps"] == 4


@pytest.mark.parametrize("algorithm", policy.THREE_TIER_ALGORITHMS + policy.COOPERATIVE_ALGORITHMS)
def test_hcu_queue_producer_counts_follow_scalar_or_two_dimensional_tiles(algorithm):
    smaller = {"rows_per_program": 32} if algorithm in policy.THREE_TIER_ALGORITHMS else {
        "rows_per_program": 4, "lanes_per_row": 8}
    cfg, _ = policy.resolve_config(algorithm, hcu_caps(), smaller)
    assert cfg["producer_num_warps"] == 1 and cfg["num_warps"] == 2
    # A large producer tile keeps the established two-wave register budget.
    if algorithm in policy.COOPERATIVE_ALGORITHMS:
        larger, _ = policy.resolve_config(algorithm, hcu_caps(), {"rows_per_program": 32, "lanes_per_row": 64})
        assert larger["producer_num_warps"] == 2


@pytest.mark.parametrize("algorithm", policy.THREE_TIER_ALGORITHMS + policy.COOPERATIVE_ALGORITHMS)
def test_queue_wave_adjustment_leaves_cuda_and_generic_hip_defaults_unchanged(algorithm):
    for target in (
        replace(hcu_caps(), backend="cuda", target="cuda", subgroup_width=32, arch="80", compiler_backend="nvidia"),
        replace(hcu_caps(), compiler_backend="amd", arch="gfx90a"),
    ):
        cfg, _ = policy.resolve_config(algorithm, target)
        assert cfg["producer_num_warps"] == 2 and cfg["num_warps"] == 4

