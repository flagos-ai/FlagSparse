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


def test_hcu_graph_excludes_rebuilds_and_unsafe_eager_plans():
    for alg in policy.list_algorithms("trans", backend="rocm"):
        reason = policy.hcu_graph_skip_reason(alg, True)
        assert bool(reason) == (alg not in ("csr_transpose_sharded_atomic", "csr_alpha_transpose_raw"))
    for alg in ("row_split_reduce", "row_adaptive_split", "legacy_bucket_vector",
                "csr_nnz_tile_reduce", "csr_alpha_merge_boundary_raw", "csr_alpha_bucket_raw",
                "csr_alpha_adaptive_raw"):
        assert policy.hcu_graph_skip_reason(alg, False)
    for alg in (*policy.NONRAW_ALGORITHMS, policy.ALPHA_TLE_ALGORITHM, "csr_alpha_scalar_raw"):
        assert policy.hcu_graph_skip_reason(alg, False) is None


@pytest.mark.parametrize("alg,transpose", [
    ("csr_alpha_scalar_raw", True), ("csr_alpha_merge_boundary_raw", False),
])
def test_external_hcu_capture_stops_before_unsafe_kernel(alg, transpose):
    from tests.ci.test_spmv_csr_policy import runtime_namespace, runtime_tensor

    env, p, kernels = runtime_namespace()
    p.backend_caps = replace(caps(), compiler_backend="hcu")
    p.alg = p.alg_requested = alg
    p.transpose = transpose
    env["torch"].cuda = SimpleNamespace(is_current_stream_capturing=lambda: True)
    with pytest.raises(RuntimeError, match="HCU"):
        env["flagsparse_spmv_csr_run"](p, runtime_tensor())
    kernels.compute.assert_not_called()


@pytest.mark.parametrize("hcu", [False, True])
def test_csr_transpose_repeat_length_and_empty_rows(monkeypatch, hcu):
    from tests.ci.test_hip_benchmark_metrics import load_functions
    torch = pytest.importorskip("torch")
    repeat = torch.repeat_interleave
    calls = []

    def observed(*args, **kwargs):
        calls.append(kwargs)
        return repeat(*args, **kwargs)

    monkeypatch.setattr(torch, "repeat_interleave", observed)
    name = "_transpose_csr_for_spmv"
    fn = load_functions("src/flagsparse/sparse_operations/spmv_csr.py", [name], torch=torch,
                        _gather_values=lambda a, order: a[order], _INDEX_LIMIT_INT32=2**31-1)[name]
    data = torch.arange(5, dtype=torch.float32)
    col = torch.tensor([1, 1, 3, 0, 3], dtype=torch.int32)
    ptr = torch.tensor([0, 0, 3, 5], dtype=torch.int32)
    v, c, p, shape = fn(data, col, ptr, (3, 4), hcu=hcu)
    assert calls == ([{"output_size": 5}] if hcu else [{}])
    assert shape == (4, 3) and v.tolist() == [3, 0, 1, 2, 4]
    assert c.tolist() == [2, 1, 1, 1, 2] and p.tolist() == [0, 1, 3, 3, 5]


def test_hcu_ordinary_submission_is_scoped_and_rechecks_each_buffer(monkeypatch):
    from contextlib import nullcontext
    from tests.ci.test_hip_benchmark_metrics import load_functions

    class Tensor:
        device, ndim, dtype = "device", 1, "float32"

        def __init__(self, address):
            self.address = address

        def numel(self):
            return 8

        def is_conj(self):
            return False

        is_neg = is_conj
        is_complex = is_conj

        def is_contiguous(self):
            return self.stride(0) == 1

        def stride(self, dim):
            return 1

        def untyped_storage(self):
            return SimpleNamespace(data_ptr=lambda: self.address)

    def launch(p, x, out, timing, phase, *, hcu_output_only):
        assert hcu_output_only and not timing
        return out

    kernels = SimpleNamespace(run_nonraw_spmv=launch, run_alpha_spmv=launch,
                              compute=lambda p, x, out, alg, cfg, *, hcu_launch=None: out)
    monkeypatch.setitem(sys.modules, "_hcu_test_route", SimpleNamespace(_spmv_csr_kernels=kernels))
    torch = SimpleNamespace(Tensor=Tensor, float16="f16", bfloat16="bf16", float32="float32", int64="int64",
                            is_tensor=lambda x: isinstance(x, Tensor),
                            _C=SimpleNamespace(_overlaps=lambda a, b: a is b))
    env = load_functions("src/flagsparse/sparse_operations/spmv_csr.py",
                         ["_bind_hcu_csr_run", "_spmv_uses_int64_indices"],
                         __package__="_hcu_test_route", _csr_config=policy, PreparedCsrSpmv=SimpleNamespace,
                         torch=torch, _spmv_phase=None, _spmv_device_context=lambda dev: nullcontext())
    run = env["_bind_hcu_csr_run"](lambda *args, **kwargs: "generic")
    a, col, ptr, x, out, original = map(Tensor, range(6))
    hcu = replace(caps(), compiler_backend="hcu")
    p = SimpleNamespace(backend_caps=hcu, data=a, kernel_indices=col, kernel_indptr=ptr, n_rows=8, n_cols=8,
                        non_gather_plan=None, original_inputs=(original, col, ptr), transpose=False,
                        rocm_nnz_plan=None, config={}, _hcu_launch=None)
    for p.alg in (*policy.NONRAW_ALGORITHMS, policy.ALPHA_TLE_ALGORITHM,
                  "csr_alpha_vector_raw", "csr_alpha_vector_prefetch_raw",
                  "row_vector", "row_tile", "csr_row_tile_bounded"):
        assert run(p, x, out=out) is out
        for invalid in (original, x, Tensor(a.address)):
            with pytest.raises(ValueError, match="overlap"):
                run(p, x, out=invalid)
        for override in (dict(config={}), dict(op="trans"), dict(return_meta=True), dict(timing=True)):
            assert run(p, x, out=out, **override) == "generic"
    for p.backend_caps in (caps(), replace(hcu, backend="cuda", target="cuda"), replace(hcu, subgroup_width=32)):
        assert run(p, x, out=out) == "generic"
    p.backend_caps = hcu
    p.rocm_nnz_plan = {}
    assert run(p, x, out=out) == "generic"
    p.rocm_nnz_plan = None
    out.stride = lambda dim: 2
    assert run(p, x, out=out) == "generic"
    del out.stride
    col.dtype = "int64"
    assert run(p, x, out=out) == "generic"

    # V2 must enter the Alpha output-only path to reach both Merge launchers.
    # V1 and diagnostics must keep the original generic path for comparison.
    col.dtype = "int32"
    kernels.run_nonraw_spmv = lambda *args, **kwargs: pytest.fail("wrong Merge family")
    for p.alg in ("csr_alpha_merge_boundary_raw", "csr_alpha_merge_run_boundary_raw",
                  "csr_alpha_merge_grid_raw", "csr_alpha_nnz_wave_raw", "csr_alpha_nnz_batch_raw"):
        for p._hcu_launch in (None, SimpleNamespace(entry=None)):
            assert run(p, x, out=out) == "generic"
        p._hcu_launch = SimpleNamespace(merge_main=object(), merge_fixup=object())
        assert run(p, x, out=out) is out
        assert run(p, x, out=out, return_meta=True) == "generic"
        with pytest.raises(ValueError, match="overlap"):
            run(p, x, out=x)
        ptr.dtype = "int64"
        assert run(p, x, out=out) == "generic"
        ptr.dtype = "int32"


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
        op="trans" if transpose else "non", non_gather_plan=None, opt_max_segments=None,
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
        launches = []
        for node in ast.walk(function):
            if not isinstance(node, ast.Call):
                continue
            launch = node.func.orelse if isinstance(node.func, ast.IfExp) else node.func
            if isinstance(launch, ast.Subscript) and ast.unparse(launch.value).split(".")[-1] == "row_tile_real_kernel":
                if isinstance(node.func, ast.IfExp):
                    assert ast.unparse(node.func.body) == "hcu_launch.bind(row_tile_real_kernel, grid)"
                launches.append(node)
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


@pytest.mark.parametrize("warps", [1, 2, 4, 8])
def test_hcu_large_row_grid(warps):
    limit = (1 << 32) // (64 * warps)
    for rows in (0, 1, limit - 1, limit, limit + 1, 21413602):
        step = policy.hcu_row_launch_size(rows, warps)
        assert step == min(rows, limit - 1)
        assert step * warps * 64 < 2**32


@pytest.mark.parametrize("dynamic", [True, False])
def test_hcu_rowpar_launch_offsets(dynamic):
    import numpy as np
    from tests.ci.test_hip_benchmark_metrics import load_functions

    rows = 21413602
    # Virtual views avoid allocating the 21M-row matrix.
    class View:
        dtype = "float64"
        device = "hcu"
        def __init__(self, offset=0):
            self.offset = offset
        def __getitem__(self, item):
            return View(item.start)
        def resolve_neg(self):
            return self
    launches = []
    class Kernel:
        def __getitem__(self, grid):
            def invoke(data, indices, ptr, x, out, *args, **kw):
                assert grid[0] * 64 * kw["num_warps"] < 2**32
                assert ptr.offset == out.offset and data is a and x is rhs
                launches.append((ptr.offset, grid[0]))
            return invoke
    a, rhs, out = View(), View(), View()
    p = SimpleNamespace(n_rows=rows, data=a, kernel_indices=View(), kernel_indptr=View(),
                        block_nnz=256, max_segments=1, _baseline_compute_dtype="float64", backend_caps=hcu_caps())
    name = "_hcu_rowpar_real" if dynamic else "_triton_spmv_csr_impl_rowpar"
    api = load_functions("src/flagsparse/sparse_operations/spmv_csr.py", [name],
                         _csr_config=policy, torch=np, tl=np, _hcu_rowpar_real_kernel=Kernel(),
                         _spmv_csr_real_kernel=Kernel(), _is_complex_dtype=lambda d: False,
                         _is_xpu_runtime=lambda: False, _get_spmv_baseline_data=lambda p: ("float64", a))
    assert (api[name](p, rhs, out) if dynamic else api[name](p, rhs, "float64", out)) is out
    assert launches == [(0, 16777215), (16777215, rows - 16777215)]


@pytest.mark.parametrize("mode", ["compact", "fixed"])
def test_hcu_nnz_output_row_batches(mode):
    from contextlib import nullcontext
    from tests.ci.test_hip_benchmark_metrics import load_functions

    torch = pytest.importorskip("torch")
    observed = []

    class Output:
        def __getitem__(self, grid):
            def launch(acc, ptr, out, first, end, *args, **kw):
                assert grid == (end - first,) and acc.shape[0] == grid[0]
                observed.append((first, end))
                out[first:end] = acc
            return launch

    ns = load_functions("src/flagsparse/sparse_operations/_spmv_csr_nnz.py",
                        ["_mixed_compute_bytes", "_tile_stage", "_run_mixed_fixed", "run_mixed"],
                        torch=torch, triton=SimpleNamespace(cdiv=lambda n, d: (n+d-1)//d),
                        _mixed_nnz_output=Output())
    p = SimpleNamespace(data=torch.empty(0), kernel_indptr=torch.zeros(8, dtype=torch.int32))
    cfg = dict(plan_mode=mode, block_nnz=128, reduce_block_size=256, workspace_bytes=4096, num_warps=4)
    out = torch.full((7, 1), float("nan"))
    ns["run_mixed"](p, torch.ones(1, 1), out, cfg, SimpleNamespace(measure=lambda label: nullcontext()),
                    row_limit=3)
    assert observed == [(0, 3), (3, 6), (6, 7)]
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize("algorithm", ["csr_nnz_local_reduce_atomic", *policy.ABC_ATOMIC_ALGORITHMS])
def test_hcu_vector_write_default_on_gfx936_only(algorithm):
    target = hcu_caps()
    opts = {"hcu_vector_write": True}
    for arch in ("gfx936", "gfx936:sramecc+:xnack-"):
        device = replace(target, arch=arch)
        assert policy.resolve_config(algorithm, device)[0]["hcu_vector_write"]
        assert not policy.resolve_config(algorithm, device, {"hcu_vector_write": False})[0]["hcu_vector_write"]
    other = replace(target, arch="gfx926")
    assert not policy.resolve_config(algorithm, other)[0]["hcu_vector_write"]
    assert policy.resolve_config(algorithm, other, opts)[0]["hcu_vector_write"]
    if algorithm in ("csr_merge_classified_atomic", "csr_merge_smem_atomic"):
        assert not policy.resolve_config(algorithm, target, {"hcu_atomic_scope": "sys"})[0]["hcu_vector_write"]
    with pytest.raises(ValueError):
        policy.resolve_config(algorithm, target, {"hcu_vector_write": 1})
    with pytest.raises(ValueError):
        policy.resolve_config(algorithm, target, dict(opts, hcu_atomic_scope="sys"))
    with pytest.raises(ValueError):
        policy.resolve_config(algorithm, replace(target, backend="cuda", target="cuda",
                                                compiler_backend="nvidia", subgroup_width=32), opts)


@pytest.mark.parametrize("algorithm", policy.ALPHA_ALGORITHMS)
def test_hcu_alpha_defaults_preserve_thread_budget_and_cuda_profile(algorithm):
    target = hcu_caps()
    cfg, source = policy.resolve_alpha_config(algorithm, target)
    assert cfg["num_warps"] * target.subgroup_width == 128
    assert source == "hcu-wave64-alpha-unverified-v1"
    cuda = replace(target, backend="cuda", target="cuda", compiler_backend="cuda", subgroup_width=32)
    cuda_cfg, cuda_source = policy.resolve_alpha_config(algorithm, cuda)
    assert cuda_cfg["num_warps"] == 4
    assert cuda_source == "alpha-conservative-unverified-v1"
    if "events_per_thread" in cfg:
        assert cfg["events_per_thread"] == 4 and cuda_cfg["events_per_thread"] == 8
    if "grid_blocks" in cfg:
        assert cfg["grid_blocks"] == 256 and cuda_cfg["grid_blocks"] == 128
    explicit, source = policy.resolve_alpha_config(algorithm, target, {"num_warps": 4})
    assert explicit["num_warps"] == 4 and source == "explicit"


@pytest.mark.parametrize("algorithm", tuple(policy.ALPHA_MODES))
@pytest.mark.parametrize("warps", [1, 2, 4, 8])
def test_hcu_alpha_arena_covers_all_live_phases(algorithm, warps):
    target = hcu_caps()
    supplied = {"num_warps": warps}
    if policy.ALPHA_MODES[algorithm] in (20, 21) and warps == 8:
        with pytest.raises(ValueError, match="event tile"):
            policy.resolve_alpha_config(algorithm, target, supplied)
        return
    cfg, _ = policy.resolve_alpha_config(algorithm, target, supplied)
    resource = policy.hcu_alpha_resources(algorithm, cfg, target)
    threads, tile, size = 64 * warps, resource["tile_capacity"], resource["scratch_bytes"]
    assert tile >= threads and tile >= cfg.get("block_nnz", 0)
    assert tile >= threads * cfg.get("events_per_thread", 1)
    assert size >= 16 * tile + 8 * tile + 8 * (tile + 2)  # merge staging
    assert size >= 2 * threads * (8 + 16)  # complex boundary export
    assert size >= 2 * (tile + threads) * 8  # complex product/compaction
    if policy.ALPHA_MODES[algorithm] in (20, 21, 22, 23, 24, 25):
        policy.resolve_alpha_config(algorithm, replace(target, shared_memory_per_block=size), supplied)
        with pytest.raises(policy.BackendCapabilityUnavailable, match="LDS"):
            policy.resolve_alpha_config(algorithm, replace(target, shared_memory_per_block=size - 1), supplied)


@pytest.mark.parametrize("nnz,rows,width", [(0, 0, 2), (31, 1, 16), (32, 1, 32),
                                          (127, 2, 32), (128, 2, 64)])
def test_hcu_alpha_half_wave_width(nnz, rows, width):
    assert policy.hcu_alpha_vector_width(nnz, rows) == width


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


def _merge_kernel_functions(names, namespace):
    """Execute selected production functions; do not duplicate their algorithm."""
    tree = ast.parse((SOURCE / "_spmv_csr_kernels.py").read_text(encoding="utf-8"))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in functions} == set(names)
    for function in functions:
        function.decorator_list = []
    exec(compile(ast.Module(body=functions, type_ignores=[]), "merge-kernel", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("compiler,algorithm", [
    ("hcu", "csr_merge_classified_atomic"),
    ("amd", "csr_merge_classified_atomic"),
    ("nvidia", "csr_merge_classified_atomic"),
    ("hcu", "csr_merge_smem_atomic"),
    ("nvidia", "csr_merge_smem_atomic"),
])
@pytest.mark.parametrize("dtype,accumulator", [("float16", "float32"), ("float32", "float64")])
def test_classified_fragment_specialization_is_hcu_only(monkeypatch, compiler, algorithm, dtype, accumulator):
    _assert_merge_launch(monkeypatch, compiler, algorithm, dtype, accumulator)


def _assert_merge_launch(monkeypatch, compiler, algorithm, dtype, accumulator, overrides=None):
    import types

    target = hcu_caps()
    if compiler == "amd":
        target = replace(target, compiler_backend=compiler, arch="gfx90a")
    elif compiler == "nvidia":
        target = replace(target, backend="cuda", target="cuda", arch="80",
                         subgroup_width=32, compiler_backend=compiler)
    config, _ = policy.resolve_config(algorithm, target, overrides)
    package = types.ModuleType("_merge_dispatch_test")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, package.__name__ + "._spmv_csr_config", policy)

    class Tensor:
        device = "test-device"
        def __init__(self, dtype, size=19):
            self.dtype, self.size, self.zero_calls = dtype, size, 0
        def is_complex(self):
            return False
        def resolve_conj(self):
            return self
        resolve_neg = resolve_conj
        def numel(self):
            return self.size
        def stride(self, axis=None):
            return 3 if axis is not None else (3,)
        def zero_(self):
            self.zero_calls += 1

    launches = []
    class Kernel:
        def __init__(self, name):
            self.name = name
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((self.name, grid, args, kwargs))

    torch = SimpleNamespace(**{name: name for name in ("float32", "float64", "complex64", "complex128")})
    namespace = _merge_kernel_functions({"run_abc"}, dict(
        __package__=package.__name__, torch=torch,
        tl=SimpleNamespace(float32="float32", float64="float64"),
        triton=SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
        abc_merge_classified_kernel=Kernel("classified"), abc_merge_smem_kernel=Kernel("smem")))
    prepared = SimpleNamespace(
        alg=algorithm, config=config, backend_caps=target, n_rows=7,
        data=Tensor(dtype, 65537), kernel_indices=Tensor("int32"),
        kernel_indptr=Tensor("int64"), compiler_environment={})
    vector, output = Tensor(dtype), Tensor(accumulator, 7)
    actual, metadata = namespace["run_abc"](
        prepared, vector, output, True, lambda fn, timing: (fn(), .25))
    assert actual is output and output.zero_calls == 1 and len(launches) == 1
    name, grid, args, keywords = launches[0]
    assert name == ("classified" if algorithm == "csr_merge_classified_atomic" else "smem")
    assert keywords["ACC"] == accumulator and keywords["enable_fp_fusion"] is False
    assert keywords["num_warps"] == config["num_warps"]
    assert keywords["FAST"] is config["single_row_fastpath"]
    assert keywords["HCU_VECTOR"] is config.get("hcu_vector_write", False)
    assert keywords["ATOMIC_SCOPE"] == (config["hcu_atomic_scope"] if compiler == "hcu" else "gpu")
    assert metadata["atomic_memory_scope"] == keywords["ATOMIC_SCOPE"]
    assert args[3] is vector and args[4] is output
    tile = config["strips_per_program"] * config["events_per_strip"]
    assert grid == ((prepared.n_rows + prepared.data.numel() + tile - 1) // tile,)
    if name == "classified":
        fragment_atomics = compiler == "hcu" and config["hcu_fragment_merge"] == "strip_atomics"
        assert keywords["HCU_FRAGMENT_ATOMICS"] is fragment_atomics
        assert metadata["fragment_merge_strategy"] == (
            "strip_atomics" if fragment_atomics else "cta_segmented_scan")
        assert metadata["atomic_scope"] == (
            "strip_boundary_fragments" if fragment_atomics else "cross_program_row_fragments")
    else:
        assert "HCU_FRAGMENT_ATOMICS" not in keywords
        assert metadata["fragment_merge_strategy"] == "native"


@pytest.mark.parametrize("strips,events", [(64, 4), (64, 2), (32, 4), (32, 2)])
@pytest.mark.parametrize("warps", [1, 2])
@pytest.mark.parametrize("strategy", ["strip_atomics", "cta_segmented_scan"])
@pytest.mark.parametrize("dtype,accumulator", [("float16", "float32"), ("float32", "float64")])
def test_hcu_classified_block_shapes_and_fragment_strategies(
        monkeypatch, strips, events, warps, strategy, dtype, accumulator):
    overrides = dict(strips_per_program=strips, events_per_strip=events,
                     num_warps=warps, hcu_fragment_merge=strategy)
    config, source = policy.resolve_config("csr_merge_classified_atomic", hcu_caps(), overrides)
    assert source == "explicit" and all(config[key] == value for key, value in overrides.items())
    _assert_merge_launch(monkeypatch, "hcu", "csr_merge_classified_atomic", dtype, accumulator, overrides)


def test_classified_block_experiments_preserve_backend_defaults_and_validate_scope():
    hcu = hcu_caps()
    targets = [hcu, replace(hcu, compiler_backend="amd", arch="gfx90a"),
               replace(hcu, compiler_backend="nvidia", backend="cuda", target="cuda",
                       subgroup_width=32, arch="80")]
    for target in targets:
        hcu_target = target.compiler_backend == "hcu"
        config, _ = policy.resolve_config("csr_merge_classified_atomic", target)
        assert (config["strips_per_program"], config["events_per_strip"], config["num_warps"]) == (
            (64, 4, 2) if hcu_target else (128, 4, 4))
        if hcu_target:
            assert config["hcu_fragment_merge"] == "cta_segmented_scan"
            assert config["hcu_atomic_scope"] == "gpu"
        else:
            assert "hcu_fragment_merge" not in config
            assert "hcu_atomic_scope" not in config
            with pytest.raises(ValueError, match="unused"):
                policy.resolve_config("csr_merge_classified_atomic", target,
                                      {"hcu_atomic_scope": "sys"})
            with pytest.raises(ValueError, match="unused"):
                policy.resolve_config("csr_merge_classified_atomic", target,
                                      {"hcu_fragment_merge": "cta_segmented_scan"})
    for algorithm in ("csr_aligned_vector_reduce", "csr_merge_smem_atomic"):
        with pytest.raises(ValueError, match="unused"):
            policy.resolve_config(algorithm, hcu, {"hcu_fragment_merge": "strip_atomics"})
    for invalid in ("invalid", None, 1, True):
        with pytest.raises(ValueError, match="hcu_fragment_merge"):
            policy.resolve_config("csr_merge_classified_atomic", hcu, {"hcu_fragment_merge": invalid})


@pytest.mark.parametrize("algorithm", ["csr_merge_classified_atomic", "csr_merge_smem_atomic"])
def test_hcu_merge_atomic_scope_validation_and_launch(monkeypatch, algorithm):
    for scope in ("gpu", "sys"):
        _assert_merge_launch(monkeypatch, "hcu", algorithm, "float64", "float64",
                             {"hcu_atomic_scope": scope})
    for invalid in ("cta", "system", None, 1, True):
        with pytest.raises(ValueError, match="hcu_atomic_scope"):
            policy.resolve_config(algorithm, hcu_caps(), {"hcu_atomic_scope": invalid})


def _numpy_kernel_language():
    """Minimal eager TL surface for the actual kernel, not a GPU/compiler emulator."""
    import numpy as np

    class Tensor(np.ndarray):
        def to(self, dtype):
            return array(np.asarray(self).astype(dtype))
        def __getitem__(self, key):
            return array(super().__getitem__(key))
    def array(value):
        return np.asarray(value).view(Tensor)
    class Pointer:
        def __init__(self, data, index=0):
            self.data, self.index = data, np.asarray(index)
        def __add__(self, offset):
            return Pointer(self.data, self.index + offset)

    class Language:
        int64, int32, int1 = np.int64, np.int32, np.bool_
        float64, float32, constexpr = np.float64, np.float32, object
        arange = staticmethod(lambda a, b: array(np.arange(a, b)))
        full = staticmethod(lambda shape, value, dtype: array(np.full(shape, value, dtype)))
        zeros = staticmethod(lambda shape, dtype: array(np.zeros(shape, dtype)))
        cast = staticmethod(lambda value, dtype: array(value).to(dtype))
        sum = staticmethod(lambda value, axis: array(np.sum(value, axis=axis)))
        min = staticmethod(lambda value, axis: array(np.min(value, axis=axis)))
        max = staticmethod(lambda value, axis: array(np.max(value, axis=axis)))
        minimum = staticmethod(lambda a, b: array(np.minimum(a, b)))
        maximum = staticmethod(lambda a, b: array(np.maximum(a, b)))
        where = staticmethod(lambda condition, a, b: array(np.where(condition, a, b)))
        reshape = staticmethod(lambda value, shape: array(np.reshape(value, shape)))
        join = staticmethod(lambda a, b: array(np.stack((a, b), axis=-1)))
        gather = staticmethod(lambda value, index, axis: array(np.take_along_axis(value, np.asarray(index), axis)))
        broadcast_to = staticmethod(lambda value, shape: array(np.broadcast_to(value, shape)))
        static_range = staticmethod(range)
        @classmethod
        def program_id(cls, axis):
            return array(cls.pid)
        @staticmethod
        def load(pointer, mask=True, other=0):
            index, mask = np.broadcast_arrays(pointer.index, np.asarray(mask, dtype=bool))
            assert np.all((index[mask] >= 0) & (index[mask] < len(pointer.data)))
            value = np.full(index.shape, other, dtype=pointer.data.dtype)
            value[mask] = pointer.data[index[mask]]
            return array(value)
        @classmethod
        def write(cls, pointer, value, mask, atomic):
            index, value, mask = np.broadcast_arrays(pointer.index, value, np.asarray(mask, dtype=bool))
            assert np.all((index[mask] >= 0) & (index[mask] < len(pointer.data)))
            for offset, item in zip(index[mask], value[mask]):
                cls.writes.append((cls.pid, int(offset), atomic))
                if atomic:
                    pointer.data[offset] += item
                else:
                    pointer.data[offset] = item
        @classmethod
        def store(cls, pointer, value, mask=True):
            cls.write(pointer, value, mask, False)
        @classmethod
        def atomic_add(cls, pointer, value, mask, **kwargs):
            cls.atomic_scopes.add(kwargs.get("scope", "gpu"))
            cls.write(pointer, value, mask, True)
        @classmethod
        def associative_scan(cls, values, axis, combine):
            assert not cls.forbid_scan, "HCU mixed-owner path must not invoke the CTA segmented scan"
            cls.scan_calls += 1
            values = tuple(array(np.moveaxis(value, axis, 0)) for value in values)
            result = [np.asarray(value).copy() for value in values]
            previous = tuple(array(value[0]) for value in values)
            for i in range(1, len(values[0])):
                previous = combine(*previous, *(array(value[i]) for value in values))
                for destination, value in zip(result, previous):
                    destination[i] = value
            return tuple(array(np.moveaxis(value, 0, axis)) for value in result)

    return Language, Pointer


@pytest.mark.parametrize("dtype,acc", [("float16", "float32"), ("float32", "float64"), ("float64", "float64")])
def test_hcu_rowpar_real_visits_only_live_segments(dtype, acc):
    import numpy as np

    language, pointer = _numpy_kernel_language()
    tree = ast.parse((SOURCE / "spmv_csr.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_hcu_rowpar_real_kernel")
    fn.decorator_list = []
    steps = []

    def counted_range(*args):
        bounds = range(*args)
        steps.append(len(bounds))
        return bounds

    namespace = dict(tl=language, range=counted_range)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "spmv_csr.py", "exec"), namespace)
    lengths = [0, 1, 255, 256, 257, 4097, 0]
    ptr = np.cumsum([0, *lengths])
    cols = np.arange(ptr[-1], dtype=np.int32) % 13
    data = ((np.arange(ptr[-1]) % 5 - 2) / 16).astype(dtype)
    x = np.arange(13, dtype=dtype) / 8
    y = np.full(len(lengths), np.nan, dtype=dtype)
    language.writes = []
    for language.pid in range(len(lengths)):
        namespace[fn.name](*map(pointer, (data, cols, ptr, x, y)), 256, np.dtype(acc))
    assert steps == [0, 1, 1, 1, 2, 17, 0]
    products = data.astype(acc) * x[cols].astype(acc)
    np.testing.assert_array_equal(y, [products[i:j].sum() for i, j in zip(ptr, ptr[1:])])


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("acc", ["float32", "float64"])
def test_hcu_boundary_run_fixup_matches_row_search(complex_input, acc):
    import numpy as np

    tl, ptr = _numpy_kernel_language()
    names = {"hcu_boundary_run_fixup", "alpha_boundary_fixup"}
    kernels = _merge_kernel_functions(names, {"tl": tl})
    rng = np.random.default_rng(254)
    m, stride = 512, 3
    width = 2 if complex_input else 1
    initial = rng.standard_normal(m * stride * width).astype(acc)
    old, new = initial.copy(), initial.copy()
    # Same row may be continued by another workspace batch. M is a sentinel.
    for rows in ([0, 1, 1] + [4] * 257, [4, 4, 4, 22, 22, m], [32, 32], [m, m]):
        owner = np.array(rows, dtype=np.int64)
        parts = rng.standard_normal(len(rows) * width).astype(acc)
        for kernel, grid, output in (("alpha_boundary_fixup", m, old),
                                     ("hcu_boundary_run_fixup", len(rows), new)):
            tl.writes = []
            for tl.pid in reversed(range(grid)):
                kernels[kernel](ptr(owner), ptr(parts), ptr(output), m, len(rows), stride,
                                complex_input, np.dtype(acc), 128)
        assert len(tl.writes) == width * len(set(rows) - {m})
        np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize("complex_input", [False, True])
def test_hcu_single_window_tle_exact_tail_and_stride(complex_input):
    import numpy as np

    tl, ptr = _numpy_kernel_language()
    tl.writes = []
    tl.debug_barrier = staticmethod(lambda: None)
    gpu = SimpleNamespace(local_ptr=lambda buf, index: ptr(buf, index[0]))
    env = dict(tl=tl, _abc_tle=SimpleNamespace(gpu=gpu),
               _abc_allocate=lambda n, dtype: np.full(n, np.nan, dtype=dtype))
    functions = _merge_kernel_functions(
        {"abc_hcu_rowwindow_single_kernel", "_short_row_product", "_csr_direct_store"}, env)
    lengths = [0] * 16 + [0, 8, 7, 1, 0, 3, 5, 6] * 2 + [8, 0, 1]
    rp = np.cumsum([0, *lengths], dtype=np.int32)
    ci = np.arange(rp[-1], dtype=np.int32) % 13
    dtype = np.complex128 if complex_input else np.float64
    a = np.arange(len(ci), dtype=dtype) * (1+2j if complex_input else 1)
    x = np.arange(26, dtype=dtype) * (2-1j if complex_input else 2)
    y = np.full(2 * len(lengths), -19, dtype=dtype)
    for tl.pid in range(3):
        functions["abc_hcu_rowwindow_single_kernel"](
            ptr(a.view(np.float64)), ptr(ci), ptr(rp), ptr(x.view(np.float64)),
            ptr(y.view(np.float64)), len(lengths), 2, 2, 256, 16, 8, complex_input, np.float64)
    values = a * x[2 * ci]
    np.testing.assert_array_equal(y[::2], [values[b:e].sum() for b, e in zip(rp, rp[1:])])
    assert (y[1::2] == -19).all()


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("lengths", [
    [], [1], [2], [1, 2, 3, 4, 17], [1] * 127 + [2, 2, 3],
    [1] * 127 + [263, 1, 3, 19, 2], [3, 4, 5, 6] * 31, [513, 2, 1, 128, 129],
])
def test_hcu_batched_fixup_replays_real_kernel(bits, lengths):
    import numpy as np

    tl, ptr = _numpy_kernel_language()
    functions = _merge_kernel_functions({"hcu_boundary_run_fixup", "hcu_boundary_batch_fixup"}, {"tl": tl})
    dtype = np.float32 if bits == 32 else np.float64
    m = 2 * len(lengths) + 3
    owners = np.repeat(np.arange(len(lengths), dtype=np.int64) * 2, lengths)
    owners = np.append(owners, np.full(3, m, dtype=np.int64))  # inactive final waves
    n = len(owners)
    parts = ((np.arange(n) % 17 - 8) / 16).astype(dtype)
    expected = np.full(m * 2, -1, dtype=dtype)
    # Repeated batches must add to the previous partial result exactly once.
    for batched in (False, True):
        y = expected.copy()
        for iteration in range(2):
            tl.writes = []
            for tl.pid in range((n + 127) // 128 if batched else n):
                args = (ptr(owners), ptr(parts), ptr(y), m, n, 2)
                if batched:
                    functions["hcu_boundary_batch_fixup"](*args, dtype, 128)
                else:
                    functions["hcu_boundary_run_fixup"](*args, False, dtype, 128)
            assert sorted(w[1] for w in tl.writes) == [4 * i for i in range(len(lengths))]
            check = expected.copy()
            np.add.at(check, owners[:-3] * 2, parts[:-3] * (iteration + 1))
            np.testing.assert_array_equal(y, check)


@pytest.mark.parametrize("maximum", [0, 5, 8, 9, 17, 32, 33])
@pytest.mark.parametrize("half", [True, False])
def test_hcu_register_tile_strides_and_tail(maximum, half):
    import numpy as np

    cfg, _ = policy.resolve_config("csr_static_layout_reduce", hcu_caps())
    tile = policy.hcu_register_tile(cfg, maximum, 67, 1024, half)
    if maximum > 32:
        assert tile is None
        return
    r, v, steps, narrow = tile
    assert r == (32 if half else 16) and narrow and v == 8
    assert not policy.hcu_register_tile(cfg, maximum, 67, 2**31 - 4, half)[3]
    assert policy.hcu_register_tile(dict(cfg, layout_mode="compiler"), maximum, 67, 1024, half) is None
    tl, ptr = _numpy_kernel_language()
    gpu = SimpleNamespace(set_layout=lambda operand, layout: operand)
    funcs = _merge_kernel_functions({"hcu_row_register_kernel", "_abc_layout_store"},
                                    dict(tl=tl, _abc_tle=SimpleNamespace(gpu=gpu)))
    lengths = [0, maximum, maximum // 2] * 22 + [maximum]
    rp = np.cumsum([0, *lengths], dtype=np.int64)
    ci = np.arange(rp[-1], dtype=np.int32) % 11
    dtype = np.float16 if half else np.float64
    a, x = (ci - 5).astype(dtype), np.arange(22, dtype=dtype)
    values = a * x[2 * ci]
    for narrow in (True, False):
        tl.writes = []
        y = np.full(2 * len(lengths), -1, dtype=dtype)
        output = ptr(y)
        output.dtype = SimpleNamespace(element_ty=dtype)
        for tl.pid in range((len(lengths) + r - 1) // r):
            funcs["hcu_row_register_kernel"](ptr(a), ptr(ci), ptr(rp), ptr(x), output, len(lengths),
                                             2, 2, r, v, steps, narrow, (0, 1, 2),
                                             np.float32 if half else np.float64)
        np.testing.assert_array_equal(y[::2], [values[b:e].sum() for b, e in zip(rp, rp[1:])])
        assert (y[1::2] == -1).all()


@pytest.mark.parametrize("maximum,mean", [(8, 2), (47, 19), (64, 15), (801, 3), (35455, 13), (75355, 1814)])
def test_hcu_pair_route_is_explicit_and_reproducible(maximum, mean):
    target = hcu_caps()
    args = dict(alg="csr_row_tile_pair", dtype="float16", maximum=maximum, mean=mean)
    plan = configure(target, **args)
    tile = plan.compiler_environment["hcu_pair_tile"]
    assert tile[:2] == (plan.config["row_tile"]["rows_per_program"], plan.config["row_tile"]["lanes_per_row"])
    assert configure(target, config=plan.config, **args).compiler_environment["hcu_pair_tile"] == tile
    assert configure(target, mean=mean, maximum=maximum, dtype="float16").alg not in policy.HCU_LOW_PRECISION


@pytest.mark.parametrize("maximum", [0, 5, 9, 16, 17, 32, 33, 63, 64, 65, 129, 1025])
@pytest.mark.parametrize("explicit", [False, True])
def test_low_pair_kernel_tails_and_register_layout(maximum, explicit):
    import numpy as np

    tl, ptr = _numpy_kernel_language()
    tl.range = lambda first, last, num_stages: (tl.cast(k, tl.int64) for k in range(first, last))
    tl.cdiv = lambda a, b: (a + b - 1) // b
    gpu = SimpleNamespace(set_layout=lambda a, layout: a)
    funcs = _merge_kernel_functions({"hcu_low_pair_kernel", "_abc_layout_store"},
                                    dict(tl=tl, _abc_tle=SimpleNamespace(gpu=gpu)))
    lengths = [0, maximum, maximum // 3, maximum // 2] * 9 + [maximum]
    for index in ("int32", "int64"):
        rp = np.cumsum([0, *lengths], dtype=index)
        r, v, steps, narrow, waves = policy.hcu_low_tile(
            len(lengths), int(rp[-1]), maximum, index, register=explicit)
        assert narrow == (index == "int32")
        assert r * v >= waves * 64
        if steps:
            assert (steps - 1) * v < max(1, maximum) <= steps * v
            assert steps <= (4 if explicit else 2)
        assert maximum > v or steps == 1
        assert not policy.hcu_low_tile(1, 2**31 - 2, maximum, index, register=explicit)[3]
        ci = np.arange(rp[-1], dtype=index) % 11
        a = ((ci - 5) / 8).astype(np.float16)
        stride = 2 if explicit else 1
        x = np.arange(22, dtype=np.float16)
        y = np.full(stride * len(lengths), -111, dtype=np.float32)
        out = ptr(y)
        out.dtype = SimpleNamespace(element_ty=y.dtype)
        tl.writes = []
        for tl.pid in range((len(lengths) + r - 1) // r):
            funcs["hcu_low_pair_kernel"](ptr(a), ptr(ci), ptr(rp), ptr(x), out, len(lengths),
                                         stride, stride, r, v, steps, narrow, explicit, (0, 1, 2), 1)
        products = a.astype(np.float32) * x[stride * ci]
        np.testing.assert_array_equal(y[::stride], [products[b:e].sum() for b, e in zip(rp, rp[1:])])
        if explicit:
            assert (y[1::2] == -111).all()


@pytest.mark.parametrize("variant,base", policy.HCU_NON_VARIANTS.items())
def test_hcu_variant_registration_and_parent_contract(variant, base):
    target = hcu_caps()
    dtype = "float16" if variant in policy.HCU_LOW_PRECISION else "float32"
    if variant in policy.HCU_LOW_PRECISION:
        for dt in ("float32", "float64", "complex64"):
            assert variant not in policy.list_algorithms("non", dt, "rocm", hcu=True)
            with pytest.raises(NotImplementedError):
                policy.validate_support(variant, "non", dt, "int32", "int32", target)
    advertised = policy.list_algorithms("non", dtype, "rocm", hcu=True)
    assert variant in advertised and base in advertised and advertised.count(variant) == 1
    assert variant not in policy.list_algorithms(backend="rocm")
    assert variant not in policy.list_algorithms(backend="cuda", hcu=True)
    spec, parent = policy.algorithm_spec(variant), policy.algorithm_spec(base)
    assert spec["name"] == variant and spec["hcu_variant_base"] == base
    assert spec["compiler_backend"] == "hcu" and spec["ops"] == ("non",)
    assert spec["backends"] == ("rocm",)
    for field in ("uses_tle", "uses_tle_raw", "index_dtypes", "indptr_dtypes"):
        assert spec[field] == parent[field]
    for op in ("trans", "conj"):
        assert variant not in policy.list_algorithms(op, hcu=True)
        with pytest.raises(NotImplementedError):
            policy.validate_support(variant, op, "float32", "int32", "int32", target)
    for unsupported in (caps(), replace(target, backend="cuda", target="cuda", subgroup_width=32)):
        with pytest.raises(policy.BackendCapabilityUnavailable):
            policy.validate_support(variant, "non", "float32", "int32", "int32", unsupported)
    for dt in spec["value_dtypes"]:
        policy.validate_support(variant, "non", dt, "int32", "int64", target)
        assert policy.compute_dtype(variant, dt) == policy.compute_dtype(base, dt)
    cfg, _ = policy.resolve_config(variant, target)
    assert cfg == policy.resolve_config(base, target)[0]
    with pytest.raises(ValueError, match="does not match"):
        policy.assert_route_match(variant, cfg, base)
    assert policy.hcu_graph_skip_reason(variant, False) == policy.hcu_graph_skip_reason(base, False)


@pytest.mark.parametrize("route", ["csr_row_vector_packed", "csr_row_subgroup_dual", "csr_row_tile_dual"])
@pytest.mark.parametrize("maximum", [0, 1, 5, 9, 13, 32, 64, 65537])
def test_hcu_bounded_row_geometry_and_kernel(route, maximum):
    import numpy as np

    plan = configure(hcu_caps(), mean=5, maximum=maximum, alg=route)
    geometry = plan.compiler_environment.get("hcu_row_geometry")
    if geometry is None:
        assert plan.compiler_environment["hcu_variant_path"] == "baseline_dynamic_rows"
        assert maximum > (64 if route == "csr_row_vector_packed"
                          else 4 * plan.config[policy.HCU_NON_VARIANTS[route]]["lanes_per_row"])
        return
    r, v, steps, waves = geometry
    assert r and v * steps >= maximum and 1 <= steps <= 4
    lang, ptr = _numpy_kernel_language()
    lang.writes = []
    kernel = _merge_kernel_functions({"hcu_rows_kernel"}, {"tl": lang})["hcu_rows_kernel"]
    lengths = [0, maximum, maximum // 2] * r + [maximum, 0]
    rp = np.cumsum([0, *lengths], dtype=np.int32)
    values = np.arange(rp[-1], dtype=np.float64) % 19 - 9
    cols = np.arange(len(values), dtype=np.int32) % 17
    x = np.arange(17, dtype=np.float64)
    out = np.full(len(lengths), np.nan)
    for lang.pid in range((len(lengths) + r - 1) // r):
        kernel(ptr(values), ptr(cols), ptr(rp), ptr(x), ptr(out), len(lengths), r, v, steps, np.float64)
    assert sorted(i for _, i, _ in lang.writes) == list(range(len(lengths)))
    products = values * x[cols]
    np.testing.assert_equal(out, [products[i:j].sum() for i, j in zip(rp, rp[1:])])


def test_v4_launch_opt_in_and_live_signature(monkeypatch):
    monkeypatch.delenv("FLAGSPARSE_HCU_CSR_V5", raising=False)
    spec = importlib.util.spec_from_file_location("hcu_launch", SOURCE / "_spmv_hcu_launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.6.0"))
    monkeypatch.setenv("FLAGSPARSE_HCU_CSR_COMPILED", "1")
    monkeypatch.setenv("FLAGSPARSE_HCU_CSR_PREBOUND", "1")
    monkeypatch.setenv("FLAGSPARSE_HCU_CSR_V3", "1")
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.delenv("FLAGSPARSE_HCU_CSR_V4", raising=False)
    assert type(module.new_launcher()) is module.CheckedLaunch
    monkeypatch.setenv("FLAGSPARSE_HCU_CSR_V4", "1")
    a, i, p, x, y = [SimpleNamespace(dtype=dt, device=0) for dt in
                     ("float16", "int32", "int32", "float16", "float32")]
    signature = list(range(10))
    def guard(*args):
        assert args == (a, i, p, x, y, (a, i, p), 3, 7)
        return signature
    monkeypatch.setattr(module, "_native_guard", lambda: guard)
    cache = module.new_launcher()
    plan = SimpleNamespace(data=a, kernel_indices=i, kernel_indptr=p,
                           original_inputs=(a, i, p), n_rows=3, n_cols=7)
    assert cache.signature(plan, x, y)[-1] == (8, "float32", 0, 9)
    signature[6:8] = [40, 200]
    assert cache.signature(plan, x, y)[3] == (40, "float16", 0, 200)
    signature.clear()
    assert cache.signature(plan, x, y) is None
    signature.append(-1)
    with pytest.raises(ValueError, match="overlap"):
        cache.signature(plan, x, y)
    assert cache.native_checks == 2
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert module.new_launcher() is None


@pytest.mark.parametrize("v3", [False, True])
@pytest.mark.parametrize("name,extra", [
    ("portfolio_raw_kernel", "output"), ("row_tile_real_kernel", "indptr"),
    ("hcu_rows_kernel", None), ("abc_hcu_rowwindow_single_kernel", None),
    ("hcu_row_register_kernel", None), ("hcu_low_pair_kernel", None),
])
def test_hcu_prebound_replays_live_abi_and_invalidates(name, extra, v3):
    spec = importlib.util.spec_from_file_location("hcu_launch", SOURCE / "_spmv_hcu_launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events = []

    class Tensor:
        dtype, device, extent = "float32", 0, 64

        def data_ptr(self):
            return id(self)

        def untyped_storage(self):
            return self

        def nbytes(self):
            return self.extent

        def numel(self):
            return 16

        def stride(self, dim):
            return 1

        def is_neg(self):
            return False

        is_complex = is_neg

    class Kernel:
        arg_names = list("ABCDE") + (["Aux"] if extra else []) + ["M", "WIDTH"]

        def __getitem__(self, grid):
            def jit(*args, **kw):
                events.append(("jit", args + (kw["WIDTH"],)))
                return Compiled()
            return jit

    class Compiled:
        src = SimpleNamespace(signature=dict.fromkeys(Kernel.arg_names))

        def __getitem__(self, grid):
            def runner(*args):
                events.append(("hit", args))
                if args[3].extent == 100:
                    raise RuntimeError("submitted")
            return runner

    kernels = SimpleNamespace(**{k: object() for k in (
        "portfolio_raw_kernel", "row_tile_real_kernel", "row_vector_kernel", "hcu_rows_kernel",
        "row_subgroup_stream_kernel", "abc_hcu_rowwindow_single_kernel")})
    kernel = Kernel()
    setattr(kernels, name, kernel)
    cache = module.CheckedLaunch() if v3 else module.PreboundLaunch()
    replay = cache.checked_run if v3 else cache.run
    p = SimpleNamespace(alg=name, n_rows=16, n_cols=16, max_row_nnz=1, backend_caps=caps(),
                        data=Tensor(), kernel_indices=Tensor(), kernel_indptr=Tensor(),
                        raw_function=object(), _hcu_launch=cache, config={"tile": {"width": 8}},
                        compiler_environment={"mode": 17})

    def cold(plan, x, out):
        args = (plan.data, plan.kernel_indices, plan.kernel_indptr, x, out)
        if extra:
            args += (out if extra == "output" else plan.kernel_indptr,)
        plan._hcu_launch.bind(kernel, (1,))(*args, 16, WIDTH=plan.config["tile"]["width"],
                                            MODE=17, INDEXED=False, FUNCTION=plan.raw_function)
        return out

    x, y = Tensor(), Tensor()
    if v3:
        for alias in (p.data, p.kernel_indices, p.kernel_indptr, x):
            with pytest.raises(ValueError, match="overlap"):
                replay(p, x, alias, kernels, cold)
        assert not events
    for a, b in ((x, y), (y, x), (x, y), (y, x)):
        assert replay(p, a, b, kernels, cold) is b
    assert [e[0] for e in events] == ["jit", "jit", "hit", "hit"]
    assert events[0][1] == events[2][1] and events[1][1] == events[3][1]
    if v3:
        # A V4 signature has already proved the unit-stride, real tensor ABI.
        keys = tuple(module._storage_key(t) for t in (p.data, p.kernel_indices, p.kernel_indptr, x, y))
        def redundant_check(*args):
            raise AssertionError("repeated Python metadata check after native validation")
        x.is_neg = x.stride = redundant_check
        assert cache.run(p, x, y, kernels, cold, keys=keys, dense_guarded=True) is y
        del x.is_neg, x.stride
        assert events.pop()[0] == "hit"
        assert cache.prebound_hits == 3
    p.config["tile"]["width"] = 4
    replay(p, x, y, kernels, cold)
    p.compiler_environment["mode"] = 18
    replay(p, x, y, kernels, cold)
    x.extent = 100
    replay(p, x, y, kernels, cold)
    assert cache.misses == 5 and cache.prebound_hits == (3 if v3 else 2)
    with pytest.raises(RuntimeError, match="submitted"):
        replay(p, x, y, kernels, cold)
    assert len(events) == 8  # A failing launch must never be retried.
    kernel.pre_run_hooks = [object()]
    replay(p, x, y, kernels, cold)
    assert events[-1][0] == "jit"


@pytest.mark.parametrize("name,extra", [("row_subgroup_stream", None),
                                         ("row_vector", "indptr"), ("row_tile", "indptr")])
def test_v5_slots_and_fallback(monkeypatch, name, extra):
    spec = importlib.util.spec_from_file_location("hcu_launch", SOURCE / "_spmv_hcu_launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    class T:
        dtype, device = "float16", 0
        def storage_offset(self):
            return 0
    a, i, p, x, y, z = (T() for _ in range(6))
    i.dtype = p.dtype = "int32"
    def match(a, i, p, x, out, orig, m, n, table):
        if out in (*orig, x):
            return -1
        for idx, row in enumerate(table):
            if row[1::3] == list(map(id, (a, i, p, x, out))):
                return idx + 1
        return 0
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        int64="long", tensor=lambda values, **kw: values,
        ops=SimpleNamespace(flagsparse_hcu_v4=SimpleNamespace(match=SimpleNamespace(default=match)))))
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.6.0"))
    monkeypatch.setattr(mod, "_native_guard", lambda: None)
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    for key in ("COMPILED", "PREBOUND", "V4", "V5"):
        monkeypatch.setenv("FLAGSPARSE_HCU_CSR_" + key, "1")
    cache = mod.new_launcher()
    assert type(cache) is mod.LightLaunch
    plan = SimpleNamespace(data=a, kernel_indices=i, kernel_indptr=p, original_inputs=(a, i, p),
                           alg=name, n_rows=5, n_cols=5, max_row_nnz=3, backend_caps=1,
                           raw_function=None, compiler_environment={}, config={"cfg": {"tile": 8}})
    calls = []
    kernel = SimpleNamespace(pre_run_hooks=[])
    kernels = SimpleNamespace(row_subgroup_stream_kernel=kernel, row_vector_kernel=kernel,
                              row_tile_real_kernel=kernel, hcu_rows_kernel=kernel)
    def runner(*args):
        calls.append(args)
        if args[3] is z:
            raise RuntimeError("already submitted")
    def bind(src, dst):
        key = (name, 5, 5, 3, 8, 1, 1, 1,
               *((id(t), t.dtype, 0, 16) for t in (a, i, p, src, dst)))
        record = (key, {"cfg": {"tile": 8}}, {}, None, (kernel, (), (), {}, runner), (5,), extra)
        cache._remember(record, plan, src, dst, kernels)
    assert cache.try_replay(plan, x, y) is None
    bind(x, y)
    bind(y, x)
    for src, dst in ((x, y), (y, x), (x, y)):
        assert cache.try_replay(plan, src, dst) is dst
        assert calls[-1] == (a, i, p, src, dst) + ((p,) if extra else ()) + (5,)
    assert cache.light_hits == 3 and cache.light_binds == 2
    with pytest.raises(ValueError, match="overlap"):
        cache.try_replay(plan, x, a)
    plan.config["cfg"]["tile"] = 16
    assert cache.try_replay(plan, x, y) is None
    plan.config["cfg"]["tile"] = 8
    kernel.pre_run_hooks.append(1)
    assert cache.try_replay(plan, x, y) is None
    kernel.pre_run_hooks.clear()
    bind(z, x)
    assert cache.try_replay(plan, x, y) is None
    with pytest.raises(RuntimeError, match="already submitted"):
        cache.try_replay(plan, z, x)
    assert len(calls) == 4
    assert cache.light_misses == dict(unbound=1, specialization=1, jit_hook=1, buffer=1)


@pytest.mark.parametrize("prefix", [False, True])
def test_hcu_reuse_binds_current_arguments_and_invalidates_on_storage_or_config_change(prefix):
    spec = importlib.util.spec_from_file_location("hcu_launch", SOURCE / "_spmv_hcu_launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events = []

    class Compiled:
        src = SimpleNamespace(signature={"A": "*fp32", "N": "i32", "B": "constexpr"})

        def __getitem__(self, grid):
            assert grid == (5, 1, 1)
            return lambda a, n, b: events.append(("hit", a.value, n, b))

    class Kernel:
        arg_names = ["A", "N", "B"]

        def __getitem__(self, grid):
            def run(a, n, **kw):
                events.append(("jit", a.value, n, kw["B"]))
                return Compiled()
            return run

    cache = module.PrefixLaunch(1) if prefix else module.HcuLaunch()
    kernel = Kernel()
    def launch(*args, **kwargs):
        return cache.bind(kernel, (5,))(*args, **kwargs)
    x = SimpleNamespace(value=2, dtype="fp32", device=0, data_ptr=lambda: 0x100, size=128)
    x.untyped_storage = lambda: SimpleNamespace(nbytes=lambda: x.size)
    launch(x, 8, B=32, num_warps=1)
    x.value = 4
    launch(x, 8, B=32, num_warps=1)
    assert events == [("jit", 2, 8, 32), ("hit", 4, 8, 32)]
    x.size = 2**31
    launch(x, 8, B=32, num_warps=1)
    x.data_ptr = lambda: 0x104
    launch(x, 8, B=32, num_warps=1)
    launch(x, 8, B=64, num_warps=1)
    launch(x, 8, B=64, num_warps=2)
    launch(x, 9, B=64, num_warps=2)
    assert cache.hits == 1 and cache.misses == 6


def test_hcu_row_tile_bound_only_on_named_variant():
    for target, trans in [(hcu_caps(), False), (hcu_caps(), True), (caps(64, "gfx936"), False)]:
        plan = configure(target, mean=4.99, maximum=5, alg="row_tile", transpose=trans)
        assert "hcu_tile_steps" not in plan.compiler_environment
    for alg in ("auto", "legacy_rowpar", "csr_row_dynamic_reduce", "csr_row_tile_bounded"):
        plan = configure(hcu_caps(), mean=4.99, maximum=5, alg=alg)
        assert plan.alg_requested == alg
        assert plan.alg == ("row_tile" if alg == "auto" else alg)
        assert plan.compiler_environment.get("hcu_tile_steps") == (2 if alg == "csr_row_tile_bounded" else None)
        assert ("hcu_variant_base" in plan.compiler_environment) == (alg in policy.HCU_NON_VARIANTS)
    plan = configure(hcu_caps(), mean=4.99, maximum=4097, alg="csr_row_tile_bounded")
    assert plan.compiler_environment["hcu_variant_path"] == "baseline_same_tile"


def _numpy_classified_kernel():
    Language, Pointer = _numpy_kernel_language()

    names = {"abc_merge_classified_kernel", "_csr_direct_store", "_nnz_local_owner", "_hcu_single_owner_write",
             "_nnz_local_write", "_abc_merge_write", "_short_row_product", "_merge_event_corank", "_merge_event_scan"}
    namespace = _merge_kernel_functions(names, {"tl": Language})
    return namespace["abc_merge_classified_kernel"], Language, Pointer


def test_hcu_predictive_window_matches_exclusive_row_ends():
    import numpy as np

    tl, pointer = _numpy_kernel_language()
    search = _merge_kernel_functions({"_alpha_owner_search"}, {"tl": tl})["_alpha_owner_search"]
    rng = np.random.default_rng(716)
    for m in (1, 7, 8, 9, 16, 65, 2049, 32768):
        lengths = rng.integers(0, 5, size=m)
        lengths[1:m // 2] = 0
        lengths[-1] = 3
        ptr = np.r_[0, lengths.cumsum()]
        pos = tl.arange(0, int(ptr[-1]) + 5)
        live = (pos < ptr[-1]) & (pos % 13 != 1)
        owner = np.searchsorted(ptr[1:], pos, side="right")
        for distance in (0, 7, 8, 9, m):
            seed = tl.maximum(owner - distance, 0)
            got = search(pointer(ptr), pos, live, seed, m, m.bit_length(), True, True)
            np.testing.assert_array_equal(got, np.where(live, owner, 0))


def test_hcu_selective_tle_owner_across_empty_rows():
    """Replay the gfx936 failure with production search, segmented scan and writes."""
    import numpy as np

    tl, pointer = _numpy_kernel_language()
    names = {"alpha_selective_tle_kernel", "_alpha_owner_search", "_alpha_tle_atomic",
             "_nnz_local_scan", "_short_row_product"}
    kernel = _merge_kernel_functions(names, {"tl": tl})["alpha_selective_tle_kernel"]
    tl.writes, tl.atomic_scopes, tl.scan_calls, tl.forbid_scan = [], set(), 0, False
    cases = [[1, 5, 2, 0, 32, 0, 256, 33] + [0] * 35 + [4097, 1, 0]]
    # The next owner can be the very last row. Include jumps just beyond
    # powers of two, and a shorter jump where binary refinement is needed.
    cases += [[1] + [0] * gap + [1, 1, 62] for gap in (3, 4, 6, 7, 8, 32, 64, 128, 1024)]
    for lengths in cases:
        ptr = np.r_[0, np.cumsum(lengths)].astype(np.int64)
        m, z = len(lengths), int(ptr[-1])
        data = np.full(z, 1 / 16)
        cols = (np.arange(z) % 7).astype(np.int32)
        x = np.full(7, 1 / 8)
        for predict, flush_all in ((False, False), (True, False), (True, True)):
            y = np.zeros(m)
            for tl.pid in range((z + 511) // 512):
                kernel(pointer(data), pointer(cols), pointer(ptr), pointer(x), pointer(y),
                       m, z, 1, 1, 2, 64, 256, m.bit_length(), predict, flush_all,
                       False, tl.float64, False, None)
            np.testing.assert_array_equal(y, np.asarray(lengths) / 128,
                                          err_msg=f"{m=} {predict=} {flush_all=}")


@pytest.mark.parametrize("case,dtype,fast,strips,events", [
    ("boundary", "float32", True, 64, 4), ("boundary", "float64", True, 64, 4),
    ("boundary", "float64", False, 64, 4), ("boundary", "complex128", True, 64, 4),
    ("two_fragments", "float64", False, 64, 4), ("event_gap", "float32", False, 64, 4),
    ("empty_rows", "float32", True, 64, 4),
    ("boundary", "float64", True, 64, 2), ("boundary", "float64", True, 32, 4),
    ("boundary", "float64", True, 32, 2),
    ("two_fragments", "float64", False, 64, 2), ("two_fragments", "float64", False, 32, 4),
    ("two_fragments", "float64", False, 32, 2),
])
@pytest.mark.parametrize("atomic_scope", ["gpu", "sys"])
def test_classified_actual_kernel_preserves_fragments_without_hcu_scan(case, dtype, fast, strips, events, atomic_scope):
    import numpy as np

    kernel, language, pointer = _numpy_classified_kernel()
    lengths = {
        "boundary": [0] * 17 + [1, 2, 3, 4, 7, 8, 9, 31, 63, 64, 127, 128,
                                  255, 256, 257, 2049, 0, 1] + [65537] + [0] * 129 + [1, 257, 0, 1],
        "two_fragments": [3, 5, 1, 9, 0, 15, 2, 11] * 70,
        "event_gap": [1] + [0] * 4097 + [1, 2, 513, 0],
        "empty_rows": [0] * 257,
    }[case]
    indptr = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    positions = np.arange(indptr[-1])
    columns = (positions % 19).astype(np.int32)
    data = ((positions % 7 - 3) / 16).astype(dtype)
    vector = np.full(19 * 3, 991, dtype=dtype)
    vector[::3] = (np.arange(19) % 5 - 2) / 8
    complex_input = np.issubdtype(data.dtype, np.complexfloating)
    accumulator = np.float64 if dtype in ("float64", "complex128") else np.float32
    if complex_input:
        data += 1j * ((positions % 3 - 1) / 32)
        vector[::3] += 1j * ((np.arange(19) % 7 - 3) / 16)
    original = [value.copy() for value in (data, columns, indptr, vector)]
    products = data * vector[columns * 3]
    expected = np.array([np.sum(products[indptr[row]:indptr[row + 1]], dtype=dtype)
                         for row in range(len(lengths))], dtype=dtype)
    if case == "boundary" and not complex_input:
        assert expected[35] == 7 / 128
    tile = strips * events
    grid = range((len(lengths) + len(data) + tile - 1) // tile)
    for hcu, vector_write in ([(False, False), (True, False)] +
                              ([(False, True)] if atomic_scope == "gpu" and fast else [])):
        backing = np.full(len(lengths) * 3, 777, dtype=dtype)
        backing[::3] = 0
        language.writes, language.scan_calls, language.forbid_scan = [], 0, hcu
        language.atomic_scopes = set()
        arrays = [value.view(accumulator).reshape(-1) if complex_input else value
                  for value in (data, vector, backing)]
        # Different CTA submission orders also expose accidental store/atomic overlap.
        for pid in reversed(grid) if hcu else grid:
            language.pid = pid
            kernel(pointer(arrays[0]), pointer(columns), pointer(indptr), pointer(arrays[1]),
                   pointer(arrays[2]), len(lengths), len(data), 3, 3,
                   strips, events, fast, hcu, complex_input, accumulator, atomic_scope, vector_write)
        np.testing.assert_array_equal(backing[::3], expected)
        assert np.all(backing[1::3] == 777) and np.all(backing[2::3] == 777)
        direct = [offset for _, offset, atomic in language.writes if not atomic]
        atomic = {offset for _, offset, atomic in language.writes if atomic}
        assert len(direct) == len(set(direct)), "complete row stored more than once"
        assert set(direct).isdisjoint(atomic), "direct store races with fragment atomics"
        assert language.atomic_scopes <= {atomic_scope}
        if hcu or case == "empty_rows":
            assert language.scan_calls == 0
        else:
            assert language.scan_calls > 0
    for value, saved in zip((data, columns, indptr, vector), original):
        np.testing.assert_array_equal(value, saved)

