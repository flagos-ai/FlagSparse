# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HIP launch/auto contracts, including machines without torch or Triton."""

import ast
import importlib.util
import inspect
import sys
import types
from dataclasses import replace
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest


SOURCE = Path(__file__).resolve().parents[2] / "src/flagsparse/sparse_operations"
PACKAGE = "_hip_spmm_policy_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(SOURCE)]
sys.modules[PACKAGE] = package
spec = importlib.util.spec_from_file_location(f"{PACKAGE}._spmm_csr_config", SOURCE / "_spmm_csr_config.py")
policy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = policy
spec.loader.exec_module(policy)
policy.set_known_backends(("cuda", "rocm", "metax"))


def caps(width=64, **kwargs):
    base = policy.BackendCaps("rocm", "hip", "unknown", width, 1024, (1, 2, 4, 8),
                              fp64=True, int64=True, reduction=True,
                              stable_sort=True, scan=True)
    return replace(base, **kwargs)


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_auto_native_storage_and_shape_boundaries(width, dtype):
    device = caps(width)
    select = lambda n, layout, longest: policy.select_hip_auto_algorithm(dtype, "non", n, layout, longest, device)
    assert select(8, "row", 64) == "csr_row_panel"
    assert select(65, "row", 0) == "csr_row_panel"
    assert select(7, "row", 64) == "csr_row_kparallel"
    assert select(32, "row", 65) == "csr_row_kparallel"
    assert select(32, "col", 1) == "csr_row_kparallel"
    assert select(32, "strided", 1) == "csr_row_kparallel"


@pytest.mark.parametrize("change", [
    {"backend": "cuda", "target": "cuda"}, {"target": "unknown"},
    {"subgroup_width": 0}, {"subgroup_width": 16}, {"max_threads_per_block": 0},
    {"legal_num_warps": ()}, {"int64": None}, {"reduction": False},
])
def test_unavailable_capabilities_keep_legacy_auto(change):
    assert policy.select_hip_auto_algorithm("float16", "non", 32, "row", 4, caps(**change)) == "csr_base"


@pytest.mark.parametrize("dtype,op", [("float32", "non"), ("complex64", "non"),
                                       ("float16", "trans"), ("bfloat16", "conj")])
def test_untouched_numeric_and_transpose_routes(dtype, op):
    assert policy.select_hip_auto_algorithm(dtype, op, 32, "row", 4, caps()) == "csr_base"


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("algorithm", ["csr_row_panel", "csr_row_kparallel", "csr_row_tile", "csr_panel_staged_mixed"])
@pytest.mark.parametrize("n", [0, 1, 7, 32, 33, 64, 65, 257])
@pytest.mark.parametrize("layout", ["row", "col", "strided"])
def test_launch_budget_and_legal_tail_tiles(width, algorithm, n, layout):
    cfg, meta = policy.resolve_config(algorithm, "float16", n, layout, caps(width))
    assert cfg["num_warps"] * width == 128
    assert cfg["num_stages"] == 1
    assert meta["config_source"] == f"hip_wave{width}_heuristic"
    if algorithm == "csr_row_kparallel":
        assert cfg["block_n"] * cfg["block_k"] <= 1024
    else:
        assert cfg["tile_rows"] * cfg["tile_n"] <= 128
    if layout != "row":
        assert cfg["tile_n" if algorithm != "csr_row_kparallel" else "block_n"] <= 8


def test_explicit_overrides_and_restricted_wave_budget():
    device = caps(max_threads_per_block=64, legal_num_warps=(1,))
    cfg, _ = policy.resolve_config("csr_row_panel", "bfloat16", 32, "row", device)
    assert cfg["num_warps"] == 1
    explicit, meta = policy.resolve_config("csr_row_panel", "bfloat16", 32, "row", device,
                                           {"tile_rows": 1, "tile_n": 16})
    assert explicit["tile_rows"] == 1 and explicit["tile_n"] == 16
    assert meta["config_source"] == "explicit"
    with pytest.raises(ValueError, match="num_warps"):
        policy.resolve_config("csr_row_panel", "bfloat16", 32, "row", device, {"num_warps": 2})


def test_cuda_defaults_remain_conservative():
    device = caps(32, backend="cuda", target="cuda")
    cfg, meta = policy.resolve_config("csr_row_panel", "float16", 65, "row", device)
    assert (cfg["tile_rows"], cfg["tile_n"], cfg["num_warps"]) == (8, 32, 2)
    assert meta["config_source"] == "conservative"
    cfg, _ = policy.resolve_config("csr_row_kparallel", "float16", 65, "row", device)
    assert (cfg["block_k"], cfg["block_n"], cfg["num_warps"]) == (32, 32, 4)


@pytest.mark.parametrize("algorithm", [a for a in policy.NEW_ALGORITHMS if a != "csr_shared_multipanel"])
@pytest.mark.parametrize("dtype", policy.DTYPES)
@pytest.mark.parametrize("layout", ["row", "col", "strided"])
@pytest.mark.parametrize("n", [7, 65, 257])
def test_hcu_native_component_tile_budget(algorithm, dtype, layout, n):
    if dtype not in policy.algorithm_spec(algorithm)["value_dtypes"]:
        return
    device = caps(compiler_backend="hcu", fp32_atomic=True, fp64_atomic=True)
    cfg, meta = policy.resolve_config(algorithm, dtype, n, layout, device)
    assert meta["config_source"] == "hcu_wave64_heuristic"
    assert cfg["num_warps"] == 2 and cfg["num_stages"] == 1
    if algorithm in ("csr_row_kparallel", "csr_nnz_panel_reduce", "csr_split_nnz_reduce", "csr_adaptive_tile_split"):
        components = {"float64": 2, "complex64": 2, "complex128": 4}.get(dtype, 1)
        assert cfg["block_k"] * cfg["block_n"] * components <= 1024
        if layout != "row":
            assert cfg["block_n"] <= 8


@pytest.mark.parametrize("compiler,width", [("amd", 64), ("unknown", 64), ("hcu", 32)])
def test_hcu_launch_identity_does_not_capture_ordinary_amd(compiler, width):
    device = caps(width, compiler_backend=compiler)
    cfg, meta = policy.resolve_config("csr_row_kparallel", "complex128", 65, "row", device)
    assert meta["config_source"] == f"hip_wave{width}_heuristic"
    assert cfg["block_k"] * cfg["block_n"] == 512


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n", [0, 1, 4, 7, 16, 33, 64, 65, 129, 513])
@pytest.mark.parametrize("longest", [0, 3, 33, 65, 1025])
def test_hcu_alpha_lane_and_shared_capacity(dtype, n, longest):
    device = caps(compiler_backend="hcu", shared_memory_per_block=65536)
    cfg = policy.hcu_alpha_launch(dtype, n, longest, device)
    assert cfg["block_rows"] * cfg["lane_columns"] == cfg["num_warps"] * 64
    assert cfg["block_k"] >= cfg["lane_columns"]
    assert cfg["shared_bytes"] <= 65536
    assert cfg["num_stages"] == 1 and cfg["hardware_validation"] == "unverified"
    assert cfg["block_cols"] <= (64 if dtype == "float64" else 128)


def test_hcu_alpha_reduces_waves_for_lds_capacity_and_fails_unknown():
    device = caps(compiler_backend="hcu", shared_memory_per_block=16384)
    cfg = policy.hcu_alpha_launch("float64", 4, 64, device)
    assert cfg["num_warps"] == 1 and cfg["shared_bytes"] <= 16384
    for invalid in (replace(device, shared_memory_per_block=0), replace(device, compiler_backend="amd")):
        with pytest.raises(policy.BackendCapabilityUnavailable):
            policy.hcu_alpha_launch("float64", 4, 64, invalid)


def _backend_caps_harness(monkeypatch, props, driver_props, *, backend="rocm", compiler="hcu"):
    import importlib
    hcu = importlib.import_module(f"{PACKAGE}._hcu")
    monkeypatch.setattr(hcu, "compiler_backend", lambda: compiler)
    active, queries = [0], []
    @contextmanager
    def device(index):
        before, active[0] = active[0], index
        try:
            yield
        finally:
            active[0] = before
    def query(index):
        queries.append((index, active[0]))
        if isinstance(driver_props, Exception):
            raise driver_props
        return driver_props
    driver = types.SimpleNamespace(
        get_current_device=lambda: active[0],
        get_current_target=lambda: types.SimpleNamespace(
            backend="hip" if backend == "rocm" else "cuda", arch=f"device{active[0]}",
            warp_size=64 if backend == "rocm" else 32),
        utils=types.SimpleNamespace(get_device_properties=query))
    env = dict(__package__=PACKAGE, policy=policy, nullcontext=nullcontext,
               common=types.SimpleNamespace(_backend_name=lambda: backend,
                   _ACCEL=types.SimpleNamespace(device=device, get_device_properties=lambda index: props)),
               triton=types.SimpleNamespace(runtime=types.SimpleNamespace(driver=types.SimpleNamespace(active=driver))))
    tree = ast.parse((SOURCE / "_spmm_csr_runtime.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "backend_caps")
    exec(compile(ast.Module(body=[function], type_ignores=[]), "_spmm_csr_runtime.py", "exec"), env)
    return env["backend_caps"], queries, active


@pytest.mark.parametrize("reported", [{}, {"shared_memory_per_block": None}, {"shared_memory_per_block": 0}])
def test_hcu_backend_caps_reads_driver_lds_on_requested_device(monkeypatch, reported):
    read_caps, queries, active = _backend_caps_harness(
        monkeypatch, types.SimpleNamespace(warp_size=None, **reported),
        {"max_shared_mem": 24576, "warpSize": 64, "max_threads_per_sm": 2048})
    device = read_caps(1)
    assert device.shared_memory_per_block == 24576 and device.subgroup_width == 64
    # max_threads_per_sm is not a per-block limit.
    assert device.max_threads_per_block == 1024
    assert device.arch == "device1" and queries == [(1, 1)] and active == [0]
    cfg = policy.hcu_alpha_launch("float32", 65, 3, device)
    assert 0 < cfg["shared_bytes"] <= device.shared_memory_per_block


@pytest.mark.parametrize("driver_props", [{}, {"max_shared_mem": 0}, RuntimeError("HIP query failed")])
def test_hcu_backend_caps_unknown_lds_still_rejects_tle(monkeypatch, driver_props):
    read_caps, queries, active = _backend_caps_harness(monkeypatch, types.SimpleNamespace(), driver_props)
    device = read_caps(1)
    assert device.shared_memory_per_block == 0 and queries == [(1, 1)] and active == [0]
    with pytest.raises(policy.BackendCapabilityUnavailable, match="shared-memory capacity"):
        policy.hcu_alpha_launch("float32", 65, 3, device)


@pytest.mark.parametrize("backend,compiler", [("cuda", "cuda"), ("rocm", "amd")])
def test_non_hcu_backend_caps_does_not_query_hcu_lds(monkeypatch, backend, compiler):
    read_caps, queries, _ = _backend_caps_harness(
        monkeypatch, types.SimpleNamespace(), AssertionError("unexpected HCU query"),
        backend=backend, compiler=compiler)
    assert read_caps(1).shared_memory_per_block == 0 and queries == []


@pytest.mark.parametrize("property_name", ["shared_memory_per_block", "sharedMemPerBlock"])
def test_hcu_backend_caps_preserves_reported_torch_limits(monkeypatch, property_name):
    read_caps, queries, _ = _backend_caps_harness(
        monkeypatch, types.SimpleNamespace(**{property_name: 16384, "max_threads_per_block": 256}),
        AssertionError("driver fallback should be unnecessary"))
    device = read_caps(1)
    assert device.shared_memory_per_block == 16384 and device.max_threads_per_block == 256
    assert device.legal_num_warps == (1, 2, 4) and queries == []


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("n", [0, 1, 7, 32, 33, 64, 65, 129])
@pytest.mark.parametrize("longest", [0, 1, 7, 65, 1025])
def test_hcu_native_alpha_shape_policy_without_tle(dtype, n, longest):
    # No package version, primitive namespace, or shared-memory capacity needed.
    cfg = policy.hcu_alpha_native_launch(dtype, n, longest, caps(compiler_backend="hcu"))
    assert cfg["block_rows"] == 1 and cfg["num_stages"] == 1
    assert cfg["shared_bytes"] == 0 and cfg["uses_tle"] is False
    assert cfg["num_warps"] == (2 if dtype == "complex64" and n > 64 else 1)
    if dtype.startswith("complex"):
        assert cfg["block_nnz"] <= (32 if dtype == "complex64" else 16)
        assert cfg["block_nnz"] <= 1 << (max(1, longest) - 1).bit_length()
    else:
        assert cfg["warp_size"] <= 64 and cfg["factor"] <= 2
    assert cfg["block_cols"] >= min(n, 64)


def test_hcu_native_alpha_device_context_and_logical_out(monkeypatch):
    import importlib
    hcu = importlib.import_module(f"{PACKAGE}._hcu")
    monkeypatch.setattr(hcu, "is_hcu_runtime", lambda: True)
    active, calls = [0], []
    @contextmanager
    def device(index):
        before, active[0] = active[0], index
        try:
            yield
        finally:
            active[0] = before
    class Out:
        def is_conj(self):
            return False
        def is_neg(self):
            return True
        def copy_(self, value):
            calls.append(("copy", active[0], value))
    def inner(prepared, rhs, meta, out=None):
        calls.append(("kernel", active[0], out))
        return "computed"
    tree = ast.parse((SOURCE / "alpha_spmm_alg1.py").read_text(encoding="utf-8"))
    wrapper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_run_alpha_spmm_alg1")
    namespace = dict(__package__=PACKAGE, _is_rocm_runtime=lambda: True,
                     _ACCEL=types.SimpleNamespace(device=device), _run_alpha_spmm_alg1_impl=inner)
    exec(compile(ast.Module(body=[wrapper], type_ignores=[]), "alpha_spmm_alg1.py", "exec"), namespace)
    out = Out()
    assert namespace["_run_alpha_spmm_alg1"](object(), types.SimpleNamespace(device=1), {}, out=out) is out
    assert calls == [("kernel", 1, None), ("copy", 1, "computed")] and active == [0]


def test_hcu_multipanel_requires_actual_build_and_primitives(monkeypatch):
    import importlib
    hcu = importlib.import_module(f"{PACKAGE}._hcu")
    primitives = ("gpu.alloc", "gpu.local_ptr", "gpu.set_layout")
    device = caps(compiler_backend="hcu", shared_memory_per_block=65536)
    assert policy.multipanel_tle_reason(device, "0.7.1a1+hcu3.6", primitives=primitives) is None
    for bad in (replace(device, compiler_backend="amd"), replace(device, subgroup_width=32)):
        assert policy.multipanel_tle_reason(bad, "0.7.1a1+hcu3.6", primitives=primitives)
    assert "set_layout" in policy.multipanel_tle_reason(device, "0.7.1a1+hcu3.6", primitives=primitives[:2])
    reason = hcu.tle_unavailable_reason
    monkeypatch.setattr(hcu, "tle_unavailable_reason", lambda required, **kw:
                        reason(required, **{**kw, "primitives": primitives}))
    monkeypatch.setattr("importlib.metadata.version", lambda package: "0.7.1a1+hcu3.6")
    for n, layout, dtype, panels in ((7, "row", "float32", 1), (129, "row", "float32", 2),
                                    (129, "col", "float32", 1), (129, "row", "complex128", 1)):
        cfg, meta = policy.resolve_config("csr_shared_multipanel", dtype, n, layout, device)
        assert cfg["panels"] == panels and cfg["num_warps"] == 2 * panels
        assert meta["config_source"] == "hcu_wave64_heuristic"
    explicit, _ = policy.resolve_config("csr_shared_multipanel", "float32", 7, "row", device,
                                        {"panels": 4, "tile_rows": 1})
    assert explicit["num_warps"] == 4
    for legal in ((1,), (2,), (4,), (8,)):
        cfg, _ = policy.resolve_config("csr_shared_multipanel", "float32", 7, "row",
                                        replace(device, legal_num_warps=legal))
        assert cfg["num_warps"] in legal


def test_alpha_availability_requires_primitives_not_just_namespace(monkeypatch):
    import importlib
    names = {"_alpha_tle_unavailable_reason", "is_alpha_spmm_alg1_tle_available"}
    tree = ast.parse((SOURCE / "alpha_spmm_alg1.py").read_text(encoding="utf-8"))
    selected = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    namespace = dict(__package__=PACKAGE, tle=types.SimpleNamespace(gpu=types.SimpleNamespace()),
                     _is_rocm_runtime=lambda: False, _TLE_IMPORT_ERROR=None)
    exec(compile(selected, "alpha_spmm_alg1.py", "exec"), namespace)
    available = namespace["is_alpha_spmm_alg1_tle_available"]
    assert not available()
    namespace["tle"].gpu = types.SimpleNamespace(alloc=object(), local_ptr=object(), smem=object())
    assert available()  # Original CUDA kernels do not require explicit layouts.
    namespace["_is_rocm_runtime"] = lambda: True
    assert "set_layout" in namespace["_alpha_tle_unavailable_reason"]()
    namespace["tle"].gpu = types.SimpleNamespace(**{name: object() for name in
        ("alloc", "local_ptr", "smem", "set_layout", "BlockEncoding", "SlicedEncoding")})
    current = [caps(compiler_backend="amd", shared_memory_per_block=65536)]
    runtime = types.ModuleType(f"{PACKAGE}._spmm_csr_runtime")
    runtime.backend_caps = lambda device: current[0]
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    namespace["_ACCEL"] = types.SimpleNamespace(current_device=lambda: 0)
    monkeypatch.setattr("importlib.metadata.version", lambda package: "0.7.1a1+hcu3.6")
    assert "hcu compiler" in namespace["_alpha_tle_unavailable_reason"]()
    hcu = importlib.import_module(f"{PACKAGE}._hcu")
    monkeypatch.setattr(hcu, "import_module", lambda name: types.SimpleNamespace(
        TLE_SUPPORTED_PRIMITIVES=("gpu.alloc", "gpu.local_ptr")))
    current[0] = replace(current[0], compiler_backend="hcu")
    assert "gpu.set_layout" in namespace["_alpha_tle_unavailable_reason"]()


def test_hcu_alpha_shared_producer_consumer_contract():
    tree = ast.parse((SOURCE / "_alpha_spmm_alg1_hcu.py").read_text(encoding="utf-8"))
    calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert calls.count("tl.debug_barrier") == 2
    assert not any(any(forbidden in name for forbidden in ("inline_asm", "raw.", "pipe", "warp_specialize", "barrier_arrive")) for name in calls)
    for lanes in (4, 8, 16, 32, 64):
        for chunk in (lanes, 64):
            for row in range(128 // lanes):
                offsets = [j ^ ((row * lanes) % chunk) for j in range(chunk)]
                assert sorted(offsets) == list(range(chunk))


def test_hcu_alpha_global_address_products_are_int64():
    """Execute the kernel's address expressions with fixed-width scalar values."""
    class Index:
        def __init__(self, value, bits=32):
            self.bits = bits
            self.value = (int(value) + 2 ** (bits - 1)) % (2 ** bits) - 2 ** (bits - 1)
        def to(self, bits):
            return Index(self.value, bits)
        def __add__(self, other):
            other = other if isinstance(other, Index) else Index(other, self.bits)
            return Index(self.value + other.value, max(self.bits, other.bits))
        def __mul__(self, other):
            other = other if isinstance(other, Index) else Index(other, self.bits)
            return Index(self.value * other.value, max(self.bits, other.bits))
    tree = ast.parse((SOURCE / "_alpha_spmm_alg1_hcu.py").read_text(encoding="utf-8"))
    kernel = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "alpha_hcu_kernel")
    assignments = [node for node in kernel.body if isinstance(node, ast.Assign)
                   and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("first_row", "rows", "cols")]
    env = dict(tl=types.SimpleNamespace(program_id=lambda axis: Index(1500000000 if axis == 0 else 20000000), int64=64),
               R=2, BN=128, r=Index(1), n=Index(7))
    exec(compile(ast.Module(body=assignments, type_ignores=[]), "hcu_global_address", "exec"), env)
    assert env["rows"].bits == env["cols"].bits == 64
    assert env["first_row"].value == 3000000000
    assert env["cols"].value == 20000000 * 128 + 7
    assert (env["rows"] * 4096).value == 3000000001 * 4096
    loop = next(node for node in kernel.body if isinstance(node, ast.While))
    assert ast.unparse(loop.test) == "base < longest"
    assert isinstance(loop.body[-1], ast.AugAssign) and ast.unparse(loop.body[-1]) == "base += K"


@pytest.mark.parametrize("lengths,tile,rows", [
    ([], 0, 2),
    ([0, 0, 0], 0, 2),
    ([5, 2, 193, 0, 65], 0, 2),
    ([5, 2, 193, 0, 65], 1, 2),
    ([5, 2, 193, 0, 65], 2, 2),
    ([65], 0, 32),
])
@pytest.mark.parametrize("row_base,nnz_base", [(0, 0), (2**32, 2**40)])
def test_hcu_alpha_scalar_loop_bound_masks_tail_and_preserves_int64(lengths, tile, rows, row_base, nnz_base):
    """Execute the production control expressions without a GPU layout reduction."""
    class Scalar(int):
        def to(self, dtype):
            assert dtype == "int64"
            return self
    class Pointer:
        def __init__(self, offset=0):
            self.offset = offset
        def __add__(self, offset):
            return Pointer(self.offset + offset)
    pointers = {row_base: nnz_base}
    for row, length in enumerate(lengths):
        pointers[row_base + row + 1] = pointers[row_base + row] + length
    def load(pointer, mask, other):
        assert isinstance(mask, bool)
        # A true tail mask would access an absent entry and fail this test.
        return Scalar(pointers[pointer.offset] if mask else other)
    def full(shape, value, dtype):
        assert shape == () and dtype == "int64"
        return Scalar(value)
    tree = ast.parse((SOURCE / "_alpha_spmm_alg1_hcu.py").read_text(encoding="utf-8"))
    kernel = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "alpha_hcu_kernel")
    control = [node for node in kernel.body if isinstance(node, ast.For) or (
        isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "longest")]
    env = dict(tl=types.SimpleNamespace(full=full, load=load, maximum=max,
                                      static_range=range, int64="int64"),
               P=Pointer(), first_row=Scalar(row_base + tile * rows),
               R=rows, M=row_base + len(lengths))
    exec(compile(ast.Module(body=control, type_ignores=[]), "hcu_scalar_loop_bound", "exec"), env)
    assert env["longest"] == max(lengths[tile * rows:(tile + 1) * rows], default=0)


def test_alpha_prepare_rejects_int64_column_overflow_before_cast():
    class Value:
        def __init__(self, value):
            self.value = value
        def item(self):
            return self.value
    class Tensor:
        ndim, device, dtype = 1, "cuda:0", "int64"
        def __init__(self, values):
            self.values = values
        def numel(self):
            return len(self.values)
        def __getitem__(self, key):
            return Tensor(self.values[key]) if isinstance(key, slice) else Value(self.values[key])
        def __lt__(self, other):
            return [a < b for a, b in zip(self.values, other.values)]
        def min(self):
            return Value(min(self.values))
        def max(self):
            return Value(max(self.values))
        def contiguous(self):
            raise AssertionError("overflow must be rejected before conversion/materialization")
    tree = ast.parse((SOURCE / "spmm_csr.py").read_text(encoding="utf-8"))
    prepare = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_prepare_spmm_csr_matrix")
    env = dict(torch=types.SimpleNamespace(int32="int32", int64="int64", any=lambda values: Value(any(values))),
               _is_accel_tensor=lambda value: True, SUPPORTED_SPMM_VALUE_DTYPES=("int64",),
               SUPPORTED_INDEX_DTYPES=("int32", "int64"), _INDEX_LIMIT_INT32=2**31-1)
    exec(compile(ast.Module(body=[prepare], type_ignores=[]), "spmm_csr.py", "exec"), env)
    with pytest.raises(ValueError, match="int32 range"):
        env["_prepare_spmm_csr_matrix"](Tensor([1]), Tensor([2**31]), Tensor([0, 1]), (1, 2**31+1))


def _host_functions(**extra):
    names = {"_spmm_device_wave_info", "_spmm_hip_base_launch_overrides"}
    tree = ast.parse((SOURCE / "spmm_csr.py").read_text(encoding="utf-8"))
    selected = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    namespace = {"_is_rocm_runtime": lambda: True, "SpmmCsrAlgorithmUnavailable": NotImplementedError, **extra}
    exec(compile(selected, "spmm_csr.py", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("arch", ["gfx936", "gfx936:sramecc+:xnack-", "gfx942", "unknown"])
@pytest.mark.parametrize("compiler", ["hcu", "amd", "unknown"])
def test_base_profile_is_arch_specific_and_wave_sized(width, arch, compiler):
    launch = _host_functions()["_spmm_hip_base_launch_overrides"]
    bn, bk, waves, stages = launch(32, 128, None, None, None, None,
                                   device_props={"warp_size": width, "arch": arch, "compiler_backend": compiler})
    assert bn == 32 and waves * width == 64 and stages == 1
    assert bk == (16 if compiler == "hcu" and width == 64 and arch.split(":")[0] == "gfx936" else 32)


@pytest.mark.parametrize("dtype,components", [("float32", 1), ("float64", 2), ("complex64", 2), ("complex128", 4)])
@pytest.mark.parametrize("n", [1, 32, 64, 129])
def test_hcu_base_live_gather_budget_and_explicit_options(dtype, components, n):
    launch = _host_functions()["_spmm_hip_base_launch_overrides"]
    device = dict(warp_size=64, arch="gfx936", compiler_backend="hcu")
    bn, bk, waves, stages = launch(n, 1024, None, None, None, None, device_props=device, dtype_name=dtype)
    assert bn * bk * components <= 1024
    assert stages == 1
    explicit = launch(n, 1024, 32, 256, 2, 1, device_props=device, dtype_name=dtype)
    assert explicit == (32, 256, 2, 1)


def test_missing_wave_property_uses_requested_device_target():
    active = [0]
    @contextmanager
    def device(index):
        previous = active[0]
        active[0] = index
        try:
            yield
        finally:
            active[0] = previous
    def target():
        return types.SimpleNamespace(backend="hip", arch=f"device{active[0]}", warp_size=64 if active[0] == 1 else 32)
    env = _host_functions(_ACCEL=types.SimpleNamespace(device=device),
                          triton=types.SimpleNamespace(runtime=types.SimpleNamespace(driver=types.SimpleNamespace(
                              active=types.SimpleNamespace(get_current_target=target)))))
    assert env["_spmm_device_wave_info"](1, types.SimpleNamespace()) == (64, "device1")
    assert active == [0]
    env["triton"] = types.SimpleNamespace()
    with pytest.raises(NotImplementedError, match="reported wave32 or wave64"):
        env["_spmm_device_wave_info"](0, types.SimpleNamespace())
    env["_is_rocm_runtime"] = lambda: False
    assert env["_spmm_device_wave_info"](0, types.SimpleNamespace()) == (32, "")


@pytest.mark.parametrize("timing,return_time", [(False, False), (False, True), (True, False), (True, True)])
def test_registered_run_context_covers_primary_and_diagnostics(timing, return_time):
    active, calls = [0], []
    @contextmanager
    def device(index):
        previous = active[0]
        active[0] = index
        try:
            yield
        finally:
            active[0] = previous
    marker = object()
    def inner(prepared, rhs, **kwargs):
        calls.append((active[0], kwargs["timing"]))
        elapsed = 70.0 if kwargs["timing"] else 7.0
        meta = dict(gpu_ms=elapsed, process_gpu_ms=40.0, compute_ms=30.0)
        return (marker, elapsed, meta) if kwargs["return_time"] else (marker, meta)
    timing_spec = importlib.util.spec_from_file_location("_hip_spmm_timing_tests", SOURCE / "_timing_contract.py")
    timing_module = importlib.util.module_from_spec(timing_spec)
    timing_spec.loader.exec_module(timing_module)
    tree = ast.parse((SOURCE / "spmm_csr.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "flagsparse_spmm_csr_run")
    namespace = dict(_is_rocm_runtime=lambda: True, torch=types.SimpleNamespace(is_tensor=lambda value: True),
                     _is_accel_tensor=lambda value: True, _ACCEL=types.SimpleNamespace(device=device),
                     _flagsparse_spmm_csr_run_impl=inner, separate_timing_diagnostics=timing_module.separate_timing_diagnostics)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "spmm_csr.py", "exec"), namespace)
    run = namespace["flagsparse_spmm_csr_run"]
    assert list(inspect.signature(run).parameters) == [
        "prepared", "B", "alg", "config", "out", "out_dtype", "op", "op_b", "dense_layout",
        "return_time", "return_meta", "timing", "diagnostics"]
    result = run(object(), types.SimpleNamespace(device=1), timing=timing, return_time=return_time, return_meta=True)
    assert result[0] is marker and result[-1]["gpu_ms"] == 7.0
    assert calls == ([(1, False), (1, True)] if timing else [(1, False)])
    assert active == [0]

    def broken(*args, **kwargs):
        assert active == [1]
        raise RuntimeError("launch failed")
    namespace["_flagsparse_spmm_csr_run_impl"] = broken
    with pytest.raises(RuntimeError, match="launch failed"):
        run(object(), types.SimpleNamespace(device=1), timing=timing)
    assert active == [0]


@pytest.mark.parametrize("backend,algorithm_name,width,forward", [
    ("rocm", "alpha_alg1_tle_opt", 64, True),
    ("rocm", "alpha_alg1_tle_opt2", 64, True),
    ("cuda", "alpha_alg1_tle_opt", 64, False),
    ("cuda", "alpha_alg1_tle_opt2", 64, False),
    ("rocm", "csr_base", 64, False),
    ("rocm", "alpha_alg1_tle_opt", 32, False),
])
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("timing", [False, True])
def test_registered_alpha_metadata_preserves_identity_and_timing(
    backend, algorithm_name, width, forward, dtype, timing
):
    # Execute the actual public metadata assembly, without importing a GPU
    # runtime or copying its implementation into a test-only helper.
    tree = ast.parse((SOURCE / "spmm_csr.py").read_text(encoding="utf-8"))
    impl = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "_flagsparse_spmm_csr_run_impl")
    block = next(node for node in impl.body if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Name) and node.test.id == "return_meta")
    hcu_fields = dict(
        execution_path="native_complex" if dtype.startswith("complex") else "hcu_explicit_lds",
        launch_version="launch-canary", uses_tle=not dtype.startswith("complex"), uses_tle_raw=False,
        hardware_validation="unverified", physical_wave_size=width,
        num_warps=2, num_stages=1, shared_bytes=0 if dtype.startswith("complex") else 2048,
    )
    # The materialized execution route has op=non even when the public caller
    # requested a transpose. It must not replace that op or the full-run timers.
    route_meta = dict(hcu_fields, op="non", alg="internal_alpha", display_name="internal display",
                      operator_ms=901.0, gpu_ms=900.0, process_cpu_ms=99.0,
                      process_gpu_ms=3.0, compute_ms=4.5, diagnostics={"route": "canary"})
    namespace = dict(
        return_meta=True, algorithm=types.SimpleNamespace(name=algorithm_name, display_name="public Alpha"),
        prepared=types.SimpleNamespace(data=types.SimpleNamespace(dtype=dtype)),
        B=types.SimpleNamespace(dtype=dtype), output_dtype=dtype, op_name="trans",
        materialize_legacy=False, route_meta=route_meta, dense_layout="row", half_legacy=False,
        fp64_output=False,
        operator_ms=11.25, gpu_ms=10.0, process_cpu_ms=1.25, process_gpu_ms=5.0,
        auto_selection=None, extension=False, timing=timing, diagnostics=True,
        _is_rocm_runtime=lambda: backend == "rocm",
    )
    exec(compile(ast.Module(body=[block], type_ignores=[]), "spmm_csr.py", "exec"), namespace)
    meta = namespace["meta"]
    assert meta["alg"] == algorithm_name and meta["display_name"] == "public Alpha"
    assert meta["op"] == "trans"
    assert (meta["operator_ms"], meta["gpu_ms"], meta["process_cpu_ms"]) == (11.25, 10.0, 1.25)
    assert meta["diagnostics"] == {"route": "canary"}
    if timing:
        assert meta["process_gpu_ms"] == 5.0 and meta["compute_ms"] == 4.5
    else:
        assert "process_gpu_ms" not in meta and "compute_ms" not in meta
    if forward:
        assert {name: meta[name] for name in hcu_fields} == hcu_fields
    else:
        assert hcu_fields.keys().isdisjoint(meta)
