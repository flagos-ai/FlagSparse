# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HIP launch/auto contracts, including machines without torch or Triton."""

import ast
import importlib.util
import inspect
import sys
import types
from dataclasses import replace
from contextlib import contextmanager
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


def _host_functions(**extra):
    names = {"_spmm_device_wave_info", "_spmm_hip_base_launch_overrides"}
    tree = ast.parse((SOURCE / "spmm_csr.py").read_text(encoding="utf-8"))
    selected = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    namespace = {"_is_rocm_runtime": lambda: True, "SpmmCsrAlgorithmUnavailable": NotImplementedError, **extra}
    exec(compile(selected, "spmm_csr.py", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("arch", ["gfx936", "gfx936:sramecc+:xnack-", "gfx942", "unknown"])
def test_base_profile_is_arch_specific_and_wave_sized(width, arch):
    launch = _host_functions()["_spmm_hip_base_launch_overrides"]
    bn, bk, waves, stages = launch(32, 128, None, None, None, None,
                                   device_props={"warp_size": width, "arch": arch})
    assert bn == 32 and waves * width == 64 and stages == 1
    assert bk == (16 if width == 64 and arch.split(":")[0] == "gfx936" else 32)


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
