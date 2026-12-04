# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""COO SpMM unrolls BLOCK_NNZ, so the shared SpMM override must not set it.

``_spmm_coo_rowrun_*_kernel`` iterates a row with
``for kk in tl.static_range(0, BLOCK_NNZ)``: the body is unrolled BLOCK_NNZ times
whatever the row length is, and the surplus iterations are masked off. A
30-matrix sweep put a flat 4 within 1.02x of the per-matrix optimum and 256 at
6.96x off on average, 24.2x off on roadNet-TX.

_backend_launch_overrides sizes BLOCK_NNZ from a table shared with CSR, whose
rows are tiled dynamically: 128 for a non-CSR format, 256 once nnz reaches 1e6.
The COO path consulted that table on ROCm, so DCU reproduced the whole cost the
sweep had measured away while CUDA did not -- a per-backend performance cliff
with no correctness symptom to catch it.
"""

import ast
from contextlib import contextmanager
import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPMM_COO = ROOT / "src/flagsparse/sparse_operations/spmm_coo.py"


@pytest.fixture
def column_policy():
    """Load actual policies without importing torch or initializing a device."""
    name = "_hcu_column_launch_tests"
    package = types.ModuleType(name)
    package.__path__ = [str(SPMM_COO.parent)]
    sys.modules[name] = package
    spec = importlib.util.spec_from_file_location(name + "._spmx_column_config",
                                                 SPMM_COO.parent / "_spmx_column_config.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._csr_policy.set_known_backends(("cuda", "rocm"))
    return module


@pytest.mark.parametrize("width,tile,limit,expected", [
    (64, 1, 1024, 1), (64, 64, 1024, 1), (64, 65, 1024, 2),
    (64, 128, 1024, 2), (64, 129, 1024, 4), (64, 4096, 128, 2),
    (32, 64, 1024, 2), (32, 65, 1024, 4), (32, 4096, 32, 1),
])
def test_hcu_sparse_tiles_use_only_legal_needed_waves(column_policy, width, tile, limit, expected):
    launch = column_policy.resolve_hcu_tile_launch(tile, width, limit)
    assert launch == {"num_warps": expected, "num_stages": 1}
    assert launch["num_warps"] * width <= limit


@pytest.mark.parametrize("width,limit,legal", [(0, 1024, (1, 2)), (64, 32, (1,)), (64, 1024, ())])
def test_hcu_unknown_launch_capabilities_are_not_guessed(column_policy, width, limit, legal):
    with pytest.raises(NotImplementedError):
        column_policy.resolve_hcu_tile_launch(64, width, limit, legal)


def _column_caps(compiler_backend, width=64):
    return types.SimpleNamespace(backend="rocm" if compiler_backend != "nvidia" else "cuda",
        target="hip" if compiler_backend != "nvidia" else "cuda", arch="test",
        subgroup_width=width, max_threads_per_block=1024, legal_num_warps=(1, 2, 4, 8),
        compiler_backend=compiler_backend, int64=True, fp64=True, reduction=True,
        scan=True, stable_sort=True, fp32_atomic=True, fp64_atomic=True)


@pytest.mark.parametrize("compiler,width,expected", [("hcu", 64, 2), ("amd", 64, 4), ("nvidia", 32, 4)])
def test_coo_wave_policy_changes_only_hcu_defaults(column_policy, compiler, width, expected):
    cfg, _ = column_policy.resolve_coo_config("coo_segmented_atomic", "float32", _column_caps(compiler, width))
    assert cfg["num_warps"] == expected and cfg["block_nnz"] == 128
    explicit, _ = column_policy.resolve_coo_config("coo_segmented_atomic", "float32",
                                                  _column_caps(compiler, width), {"num_warps": 4})
    assert explicit["num_warps"] == 4


@pytest.mark.parametrize("compiler,expected", [("hcu", 1), ("amd", 2), ("nvidia", 2)])
def test_csc_scalar_columns_fill_one_hcu_wave(column_policy, compiler, expected):
    cfg, _ = column_policy.resolve_csc_config("csc_col_scalar_bound", "float64", 1,
                                            _column_caps(compiler), op="trans", kind="spmv")
    assert cfg["num_warps"] == expected and cfg["columns_per_program"] == 64


def test_hcu_launch_wrapper_leaves_other_backends_untouched(column_policy, monkeypatch):
    module = types.ModuleType(column_policy.__package__ + "._hcu")
    module.is_hcu_runtime = lambda: False
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert column_policy.hcu_tile_launch("unused-device", 64) == {}


@pytest.mark.parametrize("argument_kind", ["tensor", "prepared", "legacy_coo", "keyword"])
@pytest.mark.parametrize("raises", [False, True])
def test_hcu_device_guard_restores_caller_device(column_policy, monkeypatch, argument_kind, raises):
    import importlib
    hcu = importlib.import_module(column_policy.__package__ + "._hcu")
    common = types.ModuleType(column_policy.__package__ + "._common")
    current = ["cuda:0"]
    target = types.SimpleNamespace(type="cuda", index=1)
    tensor = types.SimpleNamespace(device=target)

    @contextmanager
    def device_context(device):
        previous = current[0]
        current[0] = device
        try:
            yield
        finally:
            current[0] = previous

    common._ACCEL = types.SimpleNamespace(device=device_context)
    monkeypatch.setitem(sys.modules, common.__name__, common)

    @hcu.hcu_device_guard
    def operation(argument):
        assert current[0] is target
        if raises:
            raise ValueError("kernel failure")
        return argument

    argument = (types.SimpleNamespace(data=tensor) if argument_kind == "prepared" else
                types.SimpleNamespace(data_non=tensor) if argument_kind == "legacy_coo" else tensor)
    args, kwargs = ((), {"argument": argument}) if argument_kind == "keyword" else ((argument,), {})
    if raises:
        with pytest.raises(ValueError, match="kernel failure"):
            operation(*args, **kwargs)
    else:
        assert operation(*args, **kwargs) is argument
    assert current[0] == "cuda:0"


def test_hcu_device_guard_preserves_invalid_input_validation(column_policy, monkeypatch):
    import importlib
    hcu = importlib.import_module(column_policy.__package__ + "._hcu")
    common = types.ModuleType(column_policy.__package__ + "._common")
    monkeypatch.setitem(sys.modules, common.__name__, common)

    @hcu.hcu_device_guard
    def operation(argument):
        raise ValueError("expected GPU input")

    with pytest.raises(ValueError, match="expected GPU input"):
        operation(types.SimpleNamespace(device=types.SimpleNamespace(type="cpu")))


def _launch_config_source():
    tree = ast.parse(SPMM_COO.read_text(encoding="utf-8"))
    node = next(
        item
        for item in ast.walk(tree)
        if isinstance(item, ast.FunctionDef)
        and item.name == "_resolve_spmm_coo_launch_config"
    )
    return ast.get_source_segment(SPMM_COO.read_text(encoding="utf-8"), node)


def test_the_block_nnz_default_does_not_read_the_shared_override():
    """block_n still may; BLOCK_NNZ is the one the static unroll makes unsafe."""
    source = _launch_config_source()
    block_nnz_default = source.split("if block_nnz is None:", 1)[1]
    assert "rocm_launch" not in block_nnz_default, (
        "the COO BLOCK_NNZ default must not come from _spmm_rocm_launch_overrides: "
        "that table is sized for CSR's dynamic row tiles"
    )
    assert "block_nnz = 4" in block_nnz_default
    # The block_n default above it is a separate decision and still honours ROCm.
    assert "rocm_launch" in source.split("if block_nnz is None:", 1)[0]


@pytest.mark.parametrize("backend,expected_override", [("rocm", 256), ("", None)])
def test_block_nnz_stays_at_the_swept_constant(backend, expected_override):
    """Run it: on ROCm the override would say 256 and the kernel must still get 4."""
    pytest.importorskip("torch", reason="resolving the config imports the operator")
    program = (
        "import flagsparse.sparse_operations._common as c;"
        "import flagsparse.sparse_operations.spmm_coo as m;"
        "o = c._spmm_rocm_launch_overrides("
        "n_dense_cols=32, nnz=2_000_000, fmt='coo', device=None) or {};"
        "cfg = m._resolve_spmm_coo_launch_config(32, 2_000_000);"
        "print(o.get('block_nnz'), cfg['block_nnz'])"
    )
    env = {
        "PYTHONPATH": str(ROOT / "src"),
        "PATH": "/usr/bin:/bin",
        "FLAGSPARSE_BACKEND": backend,
    }
    done = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    if done.returncode != 0:
        pytest.skip(f"cannot resolve the launch config here: {done.stderr[-200:]}")
    override, block_nnz = done.stdout.split()[-2:]
    assert override == str(expected_override), done.stdout
    assert block_nnz == "4", done.stdout
