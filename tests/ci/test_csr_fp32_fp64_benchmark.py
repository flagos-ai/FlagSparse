# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract checks; native API doubles never stand in for GPU accuracy tests."""

import ast
from contextlib import nullcontext
import ctypes
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
COMBO = "float32:float32:float64"


def load_function(relative, name):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("operator", ["spmv_csr", "spmm_csr"])
def test_fp32_fp64_combo_requires_csr_context(operator):
    parse = load_function("tests/benchmark_utils.py", "parse_type_combos")
    assert parse(COMBO + "," + COMBO, [], operator=operator) == (("float32", "float32", "float64"),)
    with pytest.raises(ValueError, match="conflicts"):
        parse(COMBO, ["--dtypes=float64"], operator=operator)


@pytest.mark.parametrize("operator", [None, "spmv_coo", "spmv_csc", "spmm_coo", "spmm_csc"])
def test_fp32_fp64_other_formats_rejected(operator):
    parse = load_function("tests/benchmark_utils.py", "parse_type_combos")
    with pytest.raises(ValueError, match="requires CSR SpMV or CSR SpMM"):
        parse(COMBO, [], operator=operator)


@pytest.mark.parametrize("operator", [None, "spmv_csr", "spmm_csr", "spmv_coo", "spmm_csc"])
def test_original_four_type_combinations_unchanged(operator):
    parse = load_function("tests/benchmark_utils.py", "parse_type_combos")
    combos = [(storage, storage, output) for storage in ("float16", "bfloat16")
              for output in (storage, "float32")]
    assert parse(",".join(":".join(combo) for combo in combos), [], operator=operator) == tuple(combos)


class Dtype(str):
    is_complex = False


class Tensor:
    def __init__(self, dtype, device, shape=(1,), address=19):
        self.dtype, self.device, self.shape, self.address = dtype, device, shape, address
        self.ndim = len(shape)

    def stride(self, axis=None):
        strides = (1,) * self.ndim
        return strides if axis is None else strides[axis]

    def is_contiguous(self):
        return True

    def numel(self):
        return 1

    def data_ptr(self):
        return self.address

    def to(self, target):
        # Device transfers are allowed; silently promoting the inputs is not.
        if isinstance(target, Dtype):
            assert target == self.dtype
        return self

    def cpu(self):
        return self


@pytest.fixture
def native_vendor(monkeypatch):
    device = SimpleNamespace(type="cuda", index=0)
    torch = SimpleNamespace(**{name: Dtype(name) for name in (
        "float16", "bfloat16", "float32", "float64", "complex64", "complex128", "int8", "int32", "int64", "uint8")})
    torch.version = SimpleNamespace(hip=None)
    torch.cuda = SimpleNamespace(device=lambda _: nullcontext(), set_device=lambda _: None,
                                 synchronize=lambda _: None,
                                 current_stream=lambda _: SimpleNamespace(cuda_stream=23))
    torch.device = lambda *args: device
    torch.empty = lambda *args, dtype, device: Tensor(dtype, device)
    torch.empty_strided = lambda shape, stride, dtype, device: Tensor(dtype, device, shape)
    monkeypatch.setitem(sys.modules, "torch", torch)
    spec = importlib.util.spec_from_file_location("_csr_fp32_fp64_vendor_test", ROOT / "tests/cusparse_generic_baseline.py")
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    return baseline, torch, device


@pytest.mark.parametrize("fmt", ["coo", "csc"])
def test_vendor_new_contract_is_csr_only(native_vendor, fmt):
    baseline, torch, _ = native_vendor
    with pytest.raises(NotImplementedError, match="only for native CSR"):
        baseline._validate_fp32_fp64_contract(fmt, torch.float32, torch.float32, torch.float64, torch.float64)


def test_vendor_new_contract_must_not_default_to_fp32_compute(native_vendor):
    baseline, torch, _ = native_vendor
    with pytest.raises(ValueError, match="requires FP64 vendor compute"):
        baseline._validate_fp32_fp64_contract("csr", torch.float32, torch.float32, torch.float64, torch.float32)


@pytest.mark.parametrize("matrix", [False, True], ids=["spmv", "spmm"])
@pytest.mark.parametrize("native_status,expected", [(0, "PASS"), (10, "SKIP"), (3, "ERROR")])
def test_worker_probes_actual_fp32_inputs_fp64_output_and_compute(
        native_vendor, monkeypatch, tmp_path, matrix, native_status, expected):
    baseline, torch, device = native_vendor
    calls, released = [], []
    operation = "SpMM" if matrix else "SpMV"

    class Function:
        def __init__(self, suffix):
            self.suffix = suffix

        def __call__(self, *args):
            calls.append((self.suffix, args))
            if self.suffix == operation + "_bufferSize":
                return native_status
            if self.suffix.startswith("Create"):
                ctypes.cast(args[0], ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(17)
            elif self.suffix == "GetVersion":
                ctypes.cast(args[1], ctypes.POINTER(ctypes.c_int))[0] = 12000
            elif self.suffix.startswith("Destroy"):
                released.append(self.suffix)
            return 0

    dense = "DnMat" if matrix else "DnVec"
    suffixes = ["Create", "Destroy", "SetStream", "GetVersion", "CreateCsr", "DestroySpMat",
                "Create" + dense, "Destroy" + dense, operation, operation + "_bufferSize"]
    library = SimpleNamespace(**{"cusparse" + suffix: Function(suffix) for suffix in suffixes})
    monkeypatch.setattr(baseline.ctypes, "CDLL", lambda name: library)
    monkeypatch.setattr(baseline.ctypes.util, "find_library", lambda name: name)
    payload = dict(backend="cuda", fmt="csr", matrix=matrix, device_index=0, shape=(1, 1),
                   arrays=(Tensor(torch.float32, device), Tensor(torch.int32, device), Tensor(torch.int32, device)),
                   rhs=Tensor(torch.float32, device, (1, 1) if matrix else (1,)),
                   output_shape=(1, 1) if matrix else (1,), output_stride=(1, 1) if matrix else (1,),
                   output_dtype=torch.float64, compute_dtype=torch.float64, op_a="non", op_b="non",
                   golden=Tensor(torch.float64, device), rtol=1e-10, atol=1e-10, warmup=0, iters=1)
    torch.load = lambda *args, **kwargs: payload
    timings = []

    def time_run(run, warmup, iters):
        timings.append((warmup, iters))
        return run(), 0.25

    monkeypatch.setitem(sys.modules, "utils", SimpleNamespace(
        cuda_event_benchmark_filtered=time_run,
        tensor_accuracy_metrics=lambda *args: dict(passed=True)))
    response = tmp_path / "response.json"
    baseline._isolated_benchmark_worker(tmp_path / "request.pt", response)
    result = json.loads(response.read_text(encoding="utf-8"))
    assert result["vendor_status"] == expected
    assert result["vendor_compute_dtype"] == "float64"
    assert result["vendor_a_dtype"] == result["vendor_rhs_dtype"] == "float32"
    assert result["vendor_output_dtype"] == "float64"
    sparse_args = next(args for name, args in calls if name == "CreateCsr")
    assert sparse_args[-1] == 0  # CUDA_R_32F, original values pointer.
    assert sparse_args[6].value == payload["arrays"][0].data_ptr()
    dense_types = [args[-2] if matrix else args[-1] for name, args in calls if name == "Create" + dense]
    assert dense_types == [0, 1]  # FP32 RHS and FP64 output descriptors.
    probe = next(args for name, args in calls if name == operation + "_bufferSize")
    assert probe[-3] == 1  # CUDA_R_64F compute, without input conversion.
    assert isinstance(probe[3 if matrix else 2]._obj, ctypes.c_double)
    assert len(released) == 4
    if expected == "PASS":
        assert result["vendor_ms"] == 0.25 and timings == [(0, 1)]
    else:
        assert "vendor_ms" not in result and not timings
        assert result["vendor_status_code"] == native_status
        assert result["vendor_probe_stage"] == operation + "_bufferSize"
        assert ("not supported" in result["vendor_reason"]) == (expected == "SKIP")
