"""CPU launch contracts for FP32-storage/FP64-compute CSR SpMM."""
import importlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
import triton.language as tl

module = importlib.import_module("flagsparse.sparse_operations.spmm_csr")
runtime = importlib.import_module("flagsparse.sparse_operations._spmm_csr_runtime")
policy = importlib.import_module("flagsparse.sparse_operations._spmm_csr_config")

LEGACY = ("csr_base", "csr_base_accuracy", "spmm_csr_alg1", "spmm_csr_alg2",
          "spmm_csr_alg2_accuracy", "spmm_csr_alg2_accuracy_hp")
EXTENSIONS = tuple(a for a in policy.NEW_ALGORITHMS
                   if "float32" in policy.algorithm_spec(a)["value_dtypes"])


def tensors():
    return (torch.ones(3), torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([0, 3], dtype=torch.int32), torch.ones(3, 7))


def caps(**changes):
    base = policy.BackendCaps("cuda", "cuda", "80", 32, 1024, (1, 2, 4, 8),
                              fp64=True, int64=True, reduction=True, stable_sort=True,
                              scan=True, fp32_atomic=True, fp64_atomic=True,
                              shared_memory_per_block=65536)
    return replace(base, **changes)


@pytest.mark.parametrize("op", ["non", "trans", "conj"])
def test_registered_wide_output_algorithm_filter(op):
    names = module.list_spmm_csr_algorithms(op, torch.float32,
                                           rhs_dtype=torch.float32, out_dtype=torch.float64)
    assert set(LEGACY + EXTENSIONS).issubset(names)
    half_wide = module.list_spmm_csr_algorithms(op, torch.float16,
                                               rhs_dtype=torch.float16, out_dtype=torch.float32)
    assert not any(name.startswith("alpha_alg1_tle_") for name in half_wide)
    assert not module.list_spmm_csr_algorithms(op, torch.float16,
                                              rhs_dtype=torch.float16, out_dtype=torch.float64)


@pytest.mark.parametrize("via_out", [False, True])
def test_high_level_wide_output_enters_registered_route(monkeypatch, via_out):
    data, indices, indptr, rhs = tensors()
    prepared = SimpleNamespace(shape=(1, 3))
    prepare = MagicMock(return_value=prepared)
    run = MagicMock(return_value="registered")
    monkeypatch.setattr(module, "prepare_spmm_csr_route", prepare)
    monkeypatch.setattr(module, "flagsparse_spmm_csr_run", run)
    kwargs = {"out": torch.empty(1, 7, dtype=torch.float64)} if via_out else {"out_dtype": torch.float64}
    assert module.flagsparse_spmm_csr(data, indices, indptr, rhs, (1, 3), **kwargs) == "registered"
    assert prepare.call_args.args[0] is data
    assert run.call_args.args == (prepared, rhs)


@pytest.mark.parametrize("input_dtype,output_dtype", [
    (torch.float32, torch.float64), (torch.float32, torch.float32),
    (torch.float64, torch.float64), (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16),
])
def test_registered_run_preserves_existing_precision_routes(monkeypatch, input_dtype, output_dtype):
    data, indices, indptr, rhs = tensors()
    data, rhs = data.to(input_dtype), rhs.to(input_dtype)
    prepared = module.PreparedCsrSpmmRoute(data, indices, indptr, (1, 3), 1, 3,
                                          torch.tensor([3]), 3, "non", "csr_base")
    monkeypatch.setattr(module, "_is_accel_tensor", lambda _: True)
    def run(plan, B, **kwargs):
        result_dtype = kwargs.get("out_dtype", plan.data.dtype)
        return torch.ones(1, 7, dtype=result_dtype), {}
    compute = MagicMock(side_effect=run)
    algorithm = replace(module.SPMM_CSR_ALGORITHMS["csr_base"], run=compute)
    monkeypatch.setitem(module.SPMM_CSR_ALGORITHMS, "csr_base", algorithm)
    out = torch.empty(1, 14, dtype=output_dtype)[:, ::2]
    result = module._flagsparse_spmm_csr_run_impl(prepared, rhs, out=out)
    assert result is out and torch.equal(result, torch.ones_like(result))
    call = compute.call_args
    if input_dtype in (torch.float16, torch.bfloat16):
        assert call.args[0].data.dtype == call.args[1].dtype == torch.float32
        assert "out_dtype" not in call.kwargs
    else:
        assert call.args[0].data is data and call.args[1] is rhs
        assert call.kwargs.get("out_dtype", input_dtype) == output_dtype
    assert prepared.data is data and prepared.data.dtype == input_dtype


@pytest.mark.parametrize("input_dtype,output_dtype", [
    (torch.float32, torch.float64), (torch.float32, torch.float32),
    (torch.float64, torch.float64), (torch.float16, torch.float16),
    (torch.bfloat16, torch.bfloat16),
])
def test_base_keeps_input_storage_and_sets_compute_dtype(monkeypatch, input_dtype, output_dtype):
    data, indices, indptr, rhs = tensors()
    data, rhs = data.to(input_dtype), rhs.to(input_dtype)
    out = torch.empty(1, 7, dtype=output_dtype)
    kernel = MagicMock()
    monkeypatch.setattr(module, "_spmm_csr_real_kernel", kernel)
    result = module._triton_spmm_csr_impl(data, indices, indptr, rhs, 1, 7,
                                         8, 4, 4, 1, out=out)
    call = kernel.__getitem__.return_value.call_args
    assert result is out
    expected = tl.float64 if output_dtype == torch.float64 else tl.float32
    assert call.kwargs["ACC_DTYPE"] == expected
    if input_dtype not in (torch.float16, torch.bfloat16):
        assert call.args[0] is data and call.args[3] is rhs
        assert call.args[4] is out


@pytest.mark.parametrize("algorithm", LEGACY)
def test_legacy_routes_allocate_fp64_before_compute(monkeypatch, algorithm):
    data, indices, indptr, rhs = tensors()
    # N=32 would select the native-FP32 batched shortcut without the wide gate.
    rhs = torch.ones(3, 32)
    prepared = module.PreparedCsrSpmmRoute(data, indices, indptr, (1, 3), 1, 3,
                                          torch.tensor([3]), 3, "non", algorithm)
    monkeypatch.setattr(module, "_is_accel_tensor", lambda _: True)
    if algorithm.startswith("csr_base"):
        monkeypatch.setattr(module, "_normalize_spmm_base_device_props", lambda _: {})
        monkeypatch.setattr(module, "_resolve_spmm_base_triton_launch",
                            lambda *a, **k: dict(block_n=8, block_nnz=4, num_warps=4, num_stages=1))
        compute = MagicMock(side_effect=lambda *a, **k: k["out"])
        monkeypatch.setattr(module, "_triton_spmm_csr_impl", compute)
    else:
        family = "alg1" if algorithm == "spmm_csr_alg1" else "alg2"
        plan = SimpleNamespace(process_cpu_ms=0., process_gpu_ms=0.)
        monkeypatch.setattr(module, f"_spmm_csr_{family}_build_process_plan", lambda *a, **k: plan)
        compute = MagicMock(side_effect=lambda *a, **k: k["out"])
        monkeypatch.setattr(module, f"_spmm_csr_{family}_compute", compute)
    result, _ = module.SPMM_CSR_ALGORITHMS[algorithm].run(prepared, rhs, out_dtype=torch.float64)
    assert result.dtype == torch.float64
    assert compute.call_args.kwargs["out"] is result
    assert prepared.data is data and rhs.dtype == torch.float32


@pytest.mark.parametrize("kind", ["batched", "vector"])
def test_alg1_uses_fp64_kernels_with_fp32_pointers(monkeypatch, kind):
    data, indices, indptr, rhs = tensors()
    plan = SimpleNamespace(data=data, kernel_indices=indices, kernel_indptr=indptr)
    kernel = MagicMock()
    name = "batched" if kind == "batched" else "vector"
    monkeypatch.setattr(module, f"_spmm_csr_{name}_rows_f64_kernel", kernel)
    monkeypatch.setattr(module, "_adapt_spmm_opt_tile_for_device", lambda n, k, *a, **kw: (n, k))
    monkeypatch.setattr(module, "_resolve_spmm_opt_launch", lambda *a: dict(num_warps=4, num_stages=1))
    bucket = dict(rows=torch.tensor([0]), kind=kind, block_nnz=4, batch_rows=1)
    out = torch.empty(1, 7, dtype=torch.float64)
    module._spmm_csr_alg1_run_bucket(plan, bucket, rhs, out, 8, {})
    call = kernel.__getitem__.return_value.call_args
    assert call.args[0] is data and call.args[3] is rhs and call.args[4] is out


def test_alg1_split_workspace_is_fp64(monkeypatch):
    data, indices, _, rhs = tensors()
    plan = SimpleNamespace(data=data, kernel_indices=indices, long_part_rows=torch.tensor([0, 0]),
                           long_part_starts=torch.tensor([0, 2]), long_part_ends=torch.tensor([2, 3]),
                           long_row_ids=torch.tensor([0]), long_row_part_ptr=torch.tensor([0, 2]))
    split, reduce = MagicMock(), MagicMock()
    monkeypatch.setattr(module, "_spmm_csr_split_part_f64_kernel", split)
    monkeypatch.setattr(module, "_spmm_csr_split_reduce_f64_kernel", reduce)
    monkeypatch.setattr(module, "_adapt_spmm_opt_tile_for_device", lambda n, k, *a, **kw: (n, k))
    monkeypatch.setattr(module, "_resolve_spmm_opt_launch", lambda *a: dict(num_warps=4, num_stages=1))
    out = torch.empty(1, 7, dtype=torch.float64)
    module._spmm_csr_alg1_run_split_bucket(plan, rhs, out, 8, {})
    args = split.__getitem__.return_value.call_args.args
    assert args[0] is data and args[2] is rhs and args[3].dtype == torch.float64
    assert reduce.__getitem__.return_value.call_args.args[:2] == (args[3], out)


@pytest.mark.parametrize("kind", ["batched2d", "row2d", "segmented"])
@pytest.mark.parametrize("output_dtype,accuracy,high_precision", [
    (torch.float64, False, False), (torch.float64, True, False),
    (torch.float64, True, True), (torch.float32, True, True),
])
def test_alg2_wide_products_and_store(monkeypatch, kind, output_dtype, accuracy, high_precision):
    data, indices, indptr, rhs = tensors()
    plan = SimpleNamespace(data=data, kernel_indices=indices, kernel_indptr=indptr)
    launch = dict(num_warps=4, num_stages=1, batch_rows=1, block_n=8, block_k=4, segments=2)
    monkeypatch.setattr(module, "_resolve_spmm_csr_alg2_launch", lambda *a: dict(launch))
    kernels = tuple(MagicMock() for _ in range(3))
    bucket = dict(rows=torch.tensor([0]), kind=kind)
    out = torch.empty(1, 7, dtype=output_dtype)
    module._spmm_csr_alg2_run_bucket(plan, bucket, rhs, out, {}, kernels,
                                    accuracy=accuracy, high_precision=high_precision)
    kernel = kernels[{"batched2d": 0, "row2d": 1, "segmented": 2}[kind]]
    call = kernel.__getitem__.return_value.call_args
    assert call.args[0] is data and call.args[3] is rhs and call.args[4] is out
    assert call.kwargs["ACC_DTYPE"] == tl.float64
    assert call.kwargs["OUT_DTYPE"] == (tl.float64 if output_dtype == torch.float64 else tl.float32)
    assert call.kwargs["ACCURACY"] is (accuracy and output_dtype != torch.float64)


def test_wide_policy_requires_fp64_and_fp64_atomic():
    with pytest.raises(policy.BackendCapabilityUnavailable, match="fp64"):
        policy.resolve_config("csr_row_tile", "float32", 7, "row", caps(fp64=False),
                              compute_dtype="float64")
    with pytest.raises(policy.BackendCapabilityUnavailable, match="fp64_atomic"):
        policy.resolve_config("csr_nnz_segment_panel_atomic", "float32", 7, "row",
                              caps(fp64_atomic=False), compute_dtype="float64")
    policy.resolve_config("csr_nnz_segment_panel_atomic", "float32", 7, "row", caps(fp64_atomic=False))


@pytest.mark.parametrize("algorithm", ["csr_row_tile", "csr_row_kparallel", "csr_row_panel",
                                         "csr_nnz_segment_panel_atomic"])
def test_extension_launch_uses_fp64_accumulator(monkeypatch, algorithm):
    data, indices, indptr, rhs = tensors()
    prepared = SimpleNamespace(data=data, kernel_indices=indices, kernel_indptr=indptr, n_rows=1)
    name = {"csr_row_tile": "rows_kernel", "csr_row_kparallel": "rows_kernel",
            "csr_row_panel": "row_panel_kernel",
            "csr_nnz_segment_panel_atomic": "nnz_segment_panel_atomic_kernel"}[algorithm]
    kernel = MagicMock()
    monkeypatch.setattr(runtime, name, kernel)
    cfg, meta = policy.resolve_config(algorithm, "float32", 7, "row", caps(), compute_dtype="float64")
    result, meta = runtime.run(prepared, rhs, algorithm=algorithm, config=cfg, config_meta=meta,
                               out_dtype=torch.float64)
    args = kernel.__getitem__.return_value.call_args.args
    assert args[0] is data and args[3] is rhs
    assert args[4] is result and result.dtype == torch.float64
    assert tl.float64 in args[-4:]
    assert meta["compute_dtype"] == "float64"


def test_extension_split_keeps_all_reduction_levels_fp64(monkeypatch):
    data, indices, indptr, rhs = tensors()
    prepared = SimpleNamespace(data=data, kernel_indices=indices, kernel_indptr=indptr, n_rows=1)
    rows, reduce, finish = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(runtime, "rows_kernel", rows)
    monkeypatch.setattr(runtime, "reduce_kernel", reduce)
    monkeypatch.setattr(runtime, "finish_kernel", finish)
    cfg = dict(block_n=4, block_k=2, segment_nnz=1, reduce_block_size=2, workspace_bytes=768)
    stats = dict(segment_batches=0, descriptor_peak_bytes_estimate=0, workspace_peak_bytes=0,
                 reduction_levels=0)
    out = torch.zeros(1, 7, dtype=torch.float64)
    runtime._split(prepared, data, rhs, out, torch.tensor([0]), cfg, runtime.Phases(False),
                    stats, False, tl.float64, dict(num_warps=4, num_stages=1))
    assert stats["reduction_levels"] == 2
    assert rows.__getitem__.return_value.call_args.args[4].dtype == torch.float64
    for call in reduce.__getitem__.return_value.call_args_list:
        assert call.args[0].dtype == call.args[1].dtype == torch.float64
    assert finish.__getitem__.return_value.call_args.args[1] is out


@pytest.mark.parametrize("suffix", ("opt", "opt2"))
def test_alpha_tle_wide_launch(monkeypatch, suffix):
    alpha = importlib.import_module("flagsparse.sparse_operations.alpha_spmm_alg1")
    name = f"alpha_alg1_tle_{suffix}"
    data, indices, indptr, rhs = tensors()
    prepared = module.PreparedCsrSpmmRoute(
        data, indices, indptr, (1, 3), 1, 3, indptr.diff(), 3, "non", name)
    for mod in (alpha, module):
        monkeypatch.setattr(mod, "_is_accel_tensor", lambda x: True)
        monkeypatch.setattr(mod, "_backend_name", lambda: "cuda")
        monkeypatch.setattr(mod, "_is_rocm_runtime", lambda: False)
    monkeypatch.setattr(alpha, "is_alpha_spmm_alg1_tle_available", lambda: True)
    monkeypatch.setattr(alpha, "_normalize_alpha_spmm_alg1_device_props", lambda d: {})
    kernel = MagicMock()
    monkeypatch.setattr(alpha, f"_alpha_spmm_alg1_tle_{suffix}_rowmajor_kernel", kernel)
    assert name in module.list_spmm_csr_algorithms("non", torch.float32, "cuda", out_dtype=torch.float64)
    assert name not in module.list_spmm_csr_algorithms("non", torch.float32, "rocm", out_dtype=torch.float64)
    for dtype, acc in ((torch.float64, tl.float64), (torch.float32, tl.float32)):
        result = module._flagsparse_spmm_csr_run_impl(prepared, rhs, out_dtype=dtype)
        call = kernel.__getitem__.return_value.call_args
        assert call.args[0] is data and call.args[3] is rhs
        assert call.args[4] is result and result.dtype == dtype
        assert call.kwargs["ACC_DTYPE"] == acc
