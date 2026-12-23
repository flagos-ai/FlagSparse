"""CUDA CSR launch ABI and fallback checks using CPU tensors."""
from types import SimpleNamespace
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
from flagsparse.sparse_operations import _spmv_cuda_launch as launch
from tests.ci.test_cuda_multistage import CUDA, _Kernel, _case


def _setup(monkeypatch, alg):
    calls = []
    for name in dir(kernels):
        obj = getattr(kernels, name)
        if (name.endswith("_kernel") or name == "alpha_boundary_fixup") and hasattr(obj, "arg_names"):
            monkeypatch.setattr(kernels, name, _Kernel(name, obj, calls))
    p = _case(alg, torch.float32, 4096)
    p.backend_caps = CUDA
    p.transpose, p.op, p.non_gather_plan = False, 0, None
    p.n_cols, p.max_row_nnz = 4096, 4096
    p.raw_function = SimpleNamespace(_flagsparse_raw_family="0.7")
    p.thread_layout, p.compiler_environment = None, {}
    p._cuda_launch = launch.CudaLaunch("v2", alg)
    return calls, p


@pytest.mark.parametrize("alg", sorted(launch._SINGLE))
def test_exact_replay_and_invalidation(monkeypatch, alg):
    calls, p = _setup(monkeypatch, alg)
    x, y = torch.ones(p.n_cols), torch.empty(2, dtype=torch.float64)
    cache = p._cuda_launch

    def submit(x, y):
        key = tuple(launch._key(v, False) for v in (p.data, p.kernel_indices, p.kernel_indptr, x, y))
        assert cache._prebound(p, x, y, kernels, key) is y

    submit(x, y)
    submit(x, y)
    assert cache.prebound_hits == cache.misses == 1 and not cache.fallbacks, cache.reason
    assert len(calls) == 2 and calls[0] == calls[1]
    other = torch.empty_like(y)
    submit(x, other)
    submit(x, y)
    assert cache.prebound_hits == cache.misses == 2
    assert calls[2][2][4] is other and calls[3][2][4] is y
    p.compiler_environment["revision"] = 2
    submit(x, y)
    assert cache.misses == 3
    kernel = cache.bindings[0][4][0]
    kernel.pre_run_hooks = [object()]
    submit(x, y)
    assert cache.fallbacks == 1 and len(calls) == 6
    refs = [weakref.ref(t) for t in (x, y, other)]
    calls.clear()
    del x, y, other
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("alg", sorted((launch._ALPHA | launch._PORTFOLIO | launch._ABC |
    set(launch.policy.NONRAW_ALGORITHMS) | {"csr_nnz_local_reduce_atomic", "csr_merge_event_atomic"}) - launch._SINGLE))
def test_stages_reuse_live_args(monkeypatch, alg):
    calls, p = _setup(monkeypatch, alg)
    cache = p._cuda_launch
    for j in range(2):
        x, y = torch.ones(p.n_cols), torch.empty(2, dtype=torch.float64)
        assert cache._call(p, x, y, kernels) is y
        assert calls and calls[0][2][3] is x and calls[0][2][4] is y
        assert cache.stage_hits == j * len(calls) and not cache.fallbacks
        calls.clear()


def test_merge_header_inferred_only_for_first_batch(monkeypatch):
    calls, p = _setup(monkeypatch, "csr_alpha_merge_boundary_raw")
    p.config["workspace_limit_bytes"] = 16
    x, y = torch.ones(p.n_cols), torch.empty(2, dtype=torch.float64)
    p._cuda_launch._call(p, x, y, kernels)
    main = [c for c in calls if c[0] == "portfolio_raw_kernel"]
    assert len(main) > 1 and main[0][3]["REUSE"] == 1
    for j, (_, grid, args, kwargs) in enumerate(main):
        assert grid == (1,)
        assert args[5].numel() == 16 + 2 * 16
        if j:
            assert kwargs["REUSE"] == 0
            assert args[5][:16].view(torch.int64).tolist() == [j * 32 * p.config["num_warps"], 2]


@pytest.mark.parametrize("alg", sorted(launch._LEGACY))
@pytest.mark.parametrize("dtype,output", [(torch.float32, torch.float64), (torch.float16, torch.float16)])
def test_legacy_live_workspaces(monkeypatch, alg, dtype, output):
    import importlib
    csr = importlib.import_module("flagsparse.sparse_operations.spmv_csr")
    calls, p = _setup(monkeypatch, "csr_row_scalar_strip")
    p.alg, p._cuda_launch = alg, launch.CudaLaunch("v2", alg)
    p.data = p.data.to(dtype)
    p._baseline_compute_dtype, p._baseline_data = torch.float32, None
    p.block_nnz, p.max_segments = 256, 16
    for name in dir(csr):
        obj = getattr(csr, name)
        if name.startswith("_spmv_csr_") and hasattr(obj, "arg_names"):
            monkeypatch.setattr(csr, name, _Kernel(name, obj, calls))

    def buckets(prepared):
        return [dict(rows=torch.tensor([k], dtype=torch.int32), block_size=256, max_segs=16,
                     num_warps=4, num_stages=1, batch_rows=batch) for k, batch in enumerate([1, 2])]

    monkeypatch.setattr(csr, "_build_spmv_opt_runtime_buckets", buckets)
    for j in range(2):
        x, y = torch.ones(p.n_cols, dtype=dtype), torch.empty(2, dtype=output)
        assert p._cuda_launch._call(p, x, y, kernels) is y
        assert len(calls) == (2 if alg == "legacy_bucket_vector" else 1)
        assert p._cuda_launch.stage_hits == j * len(calls)
        assert p._cuda_launch.fallbacks == 0
        calls.clear()


def test_unsupported_abi_does_not_resubmit(monkeypatch):
    calls, p = _setup(monkeypatch, "csr_row_static_tile")
    kernels.row_static_tile_kernel.arg_names = ()
    assert p._cuda_launch._call(p, torch.ones(4096), torch.empty(2), kernels) is not None
    assert len(calls) == 1 and p._cuda_launch.fallbacks == 1 and not p._cuda_launch.entries


def test_cuda_only_modes_and_fallbacks(monkeypatch):
    _, p = _setup(monkeypatch, "csr_row_scalar_bound")
    monkeypatch.setattr(launch.triton, "__version__", "3.6.0")
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    for mode in ("v1", "v2"):
        assert launch.set_launch_mode(p, mode)._cuda_launch.mode == mode
    launch.set_launch_mode(p, "jit")
    assert p._cuda_launch is None
    p.kernel_indices = p.kernel_indices.long()
    launch.set_launch_mode(p, "v2")
    assert p._cuda_launch is None and "int32" in launch.launch_stats(p)["cuda_launch_reason"]
    p.backend_caps = SimpleNamespace(backend="rocm")
    with pytest.raises(ValueError, match="CUDA plan"):
        launch.set_launch_mode(p, "v2")
