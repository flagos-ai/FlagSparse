"""CPU launch-contract tests for CUDA's invocation-local CSR work queues."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from flagsparse.sparse_operations import _spmv_csr_config as policy
from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
from flagsparse.sparse_operations._spmv_cuda_launch import CudaLaunch


CUDA = policy.BackendCaps("cuda", "80", "cuda", 32, 1024, True, True, True,
                          scan=True, fp32_atomic=True, fp64_atomic=True, int32_atomic=True)
TWO = ("producer", "consumer")
THREE = (*TWO, "finish")
FOUR = ("producer", "medium_consumer", "long_consumer", "finish")
ROUTES = [
    ("csr_short_rowqueue_vector", kernels.run_short_rowqueue, TWO),
    ("csr_short_rowqueue_strided_vector", kernels.run_short_rowqueue_strided, TWO),
    ("csr_three_tier_fused_static_reduce", kernels.run_three_tier_fused_static, THREE),
    ("csr_three_tier_queue_reduce", kernels.run_three_tier_queue, FOUR),
    ("csr_three_tier_bounded_reduce", kernels.run_three_tier_bounded, FOUR),
    ("csr_three_tier_ticket_reduce", kernels.run_three_tier_ticket, FOUR),
    ("csr_longrow_cooperative_reduce", kernels.run_longrow_cooperative, THREE),
    ("csr_longrow_queue_atomic", kernels.run_longrow_queue, THREE),
    ("csr_longrow_grid_atomic", kernels.run_longrow_grid, THREE),
]


def _phase(fn, timing):
    return fn(), 1.0 if timing else None


def _case(alg, dtype, nnz):
    config, _ = policy.resolve_config(alg, CUDA)
    return SimpleNamespace(alg=alg, config=config, n_rows=2, data=torch.ones(nnz, dtype=dtype),
                           kernel_indices=torch.zeros(nnz, dtype=torch.int32),
                           kernel_indptr=torch.tensor([0, nnz, nnz], dtype=torch.int32))


class _Kernel:
    def __init__(self, name, original, calls):
        self.name = name
        self.arg_names = original.arg_names
        self.calls = calls

    def record(self, grid, args, kwargs):
        if self.name == "classify_kernel":
            # The split host code consumes these counts to build a fresh plan.
            ptr, short, mid, counts, _ = args
            lens = ptr[1:] - ptr[:-1]
            short.copy_(lens <= kwargs["S"])
            mid.copy_((lens > kwargs["S"]) & (lens <= kwargs["L"]))
            counts.copy_((lens + kwargs["T"] - 1) // kwargs["T"])
            if kwargs["ADAPTIVE"]:
                counts[lens <= kwargs["L"]] = 0
        self.calls.append((self.name, grid, args, kwargs))

    def __getitem__(self, grid):
        def record(*args, **kwargs):
            self.record(grid, args, kwargs)
            return _Compiled(self, grid, len(args), kwargs)
        return record


class _Compiled:
    """Exercise the real CUDA stage cache with Triton's declared argument order."""

    def __init__(self, kernel, grid, n, opts):
        self.kernel, self.grid, self.n, self.opts = kernel, grid, n, opts
        self.src = SimpleNamespace(signature=dict.fromkeys(kernel.arg_names))

    def __getitem__(self, grid):
        assert grid == self.grid + (1,) * (3 - len(self.grid))

        def submit(*args):
            assert args[self.n:] == tuple(self.opts[k] for k in self.kernel.arg_names[self.n:])
            self.kernel.record(self.grid, args[:self.n], self.opts)
        return submit


def _record_launches(monkeypatch):
    calls = []
    for name in dir(kernels):
        original = getattr(kernels, name)
        if name.endswith("_kernel") and hasattr(original, "arg_names"):
            monkeypatch.setattr(kernels, name, _Kernel(name, original, calls))
    return calls


@pytest.mark.parametrize("alg,run,stages", ROUTES)
@pytest.mark.parametrize("dtype,output", [(torch.float32, torch.float64), (torch.float16, torch.float32)])
def test_stage_order_live_workspace_and_diagnostics(monkeypatch, alg, run, stages, dtype, output):
    # Record each launch without executing a GPU kernel. The cached route must
    # deliver the same grids, arguments and options as its unbound counterpart.
    calls = _record_launches(monkeypatch)
    p = _case(alg, dtype, nnz=4096)
    x = torch.ones(4, dtype=dtype)[::2]
    y = torch.empty(6, dtype=output)[::3]
    result, meta = run(p, x, y, False, _phase)
    assert result is y and meta["queue_count_readback"] is False
    expected = calls.copy()
    calls.clear()
    assert len(expected) == len(stages)
    cache = p._cuda_launch = CudaLaunch("v2", alg)
    workspaces = []
    for invocation in range(2):
        x = torch.arange(4, dtype=dtype)[::2]
        y = torch.empty(6, dtype=output)[::3]
        assert cache._call(p, x, y, kernels) is y
        assert tuple(cache.entries) == stages
        assert cache.misses == len(stages) and cache.fallbacks == 0
        assert cache.stage_hits == invocation * len(stages)
        assert len(calls) == len(expected)
        for (name, grid, args, opts), (orig, shape, old, defaults) in zip(calls, expected):
            assert name == orig and grid == shape and opts == defaults and len(args) == len(old)
            for arg, ref in zip(args, old):
                if torch.is_tensor(ref):
                    assert (arg.dtype, arg.shape, arg.stride()) == (ref.dtype, ref.shape, ref.stride())
                else:
                    assert arg == ref
        # Queued IDs, partials and counters must never be reused across calls.
        producer = calls[0][2]
        assert producer[3] is x and producer[4] is y
        assert producer[5].count_nonzero() == 0
        scratch = [a for a in producer[5:] if torch.is_tensor(a)]
        producer[5].fill_(17)
        assert any(a is x for a in calls[1][2])
        assert any(a is y for a in calls[-1][2])
        if stages != TWO:
            # Three-tier finish uses a view of the long queue's count.
            count, rows, partial = calls[-1][2][:3]
            assert count.untyped_storage().data_ptr() == producer[5].untyped_storage().data_ptr()
            assert count.storage_offset() == int(alg in policy.THREE_TIER_ALGORITHMS)
            assert any(a is rows for a in scratch)
            assert any(a is partial for a in calls[-2][2])
            scratch.append(partial)
        workspaces.append(scratch)
        calls.clear()
    assert {a.data_ptr() for a in workspaces[0]}.isdisjoint(a.data_ptr() for a in workspaces[1])

    result, meta = run(p, x, y, True, _phase)
    assert result is y and meta["compute_ms"] == float(len(stages))
    assert cache.misses == cache.stage_hits == len(stages) and len(calls) == len(stages)

    # Changing RHS alignment invalidates only stages that actually read x.
    calls.clear()
    x = torch.ones(4, dtype=dtype)[1::2]
    assert cache._call(p, x, y, kernels) is y
    assert len(calls) == len(stages)
    misses = 2 * len(stages) - int("finish" in stages)
    assert cache.misses == misses and cache.stage_hits == len(stages) + int("finish" in stages)

    # No queue capacity: never bind a stale consumer or finish launcher.
    p.data = torch.empty(0, dtype=dtype)
    p.kernel_indices = torch.empty(0, dtype=torch.int32)
    p.kernel_indptr.zero_()
    calls.clear()
    assert cache._call(p, x, y, kernels) is y
    assert len(calls) == 1 and calls[0][0] == expected[0][0]
    assert cache.misses == misses + 1


@pytest.mark.parametrize("alg", ["row_split_reduce", "row_adaptive_split"])
def test_split_rebuilds_plan_and_binds_each_level(monkeypatch, alg):
    calls = _record_launches(monkeypatch)
    adaptive = alg == "row_adaptive_split"
    config, _ = policy.resolve_config(alg, CUDA)
    cfg = config["row_split_reduce"]
    mid = config["short_row_threshold"] + 1
    long = cfg["segment_nnz"] * cfg["reduce_block_size"] + 1
    p = _case(alg, torch.float32, 1 + mid + long)
    p.backend_caps = CUDA
    p.n_rows = 3
    p.kernel_indptr = torch.tensor([0, 1, mid + 1, p.data.numel()], dtype=torch.int32)
    x = torch.ones(2)
    y = torch.empty(3, dtype=torch.float64)
    plan = kernels.build_plan(p, p.config, adaptive)
    kernels.compute(p, x, y, alg, p.config, plan)
    expected = [(name, grid, kw) for name, grid, _, kw in calls]
    cache = p._cuda_launch = CudaLaunch("v2", alg)
    for i in range(2):
        calls.clear()
        assert cache._call(p, x, y, kernels) is y
        assert [(name, grid, kw) for name, grid, _, kw in calls] == expected
        assert cache.misses == len(calls) and cache.stage_hits == i * len(calls)
        assert ("reduce", 0) in cache.entries and ("reduce", 1) in cache.entries
        counts = calls[0][2][3]
        assert counts is calls[-1][2][2] and counts is not plan["counts"]
        plan["counts"] = counts
    # A changed matrix can require no segments even with the same row count.
    p.kernel_indptr.zero_()
    p.data = p.data[:0]
    p.kernel_indices = p.kernel_indices[:0]
    calls.clear()
    assert cache._call(p, x, y, kernels) is y
    assert calls[-1][3]["HAS_PARTIAL"] is False
    assert not any(name in ("descriptors_kernel", "segment_kernel", "reduce_level_kernel")
                   for name, *_ in calls)
