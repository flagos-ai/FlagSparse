# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in CUDA CSR Non launch reuse for FlagTree/Triton 3.6.

V1 binds a compiled grid per launch site. V2 also binds a validated single
kernel's ABI to a plan, or skips per-call metadata for multi-stage routes.
No cached input/output tensor, temporary workspace or stream.
"""
from copy import copy, deepcopy
import os

import torch
import triton

from . import _spmv_csr_config as policy

_PLAIN = frozenset((*policy.SHORT_ROW_ALGORITHMS, "row_vector", "row_tile", "row_subgroup_stream",
                    "csr_subgroup_pair_mixed", "csr_row_refill_reduce", "csr_rowgroup_stream_reduce"))
_ABC = frozenset(policy.ABC_ALGORITHMS)
_PORTFOLIO = frozenset(policy.PORTFOLIO_ALGORITHMS)
_ALPHA = frozenset(a for a in policy.ALPHA_ALGORITHMS if policy.ALPHA_MODES.get(a) != 26)
_MULTI = {
    "row_split_reduce": "run_cuda_split",
    "row_adaptive_split": "run_cuda_split",
    "csr_nnz_local_reduce_atomic": "run_nnz_local_reduce",
    **{a: "run_nonraw_spmv" for a in policy.NONRAW_ALGORITHMS},
    **{a: "run_window_or_merge" for a in policy.EXPERIMENT_ALGORITHMS},
    "csr_short_rowqueue_vector": "run_short_rowqueue",
    "csr_short_rowqueue_strided_vector": "run_short_rowqueue_strided",
    "csr_longrow_cooperative_reduce": "run_longrow_cooperative",
    "csr_longrow_grid_atomic": "run_longrow_grid",
    "csr_longrow_queue_atomic": "run_longrow_queue",
    **{a: "run_" + a[4:-7] for a in policy.THREE_TIER_ALGORITHMS},
}
_SINGLE = _PLAIN | (_ABC - set(policy.ABC_ATOMIC_ALGORITHMS)) | {
                            "csr_window_grouped_reduce", "csr_storage_layout_reduce", "csr_warp_private_reduce",
                            "csr_alpha_scalar_raw", "csr_alpha_vector_raw",
                            "csr_alpha_partition_raw", "csr_alpha_line_raw"}
_LEGACY = frozenset(policy.LEGACY_ALGORITHMS)
_SUPPORTED = _SINGLE | _ALPHA | _PORTFOLIO | _ABC | _MULTI.keys() | _LEGACY | {"csr_nnz_tile_reduce"}
_REAL = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def supports_algorithm(alg):
    return alg in _SUPPORTED


def set_launch_mode(plan, mode):
    """Select at preparation time. Use separate plan copies for A/B measurements."""
    if mode not in ("jit", "v1", "v2"):
        raise ValueError("FLAGSPARSE_CUDA_CSR_LAUNCH must be jit, v1 or v2")
    if plan.backend_caps.backend != "cuda":
        raise ValueError("CUDA launch reuse requires a CUDA plan")
    plan._cuda_launch = None
    reason = ""
    if mode != "jit":
        if not triton.__version__.startswith("3.6.") or os.getenv("TRITON_INTERPRET") == "1":
            reason = "requires Triton 3.6 JIT"
        elif plan.transpose or plan.non_gather_plan is not None or not supports_algorithm(plan.alg):
            reason = "unbound route"
        elif plan.data.dtype not in _REAL or plan.kernel_indices.dtype != torch.int32 or plan.kernel_indptr.dtype != torch.int32:
            reason = "requires real values and int32 CSR"
        else:
            plan._cuda_launch = CudaLaunch(mode, plan.alg)
    plan._cuda_launch_status = mode, reason
    return plan


def launch_stats(plan):
    cache = getattr(plan, "_cuda_launch", None)
    mode, reason = getattr(plan, "_cuda_launch_status", ("jit", ""))
    return dict(cuda_launch_mode=mode, cuda_launch_hits=cache.hits if cache else 0,
                cuda_launch_misses=cache.misses if cache else 0,
                cuda_prebound_hits=cache.prebound_hits if cache else 0,
                cuda_stage_hits=cache.stage_hits if cache else 0,
                cuda_launch_fallbacks=cache.fallbacks if cache else 0,
                cuda_launch_reason=cache.reason if cache else reason)


def _key(a, stage):
    if type(a) is torch.Tensor:
        # CUDA specializes on pointer divisibility. Stage scratch can move on
        # each invocation. Keep its alignment and extent, always pass live args.
        ptr = a.data_ptr()
        return (ptr % 16 if stage else ptr, a.dtype, a.device, a.untyped_storage().nbytes())
    if a is None or type(a) in (int, bool, float):
        return type(a), a
    return None


class CudaLaunch:
    def __init__(self, mode, alg):
        self.mode = mode
        self.alg = alg
        self.entries = {}
        self.bindings = ()
        self.hits = self.misses = self.prebound_hits = self.stage_hits = self.fallbacks = 0
        self.reason = ""

    def fallback(self, reason):
        self.fallbacks += 1
        self.reason = reason

    def bind(self, kernel, grid):
        return self.bind_stage(None, kernel, grid)

    def bind_stage(self, stage, kernel, grid):
        """Each stage owns its specialization, even when two stages share a kernel."""
        def submit(*args, **kw):
            if getattr(kernel, "pre_run_hooks", None):
                self.fallback("JIT pre_run_hooks")
                return kernel[grid](*args, **kw)
            sig = tuple(_key(v, stage is not None) for v in args)
            if None in sig or any(torch.is_tensor(v) for v in kw.values()):
                self.fallback("unsupported launch arguments")
                return kernel[grid](*args, **kw)
            prev = self.entries.get(stage)
            if prev is not None:
                jit, shape, old, opts, runner, tail, compiled = prev
                if (jit is kernel and shape == grid and old == sig and
                        opts.get("LAYOUT") is kw.get("LAYOUT") and
                        opts.get("FUNCTION") is kw.get("FUNCTION") and opts == kw):
                    runner(*args, *tail)
                    self.hits += 1
                    if stage is not None:
                        self.stage_hits += 1
                    return compiled
            self.misses += 1
            compiled = kernel[grid](*args, **kw)
            # Never launch again on failure: the cold kernel already ran.
            names = getattr(kernel, "arg_names", ())
            declared = getattr(getattr(compiled, "src", None), "signature", {})
            if (not names or not declared or tuple(names) != tuple(declared)
                    or not hasattr(compiled, "__getitem__") or len(args) > len(names)
                    or any(n not in kw for n in names[len(args):])):
                self.fallback("unsupported compiled launch ABI")
                self.entries.pop(stage, None)
                return compiled
            tail = tuple(kw[n] for n in names[len(args):])
            runner = compiled[grid + (1,) * (3 - len(grid))]
            self.entries[stage] = kernel, grid, sig, kw, runner, tail, compiled
            return compiled

        return submit

    def _call(self, plan, x, out, kernels):
        if self.alg in _PLAIN:
            return kernels.compute(plan, x, out, self.alg, plan.config)
        if self.alg in _LEGACY:
            from .spmv_csr import (_build_spmv_opt_runtime_buckets, _triton_spmv_csr_impl_opt_prepared,
                                   _triton_spmv_csr_impl_prepared)
            if self.alg == "legacy_bucket_vector":
                buckets = _build_spmv_opt_runtime_buckets(plan)
                return _triton_spmv_csr_impl_opt_prepared(plan, x, opt_buckets=buckets, out=out)
            return _triton_spmv_csr_impl_prepared(plan, x, out=out)
        if self.alg == "csr_nnz_tile_reduce":
            from ._spmv_csr_nnz import run_cuda_tile
            fn = run_cuda_tile
        elif self.alg in _ABC:
            fn = kernels.run_abc
        elif self.alg in _PORTFOLIO:
            fn = kernels.run_portfolio
        elif self.alg in _ALPHA:
            fn = kernels.run_alpha_spmv
        else:
            fn = getattr(kernels, _MULTI[self.alg])
        return fn(plan, x, out, False, _untimed, cuda_output_only=True)

    def _prebound(self, plan, x, out, kernels, key):
        data, col, ptr = plan.data, plan.kernel_indices, plan.kernel_indptr
        for prior, cfg, env, raw, entry, extra, suffix in self.bindings:
            kernel, _, _, options, runner, _, _ = entry
            if (prior != key or raw is not plan.raw_function or cfg != plan.config
                    or env != plan.compiler_environment or getattr(kernel, "pre_run_hooks", None)
                    or ("LAYOUT" in options and options["LAYOUT"] is not plan.thread_layout)):
                continue
            if extra == "indptr":
                runner(data, col, ptr, x, out, ptr, *suffix)
            elif extra == "output":
                runner(data, col, ptr, x, out, out, *suffix)
            else:
                runner(data, col, ptr, x, out, *suffix)
            self.hits += 1
            self.prebound_hits += 1
            return out

        # Capture the real cold launch in an invocation-local collector. In
        # particular, concurrent calls must not borrow another call's arguments.
        probe = copy(plan)
        collector = probe._cuda_launch = CudaLaunch("v1", self.alg)
        result = self._call(probe, x, out, kernels)
        self.misses += collector.misses
        entry = collector.entries.get(None)
        if entry is None or collector.misses != 1 or collector.hits or result is not out:
            self.fallback(collector.reason or "expected one fixed-output kernel")
            return result
        kernel, _, sig, _, _, tail, _ = entry
        if sig[:5] != key[-5:]:
            self.fallback("unrecognized tensor prefix")
            return result
        rest, extra = sig[5:], None
        if self.alg in ("row_tile", "row_vector"):
            extra = "indptr"
        elif self.alg in _ALPHA or self.alg == "csr_warp_private_reduce":
            extra = "output"
        if extra:
            if not rest or rest[0] != sig[2 if extra == "indptr" else 4]:
                self.fallback("unrecognized auxiliary pointer")
                return result
            rest = rest[1:]
        if not rest or any(len(s) != 2 or s[0] is not int for s in rest):
            self.fallback("unrecognized scalar suffix")
            return result
        suffix = tuple(s[1] for s in rest) + tail
        binding = (key, deepcopy(plan.config), deepcopy(plan.compiler_environment), plan.raw_function,
                   entry, extra, suffix)
        self.bindings = (binding,) + self.bindings[:1]
        return result

    def run(self, plan, x, out, kernels):
        """Return None before submission for inputs requiring generic validation."""
        a, i, p = plan.data, plan.kernel_indices, plan.kernel_indptr
        if (type(x) is not torch.Tensor or type(out) is not torch.Tensor or type(a) is not torch.Tensor
                or type(i) is not torch.Tensor or type(p) is not torch.Tensor
                or not plan.n_rows or plan.transpose or self.alg != plan.alg
                or plan.non_gather_plan is not None or plan.backend_caps.backend != "cuda"
                or a.device.type != "cuda" or torch.cuda.current_device() != a.device.index
                or x.device != a.device or out.device != a.device or i.device != a.device or p.device != a.device
                or i.dtype != torch.int32 or p.dtype != torch.int32 or a.dtype not in _REAL
                or (self.alg == "legacy_segbin" and out.dtype == torch.float64 and not plan.backend_caps.fp64_atomic)
                or x.dtype != a.dtype or x.ndim != 1 or out.ndim != 1
                or x.numel() != plan.n_cols or out.numel() != plan.n_rows
                or not (out.dtype == a.dtype or (a.dtype in (torch.float16, torch.bfloat16) and out.dtype == torch.float32)
                        or (a.dtype == torch.float32 and out.dtype == torch.float64 and plan.backend_caps.fp64))
                or x.is_neg() or a.is_neg() or out.is_neg() or out.is_conj()
                or not x.is_contiguous() or not out.is_contiguous() or out.stride(0) <= 0
                or kernels._portfolio_counter_hook is not None or kernels._portfolio_stage_hook is not None
                or kernels._portfolio_compiled_hook is not None):
            self.fallback("generic validation or diagnostics required")
            return None
        overlaps = torch._C._overlaps
        if overlaps(out, x) or any(torch.is_tensor(t) and overlaps(out, t) for t in plan.original_inputs):
            raise ValueError("out must not overlap original input storage")
        # Reuse these handles for the launch key. Compare storage bases for
        # aliases and actual pointers for alignment and offset views.
        sa, si, sp = a.untyped_storage(), i.untyped_storage(), p.untyped_storage()
        sx, sy = x.untyped_storage(), out.untyped_storage()
        dst = sy.data_ptr()
        if ((dst == sa.data_ptr() and a.numel()) or (dst == si.data_ptr() and i.numel())
                or (dst == sp.data_ptr() and p.numel()) or (dst == sx.data_ptr() and x.numel())):
            raise ValueError("out must not overlap input storage")
        if self.alg not in _SINGLE:
            return self._call(plan, x, out, kernels)
        key = (plan.backend_caps, plan.n_rows, plan.n_cols, plan.max_row_nnz, a.numel(),
               x.stride(0), out.stride(0), (a.data_ptr(), a.dtype, a.device, sa.nbytes()),
               (i.data_ptr(), i.dtype, i.device, si.nbytes()), (p.data_ptr(), p.dtype, p.device, sp.nbytes()),
               (x.data_ptr(), x.dtype, x.device, sx.nbytes()), (out.data_ptr(), out.dtype, out.device, sy.nbytes()))
        return self._prebound(plan, x, out, kernels, key)


def _untimed(fn, timing):
    return fn(), None
