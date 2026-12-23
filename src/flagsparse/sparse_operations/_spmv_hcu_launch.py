# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, prepared HCU CSR launch reuse for the FlagTree 3.6 ABI."""

import os
from copy import copy, deepcopy


class HcuLaunch:
    """One specialization per plan. Never retain tensor arguments or a stream.

    A miss executes the regular JIT launcher exactly once. A hit calls the
    compiled kernel's public grid interface with the current arguments, in
    declaration order (including constexprs, as in JITFunction.run). Do not
    retry a failed launch: the kernel may already have been submitted.
    """

    def __init__(self):
        self.entry = None
        self.hits = self.misses = 0
        self.ineligible = ""

    def bind(self, kernel, grid):
        def submit(*args, **kw):
            # The supported kernels have a positional runtime prefix, followed
            # only by named constexprs. Include alignment, storage extent (HCU
            # buffer ops), dtype and device. No assumptions about recycled
            # addresses, offset views, or a ping-pong PageRank RHS.
            if getattr(kernel, "pre_run_hooks", None):
                self.ineligible = "JIT pre_run_hooks"
                return kernel[grid](*args, **kw)
            signature = tuple(
                (a.data_ptr(), a.dtype, a.device, a.untyped_storage().nbytes())
                if hasattr(a, "data_ptr") else (type(a), a)
                for a in args
            )
            entry = self.entry
            if entry is not None:
                jit, shape, previous, options, runner, tail, compiled = entry
                if jit is kernel and shape == grid and previous == signature and options == kw:
                    runner(*args, *tail)
                    self.hits += 1
                    return compiled

            self.misses += 1
            compiled = kernel[grid](*args, **kw)
            names = getattr(kernel, "arg_names", ())
            declared = getattr(getattr(compiled, "src", None), "signature", {})
            if (not names or not declared or tuple(declared) != tuple(names)
                    or not hasattr(compiled, "__getitem__")
                    or any(name not in kw for name in names[len(args):])):
                self.ineligible = f"unsupported launch ABI: {type(compiled)}, args={names}, signature={declared}"
                return compiled
            tail = tuple(kw[name] for name in names[len(args):])
            runner = compiled[grid + (1,) * (3 - len(grid))]
            # Atomic publication also keeps concurrent readers on their own
            # snapshot. The runner asks the active driver for the current stream.
            self.entry = kernel, grid, signature, kw, runner, tail, compiled
            return compiled

        return submit


def _storage_key(t):
    return t.data_ptr(), t.dtype, t.device, t.untyped_storage().nbytes()


class PreboundLaunch(HcuLaunch):
    """Two validated signatures for repeated RHS/output pairs, including ping-pong.

    Only the five-tensor prefix and known ABI suffixes below are supported.
    Never store an input, output, auxiliary allocation or stream in a binding.
    """

    def __init__(self):
        super().__init__()
        self.bindings = ()
        self.prebound_hits = 0
        self.merge_main = HcuLaunch()
        self.merge_fixup = HcuLaunch()

    def run(self, plan, x, out, kernels, cold, *, keys=None):
        # Caller has already checked shape/dtype, aliases, device and op.
        # The original kernel may resolve a negative view into a temporary.
        a, col, ptr = plan.data, plan.kernel_indices, plan.kernel_indptr
        if (a.is_complex() or a.is_neg() or x.is_neg() or not plan.n_rows
                or type(a) is not type(x) or type(col) is not type(x) or type(ptr) is not type(x)):
            return cold(plan, x, out)
        raw = plan.raw_function
        if keys is None:
            keys = (_storage_key(a), _storage_key(col), _storage_key(ptr),
                    _storage_key(x), _storage_key(out))
        key = (plan.alg, plan.n_rows, plan.n_cols, plan.max_row_nnz, a.numel(),
               plan.backend_caps, x.stride(0), out.stride(0), *keys)
        for previous, cfg, env, fn, entry, suffix, extra in self.bindings:
            kernel, _, _, options, runner, _, compiled = entry
            if (key != previous or raw is not fn or cfg != plan.config
                    or env != plan.compiler_environment or getattr(kernel, "pre_run_hooks", None)
                    or ("LAYOUT" in options and options["LAYOUT"] is not plan.thread_layout)):
                continue
            # Use live tensor arguments even for recycled addresses. The
            # compiled runner obtains the current stream on every invocation.
            if extra == "output":
                runner(a, col, ptr, x, out, out, *suffix)
                if getattr(kernels, "_portfolio_compiled_hook", None) is not None:
                    kernels._portfolio_compiled(compiled, plan.alg + f":mode{options['MODE']}")
            elif extra == "indptr":
                runner(a, col, ptr, x, out, ptr, *suffix)
            else:
                runner(a, col, ptr, x, out, *suffix)
            self.hits += 1
            self.prebound_hits += 1
            return out

        # Capture the actual first submission, never probe by launching twice.
        # A private collector prevents concurrent misses from mixing entries.
        probe = copy(plan)
        collector = probe._hcu_launch = HcuLaunch()
        result = cold(probe, x, out)
        self.misses += collector.misses
        self.ineligible = collector.ineligible
        entry = collector.entry
        if entry is None or collector.misses != 1 or collector.hits or result is not out:
            return result
        kernel, _, signature, options, runner, tail, _ = entry
        if len(signature) <= 5 or signature[:5] != key[-5:]:
            return result
        extra = None
        scalars = signature[5:]
        if kernel is kernels.portfolio_raw_kernel:
            if (options.get("MODE") not in (16, 17, 18, 22)
                    or options.get("FUNCTION") is not raw or scalars[0] != signature[4]):
                return result
            extra, scalars = "output", scalars[1:]
        elif kernel is kernels.row_vector_kernel or kernel is kernels.row_tile_real_kernel:
            if options["INDEXED"] or scalars[0] != signature[2]:
                return result
            extra, scalars = "indptr", scalars[1:]
        elif kernel not in (kernels.hcu_rows_kernel, kernels.row_subgroup_stream_kernel,
                            kernels.abc_hcu_rowwindow_single_kernel,
                            getattr(kernels, "hcu_row_register_kernel", None)):
            return result
        if not all(len(s) == 2 and s[0] is int for s in scalars):
            return result
        suffix = tuple(s[1] for s in scalars) + tail
        record = (key, deepcopy(plan.config), deepcopy(plan.compiler_environment),
                  raw, entry, suffix, extra)
        self.entry = entry
        self.bindings = (record,) + self.bindings[:1]
        return result


class PrefixLaunch(HcuLaunch):
    """Merge, fixup and segbin have a fixed tensor prefix and integer arguments."""

    def __init__(self, tensors):
        super().__init__()
        self.tensors = tensors

    def bind(self, kernel, grid):
        entry = self.entry
        if entry is None or entry[0] is not kernel or entry[1] != grid:
            return super().bind(kernel, grid)
        _, _, signature, options, runner, tail, compiled = entry
        count = self.tensors

        def submit(*args, **kw):
            # Compare directly instead of allocating nested signature tuples on
            # each hit. Temporary scratch is always supplied by the caller.
            if (len(args) == len(signature) and options == kw
                    and not getattr(kernel, "pre_run_hooks", None)):
                for j, arg in enumerate(args):
                    old = signature[j]
                    if j < count:
                        if (arg.data_ptr() != old[0] or arg.dtype != old[1] or arg.device != old[2]
                                or arg.untyped_storage().nbytes() != old[3]):
                            break
                    elif type(arg) is not old[0] or arg != old[1]:
                        break
                else:
                    runner(*args, *tail)
                    self.hits += 1
                    return compiled
            return HcuLaunch.bind(self, kernel, grid)(*args, **kw)

        return submit


class CheckedLaunch(PreboundLaunch):
    """V3. Reuse storage lookups within one invocation only."""

    def __init__(self):
        super().__init__()
        self.segbin = PrefixLaunch(5)
        self.merge_main = PrefixLaunch(6)
        self.merge_fixup = PrefixLaunch(3)
        self.fused_checks = 0

    def checked_run(self, plan, x, out, kernels, cold):
        # Caller checked original views using _overlaps. Storage base addresses
        # catch independent wrappers; data_ptr also distinguishes offset views.
        a, i, p = plan.data, plan.kernel_indices, plan.kernel_indptr
        sa, si, sp = a.untyped_storage(), i.untyped_storage(), p.untyped_storage()
        sx, sy = x.untyped_storage(), out.untyped_storage()
        dst = sy.data_ptr()
        if ((dst == sa.data_ptr() and a.numel()) or (dst == si.data_ptr() and i.numel())
                or (dst == sp.data_ptr() and p.numel()) or (dst == sx.data_ptr() and x.numel())):
            raise ValueError("out must not overlap input storage")
        keys = ((a.data_ptr(), a.dtype, a.device, sa.nbytes()),
                (i.data_ptr(), i.dtype, i.device, si.nbytes()),
                (p.data_ptr(), p.dtype, p.device, sp.nbytes()),
                (x.data_ptr(), x.dtype, x.device, sx.nbytes()),
                (out.data_ptr(), out.dtype, out.device, sy.nbytes()))
        self.fused_checks += 1
        return self.run(plan, x, out, kernels, cold, keys=keys)


def new_launcher():
    if os.environ.get("FLAGSPARSE_HCU_CSR_COMPILED") != "1":
        return None
    import triton
    if not triton.__version__.startswith("3.6.") or os.environ.get("TRITON_INTERPRET") == "1":
        return None
    if os.environ.get("FLAGSPARSE_HCU_CSR_PREBOUND") != "1":
        return HcuLaunch()
    return CheckedLaunch() if os.environ.get("FLAGSPARSE_HCU_CSR_V3") == "1" else PreboundLaunch()
