# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, prepared HCU CSR launch reuse for the FlagTree 3.6 ABI."""

import os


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


def new_launcher():
    if os.environ.get("FLAGSPARSE_HCU_CSR_COMPILED") != "1":
        return None
    import triton
    if not triton.__version__.startswith("3.6.") or os.environ.get("TRITON_INTERPRET") == "1":
        return None
    return HcuLaunch()
