# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, prepared HCU CSR launch reuse for the FlagTree 3.6 ABI."""

import os
from copy import copy, deepcopy
from functools import lru_cache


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

    def run(self, plan, x, out, kernels, cold, *, keys=None, dense_guarded=False):
        # Caller has already checked shape/dtype, aliases, device and op.
        # The original kernel may resolve a negative view into a temporary.
        a, col, ptr = plan.data, plan.kernel_indices, plan.kernel_indptr
        if dense_guarded:
            # Only V4's live native signature proves real, nonnegative views
            # with unit strides. Keep numel: storage size can exceed the view.
            xs = ys = 1
        else:
            if (a.is_complex() or a.is_neg() or x.is_neg() or not plan.n_rows
                    or type(a) is not type(x) or type(col) is not type(x) or type(ptr) is not type(x)):
                return cold(plan, x, out)
            xs, ys = x.stride(0), out.stride(0)
        raw = plan.raw_function
        if keys is None:
            keys = (_storage_key(a), _storage_key(col), _storage_key(ptr),
                    _storage_key(x), _storage_key(out))
        key = (plan.alg, plan.n_rows, plan.n_cols, plan.max_row_nnz, a.numel(),
               plan.backend_caps, xs, ys, *keys)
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
                            getattr(kernels, "hcu_row_register_kernel", None),
                            getattr(kernels, "hcu_low_pair_kernel", None)):
            return result
        if not all(len(s) == 2 and s[0] is int for s in scalars):
            return result
        suffix = tuple(s[1] for s in scalars) + tail
        record = (key, deepcopy(plan.config), deepcopy(plan.compiler_environment),
                  raw, entry, suffix, extra)
        self.entry = entry
        self.bindings = (record,) + self.bindings[:1]
        if dense_guarded and hasattr(self, "_remember"):
            self._remember(record, plan, x, out, kernels)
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


@lru_cache(maxsize=1)
def _native_guard():
    """Build once per Linux PyTorch ABI, before warmup. No hipcc or ninja."""
    import fcntl
    import hashlib
    import subprocess
    import tempfile
    from pathlib import Path

    import torch

    source = Path(__file__).with_name("_spmv_hcu_guard.cpp")
    root = Path(torch.__file__).resolve().parent
    lib = root / "lib"
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    key = (str(root), torch.__version__, abi, (lib / "libtorch_cpu.so").stat().st_mtime_ns)
    digest = hashlib.sha256(source.read_bytes() + repr(key).encode()).hexdigest()
    folder = Path.home() / ".cache" / "flagsparse" / "hcu_guard"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o022:
        raise PermissionError(f"unsafe HCU guard cache: {folder}")
    so = folder / (digest + ".so")
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so.exists():
            with tempfile.TemporaryDirectory(dir=folder) as build:
                tmp = Path(build) / "guard.so"
                subprocess.run([os.environ.get("CXX") or "g++", "-std=c++17", "-O2",
                                "-shared", "-fPIC", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                                "-I", str(root / "include"), str(source), "-L", str(lib),
                                "-ltorch_cpu", "-lc10", "-o", str(tmp)], check=True)
                os.replace(tmp, so)
        if not hasattr(torch.ops.flagsparse_hcu_v4, "signature"):
            torch.ops.load_library(str(so))
    return torch.ops.flagsparse_hcu_v4.signature.default


class NativeCheckedLaunch(CheckedLaunch):
    """V4. Validate live metadata in one host call; keep the V3 binding ABI."""

    def __init__(self):
        super().__init__()
        self.guard = _native_guard()
        self.native_checks = 0

    def signature(self, plan, x, out):
        cls = type(x)
        a, i, p = plan.data, plan.kernel_indices, plan.kernel_indptr
        orig = plan.original_inputs
        if (type(a) is not cls or type(i) is not cls or type(p) is not cls
                or len(orig) != 3 or type(orig[0]) is not cls or type(orig[1]) is not cls
                or type(orig[2]) is not cls):
            return None
        keys = self.guard(a, i, p, x, out, orig, plan.n_rows, plan.n_cols)
        if not keys:
            return None
        if len(keys) != 10:
            raise ValueError("out must not overlap input storage")
        self.native_checks += 1
        self.fused_checks += 1
        device, dtype = a.device, a.dtype
        return ((keys[0], dtype, device, keys[1]), (keys[2], i.dtype, device, keys[3]),
                (keys[4], p.dtype, device, keys[5]), (keys[6], dtype, device, keys[7]),
                (keys[8], out.dtype, device, keys[9]))


class LightLaunch(NativeCheckedLaunch):
    """V5. Match a validated single-launch ABI without rebuilding Python keys.

    Publish the CPU descriptor and the two matching runner records together.
    Readers use their local snapshot even if another call replaces a slot.
    """

    routes = ("row_subgroup_stream", "row_tile", "row_vector")

    def __init__(self):
        import torch
        super().__init__()
        self.match = torch.ops.flagsparse_hcu_v4.match.default
        self.snapshot = None
        self.light_hits = self.light_binds = 0
        self.light_misses = {}

    def _miss(self, reason):
        self.light_misses[reason] = self.light_misses.get(reason, 0) + 1

    def _remember(self, record, plan, x, out, kernels):
        import torch
        key, cfg, env, raw, entry, suffix, extra = record
        kernel = entry[0]
        if (key[0] not in self.routes or extra not in (None, "indptr")
                or kernel not in (kernels.row_subgroup_stream_kernel, kernels.row_tile_real_kernel,
                                  kernels.row_vector_kernel, kernels.hcu_rows_kernel)):
            return
        # Bind only from the actual successful launch, never from a probe.
        # Neither the CPU tensor nor the records own a live device buffer.
        values = [key[4]]
        for tensor, info in zip((plan.data, plan.kernel_indices, plan.kernel_indptr, x, out), key[-5:]):
            values.extend((info[0], info[3], tensor.storage_offset()))
        old = self.snapshot
        records = ((values, record),) + (old[1][:1] if old else ())
        table = torch.tensor([r[0] for r in records], dtype=torch.int64, device="cpu")
        self.snapshot = table, records
        self.light_binds += 1

    def try_replay(self, plan, x, out):
        # Caller has checked the public options, non-transpose route, device,
        # absence of auxiliary plans and exact Tensor types of x/out.
        snapshot = self.snapshot
        if snapshot is None:
            return self._miss("unbound")
        a, i, p = plan.data, plan.kernel_indices, plan.kernel_indptr
        orig, cls = plan.original_inputs, type(x)
        if (type(a) is not cls or type(i) is not cls or type(p) is not cls
                or len(orig) != 3 or type(orig[0]) is not cls or type(orig[1]) is not cls
                or type(orig[2]) is not cls):
            return self._miss("tensor_type")
        table, records = snapshot
        slot = self.match(a, i, p, x, out, orig, plan.n_rows, plan.n_cols, table)
        if slot == -1:
            raise ValueError("out must not overlap input storage")
        if slot <= 0:
            return self._miss("buffer" if not slot else "unsupported_view")
        key, cfg, env, raw, entry, suffix, extra = records[slot - 1][1]
        # Mutable config dictionaries still require value comparisons. The
        # native matcher verifies actual indices, lengths, storage and aliases.
        if (plan.alg != key[0] or plan.n_rows != key[1] or plan.n_cols != key[2]
                or plan.max_row_nnz != key[3] or plan.backend_caps != key[5]
                or a.dtype != key[8][1] or a.device != key[8][2] or out.dtype != key[12][1]
                or raw is not plan.raw_function or cfg != plan.config or env != plan.compiler_environment):
            return self._miss("specialization")
        if getattr(entry[0], "pre_run_hooks", None):
            return self._miss("jit_hook")
        # No exception handler after this point. Never retry a submitted call.
        if extra is None:
            entry[4](a, i, p, x, out, *suffix)
        else:
            entry[4](a, i, p, x, out, p, *suffix)
        self.native_checks += 1
        self.fused_checks += 1
        self.hits += 1
        self.prebound_hits += 1
        self.light_hits += 1
        return out


def new_launcher():
    if os.environ.get("FLAGSPARSE_HCU_CSR_COMPILED") != "1":
        return None
    import triton
    if not triton.__version__.startswith("3.6.") or os.environ.get("TRITON_INTERPRET") == "1":
        return None
    if os.environ.get("FLAGSPARSE_HCU_CSR_PREBOUND") != "1":
        return HcuLaunch()
    if os.environ.get("FLAGSPARSE_HCU_CSR_V5") == "1":
        return LightLaunch()
    if os.environ.get("FLAGSPARSE_HCU_CSR_V4") == "1":
        return NativeCheckedLaunch()
    return CheckedLaunch() if os.environ.get("FLAGSPARSE_HCU_CSR_V3") == "1" else PreboundLaunch()
