"""Native CSR kernels. Runtime plans are built afresh on every invocation."""

import torch
import triton
import triton.language as tl
from contextlib import contextmanager, nullcontext


_portfolio_stage_hook = None
_portfolio_compiled_hook = None
_portfolio_counter_hook = None
_portfolio_raw_language = None


@contextmanager
def _portfolio_diagnostics(stage_hook=None, compiled_hook=None, counter_hook=None):
    """Opt-in host scopes/compiled objects; ordinary timing installs no hooks."""
    global _portfolio_stage_hook, _portfolio_compiled_hook, _portfolio_counter_hook
    previous = (_portfolio_stage_hook, _portfolio_compiled_hook, _portfolio_counter_hook)
    _portfolio_stage_hook, _portfolio_compiled_hook, _portfolio_counter_hook = stage_hook, compiled_hook, counter_hook
    try:
        yield
    finally:
        _portfolio_stage_hook, _portfolio_compiled_hook, _portfolio_counter_hook = previous


def _portfolio_stage(name):
    return nullcontext() if _portfolio_stage_hook is None else _portfolio_stage_hook(name)


def _portfolio_compiled(kernel, label):
    if kernel is not None and _portfolio_compiled_hook is not None:
        _portfolio_compiled_hook(kernel, label)


def prepare_w1_raw(caps=None, *, alpha=False, hcu_resources=None):
    """Bind the reviewed 0.6/0.7 Raw file API outside the prepared run."""
    from importlib import import_module
    from importlib.metadata import version
    from pathlib import Path
    import hashlib
    import json
    import shutil
    import subprocess
    from . import _spmv_csr_config as policy

    if caps is not None and caps.backend != "cuda" and not policy.is_hcu_caps(caps):
        raise policy.BackendCapabilityUnavailable("Raw SpMV requires CUDA warp32 or the reviewed HCU wave64 compiler")
    if caps is not None and policy.is_hcu_caps(caps):
        from ._spmv_hcu_raw import prepare_hcu_raw
        function, environment = prepare_hcu_raw(caps=caps, alpha=alpha, hcu_resources=hcu_resources)
        # Same tensor ABI; the device source and compiler identity are HCU-only.
        globals()["_portfolio_raw_language"] = import_module("triton.experimental.tle.language.raw")
        return function, environment

    reason = policy.portfolio_tle_reason("csr_warp_private_reduce")
    if reason:
        raise policy.BackendCapabilityUnavailable(reason)
    package_version = version("flagtree")
    family = ".".join(package_version.split(".")[:2])
    raw = import_module("triton.experimental.tle.raw")
    global _portfolio_raw_language
    _portfolio_raw_language = import_module("triton.experimental.tle.language.raw")
    source = Path(__file__).with_name("_spmv_tle_cuda.cu")
    if not source.is_file():
        raise RuntimeError(f"missing packaged Raw CUDA resource: {source}")

    def marker(*args, **kwargs):
        pass

    compiled_source = policy._AlphaRawSource(source) if alpha else source
    if family == "0.7":
        function = raw.dialect(name="cuda", file=compiled_source, extern_func_name="flagsparse_w1_spmv")(marker)
    else:
        # 0.6 accepts neither extern_func_name nor output_indices. The CUDA
        # file has one exported device entry and all helpers are forceinline.
        function = raw.dialect(name="cuda", file=compiled_source)(marker)
    runtime = import_module(type(function).__module__)
    if family == "0.7":
        try:
            compiler = runtime._resolve_clang()
        except RuntimeError as exc:
            if "requires clang >=" in str(exc):
                raise policy.BackendCapabilityUnavailable(str(exc)) from exc
            raise
        compiler_flags = ["-x", "cuda", "--cuda-device-only", runtime._get_cuda_gpu_arch(),
                          "-emit-llvm", function.opt_level, "-S", "-", "-o", "-", *runtime._clang_flags()]
    else:
        compiler = shutil.which(runtime.CLANG)
        if compiler is None:
            raise policy.BackendCapabilityUnavailable(f"FlagTree 0.6 Raw CUDA compiler is unavailable: {runtime.CLANG}")
        compiler_flags = ["-x", "cuda", "--cuda-device-only", "-emit-llvm", "-O2", "-S", "-", "-o", "-"]
    # This is a host handle, not an execution plan, and is config/dtype agnostic.
    function._flagsparse_raw_family = family
    compiler_path = str(Path(shutil.which(compiler) or compiler).resolve())
    compiler_version = subprocess.check_output(
        [compiler_path, "--version"], text=True, stderr=subprocess.STDOUT
    ).strip()
    compiled_source_hash = hashlib.sha256(function.code.encode("utf-8")).hexdigest()
    compile_identity = dict(source_sha256=compiled_source_hash,
        flagtree_version=package_version, triton_version=triton.__version__,
        compiler_path=compiler_path, compiler_version=compiler_version,
        compiler_flags=compiler_flags, entry="flagsparse_w1_spmv", raw_family=family,
        alpha_translation_unit=alpha)
    # ASTSource.hash consults constexpr.cache_key. A parameter-bound Raw
    # handle is not a global dependency, so the dialect's global-source hash
    # protocol alone cannot give it a stable source/toolchain identity.
    function.cache_key = hashlib.sha256(json.dumps(
        compile_identity, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    # Also cover global Raw dependencies: the on-disk file hash alone does
    # not distinguish its legacy/Alpha preprocessor selections.
    function.__triton_tle_raw_source_cache_key__ = function.cache_key
    environment = dict(compiler_tier="raw-warp", flagtree_api=f"{family}-raw-cuda",
        flagtree_version=package_version, triton_version=triton.__version__,
        tle_module_path=runtime.__file__, raw_compiler=compiler_path,
        raw_compiler_version=compiler_version, raw_cache_key=function.cache_key,
        raw_compiled_source_sha256=compiled_source_hash,
        raw_compiler_flags=compiler_flags,
        raw_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        raw_source_name=source.name, raw_source_path=str(source), raw_abi="global_address_space_1_single_entry",
        alpha_translation_unit=alpha,
        raw_arch_flags="compiler_owned_no_override",
        toolchain_validation="unverified_compile_on_compute_node",
        fp_contract="off_explicit_rn_products_and_additions")
    return function, environment


def prepare_portfolio_layout(config, caps=None):
    from importlib import import_module
    from importlib.metadata import version
    from . import _spmv_csr_config as policy
    if caps is not None and caps.backend != "cuda" and not policy.is_hcu_caps(caps):
        raise policy.BackendCapabilityUnavailable("explicit TLE layout requires CUDA or the reviewed HCU compiler")
    hcu = caps is not None and policy.is_hcu_caps(caps)
    reason = policy.portfolio_tle_reason("csr_storage_layout_reduce", backend="rocm" if hcu else None)
    if reason:
        raise policy.BackendCapabilityUnavailable(reason)
    global _abc_tle
    _abc_tle = import_module("triton.experimental.tle.language")
    missing = [name for name in ("BlockEncoding", "SlicedEncoding", "set_layout")
               if not hasattr(_abc_tle.gpu, name)]
    if missing:
        raise RuntimeError(f"declared FlagTree 0.7 layout APIs are missing: {missing}")
    v, e, w = config["lanes_per_row"], config["elements_per_lane"], config["num_warps"]
    wave = 64 if hcu else 32
    parent = _abc_tle.gpu.BlockEncoding([1, e], [wave // v, v], [w, 1], [1, 0])
    layout = (parent, _abc_tle.gpu.SlicedEncoding(1, parent), _abc_tle.gpu.SlicedEncoding(0, parent))
    return dict(compiler_tier="storage-layout", flagtree_api="0.7.1a1-hcu-layout" if hcu else "0.7-layout",
        flagtree_version=version("flagtree"), triton_version=triton.__version__,
        tle_module_path=_abc_tle.__file__), layout


@triton.jit
def portfolio_raw_kernel(A, I, P, X, Y, COUNTERS, M, Z, XS, YS,
                         FUNCTION: tl.constexpr, FAMILY: tl.constexpr,
                         TYPE: tl.constexpr, IBITS: tl.constexpr, PBITS: tl.constexpr,
                         YTYPE: tl.constexpr, COMPUTE64: tl.constexpr, COMPLEX: tl.constexpr,
                         MODE: tl.constexpr, Q: tl.constexpr, REUSE: tl.constexpr,
                         FLUSH: tl.constexpr, CONJ: tl.constexpr, DIAGNOSTICS: tl.constexpr):
    # 0.6 raw.call reads arg.handle directly: even compile-time parameters
    # must be scalar tensors, and the older call has no output_indices kwarg.
    args = [A, I, P, X, Y, COUNTERS, tl.cast(M, tl.int64), tl.cast(Z, tl.int64),
            tl.cast(XS, tl.int64), tl.cast(YS, tl.int64),
            tl.full((), TYPE, tl.int32), tl.full((), IBITS, tl.int32),
            tl.full((), PBITS, tl.int32), tl.full((), YTYPE, tl.int32),
            tl.full((), COMPUTE64, tl.int32), tl.full((), COMPLEX, tl.int32),
            tl.full((), MODE, tl.int32), tl.full((), Q, tl.int32),
            tl.full((), REUSE, tl.int32), tl.full((), FLUSH, tl.int32),
            tl.full((), CONJ, tl.int32), tl.full((), DIAGNOSTICS, tl.int32)]
    # Raw call treats its function argument as a Python device-function handle;
    # its builtin does not unwrap the kernel parameter's constexpr container.
    if FAMILY == 7:
        if DIAGNOSTICS:
            _portfolio_raw_language.call(FUNCTION.value, args, output_indices=[4, 5])
        else:
            _portfolio_raw_language.call(FUNCTION.value, args, output_indices=[4])
    else:
        _portfolio_raw_language.call(FUNCTION.value, args)


def launch_w1_raw(raw_function, data, indices, indptr_or_rows, x, out, *,
                  mode, n_rows, nnz, config, conjugate=False, cuda_launch=None):
    modes = {"csr_warp": 0, "csr_stream": 1, "coo_stream": 2}
    if mode not in modes:
        raise ValueError(f"unknown native Raw mode: {mode}")
    types = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2,
             torch.float64: 3, torch.complex64: 2, torch.complex128: 3}
    w = config["num_warps"]
    if mode == "csr_warp":
        grid = min(config["grid_blocks"], triton.cdiv(n_rows, w))
    else:
        grid = triton.cdiv(nnz, w * config["nnz_per_warp"])
    if not grid:
        return None
    c64 = data.dtype in (torch.float64, torch.complex128) or (mode != "coo_stream" and data.dtype == torch.float32)
    complex_input = data.is_complex()
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    diagnostics = _portfolio_counter_hook is not None and mode != "csr_warp"
    counters = torch.zeros(6, dtype=torch.int64, device=out.device) if diagnostics else view(out)
    with _portfolio_stage("launch"):
        if cuda_launch and not diagnostics:
            invoke = (cuda_launch.bind(portfolio_raw_kernel, (grid,)) if mode == "csr_warp"
                      else cuda_launch.bind_stage("cursor", portfolio_raw_kernel, (grid,)))
        else:
            invoke = portfolio_raw_kernel[(grid,)]
        kernel = invoke(
            view(data), indices, indptr_or_rows, view(x), view(out), counters,
            n_rows, nnz, x.stride(0), out.stride(0),
            FUNCTION=raw_function, FAMILY=int(raw_function._flagsparse_raw_family.split(".")[1]),
            TYPE=types[data.dtype], IBITS=64 if indices.dtype == torch.int64 else 32,
            PBITS=64 if indptr_or_rows.dtype == torch.int64 else 32, YTYPE=types[out.dtype],
            COMPUTE64=c64, COMPLEX=complex_input, MODE=modes[mode],
            Q=config.get("nnz_per_warp", getattr(raw_function, "_flagsparse_raw_subgroup_width", 32)), REUSE=config.get("owner_reuse", False),
            FLUSH=config.get("flush_mode") == "chunk", CONJ=bool(conjugate), DIAGNOSTICS=diagnostics,
            num_warps=w, num_stages=1, enable_fp_fusion=False)
    _portfolio_compiled(kernel, mode + (":counters" if diagnostics else ""))
    if diagnostics:
        _portfolio_counter_hook(counters, mode)
    return kernel


@triton.jit
def _window_order(length, local_id, W: tl.constexpr, LOG_W: tl.constexpr):
    lane = tl.arange(0, W)
    for level in tl.static_range(1, LOG_W + 1):
        for shift in tl.static_range(level - 1, -1, -1):
            partner = lane ^ (1 << shift)
            other_length = tl.gather(length, partner, 0)
            other_id = tl.gather(local_id, partner, 0)
            other_first = (other_length > length) | ((other_length == length) & (other_id < local_id))
            self_first = (length > other_length) | ((length == other_length) & (local_id < other_id))
            take_first = ((lane & (1 << level)) == 0) == ((lane & (1 << shift)) == 0)
            swap = tl.where(take_first, other_first, self_first)
            length = tl.where(swap, other_length, length)
            local_id = tl.where(swap, other_id, local_id)
    return local_id


@triton.jit
def _csr_direct_store(Y, row, re, im, valid, YS, COMPLEX: tl.constexpr):
    offset = row.to(tl.int64) * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.store(Y + 2 * offset, re, valid)
        tl.store(Y + 2 * offset + 1, im, valid)
    else:
        tl.store(Y + offset, re, valid)


@triton.jit
def window_grouped_reduce_kernel(A, I, P, X, Y, M, XS, YS,
                                 W: tl.constexpr, R: tl.constexpr, V: tl.constexpr,
                                 LOG_W: tl.constexpr, SORT: tl.constexpr,
                                 COMPLEX: tl.constexpr, ACC: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * W
    local_id = tl.arange(0, W)
    if SORT:
        rows = base + local_id.to(tl.int64)
        begin = tl.load(P + rows, rows < M, 0).to(tl.int64)
        end = tl.load(P + rows + 1, rows < M, 0).to(tl.int64)
        length = tl.where(rows < M, end - begin, -1)
        local_id = _window_order(length, local_id, W, LOG_W)
    lanes = tl.arange(0, V).to(tl.int64)
    for group in range(W // R):
        offsets = group * R + tl.arange(0, R)
        row = base + tl.gather(local_id, offsets, 0).to(tl.int64)
        valid = row < M
        start = tl.load(P + row, valid, 0).to(tl.int64)
        stop = tl.load(P + row + 1, valid, 0).to(tl.int64)
        re = tl.zeros((R, V), ACC)
        im = tl.zeros((R, V), ACC)
        for step in range(tl.cdiv(tl.max(stop - start, 0), V)):
            pos = start[:, None] + step * V + lanes[None, :]
            mask = valid[:, None] & (pos < stop[:, None])
            pr, pi = _short_row_product(A, I, X, pos, mask, XS, COMPLEX, ACC)
            re += pr
            if COMPLEX:
                im += pi
        _csr_direct_store(Y, row, tl.sum(re, 1), tl.sum(im, 1), valid, YS, COMPLEX)


@triton.jit
def _merge_event_corank(P, D, M, Z, WIDTH: tl.constexpr):
    # Stable merge: row-end events precede NNZ events at equal positions.
    diagonal = D.to(tl.int64)
    lo = tl.maximum(diagonal - Z, 0)
    hi = tl.minimum(diagonal, M)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        active = lo < hi
        mid = (lo + hi) // 2
        boundary = tl.load(P + mid + 1, active & (mid < M), 0).to(tl.int64)
        right = boundary < diagonal - mid
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    return lo, diagonal - lo


@triton.jit
def _merge_event_scan(lr, li, la, lh, rr, ri, ra, rh):
    return (tl.where(rh, rr, lr + rr), tl.where(rh, ri, li + ri),
            tl.where(rh, ra, la | ra), lh | rh)


@triton.jit
def merge_event_atomic_kernel(A, I, P, X, Y, M, Z, XS, YS,
                              C: tl.constexpr, L: tl.constexpr,
                              COMPLEX: tl.constexpr, ACC: tl.constexpr):
    Q: tl.constexpr = C * L
    start_d = tl.program_id(0).to(tl.int64) * Q
    total = tl.cast(M, tl.int64) + tl.cast(Z, tl.int64)
    edges = tl.minimum(start_d + tl.arange(0, 2).to(tl.int64) * Q, total)
    edge_r, edge_p = _merge_event_corank(P, edges, M, Z, 2)
    pb, pe = tl.min(edge_p, 0), tl.max(edge_p, 0)
    pos = pb + tl.arange(0, Q).to(tl.int64)
    prod_r, prod_i = _short_row_product(A, I, X, pos, pos < pe, XS, COMPLEX, ACC)
    diagonal = tl.minimum(start_d + tl.arange(0, C).to(tl.int64) * L, total)
    row, p = _merge_event_corank(P, diagonal, M, Z, C)
    p0 = p
    first_owner, last_owner = row, row
    seen = tl.full((C,), False, tl.int1)
    has = tl.full((C,), False, tl.int1)
    re, im = tl.zeros((C,), ACC), tl.zeros((C,), ACC)
    first_re, first_im = tl.zeros((C,), ACC), tl.zeros((C,), ACC)
    first_active = tl.full((C,), False, tl.int1)
    for step in tl.static_range(0, L):
        active = diagonal + step < total
        stop = tl.load(P + row + 1, active & (row < M), 0).to(tl.int64)
        boundary = active & (row < M) & (stop <= p)
        nz = active & ~boundary & (p < Z)
        row_start = tl.load(P + row, boundary & has, 0).to(tl.int64)
        complete = boundary & has & (row_start >= p0)
        _csr_direct_store(Y, row, re, im, complete, YS, COMPLEX)
        fragment = boundary & has & ~complete
        first_re = tl.where(fragment, re, first_re)
        first_im = tl.where(fragment, im, first_im)
        first_active = first_active | fragment
        first_owner = tl.where(nz & ~seen, row, first_owner)
        last_owner = tl.where(nz, row, last_owner)
        seen = seen | nz
        offset = tl.minimum(tl.maximum(p - pb, 0), Q - 1).to(tl.int32)
        value_r = tl.gather(prod_r, offset, 0)
        value_i = tl.gather(prod_i, offset, 0)
        re = tl.where(boundary, 0.0, re) + tl.where(nz, value_r, 0.0)
        im = tl.where(boundary, 0.0, im) + tl.where(nz, value_i, 0.0)
        has = (has & ~boundary) | nz
        row = row + boundary.to(tl.int64)
        p = p + nz.to(tl.int64)
    start = tl.load(P + row, has & (row < M), 0).to(tl.int64)
    stop = tl.load(P + row + 1, has & (row < M), 0).to(tl.int64)
    full = has & (start >= p0) & (stop <= p)
    _csr_direct_store(Y, row, re, im, full, YS, COMPLEX)
    tail = has & ~full
    # If a strip contains only part of one row, keep it in its first slot.
    to_first = tail & (first_owner == row)
    first_re = tl.where(to_first, re, first_re)
    first_im = tl.where(to_first, im, first_im)
    first_active = first_active | to_first
    owner = tl.reshape(tl.join(first_owner, last_owner), (2 * C,))
    rr = tl.reshape(tl.join(first_re, tl.where(tail & ~to_first, re, 0.0)), (2 * C,))
    ri = tl.reshape(tl.join(first_im, tl.where(tail & ~to_first, im, 0.0)), (2 * C,))
    live = tl.reshape(tl.join(first_active, tail & ~to_first), (2 * C,))
    slot = tl.arange(0, 2 * C)
    previous = tl.gather(owner, tl.maximum(slot - 1, 0), 0)
    following = tl.gather(owner, tl.minimum(slot + 1, 2 * C - 1), 0)
    head = (slot == 0) | (owner != previous)
    sr, si, sa, _ = tl.associative_scan((rr, ri, live, head), 0, _merge_event_scan)
    emit = sa & (owner < M) & ((slot == 2 * C - 1) | (owner != following))
    row_begin = tl.load(P + owner, emit, 0).to(tl.int64)
    row_end = tl.load(P + owner + 1, emit, 0).to(tl.int64)
    _nnz_local_write(Y, owner, sr, si, emit, (row_begin >= pb) & (row_end <= pe), YS, COMPLEX, True)


def run_window_or_merge(prepared, x, out, timing, phase, *, cuda_output_only=False):
    """Independent window ordering / event-merge routes; no reusable plans."""
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    cfg = prepared.config
    merge = prepared.alg == "csr_merge_event_atomic"
    component = torch.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else torch.float32
    complex_input = prepared.data.is_complex()
    dtype = (torch.complex128 if component == torch.float64 else torch.complex64) if complex_input else component
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    extra = prepared.n_rows * (16 if dtype == torch.complex128 else 8 if dtype in (torch.float64, torch.complex64) else 4) if merge and y.dtype != dtype else 0
    if merge and extra > cfg["workspace_limit_bytes"]:
        raise ValueError(f"merge event numeric workspace {extra} exceeds workspace_limit_bytes")
    if prepared.n_rows > (1 << 63) - 1 - prepared.data.numel():
        raise ValueError("CSR row/NNZ event count exceeds int64")
    def compute():
        data, vector = prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg()
        target = torch.empty(prepared.n_rows, dtype=dtype, device=y.device) if extra else y
        view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
        args = (view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(target))
        launch = dict(COMPLEX=complex_input, ACC=tl.float64 if component == torch.float64 else tl.float32,
                      num_warps=cfg["num_warps"], num_stages=1, enable_fp_fusion=False)
        if merge:
            target.zero_()
            if data.numel():
                q = cfg["strips_per_program"] * cfg["events_per_strip"]
                grid = (triton.cdiv(prepared.n_rows + data.numel(), q),)
                invoke = cache.bind_stage("merge", merge_event_atomic_kernel, grid) if cache else merge_event_atomic_kernel[grid]
                invoke(
                    *args, prepared.n_rows, data.numel(), vector.stride(0), target.stride(0),
                    C=cfg["strips_per_program"], L=cfg["events_per_strip"], **launch)
        elif prepared.n_rows:
            w = cfg["window_rows"]
            grid = (triton.cdiv(prepared.n_rows, w),)
            invoke = cache.bind(window_grouped_reduce_kernel, grid) if cache else window_grouped_reduce_kernel[grid]
            invoke(
                *args, prepared.n_rows, vector.stride(0), target.stride(0), W=w,
                LOG_W=w.bit_length() - 1, R=cfg["rows_per_group"], V=cfg["lanes_per_row"],
                SORT=cfg["row_order"] == "length_desc", **launch)
        if target is not y:
            y.copy_(target)
    if cuda_output_only:
        compute()
        return y
    _, compute_ms = phase(compute, timing)
    meta = dict(process_cpu_ms=0.0, process_gpu_ms=0.0 if timing else None, compute_ms=compute_ms,
                execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                plan_strategy="merge_event_in_kernel" if merge else "window_order_in_kernel",
                workspace_peak_bytes=extra, descriptor_peak_bytes=0,
                output_buffer_identity="compute_precision_buffer" if extra else "output",
                initialization="compute_target_zero" if merge else "kernel_writes_all_rows",
                output_conversion="final_copy_cast" if extra else "final_store",
                x_stride=tuple(x.stride()), y_stride=tuple(y.stride()))
    if merge:
        meta.update(event_count=prepared.n_rows + prepared.data.numel(),
                    events_per_program=cfg["strips_per_program"] * cfg["events_per_strip"],
                    atomic_scope="cross_program_row_fragments")
    else:
        meta.update(local_ordering_scope="inside_compute_kernel", row_order=cfg["row_order"],
                    compute_timing_scope="local_order_and_numeric_compute",
                    fused_plan_compute_ms=compute_ms)
    return y, meta


@triton.jit
def _nnz_local_owner(P, POS, VALID, LOW, HIGH, WIDTH: tl.constexpr):
    lo = tl.full((WIDTH,), 0, tl.int64) + LOW
    hi = tl.full((WIDTH,), 0, tl.int64) + HIGH
    while tl.sum(((lo < hi) & VALID).to(tl.int32), 0) > 0:
        active = (lo < hi) & VALID
        mid = (lo + hi + 1) // 2
        boundary = tl.load(P + mid, active, 0).to(tl.int64)
        right = boundary <= POS
        lo = tl.where(active & right, mid, lo)
        hi = tl.where(active & ~right, mid - 1, hi)
    return lo


@triton.jit
def _nnz_local_scan(lr, li, lh, rr, ri, rh):
    return tl.where(rh, rr, lr + rr), tl.where(rh, ri, li + ri), lh | rh


@triton.jit
def _nnz_local_write(Y, ROW, RE, IM, MASK, FULL, YS,
                     COMPLEX: tl.constexpr, BOUNDARY: tl.constexpr):
    offset = ROW.to(tl.int64) * tl.cast(YS, tl.int64)
    direct = MASK & FULL if BOUNDARY else MASK & False
    atomic = MASK & ~direct
    if COMPLEX:
        tl.store(Y + 2 * offset, RE, direct)
        tl.store(Y + 2 * offset + 1, IM, direct)
        tl.atomic_add(Y + 2 * offset, RE, atomic, sem="relaxed")
        tl.atomic_add(Y + 2 * offset + 1, IM, atomic, sem="relaxed")
    else:
        tl.store(Y + offset, RE, direct)
        tl.atomic_add(Y + offset, RE, atomic, sem="relaxed")


@triton.jit
def _hcu_single_owner_write(Y, ROW, RE, IM, FULL, YS, COMPLEX: tl.constexpr, BOUNDARY: tl.constexpr):
    # Match the vector fragment writeback even when this entire CTA reduced
    # to one row. Exactly one lane owns the sum. Never add zeros to neighbours.
    lane = tl.arange(0, 64)
    _nnz_local_write(Y, ROW + lane, RE, IM, lane == 0, FULL, YS, COMPLEX, BOUNDARY)


@triton.jit
def nnz_local_reduce_atomic_kernel(A, I, P, X, Y, M, NNZ, XS, YS,
                                   T: tl.constexpr, ACC: tl.constexpr,
                                   COMPLEX: tl.constexpr, BOUNDED: tl.constexpr,
                                   FAST: tl.constexpr, BOUNDARY: tl.constexpr, HCU_VECTOR: tl.constexpr):
    begin = tl.program_id(0).to(tl.int64) * T
    end = tl.minimum(begin + T, NNZ)
    lane = tl.arange(0, T).to(tl.int64)
    pos = begin + lane
    valid = pos < end
    if FAST or BOUNDED:
        edges = tl.where(tl.arange(0, 2) == 0, begin, end - 1)
        owners = _nnz_local_owner(P, edges, tl.full((2,), True, tl.int1), 0, M - 1, 2)
        first, last = tl.min(owners, 0), tl.max(owners, 0)
    else:
        first, last = tl.full((), 0, tl.int64), tl.cast(M, tl.int64) - 1
    re, im = _short_row_product(A, I, X, pos, valid, XS, COMPLEX, ACC)
    if FAST & (first == last):
        # Runtime branches must not merge scalar and [T] SSA values under the
        # same name (Triton 3.6 rejects that even when they are branch-local).
        single_start = tl.load(P + first).to(tl.int64)
        single_stop = tl.load(P + first + 1).to(tl.int64)
        full = (single_start >= begin) & (single_stop <= end)
        if HCU_VECTOR:
            _hcu_single_owner_write(Y, first, tl.sum(re, 0), tl.sum(im, 0), full, YS, COMPLEX, BOUNDARY)
        else:
            _nnz_local_write(Y, first, tl.sum(re, 0), tl.sum(im, 0),
                             tl.full((), True, tl.int1), full, YS, COMPLEX, BOUNDARY)
    else:
        if BOUNDED:
            row = _nnz_local_owner(P, pos, valid, first, last, T)
        else:
            row = _nnz_local_owner(P, pos, valid, 0, M - 1, T)
        row_starts = tl.load(P + row, valid, 0).to(tl.int64)
        row_stops = tl.load(P + row + 1, valid, 0).to(tl.int64)
        head = (lane == 0) | (pos == row_starts) | ~valid
        sr, si, _ = tl.associative_scan((re, im, head), 0, _nnz_local_scan)
        tail = valid & ((pos + 1 == row_stops) | (pos + 1 == end))
        _nnz_local_write(Y, row, sr, si, tail, (row_starts >= begin) & (row_stops <= end),
                         YS, COMPLEX, BOUNDARY)


@triton.jit
def _owner_state_flush(Y, OWNER, VALID, RE, IM, YS,
                       T: tl.constexpr, COMPLEX: tl.constexpr, DIAGNOSTICS: tl.constexpr):
    lane = tl.arange(0, T)
    previous = tl.maximum(lane - 1, 0)
    following = tl.minimum(lane + 1, T - 1)
    previous_owner = tl.gather(OWNER, previous, 0)
    next_owner = tl.gather(OWNER, following, 0)
    previous_valid = tl.gather(VALID, previous, 0)
    next_valid = tl.gather(VALID, following, 0)
    head = (lane == 0) | ~VALID | ~previous_valid | (OWNER != previous_owner)
    tail = VALID & ((lane == T - 1) | ~next_valid | (OWNER != next_owner))
    real = tl.where(VALID, RE, 0)
    if COMPLEX:
        imag = tl.where(VALID, IM, 0)
        real, imag, _ = tl.associative_scan((real, imag, head), 0, _nnz_local_scan)
    else:
        real, _ = tl.associative_scan((real, head), 0, _rowgroup_segment_add)
    # Masked-off lanes also have a valid base address; no negative sentinel math.
    offset = tl.where(VALID, OWNER, 0).to(tl.int64) * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.atomic_add(Y + 2 * offset, real, tail, sem="relaxed")
        tl.atomic_add(Y + 2 * offset + 1, imag, tail, sem="relaxed")
    else:
        tl.atomic_add(Y + offset, real, tail, sem="relaxed")
    if DIAGNOSTICS:
        return tl.sum(tail.to(tl.int64), 0)
    return tl.full((), 0, tl.int64)


@triton.jit
def owner_state_stream_kernel(A, I, P, X, Y, COUNTERS, M, NNZ, XS, YS,
                              T: tl.constexpr, BLOCKS: tl.constexpr,
                              REUSE: tl.constexpr, FLUSH_CHUNK: tl.constexpr,
                              COMPLEX: tl.constexpr, ACC: tl.constexpr,
                              DIAGNOSTICS: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    begin = pid * (T * BLOCKS)
    end = tl.minimum(begin + T * BLOCKS, tl.cast(NNZ, tl.int64))
    lane = tl.arange(0, T).to(tl.int64)
    position = begin + lane
    valid = position < end
    # Prologue consumes the first tile, not merely its row metadata.
    owner = _nnz_local_owner(P, position, valid, 0, tl.cast(M, tl.int64) - 1, T)
    row_end = tl.load(P + owner + 1, valid, 0).to(tl.int64)
    partial_re, partial_im = _short_row_product(A, I, X, position, valid, XS, COMPLEX, ACC)
    if DIAGNOSTICS:
        searches = tl.sum(valid.to(tl.int64), 0)
        rounds = tl.full((), 1, tl.int64)
        flushes = tl.full((), 0, tl.int64)
        runs = tl.full((), 0, tl.int64)
        reused = tl.full((), 0, tl.int64)
    # Only visit nonempty rounds. Every launched program has a nonempty prologue.
    for block in range(1, tl.cdiv(end - begin, T)):
        new_position = begin + block * T + lane
        new_valid = new_position < end
        if REUSE:
            miss = new_valid & (~valid | (new_position >= row_end))
        else:
            miss = new_valid
        located = _nnz_local_owner(P, new_position, miss, 0, tl.cast(M, tl.int64) - 1, T)
        located_end = tl.load(P + located + 1, miss, 0).to(tl.int64)
        new_owner = tl.where(new_valid, tl.where(miss, located, owner), 0)
        new_end = tl.where(new_valid, tl.where(miss, located_end, row_end), 0)
        changed = tl.sum(((valid != new_valid) | (valid & new_valid & (owner != new_owner))).to(tl.int32), 0) > 0
        if FLUSH_CHUNK or changed:
            emitted = _owner_state_flush(Y, owner, valid, partial_re, partial_im, YS,
                                         T, COMPLEX, DIAGNOSTICS)
            partial_re = tl.full((T,), 0, ACC)
            if COMPLEX:
                partial_im = tl.full((T,), 0, ACC)
            if DIAGNOSTICS:
                flushes += 1
                runs += emitted
        if DIAGNOSTICS:
            searches += tl.sum(miss.to(tl.int64), 0)
            reused += tl.sum((new_valid & ~miss).to(tl.int64), 0)
            rounds += 1
        # Flush uses OLD validity/owners before installing the next tile.
        owner, row_end, valid = new_owner, new_end, new_valid
        real, imag = _short_row_product(A, I, X, new_position, valid, XS, COMPLEX, ACC)
        partial_re += real
        if COMPLEX:
            partial_im += imag
    emitted = _owner_state_flush(Y, owner, valid, partial_re, partial_im, YS,
                                 T, COMPLEX, DIAGNOSTICS)
    if DIAGNOSTICS:
        flushes += 1
        runs += emitted
        slot = tl.arange(0, 8)
        counts = tl.where(slot == 0, searches, tl.where(slot == 1, rounds,
                 tl.where(slot == 2, flushes, tl.where(slot == 3, runs,
                 tl.where(slot == 4, runs * (2 if COMPLEX else 1), reused)))))
        tl.store(COUNTERS + pid * 6 + slot, counts, slot < 6)


@triton.jit
def _rowboundary_heads(START, END, ROW_VALID, BEGIN, STOP, T: tl.constexpr):
    lo = tl.maximum(START, BEGIN)
    hi = tl.minimum(END, STOP)
    active = ROW_VALID & (lo < hi)
    # Only bounded local offsets are narrowed; global CSR pointers remain int64.
    local_start = tl.where(active, lo - BEGIN, 0).to(tl.int32)
    head = tl.histogram(local_start, num_bins=T, mask=active) > 0
    pick = tl.minimum(tl.maximum(hi - BEGIN - 1, 0), T - 1).to(tl.int32)
    return head, pick, active


@triton.jit
def rowboundary_stream_kernel(A, I, P, X, Y, COUNTERS, M, XS, YS,
                              R: tl.constexpr, T: tl.constexpr,
                              COMPLEX: tl.constexpr, ACC: tl.constexpr,
                              DIAGNOSTICS: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    first = pid * R
    row = first + tl.arange(0, R).to(tl.int64)
    row_valid = row < M
    start = tl.load(P + row, row_valid, 0).to(tl.int64)
    end = tl.load(P + row + 1, row_valid, 0).to(tl.int64)
    begin = tl.load(P + first).to(tl.int64)
    stop = tl.load(P + tl.minimum(first + R, tl.cast(M, tl.int64))).to(tl.int64)
    lane = tl.arange(0, T).to(tl.int64)
    row_re = tl.zeros((R,), ACC)
    if COMPLEX:
        row_im = tl.zeros((R,), ACC)
    if DIAGNOSTICS:
        chunks = tl.full((), 0, tl.int64)
        fragments = tl.full((), 0, tl.int64)
    for base in range(begin, stop, T):
        tile_end = tl.minimum(base + T, stop)
        head, pick, active = _rowboundary_heads(start, end, row_valid, base, tile_end, T)
        real, imag = _short_row_product(A, I, X, base + lane, base + lane < tile_end,
                                       XS, COMPLEX, ACC)
        if COMPLEX:
            scan_re, scan_im, _ = tl.associative_scan((real, imag, head), 0, _nnz_local_scan)
            row_im += tl.where(active, tl.gather(scan_im, pick, 0), 0)
        else:
            scan_re, _ = tl.associative_scan((real, head), 0, _rowgroup_segment_add)
        row_re += tl.where(active, tl.gather(scan_re, pick, 0), 0)
        if DIAGNOSTICS:
            chunks += 1
            fragments += tl.sum(active.to(tl.int64), 0)
    if COMPLEX:
        _csr_direct_store(Y, row, row_re, row_im, row_valid, YS, COMPLEX)
    else:
        _csr_direct_store(Y, row, row_re, tl.full((R,), 0, ACC), row_valid, YS, COMPLEX)
    if DIAGNOSTICS:
        rows = tl.sum(row_valid.to(tl.int64), 0)
        empty = tl.sum((row_valid & (start == end)).to(tl.int64), 0)
        slot = tl.arange(0, 8)
        counts = tl.where(slot == 0, chunks, tl.where(slot == 1, fragments,
                 tl.where(slot == 2, stop - begin, tl.where(slot == 3, rows,
                 tl.where(slot == 4, empty, chunks * T)))))
        tl.store(COUNTERS + pid * 6 + slot, counts, slot < 6)


def run_nonraw_spmv(prepared, x, out, timing, phase, *, hcu_output_only=False, cuda_output_only=False):
    """Independent native state/head kernels; diagnostics never allocate in normal runs."""
    alg, cfg = prepared.alg, prepared.config
    atomic = alg == "csr_owner_state_stream_atomic"
    if alg not in ("csr_owner_state_stream_atomic", "csr_rowboundary_stream_reduce"):
        raise ValueError(f"unrouted non-Raw CSR algorithm {alg}")
    complex_input = prepared.data.is_complex()
    component = torch.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else torch.float32
    compute_dtype = (torch.complex128 if component == torch.float64 else torch.complex64) if complex_input else component
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    extra = atomic and y.dtype != compute_dtype
    width = (8 if component == torch.float64 else 4) * (2 if complex_input else 1)
    programs = (triton.cdiv(prepared.data.numel(), cfg["block_nnz"] * cfg["blocks_per_program"])
                if atomic else triton.cdiv(prepared.n_rows, cfg["rows_per_program"]))
    diagnostics = _portfolio_counter_hook is not None
    cache = None if timing or diagnostics else getattr(prepared, "_cuda_launch", None)

    def compute():
        data, vector = prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg()
        target = torch.empty(prepared.n_rows, dtype=compute_dtype, device=y.device) if extra else y
        if atomic:
            target.zero_()
        counters = torch.empty((programs, 6), dtype=torch.int64, device=y.device) if diagnostics else None
        view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
        if programs:
            args = (view(data), prepared.kernel_indices, prepared.kernel_indptr,
                    view(vector), view(target), counters, prepared.n_rows)
            options = dict(COMPLEX=complex_input, ACC=tl.float64 if component == torch.float64 else tl.float32,
                           T=cfg["block_nnz"], DIAGNOSTICS=diagnostics,
                           num_warps=cfg["num_warps"], num_stages=1, enable_fp_fusion=False)
            if atomic:
                invoke = (cache.bind_stage("owner", owner_state_stream_kernel, (programs,)) if cache
                          else owner_state_stream_kernel[(programs,)])
                compiled = invoke(
                    *args, data.numel(), vector.stride(0), target.stride(0),
                    BLOCKS=cfg["blocks_per_program"], REUSE=cfg["owner_reuse"],
                    FLUSH_CHUNK=cfg["flush_mode"] == "chunk", **options)
            else:
                invoke = (cache.bind_stage("boundary", rowboundary_stream_kernel, (programs,)) if cache
                          else rowboundary_stream_kernel[(programs,)])
                compiled = invoke(
                    *args, vector.stride(0), target.stride(0), R=cfg["rows_per_program"], **options)
            _portfolio_compiled(compiled, alg)
        if diagnostics:
            _portfolio_counter_hook(counters, alg)
        if target is not y:
            y.copy_(target)

    if hcu_output_only or cuda_output_only:
        compute()
        return y
    _, compute_ms = phase(compute, timing)
    return y, dict(process_cpu_ms=0.0, process_gpu_ms=0.0 if timing else None, compute_ms=compute_ms,
        execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
        execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
        plan_strategy="no_runtime_plan", descriptor_peak_bytes=0,
        workspace_peak_bytes=prepared.n_rows * width if extra else 0,
        diagnostic_workspace_bytes=programs * 6 * 8 if diagnostics else 0,
        output_buffer_identity="compute_precision_buffer" if extra else "output",
        initialization="compute_target_zero" if atomic else "kernel_writes_all_rows",
        output_conversion="final_copy_cast" if extra else "final_store",
        compute_dtype=str(compute_dtype).removeprefix("torch."),
        owner_reuse=cfg.get("owner_reuse"), flush_mode=cfg.get("flush_mode"),
        blocks_per_program=cfg.get("blocks_per_program"), head_source="owner_state" if atomic else "row_boundary_histogram",
        x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
        uses_tle=False, uses_tle_raw=False, validation="hardware_unverified")


def run_nnz_local_reduce(prepared, x, out, timing, phase, *, cuda_output_only=False):
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    cfg = prepared.config
    complex_input = prepared.data.is_complex()
    component = torch.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else torch.float32
    dtype = (torch.complex128 if component == torch.float64 else torch.complex64) if complex_input else component
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def compute():
        target = y if y.dtype == dtype else torch.empty(prepared.n_rows, dtype=dtype, device=y.device)
        target.zero_()
        data, vector = prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg()
        view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
        if data.numel():
            grid = (triton.cdiv(data.numel(), cfg["block_nnz"]),)
            invoke = (cache.bind_stage("local", nnz_local_reduce_atomic_kernel, grid) if cache
                      else nnz_local_reduce_atomic_kernel[grid])
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(target),
                prepared.n_rows, data.numel(), vector.stride(0), target.stride(0),
                T=cfg["block_nnz"], ACC=tl.float64 if component == torch.float64 else tl.float32,
                COMPLEX=complex_input, BOUNDED=cfg["owner_search"] == "bounded",
                FAST=cfg["single_row_fastpath"], BOUNDARY=cfg["atomic_mode"] == "boundary",
                HCU_VECTOR=cfg.get("hcu_vector_write", False),
                num_warps=cfg["num_warps"], num_stages=1, enable_fp_fusion=False)
        if target is not y:
            y.copy_(target)
        return target is y
    if cuda_output_only:
        compute()
        return y
    direct, compute_ms = phase(compute, timing)
    return y, dict(process_cpu_ms=0.0, process_gpu_ms=0.0 if timing else None, compute_ms=compute_ms,
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   nnz_tile_count=triton.cdiv(prepared.data.numel(), cfg["block_nnz"]),
                   plan_strategy="none", descriptor_peak_bytes=0,
                   workspace_peak_bytes=0 if direct else prepared.n_rows * (16 if dtype == torch.complex128 else 8 if dtype in (torch.float64, torch.complex64) else 4),
                   output_buffer_identity="output" if direct else "compute_precision_buffer",
                   initialization="compute_target_zero", output_conversion="none" if direct else "final_copy_cast",
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()))


@triton.jit
def short_rowqueue_producer_kernel(A, I, P, X, Y, COUNT, ROWS, M, XS, YS,
                                   R: tl.constexpr, S: tl.constexpr,
                                   COMPLEX: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R).to(tl.int64)
    valid = row < M
    starts = tl.load(P + row, valid, 0).to(tl.int64)
    stops = tl.load(P + row + 1, valid, 0).to(tl.int64)
    queued = valid & (stops - starts > S)
    flags = queued.to(tl.int32)
    count = tl.sum(flags, 0)
    if count > 0:
        first_slot = tl.atomic_add(COUNT, count, sem="relaxed").to(tl.int64)
        slots = first_slot + tl.cumsum(flags, 0).to(tl.int64) - 1
        tl.store(ROWS + slots, row, queued)
    ordinary = valid & ~queued
    steps = tl.max(tl.where(ordinary, stops - starts, 0), 0)
    re = tl.zeros((R,), ACC)
    im = tl.zeros((R,), ACC)
    for step in range(steps):
        pos = starts + step
        pr, pi = _short_row_product(A, I, X, pos, ordinary & (pos < stops), XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    target = row * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.store(Y + 2 * target, re, ordinary)
        tl.store(Y + 2 * target + 1, im, ordinary)
    else:
        tl.store(Y + target, re, ordinary)


@triton.jit
def short_rowqueue_vector_kernel(A, I, P, X, Y, COUNT, ROWS, XS, YS,
                                 K: tl.constexpr, COMPLEX: tl.constexpr, ACC: tl.constexpr):
    slot = tl.program_id(0).to(tl.int64)
    # The producer launch has finished on this stream: no global spin barrier
    # or integer task-acquisition atomic is needed in the consumer.
    if slot < tl.load(COUNT).to(tl.int64):
        row = tl.load(ROWS + slot).to(tl.int64)
        start = tl.load(P + row).to(tl.int64)
        stop = tl.load(P + row + 1).to(tl.int64)
        lane = tl.arange(0, K).to(tl.int64)
        re = tl.zeros((K,), ACC)
        im = tl.zeros((K,), ACC)
        for base in range(start, stop, K):
            pos = base + lane
            pr, pi = _short_row_product(A, I, X, pos, pos < stop, XS, COMPLEX, ACC)
            re += pr
            if COMPLEX:
                im += pi
        target = row * tl.cast(YS, tl.int64)
        if COMPLEX:
            tl.store(Y + 2 * target, tl.sum(re, 0))
            tl.store(Y + 2 * target + 1, tl.sum(im, 0))
        else:
            tl.store(Y + target, tl.sum(re, 0))


# CUDA may cache the per-stage launcher. Counters, queue entries and partials
# are still allocated and populated by this invocation, in stream order.
def run_short_rowqueue(prepared, x, out, timing, phase, *, cuda_output_only=False):
    from ._spmv_csr_config import short_rowqueue_capacity

    cfg = prepared.config
    stats = short_rowqueue_capacity(prepared.n_rows, prepared.data.numel(), cfg)
    capacity = stats["row_queue_capacity"]
    complex_input = prepared.data.is_complex()
    fp64 = prepared.data.dtype in (torch.float32, torch.float64, torch.complex128)
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def initialize():
        return (prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg(),
                torch.zeros(1, dtype=torch.int32, device=x.device),
                torch.empty(capacity, dtype=torch.int64, device=x.device))
    (data, vector, count, rows), init_ms = phase(initialize, timing)
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    common = dict(COMPLEX=complex_input, ACC=tl.float64 if fp64 else tl.float32,
                  num_stages=cfg["num_stages"], enable_fp_fusion=False)
    def produce():
        if prepared.n_rows:
            launch_grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_program"]),)
            invoke = (short_rowqueue_producer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("producer", short_rowqueue_producer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                count, rows, prepared.n_rows, vector.stride(0), y.stride(0),
                R=cfg["rows_per_program"], S=cfg["short_row_threshold"],
                num_warps=cfg["producer_num_warps"], **common)
    _, producer_ms = phase(produce, timing)
    def consume():
        if capacity:
            invoke = (short_rowqueue_vector_kernel[(capacity,)] if cache is None else
                      cache.bind_stage("consumer", short_rowqueue_vector_kernel, (capacity,)))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                count, rows, vector.stride(0), y.stride(0),
                K=cfg["block_nnz"], num_warps=cfg["num_warps"], **common)
    _, consumer_ms = phase(consume, timing)
    if cuda_output_only:
        return y
    return y, dict(stats, process_cpu_ms=0.0, process_gpu_ms=init_ms,
                   compute_ms=producer_ms + consumer_ms if timing else None,
                   init_ms=init_ms, producer_ms=producer_ms, consumer_ms=consumer_ms,
                   finish_ms=0.0 if timing else None, fused_plan_compute_ms=producer_ms,
                   queue_count_readback=False, plan_strategy="per_run_row_ids_only",
                   task_acquisition="static_capacity_grid", floating_point_atomic=False,
                   initialization="queue_counter_only", output_conversion="final_store",
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
                   output_buffer_identity="out" if out is not None else "allocated")


@triton.jit
def short_rowqueue_strided_vector_kernel(A, I, P, X, Y, COUNT, ROWS, XS, YS,
                                         K: tl.constexpr, COMPLEX: tl.constexpr, ACC: tl.constexpr):
    # Producer completion on the same stream makes COUNT and every queued row
    # visible. Each slot belongs to exactly one program modulo grid_stride.
    slot = tl.program_id(0).to(tl.int64)
    grid_stride = tl.num_programs(0).to(tl.int64)
    count = tl.load(COUNT).to(tl.int64)
    lane = tl.arange(0, K).to(tl.int64)
    while slot < count:
        row = tl.load(ROWS + slot).to(tl.int64)
        start = tl.load(P + row).to(tl.int64)
        stop = tl.load(P + row + 1).to(tl.int64)
        # Reset both accumulators for every whole row, including later rounds.
        re = tl.zeros((K,), ACC)
        im = tl.zeros((K,), ACC)
        for base in range(start, stop, K):
            pos = base + lane
            pr, pi = _short_row_product(A, I, X, pos, pos < stop, XS, COMPLEX, ACC)
            re += pr
            if COMPLEX:
                im += pi
        target = row * tl.cast(YS, tl.int64)
        if COMPLEX:
            tl.store(Y + 2 * target, tl.sum(re, 0))
            tl.store(Y + 2 * target + 1, tl.sum(im, 0))
        else:
            tl.store(Y + target, tl.sum(re, 0))
        slot += grid_stride


def run_short_rowqueue_strided(prepared, x, out, timing, phase, *, cuda_output_only=False):
    from ._spmv_csr_config import short_rowqueue_capacity

    cfg = prepared.config
    stats = short_rowqueue_capacity(prepared.n_rows, prepared.data.numel(), cfg)
    capacity = stats["row_queue_capacity"]
    grid = min(capacity, cfg["grid_blocks"])
    complex_input = prepared.data.is_complex()
    fp64 = prepared.data.dtype in (torch.float32, torch.float64, torch.complex128)
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def initialize():
        return (prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg(),
                torch.zeros(1, dtype=torch.int32, device=x.device),
                torch.empty(capacity, dtype=torch.int64, device=x.device))
    (data, vector, count, rows), init_ms = phase(initialize, timing)
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    common = dict(COMPLEX=complex_input, ACC=tl.float64 if fp64 else tl.float32,
                  num_stages=cfg["num_stages"], enable_fp_fusion=False)
    def produce():
        if prepared.n_rows:
            launch_grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_program"]),)
            invoke = (short_rowqueue_producer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("producer", short_rowqueue_producer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                count, rows, prepared.n_rows, vector.stride(0), y.stride(0),
                R=cfg["rows_per_program"], S=cfg["short_row_threshold"],
                num_warps=cfg["producer_num_warps"], **common)
    _, producer_ms = phase(produce, timing)
    def consume():
        if grid:
            invoke = (short_rowqueue_strided_vector_kernel[(grid,)] if cache is None else
                      cache.bind_stage("consumer", short_rowqueue_strided_vector_kernel, (grid,)))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                count, rows, vector.stride(0), y.stride(0),
                K=cfg["block_nnz"], num_warps=cfg["num_warps"], **common)
    _, consumer_ms = phase(consume, timing)
    if cuda_output_only:
        return y
    return y, dict(stats, process_cpu_ms=0.0, process_gpu_ms=init_ms,
                   compute_ms=producer_ms + consumer_ms if timing else None,
                   init_ms=init_ms, producer_ms=producer_ms, consumer_ms=consumer_ms,
                   finish_ms=0.0 if timing else None, fused_plan_compute_ms=producer_ms,
                   queue_count_readback=False, plan_strategy="per_run_row_ids_only",
                   task_acquisition="static_grid_stride", floating_point_atomic=False,
                   consumer_grid_blocks=grid, consumer_grid_limit=cfg["grid_blocks"],
                   consumer_rounds_capacity=triton.cdiv(capacity, grid) if grid else 0,
                   initialization="queue_counter_only", output_conversion="final_store",
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
                   output_buffer_identity="out" if out is not None else "allocated")


@triton.jit
def cooperative_row_producer_kernel(A, I, P, X, Y, COUNT, ROWS, M, XS, YS,
                                     R: tl.constexpr, V: tl.constexpr, L: tl.constexpr,
                                     COMPLEX: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R).to(tl.int64)
    valid = row < M
    start = tl.load(P + row, valid, 0).to(tl.int64)
    stop = tl.load(P + row + 1, valid, 0).to(tl.int64)
    queued = valid & (stop - start > L)
    flags = queued.to(tl.int32)
    count = tl.sum(flags, 0)
    if count > 0:
        first = tl.atomic_add(COUNT, count, sem="relaxed").to(tl.int64)
        slots = first + tl.cumsum(flags, 0).to(tl.int64) - 1
        tl.store(ROWS + slots, row, queued)
    ordinary = valid & ~queued
    length = tl.max(tl.where(ordinary, stop - start, 0), 0)
    lane = tl.arange(0, V).to(tl.int64)
    re = tl.zeros((R, V), ACC)
    im = tl.zeros((R, V), ACC)
    for base in range(0, length, V):
        pos = start[:, None] + base + lane[None, :]
        pr, pi = _short_row_product(A, I, X, pos, ordinary[:, None] & (pos < stop[:, None]),
                                     XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    target = row * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.store(Y + 2 * target, tl.sum(re, 1), ordinary)
        tl.store(Y + 2 * target + 1, tl.sum(im, 1), ordinary)
    else:
        tl.store(Y + target, tl.sum(re, 1), ordinary)


@triton.jit
def cooperative_row_consumer_kernel(A, I, P, X, COUNT, ROWS, PARTIAL, XS,
                                     K: tl.constexpr, PARTS: tl.constexpr,
                                     COMPLEX: tl.constexpr, ACC: tl.constexpr):
    slot = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    part = tl.program_id(1).to(tl.int64)
    count = tl.load(COUNT).to(tl.int64)
    lane = tl.arange(0, K).to(tl.int64)
    while slot < count:
        row = tl.load(ROWS + slot).to(tl.int64)
        start = tl.load(P + row).to(tl.int64)
        stop = tl.load(P + row + 1).to(tl.int64)
        # Divide K-sized chunks into balanced, contiguous ranges. Even empty
        # ranges write zero to their exclusive slot before the finish launch.
        chunks = (stop - start + K - 1) // K
        begin = start + ((chunks * part) // PARTS) * K
        end = tl.minimum(stop, start + ((chunks * (part + 1)) // PARTS) * K)
        re = tl.zeros((K,), ACC)
        im = tl.zeros((K,), ACC)
        for base in range(begin, end, K):
            pos = base + lane
            pr, pi = _short_row_product(A, I, X, pos, pos < end, XS, COMPLEX, ACC)
            re += pr
            if COMPLEX:
                im += pi
        target = slot * PARTS + part
        if COMPLEX:
            tl.store(PARTIAL + 2 * target, tl.sum(re, 0))
            tl.store(PARTIAL + 2 * target + 1, tl.sum(im, 0))
        else:
            tl.store(PARTIAL + target, tl.sum(re, 0))
        slot += stride


@triton.jit
def cooperative_row_finish_kernel(COUNT, ROWS, PARTIAL, Y, YS,
                                   PARTS: tl.constexpr, COMPLEX: tl.constexpr, ACC: tl.constexpr):
    slot = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    count = tl.load(COUNT).to(tl.int64)
    part = tl.arange(0, PARTS).to(tl.int64)
    while slot < count:
        row = tl.load(ROWS + slot).to(tl.int64)
        source = slot * PARTS + part
        target = row * tl.cast(YS, tl.int64)
        if COMPLEX:
            re = tl.load(PARTIAL + 2 * source).to(ACC)
            im = tl.load(PARTIAL + 2 * source + 1).to(ACC)
            tl.store(Y + 2 * target, tl.sum(re, 0))
            tl.store(Y + 2 * target + 1, tl.sum(im, 0))
        else:
            re = tl.load(PARTIAL + source).to(ACC)
            tl.store(Y + target, tl.sum(re, 0))
        slot += stride


def run_longrow_cooperative(prepared, x, out, timing, phase, *, cuda_output_only=False):
    from ._spmv_csr_config import cooperative_queue_capacity

    cfg = prepared.config
    stats = cooperative_queue_capacity(prepared.n_rows, prepared.data.numel(), cfg, prepared.data.dtype)
    capacity, parts = stats["row_queue_capacity"], cfg["cooperative_parts"]
    grid = min(capacity, cfg["grid_blocks"])
    complex_input = prepared.data.is_complex()
    fp64 = prepared.data.dtype in (torch.float32, torch.float64, torch.complex128)
    component = torch.float64 if fp64 else torch.float32
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def initialize():
        return (prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg(),
                torch.zeros(1, dtype=torch.int32, device=x.device),
                torch.empty(capacity, dtype=torch.int64, device=x.device),
                torch.empty(capacity * parts * (2 if complex_input else 1), dtype=component, device=x.device))
    (data, vector, count, rows, partial), init_ms = phase(initialize, timing)
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    common = dict(COMPLEX=complex_input, ACC=tl.float64 if fp64 else tl.float32,
                  num_stages=cfg["num_stages"], enable_fp_fusion=False)
    def produce():
        if prepared.n_rows:
            launch_grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_program"]),)
            invoke = (cooperative_row_producer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("producer", cooperative_row_producer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                count, rows, prepared.n_rows, vector.stride(0), y.stride(0),
                R=cfg["rows_per_program"], V=cfg["lanes_per_row"], L=cfg["long_row_threshold"],
                num_warps=cfg["producer_num_warps"], **common)
    _, producer_ms = phase(produce, timing)
    def consume():
        if grid:
            invoke = (cooperative_row_consumer_kernel[(grid, parts)] if cache is None else
                      cache.bind_stage("consumer", cooperative_row_consumer_kernel, (grid, parts)))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), count, rows,
                partial, vector.stride(0), K=cfg["block_nnz"], PARTS=parts,
                num_warps=cfg["num_warps"], **common)
    _, consumer_ms = phase(consume, timing)
    def finish():
        if grid:
            invoke = (cooperative_row_finish_kernel[(grid,)] if cache is None else
                      cache.bind_stage("finish", cooperative_row_finish_kernel, (grid,)))
            invoke(
                count, rows, partial, view(y), y.stride(0), PARTS=parts,
                num_warps=cfg["producer_num_warps"], **common)
    _, finish_ms = phase(finish, timing)
    if cuda_output_only:
        return y
    return y, dict(stats, process_cpu_ms=0.0, process_gpu_ms=init_ms,
                   compute_ms=producer_ms + consumer_ms + finish_ms if timing else None,
                   init_ms=init_ms, producer_ms=producer_ms, consumer_ms=consumer_ms, finish_ms=finish_ms,
                   fused_plan_compute_ms=producer_ms, queue_count_readback=False,
                   plan_strategy="per_run_row_ids_fixed_parts", task_acquisition="static_grid_stride_parts",
                   floating_point_atomic=False, cooperative_parts=parts, row_grid_blocks=grid,
                   consumer_grid_blocks=grid * parts, consumer_grid_limit=cfg["grid_blocks"] * parts,
                   consumer_rounds_capacity=triton.cdiv(capacity, grid) if grid else 0,
                   initialization="queue_counter_only", output_conversion="final_store",
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
                   output_buffer_identity="out" if out is not None else "allocated")


@triton.jit
def three_tier_producer_kernel(A, I, P, X, Y, COUNTS, MEDIUM, LONG, M, XS, YS,
                              R: tl.constexpr, S: tl.constexpr, L: tl.constexpr,
                              COMPLEX: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R).to(tl.int64)
    valid = row < M
    start = tl.load(P + row, valid, 0).to(tl.int64)
    stop = tl.load(P + row + 1, valid, 0).to(tl.int64)
    length = stop - start
    short = valid & (length <= S)
    medium = valid & (length > S) & (length <= L)
    long = valid & (length > L)
    medium_flags = medium.to(tl.int32)
    medium_count = tl.sum(medium_flags, 0)
    if medium_count > 0:
        medium_base = tl.atomic_add(COUNTS, medium_count, sem="relaxed").to(tl.int64)
        medium_slot = medium_base + tl.cumsum(medium_flags, 0).to(tl.int64) - 1
        tl.store(MEDIUM + medium_slot, row, medium)
    long_flags = long.to(tl.int32)
    long_count = tl.sum(long_flags, 0)
    if long_count > 0:
        long_base = tl.atomic_add(COUNTS + 1, long_count, sem="relaxed").to(tl.int64)
        long_slot = long_base + tl.cumsum(long_flags, 0).to(tl.int64) - 1
        tl.store(LONG + long_slot, row, long)
    steps = tl.max(tl.where(short, length, 0), 0)
    re = tl.zeros((R,), ACC)
    im = tl.zeros((R,), ACC)
    for step in range(steps):
        pos = start + step
        pr, pi = _short_row_product(A, I, X, pos, short & (pos < stop), XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    target = row * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.store(Y + 2 * target, re, short)
        tl.store(Y + 2 * target + 1, im, short)
    else:
        tl.store(Y + target, re, short)


def run_three_tier_queue(prepared, x, out, timing, phase, *, cuda_output_only=False):
    from ._spmv_csr_config import three_tier_queue_capacity

    cfg = prepared.config
    stats = three_tier_queue_capacity(prepared.n_rows, prepared.data.numel(), cfg, prepared.data.dtype)
    medium_capacity, long_capacity = stats["medium_queue_capacity"], stats["long_queue_capacity"]
    parts = cfg["cooperative_parts"]
    long_grid = min(long_capacity, cfg["long_grid_blocks"])
    complex_input = prepared.data.is_complex()
    fp64 = prepared.data.dtype in (torch.float32, torch.float64, torch.complex128)
    component = torch.float64 if fp64 else torch.float32
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def initialize():
        return (prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg(),
                torch.zeros(2, dtype=torch.int32, device=x.device),
                torch.empty(medium_capacity, dtype=torch.int64, device=x.device),
                torch.empty(long_capacity, dtype=torch.int64, device=x.device),
                torch.empty(long_capacity * parts * (2 if complex_input else 1), dtype=component, device=x.device))
    (data, vector, counts, medium_rows, long_rows, partial), init_ms = phase(initialize, timing)
    long_count = counts[1:]
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    common = dict(COMPLEX=complex_input, ACC=tl.float64 if fp64 else tl.float32,
                  num_stages=cfg["num_stages"], enable_fp_fusion=False)
    def produce():
        if prepared.n_rows:
            launch_grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_program"]),)
            invoke = (three_tier_producer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("producer", three_tier_producer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counts, medium_rows, long_rows, prepared.n_rows, vector.stride(0), y.stride(0),
                R=cfg["rows_per_program"], S=cfg["short_row_threshold"], L=cfg["long_row_threshold"],
                num_warps=cfg["producer_num_warps"], **common)
    _, producer_ms = phase(produce, timing)
    # Reuse unchanged whole-row and exclusive-part mathematical kernels. This
    # route never invokes an old run function or inherits another route's plan.
    def medium_compute():
        if medium_capacity:
            invoke = (short_rowqueue_vector_kernel[(medium_capacity,)] if cache is None else
                      cache.bind_stage("medium_consumer", short_rowqueue_vector_kernel, (medium_capacity,)))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counts, medium_rows, vector.stride(0), y.stride(0), K=cfg["block_nnz"],
                num_warps=cfg["num_warps"], **common)
    _, medium_ms = phase(medium_compute, timing)
    def long_compute():
        if long_grid:
            invoke = (cooperative_row_consumer_kernel[(long_grid, parts)] if cache is None else
                      cache.bind_stage("long_consumer", cooperative_row_consumer_kernel, (long_grid, parts)))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), long_count,
                long_rows, partial, vector.stride(0), K=cfg["block_nnz"], PARTS=parts,
                num_warps=cfg["num_warps"], **common)
    _, long_ms = phase(long_compute, timing)
    def finish():
        if long_grid:
            invoke = (cooperative_row_finish_kernel[(long_grid,)] if cache is None else
                      cache.bind_stage("finish", cooperative_row_finish_kernel, (long_grid,)))
            invoke(
                long_count, long_rows, partial, view(y), y.stride(0), PARTS=parts,
                num_warps=cfg["producer_num_warps"], **common)
    _, finish_ms = phase(finish, timing)
    if cuda_output_only:
        return y
    return y, dict(stats, process_cpu_ms=0.0, process_gpu_ms=init_ms,
                   compute_ms=producer_ms + medium_ms + long_ms + finish_ms if timing else None,
                   init_ms=init_ms, producer_ms=producer_ms,
                   medium_consumer_ms=medium_ms, long_consumer_ms=long_ms,
                   consumer_ms=medium_ms + long_ms if timing else None, finish_ms=finish_ms,
                   fused_plan_compute_ms=producer_ms, queue_count_readback=False,
                   plan_strategy="per_run_three_tier_row_ids", floating_point_atomic=False,
                   task_acquisition="medium_capacity_grid_long_fixed_parts", cooperative_parts=parts,
                   medium_grid_blocks=medium_capacity, long_row_grid_blocks=long_grid,
                   long_consumer_grid_blocks=long_grid * parts,
                   initialization="two_queue_counters_only", output_conversion="final_store",
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   output_buffer_identity="out" if out is not None else "allocated")


def run_three_tier_bounded(prepared, x, out, timing, phase, *, cuda_output_only=False):
    from ._spmv_csr_config import three_tier_queue_capacity

    # Independent schedule: only medium rows use a bounded grid; long rows
    # retain exclusive fixed-part cooperation. No host count readback.
    cfg = prepared.config
    stats = three_tier_queue_capacity(prepared.n_rows, prepared.data.numel(), cfg, prepared.data.dtype)
    medium_capacity, long_capacity = stats["medium_queue_capacity"], stats["long_queue_capacity"]
    medium_grid = min(medium_capacity, cfg["medium_grid_blocks"])
    parts = cfg["cooperative_parts"]
    long_grid = min(long_capacity, cfg["long_grid_blocks"])
    complex_input = prepared.data.is_complex()
    fp64 = prepared.data.dtype in (torch.float32, torch.float64, torch.complex128)
    component = torch.float64 if fp64 else torch.float32
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def initialize():
        return (prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg(),
                torch.zeros(2, dtype=torch.int32, device=x.device),
                torch.empty(medium_capacity, dtype=torch.int64, device=x.device),
                torch.empty(long_capacity, dtype=torch.int64, device=x.device),
                torch.empty(long_capacity * parts * (2 if complex_input else 1), dtype=component, device=x.device))
    (data, vector, counts, medium_rows, long_rows, partial), init_ms = phase(initialize, timing)
    long_count = counts[1:]
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    common = dict(COMPLEX=complex_input, ACC=tl.float64 if fp64 else tl.float32,
                  num_stages=cfg["num_stages"], enable_fp_fusion=False)
    def produce():
        if prepared.n_rows:
            launch_grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_program"]),)
            invoke = (three_tier_producer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("producer", three_tier_producer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counts, medium_rows, long_rows, prepared.n_rows, vector.stride(0), y.stride(0),
                R=cfg["rows_per_program"], S=cfg["short_row_threshold"], L=cfg["long_row_threshold"],
                num_warps=cfg["producer_num_warps"], **common)
    _, producer_ms = phase(produce, timing)
    # Reuse unchanged whole-row and exclusive-part mathematical kernels. This
    # route never invokes an old run function or inherits another route's plan.
    def medium_compute():
        if medium_grid:
            invoke = (short_rowqueue_strided_vector_kernel[(medium_grid,)] if cache is None else
                      cache.bind_stage("medium_consumer", short_rowqueue_strided_vector_kernel, (medium_grid,)))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counts, medium_rows, vector.stride(0), y.stride(0), K=cfg["block_nnz"],
                num_warps=cfg["num_warps"], **common)
    _, medium_ms = phase(medium_compute, timing)
    def long_compute():
        if long_grid:
            invoke = (cooperative_row_consumer_kernel[(long_grid, parts)] if cache is None else
                      cache.bind_stage("long_consumer", cooperative_row_consumer_kernel, (long_grid, parts)))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), long_count,
                long_rows, partial, vector.stride(0), K=cfg["block_nnz"], PARTS=parts,
                num_warps=cfg["num_warps"], **common)
    _, long_ms = phase(long_compute, timing)
    def finish():
        if long_grid:
            invoke = (cooperative_row_finish_kernel[(long_grid,)] if cache is None else
                      cache.bind_stage("finish", cooperative_row_finish_kernel, (long_grid,)))
            invoke(
                long_count, long_rows, partial, view(y), y.stride(0), PARTS=parts,
                num_warps=cfg["producer_num_warps"], **common)
    _, finish_ms = phase(finish, timing)
    if cuda_output_only:
        return y
    return y, dict(stats, process_cpu_ms=0.0, process_gpu_ms=init_ms,
                   compute_ms=producer_ms + medium_ms + long_ms + finish_ms if timing else None,
                   init_ms=init_ms, producer_ms=producer_ms,
                   medium_consumer_ms=medium_ms, long_consumer_ms=long_ms,
                   consumer_ms=medium_ms + long_ms if timing else None, finish_ms=finish_ms,
                   fused_plan_compute_ms=producer_ms, queue_count_readback=False,
                   plan_strategy="per_run_three_tier_row_ids", floating_point_atomic=False,
                   task_acquisition="medium_bounded_grid_stride_long_fixed_parts", cooperative_parts=parts,
                   medium_grid_blocks=medium_grid, medium_grid_limit=cfg["medium_grid_blocks"],
                   medium_rounds_capacity=triton.cdiv(medium_capacity, medium_grid) if medium_grid else 0,
                   long_row_grid_blocks=long_grid,
                   long_consumer_grid_blocks=long_grid * parts,
                   initialization="two_queue_counters_only", output_conversion="final_store",
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   output_buffer_identity="out" if out is not None else "allocated")


@triton.jit
def _ticket_exclusive_part(A, I, P, X, ROWS, PARTIAL, TASK, XS,
                           K: tl.constexpr, PARTS: tl.constexpr,
                           COMPLEX: tl.constexpr, ACC: tl.constexpr):
    slot = TASK // PARTS
    part = TASK % PARTS
    row = tl.load(ROWS + slot).to(tl.int64)
    start = tl.load(P + row).to(tl.int64)
    stop = tl.load(P + row + 1).to(tl.int64)
    chunks = (stop - start + K - 1) // K
    begin = start + ((chunks * part) // PARTS) * K
    end = tl.minimum(stop, start + ((chunks * (part + 1)) // PARTS) * K)
    lane = tl.arange(0, K).to(tl.int64)
    re = tl.zeros((K,), ACC)
    im = tl.zeros((K,), ACC)
    for base in range(begin, end, K):
        pos = base + lane
        pr, pi = _short_row_product(A, I, X, pos, pos < end, XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    # Empty parts still write zero; finish never reads uninitialized valid slots.
    if COMPLEX:
        tl.store(PARTIAL + 2 * TASK, tl.sum(re, 0))
        tl.store(PARTIAL + 2 * TASK + 1, tl.sum(im, 0))
    else:
        tl.store(PARTIAL + TASK, tl.sum(re, 0))


@triton.jit
def three_tier_ticket_consumer_kernel(A, I, P, X, COUNTS, ROWS, PARTIAL, XS,
                                       WORKERS: tl.constexpr, BATCH: tl.constexpr,
                                       STATIC: tl.constexpr, K: tl.constexpr,
                                       PARTS: tl.constexpr, COMPLEX: tl.constexpr,
                                       ACC: tl.constexpr):
    total = tl.load(COUNTS + 1).to(tl.int64) * PARTS
    task = tl.program_id(0).to(tl.int64)
    if STATIC:
        while task < total:
            _ticket_exclusive_part(A, I, P, X, ROWS, PARTIAL, task, XS, K, PARTS, COMPLEX, ACC)
            task += WORKERS
    else:
        # Static first wave avoids initial contention. T <= W needs no atomic.
        if task < total:
            _ticket_exclusive_part(A, I, P, X, ROWS, PARTIAL, task, XS, K, PARTS, COMPLEX, ACC)
        if total > WORKERS:
            first = WORKERS + tl.atomic_add(COUNTS + 2, BATCH, sem="relaxed", scope="gpu").to(tl.int64)
            while first < total:
                for offset in tl.static_range(0, BATCH):
                    current = first + offset
                    if current < total:
                        _ticket_exclusive_part(A, I, P, X, ROWS, PARTIAL, current, XS, K, PARTS, COMPLEX, ACC)
                first = WORKERS + tl.atomic_add(COUNTS + 2, BATCH, sem="relaxed", scope="gpu").to(tl.int64)


@triton.jit
def three_tier_fused_static_consumer_kernel(A, I, P, X, Y, COUNTS, MEDIUM, LONG, PARTIAL,
                                             XS, YS, GM: tl.constexpr, WORKERS: tl.constexpr,
                                             K: tl.constexpr, PARTS: tl.constexpr,
                                             COMPLEX: tl.constexpr, ACC: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    if pid < GM:
        slot = pid
        count = tl.load(COUNTS).to(tl.int64)
        lane = tl.arange(0, K).to(tl.int64)
        while slot < count:
            row = tl.load(MEDIUM + slot).to(tl.int64)
            start = tl.load(P + row).to(tl.int64)
            stop = tl.load(P + row + 1).to(tl.int64)
            re = tl.zeros((K,), ACC)
            im = tl.zeros((K,), ACC)
            for base in range(start, stop, K):
                pos = base + lane
                pr, pi = _short_row_product(A, I, X, pos, pos < stop, XS, COMPLEX, ACC)
                re += pr
                if COMPLEX:
                    im += pi
            target = row * tl.cast(YS, tl.int64)
            if COMPLEX:
                tl.store(Y + 2 * target, tl.sum(re, 0))
                tl.store(Y + 2 * target + 1, tl.sum(im, 0))
            else:
                tl.store(Y + target, tl.sum(re, 0))
            # Each domain uses its own stride, never the combined grid size.
            slot += GM
    else:
        task = pid - GM
        total = tl.load(COUNTS + 1).to(tl.int64) * PARTS
        while task < total:
            _ticket_exclusive_part(A, I, P, X, LONG, PARTIAL, task, XS, K, PARTS, COMPLEX, ACC)
            task += WORKERS


def run_three_tier_fused_static(prepared, x, out, timing, phase, *, cuda_output_only=False):
    from ._spmv_csr_config import fused_static_queue_capacity

    cfg = prepared.config
    stats = fused_static_queue_capacity(prepared.n_rows, prepared.data.numel(), cfg, prepared.data.dtype)
    medium_capacity, long_capacity = stats["medium_queue_capacity"], stats["long_queue_capacity"]
    medium_grid = min(medium_capacity, cfg["medium_grid_blocks"])
    parts = cfg["cooperative_parts"]
    long_grid = min(long_capacity, cfg["long_grid_blocks"])
    workers = stats["long_worker_programs"]
    complex_input = prepared.data.is_complex()
    fp64 = prepared.data.dtype in (torch.float32, torch.float64, torch.complex128)
    component = torch.float64 if fp64 else torch.float32
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def initialize():
        return (prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg(),
                torch.zeros(3, dtype=torch.int32, device=x.device),
                torch.empty(medium_capacity, dtype=torch.int64, device=x.device),
                torch.empty(long_capacity, dtype=torch.int64, device=x.device),
                torch.empty(long_capacity * parts * (2 if complex_input else 1), dtype=component, device=x.device))
    (data, vector, counts, medium_rows, long_rows, partial), init_ms = phase(initialize, timing)
    long_count = counts[1:2]
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    common = dict(COMPLEX=complex_input, ACC=tl.float64 if fp64 else tl.float32,
                  num_stages=cfg["num_stages"], enable_fp_fusion=False)
    def produce():
        if prepared.n_rows:
            launch_grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_program"]),)
            invoke = (three_tier_producer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("producer", three_tier_producer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counts, medium_rows, long_rows, prepared.n_rows, vector.stride(0), y.stride(0),
                R=cfg["rows_per_program"], S=cfg["short_row_threshold"], L=cfg["long_row_threshold"],
                num_warps=cfg["producer_num_warps"], **common)
    _, producer_ms = phase(produce, timing)
    def consume():
        if medium_grid + workers:
            launch_grid = (medium_grid + workers,)
            invoke = (three_tier_fused_static_consumer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("consumer", three_tier_fused_static_consumer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counts, medium_rows, long_rows, partial, vector.stride(0), y.stride(0),
                GM=medium_grid, WORKERS=workers, K=cfg["block_nnz"], PARTS=parts,
                num_warps=cfg["num_warps"], **common)
    _, consumer_ms = phase(consume, timing)
    def finish():
        if long_grid:
            invoke = (cooperative_row_finish_kernel[(long_grid,)] if cache is None else
                      cache.bind_stage("finish", cooperative_row_finish_kernel, (long_grid,)))
            invoke(
                long_count, long_rows, partial, view(y), y.stride(0), PARTS=parts,
                num_warps=cfg["producer_num_warps"], **common)
    _, finish_ms = phase(finish, timing)
    if cuda_output_only:
        return y
    return y, dict(stats, process_cpu_ms=0.0, process_gpu_ms=init_ms,
                   compute_ms=producer_ms + consumer_ms + finish_ms if timing else None,
                   init_ms=init_ms, producer_ms=producer_ms, consumer_ms=consumer_ms,
                   consumer_fused_ms=consumer_ms, medium_consumer_ms=None, long_consumer_ms=None,
                   consumer_timing_scope="joint_medium_long", finish_ms=finish_ms,
                   fused_plan_compute_ms=producer_ms, queue_count_readback=False,
                   plan_strategy="per_run_three_tier_row_ids", floating_point_atomic=False,
                   task_acquisition="partitioned_static_domains", long_schedule="static",
                   cooperative_parts=parts, medium_grid_blocks=medium_grid,
                   medium_grid_limit=cfg["medium_grid_blocks"],
                   medium_rounds_capacity=triton.cdiv(medium_capacity, medium_grid) if medium_grid else 0,
                   long_row_grid_blocks=long_grid, long_consumer_grid_blocks=workers,
                   initialization="two_queue_counters_and_unused_control_slot", output_conversion="final_store",
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   output_buffer_identity="out" if out is not None else "allocated")


@triton.jit
def _diagnostic_part_chunks(P, ROWS, TASK, K: tl.constexpr, PARTS: tl.constexpr):
    row = tl.load(ROWS + TASK // PARTS).to(tl.int64)
    length = tl.load(P + row + 1).to(tl.int64) - tl.load(P + row).to(tl.int64)
    chunks = (length + K - 1) // K
    part = TASK % PARTS
    return chunks * (part + 1) // PARTS - chunks * part // PARTS


@triton.jit
def three_tier_ticket_trace_kernel(A, I, P, X, COUNTS, ROWS, PARTIAL, XS, TRACE,
                                    WORKERS: tl.constexpr, BATCH: tl.constexpr,
                                    STATIC: tl.constexpr, K: tl.constexpr, PARTS: tl.constexpr,
                                    COMPLEX: tl.constexpr, ACC: tl.constexpr):
    """Instrumented diagnostic only; never launched by the normal run route."""
    total = tl.load(COUNTS + 1).to(tl.int64) * PARTS
    pid = tl.program_id(0).to(tl.int64)
    task = pid
    done = tl.full((), 0, tl.int64)
    work = tl.full((), 0, tl.int64)
    maximum = tl.full((), 0, tl.int64)
    claims = tl.full((), 0, tl.int64)
    first_work = tl.full((), 0, tl.int64)
    if STATIC:
        while task < total:
            _ticket_exclusive_part(A, I, P, X, ROWS, PARTIAL, task, XS, K, PARTS, COMPLEX, ACC)
            chunks = _diagnostic_part_chunks(P, ROWS, task, K, PARTS)
            first_work += tl.where(task == pid, chunks, 0)
            done += 1
            work += chunks
            maximum = tl.maximum(maximum, chunks)
            task += WORKERS
    else:
        if task < total:
            _ticket_exclusive_part(A, I, P, X, ROWS, PARTIAL, task, XS, K, PARTS, COMPLEX, ACC)
            chunks = _diagnostic_part_chunks(P, ROWS, task, K, PARTS)
            first_work = chunks
            done += 1
            work += chunks
            maximum = tl.maximum(maximum, chunks)
        if total > WORKERS:
            first = WORKERS + tl.atomic_add(COUNTS + 2, BATCH, sem="relaxed", scope="gpu").to(tl.int64)
            claims += 1
            while first < total:
                for offset in tl.static_range(0, BATCH):
                    current = first + offset
                    if current < total:
                        _ticket_exclusive_part(A, I, P, X, ROWS, PARTIAL, current, XS, K, PARTS, COMPLEX, ACC)
                        chunks = _diagnostic_part_chunks(P, ROWS, current, K, PARTS)
                        done += 1
                        work += chunks
                        maximum = tl.maximum(maximum, chunks)
                first = WORKERS + tl.atomic_add(COUNTS + 2, BATCH, sem="relaxed", scope="gpu").to(tl.int64)
                claims += 1
    tl.store(TRACE + 6 * pid, done)
    tl.store(TRACE + 6 * pid + 1, work)
    tl.store(TRACE + 6 * pid + 2, maximum)
    tl.store(TRACE + 6 * pid + 3, claims)
    tl.store(TRACE + 6 * pid + 4, first_work)
    tl.store(TRACE + 6 * pid + 5, work - first_work)


def run_three_tier_ticket(prepared, x, out, timing, phase, *, cuda_output_only=False):
    from ._spmv_csr_config import ticket_queue_capacity

    cfg = prepared.config
    stats = ticket_queue_capacity(prepared.n_rows, prepared.data.numel(), cfg, prepared.data.dtype)
    medium_capacity, long_capacity = stats["medium_queue_capacity"], stats["long_queue_capacity"]
    medium_grid = min(medium_capacity, cfg["medium_grid_blocks"])
    parts = cfg["cooperative_parts"]
    long_grid = min(long_capacity, cfg["long_grid_blocks"])
    workers = stats["long_worker_programs"]
    complex_input = prepared.data.is_complex()
    fp64 = prepared.data.dtype in (torch.float32, torch.float64, torch.complex128)
    component = torch.float64 if fp64 else torch.float32
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def initialize():
        return (prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg(),
                torch.zeros(3, dtype=torch.int32, device=x.device),
                torch.empty(medium_capacity, dtype=torch.int64, device=x.device),
                torch.empty(long_capacity, dtype=torch.int64, device=x.device),
                torch.empty(long_capacity * parts * (2 if complex_input else 1), dtype=component, device=x.device))
    (data, vector, counts, medium_rows, long_rows, partial), init_ms = phase(initialize, timing)
    long_count = counts[1:2]
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    common = dict(COMPLEX=complex_input, ACC=tl.float64 if fp64 else tl.float32,
                  num_stages=cfg["num_stages"], enable_fp_fusion=False)
    def produce():
        if prepared.n_rows:
            launch_grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_program"]),)
            invoke = (three_tier_producer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("producer", three_tier_producer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counts, medium_rows, long_rows, prepared.n_rows, vector.stride(0), y.stride(0),
                R=cfg["rows_per_program"], S=cfg["short_row_threshold"], L=cfg["long_row_threshold"],
                num_warps=cfg["producer_num_warps"], **common)
    _, producer_ms = phase(produce, timing)
    def medium_compute():
        if medium_grid:
            invoke = (short_rowqueue_strided_vector_kernel[(medium_grid,)] if cache is None else
                      cache.bind_stage("medium_consumer", short_rowqueue_strided_vector_kernel, (medium_grid,)))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counts, medium_rows, vector.stride(0), y.stride(0), K=cfg["block_nnz"],
                num_warps=cfg["num_warps"], **common)
    _, medium_ms = phase(medium_compute, timing)
    def long_compute():
        if workers:
            invoke = (three_tier_ticket_consumer_kernel[(workers,)] if cache is None else
                      cache.bind_stage("long_consumer", three_tier_ticket_consumer_kernel, (workers,)))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), counts,
                long_rows, partial, vector.stride(0), WORKERS=workers, BATCH=cfg["ticket_batch"],
                STATIC=cfg["long_schedule"] == "static", K=cfg["block_nnz"], PARTS=parts,
                num_warps=cfg["num_warps"], **common)
    _, long_ms = phase(long_compute, timing)
    def finish():
        if long_grid:
            invoke = (cooperative_row_finish_kernel[(long_grid,)] if cache is None else
                      cache.bind_stage("finish", cooperative_row_finish_kernel, (long_grid,)))
            invoke(
                long_count, long_rows, partial, view(y), y.stride(0), PARTS=parts,
                num_warps=cfg["producer_num_warps"], **common)
    _, finish_ms = phase(finish, timing)
    if cuda_output_only:
        return y
    return y, dict(stats, process_cpu_ms=0.0, process_gpu_ms=init_ms,
                   compute_ms=producer_ms + medium_ms + long_ms + finish_ms if timing else None,
                   init_ms=init_ms, producer_ms=producer_ms,
                   medium_consumer_ms=medium_ms, long_consumer_ms=long_ms,
                   consumer_ms=medium_ms + long_ms if timing else None, finish_ms=finish_ms,
                   fused_plan_compute_ms=producer_ms, queue_count_readback=False,
                   plan_strategy="per_run_three_tier_row_ids", floating_point_atomic=False,
                   task_acquisition="static_flat_parts" if cfg["long_schedule"] == "static" else "static_first_wave_ticket_remaining",
                   long_schedule=cfg["long_schedule"], ticket_batch=cfg["ticket_batch"], cooperative_parts=parts,
                   medium_grid_blocks=medium_grid, medium_grid_limit=cfg["medium_grid_blocks"],
                   medium_rounds_capacity=triton.cdiv(medium_capacity, medium_grid) if medium_grid else 0,
                   long_row_grid_blocks=long_grid, long_consumer_grid_blocks=workers,
                   initialization="two_queue_counters_and_ticket", output_conversion="final_store",
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   output_buffer_identity="out" if out is not None else "allocated")


@triton.jit
def longrow_grid_consumer_kernel(A, I, X, COUNTERS, JOB_SLOT, JOB_START, JOB_END,
                                 PARTIAL, XS, K: tl.constexpr, COMPLEX: tl.constexpr,
                                 ACC: tl.constexpr):
    job = tl.program_id(0).to(tl.int64)
    count = tl.load(COUNTERS + 1).to(tl.int64)
    if job < count:
        slot = tl.load(JOB_SLOT + job)
        start, end = tl.load(JOB_START + job), tl.load(JOB_END + job)
        lane = tl.arange(0, K).to(tl.int64)
        re, im = tl.zeros((K,), ACC), tl.zeros((K,), ACC)
        for base in range(start, end, K):
            pos = base + lane
            pr, pi = _short_row_product(A, I, X, pos, pos < end, XS, COMPLEX, ACC)
            re += pr
            if COMPLEX:
                im += pi
        if COMPLEX:
            tl.atomic_add(PARTIAL + 2 * slot, tl.sum(re, 0), sem="relaxed")
            tl.atomic_add(PARTIAL + 2 * slot + 1, tl.sum(im, 0), sem="relaxed")
        else:
            tl.atomic_add(PARTIAL + slot, tl.sum(re, 0), sem="relaxed")


def run_longrow_grid(prepared, x, out, timing, phase, *, cuda_output_only=False):
    from ._spmv_csr_config import longrow_queue_capacity

    cfg = prepared.config
    complex_input = prepared.data.is_complex()
    dtype = torch.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else torch.float32
    channels = 2 if complex_input else 1
    # Reuse the queue's conservative capacity validation, without a worker knob.
    stats = longrow_queue_capacity(prepared.n_rows, prepared.data.numel(), dict(cfg, worker_programs=1),
                                  8 if dtype == torch.float64 else 4, channels)
    capacity, jobs = stats["long_row_capacity"], stats["job_capacity"]
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def initialize():
        counters = torch.zeros(3, dtype=torch.int32, device=x.device)
        owners = torch.empty(capacity, dtype=torch.int64, device=x.device)
        descriptors = tuple(torch.empty(jobs, dtype=torch.int64, device=x.device) for _ in range(3))
        partial = torch.zeros(capacity * channels, dtype=dtype, device=x.device)
        return prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg(), counters, owners, descriptors, partial
    (data, vector, counters, owners, descriptors, partial), init_ms = phase(initialize, timing)
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    common = dict(COMPLEX=complex_input, ACC=tl.float64 if dtype == torch.float64 else tl.float32,
                  num_stages=cfg["num_stages"], enable_fp_fusion=False)
    def produce():
        if prepared.n_rows:
            launch_grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_program"]),)
            invoke = (longrow_producer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("producer", longrow_producer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counters, owners, *descriptors, prepared.n_rows, vector.stride(0), y.stride(0),
                R=cfg["rows_per_program"], K=cfg["short_block_nnz"], L=cfg["long_row_threshold"],
                S=cfg["segment_nnz"], num_warps=cfg["producer_num_warps"], **common)
    _, producer_ms = phase(produce, timing)
    def consume():
        if jobs:
            invoke = (longrow_grid_consumer_kernel[(jobs,)] if cache is None else
                      cache.bind_stage("consumer", longrow_grid_consumer_kernel, (jobs,)))
            invoke(
                view(data), prepared.kernel_indices, view(vector), counters, *descriptors, partial,
                vector.stride(0), K=cfg["block_nnz"], num_warps=cfg["num_warps"], **common)
    _, consumer_ms = phase(consume, timing)
    def finish():
        if capacity:
            launch_grid = (triton.cdiv(capacity, 128),)
            invoke = (longrow_finish_kernel[launch_grid] if cache is None else
                      cache.bind_stage("finish", longrow_finish_kernel, launch_grid))
            invoke(
                counters, owners, partial, view(y), y.stride(0), B=128, COMPLEX=complex_input,
                num_warps=cfg["num_warps"], num_stages=1)
    _, finish_ms = phase(finish, timing)
    if cuda_output_only:
        return y
    return y, dict(stats, process_cpu_ms=0.0, process_gpu_ms=init_ms,
                   compute_ms=producer_ms + consumer_ms + finish_ms if timing else None,
                   init_ms=init_ms, producer_ms=producer_ms, consumer_ms=consumer_ms, finish_ms=finish_ms,
                   fused_plan_compute_ms=producer_ms, queue_count_readback=False,
                   grid_capacity=jobs, task_acquisition="static_program_id", plan_strategy="per_run_gpu_longrow_descriptors",
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()), output_buffer_identity="output")

from . import _common


@triton.jit
def row_scalar_tail_reduce_kernel(A, I, P, X, Y, M, XS, YS,
                                  R: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
                                  COMPLEX: tl.constexpr, ACC: tl.constexpr):
    # One program owns all outputs. Prefix and tail partition each row's NNZ.
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R).to(tl.int64)
    valid = row < M
    start = tl.load(P + row, valid, 0).to(tl.int64)
    end = tl.load(P + row + 1, valid, 0).to(tl.int64)
    longest = tl.max(end - start, 0)
    re = tl.zeros((R,), ACC)
    im = tl.zeros((R,), ACC)
    for step in range(tl.minimum(longest, S)):
        pos = start + step
        pr, pi = _short_row_product(A, I, X, pos, valid & (pos < end), XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    if longest > S:
        lane = tl.arange(0, K).to(tl.int64)
        tail_re = tl.zeros((R, K), ACC)
        tail_im = tl.zeros((R, K), ACC)
        for base in range(S, longest, K):
            pos = start[:, None] + base + lane[None, :]
            active = valid[:, None] & (pos < end[:, None])
            pr, pi = _short_row_product(A, I, X, pos, active, XS, COMPLEX, ACC)
            tail_re += pr
            if COMPLEX:
                tail_im += pi
        re += tl.sum(tail_re, 1)
        if COMPLEX:
            im += tl.sum(tail_im, 1)
    yp = row * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.store(Y + 2 * yp, re, valid)
        tl.store(Y + 2 * yp + 1, im, valid)
    else:
        tl.store(Y + yp, re, valid)


@triton.jit
def row_scalar_bound_kernel(A, I, P, X, Y, M, XS, YS,
                            R: tl.constexpr, COMPLEX: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R).to(tl.int64)
    valid = row < M
    start = tl.load(P + row, valid, 0).to(tl.int64)
    end = tl.load(P + row + 1, valid, 0).to(tl.int64)
    steps = tl.max(end - start, 0)
    re = tl.zeros((R,), ACC)
    im = tl.zeros((R,), ACC)
    for step in range(steps):
        pos = start + step
        pr, pi = _short_row_product(A, I, X, pos, valid & (pos < end), XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    yp = row * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.store(Y + 2 * yp, re, valid)
        tl.store(Y + 2 * yp + 1, im, valid)
    else:
        tl.store(Y + yp, re, valid)


@triton.jit
def longrow_producer_kernel(A, I, P, X, Y, COUNTERS, OWNERS, JOB_SLOT, JOB_START,
                            JOB_END, M, XS, YS, R: tl.constexpr, K: tl.constexpr,
                            L: tl.constexpr, S: tl.constexpr,
                            COMPLEX: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R).to(tl.int64)
    valid = row < M
    start = tl.load(P + row, valid, 0).to(tl.int64)
    end = tl.load(P + row + 1, valid, 0).to(tl.int64)
    long = valid & (end - start > L)
    long_flags = long.to(tl.int32)
    count = tl.sum(long_flags, 0)
    if count > 0:
        first_slot = tl.atomic_add(COUNTERS, count, sem="relaxed").to(tl.int64)
        slots = first_slot + tl.cumsum(long_flags, 0).to(tl.int64) - 1
        tl.store(OWNERS + slots, row, long)
        jobs = tl.where(long, tl.cdiv(end - start, S), 0)
        job_prefix = tl.cumsum(jobs, 0)
        first_job = tl.atomic_add(COUNTERS + 1, tl.sum(jobs, 0).to(tl.int32), sem="relaxed").to(tl.int64)
        job_base = first_job + job_prefix - jobs
        # Bounded descriptor tiles: no storage proportional to the longest row in registers.
        lane = tl.arange(0, 32).to(tl.int64)
        for base in range(0, tl.max(jobs, 0), 32):
            j = base + lane
            active = long[:, None] & (j[None, :] < jobs[:, None])
            offset = job_base[:, None] + j[None, :]
            begin = start[:, None] + j[None, :] * S
            tl.store(JOB_SLOT + offset, tl.broadcast_to(slots[:, None], (R, 32)), active)
            tl.store(JOB_START + offset, begin, active)
            tl.store(JOB_END + offset, tl.minimum(begin + S, end[:, None]), active)
    ordinary = valid & ~long
    steps = tl.max(tl.where(ordinary, tl.cdiv(end - start, K), 0), 0)
    lane = tl.arange(0, K).to(tl.int64)
    re = tl.zeros((R, K), ACC)
    im = tl.zeros((R, K), ACC)
    for step in range(steps):
        pos = start[:, None] + step * K + lane[None, :]
        mask = ordinary[:, None] & (pos < end[:, None])
        pr, pi = _short_row_product(A, I, X, pos, mask, XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    yp = row * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.store(Y + 2 * yp, tl.sum(re, 1), ordinary)
        tl.store(Y + 2 * yp + 1, tl.sum(im, 1), ordinary)
    else:
        tl.store(Y + yp, tl.sum(re, 1), ordinary)


@triton.jit
def longrow_consumer_kernel(A, I, X, COUNTERS, JOB_SLOT, JOB_START, JOB_END,
                            PARTIAL, XS, K: tl.constexpr, COMPLEX: tl.constexpr,
                            ACC: tl.constexpr):
    count = tl.load(COUNTERS + 1)
    job = tl.atomic_add(COUNTERS + 2, 1, sem="relaxed")
    lane = tl.arange(0, K).to(tl.int64)
    while job < count:
        slot = tl.load(JOB_SLOT + job.to(tl.int64))
        start = tl.load(JOB_START + job.to(tl.int64))
        end = tl.load(JOB_END + job.to(tl.int64))
        re = tl.zeros((K,), ACC)
        im = tl.zeros((K,), ACC)
        for base in range(start, end, K):
            pos = base + lane
            pr, pi = _short_row_product(A, I, X, pos, pos < end, XS, COMPLEX, ACC)
            re += pr
            if COMPLEX:
                im += pi
        if COMPLEX:
            tl.atomic_add(PARTIAL + 2 * slot, tl.sum(re, 0), sem="relaxed")
            tl.atomic_add(PARTIAL + 2 * slot + 1, tl.sum(im, 0), sem="relaxed")
        else:
            tl.atomic_add(PARTIAL + slot, tl.sum(re, 0), sem="relaxed")
        job = tl.atomic_add(COUNTERS + 2, 1, sem="relaxed")


@triton.jit
def longrow_finish_kernel(COUNTERS, OWNERS, PARTIAL, Y, YS,
                          B: tl.constexpr, COMPLEX: tl.constexpr):
    slot = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B).to(tl.int64)
    valid = slot < tl.load(COUNTERS)
    row = tl.load(OWNERS + slot, valid, 0)
    yp = row * tl.cast(YS, tl.int64)
    if COMPLEX:
        re = tl.load(PARTIAL + 2 * slot, valid, 0)
        im = tl.load(PARTIAL + 2 * slot + 1, valid, 0)
        tl.store(Y + 2 * yp, re, valid)
        tl.store(Y + 2 * yp + 1, im, valid)
    else:
        tl.store(Y + yp, tl.load(PARTIAL + slot, valid, 0), valid)


def run_longrow_queue(prepared, x, out, timing, phase, *, cuda_output_only=False):
    from ._spmv_csr_config import longrow_queue_capacity

    cfg = prepared.config
    complex_input = prepared.data.is_complex()
    dtype = torch.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else torch.float32
    channels = 2 if complex_input else 1
    stats = longrow_queue_capacity(prepared.n_rows, prepared.data.numel(), cfg,
                                  8 if dtype == torch.float64 else 4, channels)
    capacity, jobs = stats["long_row_capacity"], stats["job_capacity"]
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    def initialize():
        data = prepared.data.resolve_conj().resolve_neg()
        vector = x.resolve_conj().resolve_neg()
        counters = torch.zeros(3, dtype=torch.int32, device=x.device)
        owners = torch.empty(capacity, dtype=torch.int64, device=x.device)
        descriptors = tuple(torch.empty(jobs, dtype=torch.int64, device=x.device) for _ in range(3))
        partial = torch.zeros(capacity * channels, dtype=dtype, device=x.device)
        return data, vector, counters, owners, descriptors, partial
    (data, vector, counters, owners, descriptors, partial), process_ms = phase(initialize, timing)
    view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
    cache = None if timing else getattr(prepared, "_cuda_launch", None)
    common = dict(COMPLEX=complex_input, ACC=tl.float64 if dtype == torch.float64 else tl.float32,
                  num_stages=cfg["num_stages"], enable_fp_fusion=False)
    def produce():
        if prepared.n_rows:
            launch_grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_program"]),)
            invoke = (longrow_producer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("producer", longrow_producer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(y),
                counters, owners, *descriptors, prepared.n_rows, vector.stride(0), y.stride(0),
                R=cfg["rows_per_program"], K=cfg["short_block_nnz"],
                L=cfg["long_row_threshold"], S=cfg["segment_nnz"],
                num_warps=cfg["producer_num_warps"], **common)
    _, fused_ms = phase(produce, timing)
    def consume():
        if capacity:
            launch_grid = (cfg["worker_programs"],)
            invoke = (longrow_consumer_kernel[launch_grid] if cache is None else
                      cache.bind_stage("consumer", longrow_consumer_kernel, launch_grid))
            invoke(
                view(data), prepared.kernel_indices, view(vector), counters, *descriptors,
                partial, vector.stride(0), K=cfg["block_nnz"], num_warps=cfg["num_warps"], **common)
    def finish():
        if capacity:
            launch_grid = (triton.cdiv(capacity, 128),)
            invoke = (longrow_finish_kernel[launch_grid] if cache is None else
                      cache.bind_stage("finish", longrow_finish_kernel, launch_grid))
            invoke(
                counters, owners, partial, view(y), y.stride(0), B=128, COMPLEX=complex_input,
                num_warps=cfg["num_warps"], num_stages=1)
    _, consumer_ms = phase(consume, timing)
    _, finish_ms = phase(finish, timing)
    if cuda_output_only:
        return y
    return y, dict(stats, process_cpu_ms=0.0, process_gpu_ms=process_ms,
                   compute_ms=(fused_ms + consumer_ms + finish_ms) if timing else None,
                   init_ms=process_ms, producer_ms=fused_ms, consumer_ms=consumer_ms, finish_ms=finish_ms,
                   fused_plan_compute_ms=fused_ms, queue_count_readback=False,
                   execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                   execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                   x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
                   plan_strategy="per_run_long_rows_only", output_buffer_identity="out" if out is not None else "allocated")


@triton.jit
def row_scalar_strip_kernel(A, I, P, X, Y, M, XS, YS,
                            R: tl.constexpr, COMPLEX: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R).to(tl.int64)
    valid = row < M
    pos = tl.load(P + row, valid, 0).to(tl.int64)
    end = tl.load(P + row + 1, valid, 0).to(tl.int64)
    re = tl.zeros((R,), ACC)
    im = tl.zeros((R,), ACC)
    while tl.sum((valid & (pos < end)).to(tl.int32), 0) > 0:
        active = valid & (pos < end)
        col = tl.load(I + pos, active, 0).to(tl.int64)
        xp = col * tl.cast(XS, tl.int64)
        if COMPLEX:
            ar = tl.load(A + 2 * pos, active, 0).to(ACC)
            ai = tl.load(A + 2 * pos + 1, active, 0).to(ACC)
            xr = tl.load(X + 2 * xp, active, 0).to(ACC)
            xi = tl.load(X + 2 * xp + 1, active, 0).to(ACC)
            re += ar * xr - ai * xi
            im += ar * xi + ai * xr
        else:
            a = tl.load(A + pos, active, 0).to(ACC)
            x = tl.load(X + xp, active, 0).to(ACC)
            re += a * x
        pos = tl.minimum(pos + 1, end)
    yp = row * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.store(Y + 2 * yp, re, valid)
        tl.store(Y + 2 * yp + 1, im, valid)
    else:
        tl.store(Y + yp, re, valid)


@triton.jit
def _short_row_product(A, I, X, pos, mask, XS, COMPLEX: tl.constexpr, ACC: tl.constexpr):
    col = tl.load(I + pos, mask, 0).to(tl.int64)
    xp = col * tl.cast(XS, tl.int64)
    if COMPLEX:
        ar = tl.load(A + 2 * pos, mask, 0).to(ACC)
        ai = tl.load(A + 2 * pos + 1, mask, 0).to(ACC)
        xr = tl.load(X + 2 * xp, mask, 0).to(ACC)
        xi = tl.load(X + 2 * xp + 1, mask, 0).to(ACC)
        return ar * xr - ai * xi, ar * xi + ai * xr
    a = tl.load(A + pos, mask, 0).to(ACC)
    x = tl.load(X + xp, mask, 0).to(ACC)
    return a * x, tl.full(pos.shape, 0, ACC)


@triton.jit
def row_static_tile_kernel(A, I, P, X, Y, M, XS, YS,
                           R: tl.constexpr, K: tl.constexpr,
                           COMPLEX: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R).to(tl.int64)
    valid = row < M
    start = tl.load(P + row, valid, 0).to(tl.int64)
    end = tl.load(P + row + 1, valid, 0).to(tl.int64)
    lane = tl.arange(0, K).to(tl.int64)
    longest = tl.max(end - start, 0)
    re = tl.zeros((R, K), ACC)
    im = tl.zeros((R, K), ACC)
    if longest <= K:
        pos = start[:, None] + lane[None, :]
        mask = valid[:, None] & (pos < end[:, None])
        re, im = _short_row_product(A, I, X, pos, mask, XS, COMPLEX, ACC)
    else:
        for base in range(0, longest, K):
            pos = start[:, None] + base + lane[None, :]
            mask = valid[:, None] & (pos < end[:, None])
            pr, pi = _short_row_product(A, I, X, pos, mask, XS, COMPLEX, ACC)
            re += pr
            if COMPLEX:
                im += pi
    yp = row * tl.cast(YS, tl.int64)
    if COMPLEX:
        tl.store(Y + 2 * yp, tl.sum(re, 1), valid)
        tl.store(Y + 2 * yp + 1, tl.sum(im, 1), valid)
    else:
        tl.store(Y + yp, tl.sum(re, 1), valid)


@triton.jit
def row_refill_kernel(A, I, P, X, Y, M, XS, YS,
                      R: tl.constexpr, V: tl.constexpr, W: tl.constexpr,
                      COMPLEX: tl.constexpr, ACC: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * W
    limit = tl.minimum(base + W, M)
    row = base + tl.arange(0, R).to(tl.int64)
    lane = tl.arange(0, V).to(tl.int64)
    active = row < limit
    pos = tl.load(P + row, active, 0).to(tl.int64)
    end = tl.load(P + row + 1, active, 0).to(tl.int64)
    cursor = tl.full((), R, tl.int64)
    re = tl.zeros((R, V), ACC)
    im = tl.zeros((R, V), ACC)
    while tl.sum(active.to(tl.int32), 0) > 0:
        p = pos[:, None] + lane[None, :]
        valid = active[:, None] & (p < end[:, None])
        col = tl.load(I + p, valid, 0).to(tl.int64)
        xp = col * tl.cast(XS, tl.int64)
        if COMPLEX:
            ar = tl.load(A + 2 * p, valid, 0).to(ACC)
            ai = tl.load(A + 2 * p + 1, valid, 0).to(ACC)
            xr = tl.load(X + 2 * xp, valid, 0).to(ACC)
            xi = tl.load(X + 2 * xp + 1, valid, 0).to(ACC)
            re += ar * xr - ai * xi
            im += ar * xi + ai * xr
        else:
            a = tl.load(A + p, valid, 0).to(ACC)
            x = tl.load(X + xp, valid, 0).to(ACC)
            re += a * x
        pos = tl.minimum(pos + V, end)
        done = active & (pos >= end)
        count = tl.sum(done.to(tl.int32), 0)
        if count > 0:
            yp = row * tl.cast(YS, tl.int64)
            if COMPLEX:
                tl.store(Y + 2 * yp, tl.sum(re, 1), done)
                tl.store(Y + 2 * yp + 1, tl.sum(im, 1), done)
            else:
                tl.store(Y + yp, tl.sum(re, 1), done)
            rank = tl.cumsum(done.to(tl.int32), 0).to(tl.int64) - 1
            candidate = base + cursor + rank
            assign = done & (candidate < limit)
            fresh_pos = tl.load(P + candidate, assign, 0).to(tl.int64)
            fresh_end = tl.load(P + candidate + 1, assign, 0).to(tl.int64)
            row = tl.where(done, candidate, row)
            pos = tl.where(done, fresh_pos, pos)
            end = tl.where(done, fresh_end, end)
            re = tl.where(done[:, None], tl.full((R, V), 0, ACC), re)
            if COMPLEX:
                im = tl.where(done[:, None], tl.full((R, V), 0, ACC), im)
            active = (active & ~done) | assign
            cursor += count.to(tl.int64)


@triton.jit
def _rowgroup_segment_add(a, ha, b, hb):
    return tl.where(hb, b, a + b), ha | hb


@triton.jit
def rowgroup_stream_reduce_kernel(A, I, P, X, Y, M,
                                  XS: tl.constexpr, YS: tl.constexpr,
                                  R: tl.constexpr, T: tl.constexpr,
                                  COMPLEX: tl.constexpr, ACC: tl.constexpr):
    first = tl.program_id(0).to(tl.int64) * R
    rows = first + tl.arange(0, R)
    last = tl.minimum(first + R, M)
    starts = tl.load(P + rows, rows < M, 0).to(tl.int64)
    ends = tl.load(P + rows + 1, rows < M, 0).to(tl.int64)
    begin = tl.load(P + first).to(tl.int64)
    stop = tl.load(P + last).to(tl.int64)
    lane = tl.arange(0, T)
    sr = tl.zeros((R,), ACC)
    si = tl.zeros((R,), ACC)
    for base in range(begin, stop, T):
        pos = base + lane
        valid = pos < stop
        # upper_bound over this row group, including repeated pointers.
        lo = tl.full((T,), first, tl.int64)
        hi = tl.full((T,), last + 1, tl.int64)
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            mid = (lo + hi) // 2
            pointer = tl.load(P + mid, (lo < hi) & (mid <= last), 0)
            right = (lo < hi) & (pointer <= pos)
            hi = tl.where((lo < hi) & ~right, mid, hi)
            lo = tl.where(right, mid + 1, lo)
        owner = tl.where(valid, lo - 1, -1)
        prev = tl.gather(owner, tl.maximum(lane - 1, 0), 0)
        head = (lane == 0) | (owner != prev)
        col = tl.load(I + pos, valid, 0).to(tl.int64)
        if COMPLEX:
            ar = tl.load(A + 2 * pos, valid, 0).to(ACC)
            ai = tl.load(A + 2 * pos + 1, valid, 0).to(ACC)
            xr = tl.load(X + 2 * col * XS, valid, 0).to(ACC)
            xi = tl.load(X + 2 * col * XS + 1, valid, 0).to(ACC)
            re, _ = tl.associative_scan((ar * xr - ai * xi, head), 0, _rowgroup_segment_add)
            im, _ = tl.associative_scan((ar * xi + ai * xr, head), 0, _rowgroup_segment_add)
        else:
            a = tl.load(A + pos, valid, 0).to(ACC)
            x = tl.load(X + col * XS, valid, 0).to(ACC)
            re, _ = tl.associative_scan((a * x, head), 0, _rowgroup_segment_add)
        end = tl.minimum(ends, tl.minimum(base + T, stop))
        active = (rows < M) & (tl.maximum(starts, base) < end)
        pick = tl.minimum(tl.maximum(end - base - 1, 0), T - 1).to(tl.int32)
        sr += tl.where(active, tl.gather(re, pick, 0), 0)
        if COMPLEX:
            si += tl.where(active, tl.gather(im, pick, 0), 0)
    if COMPLEX:
        tl.store(Y + 2 * rows * YS, sr, rows < M)
        tl.store(Y + 2 * rows * YS + 1, si, rows < M)
    else:
        tl.store(Y + rows * YS, sr, rows < M)


def uses_native_rocm_fp32_accumulation(prepared):
    """Return whether a real ROCm FP32 route can safely accumulate in FP32.

    A row_tile lane accumulates consecutive products before the lane reduction.
    On gfx936, rows crossing two 16-wide chunks can exceed the public FP32
    tolerance for cancellation-heavy inputs.  Keep those rows in FP64 while
    retaining the native FP32 fast path for the short-row delivery routes.
    """
    return (
        prepared.data.dtype == torch.float32
        and getattr(prepared.backend_caps, "backend", None) == "rocm"
        and prepared.max_row_nnz <= 32
    )


@triton.jit
def _product(A, X, pos, col, mask, COMPLEX: tl.constexpr, ACC: tl.constexpr):
    if COMPLEX:
        ar = tl.load(A + 2 * pos, mask, 0).to(ACC)
        ai = tl.load(A + 2 * pos + 1, mask, 0).to(ACC)
        xr = tl.load(X + 2 * col, mask, 0).to(ACC)
        xi = tl.load(X + 2 * col + 1, mask, 0).to(ACC)
        return ar * xr - ai * xi, ar * xi + ai * xr
    else:
        a = tl.load(A + pos, mask, 0).to(ACC)
        x = tl.load(X + col, mask, 0).to(ACC)
        return a * x, tl.full(pos.shape, 0, ACC)


@triton.jit
def _store_result(Y, row, real, imag, mask, COMPLEX: tl.constexpr):
    if COMPLEX:
        tl.store(Y + row * 2, real, mask)
        tl.store(Y + row * 2 + 1, imag, mask)
    else:
        tl.store(Y + row, real, mask)


@triton.jit
def row_tile_kernel(
    A,
    CI,
    RP,
    X,
    Y,
    ROWS,
    N,
    INDEXED: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    STAGES: tl.constexpr,
    COMPLEX: tl.constexpr = False,
    ACC: tl.constexpr = tl.float64,
):
    ridx = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    valid = ridx < N
    if INDEXED:
        row = tl.load(ROWS + ridx, valid, 0)
    else:
        row = ridx
    start = tl.load(RP + row, valid, 0).to(tl.int64)
    end = tl.load(RP + row + 1, valid, 0).to(tl.int64)
    lane = tl.arange(0, V)
    acc = tl.zeros((R, V), ACC)
    imag = tl.zeros((R, V), ACC)
    steps = tl.max(tl.cdiv(end - start, V), 0)
    for step in tl.range(0, steps, num_stages=STAGES):
        pos = start[:, None] + step * V + lane[None, :]
        mask = valid[:, None] & (pos < end[:, None])
        col = tl.load(CI + pos, mask, 0).to(tl.int64)
        pr, pi = _product(A, X, pos, col, mask, COMPLEX, ACC)
        acc = acc + pr
        if COMPLEX:
            imag = imag + pi
    _store_result(Y, row, tl.sum(acc, 1), tl.sum(imag, 1), valid, COMPLEX)


@triton.jit
def hcu_rows_kernel(A, CI, RP, X, Y, M, R: tl.constexpr, V: tl.constexpr,
                    STEPS: tl.constexpr, ACC: tl.constexpr):
    # Prepare proves every row fits STEPS*V. The two independent column
    # gathers precede their RHS reads, while the lane addition order remains
    # unchanged. No CTA-wide maximum, row-group loop or scratch allocation.
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    valid = row < M
    start = tl.load(RP + row, valid, 0).to(tl.int64)
    stop = tl.load(RP + row + 1, valid, 0).to(tl.int64)
    pos = start[:, None] + tl.arange(0, V)[None, :]
    acc = tl.zeros((R, V), ACC)
    for step in tl.static_range(0, STEPS, 2):
        p = pos + step * V
        take = p < stop[:, None]
        i = tl.load(CI + p, take, 0)
        a = tl.load(A + p, take, 0).to(ACC)
        if step + 1 < STEPS:
            take2 = p + V < stop[:, None]
            j = tl.load(CI + p + V, take2, 0)
            b = tl.load(A + p + V, take2, 0).to(ACC)
        acc += a * tl.load(X + i, take, 0).to(ACC)
        if step + 1 < STEPS:
            acc += b * tl.load(X + j, take2, 0).to(ACC)
    tl.store(Y + row, tl.sum(acc, 1), valid)


@triton.jit
def row_subgroup_stream_kernel(
    A, CI, RP, X, Y, M, R: tl.constexpr, V: tl.constexpr,
    GROUPS: tl.constexpr, STAGES: tl.constexpr,
    COMPLEX: tl.constexpr, ACC: tl.constexpr,
):
    first = tl.program_id(0).to(tl.int64) * R * GROUPS
    lane = tl.arange(0, V)
    for group in range(GROUPS):
        row = first + group * R + tl.arange(0, R)
        valid = row < M
        start = tl.load(RP + row, valid, 0).to(tl.int64)
        end = tl.load(RP + row + 1, valid, 0).to(tl.int64)
        real = tl.zeros((R, V), ACC)
        imag = tl.zeros((R, V), ACC)
        steps = tl.max(tl.cdiv(end - start, V), 0)
        for step in tl.range(0, steps, num_stages=STAGES):
            pos = start[:, None] + step * V + lane[None, :]
            mask = valid[:, None] & (pos < end[:, None])
            col = tl.load(CI + pos, mask, 0).to(tl.int64)
            pr, pi = _product(A, X, pos, col, mask, COMPLEX, ACC)
            real += pr
            if COMPLEX:
                imag += pi
        _store_result(Y, row, tl.sum(real, 1), tl.sum(imag, 1), valid, COMPLEX)




@triton.jit
def hcu_low_pair_kernel(A, I, P, X, Y, M, XS, YS,
                        R: tl.constexpr, V: tl.constexpr, STEPS: tl.constexpr,
                        NARROW: tl.constexpr, EXPLICIT: tl.constexpr, LAYOUT: tl.constexpr,
                        STAGES: tl.constexpr):
    # Two independent indirect loads in flight. The plain tile uses Triton's
    # layout; the register variant maps complete row groups within each wave.
    rows = tl.arange(0, R)
    lanes = tl.arange(0, V)
    acc = tl.zeros((R, V), tl.float32)
    if EXPLICIT:
        rows = _abc_tle.gpu.set_layout(rows, LAYOUT[1])
        lanes = _abc_tle.gpu.set_layout(lanes, LAYOUT[2])
        acc = _abc_tle.gpu.set_layout(acc, LAYOUT[0])
    if NARROW:
        first = tl.program_id(0) * R
        row = first + rows
        start = tl.load(P + row, row < M, 0).to(tl.int32)
        stop = tl.load(P + row + 1, row < M, 0).to(tl.int32)
    else:
        first = tl.program_id(0).to(tl.int64) * R
        row = first + rows.to(tl.int64)
        start = tl.load(P + row, row < M, 0).to(tl.int64)
        stop = tl.load(P + row + 1, row < M, 0).to(tl.int64)
    pos = start[:, None] + lanes[None, :]
    if STEPS > 0:
        # No row-length reduction or dynamic loop for bounded matrices.
        for k in tl.static_range(STEPS):
            p = pos + k * V
            valid = p < stop[:, None]
            col = tl.load(I + p, valid, 0)
            a = tl.load(A + p, valid, 0).to(tl.float32)
            x = tl.load(X + col.to(tl.int64) * tl.cast(XS, tl.int64), valid, 0).to(tl.float32)
            acc += a * x
    else:
        if EXPLICIT:
            # FlagTree 0.7 cannot lower a rank-zero slice of the row layout.
            # Share adjacent endpoints (R+1 scalar loads, instead of 2*R).
            left = tl.load(P + first).to(tl.int64)
            longest = tl.full((), 0, tl.int64)
            for k in tl.static_range(R):
                right = tl.load(P + tl.minimum(first + k + 1, M)).to(tl.int64)
                longest = tl.maximum(longest, right - left)
                left = right
        else:
            longest = tl.max(stop - start, 0).to(tl.int64)
        chunks = tl.cdiv(longest, V)
        for k in tl.range(0, chunks // 2, num_stages=STAGES):
            if NARROW:
                p0 = pos + k.to(tl.int32) * (2 * V)
            else:
                p0 = pos + k * (2 * V)
            p1 = p0 + V
            ok0 = p0 < stop[:, None]
            ok1 = p1 < stop[:, None]
            i0 = tl.load(I + p0, ok0, 0)
            i1 = tl.load(I + p1, ok1, 0)
            a0 = tl.load(A + p0, ok0, 0).to(tl.float32)
            a1 = tl.load(A + p1, ok1, 0).to(tl.float32)
            x0 = tl.load(X + i0.to(tl.int64) * tl.cast(XS, tl.int64), ok0, 0).to(tl.float32)
            x1 = tl.load(X + i1.to(tl.int64) * tl.cast(XS, tl.int64), ok1, 0).to(tl.float32)
            acc = (acc + a0 * x0) + a1 * x1
        # Short groups with one chunk and odd tails need only one gather.
        if chunks % 2 != 0:
            if NARROW:
                last = pos + tl.cast(chunks - 1, tl.int32) * V
            else:
                last = pos + (chunks - 1) * V
            tail = last < stop[:, None]
            idx = tl.load(I + last, tail, 0)
            val = tl.load(A + last, tail, 0).to(tl.float32)
            rhs = tl.load(X + idx.to(tl.int64) * tl.cast(XS, tl.int64), tail, 0).to(tl.float32)
            acc += val * rhs
    result = tl.sum(acc, 1)
    if EXPLICIT:
        _abc_layout_store(Y, row, result, result, row < M, YS, False, True, LAYOUT)
    else:
        tl.store(Y + row, result, row < M)


@triton.jit
def row_tile_real_kernel(
    A,
    CI,
    RP,
    X,
    Y,
    ROWS,
    N,
    INDEXED: tl.constexpr,
    R: tl.constexpr,
    V: tl.constexpr,
    STAGES: tl.constexpr,
    ACC: tl.constexpr,
    POSITION_64: tl.constexpr,
    FIXED_STEPS: tl.constexpr,
):
    """Real-only row tile without complex component bookkeeping."""
    if POSITION_64:
        ridx = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    else:
        ridx = tl.program_id(0) * R + tl.arange(0, R)
    valid = ridx < N
    if INDEXED:
        row = tl.load(ROWS + ridx, valid, 0)
    else:
        row = ridx
    start = tl.load(RP + row, valid, 0)
    end = tl.load(RP + row + 1, valid, 0)
    if POSITION_64:
        start = start.to(tl.int64)
        end = end.to(tl.int64)
    lane = tl.arange(0, V)
    acc = tl.zeros((R, V), ACC)
    if FIXED_STEPS > 0:
        steps = FIXED_STEPS
    else:
        steps = tl.max(tl.cdiv(end - start, V), 0)
    for step in tl.range(0, steps, num_stages=STAGES):
        pos = start[:, None] + step * V + lane[None, :]
        mask = valid[:, None] & (pos < end[:, None])
        col = tl.load(CI + pos, mask, 0)
        value = tl.load(A + pos, mask, 0).to(ACC)
        vector = tl.load(X + col, mask, 0).to(ACC)
        acc += value * vector
    tl.store(Y + row, tl.sum(acc, 1), valid)


@triton.jit
def row_vector_kernel(
    A,
    CI,
    RP,
    X,
    Y,
    ROWS,
    N,
    INDEXED: tl.constexpr,
    B: tl.constexpr,
    STAGES: tl.constexpr,
    COMPLEX: tl.constexpr = False,
    ACC: tl.constexpr = tl.float64,
):
    pid = tl.program_id(0).to(tl.int64)
    if INDEXED:
        row = tl.load(ROWS + pid)
    else:
        row = pid
    start = tl.load(RP + row).to(tl.int64)
    end = tl.load(RP + row + 1).to(tl.int64)
    lane = tl.arange(0, B)
    acc = tl.zeros((B,), ACC)
    imag = tl.zeros((B,), ACC)
    for step in tl.range(0, tl.cdiv(end - start, B), num_stages=STAGES):
        pos = start + step * B + lane
        mask = pos < end
        col = tl.load(CI + pos, mask, 0).to(tl.int64)
        pr, pi = _product(A, X, pos, col, mask, COMPLEX, ACC)
        acc = acc + pr
        if COMPLEX:
            imag = imag + pi
    _store_result(Y, row, tl.sum(acc, 0), tl.sum(imag, 0), True, COMPLEX)


@triton.jit
def bucket_rows_kernel(
    A,
    CI,
    RP,
    X,
    Y,
    ROWS,
    N,
    BATCH: tl.constexpr,
    B: tl.constexpr,
    MAX_SEGS: tl.constexpr,
    COMPLEX: tl.constexpr,
    ACC: tl.constexpr,
):
    """Legacy bucket scheduling, including sequential short-row batches."""
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, B)
    for batch in range(BATCH):
        index = pid * BATCH + batch
        active = index < N
        row = tl.load(ROWS + index, active, 0).to(tl.int64)
        start = tl.load(RP + row, active, 0).to(tl.int64)
        end = tl.load(RP + row + 1, active, 0).to(tl.int64)
        real = tl.zeros((B,), ACC)
        imag = tl.zeros((B,), ACC)
        for step in range(MAX_SEGS):
            pos = start + step * B + lane
            mask = active & (pos < end)
            col = tl.load(CI + pos, mask, 0).to(tl.int64)
            pr, pi = _product(A, X, pos, col, mask, COMPLEX, ACC)
            real += pr
            if COMPLEX:
                imag += pi
        _store_result(Y, row, tl.sum(real, 0), tl.sum(imag, 0), active, COMPLEX)


@triton.jit
def classify_kernel(
    RP,
    SHORT,
    MID,
    COUNTS,
    M,
    S: tl.constexpr,
    L: tl.constexpr,
    T: tl.constexpr,
    ADAPTIVE: tl.constexpr,
    B: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = r < M
    start = tl.load(RP + r, valid, 0).to(tl.int64)
    end = tl.load(RP + r + 1, valid, 0).to(tl.int64)
    length = end - start
    if ADAPTIVE:
        short = length <= S
        mid = (length > S) & (length <= L)
        counts = tl.where(length > L, tl.cdiv(length, T), 0)
    else:
        short = tl.full((B,), False, tl.int1)
        mid = tl.full((B,), False, tl.int1)
        counts = tl.cdiv(length, T)
    tl.store(SHORT + r, short.to(tl.int64), valid)
    tl.store(MID + r, mid.to(tl.int64), valid)
    tl.store(COUNTS + r, counts, valid)


@triton.jit
def compact_rows_kernel(SHORT, MID, SP, MP, SR, MR, M, B: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = r < M
    s = tl.load(SHORT + r, valid, 0) != 0
    m = tl.load(MID + r, valid, 0) != 0
    sp = tl.load(SP + r, valid, 0) - 1
    mp = tl.load(MP + r, valid, 0) - 1
    tl.store(SR + sp, r, valid & s)
    tl.store(MR + mp, r, valid & m)


@triton.jit
def _owner(PREFIX, index, M, valid):
    # First row whose inclusive segment offset is greater than index.
    lo = tl.full(index.shape, 0, tl.int64)
    hi = tl.full(index.shape, M, tl.int64)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        value = tl.load(PREFIX + mid, valid & (mid < M), 0)
        take = value <= index
        active = lo < hi
        lo = tl.where(active & take, mid + 1, lo)
        hi = tl.where(active & ~take, mid, hi)
    return lo


@triton.jit
def descriptors_kernel(
    PREFIX, RP, ROWS, STARTS, LENGTHS, TOTAL, M, T: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = i < TOTAL
    row = _owner(PREFIX, i, M, valid)
    before = tl.load(PREFIX + row - 1, valid & (row > 0), 0)
    start = tl.load(RP + row, valid, 0).to(tl.int64) + (i - before) * T
    end = tl.load(RP + row + 1, valid, 0).to(tl.int64)
    tl.store(ROWS + i, row, valid)
    tl.store(STARTS + i, start, valid)
    tl.store(LENGTHS + i, tl.minimum(end - start, T), valid)


@triton.jit
def segment_kernel(
    A,
    CI,
    X,
    STARTS,
    LENGTHS,
    PARTIAL,
    B: tl.constexpr,
    STAGES: tl.constexpr,
    COMPLEX: tl.constexpr = False,
    ACC: tl.constexpr = tl.float64,
):
    pid = tl.program_id(0).to(tl.int64)
    start = tl.load(STARTS + pid)
    length = tl.load(LENGTHS + pid)
    lane = tl.arange(0, B)
    acc = tl.zeros((B,), ACC)
    imag = tl.zeros((B,), ACC)
    for step in tl.range(0, tl.cdiv(length, B), num_stages=STAGES):
        offset = step * B + lane
        mask = offset < length
        pos = start + offset
        col = tl.load(CI + pos, mask, 0).to(tl.int64)
        pr, pi = _product(A, X, pos, col, mask, COMPLEX, ACC)
        acc = acc + pr
        if COMPLEX:
            imag = imag + pi
    _store_result(PARTIAL, pid, tl.sum(acc, 0), tl.sum(imag, 0), True, COMPLEX)


@triton.jit
def reduce_level_kernel(
    PARTIAL,
    PREV_PREFIX,
    NEXT_PREFIX,
    OUTPUT,
    M,
    B: tl.constexpr,
    COMPLEX: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    # A one-element block lets the shared owner search serve scalar programs.
    ids = tl.full((1,), pid, tl.int64)
    row = tl.sum(_owner(NEXT_PREFIX, ids, M, tl.full((1,), True, tl.int1)), 0)
    group_base = tl.load(NEXT_PREFIX + row - 1, row > 0, 0)
    prev_base = tl.load(PREV_PREFIX + row - 1, row > 0, 0)
    prev_end = tl.load(PREV_PREFIX + row)
    pos = prev_base + (pid - group_base) * B + tl.arange(0, B)
    stride: tl.constexpr = 2 if COMPLEX else 1
    for component in tl.static_range(stride):
        value = tl.load(PARTIAL + pos * stride + component, pos < prev_end, 0)
        tl.store(OUTPUT + pid * stride + component, tl.sum(value, 0))


@triton.jit
def finish_kernel(
    PARTIAL,
    PREFIX,
    COUNTS,
    Y,
    M,
    WRITE_EMPTY: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    B: tl.constexpr,
    COMPLEX: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = row < M
    count = tl.load(COUNTS + row, valid, 0)
    stride: tl.constexpr = 2 if COMPLEX else 1
    for component in tl.static_range(stride):
        if HAS_PARTIAL:
            pos = tl.load(PREFIX + row, valid, 0) - 1
            value = tl.load(PARTIAL + pos * stride + component, valid & (count > 0), 0)
        else:
            value = tl.full((B,), 0, PARTIAL.dtype.element_ty)
        mask = valid if WRITE_EMPTY else valid & (count > 0)
        tl.store(Y + row * stride + component, value, mask)


def build_plan(prepared, config, adaptive):
    """GPU membership/segment construction; no Python row classification or cache."""
    m, device = prepared.n_rows, prepared.data.device
    cache = getattr(prepared, "_cuda_launch", None)
    alloc = lambda n: torch.empty(n, dtype=torch.int64, device=device)
    short, mid, counts = alloc(m), alloc(m), alloc(m)
    split = config["row_split_reduce"]
    process = config["process"]
    block = process["block_size"]
    grid = (triton.cdiv(m, block),)
    invoke = cache.bind_stage("classify", classify_kernel, grid) if cache else classify_kernel[grid]
    invoke(
        prepared.kernel_indptr,
        short,
        mid,
        counts,
        m,
        S=config["short_row_threshold"],
        L=config["split_row_threshold"],
        T=split["segment_nnz"],
        ADAPTIVE=adaptive,
        B=block,
        num_warps=process["num_warps"],
    )
    prefix = counts.cumsum(0)
    if adaptive:
        sp, mp = short.cumsum(0), mid.cumsum(0)
        ns, nm, total, maximum = torch.stack(
            (sp[-1], mp[-1], prefix[-1], counts.max())
        ).tolist()
        sr, mr = alloc(ns), alloc(nm)
        invoke = cache.bind_stage("compact", compact_rows_kernel, grid) if cache else compact_rows_kernel[grid]
        invoke(
            short, mid, sp, mp, sr, mr, m, B=block, num_warps=process["num_warps"]
        )
    else:
        total, maximum = torch.stack((prefix[-1], counts.max())).tolist()
        sr = mr = None
    rows, starts, lengths = alloc(total), alloc(total), alloc(total)
    if total:
        grid = (triton.cdiv(total, block),)
        invoke = cache.bind_stage("descriptors", descriptors_kernel, grid) if cache else descriptors_kernel[grid]
        invoke(
            prefix,
            prepared.kernel_indptr,
            rows,
            starts,
            lengths,
            total,
            m,
            T=split["segment_nnz"],
            B=block,
            num_warps=process["num_warps"],
        )
    levels = []
    next_counts = counts
    while maximum > 1:
        block = split["reduce_block_size"]
        next_counts = torch.div(next_counts + block - 1, block, rounding_mode="floor")
        next_prefix = next_counts.cumsum(0)
        next_total = int(next_prefix[-1].item())
        levels.append((next_prefix, next_total))
        maximum = triton.cdiv(maximum, block)
    return {
        "short_rows": sr,
        "mid_rows": mr,
        "counts": counts,
        "prefix": prefix,
        "segment_rows": rows,
        "starts": starts,
        "lengths": lengths,
        "total": total,
        "levels": levels,
    }


def run_cuda_split(prepared, x, out, timing, phase, *, cuda_output_only=False):
    """V2 fast path for a validated CUDA Non input. Rebuild the split plan on every call."""
    if timing or not cuda_output_only:
        from .spmv_csr import _execute_spmv_route
        return _execute_spmv_route(prepared, x, out, timing)
    plan = (build_plan(prepared, prepared.config, prepared.alg == "row_adaptive_split")
            if prepared.n_rows else None)
    return compute(prepared, x.resolve_conj().contiguous(), out, prepared.alg, prepared.config, plan)


def compute(prepared, x, y, alg, config, plan=None, *, hcu_launch=None):
    from . import _spmv_csr_config as _csr_config
    cuda_launch = getattr(prepared, "_cuda_launch", None)
    m = prepared.n_rows
    if not m:
        return y
    if alg in ("csr_row_scalar_strip", "csr_row_static_tile", "csr_row_scalar_bound", "csr_row_scalar_tail_reduce"):
        complex_input = prepared.data.is_complex()
        view = lambda t: torch.view_as_real(t) if complex_input else t
        acc = tl.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else tl.float32
        kernel = {"csr_row_scalar_strip": row_scalar_strip_kernel, "csr_row_static_tile": row_static_tile_kernel,
                  "csr_row_scalar_bound": row_scalar_bound_kernel,
                  "csr_row_scalar_tail_reduce": row_scalar_tail_reduce_kernel}[alg]
        extra = {"K": config["block_nnz"]} if alg == "csr_row_static_tile" else {}
        if alg == "csr_row_scalar_tail_reduce":
            extra = dict(K=config["block_nnz"], S=config["scalar_steps"])
        grid = (triton.cdiv(m, config["rows_per_program"]),)
        invoke = cuda_launch.bind(kernel, grid) if cuda_launch else kernel[grid]
        invoke(
            view(prepared.data), prepared.kernel_indices, prepared.kernel_indptr,
            view(x), view(y), m, x.stride(0), y.stride(0),
            R=config["rows_per_program"], COMPLEX=complex_input, ACC=acc, **extra,
            num_warps=config["num_warps"], num_stages=config["num_stages"], enable_fp_fusion=False)
        return y
    if alg == "csr_row_refill_reduce":
        complex_input = prepared.data.is_complex()
        view = lambda t: torch.view_as_real(t) if complex_input else t
        acc = tl.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else tl.float32
        grid = (triton.cdiv(m, config["window_rows"]),)
        invoke = cuda_launch.bind(row_refill_kernel, grid) if cuda_launch else row_refill_kernel[grid]
        invoke(
            view(prepared.data), prepared.kernel_indices, prepared.kernel_indptr,
            view(x), view(y), m, x.stride(0), y.stride(0),
            R=config["rows_per_program"], V=config["lanes_per_row"], W=config["window_rows"],
            COMPLEX=complex_input, ACC=acc, num_warps=config["num_warps"],
            num_stages=config["num_stages"], enable_fp_fusion=False)
        return y
    if alg == "csr_rowgroup_stream_reduce":
        complex_input = prepared.data.is_complex()
        # Preserve component strides; reshape(-1) could copy a strided out.
        view = lambda t: torch.view_as_real(t) if complex_input else t
        acc = tl.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else tl.float32
        grid = (triton.cdiv(m, config["rows_per_program"]),)
        invoke = (cuda_launch.bind(rowgroup_stream_reduce_kernel, grid) if cuda_launch
                  else rowgroup_stream_reduce_kernel[grid])
        invoke(
            view(prepared.data), prepared.kernel_indices, prepared.kernel_indptr,
            view(x), view(y), m, x.stride(0), y.stride(0),
            R=config["rows_per_program"], T=config["block_nnz"], COMPLEX=complex_input, ACC=acc,
            num_warps=config["num_warps"], num_stages=config["num_stages"], enable_fp_fusion=False)
        return y
    if _common._is_rocm_runtime() and alg == "row_tile" and prepared.rocm_nnz_plan is not None:
        from . import _spmv_csr_nnz

        return _spmv_csr_nnz.bind(prepared, x, y)()
    complex_input = prepared.data.is_complex()
    # gfx936's FP64 accumulation doubles value traffic and register pressure,
    # but a row spanning more than two 16-wide chunks can exceed the public
    # FP32 tolerance.  The predicate is shared with the direct benchmark path.
    native_rocm_fp32 = (alg not in ("row_subgroup_stream", "csr_subgroup_pair_mixed")
                        and uses_native_rocm_fp32_accumulation(prepared))
    acc_dtype = (
        torch.float32
        if native_rocm_fp32
        else (
            torch.float64
            if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128)
            else torch.float32
        )
    )
    acc = tl.float64 if acc_dtype == torch.float64 else tl.float32
    view = lambda t: (
        torch.view_as_real(t.resolve_conj()).reshape(-1) if complex_input else t
    )
    data, vector, output_view = view(prepared.data), view(x), view(y)
    args = (data, prepared.kernel_indices, prepared.kernel_indptr, vector, output_view)
    channels = 2 if complex_input else 1
    if alg == "csr_subgroup_pair_mixed":
        c = config[alg]
        grid = (triton.cdiv(m, c["rows_per_program"] * c["row_tiles_per_program"]),)
        invoke = cuda_launch.bind(subgroup_pair_mixed_kernel, grid) if cuda_launch else subgroup_pair_mixed_kernel[grid]
        invoke(
            *args, m, x.stride(0), y.stride(0), R=c["rows_per_program"], V=c["lanes_per_row"],
            GROUPS=c["row_tiles_per_program"], CHUNKS=c["prefetch_chunks"], ACC=acc,
            num_warps=c["num_warps"], num_stages=1, enable_fp_fusion=False)
        return y
    if prepared.alg == "csr_row_tile_pair":
        r, v, steps, narrow = prepared.compiler_environment["hcu_pair_tile"]
        c = config["row_tile"]
        grid = (triton.cdiv(m, r),)
        invoke = hcu_launch.bind(hcu_low_pair_kernel, grid) if hcu_launch else hcu_low_pair_kernel[grid]
        compiled = invoke(*args, m, 1, 1, R=r, V=v, STEPS=steps, NARROW=narrow,
                          EXPLICIT=False, LAYOUT=None, STAGES=c["loop_num_stages"],
                          num_warps=c["num_warps"], num_stages=1, enable_fp_fusion=False)
        _portfolio_compiled(compiled, prepared.alg)
        return y
    if prepared.alg in ("csr_row_vector_packed", "csr_row_tile_dual", "csr_row_subgroup_dual"):
        geometry = prepared.compiler_environment.get("hcu_row_geometry")
        if geometry is not None:
            r, v, steps, waves = geometry
            grid = (triton.cdiv(m, r),)
            invoke = hcu_launch.bind(hcu_rows_kernel, grid) if hcu_launch else hcu_rows_kernel[grid]
            invoke(*args, m, R=r, V=v, STEPS=steps, ACC=acc, num_warps=waves, num_stages=1,
                   enable_fp_fusion=(alg == "row_tile" and data.dtype == torch.float32))
            return y
    if alg == "row_subgroup_stream":
        c = config[alg]
        grid = (triton.cdiv(m, c["rows_per_program"] * c["row_tiles_per_program"]),)
        cache = hcu_launch or cuda_launch
        invoke = (cache.bind(row_subgroup_stream_kernel, grid) if cache
                  else row_subgroup_stream_kernel[grid])
        invoke(
            *args, m, R=c["rows_per_program"], V=c["lanes_per_row"],
            GROUPS=c["row_tiles_per_program"], STAGES=c["loop_num_stages"],
            COMPLEX=complex_input, ACC=acc, num_warps=c["num_warps"], enable_fp_fusion=False,
        )
        return y
    if alg in ("row_tile", "row_adaptive_split"):
        rows = None if plan is None else plan["short_rows"]
        n = m if rows is None else rows.numel()
        c = config["row_tile"]
        if n:
            grid = (triton.cdiv(n, c["rows_per_program"]),)
            launch_args = (
                *args,
                prepared.kernel_indptr if rows is None else rows,
                n,
            )
            if not _common._is_rocm_runtime():
                # Keep the pre-existing kernel for non-ROCm backends.  The
                # real-only specialization below is tuned for DCU wavefronts.
                if cuda_launch and plan is not None:
                    invoke = cuda_launch.bind_stage("short_rows", row_tile_kernel, grid)
                else:
                    invoke = cuda_launch.bind(row_tile_kernel, grid) if cuda_launch else row_tile_kernel[grid]
                invoke(
                    *launch_args,
                    INDEXED=rows is not None,
                    R=c["rows_per_program"],
                    V=c["lanes_per_row"],
                    STAGES=c["loop_num_stages"],
                    COMPLEX=complex_input,
                    ACC=acc,
                    num_warps=c["num_warps"],
                    enable_fp_fusion=False,
                )
            elif complex_input:
                row_tile_kernel[grid](
                    *launch_args,
                    INDEXED=rows is not None,
                    R=c["rows_per_program"],
                    V=c["lanes_per_row"],
                    STAGES=c["loop_num_stages"],
                    COMPLEX=True,
                    ACC=acc,
                    num_warps=c["num_warps"],
                    enable_fp_fusion=False,
                )
            else:
                avg_nnz = prepared.data.numel() / m
                fixed_steps = 0
                if alg == "row_tile" and rows is None:
                    fixed_steps = _csr_config.hip_row_tile_fixed_steps(
                        prepared.backend_caps, dtype=prepared.data.dtype,
                        max_row_nnz=prepared.max_row_nnz, mean_row_nnz=avg_nnz,
                        lanes_per_row=c["lanes_per_row"],
                    )
                    if prepared.alg == "csr_row_tile_bounded":
                        fixed_steps = prepared.compiler_environment.get("hcu_tile_steps", fixed_steps)
                (hcu_launch.bind(row_tile_real_kernel, grid) if hcu_launch else row_tile_real_kernel[grid])(
                    *launch_args,
                    INDEXED=rows is not None,
                    R=c["rows_per_program"],
                    V=c["lanes_per_row"],
                    STAGES=c["loop_num_stages"],
                    ACC=acc,
                    POSITION_64=not _csr_config.hip_row_tile_uses_int32_positions(
                        rows=prepared.n_rows, nnz=prepared.data.numel(),
                        max_row_nnz=prepared.max_row_nnz,
                        indptr_dtype=prepared.kernel_indptr.dtype,
                        rows_per_program=c["rows_per_program"], lanes_per_row=c["lanes_per_row"],
                    ),
                    FIXED_STEPS=fixed_steps,
                    num_warps=c["num_warps"],
                    enable_fp_fusion=(prepared.data.dtype == torch.float32),
                )
    if alg in ("row_vector", "row_adaptive_split"):
        rows = None if plan is None else plan["mid_rows"]
        n = m if rows is None else rows.numel()
        c = config["row_vector"]
        if n:
            cache = hcu_launch or cuda_launch
            if cuda_launch and plan is not None:
                invoke = cuda_launch.bind_stage("mid_rows", row_vector_kernel, (n,))
            else:
                invoke = cache.bind(row_vector_kernel, (n,)) if cache else row_vector_kernel[(n,)]
            invoke(
                *args,
                prepared.kernel_indptr if rows is None else rows,
                n,
                INDEXED=rows is not None,
                B=c["block_nnz"],
                STAGES=c["loop_num_stages"],
                COMPLEX=complex_input,
                ACC=acc,
                num_warps=c["num_warps"],
                enable_fp_fusion=False,
            )
    if plan is not None:
        c = config["row_split_reduce"]
        partial = torch.empty(
            plan["total"] * channels, dtype=acc_dtype, device=y.device
        )
        prefix = plan["prefix"]
        if plan["total"]:
            grid = (plan["total"],)
            invoke = cuda_launch.bind_stage("segments", segment_kernel, grid) if cuda_launch else segment_kernel[grid]
            invoke(
                data,
                prepared.kernel_indices,
                vector,
                plan["starts"],
                plan["lengths"],
                partial,
                B=c["block_nnz"],
                STAGES=c["loop_num_stages"],
                COMPLEX=complex_input,
                ACC=acc,
                num_warps=c["num_warps"],
                enable_fp_fusion=False,
            )
            for level, (next_prefix, total) in enumerate(plan["levels"]):
                output = torch.empty(total * channels, dtype=acc_dtype, device=y.device)
                grid = (total,)
                invoke = (cuda_launch.bind_stage(("reduce", level), reduce_level_kernel, grid)
                          if cuda_launch else reduce_level_kernel[grid])
                invoke(
                    partial,
                    prefix,
                    next_prefix,
                    output,
                    m,
                    B=c["reduce_block_size"],
                    COMPLEX=complex_input,
                    num_warps=c["reduce_num_warps"],
                )
                partial, prefix = output, next_prefix
        finish_block = config["process"]["block_size"]
        grid = (triton.cdiv(m, finish_block),)
        invoke = cuda_launch.bind_stage("finish", finish_kernel, grid) if cuda_launch else finish_kernel[grid]
        invoke(
            partial,
            prefix,
            plan["counts"],
            output_view,
            m,
            WRITE_EMPTY=alg == "row_split_reduce",
            HAS_PARTIAL=plan["total"] > 0,
            B=finish_block,
            COMPLEX=complex_input,
            num_warps=c["reduce_num_warps"],
        )
    return y


@triton.jit
def subgroup_pair_mixed_kernel(A, I, P, X, Y, M, XS, YS,
         R: tl.constexpr, V: tl.constexpr, GROUPS: tl.constexpr,
         CHUNKS: tl.constexpr, ACC: tl.constexpr):
    """Native compressed-axis mixed reduction with independent accumulation chains."""
    first = tl.program_id(0).to(tl.int64) * R * GROUPS
    lane = tl.arange(0, V)
    for group in range(GROUPS):
        row = first + group * R + tl.arange(0, R)
        valid = row < M
        start = tl.load(P + row, valid, 0).to(tl.int64)
        end = tl.load(P + row + 1, valid, 0).to(tl.int64)
        acc0 = tl.zeros((R, V), ACC)
        acc1 = tl.zeros((R, V), ACC)
        steps = tl.max(tl.cdiv(end - start, V * CHUNKS), 0)
        for step in range(steps):
            p0 = start[:, None] + step * V * CHUNKS + lane[None, :]
            m0 = valid[:, None] & (p0 < end[:, None])
            c0 = tl.load(I + p0, m0, 0).to(tl.int64)
            a0 = tl.load(A + p0, m0, 0)
            x0 = tl.load(X + c0 * XS, m0, 0)
            if CHUNKS == 2:
                p1 = p0 + V
                m1 = valid[:, None] & (p1 < end[:, None])
                c1 = tl.load(I + p1, m1, 0).to(tl.int64)
                a1 = tl.load(A + p1, m1, 0)
                x1 = tl.load(X + c1 * XS, m1, 0)
            acc0 += a0.to(ACC) * x0.to(ACC)
            if CHUNKS == 2:
                acc1 += a1.to(ACC) * x1.to(ACC)
        if CHUNKS == 2:
            acc0 += acc1
        tl.store(Y + row * YS, tl.sum(acc0, 1), valid)


# A/B/C are independent candidates. No TLE import is needed for ordinary Triton.
_abc_tle = None


def prepare_compiler_environment(alg, caps=None):
    from . import _spmv_csr_config as policy
    if alg not in policy.TLE_ALGORITHMS:
        return dict(compiler_tier="A", flagtree_api=None)
    if caps is not None and caps.backend != "cuda" and not policy.is_hcu_caps(caps):
        raise policy.BackendCapabilityUnavailable("TLE SpMV requires CUDA or the reviewed HCU compiler")
    hcu = caps is not None and policy.is_hcu_caps(caps)
    reason = policy.abc_tle_reason(alg, backend="rocm" if hcu else None)
    if reason:
        raise policy.BackendCapabilityUnavailable(reason)
    if ".".join(triton.__version__.split(".")[:2]) != "3.6":
        raise RuntimeError(f"reviewed FlagTree TLE package requires Triton 3.6; imported {triton.__version__} from {triton.__file__}")
    from importlib import import_module
    from importlib.metadata import version
    global _abc_tle
    if _abc_tle is None:
        # A broken installation is an error, not an unsupported-device skip.
        _abc_tle = import_module("triton.experimental.tle.language")
    required = ("alloc", "local_ptr", "smem")
    if alg in policy.ABC_C_ALGORITHMS and not (hcu and alg == "csr_merge_smem_atomic"):
        required += ("set_layout", "BlockEncoding")
    if alg in ("csr_vector_layout_reduce", "csr_static_layout_reduce"):
        required += ("SlicedEncoding",)
    missing = [name for name in required if not hasattr(_abc_tle.gpu, name)]
    if missing:
        raise RuntimeError(f"FlagTree {version('flagtree')} lacks declared TLE APIs: {missing}")
    return dict(compiler_tier="C" if alg in policy.ABC_C_ALGORITHMS else "B",
                flagtree_api="0.7.1a1-hcu-tle" if hcu else policy.algorithm_spec(alg)["flagtree_api"],
                flagtree_version=version("flagtree"), triton_version=triton.__version__,
                tle_module_path=_abc_tle.__file__)


def prepare_thread_layout(alg, config, caps=None):
    """Parent, row slice and lane slice; immutable metadata for one config."""
    if config.get("layout_mode") != "explicit":
        return None
    wave = 32
    if caps is not None:
        from . import _spmv_csr_config as policy
        if policy.is_hcu_caps(caps):
            wave = 64
    if alg == "csr_vector_layout_reduce":
        # Keep a row axis after the reduction. FlagTree 0.7's conversion pass
        # rejects a rank-one parent when building the scalar slice encoding.
        parent = _abc_tle.gpu.BlockEncoding([1, 1], [1, wave], [1, config["num_warps"]], [1, 0])
    elif alg == "csr_static_layout_reduce":
        v = config["lanes_per_row"]
        parent = _abc_tle.gpu.BlockEncoding([1, 1], [wave // v, v], [config["num_warps"], 1], [1, 0])
    else:
        raise ValueError(f"layout config is not defined for {alg}")
    return (parent, _abc_tle.gpu.SlicedEncoding(1, parent),
            _abc_tle.gpu.SlicedEncoding(0, parent))


@triton.jit
def abc_aligned_vector_kernel(A, I, P, X, Y, M, XS, YS,
                              K: tl.constexpr, D: tl.constexpr,
                              COMPLEX: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(P + row).to(tl.int64)
    stop = tl.load(P + row + 1).to(tl.int64)
    base = start // D * D
    lane = tl.arange(0, K).to(tl.int64)
    re, im = tl.zeros((K,), ACC), tl.zeros((K,), ACC)
    for b in range(base, stop, K):
        pos = b + lane
        pr, pi = _short_row_product(A, I, X, pos, (pos >= start) & (pos < stop), XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    _csr_direct_store(Y, row, tl.sum(re, 0), tl.sum(im, 0), row < M, YS, COMPLEX)


@triton.jit
def _abc_allocate(T: tl.constexpr, ACC: tl.constexpr):
    # 0.5 checks dtype before unwrapping constexpr: use literal dtype branches.
    if ACC == tl.float64:
        return _abc_tle.gpu.alloc([T], tl.float64, scope=_abc_tle.gpu.smem,
                                  nv_mma_shared_layout=False)
    else:
        return _abc_tle.gpu.alloc([T], tl.float32, scope=_abc_tle.gpu.smem,
                                  nv_mma_shared_layout=False)


@triton.jit
def hcu_row_register_kernel(A, I, P, X, Y, M, XS, YS,
                            R: tl.constexpr, V: tl.constexpr, STEPS: tl.constexpr,
                            NARROW: tl.constexpr, LAYOUT: tl.constexpr, ACC: tl.constexpr):
    # Same per-lane product order as the static layout parent. Keep the
    # rank-2 TLE encoding through reduction; no rank-0 slice or LDS exchange.
    rows = _abc_tle.gpu.set_layout(tl.arange(0, R), LAYOUT[1])
    lanes = _abc_tle.gpu.set_layout(tl.arange(0, V), LAYOUT[2])
    if NARROW:
        row = tl.program_id(0) * R + rows
        start = tl.load(P + row, row < M, 0).to(tl.int32)
        stop = tl.load(P + row + 1, row < M, 0).to(tl.int32)
    else:
        row = tl.program_id(0).to(tl.int64) * R + rows.to(tl.int64)
        start = tl.load(P + row, row < M, 0).to(tl.int64)
        stop = tl.load(P + row + 1, row < M, 0).to(tl.int64)
    pos = start[:, None] + lanes[None, :]
    acc = _abc_tle.gpu.set_layout(tl.zeros((R, V), ACC), LAYOUT[0])
    for step in tl.static_range(STEPS):
        p = pos + step * V
        mask = (row[:, None] < M) & (p < stop[:, None])
        col = tl.load(I + p, mask, 0)
        a = tl.load(A + p, mask, 0).to(ACC)
        # Narrow CSR positions do not imply a narrow strided RHS address.
        x = tl.load(X + col.to(tl.int64) * tl.cast(XS, tl.int64), mask, 0).to(ACC)
        acc += a * x
    # FlagTree 0.7 requires matching row slices on the pointer, value and
    # mask, including after the low-precision output cast.
    reduced = tl.sum(acc, 1)
    _abc_layout_store(Y, row, reduced, reduced, row < M, YS, False, True, LAYOUT)


@triton.jit
def abc_hcu_rowwindow_single_kernel(A, I, P, X, Y, M, XS, YS,
                                T: tl.constexpr, R: tl.constexpr, V: tl.constexpr,
                                COMPLEX: tl.constexpr, ACC: tl.constexpr):
    # Non only. Prepare proved max_row <= V and R * max_row <= T.
    # A single exchange needs neither a cross-row max nor a reuse barrier.
    first = tl.program_id(0).to(tl.int64) * R
    row = first + tl.arange(0, R).to(tl.int64)
    begin = tl.load(P + first).to(tl.int64)
    end = tl.load(P + tl.minimum(first + R, M)).to(tl.int64)
    tile = tl.arange(0, T)
    pr, pi = _short_row_product(A, I, X, begin + tile, begin + tile < end, XS, COMPLEX, ACC)
    sr = _abc_allocate(T, ACC)
    tl.store(_abc_tle.gpu.local_ptr(sr, [tile]), pr)
    if COMPLEX:
        si = _abc_allocate(T, ACC)
        tl.store(_abc_tle.gpu.local_ptr(si, [tile]), pi)
    start = tl.load(P + row, row < M, 0).to(tl.int64)
    stop = tl.load(P + row + 1, row < M, 0).to(tl.int64)
    pos = start[:, None] + tl.arange(0, V)[None, :]
    valid = (row[:, None] < M) & (pos < stop[:, None])
    offset = tl.where(valid, pos - begin, 0).to(tl.int32)
    tl.debug_barrier()
    re = tl.load(_abc_tle.gpu.local_ptr(sr, [offset]), valid, 0)
    im = tl.zeros((R, V), ACC)
    if COMPLEX:
        im = tl.load(_abc_tle.gpu.local_ptr(si, [offset]), valid, 0)
    _csr_direct_store(Y, row, tl.sum(re, 1), tl.sum(im, 1), row < M, YS, COMPLEX)


@triton.jit
def abc_rowwindow_smem_kernel(A, I, P, X, Y, M, XS, YS,
                              T: tl.constexpr, R: tl.constexpr, V: tl.constexpr,
                              COMPLEX: tl.constexpr, ACC: tl.constexpr):
    first = tl.program_id(0).to(tl.int64) * R
    row = first + tl.arange(0, R).to(tl.int64)
    start = tl.load(P + row, row < M, 0).to(tl.int64)
    stop = tl.load(P + row + 1, row < M, 0).to(tl.int64)
    begin = tl.load(P + first).to(tl.int64)
    end = tl.load(P + tl.minimum(first + R, M)).to(tl.int64)
    lane = tl.arange(0, V).to(tl.int64)
    tile = tl.arange(0, T).to(tl.int64)
    sr = _abc_allocate(T, ACC)
    if COMPLEX:
        si = _abc_allocate(T, ACC)
    re, im = tl.zeros((R, V), ACC), tl.zeros((R, V), ACC)
    for b in range(begin, end, T):
        e = tl.minimum(b + T, end)
        pr, pi = _short_row_product(A, I, X, b + tile, b + tile < e, XS, COMPLEX, ACC)
        tl.store(_abc_tle.gpu.local_ptr(sr, [tile]), pr)
        if COMPLEX:
            tl.store(_abc_tle.gpu.local_ptr(si, [tile]), pi)
        tl.debug_barrier()
        lo, hi = tl.maximum(start, b), tl.minimum(stop, e)
        length = tl.maximum(hi - lo, 0)
        for q in range(tl.cdiv(tl.max(length, 0), V)):
            pos = lo[:, None] + q * V + lane[None, :]
            valid = (row[:, None] < M) & (pos < hi[:, None])
            offset = tl.minimum(tl.maximum(pos - b, 0), T - 1)
            re += tl.load(_abc_tle.gpu.local_ptr(sr, [offset]), valid, 0)
            if COMPLEX:
                im += tl.load(_abc_tle.gpu.local_ptr(si, [offset]), valid, 0)
        tl.debug_barrier()
    _csr_direct_store(Y, row, tl.sum(re, 1), tl.sum(im, 1), row < M, YS, COMPLEX)


@triton.jit
def abc_flat_smem_kernel(A, I, P, X, Y, M, Z, XS, YS,
                         T: tl.constexpr, R: tl.constexpr, V: tl.constexpr,
                         COMPLEX: tl.constexpr, ACC: tl.constexpr, HCU_VECTOR: tl.constexpr):
    b = tl.program_id(0).to(tl.int64) * T
    e = tl.minimum(b + T, Z)
    edges = tl.where(tl.arange(0, 2) == 0, b, e - 1)
    owners = _nnz_local_owner(P, edges, tl.full((2,), True, tl.int1), 0, M - 1, 2)
    first, last = tl.min(owners, 0), tl.max(owners, 0)
    tile = tl.arange(0, T).to(tl.int64)
    pr, pi = _short_row_product(A, I, X, b + tile, b + tile < e, XS, COMPLEX, ACC)
    if first == last:
        if HCU_VECTOR:
            _hcu_single_owner_write(Y, first, tl.sum(pr, 0), tl.sum(pi, 0), False, YS, COMPLEX, False)
        else:
            _nnz_local_write(Y, first, tl.sum(pr, 0), tl.sum(pi, 0), True, False, YS, COMPLEX, False)
    else:
        sr = _abc_allocate(T, ACC)
        if COMPLEX:
            si = _abc_allocate(T, ACC)
        tl.store(_abc_tle.gpu.local_ptr(sr, [tile]), pr)
        if COMPLEX:
            tl.store(_abc_tle.gpu.local_ptr(si, [tile]), pi)
        tl.debug_barrier()
        lane = tl.arange(0, V).to(tl.int64)
        for r0 in range(first, last + 1, R):
            row = r0 + tl.arange(0, R).to(tl.int64)
            valid = (row <= last) & (row < M)
            start = tl.load(P + row, valid, 0).to(tl.int64)
            stop = tl.load(P + row + 1, valid, 0).to(tl.int64)
            lo, hi = tl.maximum(start, b), tl.minimum(stop, e)
            length = tl.maximum(hi - lo, 0)
            re, im = tl.zeros((R, V), ACC), tl.zeros((R, V), ACC)
            for q in range(tl.cdiv(tl.max(length, 0), V)):
                pos = lo[:, None] + q * V + lane[None, :]
                mask = valid[:, None] & (pos < hi[:, None])
                offset = tl.minimum(tl.maximum(pos - b, 0), T - 1)
                re += tl.load(_abc_tle.gpu.local_ptr(sr, [offset]), mask, 0)
                if COMPLEX:
                    im += tl.load(_abc_tle.gpu.local_ptr(si, [offset]), mask, 0)
            _nnz_local_write(Y, row, tl.sum(re, 1), tl.sum(im, 1), valid & (length > 0),
                             False, YS, COMPLEX, False)
        tl.debug_barrier()


@triton.jit
def _abc_merge_write(Y, ROW, RE, IM, MASK, FULL, YS,
                     COMPLEX: tl.constexpr, BOUNDARY: tl.constexpr,
                     ATOMIC_SCOPE: tl.constexpr):
    if ATOMIC_SCOPE == "gpu":
        # Preserve the original CUDA/AMD writeback implementation.
        _nnz_local_write(Y, ROW, RE, IM, MASK, FULL, YS, COMPLEX, BOUNDARY)
    else:
        # Explicit HCU diagnostic control only; never selected by default.
        # System scope excludes the buffer-atomic rewrite, but a code-generation
        # difference alone does not establish the cause of a numerical failure.
        offset = ROW.to(tl.int64) * tl.cast(YS, tl.int64)
        direct = MASK & FULL if BOUNDARY else MASK & False
        atomic = MASK & ~direct
        if COMPLEX:
            tl.store(Y + 2 * offset, RE, direct)
            tl.store(Y + 2 * offset + 1, IM, direct)
            tl.atomic_add(Y + 2 * offset, RE, atomic, sem="relaxed", scope="sys")
            tl.atomic_add(Y + 2 * offset + 1, IM, atomic, sem="relaxed", scope="sys")
        else:
            tl.store(Y + offset, RE, direct)
            tl.atomic_add(Y + offset, RE, atomic, sem="relaxed", scope="sys")


@triton.jit
def _abc_event_consume(P, Y, PR, PI, PB, START, M, Z, YS,
                       C: tl.constexpr, L: tl.constexpr,
                       COMPLEX: tl.constexpr, ACC: tl.constexpr, ATOMIC_SCOPE: tl.constexpr):
    Q: tl.constexpr = C * L
    total = tl.cast(M, tl.int64) + tl.cast(Z, tl.int64)
    diagonal = tl.minimum(START + tl.arange(0, C).to(tl.int64) * L, total)
    row, pos = _merge_event_corank(P, diagonal, M, Z, C)
    re, im = tl.zeros((C,), ACC), tl.zeros((C,), ACC)
    has = tl.full((C,), False, tl.int1)
    for step in tl.static_range(L):
        active = diagonal + step < total
        stop = tl.load(P + row + 1, active & (row < M), 0).to(tl.int64)
        boundary = active & (row < M) & (stop <= pos)
        nz = active & ~boundary & (pos < Z)
        _abc_merge_write(Y, row, re, im, boundary & has, False, YS, COMPLEX, False, ATOMIC_SCOPE)
        offset = tl.minimum(tl.maximum(pos - PB, 0), Q - 1).to(tl.int32)
        vr = tl.load(PR + offset, nz, 0)
        if COMPLEX:
            vi = tl.load(PI + offset, nz, 0)
        re = tl.where(boundary, 0.0, re) + tl.where(nz, vr, 0.0)
        if COMPLEX:
            im = tl.where(boundary, 0.0, im) + tl.where(nz, vi, 0.0)
        has = (has & ~boundary) | nz
        row += boundary.to(tl.int64)
        pos += nz.to(tl.int64)
    _abc_merge_write(Y, row, re, im, has & (row < M), False, YS, COMPLEX, False, ATOMIC_SCOPE)


@triton.jit
def abc_merge_classified_kernel(A, I, P, X, Y, M, Z, XS, YS,
                                C: tl.constexpr, L: tl.constexpr, FAST: tl.constexpr,
                                HCU_FRAGMENT_ATOMICS: tl.constexpr,
                                COMPLEX: tl.constexpr, ACC: tl.constexpr, ATOMIC_SCOPE: tl.constexpr,
                                HCU_VECTOR: tl.constexpr):
    Q: tl.constexpr = C * L
    # Dynamic branches must not reuse scalar names for strip/boundary tensors.
    program_start = tl.program_id(0).to(tl.int64) * Q
    total = tl.cast(M, tl.int64) + tl.cast(Z, tl.int64)
    edges = tl.minimum(program_start + tl.arange(0, 2).to(tl.int64) * Q, total)
    er, ep = _merge_event_corank(P, edges, M, Z, 2)
    pb, pe = tl.min(ep, 0), tl.max(ep, 0)
    if pb < pe:
        pos = pb + tl.arange(0, Q).to(tl.int64)
        pr, pi = _short_row_product(A, I, X, pos, pos < pe, XS, COMPLEX, ACC)
        one = tl.full((), False, tl.int1)
        fast_owner = tl.full((), 0, tl.int64)
        if FAST:
            pair = tl.where(tl.arange(0, 2) == 0, pb, pe - 1)
            own = _nnz_local_owner(P, pair, tl.full((2,), True, tl.int1), 0, M - 1, 2)
            fast_owner = tl.min(own, 0)
            one = fast_owner == tl.max(own, 0)
        if one:
            fast_row_begin = tl.load(P + fast_owner).to(tl.int64)
            fast_row_end = tl.load(P + fast_owner + 1).to(tl.int64)
            fast_full = (fast_row_begin >= pb) & (fast_row_end <= pe)
            if HCU_VECTOR:
                _hcu_single_owner_write(Y, fast_owner, tl.sum(pr, 0), tl.sum(pi, 0), fast_full, YS, COMPLEX, True)
            else:
                _abc_merge_write(Y, fast_owner, tl.sum(pr, 0), tl.sum(pi, 0), True,
                                 fast_full, YS, COMPLEX, True, ATOMIC_SCOPE)
        else:
            diagonal = tl.minimum(program_start + tl.arange(0, C).to(tl.int64) * L, total)
            row, p = _merge_event_corank(P, diagonal, M, Z, C)
            p0 = p
            first_owner, last_owner = row, row
            seen = tl.full((C,), False, tl.int1)
            has = tl.full((C,), False, tl.int1)
            re, im = tl.zeros((C,), ACC), tl.zeros((C,), ACC)
            first_re, first_im = tl.zeros((C,), ACC), tl.zeros((C,), ACC)
            first_active = tl.full((C,), False, tl.int1)
            for step in tl.static_range(0, L):
                active = diagonal + step < total
                strip_row_end = tl.load(P + row + 1, active & (row < M), 0).to(tl.int64)
                boundary = active & (row < M) & (strip_row_end <= p)
                nz = active & ~boundary & (p < Z)
                strip_row_begin = tl.load(P + row, boundary & has, 0).to(tl.int64)
                complete = boundary & has & (strip_row_begin >= p0)
                _csr_direct_store(Y, row, re, im, complete, YS, COMPLEX)
                fragment = boundary & has & ~complete
                first_re = tl.where(fragment, re, first_re)
                first_im = tl.where(fragment, im, first_im)
                first_active = first_active | fragment
                first_owner = tl.where(nz & ~seen, row, first_owner)
                last_owner = tl.where(nz, row, last_owner)
                seen = seen | nz
                offset = tl.minimum(tl.maximum(p - pb, 0), Q - 1).to(tl.int32)
                value_r = tl.gather(pr, offset, 0)
                value_i = tl.gather(pi, offset, 0)
                re = tl.where(boundary, 0.0, re) + tl.where(nz, value_r, 0.0)
                im = tl.where(boundary, 0.0, im) + tl.where(nz, value_i, 0.0)
                has = (has & ~boundary) | nz
                row = row + boundary.to(tl.int64)
                p = p + nz.to(tl.int64)
            strip_row_begin = tl.load(P + row, has & (row < M), 0).to(tl.int64)
            strip_row_end = tl.load(P + row + 1, has & (row < M), 0).to(tl.int64)
            full = has & (strip_row_begin >= p0) & (strip_row_end <= p)
            _csr_direct_store(Y, row, re, im, full, YS, COMPLEX)
            tail = has & ~full
            # If a strip contains only part of one row, keep it in its first slot.
            to_first = tail & (first_owner == row)
            first_re = tl.where(to_first, re, first_re)
            first_im = tl.where(to_first, im, first_im)
            first_active = first_active | to_first
            if HCU_FRAGMENT_ATOMICS:
                # HCU 0.7.1a1: avoid joined-record segmented-scan lowering in
                # mixed-owner CTAs. A strip owns at most a first and a last
                # partial row; complete rows were stored above. Submit each
                # partial exactly once, in the existing compute precision.
                # The single-owner CTA fast path and CUDA scan stay intact.
                _abc_merge_write(Y, first_owner, first_re, first_im, first_active,
                                 False, YS, COMPLEX, False, ATOMIC_SCOPE)
                _abc_merge_write(Y, row, re, im, tail & ~to_first,
                                 False, YS, COMPLEX, False, ATOMIC_SCOPE)
            else:
                boundary_owner = tl.reshape(tl.join(first_owner, last_owner), (2 * C,))
                rr = tl.reshape(tl.join(first_re, tl.where(tail & ~to_first, re, 0.0)), (2 * C,))
                ri = tl.reshape(tl.join(first_im, tl.where(tail & ~to_first, im, 0.0)), (2 * C,))
                live = tl.reshape(tl.join(first_active, tail & ~to_first), (2 * C,))
                slot = tl.arange(0, 2 * C)
                previous = tl.gather(boundary_owner, tl.maximum(slot - 1, 0), 0)
                following = tl.gather(boundary_owner, tl.minimum(slot + 1, 2 * C - 1), 0)
                head = (slot == 0) | (boundary_owner != previous)
                sr, si, sa, _ = tl.associative_scan((rr, ri, live, head), 0, _merge_event_scan)
                emit = sa & (boundary_owner < M) & ((slot == 2 * C - 1) | (boundary_owner != following))
                boundary_row_begin = tl.load(P + boundary_owner, emit, 0).to(tl.int64)
                boundary_row_end = tl.load(P + boundary_owner + 1, emit, 0).to(tl.int64)
                _abc_merge_write(Y, boundary_owner, sr, si, emit, (boundary_row_begin >= pb) & (boundary_row_end <= pe), YS, COMPLEX, True, ATOMIC_SCOPE)


@triton.jit
def abc_merge_smem_kernel(A, I, P, X, Y, M, Z, XS, YS,
                          C: tl.constexpr, L: tl.constexpr, FAST: tl.constexpr,
                          COMPLEX: tl.constexpr, ACC: tl.constexpr, ATOMIC_SCOPE: tl.constexpr,
                          HCU_VECTOR: tl.constexpr):
    Q: tl.constexpr = C * L
    start = tl.program_id(0).to(tl.int64) * Q
    total = tl.cast(M, tl.int64) + tl.cast(Z, tl.int64)
    edges = tl.minimum(start + tl.arange(0, 2).to(tl.int64) * Q, total)
    er, ep = _merge_event_corank(P, edges, M, Z, 2)
    pb, pe = tl.min(ep, 0), tl.max(ep, 0)
    if pb < pe:
        lane = tl.arange(0, Q).to(tl.int64)
        pr, pi = _short_row_product(A, I, X, pb + lane, pb + lane < pe, XS, COMPLEX, ACC)
        one = tl.full((), False, tl.int1)
        owner = tl.full((), 0, tl.int64)
        if FAST:
            pair = tl.where(tl.arange(0, 2) == 0, pb, pe - 1)
            own = _nnz_local_owner(P, pair, tl.full((2,), True, tl.int1), 0, M - 1, 2)
            owner = tl.min(own, 0)
            one = owner == tl.max(own, 0)
        if one:
            if HCU_VECTOR:
                _hcu_single_owner_write(Y, owner, tl.sum(pr, 0), tl.sum(pi, 0), False, YS, COMPLEX, False)
            else:
                _abc_merge_write(Y, owner, tl.sum(pr, 0), tl.sum(pi, 0), True, False, YS, COMPLEX, False, ATOMIC_SCOPE)
        else:
            sr = _abc_allocate(Q, ACC)
            tl.store(_abc_tle.gpu.local_ptr(sr, [lane]), pr)
            base_r = _abc_tle.gpu.local_ptr(sr, [0])
            if COMPLEX:
                si = _abc_allocate(Q, ACC)
                tl.store(_abc_tle.gpu.local_ptr(si, [lane]), pi)
                base_i = _abc_tle.gpu.local_ptr(si, [0])
            else:
                base_i = base_r
            tl.debug_barrier()
            _abc_event_consume(P, Y, base_r, base_i, pb, start, M, Z, YS, C, L, COMPLEX, ACC, ATOMIC_SCOPE)
            tl.debug_barrier()


@triton.jit
def _abc_layout_store(Y, row, re, im, valid, YS,
                      COMPLEX: tl.constexpr, EXPLICIT: tl.constexpr, LAYOUT: tl.constexpr):
    # Store has no results: 0.7's forward hint propagation does not reconcile
    # its independent pointer/value/mask operands. Give all three the row
    # slice encoding of the reduction, not a fresh default blocked encoding.
    offset = row.to(tl.int64) * tl.cast(YS, tl.int64)
    if COMPLEX:
        real_ptr, imag_ptr = Y + 2 * offset, Y + 2 * offset + 1
    else:
        real_ptr = Y + offset
    real_value = re.to(Y.dtype.element_ty)
    if COMPLEX:
        imag_value = im.to(Y.dtype.element_ty)
    if EXPLICIT:
        real_ptr = _abc_tle.gpu.set_layout(real_ptr, LAYOUT[1])
        real_value = _abc_tle.gpu.set_layout(real_value, LAYOUT[1])
        valid = _abc_tle.gpu.set_layout(valid, LAYOUT[1])
        if COMPLEX:
            imag_ptr = _abc_tle.gpu.set_layout(imag_ptr, LAYOUT[1])
            imag_value = _abc_tle.gpu.set_layout(imag_value, LAYOUT[1])
    tl.store(real_ptr, real_value, valid)
    if COMPLEX:
        tl.store(imag_ptr, imag_value, valid)


@triton.jit
def abc_vector_layout_kernel(A, I, P, X, Y, M, XS, YS,
                             K: tl.constexpr, EXPLICIT: tl.constexpr, LAYOUT: tl.constexpr,
                             COMPLEX: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(P + row).to(tl.int64)
    stop = tl.load(P + row + 1).to(tl.int64)
    # Use the same [1, K] computation in compiler and explicit modes; the
    # experiment varies layout only, not the number of rows or accumulators.
    lane_ids = tl.arange(0, K)
    if EXPLICIT:
        lane_ids = _abc_tle.gpu.set_layout(lane_ids, LAYOUT[2])
    lane = lane_ids[None, :].to(tl.int64)
    re, im = tl.zeros((1, K), ACC), tl.zeros((1, K), ACC)
    if EXPLICIT:
        re = _abc_tle.gpu.set_layout(re, LAYOUT[0])
        if COMPLEX:
            im = _abc_tle.gpu.set_layout(im, LAYOUT[0])
    for b in range(start, stop, K):
        pos = b + lane
        pr, pi = _short_row_product(A, I, X, pos, pos < stop, XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    output_row = row + tl.arange(0, 1).to(tl.int64)
    _abc_layout_store(Y, output_row, tl.sum(re, 1), tl.sum(im, 1), output_row < M,
                      YS, COMPLEX, EXPLICIT, LAYOUT)


@triton.jit
def abc_static_layout_kernel(A, I, P, X, Y, M, XS, YS,
                             R: tl.constexpr, V: tl.constexpr, EXPLICIT: tl.constexpr,
                             LAYOUT: tl.constexpr, COMPLEX: tl.constexpr, ACC: tl.constexpr):
    first = tl.program_id(0).to(tl.int64) * R
    row_ids = tl.arange(0, R)
    lane_ids = tl.arange(0, V)
    if EXPLICIT:
        # Equal R/V ranges are CSE'd before hint propagation. Separate them
        # with set_layout BEFORE casts/expand_dims give them hard row/lane
        # encodings. The shared range source then has only soft hints.
        row_ids = _abc_tle.gpu.set_layout(row_ids, LAYOUT[1])
        lane_ids = _abc_tle.gpu.set_layout(lane_ids, LAYOUT[2])
    row = first + row_ids.to(tl.int64)
    start = tl.load(P + row, row < M, 0).to(tl.int64)
    stop = tl.load(P + row + 1, row < M, 0).to(tl.int64)
    lane = lane_ids.to(tl.int64)
    offset = start[:, None] + lane[None, :]
    re, im = tl.zeros((R, V), ACC), tl.zeros((R, V), ACC)
    if EXPLICIT:
        re = _abc_tle.gpu.set_layout(re, LAYOUT[0])
        if COMPLEX:
            im = _abc_tle.gpu.set_layout(im, LAYOUT[0])
    # Keep scalar loop control outside the explicit row-slice graph. A rank-1
    # tl.max with a propagated encoding creates an invalid rank-0 slice in
    # 0.7. Scalar pointer loads have no distributed encoding. Both experiment
    # modes use this exact bound (and its extra 2*R pointer loads).
    max_length = tl.full((), 0, tl.int64)
    for r in tl.static_range(R):
        control_row = first + r
        control_start = tl.load(P + control_row, control_row < M, 0).to(tl.int64)
        control_stop = tl.load(P + control_row + 1, control_row < M, 0).to(tl.int64)
        max_length = tl.maximum(max_length, control_stop - control_start)
    for q in range(tl.cdiv(max_length, V)):
        pos = offset + q * V
        mask = (row[:, None] < M) & (pos < stop[:, None])
        pr, pi = _short_row_product(A, I, X, pos, mask, XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    _abc_layout_store(Y, row, tl.sum(re, 1), tl.sum(im, 1), row < M,
                      YS, COMPLEX, EXPLICIT, LAYOUT)


@triton.jit
def portfolio_storage_layout_kernel(A, I, P, X, Y, M, XS, YS,
                                    R: tl.constexpr, V: tl.constexpr, E: tl.constexpr,
                                    EXPLICIT: tl.constexpr, LAYOUT: tl.constexpr,
                                    COMPLEX: tl.constexpr, ACC: tl.constexpr):
    first = tl.program_id(0).to(tl.int64) * R
    row_ids, element_ids = tl.arange(0, R), tl.arange(0, V * E)
    if EXPLICIT:
        row_ids = _abc_tle.gpu.set_layout(row_ids, LAYOUT[1])
        element_ids = _abc_tle.gpu.set_layout(element_ids, LAYOUT[2])
    row = first + row_ids.to(tl.int64)
    begin = tl.load(P + row, row < M, 0).to(tl.int64)
    end = tl.load(P + row + 1, row < M, 0).to(tl.int64)
    offset = begin[:, None] + element_ids[None, :].to(tl.int64)
    re, im = tl.zeros((R, V * E), ACC), tl.zeros((R, V * E), ACC)
    if EXPLICIT:
        re = _abc_tle.gpu.set_layout(re, LAYOUT[0])
        if COMPLEX:
            im = _abc_tle.gpu.set_layout(im, LAYOUT[0])
    # Scalar control avoids the known rank-zero SlicedEncoding propagation
    # defect in 0.7; compiler/explicit modes keep this same control work.
    longest = tl.full((), 0, tl.int64)
    for r in tl.static_range(R):
        b = tl.load(P + first + r, first + r < M, 0).to(tl.int64)
        e = tl.load(P + first + r + 1, first + r < M, 0).to(tl.int64)
        longest = tl.maximum(longest, e - b)
    for q in range(tl.cdiv(longest, V * E)):
        pos = offset + q * V * E
        valid = (row[:, None] < M) & (pos < end[:, None])
        pr, pi = _short_row_product(A, I, X, pos, valid, XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
    _abc_layout_store(Y, row, tl.sum(re, 1), tl.sum(im, 1), row < M,
                      YS, COMPLEX, EXPLICIT, LAYOUT)


@triton.jit
def _alpha_owner_search(P, POS, LIVE, SEED, M, STEPS: tl.constexpr, PREDICT: tl.constexpr,
                        HCU_WINDOW: tl.constexpr = False):
    lo = tl.where(LIVE, SEED, 0).to(tl.int64)
    hi = tl.zeros(POS.shape, tl.int64) + tl.cast(M, tl.int64) - 1
    if PREDICT and HCU_WINDOW:
        # The worker's first owner or the preceding wave's last owner is
        # a lower bound. Split once at eight rows, then refine exactly.
        # A miss retains the entire suffix, including arbitrarily many
        # empty rows. Equality at an exclusive row end belongs on the right.
        probe = lo + tl.minimum(hi - lo, 7)
        end = tl.load(P + probe + 1, LIVE, 0).to(tl.int64)
        beyond = LIVE & (end <= POS)
        lo = tl.where(beyond, probe + 1, lo)
        hi = tl.where(LIVE & ~beyond, probe, hi)
    elif PREDICT:
        for _ in tl.static_range(3):
            end = tl.load(P + lo + 1, LIVE & (lo < M), 0).to(tl.int64)
            lo = tl.where(LIVE & (end <= POS) & (lo + 1 < M), lo + 1, lo)
        origin = lo
        reach = lo
        step = tl.full(POS.shape, 1, tl.int64)
        for _ in range(STEPS):
            end = tl.load(P + reach + 1, LIVE & (reach < M), 0).to(tl.int64)
            advance = LIVE & (end <= POS) & (reach + 1 < M)
            lo = tl.where(advance, reach + 1, lo)
            reach = tl.where(advance, tl.minimum(origin + step, M - 1), reach)
            remaining = tl.maximum(M - 1 - origin, 1)
            step = tl.where(step > remaining // 2, remaining, step * 2)
        hi = reach
    for _ in range(STEPS):
        active = LIVE & (lo < hi)
        mid = lo + (hi - lo) // 2
        end = tl.load(P + mid + 1, active, 0).to(tl.int64)
        right = active & (end <= POS)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    return tl.where(LIVE, lo, 0)


@triton.jit
def _alpha_tle_atomic(Y, OFFSET, VALUE, MASK, EXPLICIT: tl.constexpr, LAYOUT: tl.constexpr):
    pointer = Y + OFFSET
    if EXPLICIT:
        pointer = _abc_tle.gpu.set_layout(pointer, LAYOUT[0])
        VALUE = _abc_tle.gpu.set_layout(VALUE, LAYOUT[0])
        MASK = _abc_tle.gpu.set_layout(MASK, LAYOUT[0])
    tl.atomic_add(pointer, VALUE, MASK, sem="relaxed")


@triton.jit
def alpha_selective_tle_kernel(A, I, P, X, Y, M, Z, XS, YS,
                               W: tl.constexpr, V: tl.constexpr, Q: tl.constexpr,
                               STEPS: tl.constexpr, PREDICT: tl.constexpr, ALL: tl.constexpr,
                               COMPLEX: tl.constexpr, ACC: tl.constexpr,
                               EXPLICIT: tl.constexpr, LAYOUT: tl.constexpr):
    workers = tl.arange(0, W)
    lanes = tl.arange(0, V)
    if EXPLICIT:
        workers = _abc_tle.gpu.set_layout(workers, LAYOUT[1])
        lanes = _abc_tle.gpu.set_layout(lanes, LAYOUT[2])
    worker_begin = (tl.program_id(0).to(tl.int64) * W + workers.to(tl.int64)) * Q
    begin = worker_begin[:, None]
    lane = lanes[None, :]
    reverse = tl.broadcast_to(V - 1 - lane, (W, V))
    previous = tl.broadcast_to(tl.maximum(lane - 1, 0), (W, V))
    owner = tl.zeros((W, V), tl.int64)
    stop = tl.zeros((W, V), tl.int64)
    valid = tl.zeros((W, V), tl.int1)
    re, im = tl.zeros((W, V), ACC), tl.zeros((W, V), ACC)
    worker_seed = _alpha_owner_search(P, worker_begin, worker_begin < Z, tl.zeros((W,), tl.int64), M, STEPS, False)
    predict = tl.broadcast_to(worker_seed[:, None], (W, V))
    if EXPLICIT:
        owner = _abc_tle.gpu.set_layout(owner, LAYOUT[0])
        stop = _abc_tle.gpu.set_layout(stop, LAYOUT[0])
        valid = _abc_tle.gpu.set_layout(valid, LAYOUT[0])
        re = _abc_tle.gpu.set_layout(re, LAYOUT[0])
        im = _abc_tle.gpu.set_layout(im, LAYOUT[0])
        predict = _abc_tle.gpu.set_layout(predict, LAYOUT[0])
    # The bounded loop keeps rank/layout stable; Raw retains independent
    # lane search loops. This deliberate control difference is metadata.
    for block in range(Q // V):
        pos = begin + block * V + lane
        live = pos < Z
        miss = live & (~valid | (pos >= stop))
        search_seed = predict if PREDICT else tl.zeros((W, V), tl.int64)
        # Only the HCU route uses V=64.
        located = _alpha_owner_search(P, pos, miss, search_seed, M, STEPS, PREDICT, V == 64)
        next_owner = tl.where(miss, located, owner)
        if V == 64:
            next_stop = tl.where(miss, tl.load(P + next_owner + 1, miss, 0).to(tl.int64), stop)
        else:
            next_stop = tl.load(P + next_owner + 1, live, 0).to(tl.int64)
        changed = valid & (~live | (next_owner != owner))
        flush = tl.sum(changed.to(tl.int32), 1)[:, None] > 0
        ro = tl.gather(owner, reverse, 1)
        rv = tl.gather(valid, reverse, 1)
        rr = tl.gather(tl.where(valid, re, 0), reverse, 1)
        ii = tl.gather(tl.where(valid, im, 0), reverse, 1)
        rh = (lane == 0) | ~rv | (ro != tl.gather(ro, previous, 1))
        sr, si, _ = tl.associative_scan((rr, ii, rh), 1, _nnz_local_scan)
        sr, si = tl.gather(sr, reverse, 1), tl.gather(si, reverse, 1)
        head = valid & ((lane == 0) | (owner != tl.gather(owner, previous, 1)))
        emit = flush & head & (changed | ALL)
        address = tl.where(valid, owner, 0).to(tl.int64) * tl.cast(YS, tl.int64)
        _alpha_tle_atomic(Y, (2 if COMPLEX else 1) * address, sr, emit, EXPLICIT, LAYOUT)
        if COMPLEX:
            _alpha_tle_atomic(Y, 2 * address + 1, si, emit, EXPLICIT, LAYOUT)
        keep = head & ~changed & (not ALL)
        re = tl.where(flush, tl.where(keep, sr, 0), re)
        if COMPLEX:
            im = tl.where(flush, tl.where(keep, si, 0), im)
        owner, stop, valid = next_owner, next_stop, live
        pr, pi = _short_row_product(A, I, X, pos, live, XS, COMPLEX, ACC)
        re += pr
        if COMPLEX:
            im += pi
        last = tl.maximum(tl.minimum(Z - begin - block * V, V) - 1, 0).to(tl.int32)
        predict = tl.gather(owner, tl.broadcast_to(last, (W, V)), 1)
    # Final forced flush uses the same HEAD orientation.
    ro = tl.gather(owner, reverse, 1)
    rv = tl.gather(valid, reverse, 1)
    rr = tl.gather(tl.where(valid, re, 0), reverse, 1)
    ii = tl.gather(tl.where(valid, im, 0), reverse, 1)
    rh = (lane == 0) | ~rv | (ro != tl.gather(ro, previous, 1))
    sr, si, _ = tl.associative_scan((rr, ii, rh), 1, _nnz_local_scan)
    sr, si = tl.gather(sr, reverse, 1), tl.gather(si, reverse, 1)
    head = valid & ((lane == 0) | (owner != tl.gather(owner, previous, 1)))
    address = tl.where(valid, owner, 0).to(tl.int64) * tl.cast(YS, tl.int64)
    _alpha_tle_atomic(Y, (2 if COMPLEX else 1) * address, sr, head, EXPLICIT, LAYOUT)
    if COMPLEX:
        _alpha_tle_atomic(Y, 2 * address + 1, si, head, EXPLICIT, LAYOUT)


@triton.jit
def hcu_boundary_run_fixup(OWNER, PART, Y, M, SLOTS, YS,
                           COMPLEX: tl.constexpr, ACC: tl.constexpr, B: tl.constexpr):
    # Each CTA emits its first and last corank, in nondecreasing row order.
    # Exactly one program owns each run, even when a row spans many CTAs.
    start = tl.program_id(0).to(tl.int64)
    row = tl.load(OWNER + start)
    previous = tl.load(OWNER + (start - 1), start > 0, -1)
    if (row >= M) | (previous == row):
        return
    # Adjacent CTA boundaries usually form pairs. Search only on a longer run.
    limit = tl.cast(SLOTS, tl.int64)
    lo = start + 1
    if tl.load(OWNER + lo, lo < limit, -1) == row:
        lo += 1
        if tl.load(OWNER + lo, lo < limit, -1) == row:
            hi = limit
            while lo < hi:
                mid = lo + (hi - lo) // 2
                key = tl.load(OWNER + mid)
                lo = tl.where(key <= row, mid + 1, lo)
                hi = tl.where(key <= row, hi, mid)
    # Preserve the old B-wide lane accumulation and reduction order.
    lane = tl.arange(0, B).to(tl.int64)
    re, im = tl.zeros((B,), ACC), tl.zeros((B,), ACC)
    for base in range(start, lo, B):
        p = base + lane
        re += tl.load(PART + (2 if COMPLEX else 1) * p, p < lo, 0)
        if COMPLEX:
            im += tl.load(PART + 2 * p + 1, p < lo, 0)
    offset = row * tl.cast(YS, tl.int64)
    old = tl.load(Y + (2 if COMPLEX else 1) * offset)
    tl.store(Y + (2 if COMPLEX else 1) * offset, old + tl.sum(re, 0))
    if COMPLEX:
        old_im = tl.load(Y + 2 * offset + 1)
        tl.store(Y + 2 * offset + 1, old_im + tl.sum(im, 0))


@triton.jit
def hcu_boundary_batch_fixup(OWNER, PART, Y, M, SLOTS, YS,
                             ACC: tl.constexpr, B: tl.constexpr):
    # One wave64 handles B monotonically ordered slots. Only a run's first
    # slot owns its write, including when the run crosses a CTA boundary.
    lane = tl.arange(0, B).to(tl.int64)
    pos = tl.program_id(0).to(tl.int64) * B + lane
    limit = tl.cast(SLOTS, tl.int64)
    row = tl.load(OWNER + pos, pos < limit, -1)
    prev = tl.load(OWNER + (pos - 1), (pos > 0) & (pos < limit), -1)
    head = (pos < limit) & (row >= 0) & (row < M) & (prev != row)
    pair = head & (tl.load(OWNER + pos + 1, pos + 1 < limit, -1) == row)
    many = pair & (tl.load(OWNER + pos + 2, pos + 2 < limit, -1) == row)
    short = head & ~many
    left = tl.load(PART + pos, short, 0)
    right = tl.load(PART + pos + 1, short & pair, 0)
    dst = Y + tl.where(short, row, 0) * tl.cast(YS, tl.int64)
    old = tl.load(dst, short, 0)
    tl.store(dst, old + (left + right), short)

    # A spanning row can extend beyond this tile and even across many tiles.
    # Process only its elected head, retaining B-wide partial accumulation.
    # On gfx936 (FlagTree 0.7.1a1+hcu3.6) the two-wave loop-carried min
    # can mask off the LDS result writer before the next iteration reads
    # start. Keep both reductions wave-local, even for a 128-slot tile.
    start = tl.min(tl.where(many, pos, limit), 0)
    while start < limit:
        owner = tl.load(OWNER + start)
        lo = start + 3
        hi = limit
        while lo < hi:
            mid = lo + (hi - lo) // 2
            key = tl.load(OWNER + mid)
            lo = tl.where(key <= owner, mid + 1, lo)
            hi = tl.where(key <= owner, hi, mid)
        total = tl.zeros((B,), ACC)
        for base in range(start, lo, B):
            ix = base + lane
            total += tl.load(PART + ix, ix < lo, 0)
        address = Y + owner * tl.cast(YS, tl.int64)
        tl.store(address, tl.load(address) + tl.sum(total, 0))
        start = tl.min(tl.where(many & (pos >= lo), pos, limit), 0)


@triton.jit
def alpha_boundary_fixup(OWNER, PART, Y, M, SLOTS, YS,
                         COMPLEX: tl.constexpr, ACC: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lo = tl.full((), 0, tl.int64)
    hi = tl.cast(SLOTS, tl.int64)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        key = tl.load(OWNER + mid)
        lo = tl.where(key < row, mid + 1, lo)
        hi = tl.where(key < row, hi, mid)
    start = lo
    hi = tl.cast(SLOTS, tl.int64)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        key = tl.load(OWNER + mid)
        lo = tl.where(key <= row, mid + 1, lo)
        hi = tl.where(key <= row, hi, mid)
    lane = tl.arange(0, B).to(tl.int64)
    re, im = tl.zeros((B,), ACC), tl.zeros((B,), ACC)
    for base in range(start, lo, B):
        p = base + lane
        re += tl.load(PART + (2 if COMPLEX else 1) * p, p < lo, 0)
        if COMPLEX:
            im += tl.load(PART + 2 * p + 1, p < lo, 0)
    offset = row * tl.cast(YS, tl.int64)
    old = tl.load(Y + (2 if COMPLEX else 1) * offset)
    tl.store(Y + (2 if COMPLEX else 1) * offset, old + tl.sum(re, 0))
    if COMPLEX:
        old_im = tl.load(Y + 2 * offset + 1)
        tl.store(Y + 2 * offset + 1, old_im + tl.sum(im, 0))


def run_alpha_spmv(prepared, x, out, timing, phase, *, hcu_output_only=False, cuda_output_only=False):
    """AlphaSparse task families, invocation-local plans, unchanged Raw ABI."""
    from . import _spmv_csr_config as policy
    cuda_launch = getattr(prepared, "_cuda_launch", None) if not timing else None
    cfg, alg = prepared.config, policy.HCU_NON_VARIANTS.get(prepared.alg, prepared.alg)
    mode = policy.ALPHA_MODES.get(alg, 19)
    batch_fixup = prepared.alg == "csr_alpha_nnz_batch_raw"
    nnz_wave = batch_fixup or prepared.alg == "csr_alpha_nnz_wave_raw"
    raw = alg in policy.ALPHA_MODES
    scatter = mode == 26
    component = torch.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else torch.float32
    complex_input = prepared.data.is_complex()
    compute_dtype = (torch.complex128 if component == torch.float64 else torch.complex64) if complex_input else component
    m, z = prepared.n_rows, prepared.data.numel()
    output_rows = prepared.n_cols if scatter else m
    y = out if out is not None else torch.empty(output_rows, dtype=prepared.data.dtype, device=x.device)
    wave, warps = prepared.backend_caps.subgroup_width, cfg["num_warps"]
    threads = wave * warps
    width = (8 if component == torch.float64 else 4) * (2 if complex_input else 1)
    # Partial output paths target compute precision. Line and whole-row
    # bucket consumers keep private sums and only store the final result.
    accumulates = mode in (19, 20, 21, 23, 24, 26)
    extra = output_rows * width if accumulates and y.dtype != compute_dtype else 0
    if extra > cfg["workspace_limit_bytes"]:
        raise ValueError(f"{alg}: compute output requires {extra} workspace bytes")
    if m > (1 << 63) - 1 - z:
        raise ValueError("CSR event count exceeds int64")
    if mode in (20, 21) and threads * cfg["events_per_thread"] > 1024:
        raise ValueError("merge event tile exceeds 1024-entry shared staging")
    shared_capacity = 32784
    if policy.is_hcu_caps(prepared.backend_caps) and raw:
        shared_capacity = policy.hcu_alpha_resources(alg, cfg, prepared.backend_caps)["scratch_bytes"]
        if prepared.compiler_environment.get("raw_shared_capacity_bytes") != shared_capacity:
            raise RuntimeError("HCU Alpha Raw source does not match the prepared LDS configuration")
    if policy.is_hcu_caps(prepared.backend_caps) and mode in (20, 21, 22, 23, 24, 25):
        needed = shared_capacity
        if needed > prepared.backend_caps.shared_memory_per_block:
            raise policy.BackendCapabilityUnavailable(f"{alg}: insufficient declared LDS for {needed} bytes")
    descriptor_peak = 0

    def build():
        nonlocal descriptor_peak
        if mode not in (24, 25):
            return (), None
        ptr = prepared.kernel_indptr
        lengths = ptr[1:].to(torch.int64) - ptr[:-1].to(torch.int64)
        rows = torch.arange(m, dtype=torch.int64, device=x.device)
        limit = cfg["block_nnz"] if mode == 24 else cfg["long_threshold"]
        segment = cfg["block_nnz"] if mode == 24 else cfg["segment_nnz"]
        counts = (torch.where(lengths > limit, (lengths + segment - 1) // segment, 0)
                  if mode == 24 else (lengths > limit).to(torch.int64))
        offsets = torch.cumsum(counts, 0) - counts
        owners = torch.repeat_interleave(rows, counts)
        local = torch.arange(owners.numel(), dtype=torch.int64, device=x.device) - offsets[owners]
        begin = ptr[owners].to(torch.int64) + local * segment
        end = (torch.minimum(begin + segment, ptr[owners + 1].to(torch.int64))
               if mode == 24 else ptr[owners + 1].to(torch.int64))
        descriptors = torch.stack((owners, begin, end), 1).contiguous()
        lists = () if mode == 24 else (rows[lengths < cfg["short_threshold"]],
            rows[(lengths >= cfg["short_threshold"]) & (lengths <= limit)])
        descriptor_peak = (lengths.numel() + rows.numel() + counts.numel() + offsets.numel() +
            owners.numel() + local.numel() + begin.numel() + end.numel() + descriptors.numel() +
            sum(t.numel() for t in lists)) * 8
        return lists, descriptors

    if mode in (24, 25):
        (lists, descriptors), process_ms = phase(build, timing)
    else:
        lists, descriptors, process_ms = (), None, 0.0 if timing else None
    numeric_peak = extra
    batches = 0
    run_batches = 0
    plan = "gpu_long_segments" if mode == 24 else "gpu_length_buckets_whole_rows" if mode == 25 else "fused_partition" if mode == 18 else "inline_worker_seed" if mode == 19 else "none"

    def compute():
        nonlocal numeric_peak, descriptor_peak, batches, run_batches
        data = prepared.data.resolve_conj().resolve_neg()
        vector = x.resolve_conj().resolve_neg()
        target = torch.empty(output_rows, dtype=compute_dtype, device=y.device) if extra else y
        if accumulates:
            target.zero_()
        view = lambda t: torch.view_as_real(t) if complex_input else t
        types = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2,
                 torch.float64: 3, torch.complex64: 2, torch.complex128: 3}

        def launch(which, grid, q, option=0, flags=0, aux=None, count=None):
            if not grid:
                return
            if policy.is_hcu_caps(prepared.backend_caps) and "hcu_non_mode" in prepared.compiler_environment:
                env = prepared.compiler_environment
                if which != env["hcu_non_mode"] or q != env["hcu_non_q"]:
                    raise RuntimeError("HCU Non Raw mode/width differs from the prepared source")
            # Triton specializes even the unused auxiliary pointer. Reuse the
            # real component view there while preserving actual plan buffers.
            target_arg = view(target)
            cache = prepared._hcu_launch if hcu_output_only and which in (16, 17, 18, 22) else None
            if hcu_output_only and which == 21:
                cache = getattr(prepared._hcu_launch, "merge_main", None)
            if cuda_launch:
                if which in (16, 17, 18, 22):
                    invoke = cuda_launch.bind(portfolio_raw_kernel, (grid,))
                else:
                    invoke = cuda_launch.bind_stage(("alpha", which, q), portfolio_raw_kernel, (grid,))
            else:
                invoke = cache.bind(portfolio_raw_kernel, (grid,)) if cache else portfolio_raw_kernel[(grid,)]
            compiled = invoke(
                view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), target_arg,
                target_arg if aux is None else aux, m if count is None else count, z,
                vector.stride(0), target.stride(0), FUNCTION=prepared.raw_function,
                FAMILY=int(prepared.raw_function._flagsparse_raw_family.split(".")[1]),
                TYPE=types[data.dtype], IBITS=64 if prepared.kernel_indices.dtype == torch.int64 else 32,
                PBITS=64 if prepared.kernel_indptr.dtype == torch.int64 else 32,
                YTYPE=types[target.dtype], COMPUTE64=component == torch.float64, COMPLEX=complex_input,
                MODE=which, Q=q, REUSE=option, FLUSH=flags,
                CONJ=scatter and int(prepared.op) == 2, DIAGNOSTICS=which == 21,
                num_warps=warps, num_stages=1, enable_fp_fusion=False)
            _portfolio_compiled(compiled, prepared.alg + f":mode{which}")

        if not raw:
            if z:
                grid = (triton.cdiv(z, cfg["nnz_per_warp"] * warps),)
                invoke = (cuda_launch.bind_stage("selective", alpha_selective_tle_kernel, grid) if cuda_launch
                          else alpha_selective_tle_kernel[grid])
                compiled = invoke(
                    view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(target),
                    m, z, vector.stride(0), target.stride(0), W=warps, V=wave, Q=cfg["nnz_per_warp"],
                    STEPS=max(1, m.bit_length()), PREDICT=cfg["search_mode"] == "predictive",
                    ALL=cfg["flush_mode"] == "all", COMPLEX=complex_input,
                    ACC=tl.float64 if component == torch.float64 else tl.float32,
                    EXPLICIT=cfg["layout_mode"] == "explicit", LAYOUT=prepared.thread_layout,
                    num_warps=warps, num_stages=1, enable_fp_fusion=False)
                _portfolio_compiled(compiled, alg)
        elif mode == 16:
            launch(mode, triton.cdiv(m, threads), cfg["unroll"])
        elif mode in (17, 18, 26):
            v = cfg["lanes_per_row"] or next((v for bound, v in ((4, 2), (8, 4), (16, 8), (32, 16)) if z / max(m, 1) < bound), wave)
            if policy.is_hcu_caps(prepared.backend_caps) and not cfg["lanes_per_row"]:
                v = policy.hcu_alpha_vector_width(z, m)
            grid = cfg["grid_blocks"] if mode == 18 and m else triton.cdiv(m, threads // v)
            launch(mode, grid, cfg["lanes_per_row"] if mode == 18 else v, int(cfg["aligned"]))
        elif mode == 19:
            launch(mode, triton.cdiv(z, warps * cfg["nnz_per_warp"]), cfg["nnz_per_warp"],
                   int(cfg["search_mode"] == "predictive"), int(cfg["flush_mode"] == "all"))
        elif mode in (20, 21):
            ipt = cfg["events_per_thread"]
            total = triton.cdiv(z if nnz_wave else m + z, ipt)
            if mode == 20:
                launch(mode, triton.cdiv(total, threads), ipt)
            elif total:
                available = cfg["workspace_limit_bytes"] - extra
                # A segmented wave has two records per wave rather than per CTA.
                records = 2 * warps if nnz_wave else 2
                capacity = available // (records * width) * threads
                if capacity < threads:
                    raise ValueError("boundary merge workspace cannot hold one CTA")
                for first in range(0, total, capacity):
                    count = min(capacity, triton.cdiv(total - first, threads) * threads)
                    slots = records * (count // threads)
                    aux = torch.empty(16 + slots * (8 + width), dtype=torch.uint8, device=x.device)
                    # CUDA V2 and the HCU grid variants infer the first header
                    # from gridDim.x instead of copying two integers from host.
                    # Later batches still carry their 64-bit event offset.
                    implicit = first == 0 and (nnz_wave or prepared.alg == "csr_alpha_merge_grid_raw"
                                                or (cuda_output_only and cuda_launch is not None))
                    if not implicit:
                        aux[:16].view(torch.int64).copy_(torch.tensor([first, slots], dtype=torch.int64, device=x.device))
                    launch(mode, count // threads, ipt, option=int(implicit), aux=aux)
                    owner = aux[16:16 + slots * 8].view(torch.int64)
                    partial = aux[16 + slots * 8:].view(component)
                    if (m and policy.is_hcu_caps(prepared.backend_caps)
                            and prepared.compiler_environment.get("hcu_non_mode") == 21
                            and (nnz_wave or slots < m)):
                        run_batches += 1
                        # The workspace remains local to this invocation. Recheck
                        # both offset views and the batch size on every launch.
                        fixup = getattr(prepared._hcu_launch, "merge_fixup", None) if hcu_output_only else None
                        kernel = hcu_boundary_batch_fixup if batch_fixup else hcu_boundary_run_fixup
                        grid = (triton.cdiv(slots, 128) if batch_fixup else slots,)
                        invoke_fixup = fixup.bind(kernel, grid) if fixup else kernel[grid]
                        invoke_fixup(
                            owner, partial, view(target), m, slots, target.stride(0),
                            ACC=tl.float64 if component == torch.float64 else tl.float32,
                            **({} if batch_fixup else {"COMPLEX": complex_input}),
                            B=128, num_warps=1 if batch_fixup else 2, num_stages=1, enable_fp_fusion=False)
                    elif m:
                        invoke_fixup = (cuda_launch.bind_stage("fixup", alpha_boundary_fixup, (m,))
                                        if cuda_launch else alpha_boundary_fixup[(m,)])
                        invoke_fixup(owner, partial, view(target), m, slots, target.stride(0),
                            COMPLEX=complex_input, ACC=tl.float64 if component == torch.float64 else tl.float32,
                            B=128 if policy.is_hcu_caps(prepared.backend_caps) else 256,
                            num_warps=2 if policy.is_hcu_caps(prepared.backend_caps) else 4,
                            num_stages=1, enable_fp_fusion=False)
                    numeric_peak = max(numeric_peak, extra + slots * width)
                    descriptor_peak = max(descriptor_peak, 16 + slots * 8)
                    batches += 1
                    del owner, partial, aux
        elif mode in (22, 23, 24):
            v = 1 if cfg["reducer"] == "direct" else cfg["lanes_per_row"]
            flags = v | (256 if cfg["reducer"] == "coalesced" else 0)
            q = cfg["block_nnz"]
            launch(mode, triton.cdiv(z, q) if mode == 23 else triton.cdiv(m, cfg["rows_per_window"]),
                   q, cfg.get("rows_per_window", 0), flags)
            if mode == 24 and descriptors.numel():
                launch(28, descriptors.shape[0], q, aux=descriptors)
        else:
            for rows, v in zip(lists, (1, cfg["lanes_per_row"])):
                launch(25, triton.cdiv(rows.numel(), threads // v), v, aux=rows, count=rows.numel())
            if descriptors.numel():
                launch(29, descriptors.shape[0], cfg["segment_nnz"], aux=descriptors)
        if target is not y:
            y.copy_(target)

    if hcu_output_only or cuda_output_only:
        compute()
        return y
    _, compute_ms = phase(compute, timing)
    environment = prepared.compiler_environment
    if nnz_wave:
        path = "nnz_wave_batch128" if batch_fixup else "nnz_wave_segments"
        environment = dict(environment, hcu_variant_path=path if batches else "empty_csr")
    elif prepared.alg in ("csr_alpha_merge_run_boundary_raw", "csr_alpha_merge_grid_raw"):
        path = ("baseline_row_search" if not run_batches else
                "boundary_runs" if run_batches == batches else "mixed_boundary_batches")
        if prepared.alg == "csr_alpha_merge_grid_raw" and batches:
            path = "grid_" + path
        environment = dict(environment, hcu_variant_path=path)
    return y, dict(process_cpu_ms=0.0, process_gpu_ms=process_ms if timing else None,
        compute_ms=compute_ms, compute_dtype=str(compute_dtype).removeprefix("torch."),
        output_dtype=str(y.dtype).removeprefix("torch."), implementation_version=2,
        **environment, uses_tle=raw or cfg.get("layout_mode") == "explicit",
        uses_tle_raw=raw, alpha_mode=mode, plan_strategy=plan, cross_call_plan_cache=False,
        alpha_family=alg, shared_static_capacity_bytes=shared_capacity if raw and mode in (20, 21, 22, 23, 24, 25) else 0,
        descriptor_accounting="explicit_plan_buffers_excludes_framework_temporaries",
        descriptor_peak_bytes=descriptor_peak, workspace_peak_bytes=numeric_peak, boundary_batches=batches,
        long_task_count=descriptors.shape[0] if descriptors is not None else 0,
        long_task_kind="segment" if mode == 24 else "whole_row" if mode == 25 else "none",
        floating_point_atomic=alg in policy.ALPHA_ATOMIC,
        output_buffer_identity="compute_precision_buffer" if extra else "output",
        initialization="compute_target_zero" if accumulates else "kernel_writes_all_rows",
        output_conversion="final_copy_cast" if extra else "final_store",
        x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
        transpose_strategy="native_csr_scatter" if scatter else "none",
        execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
        execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
        validation="hardware_unverified")


def run_portfolio(prepared, x, out, timing, phase, *, cuda_output_only=False):
    cuda_launch = getattr(prepared, "_cuda_launch", None) if not timing else None
    alg, cfg = prepared.alg, prepared.config
    atomic = alg == "csr_cursor_stream_atomic"
    complex_input = prepared.data.is_complex()
    component = torch.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else torch.float32
    compute_dtype = (torch.complex128 if component == torch.float64 else torch.complex64) if complex_input else component
    with _portfolio_stage("output_allocation"):
        y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    width = (8 if component == torch.float64 else 4) * (2 if complex_input else 1)
    extra = prepared.n_rows * width if atomic and y.dtype != compute_dtype else 0
    if atomic and extra > cfg["workspace_limit_bytes"]:
        raise ValueError(f"{alg} numeric workspace {extra} exceeds workspace_limit_bytes")

    def compute():
        with _portfolio_stage("view_materialization"):
            data, vector = prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg()
        with _portfolio_stage("workspace_allocation"):
            target = torch.empty(prepared.n_rows, dtype=compute_dtype, device=y.device) if extra else y
        if atomic:
            with _portfolio_stage("initialization"):
                target.zero_()
        if alg == "csr_storage_layout_reduce":
            if prepared.n_rows:
                view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
                with _portfolio_stage("launch"):
                    grid = (triton.cdiv(prepared.n_rows, cfg["rows_per_group"]),)
                    invoke = cuda_launch.bind(portfolio_storage_layout_kernel, grid) if cuda_launch else portfolio_storage_layout_kernel[grid]
                    kernel = invoke(
                        view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(target),
                        prepared.n_rows, vector.stride(0), target.stride(0),
                        R=cfg["rows_per_group"], V=cfg["lanes_per_row"], E=cfg["elements_per_lane"],
                        EXPLICIT=cfg["layout_mode"] == "explicit", LAYOUT=prepared.thread_layout,
                        COMPLEX=complex_input, ACC=tl.float64 if component == torch.float64 else tl.float32,
                        num_warps=cfg["num_warps"], num_stages=1, enable_fp_fusion=False)
                _portfolio_compiled(kernel, alg)
        elif alg in ("csr_warp_private_reduce", "csr_cursor_stream_atomic"):
            launch_w1_raw(prepared.raw_function, data, prepared.kernel_indices, prepared.kernel_indptr,
                vector, target, mode="csr_stream" if atomic else "csr_warp",
                n_rows=prepared.n_rows, nnz=data.numel(), config=cfg, cuda_launch=cuda_launch)
        else:
            raise ValueError(f"unrouted portfolio algorithm {alg}")
        if target is not y:
            with _portfolio_stage("output_conversion"):
                y.copy_(target)

    if cuda_output_only:
        compute()
        return y
    _, compute_ms = phase(compute, timing)
    return y, dict(process_cpu_ms=0.0, process_gpu_ms=0.0 if timing else None, compute_ms=compute_ms,
        execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
        execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
        **prepared.compiler_environment, validation="hardware_unverified", implementation_version=1,
        compute_dtype=str(compute_dtype).removeprefix("torch."), output_dtype=str(y.dtype).removeprefix("torch."),
        plan_strategy="no_runtime_plan",
        workspace_peak_bytes=extra, descriptor_peak_bytes=0,
        output_buffer_identity="compute_precision_buffer" if extra else "output",
        initialization="compute_target_zero" if atomic else "kernel_writes_all_rows",
        output_conversion="final_copy_cast" if extra else "final_store",
        x_stride=tuple(x.stride()), y_stride=tuple(y.stride()),
        layout_mode=cfg.get("layout_mode"), elements_per_lane=cfg.get("elements_per_lane"),
        nnz_per_warp=cfg.get("nnz_per_warp"), owner_reuse=cfg.get("owner_reuse"),
        flush_mode=cfg.get("flush_mode"), kernel_boundary="prepared_run_compute")


def run_abc(prepared, x, out, timing, phase, *, hcu_output_only=False, cuda_output_only=False):
    from . import _spmv_csr_config as policy
    cuda_launch = getattr(prepared, "_cuda_launch", None) if not timing else None
    alg, cfg = policy.HCU_NON_VARIANTS.get(prepared.alg, prepared.alg), prepared.config
    atomic = alg in policy.ABC_ATOMIC_ALGORITHMS
    complex_input = prepared.data.is_complex()
    component = torch.float64 if prepared.data.dtype in (torch.float32, torch.float64, torch.complex128) else torch.float32
    dtype = (torch.complex128 if component == torch.float64 else torch.complex64) if complex_input else component
    y = out if out is not None else torch.empty(prepared.n_rows, dtype=prepared.data.dtype, device=x.device)
    channels = 2 if complex_input else 1
    width = (8 if component == torch.float64 else 4) * channels
    extra = prepared.n_rows * width if atomic and y.dtype != dtype else 0
    if atomic and extra > cfg["workspace_limit_bytes"]:
        raise ValueError(f"{alg} numeric workspace {extra} exceeds workspace_limit_bytes")
    if prepared.n_rows > (1 << 63) - 1 - prepared.data.numel():
        raise ValueError("CSR row/NNZ event count exceeds int64")

    def compute():
        data, vector = prepared.data.resolve_conj().resolve_neg(), x.resolve_conj().resolve_neg()
        target = torch.empty(prepared.n_rows, dtype=dtype, device=y.device) if extra else y
        view = lambda tensor: torch.view_as_real(tensor) if complex_input else tensor
        args = (view(data), prepared.kernel_indices, prepared.kernel_indptr, view(vector), view(target))
        launch = dict(COMPLEX=complex_input, ACC=tl.float64 if component == torch.float64 else tl.float32,
                      num_warps=cfg["num_warps"], num_stages=1, enable_fp_fusion=False)
        m, z, xs, ys = prepared.n_rows, data.numel(), vector.stride(0), target.stride(0)
        if atomic:
            target.zero_()
        if m and (z or not atomic):
            if alg == "csr_aligned_vector_reduce":
                invoke = (cuda_launch.bind(abc_aligned_vector_kernel, (m,)) if cuda_launch
                          else abc_aligned_vector_kernel[(m,)])
                invoke(*args, m, xs, ys, K=cfg["block_nnz"], D=cfg["alignment_nnz"], **launch)
            elif (alg == "csr_rowwindow_smem_reduce" and policy.is_hcu_caps(prepared.backend_caps)
                  and prepared.compiler_environment.get("hcu_single_window")):
                rows = prepared.compiler_environment.get("hcu_wave_rows", cfg["rows_per_group"])
                if "hcu_wave_rows" in prepared.compiler_environment:
                    launch["num_warps"] = 1
                grid = (triton.cdiv(m, rows),)
                cache = prepared._hcu_launch if hcu_output_only else None
                (cache.bind(abc_hcu_rowwindow_single_kernel, grid) if cache else abc_hcu_rowwindow_single_kernel[grid])(
                    *args, m, xs, ys, T=cfg["block_nnz"], R=rows, V=cfg["lanes_per_row"], **launch)
            elif alg == "csr_rowwindow_smem_reduce":
                grid = (triton.cdiv(m, cfg["rows_per_group"]),)
                invoke = cuda_launch.bind(abc_rowwindow_smem_kernel, grid) if cuda_launch else abc_rowwindow_smem_kernel[grid]
                invoke(
                    *args, m, xs, ys, T=cfg["block_nnz"], R=cfg["rows_per_group"], V=cfg["lanes_per_row"], **launch)
            elif alg == "csr_flat_smem_atomic":
                grid = (triton.cdiv(z, cfg["block_nnz"]),)
                invoke = cuda_launch.bind_stage("flat", abc_flat_smem_kernel, grid) if cuda_launch else abc_flat_smem_kernel[grid]
                invoke(
                    *args, m, z, xs, ys, T=cfg["block_nnz"], R=cfg["rows_per_group"], V=cfg["lanes_per_row"],
                    HCU_VECTOR=cfg.get("hcu_vector_write", False), **launch)
            elif alg == "csr_merge_classified_atomic":
                q = cfg["strips_per_program"] * cfg["events_per_strip"]
                grid = (triton.cdiv(m + z, q),)
                invoke = (cuda_launch.bind_stage("classified", abc_merge_classified_kernel, grid) if cuda_launch
                          else abc_merge_classified_kernel[grid])
                invoke(*args, m, z, xs, ys,
                    C=cfg["strips_per_program"], L=cfg["events_per_strip"], FAST=cfg["single_row_fastpath"],
                    HCU_FRAGMENT_ATOMICS=(policy.is_hcu_caps(prepared.backend_caps)
                                          and cfg["hcu_fragment_merge"] == "strip_atomics"),
                    ATOMIC_SCOPE=cfg.get("hcu_atomic_scope", "gpu"), HCU_VECTOR=cfg.get("hcu_vector_write", False),
                    **launch)
            elif alg == "csr_merge_smem_atomic":
                q = cfg["strips_per_program"] * cfg["events_per_strip"]
                grid = (triton.cdiv(m + z, q),)
                invoke = (cuda_launch.bind_stage("merge", abc_merge_smem_kernel, grid) if cuda_launch
                          else abc_merge_smem_kernel[grid])
                invoke(*args, m, z, xs, ys,
                    C=cfg["strips_per_program"], L=cfg["events_per_strip"], FAST=cfg["single_row_fastpath"],
                    ATOMIC_SCOPE=cfg.get("hcu_atomic_scope", "gpu"), HCU_VECTOR=cfg.get("hcu_vector_write", False),
                    **launch)
            elif alg == "csr_vector_layout_reduce":
                invoke = (cuda_launch.bind(abc_vector_layout_kernel, (m,)) if cuda_launch
                          else abc_vector_layout_kernel[(m,)])
                invoke(*args, m, xs, ys, K=cfg["block_nnz"],
                    EXPLICIT=cfg["layout_mode"] == "explicit", LAYOUT=prepared.thread_layout, **launch)
            elif prepared.alg == "csr_row_register_pair_tle":
                r, v, steps, narrow = prepared.compiler_environment["hcu_register_tile"]
                grid = (triton.cdiv(m, r),)
                cache = prepared._hcu_launch if hcu_output_only else None
                invoke = cache.bind(hcu_low_pair_kernel, grid) if cache else hcu_low_pair_kernel[grid]
                compiled = invoke(*args, m, xs, ys, R=r, V=v, STEPS=steps, NARROW=narrow,
                                  EXPLICIT=True, LAYOUT=prepared.thread_layout, STAGES=1,
                                  num_warps=cfg["num_warps"], num_stages=1, enable_fp_fusion=False)
                _portfolio_compiled(compiled, prepared.alg)
            elif (prepared.alg == "csr_row_register_tle"
                  and prepared.compiler_environment.get("hcu_register_tile")):
                r, v, steps, narrow = prepared.compiler_environment["hcu_register_tile"]
                grid = (triton.cdiv(m, r),)
                cache = prepared._hcu_launch if hcu_output_only else None
                invoke = cache.bind(hcu_row_register_kernel, grid) if cache else hcu_row_register_kernel[grid]
                invoke(*args, m, xs, ys, R=r, V=v, STEPS=steps, NARROW=narrow,
                       LAYOUT=prepared.thread_layout, ACC=tl.float64 if component == torch.float64 else tl.float32,
                       num_warps=cfg["num_warps"], num_stages=1, enable_fp_fusion=False)
            elif alg == "csr_static_layout_reduce":
                grid = (triton.cdiv(m, cfg["rows_per_group"]),)
                invoke = cuda_launch.bind(abc_static_layout_kernel, grid) if cuda_launch else abc_static_layout_kernel[grid]
                invoke(
                    *args, m, xs, ys, R=cfg["rows_per_group"], V=cfg["lanes_per_row"],
                    EXPLICIT=cfg["layout_mode"] == "explicit", LAYOUT=prepared.thread_layout, **launch)
            else:
                raise ValueError(f"unrouted ABC algorithm {alg}")
        if target is not y:
            y.copy_(target)

    if hcu_output_only or cuda_output_only:
        compute()
        return y
    _, compute_ms = phase(compute, timing)
    tile = cfg.get("block_nnz", cfg.get("strips_per_program", 0) * cfg.get("events_per_strip", 0))
    smem = tile * width if alg in ("csr_rowwindow_smem_reduce", "csr_flat_smem_atomic", "csr_merge_smem_atomic") else 0
    return y, dict(process_cpu_ms=0.0, process_gpu_ms=0.0 if timing else None, compute_ms=compute_ms,
        execution_indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
        execution_indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
        **prepared.compiler_environment, validation="hardware_unverified", plan_strategy="inside_compute_kernel",
        workspace_peak_bytes=extra, descriptor_peak_bytes=0, shared_product_bytes_per_cta=smem,
        output_buffer_identity="compute_precision_buffer" if extra else "output",
        initialization="compute_target_zero" if atomic else "kernel_writes_all_rows",
        output_conversion="final_copy_cast" if extra else "final_store",
        layout_contract=("parent_row_lane_slices" if cfg.get("layout_mode") == "explicit" else "compiler"),
        loop_bound_strategy=("adjacent_pointer_fold" if prepared.alg == "csr_row_register_pair_tle"
                             and not prepared.compiler_environment["hcu_register_tile"][2]
                             else "prepared_max" if "hcu_register_tile" in prepared.compiler_environment
                             else "scalar_row_pointer_fold" if alg == "csr_static_layout_reduce" else "native"),
        control_pointer_loads_model_per_cta=(cfg["rows_per_group"] + 1 if prepared.alg == "csr_row_register_pair_tle"
                                            and not prepared.compiler_environment["hcu_register_tile"][2]
                                            else 2 * cfg["rows_per_group"] if alg == "csr_static_layout_reduce"
                                            and "hcu_register_tile" not in prepared.compiler_environment else 0),
        fragment_merge_strategy=(cfg["hcu_fragment_merge"] if policy.is_hcu_caps(prepared.backend_caps)
                                 else "cta_segmented_scan") if alg == "csr_merge_classified_atomic" else "native",
        atomic_memory_scope=cfg.get("hcu_atomic_scope", "gpu") if alg in (
            "csr_merge_classified_atomic", "csr_merge_smem_atomic") else None,
        atomic_scope=("strip_boundary_fragments" if alg == "csr_merge_classified_atomic" and policy.is_hcu_caps(prepared.backend_caps)
                      and cfg["hcu_fragment_merge"] == "strip_atomics"
                      else "cross_program_row_fragments" if alg == "csr_merge_classified_atomic"
                      else "all_local_fragments" if atomic else "none"),
        x_stride=tuple(x.stride()), y_stride=tuple(y.stride()))
