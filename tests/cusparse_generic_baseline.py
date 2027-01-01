# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native Generic API baselines for the benchmark scripts.

Explicit CSR/COO/CSC type-combination benchmarks select ``backend="cuda"``
or ``backend="rocm"`` for direct cuSPARSE or hipSPARSE calls. Legacy callers
that omit backend retain their original cuSPARSE-only behavior.

SpVV, Axpby and SELL SpMV for the q4 operators, plus CSR/COO/CSC SpMV, CSR/COO SpMM
and CSR SDDMM for the q4 *variants* of existing operators: the mixed-precision and
integer type combinations (f16 -> f32, i8 -> i32, real A x complex x, ...) that
the CuPy-based baselines of the existing scripts cannot express.

ctypes over the generic API, so no CuPy build is needed (CuPy wraps none of these).
Descriptors are created once in ``prepare``; ``run`` issues only the library call,
so the timed window holds the same work as FlagSparse's run step.

The registered SpMV/SpMM adapters use the detected CUDA or HIP backend. Other
historical entry points remain CUDA-only. Unsupported native combinations write
an empty vendor time and a reason; no promoted or converted substitute is timed.
"""

import ctypes
import ctypes.util

import torch

_CUDA_TYPES = {
    torch.float16: 2,
    torch.bfloat16: 14,
    torch.float32: 0,
    torch.float64: 1,
    torch.complex64: 4,
    torch.complex128: 5,
    torch.int8: 3,
    torch.int32: 10,
}
_INDEX_32I = 2
_INDEX_64I = 3
_BASE_ZERO = 0
_OP = {"non": 0, "trans": 1, "conj": 2}
_SPMV_SELL_ALG1 = 5
_ALG_DEFAULT = 0
# NVIDIA HPC SDK 25.9 CUDA interfaces, cusparseSpMMAlg_t (CUDA only).
_CUDA_SPMM_ALGORITHMS = {"default": 0, "csr_alg1": 4, "csr_alg2": 6, "csr_alg3": 12}
_ORDER_COL, _ORDER_ROW = 1, 2

_LIB = None
_LIB_ERROR = None
_HANDLE = None

_P = ctypes.c_void_p
_PP = ctypes.POINTER(ctypes.c_void_p)
_I = ctypes.c_int
_I64 = ctypes.c_int64
_SIGNATURES = {
    "cusparseCreate": [_PP],
    "cusparseSetStream": [_P, _P],
    "cusparseCreateSpVec": [_PP, _I64, _I64, _P, _P, _I, _I, _I],
    "cusparseDestroySpVec": [_P],
    "cusparseCreateDnVec": [_PP, _I64, _P, _I],
    "cusparseDestroyDnVec": [_P],
    "cusparseCreateSlicedEll": [_PP, _I64, _I64, _I64, _I64, _I64, _P, _P, _P, _I, _I, _I, _I],
    "cusparseDestroySpMat": [_P],
    "cusparseSpVV_bufferSize": [_P, _I, _P, _P, _P, _I, ctypes.POINTER(ctypes.c_size_t)],
    "cusparseSpVV": [_P, _I, _P, _P, _P, _I, _P],
    "cusparseAxpby": [_P, _P, _P, _P, _P],
    "cusparseSpMV_bufferSize": [_P, _I, _P, _P, _P, _P, _P, _I, _I, ctypes.POINTER(ctypes.c_size_t)],
    "cusparseSpMV": [_P, _I, _P, _P, _P, _P, _P, _I, _I, _P],
    "cusparseCreateCsr": [_PP, _I64, _I64, _I64, _P, _P, _P, _I, _I, _I, _I],
    "cusparseCreateCsc": [_PP, _I64, _I64, _I64, _P, _P, _P, _I, _I, _I, _I],
    "cusparseCreateCoo": [_PP, _I64, _I64, _I64, _P, _P, _P, _I, _I, _I],
    "cusparseCreateDnMat": [_PP, _I64, _I64, _I64, _P, _I, _I],
    "cusparseCreateBlockedEll": [_PP, _I64, _I64, _I64, _I64, _P, _P, _I, _I, _I],
    "cusparseDestroyDnMat": [_P],
    "cusparseSpMM_bufferSize": [_P, _I, _I, _P, _P, _P, _P, _P, _I, _I, ctypes.POINTER(ctypes.c_size_t)],
    "cusparseSpMM": [_P, _I, _I, _P, _P, _P, _P, _P, _I, _I, _P],
    "cusparseSDDMM_bufferSize": [_P, _I, _I, _P, _P, _P, _P, _P, _I, _I, ctypes.POINTER(ctypes.c_size_t)],
    "cusparseSDDMM_preprocess": [_P, _I, _I, _P, _P, _P, _P, _P, _I, _I, _P],
    "cusparseSDDMM": [_P, _I, _I, _P, _P, _P, _P, _P, _I, _I, _P],
}


class _GenericLibrary:
    """Bind each generic API entry point only when its operation needs it.

    For example, an installation without SELL must still be usable for CSR
    SpMV. Missing operation symbols are distinct from a missing shared library.
    """

    def __init__(self, library):
        self.library = library

    def __getattr__(self, name):
        if name not in _SIGNATURES:
            raise AttributeError(name)
        try:
            function = getattr(self.library, name)
        except AttributeError as exc:
            raise NotImplementedError(f"cuSPARSE library does not provide {name}") from exc
        function.argtypes = _SIGNATURES[name]
        function.restype = _I
        setattr(self, name, function)
        return function


def _lib():
    global _LIB, _LIB_ERROR
    if _LIB is not None:
        return _LIB
    if _LIB_ERROR is not None:
        raise RuntimeError(_LIB_ERROR)
    names = [ctypes.util.find_library("cusparse"), "libcusparse.so.12", "libcusparse.so"]
    for name in filter(None, names):
        try:
            lib = _GenericLibrary(ctypes.CDLL(name))
            # Validate the common handle/stream contract without requiring
            # unrelated sparse formats or operations to be installed.
            lib.cusparseCreate
            lib.cusparseSetStream
            _LIB = lib
            return lib
        except (OSError, NotImplementedError) as exc:
            _LIB_ERROR = f"cannot load cuSPARSE generic API from {name}: {exc}"
    raise RuntimeError(_LIB_ERROR or "libcusparse not found")


def skip_reason():
    """None when the cuSPARSE baseline can run here, otherwise why not."""
    if getattr(torch.version, "hip", None) is not None:
        return "no hipSPARSE baseline wired for this operator (ROCm)"
    try:
        from flagsparse.sparse_operations._common import _backend_name

        backend = _backend_name()
    except Exception:
        backend = "cuda"
    if backend != "cuda":
        return f"no vendor sparse baseline wired for this operator on {backend}"
    if not torch.cuda.is_available():
        return "CUDA is not available"
    try:
        _lib()
    except RuntimeError as exc:
        return str(exc)
    return None


def _check(status, what):
    if status != 0:
        raise RuntimeError(f"{what} failed with cuSPARSE status {status}")


def _handle():
    global _HANDLE
    if _HANDLE is None:
        h = _P()
        _check(_lib().cusparseCreate(ctypes.byref(h)), "cusparseCreate")
        _HANDLE = h
    stream = torch.cuda.current_stream().cuda_stream
    _check(_lib().cusparseSetStream(_HANDLE, _P(stream)), "cusparseSetStream")
    return _HANDLE


def _index_type(t):
    return _INDEX_64I if t.dtype == torch.int64 else _INDEX_32I


def _scalar(value, dtype):
    """Host scalar in the compute type (pointer mode is HOST by default)."""
    if dtype in (torch.complex64,):
        return (ctypes.c_float * 2)(complex(value).real, complex(value).imag)
    if dtype == torch.complex128:
        return (ctypes.c_double * 2)(complex(value).real, complex(value).imag)
    if dtype == torch.float64:
        return ctypes.c_double(float(value))
    if dtype == torch.int32:
        return ctypes.c_int32(int(value))
    return ctypes.c_float(float(value))


class _Plan:
    """Descriptors, workspace and the call; ``close`` releases the descriptors."""

    def __init__(self, run, owners, destroy):
        self._run = run
        self._owners = owners  # keeps tensors / scalars alive while descriptors point at them
        self._destroy = destroy

    def run(self):
        return self._run()

    def close(self):
        release, self._destroy = self._destroy, []
        for fn, handle in release:
            fn(handle)


def _spvec(values, indices, size):
    h = _P()
    _check(
        _lib().cusparseCreateSpVec(
            ctypes.byref(h), size, values.numel(), _P(indices.data_ptr()), _P(values.data_ptr()),
            _index_type(indices), _BASE_ZERO, _CUDA_TYPES[values.dtype],
        ),
        "cusparseCreateSpVec",
    )
    return h


def _dnvec(t):
    h = _P()
    _check(
        _lib().cusparseCreateDnVec(ctypes.byref(h), t.numel(), _P(t.data_ptr()), _CUDA_TYPES[t.dtype]),
        "cusparseCreateDnVec",
    )
    return h


def prepare_spvv(values, indices, y, op, compute_dtype):
    lib, handle = _lib(), _handle()
    x_d, y_d = _spvec(values, indices, y.numel()), _dnvec(y)
    ctype = _CUDA_TYPES[compute_dtype]
    result = _scalar(0, compute_dtype)
    size = ctypes.c_size_t(0)
    _check(
        lib.cusparseSpVV_bufferSize(handle, _OP[op], x_d, y_d, ctypes.byref(result), ctype, ctypes.byref(size)),
        "cusparseSpVV_bufferSize",
    )
    work = torch.empty(max(1, size.value), dtype=torch.uint8, device=y.device)

    def run():
        _check(
            lib.cusparseSpVV(handle, _OP[op], x_d, y_d, ctypes.byref(result), ctype, _P(work.data_ptr())),
            "cusparseSpVV",
        )
        if compute_dtype.is_complex:
            return complex(result[0], result[1])
        return result.value

    destroy = [(lib.cusparseDestroySpVec, x_d), (lib.cusparseDestroyDnVec, y_d)]
    return _Plan(run, (values, indices, y, work, result), destroy)


def prepare_axpby(values, indices, y, alpha, beta, compute_dtype):
    lib, handle = _lib(), _handle()
    x_d, y_d = _spvec(values, indices, y.numel()), _dnvec(y)
    a, b = _scalar(alpha, compute_dtype), _scalar(beta, compute_dtype)

    def run():
        _check(lib.cusparseAxpby(handle, ctypes.byref(a), x_d, ctypes.byref(b), y_d), "cusparseAxpby")
        return y

    destroy = [(lib.cusparseDestroySpVec, x_d), (lib.cusparseDestroyDnVec, y_d)]
    return _Plan(run, (values, indices, y, a, b), destroy)


def prepare_spmv_sell(values, cols, offsets, x, y, shape, slice_size, compute_dtype):
    lib, handle = _lib(), _handle()
    m = _P()
    nnz = int((cols >= 0).sum().item())
    _check(
        lib.cusparseCreateSlicedEll(
            ctypes.byref(m), int(shape[0]), int(shape[1]), nnz, values.numel(), int(slice_size),
            _P(offsets.data_ptr()), _P(cols.data_ptr()), _P(values.data_ptr()),
            _index_type(offsets), _index_type(cols), _BASE_ZERO, _CUDA_TYPES[values.dtype],
        ),
        "cusparseCreateSlicedEll",
    )
    x_d, y_d = _dnvec(x), _dnvec(y)
    ctype = _CUDA_TYPES[compute_dtype]
    one, zero = _scalar(1, compute_dtype), _scalar(0, compute_dtype)
    size = ctypes.c_size_t(0)
    _check(
        lib.cusparseSpMV_bufferSize(
            handle, _OP["non"], ctypes.byref(one), m, x_d, ctypes.byref(zero), y_d, ctype,
            _SPMV_SELL_ALG1, ctypes.byref(size),
        ),
        "cusparseSpMV_bufferSize",
    )
    work = torch.empty(max(1, size.value), dtype=torch.uint8, device=x.device)

    def run():
        _check(
            lib.cusparseSpMV(
                handle, _OP["non"], ctypes.byref(one), m, x_d, ctypes.byref(zero), y_d, ctype,
                _SPMV_SELL_ALG1, _P(work.data_ptr()),
            ),
            "cusparseSpMV",
        )
        return y

    destroy = [(lib.cusparseDestroySpMat, m), (lib.cusparseDestroyDnVec, x_d), (lib.cusparseDestroyDnVec, y_d)]
    return _Plan(run, (values, cols, offsets, x, y, work, one, zero), destroy)


# ---------------------------------------------------------------------------
# Sparse-matrix operators for the q4 variants of existing operators
# ---------------------------------------------------------------------------


def _spmat(fmt, arrays, shape, value_dtype):
    """``arrays``: csr (values, col_indices, row_offsets), csc (values, row_indices,
    col_offsets), coo (values, row_indices, col_indices), bell (values as a
    rows x ellCols matrix, block column indices, block size)."""
    lib = _lib()
    h = _P()
    values, a, b = arrays
    rows, cols = int(shape[0]), int(shape[1])
    ctype = _CUDA_TYPES[value_dtype]
    if fmt == "csr":
        status = lib.cusparseCreateCsr(
            ctypes.byref(h), rows, cols, values.numel(), _P(b.data_ptr()), _P(a.data_ptr()),
            _P(values.data_ptr()), _index_type(b), _index_type(a), _BASE_ZERO, ctype,
        )
    elif fmt == "csc":
        status = lib.cusparseCreateCsc(
            ctypes.byref(h), rows, cols, values.numel(), _P(b.data_ptr()), _P(a.data_ptr()),
            _P(values.data_ptr()), _index_type(b), _index_type(a), _BASE_ZERO, ctype,
        )
    elif fmt == "bell":
        # values: rows x ellCols dense block storage; a: ellColInd (block columns, -1 pad)
        block = int(b)
        status = lib.cusparseCreateBlockedEll(
            ctypes.byref(h), rows, cols, block, int(values.shape[1]), _P(a.data_ptr()),
            _P(values.data_ptr()), _index_type(a), _BASE_ZERO, ctype,
        )
    elif fmt == "coo":
        status = lib.cusparseCreateCoo(
            ctypes.byref(h), rows, cols, values.numel(), _P(a.data_ptr()), _P(b.data_ptr()),
            _P(values.data_ptr()), _index_type(a), _BASE_ZERO, ctype,
        )
    else:
        raise ValueError(f"unsupported format {fmt}")
    _check(status, f"cusparseCreate{fmt.capitalize()}")
    return h


def _dense_matrix_layout(t):
    """Return a native order/ld without copying or changing any element address.

    A singleton dimension's stride is unused: (1, K) may have strides (1, 1),
    although a row-major descriptor still requires ld >= K. Only unused strides
    may be replaced. Non-singleton padding must be preserved, not clamped to
    disguise overlapping storage. Empty matrices have no addresses to preserve.
    """
    if t.ndim != 2:
        raise ValueError("native DnMat requires a two-dimensional tensor")
    rows, cols = map(int, t.shape)
    s0, s1 = int(t.stride(0)), int(t.stride(1))
    if rows == 0 or cols == 0:
        if s0 == 1 and s1 != 1:
            return "col", max(1, rows, s1)
        return "row", max(1, cols, s0)
    # Preserve the previous order for already representable tensors, including
    # (M, 1) column-major outputs whose unused column stride is greater than one.
    layouts = ("col", "row") if s0 == 1 and s1 != 1 else ("row", "col")
    for layout in layouts:
        if layout == "row" and (cols == 1 or s1 == 1) and (rows == 1 or s0 >= cols):
            return "row", max(1, cols, s0) if rows == 1 else s0
        if layout == "col" and (rows == 1 or s0 == 1) and (cols == 1 or s1 >= rows):
            return "col", max(1, rows, s1) if cols == 1 else s1
    raise ValueError(f"native DnMat requires non-overlapping row/column-major storage; "
                     f"shape={tuple(t.shape)}, stride={(s0, s1)}")


def _dnmat(t):
    """Descriptor for a 2D tensor stored row- or column-major (any leading dimension)."""
    layout, ld = _dense_matrix_layout(t)
    rows, cols = map(int, t.shape)
    order = _ORDER_ROW if layout == "row" else _ORDER_COL
    h = _P()
    _check(
        _lib().cusparseCreateDnMat(ctypes.byref(h), rows, cols, ld, _P(t.data_ptr()), _CUDA_TYPES[t.dtype], order),
        "cusparseCreateDnMat",
    )
    return h


# Independently checked against ROCm 6.1 hipsparse.h and HIP library_types.h.
# Keep HIP's enum table explicit even where its values agree with CUDA.
_HIP_TYPES = {
    torch.float16: 2, torch.bfloat16: 14, torch.float32: 0,
    torch.float64: 1, torch.complex64: 4, torch.complex128: 5,
}
_HIP_OP = {"non": 0, "trans": 1, "conj": 2}
_HIP_INDEX = {torch.int32: 2, torch.int64: 3}
_HIP_ORDER = {"col": 1, "row": 2}


def hipsparse_precision_reason(a_dtype, rhs_dtype, out_dtype, compute_dtype):
    """Reject impossible low-precision contracts; candidates still need a probe.

    HIP/hipSPARSE releases and DCU distributions expose different subsets. The
    current generic API documents matching FP16/BF16 inputs with FP32 compute,
    and either matching or FP32 output. This is NOT an availability table:
    descriptor creation, bufferSize, preprocess and first execution in the
    isolated worker remain authoritative for the installed library.
    https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/reference/generic.html
    """
    names = tuple(str(dtype).removeprefix("torch.") for dtype in
                  (a_dtype, rhs_dtype, out_dtype, compute_dtype))
    a, rhs, out, compute = names
    low = ("float16", "bfloat16")
    if any(dtype in low for dtype in names):
        if a not in low or rhs != a or out not in (a, "float32") or compute != "float32":
            return ("hipSPARSE low-precision candidate requires matching FP16/BF16 inputs, "
                    "FP32 compute, and matching or FP32 output; requested " + "/".join(names))
    return None


def _native_operations(op_a, op_b, a_dtype, rhs_dtype):
    """Real conjugate-transpose is transpose; complex conjugation is preserved."""
    if op_a not in _OP or op_b not in _OP:
        raise ValueError(f"invalid native baseline operations: {op_a}/{op_b}")
    actual_a = "trans" if op_a == "conj" and not a_dtype.is_complex else op_a
    actual_b = "trans" if op_b == "conj" and not rhs_dtype.is_complex else op_b
    return actual_a, actual_b


def _validate_fp32_fp64_contract(fmt, a_dtype, rhs_dtype, out_dtype, compute_dtype):
    """Keep the CSR FP32-input/FP64-output request native and explicit.

    Passing this check is not a vendor support claim. The installed library's
    descriptor, buffer-size and execution probes remain authoritative; inputs
    must not be promoted to manufacture a supported FP64 baseline.
    """
    if (a_dtype, rhs_dtype, out_dtype) == (torch.float32, torch.float32, torch.float64):
        if fmt != "csr":
            raise NotImplementedError("float32:float32:float64 baseline is enabled only for native CSR SpMV/SpMM")
        if compute_dtype != torch.float64:
            raise ValueError("float32:float32:float64 requires FP64 vendor compute; "
                             f"got {compute_dtype}")


def _load_generic_library(hip):
    names = ([ctypes.util.find_library("hipsparse"), "libhipsparse.so", "hipsparse.dll"]
             if hip else [ctypes.util.find_library("cusparse"), "libcusparse.so.12", "libcusparse.so"])
    errors = []
    for name in filter(None, names):
        try:
            return ctypes.CDLL(name)
        except OSError as exc:
            errors.append(str(exc))
    prefix = "hipsparse" if hip else "cusparse"
    raise NotImplementedError(f"{prefix} library unavailable: {'; '.join(errors)}")


def _prepare_registered_generic(fmt, arrays, shape, rhs, out, op_a, op_b,
                                compute_dtype, backend, matrix, *, algorithm="default", preprocess=None,
                                hcu_spmv_library=None):
    """Explicit native baseline, with a device-local handle owned by this plan.

    Unlike the historical q4 entry points, this path supports either vendor and
    cleans up partially constructed plans. No input conversion is performed.
    """
    if backend not in ("cuda", "rocm"):
        raise NotImplementedError(f"direct sparse C API is unavailable on {backend}")
    _validate_fp32_fp64_contract(fmt, arrays[0].dtype, rhs.dtype, out.dtype, compute_dtype)
    hip = backend == "rocm"
    if algorithm not in _CUDA_SPMM_ALGORITHMS:
        raise ValueError(f"unknown vendor algorithm {algorithm!r}")
    if preprocess is not None and type(preprocess) is not bool:
        raise ValueError("preprocess must be None, False or True")
    if algorithm != "default" and (hip or not matrix or fmt not in ("csr", "csc")):
        raise NotImplementedError("explicit csr_alg1/2/3 require CUDA CSR/CSC SpMM")
    if preprocess is True and (not matrix or (not hip and algorithm not in ("csr_alg1", "csr_alg3"))):
        raise NotImplementedError("explicit CUDA SpMM preprocess requires csr_alg1 or csr_alg3")
    if hip != bool(getattr(torch.version, "hip", None)) or rhs.device.type != "cuda":
        raise NotImplementedError(f"{backend} baseline requires a matching CUDA/HIP device")
    if fmt not in ("csr", "coo", "csc"):
        raise ValueError(f"unsupported native baseline format: {fmt}")
    prefix = "hipsparse" if hip else "cusparse"
    if hip:
        reason = hipsparse_precision_reason(arrays[0].dtype, rhs.dtype, out.dtype, compute_dtype)
        if reason:
            raise NotImplementedError(reason)
    if hcu_spmv_library is not None and (not hip or matrix or fmt != "csr"):
        raise ValueError("HCU SpMV preprocessing requires the HIP CSR vector path")
    library = _load_generic_library(hip) if hcu_spmv_library is None else hcu_spmv_library
    capability = dict(vendor_backend=prefix, vendor_format=fmt,
                      vendor_library_name=str(getattr(library, "_name", "unknown")),
                      vendor_capability_source="installed_library_native_probe")

    def function(suffix, signature=None):
        try:
            fn = getattr(library, prefix + suffix)
        except AttributeError as exc:
            raise NotImplementedError(f"{prefix} lacks {prefix + suffix}") from exc
        fn.argtypes = signature if signature is not None else _SIGNATURES["cusparse" + suffix]
        fn.restype = _I
        return fn

    def check(status, operation):
        capability.update(vendor_status_code=int(status), vendor_probe_stage=operation)
        if status == 10 or (hip and status in (4, 8)):
            # HIP: ARCH_MISMATCH, MATRIX_TYPE_NOT_SUPPORTED, NOT_SUPPORTED.
            # INVALID_VALUE, allocation and execution errors remain failures.
            error = NotImplementedError(f"{prefix}{operation}: native combination not supported (status {status})")
        elif status:
            error = RuntimeError(f"{prefix}{operation} failed (status {status}, {fmt}, "
                                 f"{arrays[0].dtype}/{rhs.dtype}/{out.dtype}, {op_a}/{op_b})")
        else:
            return
        error.vendor_metadata = dict(capability)
        raise error

    types = _HIP_TYPES if hip else _CUDA_TYPES
    operations = _HIP_OP if hip else _OP
    actual_a, actual_b = _native_operations(op_a, op_b, arrays[0].dtype, rhs.dtype)
    index_types = _HIP_INDEX if hip else {torch.int32: _INDEX_32I, torch.int64: _INDEX_64I}
    orders = _HIP_ORDER if hip else {"col": _ORDER_COL, "row": _ORDER_ROW}
    if any(t.device != rhs.device for t in (*arrays, out)):
        raise ValueError("native baseline arrays and output must be on the RHS device")
    if any(t.ndim != 1 or not t.is_contiguous() for t in arrays):
        raise ValueError("native sparse descriptors require contiguous one-dimensional arrays")
    if any(t.dtype not in types for t in (arrays[0], rhs, out)) or compute_dtype not in types:
        raise NotImplementedError(f"{prefix}: unsupported descriptor dtype")
    destroy = []

    def create(suffix, destroy_suffix, *args):
        handle = _P()
        # Resolve destruction first so missing symbols cannot leak a descriptor.
        release = function(destroy_suffix, [_P])
        check(function(suffix)(ctypes.byref(handle), *args), suffix)
        destroy.append((release, handle))
        return handle

    def dense(t):
        if not matrix:
            if t.ndim != 1 or t.stride(0) != 1:
                raise ValueError("native DnVec requires a contiguous vector")
            return create("CreateDnVec", "DestroyDnVec", t.numel(), _P(t.data_ptr()), types[t.dtype])
        layout, ld = _dense_matrix_layout(t)
        return create("CreateDnMat", "DestroyDnMat", *t.shape, ld, _P(t.data_ptr()), types[t.dtype], orders[layout])

    try:
        with torch.cuda.device(rhs.device):
            handle = create("Create", "Destroy")
            set_stream = function("SetStream")
            check(set_stream(handle, _P(torch.cuda.current_stream(rhs.device).cuda_stream)), "SetStream")
            version = _I()
            check(function("GetVersion", [_P, ctypes.POINTER(_I)])(handle, ctypes.byref(version)), "GetVersion")
            capability["vendor_version"] = version.value
            values, first, second = arrays
            # DTK 25.04: hipsparseCreateCsr throws a C++ exception across
            # ctypes on BF16. There is no status for check() to intercept.
            if (hip and fmt == "csr" and not matrix and version.value == 300001
                    and values.dtype == torch.bfloat16):
                from flagsparse.sparse_operations._hcu import is_hcu_runtime
                if is_hcu_runtime():
                    capability.update(vendor_probe_stage="before_CreateCsr", vendor_status_code=None,
                                      vendor_capability_source="hcu_known_descriptor_abort")
                    raise NotImplementedError(
                        "HCU hipSPARSE 300001: BF16 CSR SpMV disabled before hipsparseCreateCsr (SIGABRT)")
            if first.dtype not in index_types or second.dtype not in index_types:
                raise ValueError("native sparse baseline requires int32/int64 indices")
            if fmt == "coo":
                if first.dtype != second.dtype:
                    raise NotImplementedError("native COO descriptor requires equal index dtypes")
                sparse = create("CreateCoo", "DestroySpMat", *shape, values.numel(),
                                _P(first.data_ptr()), _P(second.data_ptr()), _P(values.data_ptr()),
                                index_types[first.dtype], 0, types[values.dtype])
            else:
                sparse = create("Create" + fmt.capitalize(), "DestroySpMat", *shape, values.numel(),
                                _P(second.data_ptr()), _P(first.data_ptr()), _P(values.data_ptr()),
                                index_types[second.dtype], index_types[first.dtype], 0, types[values.dtype])
            rhs_d, out_d = dense(rhs), dense(out)
            one, zero = _scalar(1, compute_dtype), _scalar(0, compute_dtype)
            operation = "SpMM" if matrix else "SpMV"
            arguments = (handle, operations[actual_a])
            if matrix:
                arguments += (operations[actual_b],)
            arguments += (ctypes.byref(one), sparse, rhs_d, ctypes.byref(zero), out_d,
                          types[compute_dtype], _CUDA_SPMM_ALGORITHMS[algorithm])
            size = ctypes.c_size_t()
            execute = function(operation)
            check(function(operation + "_bufferSize")(*arguments, ctypes.byref(size)), operation + "_bufferSize")
            workspace = torch.empty(max(1, size.value), dtype=torch.uint8, device=rhs.device)
            preprocessed = False
            if hcu_spmv_library is not None:
                # DTK releases differ. Keep the ordinary solve when the optional
                # symbol is absent. Never hide errors from an actual native call.
                capability["vendor_preprocess_status"] = "symbol_missing"
                if hasattr(library, "hipsparseSpMV_preprocess"):
                    capability["vendor_preprocess_status"] = "failed"
                    preprocess_fn = function("SpMV_preprocess", _SIGNATURES["cusparseSpMV"])
                    check(preprocess_fn(*arguments, _P(workspace.data_ptr())), "SpMV_preprocess")
                    preprocessed = True
                    capability["vendor_preprocess_status"] = "called"
            elif preprocess is True or (preprocess is None and hip and matrix and hasattr(library, "hipsparseSpMM_preprocess")):
                preprocess_fn = function("SpMM_preprocess", _SIGNATURES["cusparseSpMM"])
                check(preprocess_fn(*arguments, _P(workspace.data_ptr())), "SpMM_preprocess")
                preprocessed = True

        def run():
            with torch.cuda.device(rhs.device):
                check(set_stream(handle, _P(torch.cuda.current_stream(rhs.device).cuda_stream)), "SetStream")
                check(execute(*arguments, _P(workspace.data_ptr())), operation)
            return out

        plan = _Plan(run, (library, arrays, rhs, out, one, zero, workspace), list(reversed(destroy)))
        plan.metadata = dict(vendor_backend=prefix, vendor_version=version.value,
                             vendor_alg=algorithm, vendor_algorithm_id=_CUDA_SPMM_ALGORITHMS[algorithm],
                             vendor_format=fmt, vendor_alpha=1, vendor_beta=0,
                             vendor_a_dtype=str(arrays[0].dtype), vendor_rhs_dtype=str(rhs.dtype),
                             vendor_output_dtype=str(out.dtype), vendor_preprocessed=preprocessed,
                             vendor_workspace_bytes=size.value,
                             vendor_library_name=str(getattr(library, "_name", "unknown")),
                             vendor_op_a_requested=op_a, vendor_op_b_requested=op_b,
                             vendor_op_a_executed=actual_a, vendor_op_b_executed=actual_b,
                             vendor_operation_mapping=("real_conjugate_transpose_equals_transpose"
                                                       if (actual_a, actual_b) != (op_a, op_b) else "identity"),
                             compute_dtype=str(compute_dtype))
        plan.metadata.update(capability)
        return plan
    except BaseException as exc:
        # Keep the installed version and exact failing stage even when the
        # native library rejects a dtype before a plan can be constructed.
        exc.vendor_metadata = dict(capability)
        for release, descriptor in reversed(destroy):
            release(descriptor)
        raise


def prepare_spmv(fmt, arrays, shape, x, y, op, compute_dtype, *, backend=None, hcu_spmv_library=None):
    """y = op(A) @ x; x / y dtypes may differ from A's (mixed precision)."""
    if backend is not None:
        return _prepare_registered_generic(fmt, arrays, shape, x, y, op, "non", compute_dtype, backend, False,
                                           hcu_spmv_library=hcu_spmv_library)
    _validate_fp32_fp64_contract(fmt, arrays[0].dtype, x.dtype, y.dtype, compute_dtype)
    requested_op = op
    op, _ = _native_operations(op, "non", arrays[0].dtype, x.dtype)
    lib, handle = _lib(), _handle()
    values = arrays[0]
    m = _spmat(fmt, arrays, shape, values.dtype)
    x_d, y_d = _dnvec(x), _dnvec(y)
    ctype = _CUDA_TYPES[compute_dtype]
    one, zero = _scalar(1, compute_dtype), _scalar(0, compute_dtype)
    size = ctypes.c_size_t(0)
    _check(
        lib.cusparseSpMV_bufferSize(
            handle, _OP[op], ctypes.byref(one), m, x_d, ctypes.byref(zero), y_d, ctype,
            _ALG_DEFAULT, ctypes.byref(size),
        ),
        "cusparseSpMV_bufferSize",
    )
    work = torch.empty(max(1, size.value), dtype=torch.uint8, device=x.device)

    def run():
        _check(
            lib.cusparseSpMV(
                handle, _OP[op], ctypes.byref(one), m, x_d, ctypes.byref(zero), y_d, ctype,
                _ALG_DEFAULT, _P(work.data_ptr()),
            ),
            "cusparseSpMV",
        )
        return y

    destroy = [(lib.cusparseDestroySpMat, m), (lib.cusparseDestroyDnVec, x_d), (lib.cusparseDestroyDnVec, y_d)]
    plan = _Plan(run, (arrays, x, y, work, one, zero), destroy)
    plan.metadata = dict(vendor_op_a_requested=requested_op, vendor_op_b_requested="non",
                         vendor_op_a_executed=op, vendor_op_b_executed="non",
                         vendor_operation_mapping="identity" if op == requested_op else
                         "real_conjugate_transpose_equals_transpose")
    return plan


def prepare_spmm(fmt, arrays, shape, B, C, op_a, op_b, compute_dtype, *, backend=None,
                 algorithm="default", preprocess=None):
    """C = op(A) @ op(B); B / C may be row- or column-major views."""
    if backend is not None:
        return _prepare_registered_generic(fmt, arrays, shape, B, C, op_a, op_b, compute_dtype, backend, True,
                                           algorithm=algorithm, preprocess=preprocess)
    _validate_fp32_fp64_contract(fmt, arrays[0].dtype, B.dtype, C.dtype, compute_dtype)
    if algorithm != "default" or preprocess is not None:
        raise ValueError("explicit vendor algorithm/preprocess requires backend selection")
    requested_a, requested_b = op_a, op_b
    op_a, op_b = _native_operations(op_a, op_b, arrays[0].dtype, B.dtype)
    lib, handle = _lib(), _handle()
    values = arrays[0]
    m = _spmat(fmt, arrays, shape, values.dtype)
    b_d, c_d = _dnmat(B), _dnmat(C)
    ctype = _CUDA_TYPES[compute_dtype]
    one, zero = _scalar(1, compute_dtype), _scalar(0, compute_dtype)
    size = ctypes.c_size_t(0)
    _check(
        lib.cusparseSpMM_bufferSize(
            handle, _OP[op_a], _OP[op_b], ctypes.byref(one), m, b_d, ctypes.byref(zero), c_d,
            ctype, _ALG_DEFAULT, ctypes.byref(size),
        ),
        "cusparseSpMM_bufferSize",
    )
    work = torch.empty(max(1, size.value), dtype=torch.uint8, device=B.device)

    def run():
        _check(
            lib.cusparseSpMM(
                handle, _OP[op_a], _OP[op_b], ctypes.byref(one), m, b_d, ctypes.byref(zero), c_d,
                ctype, _ALG_DEFAULT, _P(work.data_ptr()),
            ),
            "cusparseSpMM",
        )
        return C

    destroy = [(lib.cusparseDestroySpMat, m), (lib.cusparseDestroyDnMat, b_d), (lib.cusparseDestroyDnMat, c_d)]
    plan = _Plan(run, (arrays, B, C, work, one, zero), destroy)
    plan.metadata = dict(vendor_op_a_requested=requested_a, vendor_op_b_requested=requested_b,
                         vendor_op_a_executed=op_a, vendor_op_b_executed=op_b,
                         vendor_operation_mapping="identity" if (op_a, op_b) == (requested_a, requested_b) else
                         "real_conjugate_transpose_equals_transpose")
    return plan


def _vendor_python_launch(script, request, response):
    """Pin a fresh worker to the already working parent's Python installation.

    Venv symlinks inside an Apptainer image need not resolve to the same prefix
    when Python starts again. PYTHONPATH must include the working stdlib *before*
    startup imports encodings. -S avoids re-running site/.pth discovery; the
    bootstrap restores the parent's complete paths and venv prefixes instead.
    This does not bypass the container or select a different Python executable.
    """
    import encodings
    import os
    import sys
    from pathlib import Path

    paths = list(dict.fromkeys([
        str(Path(script).parent),
        str(Path(encodings.__file__).parent.parent),
        *(os.path.abspath(p) for p in sys.path if isinstance(p, str)),
    ]))
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    bootstrap = (
        f"import sys; sys.path[:] = {paths!r}; "
        f"sys.prefix = {sys.prefix!r}; sys.exec_prefix = {sys.exec_prefix!r}; "
        f"sys.base_prefix = {sys.base_prefix!r}; sys.base_exec_prefix = {sys.base_exec_prefix!r}; "
        "sys.argv = sys.argv[1:]; "
        "import encodings; "
        "print('vendor worker Python:', sys.executable, 'prefix:', sys.prefix, "
        "'encodings:', encodings.__file__, flush=True); "
        "import runpy; runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    command = [sys.executable, "-S", "-c", bootstrap, str(script),
               "--isolated-benchmark", str(request), str(response)]
    return command, env


def benchmark_isolated(payload, *, log_prefix, timeout=180):
    """CPU-only request transport; native failures stay in a fresh process.

    Startup, transfers and descriptor preparation are outside event timing.
    The caller owns persistent stdout/stderr paths for each tested condition.
    """
    import json
    from pathlib import Path
    import subprocess
    import tempfile

    prefix = Path(log_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    logs = dict(vendor_stdout=str(prefix) + ".stdout.log",
                vendor_stderr=str(prefix) + ".stderr.log")
    payload = dict(payload)
    if payload.get("diagnostic"):
        payload["diagnostic_path"] = str(prefix) + ".diagnostic.pt"
    with tempfile.TemporaryDirectory(prefix="flagsparse_vendor_") as directory:
        request, response = Path(directory) / "request.pt", Path(directory) / "response.json"
        torch.save(payload, request)
        command, env = _vendor_python_launch(Path(__file__).resolve(), request, response)
        try:
            with open(logs["vendor_stdout"], "w", encoding="utf-8") as stdout, open(logs["vendor_stderr"], "w", encoding="utf-8") as stderr:
                child = subprocess.run(command, stdout=stdout, stderr=stderr,
                                       timeout=timeout, check=False, env=env)
        except subprocess.TimeoutExpired:
            return dict(logs, vendor_status="ERROR", vendor_exit_code="timeout", vendor_error_stage="timeout",
                        vendor_reason=f"vendor worker timed out after {timeout}s")
        except OSError as exc:
            return dict(logs, vendor_status="ERROR", vendor_exit_code="launch_error", vendor_error_stage="python_launch",
                        vendor_reason=f"cannot start vendor worker: {exc}")
        if child.returncode or not response.exists():
            details = Path(logs["vendor_stderr"]).read_text(encoding="utf-8", errors="replace")
            startup = "init_fs_encoding" in details or "No module named 'encodings'" in details
            reason = ("vendor Python startup failed to locate encodings/stdlib; "
                      "check that the container's parent stdlib paths remain accessible"
                      if startup else f"vendor worker exited {child.returncode}; no usable result; see worker logs")
            return dict(logs, vendor_status="ERROR", vendor_exit_code=child.returncode,
                        vendor_error_stage="python_startup" if startup else "worker_exit",
                        vendor_reason=reason)
        try:
            result = json.loads(response.read_text(encoding="utf-8"))
            if result.get("vendor_status") not in ("PASS", "FAIL", "SKIP", "ERROR"):
                raise ValueError("missing vendor status")
            if payload.get("hcu_standard") and result["vendor_status"] in ("PASS", "FAIL"):
                # Return only the timed output. The parent already owns the
                # extended-precision reference; never pickle its C++ buffer.
                result["_hcu_output"] = torch.load(response.with_suffix(".pt"), map_location="cpu",
                                                   weights_only=True)
        except (ValueError, OSError, AttributeError) as exc:
            return dict(logs, vendor_status="ERROR", vendor_exit_code=child.returncode, vendor_error_stage="response",
                        vendor_reason=f"invalid vendor worker response: {exc}")
        return dict(result, **logs, vendor_exit_code=child.returncode)


def _cuda_cupy_fp64_control(payload, arrays, rhs):
    """Reproduce the historical matrix @ vector path in its own disposable worker."""
    from flagsparse.sparse_operations._spmv_csr_benchmark import check_result, measure_vendor

    if (payload["backend"] != "cuda" or payload["fmt"] != "csr" or payload["matrix"]
            or payload["op_a"] != "non" or arrays[0].dtype != torch.float64
            or rhs.dtype != torch.float64 or payload["output_dtype"] != torch.float64):
        raise ValueError("the CuPy control requires CUDA FP64 CSR SpMV non")
    control = measure_vendor(*arrays, rhs, payload["shape"], "non", payload["warmup"], payload["iters"])
    actual = control.pop("values", None)
    if control.get("vendor_backend") != "cupy_cusparse" or actual is None:
        return dict(vendor_status="SKIP", vendor_reason=control.get("vendor_reason") or "CuPy CSR unavailable")
    passed, error = check_result(actual, payload["golden"], payload["rtol"], payload["atol"])
    control.update(vendor_status="PASS" if passed else "FAIL", vendor_max_error=error,
                   vendor_reason="" if passed else "CuPy FP64 accuracy check failed")
    return control


def _isolated_benchmark_worker(request, response):
    import json
    from pathlib import Path
    import traceback
    import time
    from utils import cuda_event_benchmark_filtered, tensor_accuracy_metrics

    # Only load the private request written by the parent invocation.
    payload = torch.load(request, map_location="cpu", weights_only=False)
    hcu_runtime = False
    if payload.get("backend") == "rocm":
        from flagsparse.sparse_operations._hcu import is_hcu_runtime
        hcu_runtime = is_hcu_runtime()
        if hcu_runtime:
            from tests.hipprof_utils import disable_worker_core_dumps
            disable_worker_core_dumps()
    plan = None
    # Half-precision combinations accumulate in FP32. CSR FP32:FP32:FP64
    # and regular FP64 requests explicitly supply FP64 scalars/compute.
    compute_dtype = payload.get("compute_dtype", torch.float32)
    compute_name = str(compute_dtype).removeprefix("torch.")
    result = dict(vendor_backend="hipsparse" if payload["backend"] == "rocm" else "cusparse",
                  vendor_format=payload["fmt"], vendor_compute_dtype=compute_name,
                  vendor_a_dtype=str(payload["arrays"][0].dtype),
                  vendor_rhs_dtype=str(payload["rhs"].dtype),
                  vendor_output_dtype=str(payload["output_dtype"]),
                  vendor_capability_source="installed_library_native_probe")
    stage = "device_setup"
    try:
        torch.cuda.set_device(payload["device_index"])
        device = torch.device("cuda", payload["device_index"])
        arrays = tuple(t.to(device) for t in payload["arrays"])
        rhs = payload["rhs"].to(device)
        if payload.get("cuda_cupy_fp64_control"):
            stage = "cupy_fp64_control"
            control = _cuda_cupy_fp64_control(payload, arrays, rhs)
            Path(response).write_text(json.dumps(control), encoding="utf-8")
            return
        out = torch.empty_strided(payload["output_shape"], payload["output_stride"],
                                  dtype=payload["output_dtype"], device=device)
        print(f"vendor prepare: {payload['fmt']} {arrays[0].dtype}/{rhs.dtype}/{out.dtype} "
              f"{payload['op_a']}/{payload['op_b']} shape={payload['shape']} rhs_stride={rhs.stride()}", flush=True)
        stage = "vendor_prepare"
        batch20 = payload.get("hcu_batch20", False)
        hcu_csr = hcu_runtime and payload.get("hcu_csr_event") and not payload["matrix"] and payload["fmt"] == "csr"
        if batch20 and not hcu_csr:
            raise ValueError("Batch20 is limited to HCU CSR SpMV")
        hcu_library = None
        if hcu_csr:
            # Exclude worker startup, library discovery, H2D and output setup.
            # Handle, descriptors, workspace and SpMV_preprocess are timed.
            stage = "vendor_library_load"
            hcu_library = _load_generic_library(True)
            if batch20:
                from os import getenv
                init = getenv("FLAGSPARSE_HCU_BATCH20_INIT", "nan")
                if init not in ("nan", "zero"):
                    raise ValueError("FLAGSPARSE_HCU_BATCH20_INIT must be nan or zero")
                result["vendor_batch20_output_init"] = init
                out.fill_(float("nan") if init == "nan" else 0.)
            stream = torch.cuda.current_stream()
            stream.synchronize()
            stage = "vendor_prepare"
        started = time.perf_counter()
        if payload["matrix"]:
            plan = prepare_spmm(payload["fmt"], arrays, payload["shape"], rhs, out,
                                payload["op_a"], payload["op_b"], compute_dtype, backend=payload["backend"],
                                algorithm=payload.get("vendor_alg", "default"),
                                preprocess=payload.get("vendor_preprocess"))
        else:
            plan = prepare_spmv(payload["fmt"], arrays, payload["shape"], rhs, out,
                                payload["op_a"], compute_dtype, backend=payload["backend"],
                                hcu_spmv_library=hcu_library)
        if hcu_csr:
            stream.synchronize()
        else:
            torch.cuda.synchronize(device)
        result.update(plan.metadata, vendor_prepare_wall_ms=(time.perf_counter()-started)*1000,
                      vendor_compute_dtype=compute_name)
        if hcu_csr:
            result["vendor_preprocess_ms"] = result["vendor_prepare_wall_ms"]
            result["vendor_binding"] = "isolated_c_api"
        print(f"vendor first run: {plan.metadata}", flush=True)
        golden = payload["golden"].to(payload["output_dtype"])
        diagnostics, snapshots = {}, {}
        if payload.get("diagnostic"):
            stage = "output_initial_state"
            for name, initial in (("zero", 0.0), ("nan", float("nan")), ("repeat", None)):
                if initial is not None:
                    out.fill_(initial)
                plan.run()
                torch.cuda.synchronize(device)
                value = out.cpu()
                snapshots[name] = value
                diagnostics[name] = tensor_accuracy_metrics(value, golden, payload["rtol"], payload["atol"])
            # Wide-output conversion is a numerical control, never a timed native baseline.
            if out.dtype == torch.float32:
                low_dtype = arrays[0].dtype
                diagnostics["wide_then_narrow"] = tensor_accuracy_metrics(
                    snapshots["repeat"].to(low_dtype), payload["golden"].to(low_dtype),
                    *payload["narrow_tolerances"])
            torch.save(dict(outputs=snapshots, golden=golden, diagnostics=diagnostics,
                            arrays=payload["arrays"], rhs=payload["rhs"], metadata=plan.metadata),
                       payload["diagnostic_path"])
            result.update(vendor_diagnostic_path=payload["diagnostic_path"], vendor_diagnostics=diagnostics)
            # Resolve the actual loaded object; find_library alone can return just a soname.
            try:
                maps = Path("/proc/self/maps")
                if maps.exists():
                    names = sorted({line.split()[-1] for line in maps.read_text().splitlines()
                                    if ("libcusparse.so" if payload["backend"] == "cuda" else "libhipsparse.so") in line
                                    and line.split()[-1].startswith("/")})
                    if len(names) == 1:
                        import hashlib
                        result["vendor_library_path"] = names[0]
                        digest = hashlib.sha256()
                        with open(names[0], "rb") as stream:
                            for chunk in iter(lambda: stream.read(1024*1024), b""):
                                digest.update(chunk)
                        result["vendor_library_sha256"] = digest.hexdigest()
                    else:
                        result["vendor_library_identity_reason"] = f"expected one loaded sparse library; found {names}"
            except OSError as exc:
                result["vendor_library_identity_reason"] = str(exc)
        if batch20:
            from benchmark_utils import hcu_batch20_fields, hcu_batch20_solve
            stage = "vendor_timing"
            actual, batch_ms = hcu_batch20_solve(plan.run, torch.cuda)
            if actual is not out:
                raise RuntimeError("hipSPARSE Batch20 replaced the fixed output")
            fields = hcu_batch20_fields(result["vendor_prepare_wall_ms"], batch_ms, arrays[0].numel())
            result.update({"vendor_" + k: v for k, v in fields.items()})
            elapsed = fields["solve_ms"]
        elif payload.get("hcu_csr_event") or payload.get("cuda_csr_public"):
            # Same initial run, warmup, stream events, end synchronization
            # and filtering as measure_route in the parent CSR benchmark.
            from flagsparse.sparse_operations._spmv_csr_benchmark import event_benchmark
            from utils import benchmark_sample_summary
            stage = "vendor_timing"
            samples = []
            actual, elapsed = event_benchmark(plan.run, payload["warmup"], payload["iters"], samples_out=samples)
            if hcu_csr:
                result["vendor_solve_ms"] = elapsed
            result.update({"vendor_" + key: value for key, value in benchmark_sample_summary(samples).items()})
            if payload.get("cuda_csr_public"):
                result["vendor_cuda_samples_ms"] = json.dumps(samples, separators=(",", ":"))
            if payload.get("hcu_csr_event") and payload.get("hcu_record_samples"):
                result["vendor_hcu_samples_ms"] = json.dumps(samples, separators=(",", ":"))
        else:
            stage = "vendor_first_run"
            plan.run()
            torch.cuda.synchronize(device)
            print("vendor timing", flush=True)
            stage = "vendor_timing"
            actual, elapsed = cuda_event_benchmark_filtered(plan.run, payload["warmup"], payload["iters"])
        stage = "correctness"
        actual = actual.cpu()
        if payload.get("hcu_standard"):
            # Compare the same rounded results as FlagSparse's check_result.
            # Save the original dtype for the parent's per-row check.
            torch.save(actual, Path(response).with_suffix(".pt"))
            actual, golden = actual.double(), golden.double()
        metrics = tensor_accuracy_metrics(actual, golden, payload["rtol"], payload["atol"])
        passed = metrics["passed"] and all(value["passed"] for key, value in diagnostics.items()
                                         if key != "wide_then_narrow")
        result.update({"vendor_" + key: value for key, value in metrics.items() if key != "passed"})
        result.update(vendor_status="PASS" if passed else "FAIL", vendor_ms=elapsed,
                      vendor_reason="" if passed else "correctness/initial-state check failed")
        if payload.get("cuda_csr_public"):
            from flagsparse.sparse_operations._spmv_csr_benchmark import cuda_submission_ms
            stage = "vendor_host_submission"
            host_samples = []
            result["vendor_host_submit_ms"] = cuda_submission_ms(plan.run, payload["iters"], samples_out=host_samples)
            result["vendor_host_submit_samples_ms"] = json.dumps(host_samples, separators=(",", ":"))
    except NotImplementedError as exc:
        result.update(getattr(exc, "vendor_metadata", {}))
        result.update(vendor_status="SKIP", vendor_reason=str(exc), vendor_error_stage=stage)
    except Exception as exc:
        result.update(getattr(exc, "vendor_metadata", {}))
        traceback.print_exc()
        result.update(vendor_status="ERROR", vendor_reason=str(exc), vendor_error_stage=stage)
    finally:
        if plan is not None:
            try:
                plan.close()
            except Exception as exc:
                traceback.print_exc()
                result.update(vendor_status="ERROR", vendor_reason=f"vendor cleanup failed: {exc}",
                              vendor_error_stage="cleanup")
    Path(response).write_text(json.dumps(result), encoding="utf-8")


def prepare_sddmm(arrays, shape, A, B, out_values, op_a, op_b, compute_dtype):
    """out_values = op(A) @ op(B) sampled on the CSR pattern ``arrays`` (values unused)."""
    lib, handle = _lib(), _handle()
    _, cols, ptr = arrays
    pattern = (out_values, cols, ptr)
    m = _spmat("csr", pattern, shape, out_values.dtype)
    a_d, b_d = _dnmat(A), _dnmat(B)
    ctype = _CUDA_TYPES[compute_dtype]
    one, zero = _scalar(1, compute_dtype), _scalar(0, compute_dtype)
    args = (handle, _OP[op_a], _OP[op_b], ctypes.byref(one), a_d, b_d, ctypes.byref(zero), m, ctype, _ALG_DEFAULT)
    size = ctypes.c_size_t(0)
    _check(lib.cusparseSDDMM_bufferSize(*args, ctypes.byref(size)), "cusparseSDDMM_bufferSize")
    work = torch.empty(max(1, size.value), dtype=torch.uint8, device=A.device)
    _check(lib.cusparseSDDMM_preprocess(*args, _P(work.data_ptr())), "cusparseSDDMM_preprocess")

    def run():
        _check(lib.cusparseSDDMM(*args, _P(work.data_ptr())), "cusparseSDDMM")
        return out_values

    destroy = [(lib.cusparseDestroySpMat, m), (lib.cusparseDestroyDnMat, a_d), (lib.cusparseDestroyDnMat, b_d)]
    return _Plan(run, (pattern, A, B, work, one, zero), destroy)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 4 or sys.argv[1] != "--isolated-benchmark":
        raise SystemExit("internal usage: --isolated-benchmark REQUEST RESPONSE")
    _isolated_benchmark_worker(sys.argv[2], sys.argv[3])
