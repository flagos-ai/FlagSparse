"""Strict CPU reference. Compile once per process, outside measured regions."""

import atexit
import ctypes as ct
import os
import platform
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch


class _Result(ct.Structure):
    _fields_ = [
        ("noise_rows", ct.c_int64), ("mismatch_count", ct.c_int64),
        ("nonfinite_count", ct.c_int64), ("first_failure_row", ct.c_int64),
        ("max_abs_row", ct.c_int64), ("worst_bound_row", ct.c_int64),
        ("max_abs_error", ct.c_double), ("max_bound_ratio", ct.c_double),
    ]


CHECK_FIELDS = ["row_bound_status", "checked_rows", "noise_fraction"] + [
    key for key, _ in _Result._fields_
]


@lru_cache(maxsize=1)
def _library():
    directory = tempfile.TemporaryDirectory(prefix="flagsparse_ref_")
    windows = os.name == "nt"
    output = Path(directory.name) / ("ref.dll" if windows else "ref.so")
    command = [os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-shared",
               "-fno-fast-math", "-ffp-contract=off"]
    command += ["-static-libgcc", "-static-libstdc++"] if windows else ["-fPIC"]
    command += [str(Path(__file__).with_name("reference.cpp")), "-o", str(output)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        lib = ct.CDLL(str(output))
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"cannot build/load extended precision CPU reference: "
                           f"{getattr(exc, 'stderr', '') or exc}") from exc
    atexit.register(directory.cleanup)
    if windows:
        from _ctypes import FreeLibrary
        atexit.register(FreeLibrary, lib._handle)
    ptr = ct.c_void_p
    lib.reference.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr, ptr, ptr]
    lib.check_rows.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ct.POINTER(_Result)]
    lib.check_rows.restype = None
    lib.check_mixed_rows.argtypes = lib.check_rows.argtypes
    lib.check_mixed_rows.restype = None
    lib.inspect_row.argtypes = [ptr, ct.c_int, ct.POINTER(ct.c_double)]
    lib.inspect_row.restype = None
    return lib


class Reference:
    """Per-input row sums and scales. Reuse across algorithms for this case only."""

    def __init__(self, case):
        case.validate()  # Validate before passing any raw pointers across the ABI.
        self.dtype = case.data.dtype
        self.bits = case.data.element_size() * 8
        self.m = case.shape[0]
        lib = _library()
        self.mantissa_bits = lib.mantissa_bits()
        if self.mantissa_bits <= 53:
            raise ArithmeticError("CPU runtime failed the extended precision probe")
        self._rows = ct.create_string_buffer(lib.row_bytes() * self.m)
        bad = lib.reference(self.bits, self.m, case.data.data_ptr(), case.indices.data_ptr(),
                            case.indptr.data_ptr(), case.x.data_ptr(), self._rows)
        if bad >= 0:
            raise ArithmeticError(f"nonfinite reference or scale in row {bad}")

    def metadata(self):
        return dict(ldbl_mant_dig=self.mantissa_bits, reference_platform=platform.platform())

    def inspect_row(self, i):
        """Return (sum, scale, stored count) rounded to Python floats for display."""
        if not 0 <= i < self.m:
            raise IndexError(i)
        values = (ct.c_double * 3)()
        _library().inspect_row(self._rows, i, values)
        return values[0], values[1], int(values[2])

    def check(self, actual):
        if actual.dtype != self.dtype or actual.shape != (self.m,) or actual.layout != torch.strided:
            raise ValueError("incorrect output dtype, shape or layout")
        y = actual.detach().cpu().resolve_neg().contiguous()
        return self._check(y, _library().check_rows, self.bits)

    def check_mixed(self, actual, output_dtype):
        if (self.dtype != torch.float32 or actual.dtype != output_dtype
                or actual.shape != (self.m,) or actual.layout != torch.strided
                or output_dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("incorrect mixed output dtype, shape or layout")
        # All three output formats widen exactly to a contiguous FP32 buffer.
        y = actual.detach().cpu().resolve_neg().float().contiguous()
        precision = {torch.float16: 11, torch.bfloat16: 8, torch.float32: 0}[output_dtype]
        return self._check(y, _library().check_mixed_rows, precision)

    def _check(self, y, checker, precision):
        result = _Result()
        checker(precision, self.m, self._rows, y.data_ptr(), ct.byref(result))
        stats = {key: getattr(result, key) for key, _ in result._fields_}
        for field in ("first_failure_row", "max_abs_row", "worst_bound_row"):
            if stats[field] == -1:
                stats[field] = None
        if stats["max_abs_row"] is None:
            stats["max_abs_error"] = None
        if stats["worst_bound_row"] is None:
            stats["max_bound_ratio"] = None
        return dict(row_bound_status="FAIL" if result.mismatch_count else "PASS",
                    checked_rows=self.m - result.noise_rows,
                    noise_fraction=result.noise_rows / self.m if self.m else 0, **stats)
