"""Build one CPU case at the requested storage precision, preserving stored zeros."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from scipy.io import mminfo

from tests.mtx_fast import load_csr


DTYPES = (torch.float32, torch.float64)
BLOCK = 1 << 20


def standard_rhs(n, dtype):
    if dtype not in DTYPES or n < 0:
        raise ValueError("expected a nonnegative length and float32 or float64")
    target = np.float32 if dtype == torch.float32 else np.float64
    numerator = (17 * np.arange(31) + 13) % 31 - 15
    period = numerator.astype(target) / target(7)
    return torch.from_numpy(np.tile(period, (n + 30) // 31)[:n])


def _fingerprint(tensor):
    return hashlib.sha256(tensor.numpy()).hexdigest()


@dataclass(frozen=True)
class SpmvInput:
    data: torch.Tensor
    indices: torch.Tensor
    indptr: torch.Tensor
    shape: tuple
    x: torch.Tensor

    def validate(self):
        m, n = self.shape
        a, ci, rp, x = self.data, self.indices, self.indptr, self.x
        if min(m, n) < 0 or max(m, n, len(a)) > torch.iinfo(torch.int32).max:
            raise ValueError("CSR dimensions or stored entries outside int32 range")
        for t in (a, ci, rp, x):
            if t.ndim != 1 or t.device.type != "cpu" or not t.is_contiguous():
                raise ValueError("expected contiguous CPU vectors")
        if a.dtype not in DTYPES or x.dtype != a.dtype or len(x) != n:
            raise ValueError("invalid SpMV input dtype or RHS length")
        if ci.dtype != torch.int32 or rp.dtype != torch.int32:
            raise ValueError("expected int32 CSR indices and row pointers")
        if len(rp) != m + 1 or rp[0] != 0 or rp[-1] != len(a) or len(ci) != len(a):
            raise ValueError("invalid CSR lengths or row pointer endpoints")
        ptr = rp.numpy()
        if np.any(ptr[1:] < ptr[:-1]):
            raise ValueError("nonmonotone CSR row pointers")
        if len(ci) and (ci.numpy().min() < 0 or ci.numpy().max() >= n):
            raise ValueError("CSR column out of range")
        for values in (a.numpy(), x.numpy()):
            for start in range(0, len(values), BLOCK):
                if not np.isfinite(values[start:start + BLOCK]).all():
                    raise ValueError("nonfinite SpMV input")

    def metadata(self):
        numeric = int(np.count_nonzero(self.data.numpy()))
        return dict(
            nnz_stored=len(self.data), nnz_numeric=numeric,
            zero_count=len(self.data) - numeric, fp32_underflow_count=None,
            data_fingerprint=_fingerprint(self.data),
            indices_fingerprint=_fingerprint(self.indices),
            indptr_fingerprint=_fingerprint(self.indptr),
            rhs_fingerprint=_fingerprint(self.x),
        )


def load_input(path, dtype):
    if dtype not in DTYPES:
        raise ValueError("standard SpMV requires float32 or float64")
    # The native real loader intentionally takes the real part of complex input.
    # Reject such files here before that conversion can hide imaginary entries.
    if mminfo(str(path))[4] == "complex":
        raise ValueError("standard SpMV requires real, integer or pattern matrices")
    a, ci, rp, shape = load_csr(path, dtype=dtype, device=torch.device("cpu"))
    for t in (ci, rp):
        if len(t) and (t.numpy().min() < 0 or t.numpy().max() > torch.iinfo(torch.int32).max):
            raise ValueError("CSR indices cannot be represented as nonnegative int32")
    case = SpmvInput(a, ci.int(), rp.int(), shape, standard_rhs(shape[1], dtype))
    case.validate()
    return case


def count_underflow(fp32, fp64):
    if (fp32.data.dtype, fp64.data.dtype) != DTYPES:
        raise ValueError("expected FP32 and FP64 inputs in that order")
    if (fp32.shape != fp64.shape or not torch.equal(fp32.indptr, fp64.indptr)
            or not torch.equal(fp32.indices, fp64.indices)):
        raise ValueError("cannot audit underflow across different CSR structures")
    a, b = fp32.data.numpy(), fp64.data.numpy()
    return sum(int(np.count_nonzero((a[k:k + BLOCK] == 0) & (b[k:k + BLOCK] != 0)))
               for k in range(0, len(a), BLOCK))
