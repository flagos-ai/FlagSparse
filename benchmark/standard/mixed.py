"""CPU checks for HCU Non CSR SpMV. Never change or rescale the device inputs."""

import hashlib
import json

import torch
from scipy.sparse import csr_matrix

from .accuracy import CHECK_FIELDS, Reference
from .input import SpmvInput, load_input


DIAGNOSTICS = ["allclose_status", "allclose_failed_rows", *CHECK_FIELDS]
FIELDS = [
    "input_mode", "dataset_id", "matrix_id", "nnz_file", "nnz_stored", "nnz_numeric",
    "zero_count", "input_underflow_count", "input_overflow_count", "output_overflow_count",
    "indices_fingerprint", "indptr_fingerprint", "data_fingerprint", "rhs_fingerprint",
    "input_seed", "ldbl_mant_dig", "reference_platform", "bound_model",
    *DIAGNOSTICS, *("vendor_" + k for k in DIAGNOSTICS),
]


class OutOfRange(ValueError):
    """An unscaled input or a correctly rounded output cannot be stored."""


def prepare_input(path, dtype, output_dtype, info, *, entry=None, standard=True):
    if dtype not in (torch.float16, torch.bfloat16) or output_dtype not in (dtype, torch.float32):
        raise ValueError("expected matching half inputs with same-type or float32 output")
    info.update(input_mode="standard" if standard else "random_2026",
                input_seed=None if standard else 2026)
    if entry is not None:
        info.update(dataset_id=entry.dataset_id, matrix_id=entry.matrix_id, nnz_file=entry.nnz_file)
    src = load_input(path, torch.float64)
    if entry is not None:
        entry.verify(src)
    a = src.data.to(dtype)
    if standard:
        x = src.x.to(dtype)
    else:
        x = torch.randn(src.shape[1], generator=torch.Generator().manual_seed(2026)).to(dtype)
    # Use raw bytes: NumPy cannot represent a PyTorch BF16 tensor directly.
    def digest(t):
        return hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest()

    overflow = int((~torch.isfinite(a)).sum())
    numeric = int(torch.count_nonzero(a))
    info.update(nnz_stored=a.numel(), nnz_numeric=numeric, zero_count=a.numel() - numeric,
                input_underflow_count=int(((src.data != 0) & (a == 0)).sum()),
                input_overflow_count=overflow, data_fingerprint=digest(a), rhs_fingerprint=digest(x),
                indices_fingerprint=digest(src.indices), indptr_fingerprint=digest(src.indptr))
    if overflow:
        raise OutOfRange(f"{overflow} finite matrix entries overflow {dtype}")
    rounded = SpmvInput(a.float(), src.indices, src.indptr, src.shape, x.float())
    ref = Reference(rounded)
    info.update(ref.metadata(), bound_model="4*n*u32*scale" + (
        "" if output_dtype == torch.float32 else " + half_output_ulp"))
    # Match the original type-combo benchmark's FP64 scatter/dot on quantized inputs.
    host = csr_matrix((a.double().numpy(), src.indices.numpy(), src.indptr.numpy()), shape=src.shape)
    golden = host @ x.double().numpy()
    info["output_overflow_count"] = int((~torch.isfinite(torch.as_tensor(golden).to(output_dtype))).sum())
    if info["output_overflow_count"]:
        raise OutOfRange(f"{info['output_overflow_count']} reference rows overflow {output_dtype}")
    return src, a, x, ref, host, golden


def check_output(ref, actual, golden, output_dtype, rtol, atol):
    """Keep the existing allclose contract, plus an independent extended row check."""
    from tests.utils import tensor_accuracy_metrics

    y = actual.detach().cpu()
    expected = torch.as_tensor(golden).to(output_dtype)
    checks = ref.check_mixed(y, output_dtype)
    metrics = tensor_accuracy_metrics(y, expected, rtol, atol)
    checks["allclose_status"] = "PASS" if metrics.pop("passed") else "FAIL"
    details = []
    if metrics["failed_elements"]:
        close = torch.isfinite(y) & torch.isfinite(expected) & torch.isclose(
            y, expected, rtol=rtol, atol=atol)
        for i in (~close).nonzero().flatten()[:32].tolist():
            total, scale, n = ref.inspect_row(i)
            details.append(dict(row=i, nnz=n, actual=float(y[i]) if torch.isfinite(y[i]) else None,
                                golden=float(expected[i]), extended=total, scale=scale,
                                accum_bound=4 * n * 2**-24 * scale))
    checks["allclose_failed_rows"] = json.dumps(details, separators=(",", ":"))
    return dict(**metrics, **checks)
