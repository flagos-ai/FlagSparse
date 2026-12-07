"""CPU sparse diagnostic backend; never a hidden replacement for FlagSparse."""

from importlib import import_module

from . import UnsupportedError
from .flagsparse_backend import _BoundProduct, _copy_csr_arrays, _form_shape


class TorchBackend:
    def __init__(self, device="cpu", profile=None):
        self.device = device
        self.profile = profile or {}
        self._torch = None

    def _ensure_runtime(self):
        if self._torch is not None:
            return
        try:
            torch = import_module("torch")
        except ImportError as exc:
            raise RuntimeError("CPU tensor diagnostics require a CPU-capable torch installation") from exc
        self.device = torch.device(self.device)
        if self.device.type != "cpu":
            raise UnsupportedError("TorchBackend is a CPU diagnostic, not a GPU performance baseline")
        self._torch = torch

    def list_algorithms(self, form="vector"):
        if form not in ("vector", "batch"):
            raise ValueError("form must be 'vector' or 'batch'")
        return ["torch_csr"]

    def bind_product(self, matrix64, precision, *, form, batch_size=None, algorithm="auto"):
        self._ensure_runtime()
        torch = self._torch
        if algorithm not in ("auto", "default", "torch_csr"):
            raise UnsupportedError(f"CPU diagnostics do not provide algorithm {algorithm!r}")
        if precision.storage_dtype not in ("float32", "float64") or precision.output_dtype != precision.storage_dtype:
            raise UnsupportedError("CPU sparse diagnostics support only FP32 and FP64 same-type products")
        data, indices, indptr, n = _copy_csr_arrays(matrix64)
        shape = _form_shape(n, form, batch_size)
        dtype = getattr(torch, precision.storage_dtype)
        values = torch.as_tensor(data, dtype=dtype, device=self.device)
        # NumPy empty arrays have stride 0; as_tensor, clone and contiguous
        # preserve that stride. Older torch CSR validators require stride 1
        # even when nnz == 0, so create the empty index tensor explicitly.
        cols = (torch.empty(0, dtype=torch.int64, device=self.device) if indices.size == 0 else
                torch.as_tensor(indices, dtype=torch.int64, device=self.device))
        ptr = torch.as_tensor(indptr, dtype=torch.int64, device=self.device)
        matrix = torch.sparse_csr_tensor(ptr, cols, values, size=(n, n), device=self.device,
                                         check_invariants=True)
        report = dict(backend="torch_cpu_diagnostic", device=str(self.device), form=form, n=n,
                      batch_size=batch_size, precision=precision.name, a_dtype=precision.storage_dtype,
                      rhs_dtype=precision.storage_dtype, out_dtype=precision.output_dtype,
                      state_dtype=precision.state_dtype, alg_requested=algorithm, alg_resolved="torch_csr",
                      declared_compute_dtype=precision.storage_dtype, actual_compute_dtype="unknown",
                      compute_evidence="CPU sparse library declaration; not a GPU baseline",
                      capability_status="declared_only", same_device_gpu_baseline=False)

        def invoke(rhs, out, diagnostic):
            with torch.no_grad():
                result = torch.sparse.mm(matrix, rhs[:, None] if form == "vector" else rhs)
                out.copy_(result[:, 0] if form == "vector" else result)
            return out

        return _BoundProduct(torch=torch, invoke=invoke, shape=shape, device=self.device,
                             input_dtype=dtype, output_dtype=dtype, sources=(values, cols, ptr), report=report)

    def synchronize(self):
        self._ensure_runtime()  # CPU operations already completed before returning.

    def environment(self):
        self._ensure_runtime()
        return dict(backend="torch_cpu_diagnostic", device=str(self.device), platform="cpu",
                    torch_version=str(self._torch.__version__), gpu_available=False,
                    same_device_gpu_baseline=False)
