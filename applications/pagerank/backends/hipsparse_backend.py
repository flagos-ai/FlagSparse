"""Native hipSPARSE FP64 baseline for the registered PageRank query."""
import importlib.util
from pathlib import Path
from functools import lru_cache

from . import UnsupportedError
from .flagsparse_backend import _BoundProduct, _copy_csr_arrays, _form_shape

HELPER = Path(__file__).resolve().parents[3] / "tests" / "cusparse_generic_baseline.py"
ALGORITHM = "hipsparse_default"


@lru_cache(maxsize=1)
def _helper():
    spec = importlib.util.spec_from_file_location("_pr_native_hipsparse", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HipSparseBackend:
    def __init__(self, device="cuda:0"):
        import torch
        if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
            raise UnsupportedError("native hipSPARSE requires a working HIP torch device")
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("use an indexed HIP device, e.g. cuda:0")
        self.plans = []

    def environment(self):
        import torch
        return dict(backend="hipsparse", platform="rocm", device=str(self.device),
                    device_name=torch.cuda.get_device_name(self.device), torch_version=str(torch.__version__),
                    hip_version=torch.version.hip, gpu_available=True)

    def synchronize(self):
        import torch
        torch.cuda.synchronize(self.device)

    def close(self):
        try:
            self.synchronize()
        finally:
            while self.plans:
                self.plans.pop().close()

    def bind_product(self, matrix64, precision, *, form, batch_size=None, algorithm=ALGORITHM):
        import torch
        from ..models import PRECISIONS
        if precision != PRECISIONS["fp64"] or algorithm != ALGORITHM:
            raise UnsupportedError("the vendor reference requires native FP64 and the default algorithm")
        values, cols, ptr, n = _copy_csr_arrays(matrix64)
        shape = _form_shape(n, form, batch_size)
        arrays = tuple(torch.as_tensor(a, device=self.device) for a in (values, cols, ptr))
        report = dict(backend="hipsparse", precision="fp64", alg_requested=algorithm,
                      alg_resolved=algorithm, declared_compute_dtype="float64")
        plan = None
        pointers = None

        def invoke(rhs, out, diagnostic):
            nonlocal plan, pointers
            current = (rhs.data_ptr(), out.data_ptr())
            if plan is None:  # during the mandatory preflight, never in a timed query
                args = ("csr", arrays, (n, n), rhs, out, "non")
                native = _helper()
                try:
                    if form == "vector":
                        plan = native.prepare_spmv(*args, torch.float64, backend="rocm")
                    else:
                        plan = native.prepare_spmm(*args, "non", torch.float64, backend="rocm")
                except (NotImplementedError, OSError, AttributeError) as exc:
                    raise UnsupportedError(str(exc)) from exc
                self.plans.append(plan)
                if plan.metadata["vendor_backend"] != "hipsparse":
                    raise RuntimeError("unexpected vendor implementation")
                report["metadata"] = dict(plan.metadata)
                pointers = current
            if pointers != current:
                raise ValueError("native descriptors require the registered rhs/out buffers")
            return plan.run()

        return _BoundProduct(torch=torch, invoke=invoke, shape=shape, device=self.device,
                             input_dtype=torch.float64, output_dtype=torch.float64,
                             sources=arrays, report=report, context=lambda: torch.cuda.device(self.device))
