"""Public-API adapter. The solver sees only a bound product's ``apply`` method."""

from contextlib import nullcontext
from copy import deepcopy
from importlib import import_module
import os
from pathlib import Path

from . import UnsupportedError


def _form_shape(n, form, batch_size):
    if form == "vector":
        if batch_size is not None:
            raise ValueError("vector products do not accept batch_size")
        return (n,)
    if form != "batch":
        raise ValueError("form must be 'vector' or 'batch'")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch products require a positive integer batch_size")
    return (n, batch_size)


def _copy_csr_arrays(matrix64):
    import numpy as np
    from scipy import sparse

    if not sparse.issparse(matrix64) or matrix64.format != "csr":
        raise TypeError("matrix64 must be a SciPy CSR matrix/array")
    if matrix64.dtype != np.dtype("float64"):
        raise TypeError("matrix64 must preserve the original float64 values")
    matrix = matrix64.copy()
    matrix.check_format(full_check=True)
    n, m = matrix.shape
    if n != m or n < 1:
        raise ValueError("PageRank requires a nonempty square matrix")
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("PageRank matrix values must be finite and nonnegative")
    limit = np.iinfo(np.int32).max
    if n > limit or matrix.nnz > limit:
        raise UnsupportedError("initial adapter requires int32-safe dimensions and nnz")
    for name, array in (("indices", matrix.indices), ("indptr", matrix.indptr)):
        if array.size and (array.min() < 0 or array.max() > limit):
            raise UnsupportedError(f"{name} cannot be represented by int32")
    return (matrix.data.copy(), matrix.indices.astype(np.int32, copy=True),
            matrix.indptr.astype(np.int32, copy=True), n)


def _profile_config(profile, form, algorithm):
    """A profile may configure an explicit route, but never replace library auto."""
    entry = profile.get(form, {})
    if not isinstance(entry, dict):
        raise TypeError(f"profile.{form} must be a dictionary")
    config = entry.get("config")
    if config is not None and not isinstance(config, dict):
        raise TypeError(f"profile.{form}.config must be a dictionary")
    if algorithm == "auto" or entry.get("algorithm") != algorithm:
        return None
    return deepcopy(config) or None


def _storage_key(tensor):
    # Conservatively reject shared storage, including disjoint views. This matches
    # the public library's alias restriction without importing private helpers.
    return (str(tensor.device), tensor.untyped_storage().data_ptr())


class _BoundProduct:
    def __init__(self, *, torch, invoke, shape, device, input_dtype, output_dtype,
                 sources, report, context=None):
        self._torch = torch
        self._invoke = invoke
        self._shape = tuple(shape)
        self._device = device
        self._input_dtype = input_dtype
        self._output_dtype = output_dtype
        self._sources = tuple(sources)
        self._context = context or nullcontext
        self.report = report

    def validate_contract(self, rhs, *, out):
        torch = self._torch
        for name, tensor, dtype in (("rhs", rhs, self._input_dtype),
                                     ("out", out, self._output_dtype)):
            if not torch.is_tensor(tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if tuple(tensor.shape) != self._shape:
                raise ValueError(f"{name}.shape must equal {self._shape}")
            if tensor.device != self._device:
                raise ValueError(f"{name}.device must equal {self._device}")
            if tensor.dtype != dtype:
                raise TypeError(f"{name}.dtype must equal {dtype}")
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous for the initial row-layout adapter")
        target = _storage_key(out)
        if any(_storage_key(tensor) == target for tensor in (rhs,) + self._sources):
            raise ValueError("out must not alias rhs or matrix storage")

    def apply(self, rhs, *, out):
        self.validate_contract(rhs, out=out)
        with self._context():
            result = self._invoke(rhs, out, False)
        if result is not out:
            raise RuntimeError("backend violated the contract: apply must return out itself")
        return result


class FlagSparseBackend:
    """Bind native CSR products; no CPU or precision fallback is performed."""

    def __init__(self, device="cuda:0", profile=None):
        if profile is not None and not isinstance(profile, dict):
            raise TypeError("profile must be a dictionary or None")
        self.device = device
        self.profile = deepcopy(profile or {})
        self._torch = None
        self._fs = None
        self._backend = None
        self._compiler_identity = None

    def _ensure_runtime(self):
        if self._fs is not None:
            return
        try:
            torch = import_module("torch")
        except ImportError as exc:
            raise RuntimeError("FlagSparse backend needs the target node's torch installation") from exc
        device = torch.device(self.device)
        if device.type != "cuda":
            raise UnsupportedError("initial FlagSparse adapter supports CUDA/ROCm torch devices only")
        if not torch.cuda.is_available():
            raise RuntimeError("FlagSparse backend requires an available CUDA/DCU GPU")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(device)  # Invalid ordinals are real errors.
        # Direct `python -m applications.pagerank run/smoke` must obey the same
        # compiler contract as the collector, before importing native kernels.
        from tools.ci.flagtree_environment import collect_flagtree_identity, flagtree_identity_errors
        compiler_identity = collect_flagtree_identity()
        errors = flagtree_identity_errors(compiler_identity)
        if errors:
            raise RuntimeError("PageRank GPU execution requires current-environment FlagTree: " + "; ".join(errors))
        try:
            fs = import_module("flagsparse")
        except ImportError as exc:
            raise RuntimeError("FlagSparse import failed; check the active Python environment or PYTHONPATH") from exc
        selected = os.environ.get("PAGERANK_FLAGSPARSE_INIT")
        if selected and Path(fs.__file__).resolve() != Path(selected).resolve():
            raise RuntimeError(f"FlagSparse import mismatch: loaded {fs.__file__}, selected {selected}")
        self._torch, self._fs = torch, fs
        self._compiler_identity = compiler_identity
        self.device = device
        self._backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        self._gpu_identity = {"accelerator": "cuda"}
        if self._backend == "rocm":
            try:
                compiler = import_module("triton._flagtree_backend").FLAGTREE_BACKEND
            except (ImportError, AttributeError):
                compiler = "unknown"
            # Keep the public FlagSparse backend name 'rocm'. HCU is the compiler
            # identity, not a torch device type or an operator registry key.
            self._gpu_identity = dict(accelerator="dcu" if compiler == "hcu" else "hip",
                                      compiler_backend=compiler, gcn_arch=getattr(properties, "gcnArchName", None))

    def list_algorithms(self, form="vector"):
        if form not in ("vector", "batch"):
            raise ValueError("form must be 'vector' or 'batch'")
        self._ensure_runtime()
        query = (self._fs.list_spmv_csr_algorithms if form == "vector"
                 else self._fs.list_spmm_csr_algorithms)
        return [name for name in query() if name != "auto"]

    def supported_algorithms(self, form, precision):
        """Use the exact same CSR request for collection planning and binding."""
        self._ensure_runtime()
        if form not in ("vector", "batch"):
            raise ValueError("invalid product form")
        query = self._fs.list_spmv_csr_algorithms if form == "vector" else self._fs.list_spmm_csr_algorithms
        storage = getattr(self._torch, precision.storage_dtype)
        request = dict(op="non", dtype=storage, rhs_dtype=storage,
                       out_dtype=getattr(self._torch, precision.output_dtype), backend=self._backend)
        if form == "batch":
            request["layout"] = "row"
        return query(**request)

    def bind_product(self, matrix64, precision, *, form, batch_size=None, algorithm="auto"):
        self._ensure_runtime()
        torch, fs = self._torch, self._fs
        algorithm = "auto" if algorithm == "default" else algorithm
        if not isinstance(algorithm, str) or not algorithm:
            raise ValueError("algorithm must be a nonempty string")
        data, indices, indptr, n = _copy_csr_arrays(matrix64)
        shape = _form_shape(n, form, batch_size)
        allowed = {"float16", "bfloat16", "float32", "float64"}
        if precision.storage_dtype not in allowed or precision.output_dtype not in allowed:
            raise UnsupportedError("only real floating-point precision modes are supported")
        storage_dtype = getattr(torch, precision.storage_dtype)
        output_dtype = getattr(torch, precision.output_dtype)
        supported = self.supported_algorithms(form, precision)
        if algorithm != "auto" and algorithm not in supported:
            raise UnsupportedError(f"{algorithm} is not declared for {precision.name}/{form}/{self._backend}")
        if not supported:
            raise UnsupportedError(f"no declared {form} route for {precision.name}/{self._backend}")
        config = _profile_config(self.profile, form, algorithm)
        with torch.cuda.device(self.device):
            values = torch.as_tensor(data, dtype=storage_dtype, device=self.device)
            cols = torch.as_tensor(indices, dtype=torch.int32, device=self.device)
            ptr = torch.as_tensor(indptr, dtype=torch.int32, device=self.device)
            if form == "vector":
                prepared = fs.prepare_spmv_csr(values, cols, ptr, (n, n), op="non",
                                               alg=algorithm, config=config,
                                               index_fallback_policy="strict")
            else:
                prepared = fs.prepare_spmm_csr_route(values, cols, ptr, (n, n), op="non",
                                                     alg=algorithm, config=config)
        declared = "unknown"
        if algorithm != "auto":
            spec_query = fs.get_spmv_csr_algorithm_spec if form == "vector" else fs.get_spmm_csr_algorithm_spec
            declared = spec_query(algorithm).get("compute_dtype", "unknown")
        report = dict(backend="flagsparse", device=str(self.device), platform=self._backend,
                      form=form, n=n, batch_size=batch_size, precision=precision.name,
                      a_dtype=precision.storage_dtype, rhs_dtype=precision.storage_dtype,
                      out_dtype=precision.output_dtype, state_dtype=precision.state_dtype,
                      index_dtype="int32", indptr_dtype="int32", layout="row",
                      alg_requested=algorithm, alg_resolved="unknown", config=config,
                      declared_compute_dtype=declared, actual_compute_dtype="unknown",
                      compute_evidence="source/runtime validation required",
                      capability_status="declared_only", import_path=str(fs.__file__))

        def invoke(rhs, out, diagnostic):
            kwargs = dict(out=out, out_dtype=output_dtype, return_time=False,
                          return_meta=diagnostic, timing=False)
            if form == "vector":
                return fs.flagsparse_spmv_csr_run(prepared, rhs, **kwargs)
            return fs.flagsparse_spmm_csr_run(prepared, rhs, op_b="non", dense_layout="row",
                                             diagnostics=False, **kwargs)

        return _BoundProduct(torch=torch, invoke=invoke, shape=shape, device=self.device,
                             input_dtype=storage_dtype, output_dtype=output_dtype,
                             sources=(values, cols, ptr), report=report,
                             context=lambda: torch.cuda.device(self.device))

    def diagnostics(self, product, rhs, out):
        """Optional separate execution; the caller must exclude it from solve time."""
        if not isinstance(product, _BoundProduct) or product.report.get("backend") != "flagsparse":
            raise TypeError("diagnostics requires a product bound by FlagSparseBackend")
        product.validate_contract(rhs, out=out)
        with product._context():
            result, meta = product._invoke(rhs, out, True)
        if result is not out:
            raise RuntimeError("diagnostic run did not return the requested out")
        product.report["metadata"] = deepcopy(meta)
        product.report["alg_resolved"] = meta.get("alg_resolved", meta.get("alg", "unknown"))
        product.report["declared_compute_dtype"] = meta.get(
            "compute_dtype", product.report["declared_compute_dtype"])
        # Metadata is a declaration, not independent proof of every kernel branch.
        return deepcopy(meta)

    def synchronize(self):
        self._ensure_runtime()
        self._torch.cuda.synchronize(self.device)

    def environment(self):
        self._ensure_runtime()
        torch = self._torch
        return dict(backend="flagsparse", platform=self._backend, device=str(self.device),
                    device_name=torch.cuda.get_device_name(self.device), torch_version=str(torch.__version__),
                    cuda_version=getattr(torch.version, "cuda", None), hip_version=getattr(torch.version, "hip", None),
                    **self._gpu_identity,
                    flagsparse_version=str(getattr(self._fs, "__version__", "unknown")),
                    flagsparse_import_path=str(self._fs.__file__), gpu_available=True,
                    compiler_identity=deepcopy(self._compiler_identity))
