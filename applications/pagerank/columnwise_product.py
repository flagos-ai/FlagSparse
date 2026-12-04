"""A measured columnwise SpMV baseline for an N-by-B application input."""


class ColumnwiseProduct:
    """Pack each column into reusable contiguous vectors inside apply.

    Packing, product calls and unpacking belong to this product's execution
    cost. The instance is sequential and is not safe for concurrent calls.
    """

    def __init__(self, vector_product, n, batch_size, device, spec):
        import torch

        if type(n) is not int or n <= 0 or type(batch_size) is not int or batch_size <= 0:
            raise ValueError("n and batch_size must be positive integers")
        if not callable(getattr(vector_product, "apply", None)):
            raise TypeError("vector_product must implement apply")
        storage_dtype = getattr(torch, spec.storage_dtype, None)
        output_dtype = getattr(torch, spec.output_dtype, None)
        allowed = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if storage_dtype not in allowed or output_dtype not in allowed:
            raise ValueError("unsupported floating input/output type")
        if output_dtype != storage_dtype and not (
            storage_dtype in (torch.float16, torch.bfloat16) and output_dtype == torch.float32
        ):
            raise ValueError("unsupported input/output precision combination")
        self._product = vector_product
        self._shape = (n, batch_size)
        self._rhs = torch.empty(n, device=device, dtype=storage_dtype)
        self._out = torch.empty(n, device=device, dtype=output_dtype)

    def apply(self, rhs, *, out):
        import torch

        for label, tensor, buffer in (("rhs", rhs, self._rhs), ("out", out, self._out)):
            if not torch.is_tensor(tensor):
                raise TypeError(f"{label} must be a tensor")
            if tuple(tensor.shape) != self._shape or tensor.dtype != buffer.dtype or tensor.device != buffer.device:
                raise ValueError(f"{label} does not match the bound shape/dtype/device")
            if not tensor.is_contiguous():
                raise ValueError(f"{label} must have contiguous row layout")
        if rhs.untyped_storage().data_ptr() == out.untyped_storage().data_ptr():
            raise ValueError("out must not overlap rhs storage")
        with torch.no_grad():
            for column in range(self._shape[1]):
                self._rhs.copy_(rhs[:, column])
                result = self._product.apply(self._rhs, out=self._out)
                if result is not self._out:
                    raise RuntimeError("vector product must return its supplied out")
                out[:, column].copy_(result)
        return out
