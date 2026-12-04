"""Original-problem residual checking, separate from approximate products."""

import math
from numbers import Real

from .interfaces import ResidualObservation


def _validate_number(value, name, *, alpha=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if (alpha and not 0 <= value < 1) or (not alpha and value <= 0):
        raise ValueError(f"{name} is outside its valid range")


class CPUResidualChecker:
    """Use the independent SciPy reference, including any D2H in evaluate.

    graph and queries are the runner's frozen original FP64 problem. No GPU
    package is imported to construct this checker or to check a NumPy state.
    """

    def __init__(self, graph, queries, alpha):
        _validate_number(alpha, "alpha", alpha=True)
        self._graph = graph
        self._queries = queries
        self._alpha = alpha

    def evaluate(self, state, *, scale=1.0):
        from .reference import check_original_residual

        _validate_number(scale, "scale")
        if hasattr(state, "detach"):
            if state.is_complex():
                raise ValueError("PageRank state must be real")
            # The conversion and synchronization happen at the online check,
            # not in setup or hidden outside the caller's solve wall time.
            state = state.detach().double().cpu().numpy()
        return check_original_residual(state, self._graph, self._queries, self._alpha, scale)


class TorchResidualChecker:
    """Evaluate original P64 on the state's device using an independent product.

    The product is already bound to the original matrix and FP64 input/output.
    This sequential checker owns its RHS/out and copies V64 and dangling; it
    never reuses the approximate solver's writable buffers.
    """

    def __init__(self, product, personalization64, dangling, alpha):
        import torch

        _validate_number(alpha, "alpha", alpha=True)
        if not callable(getattr(product, "apply", None)):
            raise TypeError("product must implement apply")
        if (not torch.is_tensor(personalization64) or personalization64.dtype != torch.float64
                or personalization64.ndim not in (1, 2)
                or any(size <= 0 for size in personalization64.shape)):
            raise ValueError("personalization64 must be a nonempty FP64 vector or matrix")
        if (not torch.is_tensor(dangling) or dangling.dtype != torch.bool
                or dangling.shape != (personalization64.shape[0],)
                or dangling.device != personalization64.device):
            raise ValueError("dangling must be a boolean vector on the personalization device")
        if (not bool(torch.isfinite(personalization64).all().item())
                or bool((personalization64 < 0).any().item())
                or not bool(torch.isclose(personalization64.sum(dim=0),
                                          torch.ones_like(personalization64.sum(dim=0)),
                                          rtol=1e-12, atol=1e-12).all().item())):
            raise ValueError("personalization64 must contain normalized probability columns")
        self._product = product
        self._alpha = alpha
        self._v = personalization64.detach().clone().contiguous()
        self._dangling = dangling.detach().clone()
        self._rhs = torch.empty_like(self._v)
        self._out = torch.empty_like(self._v)

    def evaluate(self, state, *, scale=1.0):
        import torch

        _validate_number(scale, "scale")
        if (not torch.is_tensor(state) or not state.is_floating_point()
                or state.shape != self._v.shape or state.device != self._v.device):
            raise ValueError("state must match the bound shape/device and be real floating point")
        with torch.no_grad():
            self._rhs.copy_(state)
            self._rhs.div_(scale)
            result = self._product.apply(self._rhs, out=self._out)
            if result is not self._out:
                raise RuntimeError("FP64 check product must return the supplied out")
            mass = self._rhs[self._dangling].sum(dim=0)
            self._out.mul_(self._alpha)
            self._out.add_(self._v * (self._alpha * mass + 1.0 - self._alpha))
            residuals = (self._out - self._rhs).abs().sum(dim=0)
            finite_columns = torch.isfinite(self._rhs).all(dim=0) & torch.isfinite(residuals)
            residuals = torch.where(finite_columns, residuals, torch.full_like(residuals, math.inf))
            # Only O(B) data is read back; the result is ready for a host branch.
            values = tuple(float(x) for x in residuals.reshape(-1).cpu().tolist())
        return ResidualObservation(values, max(values), all(math.isfinite(x) for x in values))
