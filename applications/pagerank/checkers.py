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

    def reference_step(self, state, *, scale=1.0):
        """Map the original FP64 problem, including D2H/H2D inside this call."""
        import numpy as np
        import torch

        _validate_number(scale, "scale")
        if (not torch.is_tensor(state) or not state.is_floating_point()
                or tuple(state.shape) != tuple(np.asarray(self._queries.V64).shape)):
            raise ValueError("state must be a real floating tensor matching the original queries")
        with torch.no_grad():
            probabilities = state.detach().double().cpu().numpy() / scale
            mass = probabilities[self._graph.dangling].sum(axis=0, dtype=np.float64)
            mapped = self._alpha * (self._graph.P64 @ probabilities)
            mapped += np.asarray(self._queries.V64, dtype=np.float64) * (
                self._alpha * mass + 1.0 - self._alpha)
            # torch.tensor copies even for a CPU input: the result is independent
            # of the initial state, NumPy storage and all checker work buffers.
            return torch.tensor(mapped, dtype=torch.float64, device=state.device)

    def evaluate_with_reference(self, state, *, scale=1.0):
        """Check and return the same FP64 map, owning independent tensor storage.

        No state is cached on the checker: this result is only valid for this
        call's accepted state, and the solver passes it to that checkpoint's
        probes. CPU/GPU transfers remain inside the caller's solve timer.
        """
        import numpy as np
        import torch
        from .reference import _step

        _validate_number(scale, "scale")
        if (not torch.is_tensor(state) or not state.is_floating_point()
                or tuple(state.shape) != tuple(np.asarray(self._queries.V64).shape)):
            raise ValueError("state must be a real floating tensor matching the original queries")
        with torch.no_grad():
            probabilities = state.detach().double().cpu().numpy() / scale
            # Keep the exact arithmetic grouping of evaluate(), not merely an
            # algebraically equivalent update: the residual protocol is shared
            # with legacy/fixed policies and its comparison key must stay valid.
            mapped = _step(probabilities, self._graph,
                           np.asarray(self._queries.V64, dtype=np.float64), self._alpha)
            rho = np.atleast_1d(np.abs(mapped - probabilities).sum(axis=0))
            finite = np.atleast_1d(np.isfinite(probabilities).all(axis=0)) & np.isfinite(rho)
            values = tuple(float(x) if ok else math.inf for x, ok in zip(rho, finite))
            observation = ResidualObservation(values, max(values), all(math.isfinite(x) for x in values))
            return observation, torch.tensor(mapped, dtype=torch.float64, device=state.device)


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

    def _map(self, state, scale):
        import torch

        _validate_number(scale, "scale")
        if (not torch.is_tensor(state) or not state.is_floating_point()
                or state.shape != self._v.shape or state.device != self._v.device):
            raise ValueError("state must match the bound shape/device and be real floating point")
        self._rhs.copy_(state)
        self._rhs.div_(scale)
        result = self._product.apply(self._rhs, out=self._out)
        if result is not self._out:
            raise RuntimeError("FP64 check product must return the supplied out")
        mass = self._rhs[self._dangling].sum(dim=0)
        self._out.mul_(self._alpha)
        self._out.add_(self._v * (self._alpha * mass + 1.0 - self._alpha))
        return self._out

    def reference_step(self, state, *, scale=1.0):
        """Return independent F64(state / scale), never an internal output alias."""
        import torch

        with torch.no_grad():
            return self._map(state, scale).clone()

    def evaluate(self, state, *, scale=1.0):
        import torch

        with torch.no_grad():
            self._map(state, scale)
            residuals = (self._out - self._rhs).abs().sum(dim=0)
            finite_columns = torch.isfinite(self._rhs).all(dim=0) & torch.isfinite(residuals)
            residuals = torch.where(finite_columns, residuals, torch.full_like(residuals, math.inf))
            # Only O(B) data is read back; the result is ready for a host branch.
            values = tuple(float(x) for x in residuals.reshape(-1).cpu().tolist())
        return ResidualObservation(values, max(values), all(math.isfinite(x) for x in values))

    def evaluate_with_reference(self, state, *, scale=1.0):
        """Use one FP64 product for both residual and this checkpoint's probes."""
        observation = self.evaluate(state, scale=scale)
        # evaluate has just populated _out. The clone must survive later calls
        # and cannot alias this checker's mutable product/work buffers.
        return observation, self._out.clone()
