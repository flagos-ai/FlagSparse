"""Small, vendor-independent contracts used by the solver."""

from dataclasses import dataclass
from typing import Any, Protocol


class SparseProduct(Protocol):
    def apply(self, rhs: Any, *, out: Any) -> Any:
        """Compute the bound P @ rhs, overwriting and returning out."""
        ...


@dataclass(frozen=True)
class ResidualObservation:
    rho_l1_by_column: tuple[float, ...]
    max_rho_l1: float
    finite: bool


class ResidualChecker(Protocol):
    def evaluate(self, state: Any, *, scale: float) -> ResidualObservation:
        """Return original-problem residuals ready for a host decision."""
        ...


class AdaptiveResidualChecker(ResidualChecker, Protocol):
    def reference_step(self, state: Any, *, scale: float) -> Any:
        """Return a new same-device FP64 tensor F64(state / scale).

        The result is in probability units and must not alias state or reusable
        checker/product buffers. Fixed policies need only ResidualChecker.
        """
        ...


class CombinedAdaptiveResidualChecker(AdaptiveResidualChecker, Protocol):
    """Optional acceleration; custom checkers may keep the two-call contract."""

    def evaluate_with_reference(self, state: Any, *, scale: float) -> tuple[ResidualObservation, Any]:
        """Return residuals and an independent FP64 F(state / scale) together.

        The reference belongs to this exact state/checkpoint only. It must not
        alias solver inputs, mode buffers, or the checker's reusable work arrays.
        Reusing it for candidate probes avoids a second reference product; it
        does not permit reusing errors from a previous state.
        """
        ...


class RankingObserver(Protocol):
    """Online observations never receive the converged offline reference.

    Confirmation uses only an independent one-step map of the current state.
    It is a probe, not an accepted iterate or a proof of final ranking quality.
    """

    def reset(self) -> None:
        """Clear per-solve stability history before a new solve/repetition."""
        ...

    def observe(self, state: Any, *, iteration: int, scale: float,
                checker: AdaptiveResidualChecker, reference: Any = None) -> dict:
        """Return ready/valid, a compact checkpoint and per-call wall times."""
        ...

    def compare_step(self, candidate: Any, reference: Any, *, scale: float = 1.0) -> dict:
        """Compare candidate/scale with a same-state FP64 step in probability units."""
        ...

    def extract(self, state: Any, *, scale: float = 1.0) -> dict:
        """Materialize only the compact ranking output, including transfer cost."""
        ...
