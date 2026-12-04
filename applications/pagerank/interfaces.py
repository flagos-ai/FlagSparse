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
