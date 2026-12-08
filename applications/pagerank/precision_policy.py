"""Immutable adaptive settings and fixed schedules, without backend knowledge."""

import math
from dataclasses import dataclass
from numbers import Real

from .models import PRECISIONS


def _precision(value):
    if not isinstance(value, str) or value not in PRECISIONS:
        raise ValueError(f"unknown precision: {value!r}")
    return value


def _iteration(value, *, positive=False):
    if type(value) is not int or value < (1 if positive else 0):
        domain = "positive" if positive else "nonnegative"
        raise ValueError(f"iterations must be a {domain} integer")
    return value


class FixedPolicy:
    """Use one mode for every formal iteration."""

    def __init__(self, precision):
        self._initial = _precision(precision)

    @property
    def initial_precision(self):
        return self._initial

    @property
    def required_precisions(self):
        return (self._initial,)

    def precision_after(self, iterations):
        _iteration(iterations)
        return self._initial


class FixedSwitchPolicy:
    """A switch after k completed steps first affects step k + 1.

    Copy the validated schedule so later edits to a configuration dictionary
    cannot silently change an experiment already in progress.
    """

    def __init__(self, start_precision, switches):
        self._initial = _precision(start_precision)
        if not isinstance(switches, list):
            raise ValueError("switches must be a list of dictionaries")
        schedule = []
        previous_iteration, previous_precision = 0, self._initial
        for switch in switches:
            if not isinstance(switch, dict) or set(switch) != {
                "after_iterations", "precision"
            }:
                raise ValueError("each switch requires only after_iterations and precision")
            iteration = _iteration(switch["after_iterations"], positive=True)
            precision = _precision(switch["precision"])
            if iteration <= previous_iteration:
                raise ValueError("switch iterations must be strictly increasing")
            if precision == previous_precision:
                raise ValueError("a switch must change precision")
            schedule.append((iteration, precision))
            previous_iteration, previous_precision = iteration, precision
        self._schedule = tuple(schedule)

    @property
    def initial_precision(self):
        return self._initial

    @property
    def required_precisions(self):
        return tuple(dict.fromkeys((self._initial, *(p for _, p in self._schedule))))

    def precision_after(self, iterations):
        _iteration(iterations)
        precision = self._initial
        for boundary, candidate in self._schedule:
            if iterations < boundary:
                break
            precision = candidate
        return precision


@dataclass(frozen=True, init=False)
class AdaptivePolicy:
    """Configure checkpoint probes; all per-solve decisions live in solve().

    ``adaptive_error`` chooses the first feasible candidate in the supplied
    order. ``adaptive_cost`` minimizes step_ms + switch_ms / horizon, retaining
    a feasible current mode on ties. ``adaptive_rank_cost`` uses that same cost
    rule with fresh per-column, same-state ranking guards instead of the L1
    error budget. It requires cached probing and a solver ranking monitor;
    its local guard does not certify final-reference ranking quality.
    These policies do not predict future residuals or final ranking quality.
    Cached probing retains fresh per-column error checks while reusing only
    timing estimates. A longer full-search interval never suppresses the
    current-mode guard at a residual checkpoint. ``min_gain`` is a fractional
    cost-improvement threshold, applied only while the current mode is feasible.
    FP64 is required both for the unrounded initial state and explicit fallback.
    """

    kind: str
    candidates: tuple[str, ...]
    theta: float
    probe_repeats: int
    horizon: int | None
    probe_strategy: str
    probe_interval: int | None
    timing_refresh_interval: int
    min_gain: float

    def __init__(self, kind="adaptive_error", candidates=None, theta=0.05,
                 probe_repeats=2, horizon=None, probe_strategy="legacy",
                 probe_interval=None, timing_refresh_interval=50, min_gain=0.0):
        if kind not in ("adaptive_error", "adaptive_cost", "adaptive_rank_cost"):
            raise ValueError("adaptive kind must be adaptive_error, adaptive_cost or adaptive_rank_cost")
        if candidates is None:
            candidates = ["fp16_fp32", "bf16_fp32", "fp32", "fp64"]
        if not isinstance(candidates, (list, tuple)) or not candidates:
            raise ValueError("candidates must be a nonempty ordered list or tuple")
        candidates = tuple(_precision(name) for name in candidates)
        if len(set(candidates)) != len(candidates) or "fp64" not in candidates:
            raise ValueError("candidates must be unique and include fp64")
        if (isinstance(theta, bool) or not isinstance(theta, Real)
                or not math.isfinite(theta) or not 0 < theta < 1):
            raise ValueError("theta must be finite and satisfy 0 < theta < 1")
        _iteration(probe_repeats, positive=True)
        if horizon is not None:
            _iteration(horizon, positive=True)
        if probe_strategy not in ("legacy", "cached"):
            raise ValueError("probe_strategy must be legacy or cached")
        if kind == "adaptive_rank_cost" and probe_strategy != "cached":
            raise ValueError("adaptive_rank_cost requires cached probing")
        if probe_interval is not None:
            _iteration(probe_interval, positive=True)
            if probe_strategy == "legacy":
                raise ValueError("probe_interval is only supported by cached probing")
        _iteration(timing_refresh_interval, positive=True)
        if (isinstance(min_gain, bool) or not isinstance(min_gain, Real)
                or not math.isfinite(min_gain) or not 0 <= min_gain < 1):
            raise ValueError("min_gain must be finite and satisfy 0 <= min_gain < 1")
        for name, value in (("kind", kind), ("candidates", candidates), ("theta", float(theta)),
                            ("probe_repeats", probe_repeats), ("horizon", horizon),
                            ("probe_strategy", probe_strategy), ("probe_interval", probe_interval),
                            ("timing_refresh_interval", timing_refresh_interval),
                            ("min_gain", float(min_gain))):
            object.__setattr__(self, name, value)

    @property
    def initial_precision(self):
        return "fp64"

    @property
    def required_precisions(self):
        return self.candidates

    def precision_after(self, iterations):
        _iteration(iterations)
        if iterations != 0:
            raise ValueError("adaptive precision requires checkpoint probes, not an iteration-only schedule")
        return self.initial_precision
