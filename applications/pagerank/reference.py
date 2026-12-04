"""Independent NumPy/SciPy reference, never a GPU performance baseline."""

from __future__ import annotations

import numpy as np

from .inputs import validate_probabilities
from .interfaces import ResidualObservation
from .models import SolveConfig, SolveResult


def _validate_alpha_scale(alpha, scale):
    if not np.isfinite(alpha) or not 0 <= alpha < 1:
        raise ValueError("alpha must be finite and in [0, 1)")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")


def _state_array(state, graph, queries):
    state = np.asarray(state)
    if np.iscomplexobj(state):
        raise ValueError("PageRank state must be real")
    expected = np.asarray(queries.V64).shape
    if state.ndim not in (1, 2) or state.shape != expected or state.shape[0] != graph.n:
        raise ValueError("state shape must match the graph and personalization")
    return np.asarray(state, dtype=np.float64)


def _step(state, graph, v, alpha, scale=1.0):
    mass = np.sum(state[graph.dangling], axis=0, dtype=np.float64)
    return alpha * (graph.P64 @ state) + (alpha * mass + scale * (1 - alpha)) * v


def check_original_residual(state, graph, queries, alpha, scale=1.0) -> ResidualObservation:
    """Evaluate the original, unquantized problem in probability units."""
    _validate_alpha_scale(alpha, scale)
    state = _state_array(state, graph, queries)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        probabilities = state / scale
        mapped = _step(probabilities, graph, np.asarray(queries.V64, dtype=np.float64), alpha)
        residuals = np.atleast_1d(np.sum(np.abs(mapped - probabilities), axis=0, dtype=np.float64))
    finite_columns = np.atleast_1d(np.isfinite(state).all(axis=0)) & np.isfinite(residuals)
    values = tuple(float(rho) if finite else float("inf")
                   for rho, finite in zip(residuals, finite_columns))
    return ResidualObservation(values, max(values), bool(finite_columns.all()))


def cpu_reference_solve(graph, queries, config: SolveConfig) -> SolveResult:
    """Solve with original FP64 values; report the actual original residual."""
    _validate_alpha_scale(config.alpha, config.scale)
    if not np.isfinite(config.epsilon_l1) or config.epsilon_l1 <= 0:
        raise ValueError("epsilon_l1 must be finite and positive")
    for name in ("max_iter", "check_every"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    validate_probabilities(queries.V64)
    validate_probabilities(queries.initial64)
    initial = _state_array(queries.initial64, graph, queries)
    with np.errstate(over="ignore", invalid="ignore"):
        state = initial.copy() * config.scale
    trace = []
    threshold = (1 - config.alpha) * config.epsilon_l1

    def check(iteration):
        observation = check_original_residual(state, graph, queries, config.alpha, config.scale)
        trace.append({"iteration": iteration, "precision": "fp64",
                      "rho_l1_by_column": list(observation.rho_l1_by_column),
                      "max_rho_l1": observation.max_rho_l1, "finite": observation.finite})
        return observation

    if config.initial_check or not np.isfinite(state).all():
        observation = check(0)
        if not observation.finite:
            return SolveResult("NONFINITE", state / config.scale, 0, trace, reason="nonfinite initial state")
        if observation.max_rho_l1 <= threshold:
            return SolveResult("PASS", state / config.scale, 0, trace)
    for iteration in range(1, config.max_iter + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            state = _step(state, graph, queries.V64, config.alpha, config.scale)
        if iteration % config.check_every == 0 or iteration == config.max_iter or not np.isfinite(state).all():
            observation = check(iteration)
            if not observation.finite:
                return SolveResult("NONFINITE", state / config.scale, iteration, trace, reason="nonfinite FP64 reference step")
            if observation.max_rho_l1 <= threshold:
                return SolveResult("PASS", state / config.scale, iteration, trace)
    return SolveResult("MAX_ITER", state / config.scale, config.max_iter, trace,
                       reason="original-problem residual exceeded the registered threshold")


def compare_solution(scores, reference_scores) -> dict:
    """Compare matching probability columns; invalid metrics are JSON-safe nulls."""
    scores, reference = np.asarray(scores), np.asarray(reference_scores)
    if (scores.shape != reference.shape or scores.ndim not in (1, 2)
            or not scores.shape[0] or np.iscomplexobj(scores) or np.iscomplexobj(reference)):
        raise ValueError("scores and reference must have the same nonempty real vector/matrix shape")
    if scores.ndim == 2 and not scores.shape[1]:
        raise ValueError("score matrix must have at least one query")
    a, b = scores.astype(np.float64, copy=False), reference.astype(np.float64, copy=False)
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    finite_scores = np.isfinite(a).all(axis=0)
    finite_reference = np.isfinite(b).all(axis=0)
    valid = finite_scores & finite_reference
    l1, linf, mass, minimum = [], [], [], []
    top = {100: [], 1000: []}
    node_order = np.arange(a.shape[0])

    def finite_number(value):
        return float(value) if np.isfinite(value) else None

    for j in range(a.shape[1]):
        if valid[j]:
            with np.errstate(over="ignore", invalid="ignore"):
                differences = np.abs(a[:, j] - b[:, j])
                l1.append(finite_number(np.sum(differences)))
                linf.append(finite_number(np.max(differences)))
            order_a = np.lexsort((node_order, -a[:, j]))
            order_b = np.lexsort((node_order, -b[:, j]))
            for k in top:
                width = min(k, a.shape[0])
                top[k].append(float(np.intersect1d(order_a[:width], order_b[:width]).size / width))
        else:
            l1.append(None)
            linf.append(None)
            for values in top.values():
                values.append(None)
        with np.errstate(over="ignore", invalid="ignore"):
            mass.append(finite_number(abs(a[:, j].sum() - 1)) if finite_scores[j] else None)
        minimum.append(float(a[:, j].min()) if finite_scores[j] else None)

    def complete_max(values):
        return max(values) if all(value is not None and np.isfinite(value) for value in values) else None

    def complete_mean(values):
        return float(np.mean(values)) if all(value is not None for value in values) else None

    return {"finite": bool(finite_scores.all()), "reference_finite": bool(finite_reference.all()),
            "metrics_finite": all(value is not None for values in (l1, linf, mass) for value in values),
            "l1_error_by_column": l1, "l1_error_max": complete_max(l1),
            "linf_error_by_column": linf, "linf_error_max": complete_max(linf),
            "mass_error_by_column": mass, "mass_error_max": complete_max(mass),
            "min_value_by_column": minimum,
            "min_value": min(minimum) if finite_scores.all() else None,
            "negative_count": int(np.count_nonzero(a < 0)),
            "top100_overlap_by_column": top[100], "top100_overlap": complete_mean(top[100]),
            "top1000_overlap_by_column": top[1000], "top1000_overlap": complete_mean(top[1000])}
