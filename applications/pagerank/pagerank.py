"""PageRank iteration over prebound products, without vendor dependencies.

The caller owns outer timing and device synchronization. Returned scores are
restored as state.double() / scale; that conversion is part of the solve call.
"""

import math
import time
from copy import deepcopy
from numbers import Real

from . import adaptive
from .models import SolveConfig, SolveResult
from .precision_policy import AdaptivePolicy


def _validate_config(config):
    if not isinstance(config, SolveConfig):
        raise TypeError("config must be SolveConfig")
    for name in ("alpha", "epsilon_l1", "scale"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite and real")
    if not 0 <= config.alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    if config.epsilon_l1 <= 0 or config.scale <= 0:
        raise ValueError("epsilon_l1 and scale must be positive")
    for name in ("max_iter", "check_every"):
        if type(getattr(config, name)) is not int or getattr(config, name) <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(config.initial_check) is not bool:
        raise ValueError("initial_check must be boolean")


def _storage(tensor):
    return tensor.untyped_storage().data_ptr()


def _validate_mode(mode, name, initial, torch):
    if mode.spec.name != name:
        raise ValueError("mode name conflicts with its precision specification")
    if mode.spec.state_dtype not in ("float32", "float64"):
        raise ValueError("persistent state must use float32 or float64")
    if mode.spec.reduction_policy not in ("state", "fp64_scalar"):
        raise ValueError("unknown application reduction policy")
    if not callable(getattr(mode.product, "apply", None)):
        raise TypeError("mode product must implement apply")
    for label, tensor, dtype in (
        ("rhs", mode.rhs, mode.spec.storage_dtype),
        ("out", mode.out, mode.spec.output_dtype),
        ("personalization", mode.personalization, mode.spec.state_dtype),
    ):
        if not torch.is_tensor(tensor):
            raise TypeError(f"mode {label} must be a tensor")
        if tensor.shape != initial.shape or tensor.device != initial.device:
            raise ValueError(f"mode {label} shape/device does not match the state")
        if tensor.dtype != getattr(torch, dtype, None):
            raise ValueError(f"mode {label} dtype does not match its numeric contract")
    # Independent storage is a conservative, backend-independent alias contract.
    writable = (_storage(mode.rhs), _storage(mode.out))
    readonly = (_storage(initial), _storage(mode.personalization))
    if writable[0] == writable[1] or any(ptr in readonly for ptr in writable):
        raise ValueError("mode work buffers must not alias each other or readonly inputs")


def solve(*, initial_state, dangling, modes, checker, policy, config, event_sink=None,
          ranking_monitor=None):
    """Solve PR (N,) or PPR (N,B), checking the original problem periodically.

    ``initial_state`` is the unscaled probability input. Each Mode owns a
    personalization tensor already converted from the original V64 to its
    state dtype. A precision switch converts the current iterate, never r0.
    Checker errors and product execution errors propagate to the runner;
    finite-but-unconverged and nonfinite numerical outcomes return statuses.
    An optional event_sink(kind, record) receives checkpoints/decisions as they
    complete, inside solve time, so a later execution failure cannot erase them.
    With ranking_monitor, residuals remain diagnostics; only the online ranking
    rule or the iteration budget stops the solve. PASS then means an online
    rule fired, not that independent offline ranking quality has been verified.
    """
    import torch

    _validate_config(config)
    is_adaptive = isinstance(policy, AdaptivePolicy)
    rank_policy = is_adaptive and policy.kind == "adaptive_rank_cost"
    if rank_policy and ranking_monitor is None:
        raise ValueError("adaptive_rank_cost requires a ranking monitor")
    if is_adaptive and not config.initial_check:
        raise ValueError("adaptive policies require initial_check for the iteration-zero decision")
    cached_probes = is_adaptive and policy.probe_strategy == "cached"
    probe_interval = (policy.probe_interval or config.check_every) if is_adaptive else None
    if cached_probes and probe_interval % config.check_every:
        raise ValueError("adaptive probe_interval must be a multiple of check_every")
    if event_sink is not None and not callable(event_sink):
        raise TypeError("event_sink must be callable or None")
    if not torch.is_tensor(initial_state) or initial_state.ndim not in (1, 2):
        raise ValueError("initial_state must be a vector or a two-dimensional tensor")
    if not initial_state.is_floating_point() or any(size <= 0 for size in initial_state.shape):
        raise ValueError("initial_state must be a nonempty real floating tensor")
    if (not torch.is_tensor(dangling) or dangling.dtype != torch.bool
            or dangling.shape != (initial_state.shape[0],)
            or dangling.device != initial_state.device):
        raise ValueError("dangling must be a boolean vector on the state device")
    if not isinstance(modes, dict) or not modes:
        raise ValueError("modes must be a nonempty dictionary")
    current_precision = policy.initial_precision
    if policy.precision_after(0) != current_precision:
        raise ValueError("policy initial precision is inconsistent")
    required = getattr(policy, "required_precisions", (current_precision,))
    if any(name not in modes for name in required):
        raise ValueError("all scheduled precision modes must be bound before solve")
    for name, mode in modes.items():
        _validate_mode(mode, name, initial_state, torch)
    if not callable(getattr(checker, "evaluate", None)):
        raise TypeError("checker must implement evaluate")
    if (is_adaptive or ranking_monitor is not None) and not callable(getattr(checker, "reference_step", None)):
        raise TypeError("adaptive/ranking checker must implement reference_step")
    if ranking_monitor is not None:
        for method in ("reset", "observe", "extract", "compare_step"):
            if not callable(getattr(ranking_monitor, method, None)):
                raise TypeError(f"ranking monitor must implement {method}")
        ranking_monitor.reset()

    trace, switches, decisions = [], [], []
    adaptive_profile_ms = 0.0
    ranking_trace = []
    rank_check_ms = rank_confirm_ms = 0.0
    # Timing estimates belong to this one solve, never another graph, B, scale,
    # repetition or device. Error estimates are always freshly computed.
    timing_cache = {} if cached_probes else None
    checkpoint_reference = None
    columns = 1 if initial_state.ndim == 1 else initial_state.shape[1]
    threshold = (1.0 - config.alpha) * config.epsilon_l1

    with torch.no_grad():
        mode = modes[current_precision]
        state = initial_state.to(dtype=getattr(torch, mode.spec.state_dtype)).clone()
        state.mul_(config.scale)
        next_state = torch.empty_like(state)

        def finish(status, iterations, reason=""):
            ranking_output, output_ms = None, 0.0
            if ranking_monitor is not None and status in {"PASS", "MAX_ITER"}:
                ranking_output, output_ms = adaptive.measure_ms(
                    lambda: ranking_monitor.extract(state, scale=config.scale), state.device)
                if not ranking_output.get("valid", False):
                    status, reason = "INVALID_STATE", "ranking output has invalid scores or candidates"
            termination = ("RANK_RULE" if ranking_monitor is not None else "NUMERICAL_TARGET") if status == "PASS" else status
            return SolveResult(
                status=status, scores=state.double() / config.scale,
                iterations=iterations, trace=trace, switches=switches, reason=reason,
                decisions=decisions, adaptive_profile_ms=adaptive_profile_ms,
                termination_reason=termination, ranking_trace=ranking_trace,
                rank_check_ms=rank_check_ms, rank_confirm_ms=rank_confirm_ms,
                rank_output_ms=output_ms, ranking_output=ranking_output,
            )

        def observe(iterations):
            nonlocal checkpoint_reference, rank_check_ms, rank_confirm_ms
            # Checkpoint-only host decisions; no per-step .item() synchronization.
            finite_columns = torch.isfinite(state).all(dim=0).reshape(-1).cpu().tolist()
            checkpoint_reference = None
            if (cached_probes or ranking_monitor is not None) and callable(getattr(checker, "evaluate_with_reference", None)):
                observation, checkpoint_reference = checker.evaluate_with_reference(state, scale=config.scale)
            else:
                observation = checker.evaluate(state, scale=config.scale)
            residuals = tuple(float(x) for x in observation.rho_l1_by_column)
            if len(residuals) != columns:
                raise ValueError("checker must report one residual per query column")
            reported_max = float(observation.max_rho_l1)
            reported_finite = bool(observation.finite) and all(math.isfinite(x) for x in residuals)
            reported_finite = reported_finite and math.isfinite(reported_max)
            if any(math.isfinite(x) and x < 0 for x in residuals) or (
                reported_finite and not math.isclose(reported_max, max(residuals), rel_tol=1e-12, abs_tol=0.0)
            ):
                raise ValueError("checker residual summary is inconsistent")
            residuals = tuple(value if valid and math.isfinite(value) else math.inf
                              for value, valid in zip(residuals, finite_columns))
            max_rho = max(residuals)
            finite = reported_finite and all(finite_columns)
            trace.append(dict(
                iteration=iterations, precision=current_precision,
                rho_l1_by_column=list(residuals), max_rho_l1=max_rho,
                finite=finite, state_dtype=str(state.dtype).removeprefix("torch."),
            ))
            if event_sink is not None:
                event_sink("checkpoint", deepcopy(trace[-1]))
            if not finite:
                return "NONFINITE"
            if ranking_monitor is not None:
                observed = ranking_monitor.observe(state, iteration=iterations, scale=config.scale,
                                                   checker=checker, reference=checkpoint_reference)
                rank_check_ms += observed["rank_check_ms"]
                rank_confirm_ms += observed["rank_confirm_ms"]
                ranking_trace.append(dict(observed["checkpoint"], precision=current_precision))
                if event_sink is not None:
                    event_sink("rank_checkpoint", deepcopy(ranking_trace[-1]))
                if not observed["valid"]:
                    return "INVALID_STATE"
                return "PASS" if observed["ready"] else None
            return "PASS" if max_rho <= threshold else None

        def adapt(iterations):
            nonlocal state, next_state, mode, current_precision, adaptive_profile_ms, checkpoint_reference
            # This is an inclusive solve sub-timer, never an extra end-to-end cost.
            start = time.perf_counter()
            adaptive.synchronize(state.device)
            decision = adaptive.probe_checkpoint(
                state=state, current_precision=current_precision, modes=modes,
                checker=checker, policy=policy, dangling=dangling, config=config,
                iterations=iterations, rho_l1_by_column=trace[-1]["rho_l1_by_column"],
                reference=checkpoint_reference, timing_cache=timing_cache,
                full_search=not cached_probes or iterations % probe_interval == 0,
                ranking_monitor=ranking_monitor if rank_policy else None,
            )
            checkpoint_reference = None
            selected = decision["selected_precision"]
            switch_ms = 0.0
            if selected != current_precision:
                selected_mode = modes[selected]
                (state, next_state), switch_ms = adaptive.measure_ms(
                    lambda: adaptive.switch_buffers(state, selected_mode), state.device)
                switches.append(dict(after_iterations=iterations, **{
                    "from": current_precision, "to": selected, "switch_ms": switch_ms,
                }))
                current_precision, mode = selected, selected_mode
            adaptive.synchronize(state.device)
            decision["switch_ms"] = switch_ms
            decision["profile_ms"] = (time.perf_counter() - start) * 1000.0
            adaptive_profile_ms += decision["profile_ms"]
            decisions.append(decision)
            if event_sink is not None:
                event_sink("decision", deepcopy(decision))

        # Invalid numeric input is rejected even when convergence-at-zero is off.
        if not bool(torch.isfinite(state).all().item()):
            observe(0)
            return finish("NONFINITE", 0, "initial scaled state is nonfinite")
        if config.initial_check:
            status = observe(0)
            if status:
                return finish(status, 0, "nonfinite residual" if status == "NONFINITE" else "")
        if is_adaptive:
            adapt(0)

        for iterations in range(1, config.max_iter + 1):
            adaptive.iteration_step(state, next_state, mode, dangling,
                                    alpha=config.alpha, scale=config.scale)
            state, next_state = next_state, state

            if is_adaptive:
                if iterations % config.check_every == 0 or iterations == config.max_iter:
                    status = observe(iterations)
                    if status:
                        return finish(status, iterations, "state or original residual is nonfinite" if status == "NONFINITE" else "")
                    if iterations < config.max_iter:
                        adapt(iterations)
                continue
            next_precision = policy.precision_after(iterations)
            if next_precision not in modes:
                raise ValueError(f"policy selected an unbound mode: {next_precision}")
            switching = next_precision != current_precision
            if iterations % config.check_every == 0 or switching or iterations == config.max_iter:
                status = observe(iterations)
                if status:
                    return finish(status, iterations, "state or original residual is nonfinite" if status == "NONFINITE" else "")
            if switching and iterations < config.max_iter:
                switches.append(dict(after_iterations=iterations, **{"from": current_precision, "to": next_precision}))
                current_precision = next_precision
                mode = modes[current_precision]
                state = state.to(dtype=getattr(torch, mode.spec.state_dtype))
                next_state = torch.empty_like(state)

        return finish("MAX_ITER", config.max_iter,
                      "ranking rule did not trigger within the iteration budget" if ranking_monitor is not None
                      else "original residual exceeds the requested threshold")
