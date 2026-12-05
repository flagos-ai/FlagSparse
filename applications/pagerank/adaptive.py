"""Full-step probes and selection, with no sparse-provider dependencies.

All timers here are synchronized wall timers. They are paid inside solve(), not
standalone kernel benchmarks. A probe never advances the accepted iterate.
"""

import math
import statistics
import time


def synchronize(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_ms(action, device):
    """Include one complete action; exclude earlier queued device work."""
    synchronize(device)
    start = time.perf_counter()
    value = action()
    synchronize(device)
    return value, (time.perf_counter() - start) * 1000.0


def switch_buffers(state, mode):
    """The real switch and its probe estimate use exactly these operations."""
    import torch

    converted = state.to(dtype=getattr(torch, mode.spec.state_dtype))
    return converted, torch.empty_like(converted)


def iteration_step(state, next_state, mode, dangling, *, alpha, scale):
    """Write one complete scaled PageRank step; never mutate state.

    state already has mode.spec.state_dtype. Persistent-state conversion belongs
    to a switch, whereas the RHS conversion and every update belong to each step.
    """
    import torch

    mode.rhs.copy_(state)
    result = mode.product.apply(mode.rhs, out=mode.out)
    if result is not mode.out:
        raise RuntimeError("SparseProduct.apply must return the supplied out tensor")
    reduction_dtype = torch.float64 if mode.spec.reduction_policy == "fp64_scalar" else state.dtype
    mass = state[dangling].sum(dim=0, dtype=reduction_dtype)
    bias = (alpha * mass + scale * (1.0 - alpha)).to(state.dtype)
    next_state.copy_(result)
    next_state.mul_(alpha)
    next_state.add_(mode.personalization * bias)
    return next_state


def select_candidate(policy, reports, current_precision):
    """Select only feasible candidates; FP64 fallback is explicitly unqualified."""
    feasible = [report for report in reports if report["feasible"]]
    if not feasible:
        return "fp64", True, "no_feasible_candidate_fp64_fallback"
    if policy.kind == "adaptive_error":
        return feasible[0]["precision"], False, "first_feasible"
    best = min(feasible, key=lambda report: report["cost_ms_per_iteration"])
    current = next((report for report in feasible if report["precision"] == current_precision), None)
    if current is not None and current["cost_ms_per_iteration"] <= best["cost_ms_per_iteration"]:
        return current_precision, False, "current_feasible_no_positive_gain"
    return best["precision"], False, "minimum_amortized_cost"


def probe_checkpoint(*, state, current_precision, modes, checker, policy, dangling,
                     config, iterations, rho_l1_by_column):
    """Probe all modes on the same accepted state in original probability units.

    C measures only state conversion and next-state allocation. T starts with
    that already converted state, and includes RHS packing/casting, product,
    dangling reduction and vector update. Every repeated step starts from the
    same state; errors use the per-column maximum across repeats, times medians.
    """
    import torch

    remaining = config.max_iter - iterations
    if remaining <= 0:
        raise ValueError("adaptive probing requires at least one remaining iteration")
    horizon = min(policy.horizon or config.check_every, remaining)
    try:
        reference = checker.reference_step(state, scale=config.scale)
    except Exception as exc:
        if hasattr(exc, "add_note"):
            exc.add_note(f"adaptive reference_step at checkpoint={iterations}")
        raise
    if (not torch.is_tensor(reference) or reference.dtype != torch.float64
            or reference.shape != state.shape or reference.device != state.device):
        raise ValueError("reference_step must return a same-shape/device FP64 tensor in probability units")
    forbidden = {state.untyped_storage().data_ptr()}
    for mode in modes.values():
        forbidden.update(tensor.untyped_storage().data_ptr()
                         for tensor in (mode.rhs, mode.out, mode.personalization))
    if reference.untyped_storage().data_ptr() in forbidden:
        raise RuntimeError("reference_step must return independent storage, not a solver or mode buffer")
    rho = tuple(float(value) for value in rho_l1_by_column)
    columns = 1 if state.ndim == 1 else state.shape[1]
    if len(rho) != columns or any(not math.isfinite(value) or value < 0 for value in rho):
        raise ValueError("adaptive probes require finite, nonnegative residuals for every column")
    budgets = tuple(policy.theta * value for value in rho)
    reference_finite = torch.isfinite(reference).all(dim=0)
    reports = []
    for name in policy.candidates:
        mode = modes[name]
        errors, step_times, switch_times = [], [], []
        for repeat in range(policy.probe_repeats):
            try:
                if name == current_precision:
                    trial_state, trial_next = state, torch.empty_like(state)
                    switch_ms = 0.0
                else:
                    (trial_state, trial_next), switch_ms = measure_ms(
                        lambda: switch_buffers(state, mode), state.device)
                _, step_ms = measure_ms(
                    lambda: iteration_step(trial_state, trial_next, mode, dangling,
                                           alpha=config.alpha, scale=config.scale), state.device)
            except Exception as exc:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"adaptive candidate={name}, checkpoint={iterations}, probe_repeat={repeat}")
                raise
            eta = (trial_next.double() / config.scale - reference).abs().sum(dim=0)
            finite = (torch.isfinite(trial_state).all(dim=0) & torch.isfinite(trial_next).all(dim=0)
                      & reference_finite & torch.isfinite(eta))
            eta = torch.where(finite, eta, torch.full_like(eta, math.inf))
            errors.append(tuple(float(value) for value in eta.reshape(-1).cpu().tolist()))
            step_times.append(step_ms)
            switch_times.append(switch_ms)
        eta = [max(values[column] for values in errors) for column in range(columns)]
        finite = all(math.isfinite(value) for value in eta)
        feasible_columns = [math.isfinite(value) and value <= budget for value, budget in zip(eta, budgets)]
        step_ms, switch_ms = statistics.median(step_times), statistics.median(switch_times)
        reports.append(dict(
            precision=name, eta_l1_by_column=eta, max_eta_l1=max(eta), finite=finite,
            feasible_by_column=feasible_columns, feasible=all(feasible_columns),
            reject_reason=None if all(feasible_columns) else "nonfinite" if not finite else "error_budget",
            step_ms=step_ms, switch_estimate_ms=switch_ms,
            cost_ms_per_iteration=step_ms + switch_ms / horizon,
            step_samples_ms=step_times, switch_samples_ms=switch_times,
            eta_samples_l1_by_column=[list(values) for values in errors],
        ))
        # No trial iterate is carried into the accepted trajectory or next mode.
        del trial_state, trial_next
    selected, fallback, reason = select_candidate(policy, reports, current_precision)
    selected_report = next(report for report in reports if report["precision"] == selected)
    current_report = next(report for report in reports if report["precision"] == current_precision)
    gain = (current_report["cost_ms_per_iteration"] - selected_report["cost_ms_per_iteration"]
            if current_report["feasible"] else None)
    return dict(
        iteration=iterations, policy=policy.kind, from_precision=current_precision,
        selected_precision=selected, selected_feasible=selected_report["feasible"],
        fallback=fallback, selection_reason=reason, theta=policy.theta,
        rho_l1_by_column=list(rho), error_budget_l1_by_column=list(budgets),
        horizon=horizon, remaining_iterations=remaining, candidates=reports,
        estimated_gain_ms_per_iteration=gain,
    )
