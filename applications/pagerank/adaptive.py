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
    if current is not None and policy.min_gain > 0:
        gain = current["cost_ms_per_iteration"] - best["cost_ms_per_iteration"]
        if gain < policy.min_gain * current["cost_ms_per_iteration"]:
            return current_precision, False, "current_feasible_below_min_gain"
    return best["precision"], False, "minimum_amortized_cost"


def probe_checkpoint(*, state, current_precision, modes, checker, policy, dangling,
                     config, iterations, rho_l1_by_column, reference=None,
                     timing_cache=None, full_search=True, ranking_monitor=None,
                     search_control=None, search_horizon=10):
    """Probe fresh errors on one accepted state; optionally reuse timing only.

    Legacy probes every candidate ``probe_repeats`` times. Cached mode refreshes
    timing estimates on expiry, but always executes at least one fresh step per
    examined candidate. Between full searches it checks the current precision;
    a failed guard immediately expands to every candidate on this same state.
    ``reference`` must be the independent FP64 map from this checkpoint's check.
    The solver owns the timing cache and resets it at the start of every solve.
    """
    import torch

    rank_policy = policy.kind == "adaptive_rank_cost"
    if rank_policy and not callable(getattr(ranking_monitor, "compare_step", None)):
        raise TypeError("adaptive_rank_cost requires a ranking monitor's same-state comparison")
    remaining = config.max_iter - iterations
    if remaining <= 0:
        raise ValueError("adaptive probing requires at least one remaining iteration")
    if current_precision not in policy.candidates:
        raise ValueError("current precision must be an adaptive candidate")
    cached = policy.probe_strategy == "cached"
    cache = timing_cache if timing_cache is not None else {}
    horizon = min(policy.horizon or config.check_every, remaining)
    reference_reused = reference is not None
    if reference is None:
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

    def refresh(key):
        entry = cache.get(key)
        return (not cached or entry is None or iterations < entry["iteration"]
                or iterations - entry["iteration"] >= policy.timing_refresh_interval)

    def probe(name):
        probe_started = time.perf_counter()
        mode = modes[name]
        step_key, switch_key = ("step", name), ("switch", current_precision, name)
        refresh_step = refresh(step_key)
        refresh_switch = name != current_precision and refresh(switch_key)
        repeats = policy.probe_repeats if refresh_step or refresh_switch else 1
        errors, step_times, switch_times = [], [], []
        rank_reports, rank_times = [], []
        for repeat in range(repeats):
            try:
                if name == current_precision:
                    trial_state, trial_next = state, torch.empty_like(state)
                    # Retaining a mode incurs no precision-switch cost.
                    if not cached:
                        switch_times.append(0.0)
                elif refresh_switch:
                    (trial_state, trial_next), switch_ms = measure_ms(
                        lambda: switch_buffers(state, mode), state.device)
                    switch_times.append(switch_ms)
                else:
                    trial_state, trial_next = switch_buffers(state, mode)
                action = lambda: iteration_step(trial_state, trial_next, mode, dangling,
                                                alpha=config.alpha, scale=config.scale)
                if refresh_step:
                    _, step_ms = measure_ms(action, state.device)
                    step_times.append(step_ms)
                else:
                    action()
            except Exception as exc:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"adaptive candidate={name}, checkpoint={iterations}, probe_repeat={repeat}")
                raise
            eta = (trial_next.double() / config.scale - reference).abs().sum(dim=0)
            finite = (torch.isfinite(trial_state).all(dim=0) & torch.isfinite(trial_next).all(dim=0)
                      & reference_finite & torch.isfinite(eta))
            eta = torch.where(finite, eta, torch.full_like(eta, math.inf))
            errors.append(tuple(float(value) for value in eta.reshape(-1).cpu().tolist()))
            if rank_policy:
                report, rank_ms = measure_ms(
                    lambda: ranking_monitor.compare_step(trial_next, reference, scale=config.scale), state.device)
                flags = report.get("feasible_by_column")
                if (not isinstance(flags, (list, tuple)) or len(flags) != columns
                        or any(type(flag) is not bool for flag in flags)
                        or report.get("feasible") != all(flags)):
                    raise ValueError("ranking candidate feasibility must consistently cover every column")
                rank_reports.append(report)
                rank_times.append(rank_ms)
        eta = [max(values[column] for values in errors) for column in range(columns)]
        finite = all(math.isfinite(value) for value in eta)
        if rank_policy:
            feasible_columns = [math.isfinite(eta[column]) and all(r["feasible_by_column"][column] for r in rank_reports)
                                for column in range(columns)]
        else:
            feasible_columns = [math.isfinite(value) and value <= budget for value, budget in zip(eta, budgets)]
        if refresh_step:
            step_entry = dict(ms=statistics.median(step_times), iteration=iterations)
            if cached:
                cache[step_key] = step_entry
        else:
            step_entry = cache[step_key]
        if name == current_precision:
            switch_entry = dict(ms=0.0, iteration=iterations)
        elif refresh_switch:
            switch_entry = dict(ms=statistics.median(switch_times), iteration=iterations)
            if cached:
                cache[switch_key] = switch_entry
        else:
            switch_entry = cache[switch_key]
        step_ms, switch_ms = step_entry["ms"], switch_entry["ms"]
        report = dict(
            precision=name, eta_l1_by_column=eta, max_eta_l1=max(eta), finite=finite,
            feasible_by_column=feasible_columns, feasible=all(feasible_columns),
            reject_reason=None if all(feasible_columns) else "nonfinite" if not finite else
                          "ranking_step_quality" if rank_policy else "error_budget",
            step_ms=step_ms, switch_estimate_ms=switch_ms,
            cost_ms_per_iteration=step_ms + switch_ms / horizon,
            step_samples_ms=step_times, switch_samples_ms=switch_times,
            eta_samples_l1_by_column=[list(values) for values in errors],
            probe_step_count=repeats, timed_probe_step_count=len(step_times),
            step_timing_source="measured" if refresh_step else "cached",
            switch_timing_source="current_no_switch" if name == current_precision else
                                 "measured" if refresh_switch else "cached",
            step_timing_iteration=step_entry["iteration"],
            switch_timing_iteration=switch_entry["iteration"],
        )
        if rank_policy:
            def minimum_by_column(key):
                values = [r.get(key) for r in rank_reports]
                if any(not isinstance(v, (list, tuple)) or len(v) != columns for v in values):
                    raise ValueError(f"ranking candidate {key} must cover every column")
                return [min(v[column] for v in values) if all(v[column] is not None for v in values) else None
                        for column in range(columns)]

            report.update(
                rank_recall_tie_at_k_by_column=minimum_by_column("recall_tie_at_k_by_column"),
                rank_ndcg_step_at_k_by_column=minimum_by_column("ndcg_ref_at_k_by_column"),
                rank_probe_ms=sum(rank_times), rank_probe_samples_ms=rank_times,
                feasibility_rule="same_state_rank_step",
            )
        if search_control is not None:
            synchronize(state.device)
            report['probe_wall_ms'] = (time.perf_counter()-probe_started)*1000
            report['guard_ms_per_check'] = sum(rank_times)/repeats
            report['cost_ms_per_iteration'] += report['guard_ms_per_check']/config.check_every
        return report

    search_started = time.perf_counter()
    requested_full = full_search
    predicted_gain = predicted_cost = None
    search_deferred = False
    if (search_control is not None and cached and full_search and search_control.get('step_estimates')
            and iterations-search_control.get('last_full_iteration',0) < policy.timing_refresh_interval):
        estimates = search_control['step_estimates']
        if current_precision in estimates:
            horizon_budget = min(search_horizon,remaining)
            predicted_gain = horizon_budget * max(0.0, estimates[current_precision]-min(estimates.values()))
            predicted_cost = search_control.get('full_search_ms',0.0) + search_control.get('switch_ms',0.0)
            # Before searching, include its predicted cost. After paying for it,
            # selection below does not charge the sunk search cost again.
            search_deferred = predicted_gain <= predicted_cost * (1+policy.min_gain)
            if search_deferred:
                full_search = False

    scope = "full"
    by_name = {}
    if cached and not full_search:
        by_name[current_precision] = probe(current_precision)
        if by_name[current_precision]["feasible"]:
            scope = "current_only"
        else:
            scope = "guard_escalated"
    if scope != "current_only":
        for name in policy.candidates:
            if name not in by_name:
                by_name[name] = probe(name)
    # Preserve the declared precision order for the error-first policy even
    # when the current guard was probed first before emergency expansion.
    reports = [by_name[name] for name in policy.candidates if name in by_name]
    if search_control is not None:
        if search_deferred and scope=='current_only':
            search_control['deferred'] = search_control.get('deferred',0)+1
        search_control.setdefault('step_estimates',{}).update({r['precision']:r['step_ms']+r.get('guard_ms_per_check',0)/config.check_every for r in reports})
        search_control['switch_ms'] = max((r['switch_estimate_ms'] for r in reports),default=0.0)
        if scope!='current_only':
            synchronize(state.device)
            search_control['full_search_ms'] = max(0.0,(time.perf_counter()-search_started)*1000-by_name[current_precision].get('probe_wall_ms',0))
            search_control['last_full_iteration'] = iterations
    selected, fallback, reason = select_candidate(policy, reports, current_precision)
    if scope == "current_only":
        reason = "current_feasible_between_full_searches"
    selected_report = by_name[selected]
    current_report = by_name[current_precision]
    gain = (current_report["cost_ms_per_iteration"] - selected_report["cost_ms_per_iteration"]
            if current_report["feasible"] else None)
    return dict(
        iteration=iterations, policy=policy.kind, from_precision=current_precision,
        selected_precision=selected, selected_feasible=selected_report["feasible"],
        fallback=fallback, selection_reason=reason, theta=policy.theta,
        rho_l1_by_column=list(rho), error_budget_l1_by_column=None if rank_policy else list(budgets),
        feasibility_rule="same_state_rank_step" if rank_policy else "residual_l1_budget",
        horizon=horizon, remaining_iterations=remaining, candidates=reports,
        estimated_gain_ms_per_iteration=gain, min_gain=policy.min_gain,
        probe_strategy=policy.probe_strategy, probe_scope=scope,
        reference_reused=reference_reused,
        search_budget_enabled=search_control is not None, search_requested=requested_full,
        search_deferred=search_deferred, predicted_search_gain_ms=predicted_gain,
        predicted_search_cost_ms=predicted_cost,
        probe_step_count=sum(report["probe_step_count"] for report in reports),
        timed_probe_step_count=sum(report["timed_probe_step_count"] for report in reports),
        rank_probe_ms=sum(report.get("rank_probe_ms", 0.0) for report in reports),
    )
