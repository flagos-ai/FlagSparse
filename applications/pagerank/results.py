"""Strict result serialization, coverage and quality-gated comparisons."""

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from pathlib import Path


def json_safe(value):
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def identity(value):
    return hashlib.sha256(json.dumps(json_safe(value), sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def append_jsonl(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    rows = [json_safe(row) for row in rows]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def create_output(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"output directory is not empty; choose a new run directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _probe_strategy(row):
    if not str(row.get("policy_kind", "")).startswith("adaptive_"):
        return None
    return row.get("adaptive_probe_strategy") or (row.get("policy") or {}).get("probe_strategy", "legacy")


def _policy_variant(row):
    """Human-readable identity; the full policy and its hash remain available."""
    kind = row.get("policy_kind")
    policy = row.get("policy") or {}
    if kind == "fixed_switch":
        schedule = [f'{policy.get("start_precision", row.get("precision"))}@0']
        schedule.extend(f'{s["precision"]}@{s["after_iterations"]}' for s in policy.get("switches", []))
        return "fixed_switch:" + "->".join(schedule)
    if str(kind).startswith("adaptive_"):
        return f"{kind}:{_probe_strategy(row)}"
    return kind


def _finite_values(rows, field, *, default=None):
    values = [r.get(field, default) for r in rows]
    return [v for v in values if type(v) in (int, float) and math.isfinite(v)]


def _median(rows, field, *, default=None):
    values = _finite_values(rows, field, default=default)
    return statistics.median(values) if values else None


def _failure_class(members, eligible):
    statuses = {r["status"] for r in members}
    if statuses & {"ERROR", "OOM"}:
        return "execution"
    if statuses & {"MAX_ITER", "QUALITY_FAIL", "NONFINITE"}:
        return "numerical"
    if "UNSUPPORTED" in statuses:
        return "unsupported"
    return "none" if eligible else "incomplete_or_inconsistent"


_RANKING_IDENTITIES = ("ranking_protocol_id", "candidate_mask_hash", "reference_id",
                       "ranking_stop_rule_id", "rank_timing_contract")


def _ranking_columns(row):
    columns = row.get("ranking_quality_by_column")
    batch = row.get("batch_size")
    if (type(batch) is not int or batch < 1 or not isinstance(columns, list)
            or len(columns) != batch or any(not isinstance(s, str) for s in columns)):
        return None
    return columns


def _ranking_row_good(row):
    columns = _ranking_columns(row)
    if (row.get("execution_status") != "OK" or row.get("ranking_quality") != "PASS"
            or row.get("status") in {"ERROR", "OOM", "NONFINITE", "UNSUPPORTED"}
            or columns is None or any(s != "PASS" for s in columns)):
        return False
    protocol = row.get("ranking_protocol")
    if not isinstance(protocol, dict):
        return False
    for field, threshold_name in (("recall_tie_at_k_by_column", "min_recall"),
                                  ("ndcg_ref_at_k_by_column", "min_ndcg")):
        threshold = protocol.get(threshold_name)
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 < threshold <= 1:
            return False
        values = row.get(field)
        if (not isinstance(values, list) or len(values) != row["batch_size"]
                or any(type(v) not in (int, float) or not math.isfinite(v) or not threshold <= v <= 1 for v in values)):
            return False
    return True


def _ranking_aggregate(run_id, case_id, members):
    """Ranking qualification never inherits the numerical PASS/MAX_ITER gate."""
    first = members[0]
    good = [r for r in members if _ranking_row_good(r)]
    times = [r["rank_query_wall_ms"] for r in good
             if type(r.get("rank_query_wall_ms")) in (float, int)
             and math.isfinite(r["rank_query_wall_ms"]) and r["rank_query_wall_ms"] > 0]
    repeats, expected = [r.get("repeat") for r in members], first.get("expected_repeats")
    invariants = ("comparison_key", "goal", "graph_id", "graph_hash", "query_hash", "alpha",
                  "backend", "device", "operator", "algorithm", "precision", "policy_kind", "policy",
                  "scale", "rank_update", "dangling_count", "skip_dangling", "fused_update",
                  "fixed_rounds", "product_calls_per_sample",
                  "batch_size", "max_iter", "check_every", "rank_runtime", "adaptive_probe_strategy", "code_identity", "ranking_protocol", *_RANKING_IDENTITIES)
    inconsistent = [name for name in invariants if any(r.get(name) != first.get(name) for r in members)]
    complete = (type(expected) is int and expected > 0 and len(good) == expected == len(members)
                and all(type(i) is int for i in repeats) and set(repeats) == set(range(expected))
                and all(r.get("expected_repeats") == expected and r.get("code_stable") is True for r in members)
                and all(isinstance(first.get(name), str) and first[name] for name in (
                    *_RANKING_IDENTITIES, "code_identity", "comparison_key", "graph_hash", "query_hash"))
                and len(times) == expected and not inconsistent)
    statuses = {str(r.get("status", "UNKNOWN")) for r in members}
    executions = {str(r.get("execution_status", "UNKNOWN")) for r in members}
    quality_statuses = {str(r.get("ranking_quality", "NOT_EVALUATED")) for r in members}
    if executions & {"ERROR", "OOM", "NONFINITE"} or statuses & {"ERROR", "OOM", "NONFINITE"}:
        failure = "execution"
    elif "UNSUPPORTED" in executions or "UNSUPPORTED" in statuses:
        failure = "unsupported"
    elif "FAIL" in quality_statuses:
        failure = "ranking"
    elif quality_statuses & {"NOT_APPLICABLE", "REFERENCE_AMBIGUOUS", "REFERENCE_INVALID", "NOT_EVALUATED"}:
        failure = "ranking_unassessed"
    else:
        failure = "none" if complete else "incomplete_or_inconsistent"
    # Coverage counts registered queries, not duplicated/corrupt observations.
    # Ambiguous repetitions are excluded from coverage while attempted/status
    # counts above retain every source record for diagnosis.
    registered = defaultdict(list)
    invalid_repeat_records = 0
    for record in members:
        index = record.get("repeat")
        if type(expected) is int and expected > 0 and type(index) is int and 0 <= index < expected:
            registered[index].append(record)
        else:
            invalid_repeat_records += 1
    coverage_rows = [group[0] for group in registered.values() if len(group) == 1]
    duplicate_repeat_records = sum(len(group) - 1 for group in registered.values())
    column_statuses = [s for r in coverage_rows for s in (_ranking_columns(r) or [])]
    returned = [s for r in coverage_rows if r.get("termination_reason") == "RANK_RULE"
                for s in (_ranking_columns(r) or [])]
    early = [s for r in coverage_rows if r.get("termination_reason") == "RANK_RULE"
             and r.get("stopped_before_budget") is True for s in (_ranking_columns(r) or [])]
    boundary_rule = [s for r in coverage_rows if r.get("termination_reason") == "RANK_RULE"
                     and type(r.get("max_iter")) is int and r.get("iterations") == r["max_iter"]
                     for s in (_ranking_columns(r) or [])]
    budget = [s for r in coverage_rows if r.get("termination_reason") == "MAX_ITER"
              for s in (_ranking_columns(r) or [])]
    expected_queries = expected * first["batch_size"] if type(expected) is int and type(first.get("batch_size")) is int else None
    def metric_values(field):
        return [v for r in members if isinstance(r.get(field), list) for v in r[field]
                if type(v) in (int, float) and math.isfinite(v)]
    recalls, ndcgs = metric_values("recall_tie_at_k_by_column"), metric_values("ndcg_ref_at_k_by_column")
    percentiles = statistics.quantiles(times, n=4, method="inclusive") if len(times) > 1 else None
    row = {k: first.get(k) for k in (
        "comparison_key", "graph_id", "graph_hash", "query_hash", "backend", "device", "operator", "algorithm",
        "precision", "policy_kind", "policy", "scale", "batch_size", "max_iter", "check_every", "rank_runtime", "evidence", "alpha", "epsilon_l1",
        "code_identity", "adaptive_available_candidates", "adaptive_unavailable_candidates", "ranking_protocol", *_RANKING_IDENTITIES)}
    row.update(goal="ranking", run_id=run_id, case_id=case_id, passed=len(good), attempted=len(members),
               expected=expected, eligible=bool(complete), inconsistent_fields=inconsistent,
               policy_variant=_policy_variant(first), policy_identity=identity(first.get("policy") or {"kind": first.get("policy_kind")}),
               adaptive_probe_strategy=_probe_strategy(first), failure_class=failure,
               status_counts={s: sum(str(r.get("status", "UNKNOWN")) == s for r in members) for s in sorted(statuses)},
               ranking_status_counts={s: sum(str(r.get("ranking_quality", "NOT_EVALUATED")) == s for r in members) for s in sorted(quality_statuses)},
               numerical_status_counts={s: sum(r.get("numerical_quality", "NOT_EVALUATED") == s for r in members)
                                        for s in sorted({r.get("numerical_quality", "NOT_EVALUATED") for r in members})},
               termination_counts={s: sum(r.get("termination_reason", "UNKNOWN") == s for r in members)
                                   for s in sorted({r.get("termination_reason", "UNKNOWN") for r in members})},
               comparison_time_field="rank_query_wall_ms",
               median_comparison_ms=statistics.median(times) if times else None,
               median_rank_query_ms=statistics.median(times) if times else None,
               iqr_rank_query_ms=percentiles[2] - percentiles[0] if percentiles else 0.0 if times else None,
               median_rank_solve_ms=_median(good, "rank_solve_wall_ms"),
               median_solve_ms=_median(good, "solve_wall_ms"),
               min_solve_ms=min(_finite_values(good, "solve_wall_ms"), default=None),
               max_solve_ms=max(_finite_values(good, "solve_wall_ms"), default=None),
               median_rank_check_ms=_median(good, "rank_check_ms"),
               median_rank_confirm_ms=_median(good, "rank_confirm_ms"),
               median_output_transfer_ms=_median(good, "output_transfer_ms"),
               median_iterations=_median(good, "iterations"),
               registered_query_count=expected_queries, observed_query_count=len(column_statuses),
               duplicate_repeat_records=duplicate_repeat_records, invalid_repeat_records=invalid_repeat_records,
               passed_query_count=column_statuses.count("PASS"),
               failed_query_count=column_statuses.count("FAIL"),
               unassessed_query_count=sum(s not in {"PASS", "FAIL"} for s in column_statuses),
               query_pass_rate=column_statuses.count("PASS") / expected_queries if expected_queries and len(column_statuses) <= expected_queries else None,
               missing_query_records=max(0, expected_queries - len(column_statuses)) if expected_queries is not None else None,
               rule_returned_query_count=len(returned), false_stop_query_count=returned.count("FAIL"),
               false_stop_rate=returned.count("FAIL") / len(returned) if returned else None,
               rule_unassessed_query_count=sum(s not in {"PASS", "FAIL"} for s in returned),
               early_returned_query_count=len(early), early_passed_query_count=early.count("PASS"),
               budget_boundary_rule_query_count=len(boundary_rule),
               budget_returned_query_count=len(budget), budget_passed_query_count=budget.count("PASS"),
               worst_recall_tie_at_k=min(recalls, default=None), worst_ndcg_ref_at_k=min(ndcgs, default=None),
               max_observed_l1_error=max(_finite_values(members, "l1_error_max"), default=None),
               max_observed_rho_l1=max(_finite_values(members, "max_rho_l1"), default=None),
               max_observed_mass_error=max(_finite_values(members, "mass_error_max"), default=None),
               speedup=None, comparison_reason="no eligible ranking baseline")
    for field in ('query_cpu_materialization_ms','query_device_materialization_ms','query_bind_ms'):
        row[f'median_{field}'] = _median(good,field)
    row['median_phase_timings'] = {k: statistics.median(v) for k in sorted({key for r in good for key in r.get('phase_timings',{})})
        if (v := [r['phase_timings'][k] for r in good if type(r.get('phase_timings',{}).get(k)) in (float,int) and math.isfinite(r['phase_timings'][k])])}
    if "rank_update" in first or "pilot_arm" in first:
        if "fixed_rounds" in first:
            # Diagnostic times include quality misses. Qualified ratios still use the
            # all-repeats gate and the budget-specific comparison key below.
            observed = [r for r in members if r.get("execution_status") == "OK"]
            for counter in ("skipped_state_writes", "rank_observations", "fp64_checker_calls", "topk_extractions"):
                row["observed_" + counter] = _median([r.get("runtime_counters") or {} for r in observed], counter)
            n = first["fixed_rounds"]
            propagation = _median([r["phase_timings"] for r in observed], "formal_iteration_ms")
            row.update(fixed_rounds=n, observed_query_ms=_median(observed, "rank_query_wall_ms"),
                       observed_iterations=_median(observed, "iterations"),
                       observed_prepare_ms=_median(observed, "query_prepare_ms"),
                       observed_check_ms=_median(observed, "rank_check_ms"),
                       observed_confirm_ms=_median(observed, "rank_confirm_ms"),
                       observed_output_ms=_median(observed, "rank_output_ms"),
                       observed_product_ms=_median(observed, "product_ms"),
                       observed_propagation_ms=propagation,
                       observed_step_ms=propagation / n if n and propagation else None)
        if "pilot_arm" in first:
            row["pilot_arm"] = first["pilot_arm"]
            row["policy_variant"] = "pilot/" + first["pilot_arm"]
        else:
            for key in ("rank_update", "dangling_count", "skip_dangling", "fused_update"):
                row[key] = first.get(key)
            row["policy_variant"] = "fixed/" + first["rank_update"]
        if "fixed_rounds" in first:
            row["policy_variant"] += f"/{first['fixed_rounds'] or 'online'}"
    row['median_runtime_counters'] = {k: statistics.median(v) for k in sorted({key for r in good for key in r.get('runtime_counters',{})})
        if (v := [r['runtime_counters'][k] for r in good if type(r.get('runtime_counters',{}).get(k)) in (float,int)])}
    for field in ("adaptive_profile_ms", "adaptive_decision_count", "adaptive_full_search_count", "adaptive_guard_only_count",
                  "adaptive_guard_escalation_count", "adaptive_probe_step_count", "adaptive_timed_probe_step_count",
                  "adaptive_reference_reuse_count"):
        row[f"median_{field}"] = _median(good, field)
    return row


def _same_quality(left, right):
    goal = left.get("goal", "numerical")
    if goal != right.get("goal", "numerical") or left.get("alpha") != right.get("alpha"):
        return False
    if goal == "ranking":
        return all(left.get(k) and left.get(k) == right.get(k) for k in _RANKING_IDENTITIES) and all(
            left.get(k) == right.get(k) for k in ("graph_hash", "query_hash", "backend", "device", "batch_size", "max_iter", "check_every", "code_identity", "ranking_protocol"))
    return left.get("epsilon_l1") == right.get("epsilon_l1")


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("kind") == "solve":
            groups[(row["run_id"], row["case_id"])].append(row)
    summaries = []
    for (run_id, case_id), members in groups.items():
        first = members[0]
        if first.get("goal") == "ranking":
            summaries.append(_ranking_aggregate(run_id, case_id, members))
            continue
        good = [r for r in members if r["status"] == "PASS"]
        times = [r["solve_wall_ms"] for r in good if type(r.get("solve_wall_ms")) in (float, int)
                 and math.isfinite(r["solve_wall_ms"]) and r["solve_wall_ms"] > 0]
        repeats = [r.get("repeat") for r in members]
        expected = first.get("expected_repeats")
        # Case IDs normally encode these fields, but imported/corrupt records
        # must not silently combine different targets or policy variants.
        invariant_fields = (
            "comparison_key", "graph_id", "graph_hash", "query_hash", "alpha", "epsilon_l1",
            "backend", "device", "operator", "algorithm", "precision", "policy_kind", "policy",
            "scale", "batch_size", "adaptive_probe_strategy", "code_identity", "goal",
        )
        inconsistent = [name for name in invariant_fields
                        if any(r.get(name) != first.get(name) for r in members)]
        complete = (type(expected) is int and expected > 0 and len(good) == expected == len(members)
                    and all(type(i) is int for i in repeats) and set(repeats) == set(range(expected))
                    and all(r.get("expected_repeats") == expected for r in members)
                    and all(r.get("code_stable", True) for r in members)
                    and len(times) == expected and bool(first.get("comparison_key")) and not inconsistent)
        epsilon, alpha = first.get("epsilon_l1"), first.get("alpha")
        threshold = ((1 - alpha) * epsilon if type(epsilon) in (float, int)
                     and type(alpha) in (float, int) and math.isfinite(epsilon)
                     and math.isfinite(alpha) and epsilon > 0 and 0 <= alpha < 1 else None)
        profile_fractions = [r["adaptive_profile_ms"] / r["solve_wall_ms"] for r in good
                             if len(_finite_values([r], "adaptive_profile_ms"))
                             and len(_finite_values([r], "solve_wall_ms")) and r["solve_wall_ms"] > 0]
        summaries.append({k: first.get(k) for k in (
            "comparison_key", "graph_id", "query_hash", "backend", "device", "operator",
            "algorithm", "precision", "policy_kind", "policy", "scale", "batch_size", "evidence",
            "epsilon_l1", "alpha", "adaptive_available_candidates", "adaptive_unavailable_candidates")}
            | {"goal": "numerical", "run_id": run_id, "case_id": case_id, "passed": len(good),
               "attempted": len(members), "expected": expected, "eligible": complete,
               "residual_threshold": threshold,
               "policy_variant": _policy_variant(first),
               "policy_identity": identity(first.get("policy") or {"kind": first.get("policy_kind")}),
               "adaptive_probe_strategy": _probe_strategy(first),
               "inconsistent_fields": inconsistent,
               "failure_class": _failure_class(members, complete),
               "status_counts": {s: sum(r["status"] == s for r in members) for s in sorted({r["status"] for r in members})},
               "median_solve_ms": statistics.median(times) if times else None,
               "comparison_time_field": "solve_wall_ms",
               "median_comparison_ms": statistics.median(times) if times else None,
               "min_solve_ms": min(times) if times else None,
               "max_solve_ms": max(times) if times else None,
               "median_iterations": statistics.median([r["iterations"] for r in good]) if good else None,
               "median_adaptive_profile_ms": _median(good, "adaptive_profile_ms", default=0.0),
               "median_adaptive_profile_fraction": statistics.median(profile_fractions) if profile_fractions else None,
               "median_adaptive_decisions": _median(good, "adaptive_decision_count", default=0),
               "median_adaptive_full_search_count": _median(good, "adaptive_full_search_count"),
               "median_adaptive_guard_only_count": _median(good, "adaptive_guard_only_count"),
               "median_adaptive_guard_escalation_count": _median(good, "adaptive_guard_escalation_count"),
               "median_adaptive_probe_step_count": _median(good, "adaptive_probe_step_count"),
               "median_adaptive_timed_probe_step_count": _median(good, "adaptive_timed_probe_step_count"),
               "median_adaptive_reference_reuse_count": _median(good, "adaptive_reference_reuse_count"),
               "max_l1_error": max(_finite_values(good, "l1_error_max"), default=None),
               "max_observed_l1_error": max(_finite_values(members, "l1_error_max"), default=None),
               "max_observed_rho_l1": max(_finite_values(members, "max_rho_l1"), default=None),
               "max_observed_mass_error": max(_finite_values(members, "mass_error_max"), default=None),
               "speedup": None, "comparison_reason": "no eligible baseline"})
    return summaries


def _ablation_ratios(row, summaries):
    """All ratios are control/candidate, with exactly the same registered workload."""
    pool = [b for b in summaries if b["eligible"] and b.get("rank_update")
            and b["comparison_key"] == row["comparison_key"] and b["run_id"] == row["run_id"]
            and b["operator"] == row["operator"] and _same_quality(row, b)]
    def ratio(precision, update, scale, *, fastest=False):
        matches = [b for b in pool if b["rank_update"] == update and b["precision"] == precision
                   and b["scale"] == scale and (fastest or b["algorithm"] == row["algorithm"])]
        if matches and (fastest or len(matches) == 1):
            return min(b["median_rank_query_ms"] for b in matches) / row["median_rank_query_ms"]
        return None
    variant = row["rank_update"]
    row["vs_fp64"] = ratio("fp64", variant, 1)
    row["vs_fastest_fp32"] = ratio("fp32", variant, 1, fastest=True)
    all_fp32 = [b for b in pool if b["precision"] == "fp32"]
    if all_fp32:
        best = min(all_fp32, key=lambda b: b["median_rank_query_ms"])
        row["vs_best_fp32_overall"] = best["median_rank_query_ms"] / row["median_rank_query_ms"]
        row["best_fp32_case"] = best["case_id"]
    row["vs_original_update"] = ratio(row["precision"], "original", row["scale"])
    row["vs_unscaled"] = ratio(row["precision"], variant, 1)
    row["vs_original_fp32"] = ratio("fp32", "original", 1)
    row["vs_same_scale_fp32"] = ratio("fp32", variant, row["scale"])


def pair_summaries(summaries, baseline_precision="fp32", baseline_mode=None, baseline_alg=None,
                   baseline_policy="fixed", *, baseline_probe_strategy=None):
    if baseline_policy not in {"fixed", "fixed_switch", "adaptive_error", "adaptive_cost", "adaptive_rank_cost"}:
        raise ValueError("unknown baseline policy")
    if baseline_probe_strategy not in {None, "legacy", "cached"}:
        raise ValueError("unknown baseline probe strategy")
    if baseline_probe_strategy is not None and not baseline_policy.startswith("adaptive_"):
        raise ValueError("baseline probe strategy requires an adaptive baseline policy")
    for row in summaries:
        row["speedup"] = None
        if row.get("rank_update") and row["eligible"]:
            _ablation_ratios(row, summaries)
        row.pop("baseline_case", None)
        row.pop("baseline_policy", None)
        row.pop("baseline_probe_strategy", None)
        row.pop("baseline_policy_variant", None)
        if not row["eligible"]:
            row["comparison_reason"] = "not all registered repetitions passed"
            continue
        matches = [b for b in summaries if b["eligible"] and b["comparison_key"] == row["comparison_key"]
                   and _same_quality(row, b)
                   and b.get("rank_update") == row.get("rank_update")
                   and (not row.get("rank_update") or b["scale"] == 1)
                   and b["precision"] == baseline_precision and b["policy_kind"] == baseline_policy
                   and (baseline_probe_strategy is None or _probe_strategy(b) == baseline_probe_strategy)
                   and b["operator"] == (baseline_mode or row["operator"])
                   and (b["algorithm"] == baseline_alg if baseline_alg else
                        (b["algorithm"] == row["algorithm"] if not baseline_mode else True))]
        # Prefer a baseline in the same run; cross-run comparisons must be unambiguous.
        same_run = [b for b in matches if b["run_id"] == row["run_id"]]
        matches = same_run or matches
        if len(matches) != 1:
            row["comparison_reason"] = "ambiguous baseline" if matches else "no eligible baseline"
            continue
        baseline = matches[0]
        row["speedup"] = baseline.get("median_comparison_ms", baseline["median_solve_ms"]) / row.get("median_comparison_ms", row["median_solve_ms"])
        row["baseline_case"] = baseline["case_id"]
        row["baseline_policy"] = baseline_policy
        row["baseline_probe_strategy"] = _probe_strategy(baseline)
        row["baseline_policy_variant"] = baseline.get("policy_variant")
        row["comparison_reason"] = "same problem/quality/checker/environment; all repetitions passed"
        if row["backend"] != "flagsparse":
            row["comparison_reason"] += "; CPU diagnostic only"
    return summaries


def summarize(input_dir, output_dir, *, baseline_precision="fp32", baseline_mode=None,
              baseline_alg=None, baseline_policy="fixed", plots=False, baseline_probe_strategy=None):
    paths = sorted(Path(input_dir).rglob("application.jsonl"))
    if not paths:
        raise ValueError("no application.jsonl found")
    rows = [json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summaries = pair_summaries(aggregate(rows), baseline_precision, baseline_mode, baseline_alg, baseline_policy,
                               baseline_probe_strategy=baseline_probe_strategy)
    if not summaries:
        raise ValueError("no solve records (operator smoke is not application performance)")
    out = create_output(output_dir)
    write_csv(out / "summary.csv", summaries)
    write_json(out / "summary.json", {"source_files": [str(p.resolve()) for p in paths], "cases": summaries})
    text = ["# PageRank results", "", "Numerical rows compare solve_wall_ms; ranking rows compare rank_query_wall_ms. CPU runs are diagnostics only.",
            "Failed or incomplete repetitions never receive a speedup.", "",
            "Each quality target is compared separately. Ranking eligibility is independent of numerical convergence; budget returns are not early-stop successes.",
            "Ranking quality is required for every query and repetition; unassessed and failed queries remain in coverage counts.", "",
            f"Baseline: precision={baseline_precision}, policy={baseline_policy}, probe_strategy={baseline_probe_strategy or 'unspecified'}.", "",
            "Adaptive rows use FP64 as the initial precision; policy and decision traces describe the actual precision schedule.", "",
            "| Graph | Goal | Epsilon L1 | Operator | Algorithm | Policy variant | Initial/fixed precision | Scale | B | Passed/attempted | Failure class | Compared time | Median ms | Speedup | Worst recall | Worst NDCG | Query coverage |",
            "|---|---|---:|---|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|"]
    for r in summaries:
        ms = f'{r["median_comparison_ms"]:.6g}' if r["median_comparison_ms"] is not None else "N/A"
        sp = f'{r["speedup"]:.4g}' if r["speedup"] is not None else "N/A"
        coverage = f'{r["passed_query_count"]}/{r["registered_query_count"]}' if r.get("goal") == "ranking" else "N/A"
        text.append(f'| {r["graph_id"]} | {r["goal"]} | {r["epsilon_l1"]} | {r["operator"]} | {r["algorithm"]} | {r["policy_variant"]} | {r["precision"]} | {r["scale"]} | {r["batch_size"]} | {r["passed"]}/{r["attempted"]} | {r["failure_class"]} | {r["comparison_time_field"]} | {ms} | {sp} | {r.get("worst_recall_tie_at_k", "N/A")} | {r.get("worst_ndcg_ref_at_k", "N/A")} | {coverage} |')
    (out / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    if plots:
        _plot(paths, summaries, out)
    return summaries


def _plot(paths, summaries, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    valid = [r for r in summaries if r["eligible"]]
    if valid:
        fig, ax = plt.subplots(figsize=(max(7, min(18, len(valid) * 0.6)), 5))
        ax.bar(range(len(valid)), [r["median_comparison_ms"] for r in valid])
        ax.set_xticks(range(len(valid)), [f'{r["graph_id"]}\n{r["operator"]}/{r["policy_variant"]}/{r["precision"]}\nB={r["batch_size"]}, {r["goal"]}; {r["comparison_time_field"]}' for r in valid], rotation=60, ha="right")
        ax.set_ylabel("Declared application time (ms), median")
        fig.tight_layout()
        fig.savefig(out / "solve_times.png", dpi=180)
        fig.savefig(out / "solve_times.svg")
        plt.close(fig)
    traces = defaultdict(list)
    trace_labels = {}
    case_labels = {(r["run_id"], r["case_id"]):
                   f'{r["graph_id"]}/{r["operator"]}/{r["policy_variant"]}/{r["precision"]}; '
                   f'B={r["batch_size"]}, s={r["scale"]}, eps={r["epsilon_l1"]}'
                   for r in summaries}
    for path in paths:
        trace_path = path.parent / "checkpoints.jsonl"
        if trace_path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    label = case_labels.get((row.get("run_id"), row.get("case_id")))
                    if label:
                        trace_labels[(str(path), row["case_id"])] = label
            for line in trace_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row.get("repeat") == 0 and row.get("max_rho_l1") is not None:
                    traces[(str(path), row["case_id"])].append(row)
    if traces:
        fig, ax = plt.subplots(figsize=(9, 5))
        for key, points in traces.items():
            points.sort(key=lambda p: p["iteration"])
            ax.semilogy([p["iteration"] for p in points], [max(p["max_rho_l1"], 1e-18) for p in points],
                        label=trace_labels.get(key, key[1][:12]))
        ax.set(xlabel="Completed iterations", ylabel="Original-problem L1 residual")
        if len(traces) <= 12:
            ax.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(out / "residuals.png", dpi=180)
        fig.savefig(out / "residuals.svg")
        plt.close(fig)
