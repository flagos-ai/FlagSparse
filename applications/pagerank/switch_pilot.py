"""Fixed and switched precision arms, and matched DCU query comparisons."""
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median
import json
import math
import sys

from .update_variants import parse_rounds


def pilot_arms(value, check_every, max_iter, fixed_rounds):
    fixed = {"fp32": ("fp32", dict(kind="fixed")),
             "mixed": ("fp16_fp32", dict(kind="fixed")),
             "fp16": ("fp16_fp16", dict(kind="fixed"))}
    if value == "fixed":
        return fixed
    bounds = parse_rounds(value)
    if (len(bounds) != 2 or not fixed_rounds or check_every < 1 or not bounds[0] < bounds[1] < max_iter
            or any(b % check_every for b in bounds)
            or min(parse_rounds(fixed_rounds)) <= bounds[1]):
        raise ValueError("--switch-pilot needs two increasing check boundaries below all budgets")
    a, b = bounds

    def schedule(*changes):
        return ("fp16_fp16", dict(kind="fixed_switch", start_precision="fp16_fp16",
                                  switches=[dict(after_iterations=i, precision=p) for i, p in changes]))

    return {**fixed,
            "direct": schedule((a, "fp32")),
            "staged": schedule((a, "fp16_fp32"), (b, "fp32"))}


def check_schedule(row, arm):
    """A stop on a boundary must not cause a switch to an unused mode."""
    first, policy = arm
    n = row["iterations"]
    current, last, steps, changes = first, 0, {}, []
    for switch in policy.get("switches", []):
        b = switch["after_iterations"]
        if b >= n:
            break
        steps[current] = b - last
        changes.append((b, current, switch["precision"]))
        last, current = b, switch["precision"]
    steps[current] = n - last
    actual = [(s["after_iterations"], s["from"], s["to"]) for s in row["switches"]]
    if (n < 1 or row["precision"] != first or row["policy"] != policy or row["policy_kind"] != policy["kind"]
            or row["scale"] != 256 or row["final_precision"] != current or actual != changes
            or row["precision_steps"] != steps):
        raise ValueError(f"incorrect scale, schedule or precision counts for {row['case_id']}")
    return {first, *(s["precision"] for s in policy.get("switches", []))}


def verify_run(cmd, stage):
    from .collect_dcu import read_lines
    from .ranking_runner import PRIMARY_TIMING_CONTRACT
    path = Path(cmd["output"])
    argv = cmd["argv"]
    checker_name = argv[argv.index("--checker-alg") + 1]
    arms = pilot_arms(stage.switch_pilot, stage.check_every, stage.max_iter, stage.fixed_rounds)
    budgets = (None, *parse_rounds(stage.fixed_rounds))
    algorithms = argv[argv.index("--alg") + 1].split(",")
    operator = "spmv" if stage.stage == "pr" else "spmm"
    width = 1 if operator == "spmv" else 32
    routes = list(read_lines(path / "backend.jsonl"))
    bindings = {r["case_id"]: r for r in routes}
    groups = defaultdict(list)
    for row in read_lines(path / "application.jsonl"):
        cid, alg, name, budget = (row[k] for k in ("case_id", "algorithm", "pilot_arm", "fixed_rounds"))
        if (row["execution_status"] != "OK" or row["status"] not in ("PASS", "RANKING_FAIL")
                or not row["code_stable"] or row["evidence"] != "REAL_GPU" or row["operator"] != operator
                or row["batch_size"] != width or len(row["ranking_quality_by_column"]) != width
                or row["ranking_quality"] not in ("PASS", "FAIL") or row["expected_repeats"] != stage.repeat
                or row["check_every"] != stage.check_every or row["alpha"] != stage.alpha
                or row["ranking_protocol"] != dict(k=100, min_recall=.99, min_ndcg=.99,
                                                    stable_checks=3, exclude_seeds=True)
                or row["max_iter"] != (budget or stage.max_iter) or row["iterations"] > row["max_iter"]
                or not 0 < row["rank_query_wall_ms"] < math.inf):
            raise ValueError(f"invalid query evidence in {path}, {cid}")
        modes = check_schedule(row, arms[name])
        expected_timer = PRIMARY_TIMING_CONTRACT + ("_fixed_rounds_v1" if budget else "")
        counters = row["runtime_counters"]
        if (row["rank_timing_contract"] != expected_timer or not row["initial_check_in_setup"]
                or row["rank_runtime"]["profile_phases"]
                or counters["fp64_checker_calls"] != counters["confirmation_attempts"]
                or not math.isclose(row["rank_query_wall_ms"], row["host_prepare_submit_ms"] + row["rank_solve_wall_ms"])
                or not 0 <= row["post_query_diagnostics_ms"] < math.inf):
            raise ValueError(f"unverified query timing for {cid}")
        topk = getattr(stage, "rank_runtime", "controlled") == "topk"
        if (row["rank_runtime"]["check_policy"] != ("topk" if topk else "on_demand")
                or (topk and (row["rank_confirm_ms"] or row["runtime_counters"]["fp64_checker_calls"]
                              or row["first_confirmation"] is not None))):
            raise ValueError(f"unexpected online confirmation mode for {cid}")
        if topk and not budget:
            first = row["first_stable_iteration"]
            if (first is not None and first != row["iterations"]) or (
                    (first is None) != (row["termination_reason"] == "MAX_ITER")):
                raise ValueError(f"missed first stable checkpoint for {cid}")
        route = bindings[cid]
        env, checker = route["environment"], route["checker"]
        if (env["accelerator"] != "dcu" or env["platform"] != "rocm" or env["compiler_backend"] != "hcu"
                or checker["precision"] != "fp64" or checker["alg_requested"] != checker_name
                or checker["capability_status"] != "preflight_executed" or set(route["products"]) != modes):
            raise ValueError(f"unexpected DCU binding for {cid}")
        for prod in route["products"].values():
            if (prod["alg_requested"] != alg or prod["alg_resolved"] != alg or prod.get("diagnostics_error")
                    or prod["capability_status"] != "preflight_executed"):
                raise ValueError(f"unverified algorithm for {cid}")
        if budget:
            counters = row["runtime_counters"]
            if (row["termination_reason"] != "FIXED_ROUNDS" or row["iterations"] != budget
                    or counters["topk_extractions"] != 1 or counters["fp64_checker_calls"]
                    or row["rank_check_ms"] or row["rank_confirm_ms"]
                    or not 0 < row["phase_timings"]["formal_iteration_ms"] <= row["rank_query_wall_ms"]):
                raise ValueError(f"invalid final-only timing for {cid}")
        elif row["termination_reason"] not in ("RANK_RULE", "MAX_ITER"):
            raise ValueError(f"invalid online stop for {cid}")
        groups[alg, budget, name].append(row)
    expected = {(a, b, n) for a in algorithms for b in budgets for n in arms}
    if set(groups) != expected or len(routes) != len(expected) or len(bindings) != len(expected):
        raise ValueError(f"incomplete cases in {path}")
    by_id = {}
    for rows in groups.values():
        if (sorted(r["repeat"] for r in rows) != list(range(stage.repeat))
                or len({r["case_id"] for r in rows}) != 1):
            raise ValueError(f"incomplete repeats in {path}")
        by_id[rows[0]["case_id"]] = rows
    failed = any(r["ranking_quality"] != "PASS" for rows in groups.values() for r in rows)
    if set(by_id) != set(bindings) or cmd["effective_exit_code"] != (2 if failed else 0):
        raise ValueError(f"invalid exit or binding count in {path}")
    return by_id


def paired_rows(cases, records):
    pool = {(c["algorithm"], c["fixed_rounds"], c["pilot_arm"]): c for c in cases}
    if set(records) != {c["case_id"] for c in cases} or len(cases) != len(pool) or len(records) != len(pool):
        raise ValueError("missing or duplicate pilot summary")
    for (alg, budget, name), c in pool.items():
        runs = records[c["case_id"]]
        if c["eligible"] != all(r["ranking_quality"] == "PASS" for r in runs):
            raise ValueError("ranking and timing evidence disagree")
        steps = [r["precision_steps"] for r in runs]
        entry = dict(graph=c["graph_id"], operator=c["operator"], algorithm=alg, rounds=budget or "online",
                     arm=name, scale=c["scale"], eligible=c["eligible"], passed=c["passed"], expected=c["expected"],
                     recall=c["worst_recall_tie_at_k"], ndcg=c["worst_ndcg_ref_at_k"],
                     query_ms=c["observed_query_ms"], iqr_ms=c["iqr_rank_query_ms"],
                     setup_ms=median(r["setup_wall_ms"] for r in runs),
                     setup_plus_first_ms=runs[0]["setup_plus_first_solve_ms"],
                     propagation_ms=c["observed_propagation_ms"], check_ms=c["observed_check_ms"],
                     confirm_ms=c["observed_confirm_ms"], iterations=c["observed_iterations"],
                     switch_count=median(len(r["switches"]) for r in runs),
                     fp16_steps=median(s.get("fp16_fp16", 0) for s in steps),
                     mixed_steps=median(s.get("fp16_fp32", 0) for s in steps),
                     fp32_steps=median(s.get("fp32", 0) for s in steps),
                     max_iter_runs=sum(r["termination_reason"] == "MAX_ITER" for r in runs))
        entry.update(fixed_only=(alg, budget, "direct") not in pool,
                     early_wrong_runs=sum(r.get("termination_reason") == "RANK_RULE" and
                                          r["ranking_quality"] == "FAIL" for r in runs),
                     checker_calls=sum(r.get("runtime_counters", {}).get("fp64_checker_calls", 0) for r in runs))
        for arm in ("fp32", "mixed", "fp16", "direct", "staged"):
            if (alg, budget, arm) not in pool:
                entry["vs_" + arm] = None
                continue
            control = pool[alg, budget, arm]
            if (control["run_id"], control["comparison_key"]) != (c["run_id"], c["comparison_key"]):
                raise ValueError("mismatched workloads")
            valid = c["eligible"] and control["eligible"]
            entry["vs_" + arm] = control["observed_query_ms"] / entry["query_ms"] if valid else None
            if arm in ("fp32", "mixed"):
                entry["saved_ms_vs_" + arm] = control["observed_query_ms"] - entry["query_ms"] if valid else None
        yield entry


def geomeans(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["operator"], row["algorithm"], row["rounds"], row["arm"]].append(row)
    for (op, alg, rounds, arm), group in buckets.items():
        result = dict(operator=op, algorithm=alg, rounds=rounds, arm=arm, graphs=len(group),
                      qualified=sum(r["eligible"] for r in group))
        for key in ("vs_fp32", "vs_mixed", "vs_fp16", "vs_direct", "vs_staged"):
            vals = [r[key] for r in group if r[key] is not None]
            result[key + "_n"] = len(vals)
            result[key] = geometric_mean(vals) if vals else None
        # The same graphs must qualify under both schedules and both primary controls.
        keys = (("vs_fp32", "vs_mixed", "vs_fp16") if group[0].get("fixed_only")
                else ("vs_fp32", "vs_mixed", "vs_direct", "vs_staged"))
        common = [r for r in group if all(r[k] is not None for k in keys)]
        result["matched_n"] = len(common)
        for key in ("vs_fp32", "vs_mixed"):
            result["matched_" + key] = geometric_mean(r[key] for r in common) if common else None
        result["wins_vs_both"] = sum(min(r["vs_fp32"], r["vs_mixed"]) > 1 for r in common)
        yield result


def audit_pilot(stage):
    from .collect_dcu import write_table
    root = Path(stage.output)
    try:
        plan = json.loads((root / "bundle_manifest.json").read_text(encoding="utf-8"))
        rows, pending = [], None
        for cmd in plan["commands"]:
            if cmd["kind"] == "run":
                if pending is not None:
                    raise ValueError("missing prior summary")
                pending = verify_run(cmd, stage)
            elif cmd["effective_exit_code"] != 0:
                raise ValueError(f"command failed, see {cmd['log']}")
            elif cmd["kind"] == "summarize":
                cases = json.loads((Path(cmd["output"]) / "summary.json").read_text(encoding="utf-8"))["cases"]
                rows.extend(paired_rows(cases, pending))
                pending = None
        if not rows or pending is not None:
            raise ValueError("missing pilot report")
        write_table(root / "switch_pairs.csv", rows)
        write_table(root / "switch_means.csv", list(geomeans(rows)))
        print(f"{sum(r['eligible'] for r in rows)}/{len(rows)} qualified. Results in {root}")
        return "PASS" if all(r["eligible"] for r in rows) else "QUALITY_MISS"
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f"Pilot audit failed: {exc}", file=sys.stderr)
        return "ERROR"
