"""Shared DCU study design, evidence checks and paired summaries."""
import csv
import math
from collections import defaultdict
from statistics import median, geometric_mean

from .backends.hipsparse_backend import ALGORITHM
from .models import PRECISIONS
from .ranking_runner import PRIMARY_TIMING_CONTRACT
from .results import identity
from .switch_pilot import check_schedule, pilot_arms


def strategies(boundary, rounds):
    if boundary < 5 or boundary % 5 or boundary >= min(rounds, 500) or rounds <= 15:
        raise ValueError("choose a positive multiple of five below both budgets, fixed rounds > 15")
    arms = pilot_arms("10,15", 5, 500, str(rounds))
    arms.update(fp64=("fp64", dict(kind="fixed")),
                bf16_bf16=("bf16_bf16", dict(kind="fixed")),
                bf16_fp32=("bf16_fp32", dict(kind="fixed")),
                fp32_to_fp64=("fp32", dict(kind="fixed_switch", start_precision="fp32",
                                           switches=[dict(after_iterations=boundary, precision="fp64")])))
    return arms


def modes(arm):
    return {arm[0], *(s["precision"] for s in arm[1].get("switches", []))}


def discover(backend, operator):
    """Take the union, so a missing FP64 route cannot hide an FP16 algorithm."""
    form = "vector" if operator == "spmv" else "batch"
    available = {p: sorted(set(backend.supported_algorithms(form, spec)) - {"auto", "default"})
                 for p, spec in PRECISIONS.items()}
    algorithms = sorted(set().union(*available.values()))
    if not algorithms:
        raise RuntimeError(f"empty HIP {operator} registry")
    return dict(algorithms=algorithms, available=available,
                outside_request=sorted(set(backend.list_algorithms(form)) - set(algorithms)))


def cases(registry, arms, rounds, vendor):
    for algorithm in ([ALGORITHM] if vendor else registry["algorithms"]):
        choices = {"fp64": arms["fp64"]} if vendor else arms
        for name, arm in choices.items():
            missing = [] if vendor else sorted(p for p in modes(arm) if algorithm not in registry["available"][p])
            for budget in (None, rounds):
                yield algorithm, name, arm, budget, missing


def compact(rows, route, arm, record, repeat):
    """Reject unverified dispatch, schedule changes and diagnostic timers before pairing."""
    alg = record["algorithm"]
    width = record["batch_size"]
    budget = record["fixed_rounds"]
    timer = PRIMARY_TIMING_CONTRACT + ("_fixed_rounds_v1" if budget else "")
    if ([r["repeat"] for r in rows] != list(range(repeat)) or route["case_id"] != record["case_id"]
            or set(route["products"]) != modes(arm) or route["checker"] is not None):
        raise ValueError("incomplete repeats or unexpected product bindings")
    for product in route["products"].values():
        if (product["alg_requested"] != alg or product["alg_resolved"] != alg
                or product.get("diagnostics_error") or product["capability_status"] != "preflight_executed"):
            raise ValueError(f"dispatch mismatch for {alg}: {product.get('alg_resolved')} "
                             f"{product.get('diagnostics_error', '')}")
    samples = []
    for r in rows:
        check_schedule(r, arm)
        count = r["runtime_counters"]
        t = r["rank_query_wall_ms"]
        if (r["rank_timing_contract"] != timer or r["rank_runtime"]["check_policy"] != "topk"
                or r["rank_runtime"]["profile_phases"] or count["fp64_checker_calls"] != 0
                or count["confirmation_attempts"] != 0 or r["rank_confirm_ms"] or not r["initial_check_in_setup"]
                or not 0 < t < math.inf or not math.isclose(t, r["host_prepare_submit_ms"] + r["rank_solve_wall_ms"])
                or r["execution_status"] != "OK" or r["status"] not in ("PASS", "RANKING_FAIL")
                or len(r["ranking_quality_by_column"]) != width or r["case_id"] != record["case_id"]):
            raise ValueError(f"invalid query timing or execution: {r['status']} {r.get('reason')}")
        core = r["phase_timings"].get("formal_iteration_ms") if budget else None
        if budget:
            if (r["termination_reason"] != "FIXED_ROUNDS" or r["iterations"] != budget
                    or count["topk_extractions"] != 1 or r["ranking_checkpoints"] or not 0 < core <= t):
                raise ValueError("invalid fixed-round timing")
        elif (r["termination_reason"] not in ("RANK_RULE", "MAX_ITER")
              or (r["first_stable_iteration"] is None) != (r["termination_reason"] == "MAX_ITER")
              or r["first_stable_iteration"] not in (None, r["iterations"])):
            raise ValueError("unexpected online stop")
        if record.get("product_calls_per_sample") and not 0 < r["product_ms"] < math.inf:
            raise ValueError("invalid prepared product sample")
        samples.append(dict(query_ms=t, core_ms=core, product_ms=r.get("product_ms"),
                            steps=r["precision_steps"], iterations=r["iterations"],
                            stop=r["termination_reason"], status=r["status"], numeric=r["numerical_quality"],
                            failed_columns=[i for i, q in enumerate(r["ranking_quality_by_column"]) if q != "PASS"],
                            min_recall=min((v for v in r["recall_tie_at_k_by_column"] if v is not None), default=None),
                            min_ndcg=min((v for v in r["ndcg_ref_at_k_by_column"] if v is not None), default=None),
                            residual=r["max_rho_l1"], checks=r["ranking_checkpoints"]))
    first = rows[0]
    env = route["environment"]
    key = identity([[first[k] for k in ("graph_hash", "query_hash", "batch_size", "operator", "scale",
                    "alpha", "max_iter", "check_every", "ranking_stop_rule_id", "candidate_mask_hash",
                    "reference_id", "rank_timing_contract", "expected_repeats", "code_identity")],
                    [env[k] for k in ("platform", "device", "device_name", "torch_version", "hip_version")]])
    ok = all(s["status"] == "PASS" and not s["failed_columns"] for s in samples)
    summary = dict(status="PASS" if ok else "RANKING_FAIL", samples=samples, match=key, timer=timer,
                   query_ms=median(s["query_ms"] for s in samples), core_ms=median(s["core_ms"] for s in samples)
                   if budget else None, iterations=median(s["iterations"] for s in samples),
                   switched_runs=sum(len(s["steps"]) > 1 for s in samples),
                   numerical_passes=sum(s["numeric"] == "PASS" for s in samples),
                   setup_ms=route["setup_wall_ms"], resolved=first["resolved_algorithms"],
                   compute=first["declared_compute_dtypes"], query_hash=first["query_hash"],
                   reference_id=first["reference_id"])
    if record.get("product_calls_per_sample"):
        summary.update(product_ms=median(s["product_ms"] for s in samples),
                       product_calls_per_sample=record["product_calls_per_sample"])
    if alg == ALGORITHM:
        summary["vendor"] = route["products"]["fp64"]["metadata"]
    return summary


def paired(records):
    index = {}
    for r in records:
        if r["status"] == "PASS":
            key = (r["match"], r["algorithm"], r["arm"])
            if key in index:
                raise ValueError(f"duplicate matched case {key}")
            index[key] = r
    groups = defaultdict(list)
    for row in records:
        alg = row["algorithm"]
        metrics = ["query_ms"]
        if row["fixed_rounds"]:
            metrics.append("core_ms")
        elif row.get("policy_kind") == "fixed":
            metrics.append("product_ms")
        for metric in metrics:
            entry = {k: row[k] for k in ("operator", "algorithm", "arm", "fixed_rounds")}
            entry.update(metric=metric, graph=row["graph"], status=row["status"], ms=row.get(metric),
                         iterations=row.get("iterations"), switched_runs=row.get("switched_runs"))
            groups[tuple(entry[k] for k in ("operator", "algorithm", "arm", "fixed_rounds", "metric"))].append(entry)
            for label, name, arm in (("vendor64", ALGORITHM, "fp64"), ("same32", alg, "fp32"),
                                     ("same64", alg, "fp64")):
                ref = index.get((row.get("match"), name, arm)) if alg != ALGORITHM else None
                entry[label + "_ms"] = ref[metric] if ref else None
                entry[label + "_speedup"] = ref[metric] / row[metric] if ref and row["status"] == "PASS" else None
    details, totals = [], []
    for key, items in groups.items():
        details.extend(items)
        summary = dict(zip(("operator", "algorithm", "arm", "fixed_rounds", "metric"), key))
        summary.update(planned=len(items), passed=sum(x["status"] == "PASS" for x in items))
        for label in ("vendor64", "same32", "same64"):
            values = [x[label + "_speedup"] for x in items if x[label + "_speedup"] is not None]
            summary[label + "_pairs"] = len(values)
            summary[label + "_gm"] = geometric_mean(values) if values else None
        totals.append(summary)
    return details, totals


def save_tables(root, records):
    for name, rows in zip(("pairs", "summary"), paired(records)):
        if rows:
            with (root / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
