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


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("kind") == "solve":
            groups[(row["run_id"], row["case_id"])].append(row)
    summaries = []
    for (run_id, case_id), members in groups.items():
        first = members[0]
        good = [r for r in members if r["status"] == "PASS"]
        times = [r["solve_wall_ms"] for r in good if type(r.get("solve_wall_ms")) in (float, int)
                 and math.isfinite(r["solve_wall_ms"]) and r["solve_wall_ms"] > 0]
        repeats = [r.get("repeat") for r in members]
        expected = first.get("expected_repeats")
        complete = (type(expected) is int and expected > 0 and len(good) == expected == len(members)
                    and all(type(i) is int for i in repeats) and set(repeats) == set(range(expected))
                    and all(r.get("expected_repeats") == expected for r in members)
                    and all(r.get("code_stable", True) for r in members)
                    and len(times) == expected and bool(first.get("comparison_key")))
        summaries.append({k: first.get(k) for k in (
            "comparison_key", "graph_id", "query_hash", "backend", "device", "operator",
            "algorithm", "precision", "policy_kind", "policy", "scale", "batch_size", "evidence",
            "adaptive_available_candidates", "adaptive_unavailable_candidates")}
            | {"run_id": run_id, "case_id": case_id, "passed": len(good),
               "attempted": len(members), "expected": expected, "eligible": complete,
               "status_counts": {s: sum(r["status"] == s for r in members) for s in sorted({r["status"] for r in members})},
               "median_solve_ms": statistics.median(times) if times else None,
               "min_solve_ms": min(times) if times else None,
               "max_solve_ms": max(times) if times else None,
               "median_iterations": statistics.median([r["iterations"] for r in good]) if good else None,
               "median_adaptive_profile_ms": statistics.median([r.get("adaptive_profile_ms", 0.0) for r in good]) if good else None,
               "median_adaptive_decisions": statistics.median([r.get("adaptive_decision_count", 0) for r in good]) if good else None,
               "max_l1_error": max((r.get("l1_error_max", 0) for r in good), default=None),
               "speedup": None, "comparison_reason": "no eligible baseline"})
    return summaries


def pair_summaries(summaries, baseline_precision="fp32", baseline_mode=None, baseline_alg=None,
                   baseline_policy="fixed"):
    if baseline_policy not in {"fixed", "fixed_switch", "adaptive_error", "adaptive_cost"}:
        raise ValueError("unknown baseline policy")
    for row in summaries:
        row["speedup"] = None
        row.pop("baseline_case", None)
        row.pop("baseline_policy", None)
        if not row["eligible"]:
            row["comparison_reason"] = "not all registered repetitions passed"
            continue
        matches = [b for b in summaries if b["eligible"] and b["comparison_key"] == row["comparison_key"]
                   and b["precision"] == baseline_precision and b["policy_kind"] == baseline_policy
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
        row["speedup"] = baseline["median_solve_ms"] / row["median_solve_ms"]
        row["baseline_case"] = baseline["case_id"]
        row["baseline_policy"] = baseline_policy
        row["comparison_reason"] = "same problem/quality/checker/environment; all repetitions passed"
        if row["backend"] != "flagsparse":
            row["comparison_reason"] += "; CPU diagnostic only"
    return summaries


def summarize(input_dir, output_dir, *, baseline_precision="fp32", baseline_mode=None,
              baseline_alg=None, baseline_policy="fixed", plots=False):
    paths = sorted(Path(input_dir).rglob("application.jsonl"))
    if not paths:
        raise ValueError("no application.jsonl found")
    rows = [json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summaries = pair_summaries(aggregate(rows), baseline_precision, baseline_mode, baseline_alg, baseline_policy)
    if not summaries:
        raise ValueError("no solve records (operator smoke is not application performance)")
    out = create_output(output_dir)
    write_csv(out / "summary.csv", summaries)
    write_json(out / "summary.json", {"source_files": [str(p.resolve()) for p in paths], "cases": summaries})
    text = ["# PageRank results", "", "Times are complete solve wall times. CPU runs are diagnostics only.",
            "Failed or incomplete repetitions never receive a speedup.", "",
            "Adaptive rows use FP64 as the initial precision; policy and decision traces describe the actual precision schedule.", "",
            "| Graph | Operator | Algorithm | Policy | Initial/fixed precision | Scale | B | Passed/attempted | Median ms | Speedup |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in summaries:
        ms = f'{r["median_solve_ms"]:.6g}' if r["median_solve_ms"] is not None else "N/A"
        sp = f'{r["speedup"]:.4g}' if r["speedup"] is not None else "N/A"
        text.append(f'| {r["graph_id"]} | {r["operator"]} | {r["algorithm"]} | {r["policy_kind"]} | {r["precision"]} | {r["scale"]} | {r["batch_size"]} | {r["passed"]}/{r["attempted"]} | {ms} | {sp} |')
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
        ax.bar(range(len(valid)), [r["median_solve_ms"] for r in valid])
        ax.set_xticks(range(len(valid)), [f'{r["graph_id"]}\n{r["operator"]}/{r["policy_kind"]}/{r["precision"]}\nB={r["batch_size"]}, s={r["scale"]}' for r in valid], rotation=60, ha="right")
        ax.set_ylabel("Complete solve time (ms), median")
        fig.tight_layout()
        fig.savefig(out / "solve_times.png", dpi=180)
        fig.savefig(out / "solve_times.svg")
        plt.close(fig)
    traces = defaultdict(list)
    for path in paths:
        trace_path = path.parent / "checkpoints.jsonl"
        if trace_path.exists():
            for line in trace_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row.get("repeat") == 0 and row.get("max_rho_l1") is not None:
                    traces[(str(path), row["case_id"])].append(row)
    if traces:
        fig, ax = plt.subplots(figsize=(9, 5))
        for key, points in traces.items():
            points.sort(key=lambda p: p["iteration"])
            ax.semilogy([p["iteration"] for p in points], [max(p["max_rho_l1"], 1e-18) for p in points], label=key[1][:12])
        ax.set(xlabel="Completed iterations", ylabel="Original-problem L1 residual")
        if len(traces) <= 12:
            ax.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(out / "residuals.png", dpi=180)
        fig.savefig(out / "residuals.svg")
        plt.close(fig)
