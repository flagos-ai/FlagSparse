"""Paired query times and coverage for the two audited fixed-precision stop runs."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from .collect_dcu import read_lines, write_table


def collect(root, rule):
    groups = defaultdict(list)
    for path in (root / rule).rglob("application.jsonl"):
        for r in read_lines(path):
            if (r["fixed_rounds"] is not None or r["scale"] != 256 or
                    r["rank_runtime"]["check_policy"] != ("topk" if rule == "topk" else "on_demand")):
                raise ValueError(f"unexpected protocol in {path}")
            key = r["operator"], r["algorithm"], r["graph_id"], r["pilot_arm"]
            groups[key].append(r)
    return groups


def summarize(groups):
    if not groups["controlled"] or groups["controlled"].keys() != groups["topk"].keys():
        raise ValueError("missing paired cases")
    pairs = []
    for (op, alg, graph, arm) in sorted(groups["topk"]):
        row = dict(operator=op, algorithm=alg, graph=graph, precision=arm)
        fields = ("graph_hash", "query_hash", "reference_id", "candidate_mask_hash", "check_every",
                  "alpha", "max_iter", "expected_repeats", "rank_timing_contract", "ranking_protocol",
                  "batch_size", "precision", "policy")
        signatures = set()
        for rule, data in groups.items():
            runs = data[op, alg, graph, arm]
            signatures.update(json.dumps([r[f] for f in fields], sort_keys=True) for r in runs)
            if sorted(r["repeat"] for r in runs) != list(range(runs[0]["expected_repeats"])):
                raise ValueError("incomplete repeats")
            eligible = all(r["ranking_quality"] == "PASS" for r in runs)
            chosen = [r for r in runs if r["termination_reason"] == "RANK_RULE"]
            row[rule+"_pass"] = eligible
            row[rule+"_stops"] = len(chosen)
            row[rule+"_wrong_stops"] = sum(r["ranking_quality"] != "PASS" for r in chosen)
            row[rule+"_caps"] = len(runs)-len(chosen)
            row[rule+"_iterations"] = median(r["iterations"] for r in runs)
            row[rule+"_ms"] = median(r["rank_query_wall_ms"] for r in runs)
            row[rule+"_confirm_ms"] = median(r["rank_confirm_ms"] for r in runs)
            base = data[op, alg, graph, "fp32"]
            if any(runs[0][f] != base[0][f] for f in fields if f not in ("precision", "policy")):
                raise ValueError(f"unmatched FP32 baseline for {graph} {arm}")
            ok = eligible and all(r["ranking_quality"] == "PASS" for r in base)
            row[rule+"_vs_fp32"] = median(r["rank_query_wall_ms"] for r in base)/row[rule+"_ms"] if ok else None
        if len(signatures) != 1:
            raise ValueError(f"unmatched inputs for {graph} {arm}")
        row["same_precision_speedup"] = (row["controlled_ms"]/row["topk_ms"]
                                           if row["controlled_pass"] and row["topk_pass"] else None)
        pairs.append(row)
    return pairs


def means(pairs):
    for op, arm in sorted({(r["operator"], r["precision"]) for r in pairs}):
        for alg in ["all"] + sorted({r["algorithm"] for r in pairs if r["operator"] == op}):
            pool = [r for r in pairs if r["operator"] == op and r["precision"] == arm
                    and alg in ("all", r["algorithm"])]
            common = [r for r in pool if r["topk_vs_fp32"] and r["controlled_vs_fp32"]]
            out = dict(operator=op, precision=arm, algorithm=alg, total=len(pool), common_n=len(common))
            triple = [r for r in common if all(
                p[rule+"_pass"] for p in pairs
                if (p["operator"], p["algorithm"], p["graph"]) == (op, r["algorithm"], r["graph"])
                for rule in ("topk", "controlled"))]
            out["three_precision_n"] = len(triple)
            for rule in ("controlled", "topk"):
                for key in ("pass", "wrong_stops", "stops", "caps"):
                    k = rule+"_"+key
                    out[k] = sum(r[k] for r in pool)
                out[rule+"_vs_fp32"] = geometric_mean(r[rule+"_vs_fp32"] for r in common) if common else None
                out[rule+"_three_vs_fp32"] = geometric_mean(r[rule+"_vs_fp32"] for r in triple) if triple else None
            out["same_precision_speedup"] = geometric_mean(r["same_precision_speedup"] for r in common) if common else None
            yield out


def main(root):
    states = [json.loads((root/rule/"status.json").read_text(encoding="utf8")) for rule in ("controlled", "topk")]
    if states[0].keys() != states[1].keys() or any(v not in ("PASS", "QUALITY_MISS") for s in states for v in s.values()):
        raise ValueError("two completed, audited collections required")
    pairs = summarize({rule: collect(root, rule) for rule in ("controlled", "topk")})
    write_table(root/"stop_pairs.csv", pairs)
    write_table(root/"stop_means.csv", list(means(pairs)))
    print("Paired timings and coverage:", root/"stop_means.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
