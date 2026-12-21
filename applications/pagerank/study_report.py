"""Paired, quality-gated SpMV comparisons from one audited study directory."""
from collections import defaultdict
import csv
from statistics import geometric_mean

from .collect_dcu import write_table


def ratio(base, candidate, field="observed_query_ms"):
    if (base and candidate and base["eligible"] == candidate["eligible"] == "True"
            and base.get(field) and candidate.get(field)):
        return float(base[field]) / float(candidate[field])


def paired(rows):
    # The study has one run per unique graph ID, one scale of interest, and two stop schedules.
    families = defaultdict(dict)
    for row in rows:
        if float(row["scale"]) != 256:
            continue
        key = (row["graph_id"], row["fixed_rounds"])
        cell = (row["rank_update"], row["precision"], row["algorithm"])
        if cell in families[key]:
            raise ValueError(f"duplicate {key} {cell}")
        families[key][cell] = row

    for (graph, budget), cells in families.items():
        def best(update, precision):
            options = [r for (u, p, _), r in cells.items()
                       if (update is None or update == u) and p == precision and r["eligible"] == "True"]
            return min(options, key=lambda r: float(r["observed_query_ms"]), default=None)

        fastest = best(None, "fp32")
        for update in sorted({u for u, _, _ in cells}):
            fastest_arm = best(update, "fp32")
            for precision in ("fp16_fp32", "fp16_fp16"):
                for alg in sorted({a for u, _, a in cells if u == update}) + ["best_per_graph"]:
                    oracle = alg == "best_per_graph"

                    def pick(u, p):
                        return best(u, p) if oracle else cells.get((u, p, alg))

                    original, original32 = pick("original", precision), pick("original", "fp32")
                    candidate, base = pick(update, precision), pick(update, "fp32")
                    before, after = ratio(original32, original), ratio(base, candidate)
                    yield dict(graph=graph, rounds=budget or "online", algorithm=alg, update=update,
                               precision=precision, chosen=(candidate or {}).get("algorithm"),
                               fp32_chosen=(base or {}).get("algorithm"),
                               fastest_fp32=(fastest or {}).get("algorithm"),
                               fastest_fp32_update=(fastest or {}).get("rank_update"),
                               qualified=bool(candidate and candidate["eligible"] == "True"),
                               original_product=ratio(original32, original, "observed_product_ms"),
                               propagation=ratio(base, candidate, "observed_step_ms"),
                               vs_fp32=after, vs_fastest_arm=ratio(fastest_arm, candidate),
                               vs_fastest_all_updates=ratio(fastest, candidate),
                               same_precision_gain=ratio(original, candidate),
                               original_matched=before if after else None, new_matched=after if before else None,
                               precision_gain=after / before if before and after else None)


def means(pairs):
    groups = defaultdict(list)
    keys = ("rounds", "algorithm", "update", "precision")
    for row in pairs:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, group in groups.items():
        totals = dict(zip(keys, key))
        totals.update(graphs=len(group), qualified=sum(r["qualified"] for r in group))
        for metric in ("original_product", "propagation", "vs_fp32", "vs_fastest_arm",
                       "vs_fastest_all_updates", "same_precision_gain", "original_matched",
                       "new_matched", "precision_gain"):
            values = [row[metric] for row in group if row[metric] is not None]
            totals[metric + "_n"] = len(values)
            totals[metric] = geometric_mean(values) if values else None
        yield totals


def summarize(root):
    with (root / "timings.csv").open(encoding="utf-8", newline="") as handle:
        pairs = list(paired(csv.DictReader(handle)))
    write_table(root / "study_pairs.csv", pairs)
    write_table(root / "geomeans.csv", list(means(pairs)))
