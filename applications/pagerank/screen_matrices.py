"""CPU screening for the common PR and 32-column PPR Top-100 workload."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "matrix"
HISTORICAL = ("amazon0601", "auto", "cage12", "NACA0015", "roadNet-TX", "wave")
FIELDS = ("path", "status", "reason", "rows", "cols", "stored_entries", "nnz",
          "mean_row", "max_row", "dangling", "source_hash", "graph_hash")


def inspect_one(path, args):
    from .graph_loader import inspect_matrix_header, load_graph
    row = {"path": str(path.resolve()), "status": "rejected"}
    try:
        header = inspect_matrix_header(path)
        n, cols = header["shape"]
        entries = header["stored_entries"]
        row.update(rows=n, cols=cols, stored_entries=entries)
        # PPR excludes the seed, and the candidate count must exceed K.
        if n != cols:
            row["reason"] = "rectangular"
        elif n <= 101:
            row["reason"] = "too few candidates for PPR Top-100"
        elif not entries:
            row["reason"] = "empty matrix"
        elif n > args.max_nodes or entries * (2 if header["symmetry"] == "symmetric" else 1) > args.max_expanded_nnz:
            row.update(status="deferred", reason="above screening budget (symmetric upper bound)")
        else:
            graph = load_graph(dict(path=row["path"], weight_mode="unweighted", orientation="row_to_col"))
            a = graph.audit
            row.update(nnz=a["nnz"], mean_row=a["transition_mean_row_nnz"],
                       max_row=a["transition_max_row_nnz"], dangling=a["dangling_count"],
                       graph_hash=a["graph_hash"], source_hash=a["source_hash"])
            if not a["nnz"] or a["nnz"] == a["self_loops"]:
                row["reason"] = "no edges between distinct nodes"
            else:
                row.update(status="eligible", reason="")
    except MemoryError:
        row.update(status="deferred", reason="insufficient host memory")
    except (OSError, ValueError, RuntimeError, OverflowError, IndexError) as exc:
        row["reason"] = f"{type(exc).__name__}: {exc}"
    return row


def select(rows, limit):
    """Preserve previous controls, then cover new structures without using performance data."""
    historical = {name.lower(): i for i, name in enumerate(HISTORICAL)}
    def priority(row):
        return historical.get(Path(row["path"]).stem.lower(), len(historical)), row["path"]

    unique = {}
    for row in sorted((r for r in rows if r["status"] == "eligible"), key=priority):
        if row["graph_hash"] in unique:
            row.update(status="duplicate", reason=unique[row["graph_hash"]]["path"])
        else:
            unique[row["graph_hash"]] = row
    candidates = list(unique.values())
    if not limit or len(candidates) <= limit:
        return candidates, candidates
    selected = [r for r in candidates if priority(r)[0] < len(historical)][:limit]
    def bucket(r):
        return (bool(r["dangling"]), r["rows"] >= 500_000, r["mean_row"] < 8,
                r["max_row"] >= 10 * r["mean_row"])

    covered = Counter(map(bucket, selected))
    remaining = [r for r in candidates if r not in selected]
    while len(selected) < limit:
        row = min(remaining, key=lambda r: (covered[bucket(r)], r["path"]))
        selected.append(row)
        covered[bucket(row)] += 1
        remaining.remove(row)
    return candidates, selected


def manifest(rows):
    graphs = []
    used = set()
    for row in rows:
        name = Path(row["path"]).stem.replace(",", "_").strip() or "graph"
        if name in used:
            name += "_" + row["graph_hash"][:12]
        while name in used:
            name += "_"
        used.add(name)
        graphs.append(dict(id=name, path=row["path"], expected_source_hash=row["source_hash"],
                           orientation="row_to_col", weight_mode="unweighted"))
    return {"graphs": graphs}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=6, help="selected graph count, 0 for all eligible graphs")
    p.add_argument("--max-nodes", type=int, default=2_000_000)
    p.add_argument("--max-expanded-nnz", type=int, default=20_000_000)
    args = p.parse_args(argv)
    data = args.data_dir.expanduser().resolve()
    out = args.output.expanduser().resolve()
    if args.limit < 0 or min(args.max_nodes, args.max_expanded_nnz) < 1:
        p.error("invalid count or size limit")
    if not data.is_dir():
        p.error(f"matrix directory not found: {data}")
    files = sorted(f for f in data.rglob("*") if f.suffix.lower() == ".mtx" and f.is_file())
    if not files:
        p.error(f"no .mtx files under {data}")
    if out.exists():
        p.error("choose a new output directory")
    out.mkdir(parents=True)
    rows = []
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path.relative_to(data)}", flush=True)
        rows.append(inspect_one(path, args))
    candidates, selected = select(rows, args.limit)
    for row in selected:
        row["status"] = "selected"
    with (out / "screen.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for name, group in (("eligible", candidates), ("selected", selected)):
        (out / (name + ".json")).write_text(json.dumps(manifest(group), indent=2), encoding="utf-8")
    print(f"{data}: {dict(Counter(r['status'] for r in rows))}; {len(candidates)} usable")
    print("Selected:", *(Path(r["path"]).name for r in selected))
    print(f"Report: {out / 'screen.csv'}")
    return 0 if selected else 2


if __name__ == "__main__":
    raise SystemExit(main())
