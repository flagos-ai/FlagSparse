"""Compact HCU SpMV experiment. Only the explicit shortlist is screened."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from . import collect_dcu as dcu
from .screen_matrices import DEFAULT_DATA_DIR, inspect_one, select
from .update_variants import STUDY_UPDATES

CONTROLS = ("amazon0601", "auto", "cage12", "roadNet-TX")
CANDIDATES = ("roadNet-CA", "webbase-1M", "amazon-2008", "amazon0312", "delaunay_n21", "Hamrle3")
ALGORITHMS = ("csr_row_scalar_bound", "csr_static_layout_reduce", "csr_rowboundary_stream_reduce",
              "csr_owner_state_stream_atomic", "csr_owner_selective_tle_atomic")


def resolve_files(names, legacy, data):
    """Prefer the previous CUDA/DCU files for the controls. Avoid ambiguous replicas."""
    result = []
    for name in names:
        roots = (legacy, data) if name in CONTROLS else (data, legacy)
        paths = [p for root in roots for p in (root / (name + ".mtx"), root / name / (name + ".mtx"))]
        chosen = next((p for p in paths if p.is_file()), None)
        if chosen is None:
            hits = {f.resolve() for root in roots for f in root.rglob(name + ".mtx") if f.is_file()}
            if len(hits) > 1:
                raise ValueError(f"{name}: multiple files, specify --matrix explicitly")
            chosen = next(iter(hits), paths[0])
        result.append(chosen.resolve())
    return result


def screen(paths, root):
    # This list has a fixed size. Apply the same graph validity rules as the full screener.
    limit = SimpleNamespace(max_nodes=10_000_000, max_expanded_nnz=100_000_000)
    rows = [inspect_one(path, limit) for path in paths]
    _, chosen = select(rows, 0)
    (root / "screen.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        print(row["status"], row["path"], row["reason"], flush=True)
    return [Path(r["path"]) for r in chosen]


def arguments(args, stage, paths):
    check = stage == "check"
    flags = ["--stage", "pr", "--output", str(args.output / stage), "--spmv-alg", args.spmv_alg,
             "--rank-updates", ",".join(STUDY_UPDATES), "--scaled-study",
             "--fixed-rounds", "10" if check else args.fixed_rounds,
             "--repeat", "1" if check else str(args.repeat)]
    for path in paths:
        flags.extend(["--matrix", str(path)])
    if args.dry_run:
        flags.append("--dry-run")
    if args.flagsparse_src:
        flags.extend(["--flagsparse-src", str(args.flagsparse_src)])
    return flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("check", "formal", "all"), default="all")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--legacy-dir", type=Path, default=dcu.collector.REPO_ROOT / "tests/data")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--flagsparse-src", type=Path)
    parser.add_argument("--matrix", type=Path, action="append", help="override shortlist, repeat with file paths")
    parser.add_argument("--spmv-alg", default=",".join(ALGORITHMS))
    parser.add_argument("--fixed-rounds", default="45")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.output = args.output.expanduser().resolve()
    try:
        dcu.parse_rounds(args.fixed_rounds)
        if args.repeat < 1:
            raise ValueError("repeat must be positive")
        names = ("cage12",) if args.stage == "check" else CONTROLS + CANDIDATES
        paths = ([p.expanduser().resolve() for p in args.matrix] if args.matrix else
                 resolve_files(names, args.legacy_dir.expanduser(), args.data_dir.expanduser()))
        if len({p.stem for p in paths}) != len(paths):
            raise ValueError("duplicate graph names")
        args.output.mkdir(parents=True, exist_ok=False)
        if not args.dry_run:
            requested = len(paths)
            paths = screen(paths, args.output)
            if not paths:
                raise ValueError("no usable graphs, inspect screen.json")
            print(f"Selected {len(paths)}/{requested} graphs. See screen.json for exclusions.", flush=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    probe = next((p for p in paths if p.stem == "cage12"), paths[0])
    stages = ("check", "formal") if args.stage == "all" else (args.stage,)
    status = {}
    for stage in stages:
        rc = dcu.main(arguments(args, stage, [probe] if stage == "check" else paths))
        folder = args.output / stage
        if rc not in (0, 2):
            return rc
        state = json.loads((folder / "status.json").read_text(encoding="utf-8"))["pr"]
        status[stage] = state
        if not args.dry_run:
            from .study_report import summarize
            summarize(folder / "pr")
        (args.output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    # A short diagnostic budget can legitimately miss the ranking target.
    return 2 if status[stages[-1]] == "QUALITY_MISS" else 0


if __name__ == "__main__":
    sys.exit(main())
