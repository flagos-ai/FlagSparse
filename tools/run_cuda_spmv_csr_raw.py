"""Use as --entry in tools/run_cuda_tests.sbatch for a paired CSR SpMV sweep."""
import argparse
from collections import Counter
import csv
import itertools
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


REGULAR = ("float32", "float64")
FP32_FP64 = "float32:float32:float64"
MIXED = (FP32_FP64,) + tuple(
    f"{t}:{t}:{out}" for t in ("float16", "bfloat16") for out in (t, "float32"))
OPS = ("non", "trans", "conj")


def select(policy, op, raw_only):
    specs = [policy.algorithm_spec(name) for name in policy.ALGORITHMS]
    raw = [s for s in specs if s.get("uses_tle_raw") and "cuda" in s["backends"]]
    if len(raw) < 13 or not set(policy.ALPHA_MODES).issubset(s["name"] for s in raw):
        raise RuntimeError("Expected all 13 CUDA Raw algorithms including the Alpha family")
    names = [s["name"] for s in raw if op in s["ops"]]
    if not raw_only:
        names.append(policy.ALPHA_TLE_ALGORITHM)
    return names


def command(paths, op, names, group, types, output):
    return [sys.executable, "tests/test_spmv_csr.py", *map(str, paths),
            "--ops", op, "--alg", ",".join(names),
            "--dtypes" if group == "regular" else "--type-combos", ",".join(types),
            "--index-dtypes", "int32", "--indptr-dtypes", "int32",
            "--warmup", "10", "--iters", "50", "--timing", "--perf-metrics",
            "--csv-csr", str(output)]


def positive(value):
    try:
        return 0 < float(value) < math.inf
    except (TypeError, ValueError):
        return False


def audit(output, paths, op, names, types):
    # The benchmark can exit zero with FAIL, SKIP or ERROR rows.
    pending = set(itertools.product((p.name for p in paths), types, names))
    stats = Counter(expected=len(pending))
    fp64 = set()
    with output.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if None in r or None in r.values():
                stats["truncated"] += 1
                continue
            key = (Path(r["matrix"]).name, r.get("type_combo") or r["dtype"], r["alg"])
            if key not in pending or r["op"] != op:
                stats["duplicate_or_unexpected"] += 1
                continue
            pending.remove(key)
            stats[r["status"]] += 1
            wrong_precision = key[1] == FP32_FP64 and (
                r["a_dtype"], r["rhs_dtype"], r["compute_dtype"], r["output_dtype"]
            ) != ("float32", "float32", "float64", "float64")
            if r["status"] == "PASS" and (wrong_precision or r["alg_resolved"] != r["alg"]
                                          or not positive(r["ms"])):
                stats["invalid_pass"] += 1
            if (key[1] == "float64" and r["vendor_backend"] == "cupy_cusparse"
                    and r["vendor_status"] == "PASS" and positive(r["vendor_ms"])):
                fp64.add(key[0])
    stats["missing"] = len(pending)
    report = dict(stats, all_pass=(stats["PASS"] == stats["expected"] and not any(
        stats[k] for k in ("invalid_pass", "truncated", "duplicate_or_unexpected"))))
    if "float64" in types and op == "non":
        report["cusparse_fp64_valid_matrices"] = len(fp64)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_dir", type=Path)
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--suite", choices=("regular", "mixed", "both"), default="both")
    parser.add_argument("--real-only", action="store_true", help=argparse.SUPPRESS)  # Already the default.
    parser.add_argument("--raw-only", action="store_true", help="Omit the non-Raw owner-selective TLE route")
    args = parser.parse_args()
    paths = sorted(args.matrix_dir.resolve().rglob("*.mtx"))
    if not paths or len({p.name for p in paths}) != len(paths):
        parser.error("need .mtx files with unique basenames")
    from flagsparse.sparse_operations import _spmv_csr_config as policy
    from flagsparse.sparse_operations._spmv_csr_kernels import prepare_w1_raw

    out = Path(os.environ["TRITON_CACHE_DIR"]).resolve().parent / "spmv_csr"
    out.mkdir(parents=True, exist_ok=False)
    plan = {op: select(policy, op, args.raw_only) for op in args.ops}
    groups = {"regular": REGULAR, "mixed": MIXED}
    if args.suite != "both":
        groups = {args.suite: groups[args.suite]}
    manifest = dict(matrices=list(map(str, paths)), algorithms=plan, groups=groups)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Results", out, "matrices", len(paths), "algorithms", plan, flush=True)
    raw, info = prepare_w1_raw(alpha=True)
    if "#define FLAGSPARSE_ALPHA_RAW 1" not in raw.code:
        raise RuntimeError("FlagTree did not load the Alpha CUDA source")
    print("CUDA Raw", info, flush=True)
    csv.field_size_limit(100_000_000)
    reports = {}
    for op, names in plan.items():
        for group, types in groups.items():
            output = out / group / op / "results.csv"
            output.parent.mkdir(parents=True)
            cmd = command(paths, op, names, group, types, output)
            print("+", shlex.join(cmd), flush=True)
            rc = subprocess.run(cmd).returncode
            try:
                report = audit(output, paths, op, names, types)
            except (OSError, csv.Error, KeyError, ValueError) as exc:
                report = dict(all_pass=False, audit_error=str(exc))
            report["exit_code"] = rc
            reports[f"{group}/{op}"] = report
            print(group, op, report, flush=True)
            (out / "summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return int(any(r["exit_code"] or not r["all_pass"] for r in reports.values()))


if __name__ == "__main__":
    sys.exit(main())
