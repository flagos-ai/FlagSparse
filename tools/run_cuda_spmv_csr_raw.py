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


def select(policy, op, raw_only=False, *, all_algorithms=False):
    specs = [policy.algorithm_spec(name) for name in policy.ALGORITHMS]
    raw = [s for s in specs if s.get("uses_tle_raw") and "cuda" in s["backends"]]
    if len(raw) < 13 or not set(policy.ALPHA_MODES).issubset(s["name"] for s in raw):
        raise RuntimeError("Expected all 13 CUDA Raw algorithms including the Alpha family")
    names = [s["name"] for s in raw if op in s["ops"]]
    if all_algorithms:
        selected = [s for s in specs if "cuda" in s["backends"] and op in s["ops"]]
        for spec in selected:
            missing = set(REGULAR + ("float16", "bfloat16")) - set(spec["value_dtypes"])
            if missing or any("int32" not in spec[k] for k in ("index_dtypes", "indptr_dtypes")):
                raise RuntimeError(f"{spec['name']} lacks real/int32 coverage for {op}: {missing}")
        return [s["name"] for s in selected]
    if not raw_only:
        names.append(policy.ALPHA_TLE_ALGORITHM)
    return names


def command(paths, op, names, group, types, output, *, cuda_public=False, rhs_seed=None):
    return [sys.executable, "tests/test_spmv_csr.py", *map(str, paths),
            "--ops", op, "--alg", ",".join(names),
            "--dtypes" if group == "regular" else "--type-combos", ",".join(types),
            "--index-dtypes", "int32", "--indptr-dtypes", "int32",
            "--warmup", "10", "--iters", "50", "--timing", "--perf-metrics",
            "--csv-csr", str(output)] + (["--cuda-csr-public"] if cuda_public else []) + (
                ["--cuda-csr-rhs-seed", str(rhs_seed)] if rhs_seed is not None else [])


def positive(value):
    try:
        return 0 < float(value) < math.inf
    except (TypeError, ValueError):
        return False


def audit(output, paths, op, names, types, *, cuda_public=False, raw_names=(), require_fp64=False,
          launch_mode=None):
    # The benchmark can exit zero with FAIL, SKIP or ERROR rows.
    pending = set(itertools.product((p.name for p in paths), types, names))
    stats = Counter(expected=len(pending))
    raw_names = set(raw_names).intersection(names)
    stats["raw_expected"] = len(paths) * len(types) * len(raw_names)
    stats["raw_pass"] = 0
    fp64 = set()
    cupy_fp64 = set()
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
            if cuda_public:
                if r["status"] == r.get("vendor_status") == "PASS" and positive(r.get("speedup_vs_vendor")):
                    stats["verified_vendor_pairs"] += 1
                elif positive(r.get("speedup_vs_vendor")):
                    stats["unverified_speedup"] += 1
                if key[1] == "float64" and r.get("cupy_fp64_status") == "PASS" and positive(r.get("cupy_fp64_ms")):
                    cupy_fp64.add(key[0])
                if r.get("legacy_internal_status") in ("PASS", "FAIL", "ERROR"):
                    stats["legacy_internal_" + r["legacy_internal_status"]] += 1
                if launch_mode is not None and r["status"] in ("PASS", "FAIL") and r.get("cuda_launch_mode") != launch_mode:
                    stats["wrong_launch_mode"] += 1
                for field in ("cuda_launch_hits", "cuda_prebound_hits", "cuda_stage_hits", "cuda_launch_fallbacks"):
                    if positive(r.get(field)):
                        stats[field + "_rows"] += 1
            wrong_precision = key[1] == FP32_FP64 and (
                r["a_dtype"], r["rhs_dtype"], r["compute_dtype"], r["output_dtype"]
            ) != ("float32", "float32", "float64", "float64")
            wrong_boundary = cuda_public and (
                r.get("event_time_boundary") != "outer_event_public_prepared_run"
                or r.get("output_reused", "").lower() not in ("true", "1")
                or not positive(r.get("host_submit_ms")))
            missing_raw_identity = cuda_public and key[2] in raw_names and (
                len(r.get("raw_cache_key", "")) != 64 or len(r.get("raw_compiled_source_sha256", "")) != 64)
            if r["status"] == "PASS":
                if (wrong_precision or wrong_boundary or missing_raw_identity
                        or r["alg_resolved"] != r["alg"] or not positive(r["ms"])):
                    stats["invalid_pass"] += 1
                elif key[2] in raw_names:
                    stats["raw_pass"] += 1
            if (key[1] == "float64" and r["vendor_backend"] == ("cusparse" if cuda_public else "cupy_cusparse")
                    and r["vendor_status"] == "PASS" and positive(r["vendor_ms"])
                    and (not cuda_public or (r.get("vendor_compute_dtype") == "float64"
                         and positive(r.get("vendor_host_submit_ms"))))):
                fp64.add(key[0])
    stats["missing"] = len(pending)
    report = dict(stats, all_pass=(stats["PASS"] == stats["expected"] and not any(
        stats[k] for k in ("invalid_pass", "truncated", "duplicate_or_unexpected",
                           "unverified_speedup", "wrong_launch_mode"))))
    if "float64" in types and op == "non":
        report["cusparse_fp64_valid_matrices"] = len(fp64)
        if cuda_public:
            report["cupy_fp64_valid_matrices"] = len(cupy_fp64)
        if require_fp64 and len(fp64) != len(paths):
            report["missing_cusparse_fp64"] = sorted({p.name for p in paths} - fp64)
            report["all_pass"] = False
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_dir", type=Path)
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--suite", choices=("regular", "mixed", "both"), default="both")
    parser.add_argument("--real-only", action="store_true", help=argparse.SUPPRESS)  # Already the default.
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--raw-only", action="store_true", help="Omit the non-Raw owner-selective TLE route")
    modes.add_argument("--all-algorithms", action="store_true", help="Require every real CUDA algorithm for each op")
    parser.add_argument("--cuda-csr-public", action="store_true", help="Align public event windows and use native cuSPARSE")
    parser.add_argument("--cuda-csr-rhs-seed", type=int, help="Round a shared CPU FP64 random RHS to each input dtype")
    parser.add_argument("--output-dir", type=Path, help="New directory for this invocation")
    args = parser.parse_args()
    if args.cuda_csr_rhs_seed is not None and not args.cuda_csr_public:
        parser.error("--cuda-csr-rhs-seed requires --cuda-csr-public")
    paths = sorted(args.matrix_dir.resolve().rglob("*.mtx"))
    if not paths or len({p.name for p in paths}) != len(paths):
        parser.error("need .mtx files with unique basenames")
    from flagsparse.sparse_operations import _spmv_csr_config as policy
    from flagsparse.sparse_operations._spmv_csr_kernels import prepare_w1_raw

    out = args.output_dir or Path(os.environ["TRITON_CACHE_DIR"]).resolve().parent / "spmv_csr"
    out.mkdir(parents=True, exist_ok=False)
    plan = {op: select(policy, op, args.raw_only, all_algorithms=args.all_algorithms) for op in args.ops}
    raw_plan = {op: select(policy, op, raw_only=True) for op in args.ops}
    groups = {"regular": REGULAR, "mixed": MIXED}
    if args.suite != "both":
        groups = {args.suite: groups[args.suite]}
    manifest = dict(matrices=list(map(str, paths)), algorithms=plan, raw_algorithms=raw_plan,
                    groups=groups, cuda_csr_public=args.cuda_csr_public)
    if args.cuda_csr_public:
        manifest.update(cuda_launch_mode=os.environ.get("FLAGSPARSE_CUDA_CSR_LAUNCH", "jit"),
                        cuda_rhs_seed=args.cuda_csr_rhs_seed, warmup=10, iters=50,
                        cuda_launch_count_scope="first_run_warmup_and_event_samples",
                        comparison="speedup_vs_vendor requires both PASS; strict_speedup_vs_vendor also matches compute dtype")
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
            cmd = command(paths, op, names, group, types, output, cuda_public=args.cuda_csr_public,
                          rhs_seed=args.cuda_csr_rhs_seed)
            print("+", shlex.join(cmd), flush=True)
            rc = subprocess.run(cmd).returncode
            try:
                report = audit(output, paths, op, names, types, cuda_public=args.cuda_csr_public,
                               raw_names=raw_plan[op], require_fp64=args.cuda_csr_public,
                               launch_mode=manifest.get("cuda_launch_mode"))
            except (OSError, csv.Error, KeyError, ValueError) as exc:
                report = dict(all_pass=False, audit_error=str(exc))
            report["exit_code"] = rc
            reports[f"{group}/{op}"] = report
            print(group, op, report, flush=True)
            (out / "summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return int(any(r["exit_code"] or not r["all_pass"] for r in reports.values()))


if __name__ == "__main__":
    sys.exit(main())
