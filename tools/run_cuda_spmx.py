"""Single-GPU CUDA SpMV/SpMM checks. Use as --entry in run_cuda_tests.sbatch."""
import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET


OPERATORS = ("spmv_csr", "spmv_coo", "spmv_csc", "spmm_csr", "spmm_coo", "spmm_csc")
REGULAR = ("float32", "float64", "complex64", "complex128")
MIXED = tuple(f"{t}:{t}:{out}" for t in ("float16", "bfloat16") for out in (t, "float32"))
S128 = dict(rows_per_program=64, short_row_threshold=128, block_nnz=128,
            producer_num_warps=2, num_warps=4, num_stages=1, workspace_limit_bytes=268435456)


def run(arguments):
    command = [sys.executable, *map(str, arguments)]
    print("+", shlex.join(command), flush=True)
    return subprocess.run(command).returncode


def accuracy(operator, out):
    gate = operator is None
    if gate:
        import scipy.io  # Required by the matrix benchmarks.
        from flagsparse.sparse_operations._spmv_csr_kernels import prepare_w1_raw

        raw, env = prepare_w1_raw(alpha=True)
        if "#define FLAGSPARSE_ALPHA_RAW 1" not in raw.code:
            raise RuntimeError("FlagTree did not load the Alpha CUDA translation unit")
        print("CUDA Raw:", env, flush=True)
        tests = ["tests/pytest/test_spmv_csr_accuracy.py::test_spmv_csr_alpha_csr_native",
                 "tests/pytest/test_spmx_timing_gpu_accuracy.py"]
    else:
        tests = [f"tests/pytest/test_{operator}_accuracy.py"]
        if operator in ("spmv_csr", "spmm_csr"):
            tests.append(f"tests/pytest/test_{operator}_fp32_fp64.py")
        if operator == "spmm_csr":
            tests.append("tests/pytest/test_spmm_csr_opt_alg2_accuracy.py")
    report = out / "accuracy.xml"
    rc = run(["-m", "pytest", *tests, "-o", "addopts=", "-o", "junit_family=legacy",
              "-q", "-ra", "--tb=short", "--mode", "quick" if gate else "normal",
              "--require-flagtree", f"--junitxml={report}"])
    if rc:
        return rc
    cases = ET.parse(report).findall(".//testcase")
    passed = [c for c in cases if c.find("skipped") is None]
    # Full suites also contain tests restricted to HIP/HCU or extra devices.
    for case in cases:
        if case.find("skipped") is not None and (gate or "test_spmv_csr_alpha_csr_" in case.get("name", "")):
            print("Required CUDA case skipped:", case.get("name"))
            return 1
    if not passed or any(not any(Path(t.split("::")[0]).stem in c.get("classname", "")
                                 for c in passed) for t in tests):
        print("Missing executed tests for a requested module")
        return 1
    return 0


def bench_types(operator, mixed, real_only=False):
    if not mixed:
        return REGULAR[:2] if real_only else REGULAR
    return ("float32:float32:float64", *MIXED) if operator.endswith("_csr") else MIXED


def bench_args(operator, paths, op, width, mixed, variant, output, extended=False, real_only=False):
    args = [f"tests/test_{operator}.py", *paths, "--index-dtypes", "int32",
            "--warmup", "10", "--iters", "50", "--timing", "--perf-metrics", "--ops", op,
            f"--csv-{operator[-3:]}", output]
    args += ["--type-combos" if mixed else "--dtypes", ",".join(bench_types(operator, mixed, real_only))]
    if mixed or operator.endswith("_csr"):
        args += ["--indptr-dtypes", "int32"]
    if operator.startswith("spmm"):
        args += ["--layout", "all" if extended else "row", "--dense-cols", str(width)]
        if mixed or operator == "spmm_csr":
            args += ["--op-b", "non,trans,conj" if extended and operator == "spmm_csr" else "non"]
    if variant == "S128":
        args += ["--alg", "csr_short_rowqueue_vector", "--config", json.dumps(S128)]
    else:
        args += ["--alg", "compare"]
    return args


def audit(path, names, dtypes, op, required, *, width=None, extended=False, csr=False):
    csv.field_size_limit(100_000_000)
    counts = Counter()
    passed = defaultdict(set)
    observed = defaultdict(set)
    structures = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if None in row or None in row.values():
                counts["TRUNCATED"] += 1
                continue
            status = row["status"].upper()
            counts[status] += 1
            if status != "PASS":
                continue
            name = Path(row["matrix"]).name
            dtype = (row.get("type_combo") or row.get("dtype") or row.get("value_dtype")).replace("torch.", "")
            alg = row.get("alg_resolved") or row.get("alg")
            if not alg or not 0 < float(row["ms"]) < math.inf:
                counts["BAD_SAMPLE"] += 1
                continue
            key = (name, dtype, row.get("op_a") or row["op"], row.get("op_b") or "non",
                   row.get("layout") or "row", row.get("dense_cols") or "1")
            if alg in passed[key]:
                counts["DUPLICATE"] += 1
            passed[key].add(alg)
            observed[key[1:]].add(alg)
            shape = (row.get("m") or row.get("n_rows"), row.get("n") or row.get("n_cols"), row.get("nnz"))
            if all(shape):
                structures[name].add(shape)
    # A truncated final matrix may have PASS rows for only part of the sweep.
    layouts = ("row", "col") if extended and width else ("row",)
    op_bs = ("non", "trans", "conj") if extended and width and csr else ("non",)
    for name, dtype, op_b, layout in itertools.product(sorted(names), dtypes, op_bs, layouts):
        group = (dtype, op, op_b, layout, str(width or 1))
        algorithms = passed.get((name, *group), set())
        missing = (required | observed[group]) - algorithms
        if not algorithms or missing:
            counts["MISSING_COVERAGE"] += 1
            if counts["MISSING_COVERAGE"] <= 3:
                print("Missing PASS:", name, group, sorted(missing))
    print(path, dict(counts), flush=True)
    return bool(counts["PASS"]) and not (set(counts) - {"PASS"}), structures


def bench(args, out):
    paths = sorted(args.matrix_dir.resolve().rglob("*.mtx"))
    names = {p.name for p in paths}
    if not paths or len(names) != len(paths):
        raise ValueError("Need .mtx files with unique basenames to match all six CSV formats")
    op, operator = args.op, args.operator
    variants = ["compare"]
    required = set()
    if operator == "spmv_csr":
        from flagsparse.sparse_operations import _spmv_csr_config as policy
        required = {a for a in policy.ALPHA_ALGORITHMS if op in policy.algorithm_spec(a)["ops"]}
        if op == "non":
            variants.append("S128")
    (out / "inputs.txt").write_text("".join(f"{p}\n" for p in paths), encoding="utf-8")
    failed = False
    shapes = defaultdict(set)
    suites = {"both": (False, True), "regular": (False,), "mixed": (True,)}
    for variant, mixed in itertools.product(variants, suites[args.suite]):
        file = out / ("mixed" if mixed else "regular") / operator / variant / "results.csv"
        file.parent.mkdir(parents=True, exist_ok=True)
        rc = run(bench_args(operator, paths, op, args.dense_cols, mixed, variant, file,
                            args.extended, args.real_only))
        try:
            ok, structures = audit(file, names, bench_types(operator, mixed, args.real_only), op,
                                   required if variant == "compare" else {"csr_short_rowqueue_vector"},
                                   width=args.dense_cols if operator.startswith("spmm") else None,
                                   extended=args.extended, csr=operator == "spmm_csr")
            for name, values in structures.items():
                shapes[name].update(values)
            failed |= bool(rc) or not ok
        except (OSError, csv.Error, KeyError, TypeError, ValueError, AttributeError) as exc:
            print("CSV audit failed:", file, exc, flush=True)
            failed = True
    unequal = sorted(name for name, values in shapes.items() if len(values) > 1)
    (out / "exclude_shape_or_nnz.txt").write_text("".join(f"{s}\n" for s in unequal), encoding="utf-8")
    print("Exclude from matched speedups (different shape or nnz):", unequal)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("gate")
    sub.add_parser("accuracy").add_argument("operator", choices=OPERATORS)
    perf = sub.add_parser("bench")
    perf.add_argument("operator", choices=OPERATORS)
    perf.add_argument("matrix_dir", type=Path)
    perf.add_argument("--op", choices=("non", "trans", "conj"), required=True)
    perf.add_argument("--suite", choices=("regular", "mixed", "both"), default="both")
    perf.add_argument("--real-only", action="store_true", help="Skip complex64 and complex128")
    perf.add_argument("--dense-cols", type=int, default=32)
    perf.add_argument("--extended", action="store_true",
                      help="Both SpMM layouts and all CSR op-B values supported in both precision suites")
    args = parser.parse_args()
    out = Path(os.environ["TRITON_CACHE_DIR"]).resolve().parent / "spmx"
    out.mkdir(parents=True, exist_ok=False)
    if args.stage == "bench":
        return bench(args, out)
    return accuracy(getattr(args, "operator", None), out)


if __name__ == "__main__":
    sys.exit(main())
