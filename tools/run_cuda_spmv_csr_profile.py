"""CUDA CSR SpMV smoke and selected-matrix profiling via run_cuda_tests.sbatch."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

if __package__:
    from . import run_cuda_spmv_csr_raw as sweep
else:
    import run_cuda_spmv_csr_raw as sweep


SMOKE = ("csr_row_scalar_bound", "csr_alpha_scalar_raw")
KERNELS = {"csr_row_scalar_bound": "row_scalar_bound_kernel", "csr_alpha_scalar_raw": "portfolio_raw_kernel"}


def smoke(folder, args):
    """Use the same tiny CSR and compiled route for the check and the profiler replay."""
    import torch
    import flagsparse as fs
    from flagsparse.sparse_operations._spmv_csr_benchmark import measure_route
    from tests.benchmark_utils import profile_benchmark_case

    a = torch.tensor([1., 2., 3.], device="cuda")
    col = torch.tensor([0, 2, 1], dtype=torch.int32, device="cuda")
    ptr = torch.tensor([0, 2, 3], dtype=torch.int32, device="cuda")
    x = torch.tensor([1., 2., 3.], device="cuda")
    expected = torch.tensor([7., 6.], device="cuda")
    args.warmup = 2
    args.csv_csr = str(folder / "smoke.csv")
    fields = ["matrix", "dtype", "op", "alg", "alg_resolved", "status", "ms", "gpu_ms", "process_cpu_ms"]
    with open(args.csv_csr, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for alg in SMOKE:
            print("[RUN]", alg, flush=True)
            raw = alg == "csr_alpha_scalar_raw"
            if raw and not Path(os.environ["FLAGSPARSE_LLVM_ENV"]).is_file():
                raise FileNotFoundError(os.environ["FLAGSPARSE_LLVM_ENV"])
            prepared = fs.prepare_spmv_csr(a, col, ptr, (2, 3), alg=alg, op="non")
            if raw:
                info = prepared.compiler_environment
                print("Clang", info["raw_compiler"], info["raw_compiler_version"], info["raw_compiler_flags"])
                if "-emit-llvm" not in info["raw_compiler_flags"]:
                    raise RuntimeError("Expected Clang LLVM IR compilation")
                (folder / "compiler.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
            y, meta = measure_route(prepared, x, warmup=args.warmup, iters=3)
            torch.cuda.synchronize()
            if meta["alg_resolved"] != alg or meta.get("uses_tle_raw", False) != raw:
                raise RuntimeError(f"Unexpected algorithm or Raw path: {meta}")
            torch.testing.assert_close(y, expected, rtol=0, atol=0)
            print("[PASS]", alg, y.tolist(), flush=True)
            row = dict(meta, matrix="tiny", dtype="float32", op="non", alg=alg, status="PASS",
                       index_dtype="int32", indptr_dtype="int32")
            writer.writerow(row)
            stream.flush()
            profile_benchmark_case("spmv_csr", args, row, (a, col, ptr), x, (2, 3), None, out=y)


def captured(tool, info, folder, alg, iters=1):
    """An empty report/export must not turn a zero exit code into a successful probe."""
    status = info.get("status", "MISSING")
    if status != "PROFILE_OK":
        return status
    prefix = "nsys_stats_cuda_gpu_kern_sum" if tool == "nsys" else "ncu_metrics"
    report = folder / f"{tool}.{tool}-rep"
    if not report.is_file() or not report.stat().st_size:
        return "MISSING_REPORT"
    kernel = KERNELS.get(alg, "")
    for path in folder.glob(prefix + "*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            column = "Name" if tool == "nsys" else "Kernel Name"
            header = next((row for row in rows if column in row), None)
            if header is None:
                continue
            index = header.index(column)
            for row in rows:
                if len(row) <= index or not row[index].strip() or kernel not in row[index]:
                    continue
                if tool == "nsys":
                    if "Instances" not in header or len(row) <= header.index("Instances"):
                        continue
                    count = row[header.index("Instances")]
                    if not count.isdigit() or int(count) < iters:
                        continue
                elif "ID" not in header or len(row) <= header.index("ID") or not row[header.index("ID")].isdigit():
                    continue
                return "PROFILE_OK"
    return "NO_KERNEL_DATA"


def summarize(folder, expected, profile, iters=1):
    tools = ("nsys", "ncu") if profile == "both" else (profile,)
    seen = Counter()
    passed = True
    partial = False
    fields = ("matrix", "precision", "alg", "status", "ms", "out_reused", "nsys", "ncu",
              "diagnostics", "warnings", "reason", "summary")
    with (folder / "overview.csv").open("w", newline="", encoding="utf-8") as stream, \
            (folder / "kernels.csv").open("w", newline="", encoding="utf-8") as kernels:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        breakdown = csv.writer(kernels)
        breakdown.writerow(("matrix", "precision", "alg", "capture_iters", "kernel", "instances",
                            "total_ns", "avg_ns", "diagnostics", "summary"))
        for path in sorted(folder.glob("*_profiles/*/summary.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            case = data["identity"]["case"]
            alg = case["alg"]
            matrix = Path(case["matrix"]).name
            precision = case.get("type_combo") or case["dtype"]
            seen[matrix, precision, alg] += 1
            result = data["formal_result"]
            passed &= (result["status"] == "PASS" and case["alg_resolved"] == alg
                       and case["op"] == "non" and sweep.positive(result.get("ms")))
            statuses = {t: captured(t, data["tools"].get(t, {}), path.parent, alg, iters) for t in tools}
            for tool, status in statuses.items():
                if profile == "both" and tool == "ncu" and status == "PROFILE_UNAVAILABLE":
                    partial = True
                elif status != "PROFILE_OK":
                    passed = False
            trace = data["tools"].get("nsys", {})
            if statuses.get("nsys") == "PROFILE_OK":
                for stats in path.parent.glob("nsys_stats_cuda_gpu_kern_sum*.csv"):
                    with stats.open(encoding="utf-8-sig", newline="") as source:
                        for kernel in csv.DictReader(source):
                            if kernel.get("Name"):
                                breakdown.writerow((matrix, precision, alg, iters, kernel["Name"],
                                                    kernel.get("Instances"), kernel.get("Total Time (ns)"),
                                                    kernel.get("Avg (ns)"), trace.get("diagnostics_status"),
                                                    str(path.relative_to(folder))))
            writer.writerow(dict(matrix=matrix, precision=precision, alg=alg, status=result["status"],
                                 ms=result.get("ms"), out_reused=data["identity"]["out_reused"], **statuses,
                                 diagnostics=trace.get("diagnostics_status"), warnings=" | ".join(trace.get("warnings", ())),
                                 reason=data.get("reason"), summary=str(path.relative_to(folder))))
            print(matrix, precision, alg, result["status"], statuses, trace.get("diagnostics_status", ""))
    if seen != expected:
        print("Missing profiles", expected - seen, "Unexpected profiles", seen - expected)
        passed = False
    return "FAILED" if not passed else "PARTIAL" if partial else "PASS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, nargs="+", help="Explicit .mtx files. Omit for the built-in FP32 smoke.")
    parser.add_argument("--alg", nargs="+", help="Separate benchmark per algorithm (real matrices only)")
    parser.add_argument("--suite", choices=("regular", "mixed", "both"), help="Real matrices only")
    parser.add_argument("--cuda-csr-public", action="store_true", help="Use the full sweep's public timing boundary")
    parser.add_argument("--output-dir", type=Path, help="New directory for this invocation")
    parser.add_argument("--profile", choices=("nsys", "ncu", "both"), help="Default: both for smoke, nsys for real data")
    parser.add_argument("--profile-iters", type=int, default=3, choices=range(1, 11))
    args = parser.parse_args()
    args.profile = args.profile or ("nsys" if args.matrix else "both")
    args.profile_artifacts = True
    args.profile_timeout = 300
    args.profile_sync = "batched"
    if not args.matrix and (args.alg or args.suite or args.cuda_csr_public):
        parser.error("--alg, --suite and --cuda-csr-public require --matrix")
    if args.matrix and (len({p.name for p in args.matrix}) != len(args.matrix)
                        or any(p.suffix != ".mtx" or not p.is_file() for p in args.matrix)):
        parser.error("provide existing .mtx files with distinct names")
    folder = args.output_dir
    if folder is None:
        folder = Path(tempfile.mkdtemp(prefix="csr-profile-", dir=Path(os.environ["TRITON_CACHE_DIR"]).parent))
    else:
        folder.mkdir(parents=True, exist_ok=False)
    print("Profile results", folder, flush=True)
    # The A800 image also provides these tool directories outside some clean PATHs.
    # Prefer an explicit environment and never import the host's PATH.
    os.environ["PATH"] = os.pathsep.join((os.environ["PATH"], "/usr/local/cuda/bin", "/usr/local/bin"))
    for tool in ("nsys", "ncu"):
        print(tool, shutil.which(tool) or "unavailable in container")
    expected = Counter()
    csv.field_size_limit(100_000_000)
    ok = True
    if not args.matrix:
        os.environ["TRITON_CACHE_DIR"] = str(folder / "csr_cache")
        smoke(folder, args)
        expected.update(("tiny", "float32", alg) for alg in SMOKE)
    else:
        from flagsparse.sparse_operations import _spmv_csr_config as policy
        algs = args.alg or SMOKE
        if len(set(algs)) != len(algs) or any(alg not in policy.ALGORITHMS for alg in algs):
            parser.error("choose distinct, explicit registered CSR algorithms")
        for alg in algs:
            for group, types in (("regular", sweep.REGULAR), ("mixed", sweep.MIXED)):
                if args.suite not in (None, "both", group):
                    continue
                expected.update((p.name, t, alg) for p in args.matrix for t in types)
                output = folder / f"{group}_{alg}.csv"
                cmd = sweep.command(args.matrix, "non", [alg], group, types, output, cuda_public=args.cuda_csr_public)
                cmd += ["--no-vendor", "--profile", args.profile, "--profile-artifacts",
                        "--profile-iters", str(args.profile_iters)]
                rc = subprocess.run(cmd).returncode
                if rc or not output.exists() or not sweep.audit(
                        output, args.matrix, "non", [alg], types, cuda_public=args.cuda_csr_public)["all_pass"]:
                    print("Benchmark failed", output, rc)
                    ok = False
    status = summarize(folder, expected, args.profile, args.profile_iters)
    if args.cuda_csr_public and args.profile in ("nsys", "both"):
        if __package__:
            from . import cuda_spmv_nsys_summary
        else:
            import cuda_spmv_nsys_summary
        if any(folder.rglob("*.sqlite")):
            ok &= cuda_spmv_nsys_summary.main([str(folder), "--output", str(folder / "dispatch.csv")]) == 0
        else:
            print("No Nsight SQLite export for submission analysis")
            ok = False
    if not ok:
        status = "FAILED"
    print(f"[{status}] {folder / 'overview.csv'}")
    return int(status == "FAILED")


if __name__ == "__main__":
    raise SystemExit(main())
