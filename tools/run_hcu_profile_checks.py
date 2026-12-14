# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the shared non-Raw CSR accuracy gates, then benchmark and capture hipprof."""

import argparse
import csv
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


ALGORITHMS = {
    "spmv": ("csr_owner_state_stream_atomic", "csr_rowboundary_stream_reduce", "csr_owner_selective_tle_atomic"),
    "spmm": ("csr_shared_multipanel",),
}
CASES = {
    "spmv": ("test_spmv_csr_hcu_prepared_submission", "test_spmv_csr_nonraw_native_contract", "test_spmv_csr_alpha_csr_native",
             "test_spmv_csr_alpha_hcu_wave64", "test_spmv_csr_alpha_csr_variants"),
    "spmm": ("test_spmm_csr_nonraw_multipanel",),
}


def make_input(path):
    """Reproducible mid-size calibration matrix, not a performance corpus."""
    import random
    rng = random.Random(2026)
    rows = 32768
    counts = rng.choices([0, 4, 16, 33, 65, 257], weights=[10, 35, 35, 12, 7, 1], k=rows)
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"%%MatrixMarket matrix coordinate real general\n{rows} {rows} {sum(counts)}\n")
        for row, count in enumerate(counts, 1):
            for column in sorted(rng.sample(range(1, rows + 1), count)):
                value = "0.0625" if rng.getrandbits(1) else "-0.0625"
                stream.write(f"{row} {column} {value}\n")


def invoke(folder, gpu, name, entry, args):
    log = folder / (name + ".log")
    command = ["bash", "tools/run_hip_tests.sbatch", "--repo", str(Path.cwd()), "--python", sys.executable,
               "--gpus", str(gpu), "--entry", entry, "--", *map(str, args)]
    with log.open("w", encoding="utf-8") as stream:
        rc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f"exit={rc}, see {log.name}")


def accuracy(folder, gpu, group, op, mode):
    name = f"{op}_{group}_{mode}"
    xml = folder / (name + ".xml")
    nodes = [f"tests/pytest/test_{op}_csr_accuracy.py::{case}" for case in CASES[op]]
    invoke(folder, gpu, name, "pytest", [
        *nodes, "--mode", mode, "-m", "not tle_raw", "-k", group, "-q", "-ra", "--tb=long",
        "--record", "json", "--output", folder / (name + ".json"), "--junitxml", xml, "-o", "junit_family=xunit1",
    ])
    cases = list(ET.parse(xml).iter("testcase"))
    bad = sum(any(c.find(tag) is not None for tag in ("error", "failure", "skipped")) for c in cases)
    if not cases or bad:
        raise RuntimeError(f"{len(cases)} cases, {bad} failed/skipped, see {name}.log")
    return f"{name} passed={len(cases)}"


def benchmark(folder, gpu, group, op, alg, matrix, skip_mixed_vendor=False, dispatch=False, pmc_mode="full"):
    name = f"{group}_{alg}"
    output = folder / (name + ".csv")
    options = ["--op", "non", "--dense-cols", "64"] if op == "spmm" else ["--ops", "non"]
    if group == "regular":
        options += ["--dtype", "float32,float64"]
    else:
        options += ["--type-combos", "float16:float16:float16,float16:float16:float32,"
                    "bfloat16:bfloat16:bfloat16,bfloat16:bfloat16:float32"]
        if skip_mixed_vendor:
            options.append("--no-vendor")
    if dispatch:
        options.append("--hcu-dispatch")
    if pmc_mode == "probe" and (group != "regular" or alg != "csr_rowboundary_stream_reduce"):
        pmc_mode = "off"
    options += ["--hipprof-pmc", pmc_mode]
    invoke(folder, gpu, name, f"tests/test_{op}_csr.py", [
        matrix, "--alg", alg, "--exclude-raw", "--index-dtype", "int32", *options,
        "--perf-metrics", "--warmup", "10", "--iters", "50", "--csv", output,
        "--profile", "hipprof", "--profile-iters", "3", "--profile-timeout", "600",
    ])
    with output.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = 2 if group == "regular" else 4
    passed = sum(r["status"] == "PASS" and bool(r.get("gpu_logical_gbs")) for r in rows)
    vendor_errors = sum(r.get("vendor_status") in ("ERROR", "FAIL") for r in rows)
    vendor_passed = sum(r.get("vendor_status") == "PASS" or
                        (op == "spmm" and group == "regular" and r.get("cusparse_ms") not in (None, "", "N/A"))
                        for r in rows)
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob(name + "_profiles/*/summary.json")]
    trace = sum(r["tools"].get("hipprof_trace", {}).get("status") == "PROFILE_OK" for r in reports)
    counters = [v for r in reports for k, v in r["tools"].items() if k.startswith("hipprof_pmc")]
    pmc = sum(v["status"] == "PROFILE_OK" for v in counters)
    pmc_label = {"off": "off", "full": f"{pmc}/{expected}", "probe": f"probe({pmc}/4)",
                 "all": f"{pmc}/{3 * expected}"}[pmc_mode]
    if counters:
        write_pmc_csv(folder / (name + ".pmc.csv"), reports)
    vendor = "disabled" if group == "mixed" and skip_mixed_vendor else f"{vendor_passed}/{expected} errors={vendor_errors}"
    message = f"{name} benchmark={passed}/{expected} vendor={vendor} trace={trace}/{expected} PMC={pmc_label}"
    failed = vendor_errors or any(n != expected for n in (len(rows), passed, len(reports), trace))
    if op == "spmv":
        public = sum(r.get("event_time_boundary") == "outer_event_public_prepared_run"
                     and r.get("output_reused") == "True" for r in rows)
        message += f" public={public}/{expected}"
        failed |= public != expected or (group == "regular" and vendor_passed != expected)
    if dispatch:
        studies = [r["tools"].get("hcu_dispatch", {}) for r in reports]
        complete = sum(s.get("status") == "PROFILE_OK" for s in studies)
        graphs = sum(s.get("measurements", {}).get("graph_status") == "verified" for s in studies)
        message += f" dispatch={complete}/{expected} graph_verified={graphs}/{expected}"
        failed |= complete != expected
        if group == "regular":
            vendors = [r["tools"].get("hipsparse_dispatch", {}) for r in reports]
            paired = sum(s.get("status") == "PROFILE_OK" for s in vendors)
            replayed = sum(s.get("measurements", {}).get("graph_status") == "verified" for s in vendors)
            message += f" hipSPARSE_dispatch={paired}/{expected} hipSPARSE_graph={replayed}/{expected}"
            failed |= vendor_passed != expected or paired != expected
        write_dispatch_csv(folder / (name + ".dispatch.csv"), reports)
    if pmc_mode == "probe":
        failed |= len(counters) != 4 or any(v.get("exit_code") != 0 or not v.get("worker_diagnostics") for v in counters)
    elif pmc_mode == "full":
        failed |= pmc != expected
    elif pmc_mode == "all":
        required = {"hipprof_pmc": "L2CacheHit", "hipprof_pmc_read": "SizeOfL2Read",
                    "hipprof_pmc_write": "SizeOfL2Write"}
        failed |= pmc != 3 * expected or any(
            not any(metric in row for row in report["tools"].get(tool, {}).get("target_counters", []))
            for report in reports for tool, metric in required.items())
    if failed:
        raise RuntimeError(f"{message}, see {name}.log and {name}_profiles")
    return message


def write_pmc_csv(path, reports):
    rows = []
    for report in reports:
        for tool, info in report["tools"].items():
            for record in info.get("target_counters", []):
                case = report["identity"]["case"]
                rows.append(dict(case_id=report["case_id"], alg=case["alg"], dtype=case["dtype"],
                                 output_dtype=report["resolved_metadata"].get("output_dtype"),
                                 pass_name=tool, **record))
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def _paired_speedup(ours, vendor, mode):
    if mode.startswith("graph") and any(s.get("graph_status") != "verified" for s in (ours, vendor)):
        return None
    a, b = ours.get(mode, {}), vendor.get(mode, {})
    if any(a.get(k) is None or a[k] != b.get(k) for k in ("batch", "warmup", "repeats")):
        return None
    if not all(isinstance(t, (float, int)) and math.isfinite(t) and t > 0
               for t in (a.get("event_us"), b.get("event_us"))):
        return None
    return b["event_us"] / a["event_us"]


def write_dispatch_csv(path, reports):
    """Keep batch diagnostics separate from single-call benchmark and vendor timings."""
    paired_modes = ("single", "public", "graph_single", "graph")
    modes = (*paired_modes, "public_allocating", "generic", "route")
    metrics = ("submit_us", "event_us", "wall_us")
    fields = ["case_id", "dtype", "output_dtype", "graph_status", "graph_reason", "trace_kernel_us"]
    fields.extend(f"{mode}_{metric}" for mode in modes for metric in metrics)
    fields += ["compute_dtype", "vendor_compute_dtype", "comparison_reason", "vendor_graph_status",
               "vendor_graph_reason"]
    fields.extend(f"vendor_{mode}_{metric}" for mode in paired_modes for metric in metrics)
    fields.extend(f"{mode}_speedup" for mode in paired_modes)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for report in sorted(reports, key=lambda r: r["case_id"]):
            tools = report["tools"]
            study = tools.get("hcu_dispatch", {}).get("measurements", {})
            row = dict(case_id=report["case_id"], dtype=report["identity"]["case"]["dtype"],
                       output_dtype=report.get("resolved_metadata", {}).get("output_dtype"),
                       graph_status=study.get("graph_status", "missing"),
                       graph_reason=study.get("graph_reason") or study.get("reason"))
            record = tools.get("hipprof_trace", {}).get("first_target_record", {})
            if isinstance(record, dict) and record.get("calls") and record.get("total_duration_ns"):
                row["trace_kernel_us"] = record["total_duration_ns"] / (1000 * record["calls"])
            for mode in modes:
                for metric in metrics:
                    row[f"{mode}_{metric}"] = study.get(mode, {}).get(metric)
            vendor = tools.get("hipsparse_dispatch", {}).get("measurements", {})
            row.update(compute_dtype=report.get("resolved_metadata", {}).get("compute_dtype"),
                       vendor_compute_dtype=row["dtype"] if vendor else None,
                       vendor_graph_status=vendor.get("graph_status"),
                       vendor_graph_reason=vendor.get("graph_reason") or vendor.get("reason"))
            for mode in paired_modes:
                for metric in metrics:
                    row[f"vendor_{mode}_{metric}"] = vendor.get(mode, {}).get(metric)
            if not all(tools.get(k, {}).get("status") == "PROFILE_OK" for k in ("hcu_dispatch", "hipsparse_dispatch")):
                row["comparison_reason"] = "no validated pair"
            elif not row["compute_dtype"] or row["compute_dtype"] != row["vendor_compute_dtype"]:
                row["comparison_reason"] = "compute dtype mismatch"
            else:
                for mode in paired_modes:
                    row[f"{mode}_speedup"] = _paired_speedup(study, vendor, mode)
            writer.writerow(row)


def matrix_inputs(root):
    """Keep real coordinate inputs only. The real loader drops imaginary parts."""
    paths = (sorted(p for p in root.rglob("*") if p.suffix.lower() == ".mtx" and p.is_file())
             if root.is_dir() else [root])
    for path in paths:
        try:
            with path.open("rb") as stream:
                header = stream.readline(1024).lower().split()
            if (len(header) == 5 and header[:3] == [b"%%matrixmarket", b"matrix", b"coordinate"]
                    and header[3] in (b"real", b"integer", b"pattern")):
                yield path, ""
            else:
                yield path, "requires real, integer or pattern coordinate MatrixMarket data"
        except OSError as exc:
            yield path, str(exc)


def collect_performance(folder, writer):
    for group in ("regular", "mixed"):
        for alg in ALGORITHMS["spmv"]:
            path = folder / f"{group}_{alg}.csv"
            if path.exists():
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    for row in csv.DictReader(stream):
                        writer.writerow(dict(row, folder=folder.name, group=group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regular", type=int, default=0)
    parser.add_argument("--mixed", type=int, default=1)
    parser.add_argument("--hcu-dispatch", action="store_true", help="study SpMV host submission and graph replay")
    parser.add_argument("--pmc-mode", choices=("full", "all", "probe", "off"), default="full",
                        help="all collects standard, read and write counters for each case. probe uses FP64 Rowboundary only")
    parser.add_argument("--benchmark-only", action="store_true",
                        help="skip quick/normal for previously validated kernels, keep per-matrix correctness checks")
    parser.add_argument("--skip-mixed-vendor", action="store_true",
                        help="retain mixed correctness, timing and hipprof but disable low-precision vendor probes")
    parser.add_argument("--ops", nargs="+", choices=tuple(ALGORITHMS), default=list(ALGORITHMS))
    parser.add_argument("--matrix", type=Path, help="one .mtx or a recursive SpMV matrix directory (default: calibration)")
    args = parser.parse_args()
    if args.hcu_dispatch and set(args.ops) != {"spmv"}:
        parser.error("--hcu-dispatch requires --ops spmv")
    if args.pmc_mode == "probe" and "spmv" not in args.ops:
        parser.error("--pmc-mode probe requires spmv")
    if not Path("tools/run_hip_tests.sbatch").is_file():
        parser.error("run from the FlagSparse repository root")
    if args.regular == args.mixed or min(args.regular, args.mixed) < 0:
        parser.error("choose two distinct nonnegative logical device IDs")
    dataset = args.matrix and args.matrix.is_dir()
    if dataset and set(args.ops) != {"spmv"}:
        parser.error("matrix directories require --ops spmv")
    if args.matrix and not dataset and (args.matrix.suffix.lower() != ".mtx" or not args.matrix.is_file()):
        parser.error("--matrix requires an existing .mtx file or directory")
    inputs = list(matrix_inputs(args.matrix.resolve())) if args.matrix else []
    if args.matrix and not inputs:
        parser.error("no .mtx files found")
    if not dataset and inputs and inputs[0][1]:
        parser.error(inputs[0][1])
    folder = Path.cwd() / f"hcu_profile_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    folder.mkdir()
    print(f"Results: {folder}", flush=True)
    if not args.matrix:
        matrix = folder / "calibration.mtx"
        make_input(matrix)
        inputs = [(matrix, "")]
    failed = False
    lanes = {"regular": args.regular, "mixed": args.mixed}
    with ThreadPoolExecutor(max_workers=2) as pool, (folder / "summary.txt").open("w", encoding="utf-8") as summary:
        def pair(task, op, argument, *extra, workdir=folder):
            jobs = {group: pool.submit(task, workdir, gpu, group, op, argument, *extra)
                    for group, gpu in lanes.items()}
            ok = True
            for group, job in jobs.items():
                try:
                    message = job.result()
                except Exception as exc:
                    ok = False
                    message = f"{op} {group} {argument} ERROR {exc}"
                print(message, flush=True)
                print(message, file=summary, flush=True)
            return ok

        ops = list(dict.fromkeys(args.ops))
        if args.benchmark_only:
            print("quick/normal skipped by --benchmark-only", file=summary, flush=True)
        for mode in (() if args.benchmark_only else ("quick", "normal")):
            for op in ops.copy():
                if not pair(accuracy, op, mode):
                    failed = True
                    ops.remove(op)
        def measure(matrix, workdir):
            ok = True
            for op in ops:
                for alg in ALGORITHMS[op]:
                    if not pair(benchmark, op, alg, matrix, args.skip_mixed_vendor, args.hcu_dispatch,
                                args.pmc_mode, workdir=workdir):
                        ok = False
            return ok

        if not dataset:
            failed |= not measure(inputs[0][0], folder)
        elif ops:
            fields = ("folder group matrix m n nnz alg dtype type_combo compute_dtype status reason "
                      "event_time_boundary output_reused ms gpu_ms prepared_run_ms gpu_logical_gbs "
                      "vendor_status vendor_compute_dtype vendor_ms speedup_vs_vendor comparison_reason").split()
            with (folder / "matrices.csv").open("w", newline="", encoding="utf-8") as index, \
                    (folder / "performance.csv").open("w", newline="", encoding="utf-8") as perf:
                manifest = csv.writer(index)
                manifest.writerow(["matrix", "folder", "status", "reason"])
                writer = csv.DictWriter(perf, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                tested = 0
                for i, (matrix, reason) in enumerate(inputs, 1):
                    if reason:
                        manifest.writerow([matrix, "", "SKIP", reason])
                    else:
                        tested += 1
                        workdir = folder / f"matrix_{i:05d}"
                        workdir.mkdir()
                        print(workdir.name, matrix, file=summary, flush=True)
                        ok = measure(matrix, workdir)
                        failed |= not ok
                        collect_performance(workdir, writer)
                        manifest.writerow([matrix, workdir.name, "PASS" if ok else "FAIL", "" if ok else "see summary.txt"])
                        perf.flush()
                    index.flush()
                print(f"Tested {tested}/{len(inputs)} matrices; see matrices.csv", flush=True)
                failed |= not tested
    print(f"Results: {folder}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
