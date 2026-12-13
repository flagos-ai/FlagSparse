# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the shared non-Raw CSR accuracy gates, then benchmark and capture hipprof."""

import argparse
import csv
import json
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
    "spmv": ("test_spmv_csr_nonraw_native_contract", "test_spmv_csr_alpha_csr_native",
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


def benchmark(folder, gpu, group, op, alg, matrix):
    name = f"{group}_{alg}"
    output = folder / (name + ".csv")
    options = ["--op", "non", "--dense-cols", "64"] if op == "spmm" else ["--ops", "non"]
    if group == "regular":
        options += ["--dtype", "float32,float64"]
    else:
        options += ["--type-combos", "float16:float16:float16,float16:float16:float32,"
                    "bfloat16:bfloat16:bfloat16,bfloat16:bfloat16:float32"]
    invoke(folder, gpu, name, f"tests/test_{op}_csr.py", [
        matrix, "--alg", alg, "--exclude-raw", "--index-dtype", "int32", *options,
        "--perf-metrics", "--warmup", "10", "--iters", "50", "--csv", output,
        "--profile", "hipprof", "--profile-iters", "3", "--profile-timeout", "600",
    ])
    with output.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = 2 if group == "regular" else 4
    if len(rows) != expected or any(r["status"] != "PASS" or r.get("vendor_status") in ("ERROR", "FAIL")
                                    or not r.get("gpu_logical_gbs") for r in rows):
        raise RuntimeError(f"benchmark or vendor error, see {output.name}")
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob(name + "_profiles/*/summary.json")]
    good = sum(all(r["tools"].get(t, {}).get("status") == "PROFILE_OK"
                   for t in ("hipprof_trace", "hipprof_pmc")) for r in reports)
    if len(reports) != expected or good != expected:
        raise RuntimeError(f"trace+PMC verified={good}/{expected}, see {name}_profiles and {name}.log")
    return f"{name} benchmark+trace+PMC={good}/{expected}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regular", type=int, default=0)
    parser.add_argument("--mixed", type=int, default=1)
    parser.add_argument("--ops", nargs="+", choices=tuple(ALGORITHMS), default=list(ALGORITHMS))
    parser.add_argument("--matrix", type=Path, help="one real-valued MatrixMarket file (default: generated calibration)")
    args = parser.parse_args()
    if not Path("tools/run_hip_tests.sbatch").is_file():
        parser.error("run from the FlagSparse repository root")
    if args.regular == args.mixed or min(args.regular, args.mixed) < 0:
        parser.error("choose two distinct nonnegative logical device IDs")
    if args.matrix and (args.matrix.suffix.lower() != ".mtx" or not args.matrix.is_file()):
        parser.error("--matrix requires one .mtx file")
    folder = Path.cwd() / f"hcu_profile_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    folder.mkdir()
    print(f"Results: {folder}", flush=True)
    matrix = args.matrix.resolve() if args.matrix else folder / "calibration.mtx"
    if not args.matrix:
        make_input(matrix)
    failed = False
    lanes = {"regular": args.regular, "mixed": args.mixed}
    with ThreadPoolExecutor(max_workers=2) as pool, (folder / "summary.txt").open("w", encoding="utf-8") as summary:
        def pair(task, op, argument, *extra):
            jobs = {group: pool.submit(task, folder, gpu, group, op, argument, *extra)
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
        for mode in ("quick", "normal"):
            for op in ops.copy():
                if not pair(accuracy, op, mode):
                    failed = True
                    ops.remove(op)
        for op in ops:
            for alg in ALGORITHMS[op]:
                if not pair(benchmark, op, alg, matrix):
                    failed = True
    print(f"Results: {folder}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
