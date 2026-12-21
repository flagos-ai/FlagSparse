# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""DTK hipprof capture checks. No torch dependency or device initialization."""

import csv
from contextlib import contextmanager
from functools import wraps
import json
import math
import os
import re
import shutil


def disable_worker_core_dumps():
    """Bound disk use in this isolated Linux worker only. Preserve the exit signal and logs."""
    if os.name == "posix":
        import resource
        _, hard = resource.getrlimit(resource.RLIMIT_CORE)
        resource.setrlimit(resource.RLIMIT_CORE, (0, hard))


def find_hipprof():
    if os.environ.get("HIPPROF_BIN"):
        return shutil.which(os.environ["HIPPROF_BIN"])
    return shutil.which("hipprof") or shutil.which("/opt/dtk/bin/hipprof")


@contextmanager
def track_spmv_launches(jit_type, names):
    """In the isolated HIP replay only, include routes without portfolio hooks."""
    original = jit_type.run

    @wraps(original)
    def run(jit, *args, **kwargs):
        kernel = original(jit, *args, **kwargs)
        module = getattr(getattr(jit, "fn", None), "__module__", "") or ""
        if not kwargs.get("warmup") and module.startswith("flagsparse.sparse_operations."):
            name = getattr(kernel, "name", None) or getattr(getattr(kernel, "metadata", None), "name", None)
            if name:
                names.add(str(name))
        return kernel

    jit_type.run = run
    try:
        yield
    finally:
        jit_type.run = original


def _target_events(path, names):
    if path.name.lower().endswith(".kernel.csv"):
        # Some DTK builds export a kernel summary even without Chrome JSON.
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = row.get("Name") or ""
                if not any(target in name for target in names):
                    continue
                calls = int(row.get("Calls") or 0)
                duration = float(row.get("TotalDurationNs") or 0)
                if calls > 0 and math.isfinite(duration) and duration > 0:
                    yield dict(name=name, calls=calls, total_duration_ns=duration)
        return
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    by_kernel = {}
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        # API arguments can contain a kernel name even when no GPU event
        # was emitted. Only count named, positive-duration kernel records.
        name = str(event.get("name", ""))
        if not any(target in name for target in names):
            continue
        args = event.get("args") or {}
        try:
            # DTK 25.04 stores timestamps as strings and rounds Chrome dur to us.
            if "BeginNs" in args and "EndNs" in args:
                duration_ns = int(args["EndNs"]) - int(args["BeginNs"])
            else:
                duration_ns = float(event.get("dur", 0)) * 1000
        except (ValueError, TypeError):
            continue
        if math.isfinite(duration_ns) and duration_ns > 0:
            by_kernel.setdefault(name, []).append(duration_ns)
    for name, durations in by_kernel.items():
        yield dict(name=name, calls=len(durations), total_duration_ns=sum(durations))


def _dtk_text_counters(path, names):
    """DTK 25.04 default --pmc produces one labelled block per dispatch."""
    labels = {"processed ALU instructions": "VALUBusy", "shared memory operation": "LDSInsts",
              "shared memory bank conflict": "LDSBankConflict", "L1 cache unit is active": "L1MemoryBusy",
              "L1 cache unit is stalled": "L1MemoryStalled", "L2 cache hit rate": "L2CacheHit",
              "L2 cache write unit is stalled": "L2WriteUnitStalled"}
    for section in path.read_text(encoding="utf-8-sig", errors="replace").split("kernel-name:")[1:]:
        name, *lines = section.splitlines()
        if not any(target in name for target in names):
            continue
        values = {}
        for line in lines:
            parts = line.strip().rsplit(None, 1)
            if len(parts) == 2 and parts[0] in labels:
                try:
                    number = float(parts[1].removesuffix("(%)"))
                except ValueError:
                    continue
                if math.isfinite(number):
                    values[labels[parts[0]]] = number
        if values:
            yield {"kernel-name": name.strip('" '), **values}


def _target_counters(path, names):
    # Keep vendor units and spellings. Never infer memory bytes from an
    # unidentified counter, duration, launch geometry or dispatch ID.
    if path.suffix.lower() == ".txt":
        yield from _dtk_text_counters(path, names)
        return
    metric = re.compile(r"(?i)(?:^|\W)(?:sq_|ta_|tcp_|tcc_|td_|spi_|grbm_|gl[12]c_|lds_|vgt_|"
                        r"ldsinsts|ldsbankconflict|l1memory|l2readreqs|l2writereqs|sizeofl2|l2writeunit|"
                        r"valu|salu|v_mem|vmem|wavefront|occupancy|cache|bandwidth|fetchsize|writesize|"
                        r"memunit|l2cache|gpibusy|gpubusy|flops|readbytes|writebytes)")
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        header = []
        for row in csv.reader(stream):
            if not any(target in cell for cell in row for target in names):
                if any(metric.search(cell) for cell in row):
                    header = row
                continue
            counters = {}
            for key, value in zip(header, row):
                if not metric.search(key):
                    continue
                try:
                    number = float(value.strip().rstrip("%"))
                except ValueError:
                    continue
                if math.isfinite(number):
                    counters[key] = number
            if counters:
                for key, value in zip(header, row):
                    if key in ("kernel-name", "dispatch", "gpu-id", "grd", "wgr", "lds", "scr",
                               "vgpr", "sgpr", "time", "performance"):
                        counters[key] = value
                yield counters


def inspect_capture(tool, directory, diagnostics, code, timed_out):
    """Treat DTK's exit code, worker completion and target evidence separately."""
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.stat().st_size)
    info = dict(status="PROFILE_ERROR", exit_code=code, exports=[str(p) for p in files])
    if timed_out:
        return dict(info, status="PROFILE_TIMEOUT", reason="hipprof exceeded its time limit")
    if code or not diagnostics.is_file():
        return dict(info, reason="hipprof or replay failed, or worker completion record missing")
    try:
        worker = json.loads(diagnostics.read_text(encoding="utf-8"))
        info["worker_diagnostics"] = worker
        names = [n for n in worker["kernel_names"] if n]
        if not names:
            return dict(info, status="PROFILE_UNAVAILABLE", reason="route exposes no compiled kernel name for matching")
        trace = tool == "hipprof_trace"
        if not files:
            return dict(info, reason="DTK completed but exported no nonempty files in the capture directory")
        suffixes = (".json", ".kernel.csv") if trace else (".csv", ".txt")
        reader = _target_events if trace else _target_counters
        matches = 0
        for path in sorted(files, key=lambda p: not p.name.lower().endswith(".kernel.csv")):
            if not path.name.lower().endswith(suffixes):
                continue
            if trace and matches and path.suffix.lower() == ".json":
                # The same launches can appear in both DTK exports.
                continue
            for record in reader(path, names):
                matches += 1
                info.setdefault("first_target_record", record)
                if not trace:
                    info.setdefault("target_counters", []).append(record)
        info["matched_records"] = matches
        if not matches:
            return dict(info, reason="no matching kernel duration" if trace else
                        "no matching numeric PMC columns recognized, inspect raw DTK CSV and log")
        return dict(info, status="PROFILE_OK", reason="")
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        return dict(info, reason=f"cannot validate hipprof reports: {exc}")
