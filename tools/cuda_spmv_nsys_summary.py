# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Attribute Nsight Systems kernels to flagsparse.run.N without GPU dependencies.

Read existing SQLite exports only; this tool never runs Nsight or modifies a
database. A launch must be fully inside an NVTX range on the same CPU thread.
Kernels are joined through process identity and correlationId, even when they
execute after the host range ends. Ambiguous matches are left unattributed.

All durations are microseconds. kernel_sum_us sums kernel intervals;
kernel_union_us merges overlapping intervals, including across streams/devices;
kernel_span_us covers first kernel start through last kernel end. gap_us is
span minus union: absence of *attributed kernel activity*, not CPU overhead or
proof that the whole GPU was idle. No host-minus-GPU difference is calculated.
previous_run_gap_us measures the preceding run's last kernel end to this run's
first kernel start, only for unambiguous, unique identical process/device/
context/stream identities and consecutive run indices. It is blank for the first
run, missing associations/ranges, or overlap. host_to_first_launch_us is NVTX start to the first correlated launch
API start. Neither interval is pure CPU overhead; scheduling, other work and
instrumentation may contribute. A single kernel has gap_us=0 but can still have
a large previous_run_gap_us or host_to_first_launch_us.
ATTRIBUTED describes the observed associations, not proof of a lossless trace.
Nsight warnings and incomplete associations produce PARTIAL rows. Unmeasured
kernel durations remain blank, never fabricated zeroes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import json
from pathlib import Path
import re
import sqlite3
import sys


RUN_NAME = re.compile(r"flagsparse\.run\.(\d+)\Z")
LAUNCH_NAME = re.compile(r"(?:cu|cuda)(?:Launch|GraphLaunch)")
# Nsight globalTid packs the local thread in the low 24 bits; the remaining
# bits are globalPid (including the host identity). Never join on local PID.
THREAD_MASK = (1 << 24) - 1
API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
FIELDS = (
    "source_sqlite", "row_kind", "operator", "matrix", "precision", "algorithm",
    "run_label", "run_index", "nvtx_rowid", "global_tid", "global_pid",
    "host_start_ns", "host_end_ns", "host_run_us", "host_to_first_launch_us", "launch_api_count",
    "matched_launch_api_count", "uncorrelated_launch_api_count", "failed_launch_api_count",
    "launch_api_sum_us", "launch_api_union_us", "launch_correlation_ids", "kernel_count", "kernel_sum_us",
    "kernel_union_us", "kernel_span_us", "gap_us", "previous_run_gap_us", "kernel_first_start_ns",
    "kernel_last_end_ns", "kernel_names", "kernel_rowids", "kernel_correlation_ids", "devices", "streams", "status", "issues",
    "trace_run_count", "trace_expected_runs", "trace_missing_runs", "trace_kernel_count",
    "trace_attributed_kernel_count", "trace_outside_run_kernel_count",
    "trace_unattributed_kernel_count", "trace_unattributed_reasons", "trace_issues",
    "trace_diagnostics_status", "trace_warnings",
)


def interval_metrics(intervals):
    """Exact integer-nanosecond arithmetic before conversion to microseconds."""
    intervals = sorted(intervals)
    if not intervals:
        return dict(sum_us=None, union_us=None, span_us=None, gap_us=None)
    if any(end <= start for start, end in intervals):
        raise ValueError("intervals must have positive duration")
    union = 0
    left, right = intervals[0]
    for start, end in intervals[1:]:
        if start > right:
            union += right - left
            left, right = start, end
        else:
            right = max(right, end)
    union += right - left
    span = max(end for _, end in intervals) - intervals[0][0]
    return dict(sum_us=sum(end - start for start, end in intervals) / 1000,
                union_us=union / 1000, span_us=span / 1000, gap_us=(span - union) / 1000)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _integer(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _valid_interval(row):
    return (_integer(row.get("start")) is not None and _integer(row.get("end")) is not None
            and row["end"] > row["start"])


def _table(connection, name, required=()):
    # All callers use literal table names, never SQL identifiers from the CLI.
    columns = {row[1] for row in connection.execute(f'PRAGMA table_info("{name}")')}
    if not columns:
        return None
    missing = set(required) - columns
    if missing:
        raise ValueError(f"{name} missing required columns: {', '.join(sorted(missing))}")
    return [dict(row) for row in connection.execute(f'SELECT rowid AS _rowid, * FROM "{name}"')]


def _sidecar(path):
    case, warnings, issues, expected = {}, [], [], None
    summary_path = path.parent / "summary.json"
    worker_path = path.parent / "nsys_worker.json"
    for source in (summary_path, worker_path):
        if not source.is_file():
            continue
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
            if source == summary_path:
                identity = data.get("identity", {})
                case = dict(identity.get("case", {}), operator=identity.get("operator", ""))
                tool = data.get("tools", {}).get("nsys", {})
                warnings.extend(tool.get("warnings", []))
                count = tool.get("worker_diagnostics", {}).get("capture_iters")
            else:
                count = data.get("capture_iters")
            if _integer(count) is not None and count > 0:
                if expected is not None and expected != count:
                    issues.append("conflicting_expected_run_counts")
                expected = count
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            issues.append(f"cannot_read_{source.name}: {exc}")
    return case, list(dict.fromkeys(map(str, warnings))), issues, expected


def _name(row, strings, *keys):
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
        if value in strings:
            return strings[value]
    return ""


def _same_launch(candidates):
    """Accept duplicate/nested runtime+driver records, not recycled IDs.

    A single-thread nested call can appear in both tables. Separate calls with
    a reused correlation ID cannot safely be resolved from kernel time alone.
    """
    if len(candidates) == 1:
        return True
    if len({row["globalTid"] for row in candidates}) != 1:
        return False
    intervals = {(row["start"], row["end"]) for row in candidates}
    if len(intervals) == 1:
        return True
    return (len({row["_table"] for row in candidates}) == len(candidates)
            and max(row["start"] for row in candidates) <= min(row["end"] for row in candidates))


def _single_stream(kernels):
    identities = {(row.get("globalPid"), row.get("deviceId"), row.get("contextId"), row.get("streamId"))
                  for row in kernels}
    if len(identities) == 1:
        identity, = identities
        if None not in identity:
            return identity
    return None


def summarize_sqlite(path):
    """Return per-range records, or one explicit diagnostic record if unusable."""
    path = Path(path).resolve()
    case, warnings, trace_issues, expected = _sidecar(path)
    base = dict.fromkeys(FIELDS)
    base.update(source_sqlite=str(path), row_kind="run", operator=case.get("operator", ""),
                matrix=case.get("matrix", ""), precision=case.get("type_combo") or case.get("dtype", ""),
                algorithm=case.get("alg_resolved") or case.get("alg", ""), trace_expected_runs=expected)
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only=ON")
            strings = {row["id"]: row["value"] for row in (_table(connection, "StringIds", ("id", "value")) or [])}
            nvtx = _table(connection, "NVTX_EVENTS", ("start", "end", "globalTid"))
            kernels = _table(connection, "CUPTI_ACTIVITY_KIND_KERNEL", ("start", "end", "correlationId"))
            diagnostics = _table(connection, "DIAGNOSTIC_EVENT", ("severity", "text"))
            api_rows = []
            api_tables = 0
            for table in API_TABLES:
                rows = _table(connection, table, ("start", "end", "globalTid", "correlationId"))
                if rows is not None:
                    api_tables += 1
                    api_rows.extend(dict(row, _table=table) for row in rows)
        warnings.extend(str(row["text"]) for row in diagnostics or [] if row["severity"] >= 2)
        warnings = list(dict.fromkeys(warnings))
        base["trace_diagnostics_status"] = "WARNINGS" if warnings else "MISSING" if diagnostics is None else "CLEAR"
        if nvtx is None:
            trace_issues.append("missing_NVTX_EVENTS")
        if kernels is None:
            trace_issues.append("missing_kernel_table")
        if not api_tables:
            trace_issues.append("missing_launch_API_tables")
        kernels = kernels or []
        runs = []
        for row in nvtx or []:
            label = _name(row, strings, "text", "textId")
            match = RUN_NAME.fullmatch(label)
            if match:
                runs.append(dict(row, _label=label, _index=int(match[1]), _issues=[], _kernels=[], _apis=[]))
        runs.sort(key=lambda row: (row.get("start") or 0, row["_rowid"]))
        missing = sorted(set(range(expected)) - {row["_index"] for row in runs}) if expected else []
        if missing:
            trace_issues.append("missing_expected_NVTX_runs")
        if expected is not None and len(runs) != expected:
            trace_issues.append("NVTX_run_count_differs_from_expected")
        seen_labels = Counter((row["globalTid"], row["_label"]) for row in runs)
        by_thread = defaultdict(list)
        for index, row in enumerate(runs):
            if seen_labels[row["globalTid"], row["_label"]] > 1:
                row["_issues"].append("duplicate_run_label_on_thread")
            if not _valid_interval(row):
                row["_issues"].append("invalid_or_unclosed_NVTX_range")
            elif _integer(row["globalTid"]) is None:
                row["_issues"].append("missing_NVTX_thread_identity")
            elif row.get("endGlobalTid") not in (None, 0, row["globalTid"]):
                row["_issues"].append("cross_thread_NVTX_range_not_supported")
            else:
                by_thread[row["globalTid"]].append((index, row))
        launches, by_correlation = [], defaultdict(list)
        for row in api_rows:
            row["_name"] = _name(row, strings, "name", "nameId")
            if not LAUNCH_NAME.match(row["_name"]):
                continue
            if not _valid_interval(row) or _integer(row["globalTid"]) is None:
                trace_issues.append("invalid_launch_API_interval_or_thread")
                continue
            pid = row.get("globalPid")
            row["_pid"] = pid if _integer(pid) is not None else row["globalTid"] & ~THREAD_MASK
            row["_matched"] = False
            containing, overlapping = [], []
            for index, run in by_thread[row["globalTid"]]:
                if run["start"] <= row["start"] and row["end"] <= run["end"]:
                    containing.append(index)
                elif row["start"] < run["end"] and run["start"] < row["end"]:
                    overlapping.append(index)
            row["_run"] = containing[0] if len(containing) == 1 else None
            row["_range_ambiguous"] = len(containing) > 1 or bool(overlapping)
            if row["_range_ambiguous"]:
                row["_run"] = None
                for index in set(containing + overlapping):
                    runs[index]["_issues"].append("overlapping_or_boundary_crossing_launch_range")
            if row["_run"] is not None:
                runs[row["_run"]]["_apis"].append(row)
            launches.append(row)
            corr = row["correlationId"]
            if _integer(corr) is not None and corr > 0:
                by_correlation[row["_pid"], corr].append(row)
        unattributed = Counter()
        outside, attributed = 0, 0
        for kernel in kernels:
            if not _valid_interval(kernel):
                unattributed["invalid_kernel_interval"] += 1
                continue
            pid, corr = kernel.get("globalPid"), kernel.get("correlationId")
            if _integer(pid) is None or _integer(corr) is None or corr <= 0:
                unattributed["missing_kernel_process_or_correlation"] += 1
                continue
            candidates = [row for row in by_correlation[pid, corr] if row["start"] <= kernel["start"]
                          and row.get("returnValue") in (None, 0)]
            if not candidates:
                unattributed["no_correlated_launch"] += 1
                continue
            if not _same_launch(candidates):
                unattributed["ambiguous_launch_correlation"] += 1
                continue
            owners = {row["_run"] for row in candidates}
            if any(row["_range_ambiguous"] for row in candidates) or len(owners) != 1:
                unattributed["ambiguous_NVTX_owner"] += 1
                continue
            owner = owners.pop()
            if owner is None:
                outside += 1
                continue
            for row in candidates:
                row["_matched"] = True
            kernel["_name"] = _name(kernel, strings, "shortName", "demangledName", "mangledName", "name")
            runs[owner]["_kernels"].append(kernel)
            attributed += 1
        if unattributed:
            trace_issues.append("unattributed_GPU_kernels")
        trace_issues = list(dict.fromkeys(trace_issues))
        base.update(trace_run_count=len(runs), trace_missing_runs=_json(missing), trace_kernel_count=len(kernels),
                    trace_attributed_kernel_count=attributed, trace_outside_run_kernel_count=outside,
                    trace_unattributed_kernel_count=sum(unattributed.values()), trace_unattributed_reasons=_json(dict(unattributed)),
                    trace_issues=_json(trace_issues), trace_warnings=_json(warnings))
        if not runs:
            return [dict(base, row_kind="trace", status="NO_RUNS", issues=_json(["no_flagsparse_run_ranges"]))]
        result = []
        for run in runs:
            apis, assigned = run["_apis"], run["_kernels"]
            issues = run["_issues"]
            failed = sum(row.get("returnValue") not in (None, 0) for row in apis)
            uncorrelated = sum(not row["_matched"] and row.get("returnValue") in (None, 0) for row in apis)
            if failed:
                issues.append("failed_launch_API")
            if uncorrelated:
                # This can also be a nested API wrapper, not necessarily loss.
                issues.append("launch_API_without_correlated_kernel")
            if not apis:
                issues.append("no_contained_launch_API")
            if not assigned:
                issues.append("no_attributed_GPU_kernel")
            km = interval_metrics((row["start"], row["end"]) for row in assigned)
            am = interval_metrics((row["start"], row["end"]) for row in apis)
            valid = _valid_interval(run)
            first_launch = min((row["start"] for row in apis if row["_matched"]), default=None)
            status = ("INVALID_RANGE" if not valid else "NO_KERNELS" if not assigned else
                      "PARTIAL" if issues or warnings or trace_issues else "ATTRIBUTED")
            tid = run["globalTid"]
            result.append(dict(base, run_label=run["_label"], run_index=run["_index"], nvtx_rowid=run["_rowid"],
                global_tid=tid, global_pid=(tid & ~THREAD_MASK) if _integer(tid) is not None else None,
                host_start_ns=run["start"], host_end_ns=run["end"],
                host_run_us=(run["end"]-run["start"])/1000 if valid else None,
                host_to_first_launch_us=(first_launch-run["start"])/1000 if valid and first_launch is not None else None,
                launch_api_count=len(apis), matched_launch_api_count=sum(row["_matched"] for row in apis),
                uncorrelated_launch_api_count=uncorrelated, failed_launch_api_count=failed,
                launch_api_sum_us=am["sum_us"], launch_api_union_us=am["union_us"],
                launch_correlation_ids=_json(sorted({row["correlationId"] for row in apis
                                                     if _integer(row["correlationId"]) is not None})),
                kernel_count=len(assigned), kernel_sum_us=km["sum_us"], kernel_union_us=km["union_us"],
                kernel_span_us=km["span_us"], gap_us=km["gap_us"],
                kernel_first_start_ns=min((row["start"] for row in assigned), default=None),
                kernel_last_end_ns=max((row["end"] for row in assigned), default=None),
                kernel_names=_json(sorted({row["_name"] or "<unknown>" for row in assigned})),
                kernel_rowids=_json([row["_rowid"] for row in assigned]),
                kernel_correlation_ids=_json(sorted({row["correlationId"] for row in assigned})),
                devices=_json(sorted({row["deviceId"] for row in assigned if row.get("deviceId") is not None})),
                streams=_json(sorted({(row.get("deviceId"), row.get("contextId"), row.get("streamId")) for row in assigned}, key=str)),
                status=status, issues=_json(list(dict.fromkeys(issues)))))
        for index in range(1, len(runs)):
            previous, current = runs[index - 1], runs[index]
            identity = _single_stream(current["_kernels"])
            if (unattributed or previous["_issues"] or current["_issues"] or identity is None
                    or current["_index"] != previous["_index"] + 1
                    or identity != _single_stream(previous["_kernels"])):
                continue
            interval = result[index]["kernel_first_start_ns"] - result[index - 1]["kernel_last_end_ns"]
            if interval >= 0:
                result[index]["previous_run_gap_us"] = interval / 1000
        return result
    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
        return [dict(base, row_kind="trace", status="SCHEMA_ERROR", issues=_json([f"{type(exc).__name__}: {exc}"]),
                     trace_issues=_json(trace_issues), trace_warnings=_json(warnings))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile_dir", type=Path, help="Directory recursively containing .sqlite exports, or one .sqlite file")
    parser.add_argument("--output", type=Path, required=True, help="CSV output; source databases remain read-only")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero unless every row is ATTRIBUTED without warnings")
    args = parser.parse_args(argv)
    source = args.profile_dir.resolve()
    files = [source] if source.is_file() and source.suffix == ".sqlite" else sorted(source.rglob("*.sqlite")) if source.is_dir() else []
    if not files:
        parser.error("no .sqlite files found")
    output = args.output.resolve()
    if any(output == path or (output.exists() and output.samefile(path)) for path in files):
        parser.error("output must not overwrite a source SQLite database")
    rows = [row for path in files for row in summarize_sqlite(path)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(row["status"] for row in rows)
    print(f"{len(files)} SQLite file(s), {len(rows)} row(s): {dict(counts)} -> {output}", file=sys.stderr)
    print("gap_us = kernel span - kernel union; it is not host overhead or total GPU idle time.", file=sys.stderr)
    print("previous_run_gap_us and host_to_first_launch_us are intervals, not pure CPU overhead.", file=sys.stderr)
    return int(any(row["status"] != "ATTRIBUTED" for row in rows) if args.strict else
               bool(counts["SCHEMA_ERROR"]) or not any(row.get("kernel_count", 0) for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
