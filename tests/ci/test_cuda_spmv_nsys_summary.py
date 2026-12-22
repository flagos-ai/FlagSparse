# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only attribution checks against small Nsight-shaped SQLite traces."""

import csv
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from tools import cuda_spmv_nsys_summary as summary


PID = (1 << 48) | (123 << 24)
TID = PID | 456


def database(tmp_path, *, ranges=(), apis=(), kernels=(), driver=(), warnings=(),
             text_ids=False, kernel_pid=True):
    """Inputs use actual Nsight global ID packing and integer nanoseconds."""
    path = tmp_path / "nsys.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, globalTid INTEGER,
                                     endGlobalTid INTEGER, text TEXT, textId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME
                (start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER,
                 nameId INTEGER, returnValue INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER
                (start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER,
                 nameId INTEGER, returnValue INTEGER);
            CREATE TABLE DIAGNOSTIC_EVENT (severity INTEGER, text TEXT);
        """)
        columns = "start INTEGER, end INTEGER, correlationId INTEGER, shortName INTEGER, deviceId INTEGER, contextId INTEGER, streamId INTEGER"
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (" + columns + (", globalPid INTEGER" if kernel_pid else "") + ")")
        strings = {}

        def sid(text):
            if text not in strings:
                strings[text] = len(strings) + 1
                db.execute("INSERT INTO StringIds VALUES (?,?)", (strings[text], text))
            return strings[text]

        for start, end, tid, name in ranges:
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?,?)",
                       (start, end, tid, None, None if text_ids else name, sid(name) if text_ids else None))
        for table, records in (("RUNTIME", apis), ("DRIVER", driver)):
            for start, end, tid, corr, name, result in records:
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_" + table + " VALUES (?,?,?,?,?,?)",
                           (start, end, tid, corr, sid(name), result))
        for start, end, pid, corr, name, device, stream in kernels:
            values = (start, end, corr, sid(name), device, 1, stream)
            if kernel_pid:
                values += (pid,)
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (" + ",".join("?" for _ in values) + ")", values)
        db.executemany("INSERT INTO DIAGNOSTIC_EVENT VALUES (2,?)", [(text,) for text in warnings])
    return path


def simple_trace(tmp_path, **kwargs):
    return database(tmp_path, ranges=[(0, 10000, TID, "flagsparse.run.0")],
                    apis=[(1000, 3000, TID, 7, "cuLaunchKernelEx", 0)],
                    kernels=[(4000, 8000, PID, 7, "row_scalar_bound_kernel", 0, 9)], **kwargs)


def test_interval_union_and_gap_keep_integer_precision():
    offset = 10 ** 18
    value = summary.interval_metrics([(offset + 1000, offset + 4000),
                                      (offset + 3000, offset + 6000),
                                      (offset + 8000, offset + 9000)])
    assert value == dict(sum_us=7, union_us=6, span_us=8, gap_us=2)
    assert summary.interval_metrics([]) == dict.fromkeys(("sum_us", "union_us", "span_us", "gap_us"))


def test_async_multi_kernel_overlap_and_graph_launch(tmp_path):
    path = database(tmp_path, text_ids=True, ranges=[(0, 10000, TID, "flagsparse.run.0")],
                    apis=[(1000, 2000, TID, 7, "cudaGraphLaunch", 0),
                          (6000, 8000, TID, 8, "cuLaunchKernelEx", 0)],
                    kernels=[(12000, 16000, PID, 7, "producer", 0, 9),
                             (15000, 18000, PID, 7, "consumer", 0, 10),
                             (20000, 22000, PID, 8, "finish", 0, 9)])
    row, = summary.summarize_sqlite(path)
    assert row["status"] == "ATTRIBUTED"
    assert row["host_run_us"] == 10
    assert row["host_to_first_launch_us"] == 1
    assert row["previous_run_gap_us"] is None
    assert row["kernel_count"] == 3
    assert (row["kernel_sum_us"], row["kernel_union_us"], row["kernel_span_us"], row["gap_us"]) == (9, 8, 10, 2)
    assert row["launch_api_count"] == row["matched_launch_api_count"] == 2
    assert row["launch_api_sum_us"] == row["launch_api_union_us"] == 3
    assert row["kernel_last_end_ns"] > row["host_end_ns"]
    assert json.loads(row["kernel_names"]) == ["consumer", "finish", "producer"]
    assert json.loads(row["launch_correlation_ids"]) == json.loads(row["kernel_correlation_ids"]) == [7, 8]
    assert json.loads(row["kernel_rowids"]) == [1, 2, 3]
    assert not any("overhead" in key for key in row)


@pytest.mark.parametrize("variant", ["same", "different_stream", "different_device", "multiple_streams", "overlap", "unattributed", "missing_range"])
def test_cross_run_gap_requires_adjacent_attributed_unique_streams(tmp_path, variant):
    first = (4000, 8000, PID, 7, "first", 0, 9)
    second = (28000, 30000, PID, 8, "second", 1 if variant == "different_device" else 0,
              10 if variant == "different_stream" else 9)
    if variant == "overlap":
        first = (29000, 31000, PID, 7, "first", 0, 9)
    kernels = [first, second]
    if variant == "multiple_streams":
        kernels.append((32000, 33000, PID, 8, "second_extra", 0, 10))
    if variant == "unattributed":
        kernels.append((34000, 35000, PID, 99, "orphan", 0, 9))
    second_label = "flagsparse.run.2" if variant == "missing_range" else "flagsparse.run.1"
    path = database(tmp_path, ranges=[(0, 10000, TID, "flagsparse.run.0"),
                                     (20000, 30000, TID, second_label)],
                    apis=[(1000, 3000, TID, 7, "cuLaunchKernelEx", 0),
                          (22000, 24000, TID, 8, "cuLaunchKernelEx", 0)], kernels=kernels)
    first_row, second_row = summary.summarize_sqlite(path)
    assert first_row["previous_run_gap_us"] is None
    assert second_row["previous_run_gap_us"] == (20 if variant == "same" else None)
    assert [first_row["host_to_first_launch_us"], second_row["host_to_first_launch_us"]] == [1, 2]


def test_cross_run_gap_does_not_skip_missing_adjacent_run(tmp_path):
    path = database(tmp_path, ranges=[(0, 10000, TID, "flagsparse.run.0"),
                                     (20000, 30000, TID, "flagsparse.run.1"),
                                     (40000, 50000, TID, "flagsparse.run.2")],
                    apis=[(1000, 3000, TID, 7, "cuLaunchKernelEx", 0),
                          (42000, 44000, TID, 9, "cuLaunchKernelEx", 0)],
                    kernels=[(4000, 8000, PID, 7, "first", 0, 9),
                             (48000, 49000, PID, 9, "last", 0, 9)])
    rows = summary.summarize_sqlite(path)
    assert all(row["previous_run_gap_us"] is None for row in rows)
    assert rows[1]["host_to_first_launch_us"] is None


def test_process_id_disambiguates_same_correlation_and_time(tmp_path):
    other_pid = (1 << 48) | (124 << 24)
    other_tid = other_pid | 456
    path = database(tmp_path, ranges=[(0, 10000, TID, "flagsparse.run.0"),
                                     (0, 10000, other_tid, "flagsparse.run.0")],
                    apis=[(1000, 2000, TID, 7, "cuLaunchKernelEx", 0),
                          (1000, 2000, other_tid, 7, "cuLaunchKernelEx", 0)],
                    kernels=[(3000, 4000, PID, 7, "first_process", 0, 9),
                             (3000, 5000, other_pid, 7, "second_process", 0, 9)])
    rows = summary.summarize_sqlite(path)
    assert [row["kernel_sum_us"] for row in rows] == [1, 2]
    assert {row["status"] for row in rows} == {"ATTRIBUTED"}


def test_gpu_time_overlap_does_not_assign_unrelated_thread_or_orphan(tmp_path):
    path = database(tmp_path, ranges=[(0, 10000, TID, "flagsparse.run.0")],
                    apis=[(1000, 2000, TID + 1, 7, "cuLaunchKernelEx", 0)],
                    kernels=[(3000, 4000, PID, 7, "other_thread", 0, 9),
                             (5000, 6000, PID, 99, "orphan", 0, 9)])
    row, = summary.summarize_sqlite(path)
    assert row["status"] == "NO_KERNELS" and row["kernel_sum_us"] is None
    assert row["trace_outside_run_kernel_count"] == 1
    assert row["trace_unattributed_kernel_count"] == 1
    assert json.loads(row["trace_unattributed_reasons"]) == {"no_correlated_launch": 1}


def test_nested_runtime_driver_records_do_not_double_count_kernel(tmp_path):
    path = database(tmp_path, ranges=[(0, 10000, TID, "flagsparse.run.0")],
                    apis=[(1000, 5000, TID, 7, "cudaLaunchKernel", 0)],
                    driver=[(2000, 4000, TID, 7, "cuLaunchKernel", 0)],
                    kernels=[(3500, 6000, PID, 7, "kernel", 0, 9)])
    row, = summary.summarize_sqlite(path)
    assert row["status"] == "ATTRIBUTED" and row["kernel_count"] == 1
    assert row["kernel_sum_us"] == 2.5
    assert row["matched_launch_api_count"] == 2
    assert row["launch_api_sum_us"] == 6 and row["launch_api_union_us"] == 4


@pytest.mark.parametrize("second_tid", [TID, TID + 1])
def test_reused_or_cross_thread_correlation_is_not_guessed(tmp_path, second_tid):
    path = database(tmp_path, ranges=[(0, 10000, TID, "flagsparse.run.0")],
                    apis=[(1000, 2000, TID, 7, "cuLaunchKernel", 0),
                          (3000, 4000, second_tid, 7, "cuLaunchKernel", 0)],
                    kernels=[(5000, 6000, PID, 7, "ambiguous", 0, 9)])
    row, = summary.summarize_sqlite(path)
    assert row["kernel_count"] == 0
    assert json.loads(row["trace_unattributed_reasons"]) == {"ambiguous_launch_correlation": 1}


def test_overlapping_nvtx_ranges_are_ambiguous(tmp_path):
    path = database(tmp_path, ranges=[(0, 10000, TID, "flagsparse.run.0"),
                                     (1000, 8000, TID, "flagsparse.run.1")],
                    apis=[(2000, 3000, TID, 7, "cuLaunchKernel", 0)],
                    kernels=[(4000, 5000, PID, 7, "kernel", 0, 9)])
    rows = summary.summarize_sqlite(path)
    assert len(rows) == 2 and all(row["kernel_count"] == 0 for row in rows)
    assert json.loads(rows[0]["trace_unattributed_reasons"]) == {"ambiguous_NVTX_owner": 1}


@pytest.mark.parametrize("end,expected_status", [(None, "INVALID_RANGE"), (2000, "NO_KERNELS")])
def test_unclosed_or_boundary_crossing_range(tmp_path, end, expected_status):
    path = database(tmp_path, ranges=[(0, end, TID, "flagsparse.run.0")],
                    apis=[(1000, 3000, TID, 7, "cuLaunchKernel", 0)],
                    kernels=[(4000, 5000, PID, 7, "kernel", 0, 9)])
    row, = summary.summarize_sqlite(path)
    assert row["status"] == expected_status and row["kernel_sum_us"] is None
    assert row["host_run_us"] == (None if end is None else 2)


def test_missing_kernel_identity_fails_closed(tmp_path):
    row, = summary.summarize_sqlite(simple_trace(tmp_path, kernel_pid=False))
    assert row["kernel_count"] == 0 and row["kernel_union_us"] is None
    assert json.loads(row["trace_unattributed_reasons"]) == {"missing_kernel_process_or_correlation": 1}


def test_missing_launch_and_failed_launch_are_reported(tmp_path):
    path = database(tmp_path, ranges=[(0, 10000, TID, "flagsparse.run.0")],
                    apis=[(1000, 2000, TID, 7, "cuLaunchKernel", 0),
                          (3000, 4000, TID, 8, "cuLaunchKernel", 3)])
    row, = summary.summarize_sqlite(path)
    assert row["status"] == "NO_KERNELS"
    assert row["uncorrelated_launch_api_count"] == row["failed_launch_api_count"] == 1
    assert row["kernel_sum_us"] is None and row["gap_us"] is None


def test_warnings_sidecar_and_missing_expected_runs(tmp_path):
    path = simple_trace(tmp_path, warnings=["Not all CUDA events might have been collected."])
    (tmp_path / "summary.json").write_text(json.dumps(dict(
        identity=dict(operator="spmv_csr", case=dict(matrix="tiny", dtype="float32", alg="csr_row_scalar_bound")),
        tools=dict(nsys=dict(worker_diagnostics=dict(capture_iters=3))))), encoding="utf-8")
    row, = summary.summarize_sqlite(path)
    assert row["status"] == "PARTIAL" and row["kernel_count"] == 1
    assert row["algorithm"] == "csr_row_scalar_bound" and row["precision"] == "float32"
    assert json.loads(row["trace_missing_runs"]) == [1, 2]
    assert row["trace_diagnostics_status"] == "WARNINGS"


def test_no_ranges_and_bad_schema_still_emit_diagnostics(tmp_path):
    path = database(tmp_path)
    row, = summary.summarize_sqlite(path)
    assert row["row_kind"] == "trace" and row["status"] == "NO_RUNS"
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE NVTX_EVENTS")
        db.execute("CREATE TABLE NVTX_EVENTS (text TEXT)")
    row, = summary.summarize_sqlite(path)
    assert row["status"] == "SCHEMA_ERROR" and "missing required columns" in row["issues"]


def test_cli_recursive_read_only_and_strict_status(tmp_path, capsys):
    nested = tmp_path / "nested"
    nested.mkdir()
    path = simple_trace(nested, warnings=["driver compatibility warning"])
    before = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    output = tmp_path / "result.csv"
    assert summary.main([str(tmp_path), "--output", str(output)]) == 0
    with output.open(newline="", encoding="utf-8") as stream:
        row, = list(csv.DictReader(stream))
    assert row["status"] == "PARTIAL" and row["kernel_count"] == "1"
    assert "not host overhead" in capsys.readouterr().err
    assert summary.main([str(path), "--output", str(output), "--strict"]) == 1
    assert before == (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    assert not list(nested.glob("*-journal")) and not list(nested.glob("*-wal"))
    with pytest.raises(SystemExit, match="2"):
        summary.main([str(path), "--output", str(path)])
    assert before[0] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_output_hardlink_cannot_overwrite_source(tmp_path):
    path = simple_trace(tmp_path)
    alias = tmp_path / "alias.csv"
    try:
        alias.hardlink_to(path)
    except OSError as exc:
        pytest.skip(f"hardlinks unavailable: {exc}")
    with pytest.raises(SystemExit, match="2"):
        summary.main([str(path), "--output", str(alias)])
    assert summary.summarize_sqlite(path)[0]["status"] == "ATTRIBUTED"
