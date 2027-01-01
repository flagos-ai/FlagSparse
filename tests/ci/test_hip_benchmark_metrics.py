# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HIP benchmark policy and byte models, runnable without torch or a GPU."""

import argparse
import ast
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_hcu_launcher_probe_does_not_launch(monkeypatch):
    from types import SimpleNamespace
    from tests.hcu_dispatch import _launcher_probe
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(
        __version__="3.6.0", runtime=SimpleNamespace(driver=SimpleNamespace(
            active=SimpleNamespace(get_current_target=lambda: "gfx936")))))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="2.4.1",
                                                             version=SimpleNamespace(hip="6.1")))
    monkeypatch.setattr(Path, "read_text", lambda *args, **kw: "")
    def forbidden(*args):
        pytest.fail("probe must not submit work")
    compiled = SimpleNamespace(metadata={"name": "test", "num_warps": 2},
                               asm={"hsaco": b"\x7fELF"}, run=forbidden)
    probe = _launcher_probe((forbidden, (3,), ((int, 8),), {}, forbidden, (), compiled))
    assert probe["hsaco"]["elf"] and probe["metadata"]["name"] == "test"
    assert probe["status"] == "metadata_only" and not probe["native_launch_verified"]


def load_functions(relative, names, **namespace):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("dtype, status", [("float64", "PASS"), ("float32", "FAIL"),
                                           ("float16", "FAIL"), ("bfloat16", "SKIP"),
                                           ("float32", "ERROR"), ("float64", "SKIP")])
def test_hcu_spmv_native_vendor_preserves_precision_and_gates_timing(tmp_path, monkeypatch, dtype, status):
    from types import SimpleNamespace

    def isolated(payload, *, log_prefix, timeout):
        assert payload["hcu_csr_event"]
        assert payload["backend"] == "rocm" and payload["fmt"] == "csr" and not payload["matrix"]
        assert payload["output_dtype"] == dtype
        assert payload["compute_dtype"] == ("float32" if dtype in ("float16", "bfloat16") else dtype)
        assert payload["arrays"] == ("values", "cols", "ptr") and payload["rhs"] == "x"
        assert timeout == 30 and log_prefix.name == "case_000001"
        return dict(vendor_status=status, vendor_ms=1.5, compute_dtype="vendor_only")

    def tensor(name):
        return SimpleNamespace(dtype=dtype, device=SimpleNamespace(index=0),
                               detach=lambda: SimpleNamespace(cpu=lambda: name))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16="float16", bfloat16="bfloat16", float32="float32"))
    monkeypatch.setitem(sys.modules, "tests.cusparse_generic_baseline", SimpleNamespace(benchmark_isolated=isolated))
    run = load_functions("tests/test_spmv_csr.py", ["_csr_native_vendor"], Path=Path)["_csr_native_vendor"]
    args = SimpleNamespace(csv_csr=str(tmp_path / "bench.csv"), vendor_timeout=30, iters=10, warmup=2)
    result = run(tensor("values"), tensor("cols"), tensor("ptr"), tensor("x"), (4, 3), "non",
                 SimpleNamespace(shape=(4,)), 1e-6, 1e-6, args, 1)
    assert "compute_dtype" not in result and result["vendor_status"] == status
    assert result["vendor_ms"] == (1.5 if status in ("PASS", "FAIL") else None)


@pytest.mark.parametrize("status,vendor,acc,ms,raw,verified", [
    ("PASS", "PASS", "float32", 1.5, 3, 3),
    ("FAIL", "PASS", "float32", 1.5, 3, None),
    ("PASS", "FAIL", "float32", 1.5, 3, None),
    ("PASS", "PASS", "float64", 1.5, 3, None),
    ("PASS", "SKIP", "float32", None, None, None),
    ("PASS", "FAIL", "float32", float("nan"), None, None),
])
def test_hcu_raw_and_validated_ratios(status, vendor, acc, ms, raw, verified):
    compare = load_functions("tests/benchmark_utils.py", ["hcu_csr_comparison"])["hcu_csr_comparison"]
    result = compare(dict(status=status, vendor_status=vendor, compute_dtype=acc,
                          vendor_compute_dtype="float32", vendor_ms=ms, ms=0.5))
    assert result["raw_speedup_vs_vendor"] == raw
    assert result["speedup_vs_vendor"] == verified
    assert bool(result["comparison_reason"]) == (verified is None)


@pytest.mark.parametrize("bad_last", [False, True])
@pytest.mark.parametrize("init", ["nan", "zero"])
def test_hcu_batch20_checks_final_output_without_replay(bad_last, init, monkeypatch):
    monkeypatch.setenv("FLAGSPARSE_HCU_BATCH20_INIT", init)
    from contextlib import nullcontext
    from types import SimpleNamespace
    events = []
    stream = SimpleNamespace(synchronize=lambda: events.append("sync"))

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing
            events.append("event")

        def record(self, current):
            assert current is stream
            events.append("record")

        def synchronize(self):
            events.append("wait")

        def elapsed_time(self, end):
            assert end is not self and events[-1] == "wait"
            return 5.0

    accel = SimpleNamespace(current_stream=lambda: stream, Event=Event, device=lambda _: nullcontext())
    fake = SimpleNamespace(cuda=accel, float16="float16", bfloat16="bfloat16", float64="float64",
                           full=lambda shape, value, **kw: SimpleNamespace(dtype=kw["dtype"], value=value))
    api = load_functions("tests/benchmark_utils.py",
                         ["hcu_csr_prepare", "hcu_batch20_route", "hcu_batch20_solve", "hcu_batch20_fields"],
                         torch=fake)
    a = SimpleNamespace(numel=lambda: 100)
    idx = SimpleNamespace(dtype="int32")
    x = SimpleNamespace(device=0, dtype="float16")
    plan = SimpleNamespace(alg="row_tile", alg_requested="row_tile", compiler_environment={},
                           kernel_indices=idx, kernel_indptr=idx, config={}, config_source="test")

    def prepare(*args, **kwargs):
        events.append("prepare")
        return plan

    def solve(p, rhs, *, out):
        assert p is plan and rhs is x
        if "solve" not in events:
            assert (out.value == 0) == (init == "zero")
        events.append("solve")
        out.value = -1 if bad_last and events.count("solve") == 25 else 1
        return out

    _, result, fields = api["hcu_batch20_route"](prepare, solve, (a, idx, idx), (1, 1), x,
                                                "float32", "row_tile", None)
    assert events == (["sync", "prepare", "sync", "event", "event"] + ["solve"] * 5
                      + ["sync", "record"] + ["solve"] * 20 + ["record", "wait"])
    assert (result.value != 1) == bad_last
    assert fields["batch20_output_init"] == init
    assert fields["solve_ms"] == fields["ms"] == .25
    assert fields["solve_batch_ms"] == 5 and fields["preprocess_ms"] >= 0
    assert fields["solve_gflops"] == pytest.approx(.0008)


@pytest.mark.parametrize("batch20", [False, True])
@pytest.mark.parametrize("init", ["nan", "zero"])
def test_hcu_worker_reports_separate_prepare_and_solve(monkeypatch, tmp_path, batch20, init):
    monkeypatch.setenv("FLAGSPARSE_HCU_BATCH20_INIT", init)
    import json
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    calls = []
    stream = NS(synchronize=lambda: calls.append("sync"))
    event = NS(record=lambda s: calls.append("record"), synchronize=lambda: calls.append("wait"),
               elapsed_time=lambda stop: 5.0)
    accel = NS(current_stream=lambda: stream, set_device=lambda _: None, Event=lambda **kw: event)
    x = NS(dtype="float64", numel=lambda: 100)
    x.to = lambda *a: x
    fills = []
    out = NS(dtype=x.dtype, fill_=fills.append)
    out.cpu = lambda: out
    payload = dict(backend="rocm", fmt="csr", matrix=False, op_a="non", op_b="non", shape=(1, 1),
                   rhs=x, arrays=(x, x, x), golden=x, output_shape=(1,), output_stride=(1,),
                   output_dtype=x.dtype, compute_dtype=x.dtype, rtol=0, atol=0, device_index=0,
                   warmup=5, iters=20, hcu_batch20=batch20, hcu_csr_event=True)
    x.stride = lambda: (1,)
    torch = NS(cuda=accel, float32="float32", load=lambda *a, **kw: payload,
               device=lambda *a: 0, empty_strided=lambda *a, **kw: out)

    def prepare(*args, **kwargs):
        assert kwargs["hcu_spmv_library"] is library
        calls.append("prepare")
        return NS(metadata={"vendor_preprocess_status": "called"}, close=lambda: calls.append("close"),
                  run=lambda: calls.append("run") or out)

    def sample(fn, warmup, iters, samples_out):
        assert calls == ["load", "sync", "prepare", "sync"]
        samples_out.append(0.5)
        return fn(), 0.5

    library = object()
    monkeypatch.setitem(sys.modules, "flagsparse.sparse_operations._hcu", NS(is_hcu_runtime=lambda: True))
    monkeypatch.setitem(sys.modules, "tests.hipprof_utils", NS(disable_worker_core_dumps=lambda: None))
    monkeypatch.setitem(sys.modules, "flagsparse.sparse_operations._spmv_csr_benchmark", NS(event_benchmark=sample))
    monkeypatch.setitem(sys.modules, "utils", NS(cuda_event_benchmark_filtered=None,
                        tensor_accuracy_metrics=lambda *a: {"passed": False}, benchmark_sample_summary=lambda s: {}))
    batch = load_functions("tests/benchmark_utils.py", ["hcu_batch20_solve", "hcu_batch20_fields"])
    monkeypatch.setitem(sys.modules, "benchmark_utils", NS(**batch))
    clock = Mock(side_effect=[1.0, 1.125])
    monkeypatch.setitem(sys.modules, "time", NS(perf_counter=clock))
    worker = load_functions("tests/cusparse_generic_baseline.py", ["_isolated_benchmark_worker"],
                            torch=torch, prepare_spmv=prepare,
                            _load_generic_library=lambda hip: calls.append("load") or library)
    response = tmp_path / "response.json"
    worker["_isolated_benchmark_worker"](None, response)
    row = json.loads(response.read_text())
    assert row["vendor_status"] == "FAIL"  # Accuracy failures must retain both times.
    assert len(fills) == int(batch20)
    if batch20:
        assert row["vendor_batch20_output_init"] == init
        assert (fills[0] == 0) == (init == "zero")
    assert row["vendor_preprocess_ms"] == row["vendor_prepare_wall_ms"] == 125
    assert row["vendor_solve_ms"] == row["vendor_ms"] == (0.25 if batch20 else 0.5)
    if batch20:
        assert calls == (["load", "sync", "prepare", "sync"] + ["run"] * 5 +
                         ["sync", "record"] + ["run"] * 20 + ["record", "wait", "close"])
        assert row["vendor_event_pairs"] == 1 and row["vendor_solve_calls"] == 20


@pytest.mark.parametrize("symbol,status", [(False, 0), (True, 0), (True, 3), (True, 10)])
def test_hcu_hipsparse_preprocess_once_before_solve(monkeypatch, symbol, status):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    torch = pytest.importorskip("torch")
    from tests import cusparse_generic_baseline as baseline

    calls = []
    lib = SimpleNamespace()
    def entry(name):
        def invoke(*args):
            calls.append((name, args))
            return status if name == "SpMV_preprocess" else 0
        return Mock(side_effect=invoke)

    for name in ("Create", "Destroy", "GetVersion", "SetStream", "CreateCsr", "DestroySpMat",
                 "CreateDnVec", "DestroyDnVec", "SpMV_bufferSize", "SpMV"):
        setattr(lib, "hipsparse" + name, entry(name))
    if symbol:
        lib.hipsparseSpMV_preprocess = entry("SpMV_preprocess")
    monkeypatch.setattr(torch.version, "hip", "6.1")
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=17))
    monkeypatch.setattr(torch, "empty", lambda *a, **k: SimpleNamespace(data_ptr=lambda: 1234))

    def tensor(dtype):
        return SimpleNamespace(dtype=dtype, device=torch.device("cuda:0"), ndim=1,
                               is_contiguous=lambda: True, numel=lambda: 1,
                               stride=lambda axis: 1, data_ptr=lambda: 19)

    a, i, y = tensor(torch.float64), tensor(torch.int32), tensor(torch.float64)
    def prepare():
        return baseline.prepare_spmv("csr", (a, i, i), (1, 1), a, y, "non", torch.float64,
                                     backend="rocm", hcu_spmv_library=lib)

    if status:
        with pytest.raises(NotImplementedError if status == 10 else RuntimeError,
                           match="SpMV_preprocess") as exc:
            prepare()
        assert exc.value.vendor_metadata["vendor_preprocess_status"] == "failed"
        lib.hipsparseSpMV.assert_not_called()
        lib.hipsparseDestroy.assert_called_once()
        return

    plan = prepare()
    assert plan.metadata["vendor_preprocessed"] is symbol
    assert plan.metadata["vendor_preprocess_status"] == ("called" if symbol else "symbol_missing")
    for _ in range(25):
        assert plan.run() is y
    plan.close()
    operations = [(n, args) for n, args in calls if n.startswith("SpMV")]
    assert [n for n, _ in operations] == (
        ["SpMV_bufferSize"] + (["SpMV_preprocess"] if symbol else []) + ["SpMV"] * 25)
    assert all(len(args) == 10 and args[-1].value == 1234 for _, args in operations[1:])


@pytest.mark.parametrize("alg,short,nnz,gather,expected", [
    ("row_tile", True, False, False, "float32"),
    ("row_tile", False, False, False, "float64"),
    ("csr_row_tile_dual", True, False, False, "float32"),
    ("row_tile", False, True, False, "float32"),
    ("row_subgroup_stream", True, False, False, "float64"),
    ("csr_alpha_vector_wave_raw", True, False, False, "float64"),
    ("legacy_segbin", False, False, False, "float32"),
    ("legacy_rowpar", False, False, True, "float32"),
])
def test_hcu_batch20_regular_compute(alg, short, nnz, gather, expected):
    from types import SimpleNamespace
    from tests.ci.test_hip_spmv_policy import policy
    helper = load_functions("tests/benchmark_utils.py", ["_hcu_batch20_fp32_compute"])
    plan = SimpleNamespace(alg=alg, alg_requested="auto" if gather else alg,
                           data=SimpleNamespace(dtype="float32"), rocm_nnz_plan={} if nnz else None,
                           non_gather_plan={} if gather else None)
    kernels = SimpleNamespace(uses_native_rocm_fp32_accumulation=lambda p: short)
    assert helper["_hcu_batch20_fp32_compute"](plan, policy, kernels) == expected


def test_hcu_csr_samples_use_public_call_and_check_its_output(monkeypatch):
    from types import SimpleNamespace
    from contextlib import nullcontext

    def submit(prepared, rhs, *, out, **kwargs):
        if kwargs.get("return_meta"):
            out[:] = ["generic"]
            return out, {"process_cpu_ms": 0}
        assert not kwargs
        out[:] = ["public"]
        return out

    def events(fn, warmup, iters, *, samples_out):
        assert (warmup, iters) == (2, 3)
        samples_out.extend([1, 2, 3])
        return fn(), 2

    module = "flagsparse.sparse_operations._spmv_csr_benchmark"
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(event_benchmark=events))
    mixed = load_functions("tests/benchmark_utils.py", ["_hcu_csr_public_samples"],
                           torch=SimpleNamespace(empty_like=lambda x: []))["_hcu_csr_public_samples"]
    out = []
    value, meta, samples = mixed(submit, None, None, out, 2, 3)
    assert value is out and value == ["public"] and meta["ms"] == 2 and samples == [1, 2, 3]
    regular = load_functions("src/flagsparse/sparse_operations/_spmv_csr_benchmark.py", ["measure_route"],
                             flagsparse_spmv_csr_run=submit, event_benchmark=events,
                             _spmv_device_context=nullcontext, policy=SimpleNamespace(is_hcu_caps=lambda caps: True),
                             torch=SimpleNamespace(empty=lambda *a, **kw: [], empty_like=lambda x: []))["measure_route"]
    prepared = SimpleNamespace(data=SimpleNamespace(device=0, dtype="float64"), backend_caps="hcu",
                               transpose=False, n_rows=1)
    result, meta = regular(prepared, None, 2, 3, samples_out=[])
    assert result == ["public"] and meta["ms"] == 2


def test_hcu_profile_directory_isolates_results_and_runs_gates_once(tmp_path, monkeypatch):
    import csv
    from tools import run_hcu_profile_checks as runner

    monkeypatch.chdir(tmp_path)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/run_hip_tests.sbatch").touch()
    for name, field in (("a", "real"), ("b", "complex"), ("c", "pattern")):
        path = tmp_path / "data" / name / "same.mtx"
        path.parent.mkdir(parents=True)
        path.write_text(f"%%MatrixMarket matrix coordinate {field} general\n")
    monkeypatch.setattr(sys, "argv", ["runner", "--ops", "spmv", "--matrix", "data"])
    gates = []

    def bench(folder, gpu, group, op, alg, matrix, *args):
        (folder / f"{group}_{alg}.csv").write_text(f"matrix,status\n{matrix},PASS\n")
        if matrix.parent.name == "a" and group == "regular":
            raise RuntimeError("profile failed")
        return "ok"

    monkeypatch.setattr(runner, "accuracy", lambda d, g, group, op, mode: gates.append((group, mode)))
    monkeypatch.setattr(runner, "benchmark", bench)
    assert runner.main() == 1
    assert sorted(gates) == [(g, m) for g in ("mixed", "regular") for m in ("normal", "quick")]
    root = next(tmp_path.glob("hcu_profile_*"))
    with (root / "matrices.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["status"] for r in rows] == ["FAIL", "SKIP", "PASS"]
    with (root / "performance.csv").open() as stream:
        results = list(csv.DictReader(stream))
    assert len(results) == 12 and {r["folder"] for r in results} == {"matrix_00001", "matrix_00003"}


def test_hcu_profile_benchmark_only_keeps_nonraw_and_regular_vendor(tmp_path, monkeypatch):
    from tools import run_hcu_profile_checks as runner

    monkeypatch.chdir(tmp_path)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/run_hip_tests.sbatch").touch()
    (tmp_path / "sample.mtx").write_text("%%MatrixMarket matrix coordinate integer general\n")
    monkeypatch.setattr(sys, "argv", ["runner", "--ops", "spmv", "--benchmark-only", "--skip-mixed-vendor",
                                     "--matrix", "sample.mtx", "--regular", "2", "--mixed", "5"])
    calls = []

    def invoke(folder, gpu, name, entry, options):
        assert entry == "tests/test_spmv_csr.py"
        assert "--exclude-raw" in options and options[options.index("--profile") + 1] == "hipprof"
        assert ("--no-vendor" in options) == (gpu == 5)
        calls.append((gpu, options[options.index("--alg") + 1]))
        count = 4 if gpu == 5 else 2
        vendor = "SKIP" if gpu == 5 else "PASS"
        options[options.index("--csv") + 1].write_text(
            "status,gpu_logical_gbs,vendor_status,event_time_boundary,output_reused\n"
            + f"PASS,10,{vendor},outer_event_public_prepared_run,True\n" * count)
        for i in range(count):
            case = folder / (name + "_profiles") / str(i)
            case.mkdir(parents=True)
            (case / "summary.json").write_text(
                '{"tools":{"hipprof_trace":{"status":"PROFILE_OK"},"hipprof_pmc":{"status":"PROFILE_OK"}}}')

    monkeypatch.setattr(runner, "invoke", invoke)
    assert runner.main() == 0
    assert sorted(calls) == sorted((gpu, alg) for gpu in (2, 5) for alg in runner.ALGORITHMS["spmv"])


def test_hipprof_replays_real_benchmark_worker_in_separate_passes(tmp_path):
    import shlex
    functions = load_functions("tests/benchmark_utils.py", [
        "_profiler_command", "add_profiler_arguments", "validate_profiler_arguments", "_profile_csv_path"],
        sys=sys, _profile_python_launch_state=lambda: ("bootstrap", {}))
    parser = argparse.ArgumentParser()
    functions["add_profiler_arguments"](parser)
    args = parser.parse_args(["--profile", "hipprof"])
    args.alg, args.csv = "csr_owner_selective_tle_atomic", str(tmp_path / "results.csv")
    for op in ("spmv_csr", "spmm_csr"):
        functions["validate_profiler_arguments"](op, args, parser)
    for phase, options in (("trace", ["--hip-trace", "--output-type", "0"]), ("pmc", ["--pmc", "--pmc-type", "3"])):
        directory = tmp_path / phase
        payload = tmp_path / "run with spaces & quotes'" / "input.pt"
        cmd = functions["_profiler_command"]("hipprof_" + phase, "hipprof", payload, directory)
        assert cmd[1:4] == options
        assert cmd[cmd.index("-d") + 1] == str(directory)
        # Reproduce DTK joining argv before invoking the shell.
        worker = shlex.split(" ".join(cmd[cmd.index("-o") + 2:]))
        assert worker == [sys.executable, "-m", "tests.benchmark_utils", "--_profile-worker", str(payload)]


def test_hipprof_requires_completed_replay_and_matching_target_metrics(tmp_path):
    import json
    from tests.hipprof_utils import inspect_capture
    folder = tmp_path / "reports"
    folder.mkdir()
    worker = tmp_path / "worker.json"
    trace = folder / "result.json"
    pmc = folder / "result.csv"
    def status(phase, code=0, timed_out=False):
        return inspect_capture("hipprof_" + phase, folder, worker, code, timed_out)["status"]
    assert status("trace") == "PROFILE_ERROR"
    worker.write_text(json.dumps(dict(kernel_names=["alpha_selective_tle_kernel"])))
    trace.write_text(json.dumps({"traceEvents": [dict(name="hipLaunchKernel", ph="X", dur=3,
                                                       args=dict(kernel="alpha_selective_tle_kernel"))]}))
    assert status("trace") == "PROFILE_ERROR"
    kernel_csv = folder / "result.csv.kernel.csv"
    header = '"Name","Pars","Calls","TotalDurationNs","AverageNs","Percentage"\n'
    kernel_csv.write_text(header)
    assert status("trace") == "PROFILE_ERROR"
    kernel_csv.write_text(header + '"alpha_selective_tle_kernel","",3,7200,2400,100\n')
    assert status("trace") == "PROFILE_OK"
    kernel_csv.unlink()
    trace.write_text(json.dumps([dict(name="alpha_selective_tle_kernel", ph="X", dur=3)]))
    assert status("trace") == "PROFILE_OK"
    trace.write_text(json.dumps({"traceEvents": [
        dict(name="alpha_selective_tle_kernel", ph="X", dur="3", args=dict(BeginNs="10000", EndNs="13280")),
        dict(name="alpha_selective_tle_kernel", ph="X", dur="4", args=dict(BeginNs="15000", EndNs="19120"))]}))
    record = inspect_capture("hipprof_trace", folder, worker, 0, False)["first_target_record"]
    assert record["calls"] == 2 and record["total_duration_ns"] == 7400
    for contents in ("Kernel,SQ_WAVES\n", "Kernel,SQ_WAVES\nother,1\n",
                     "Kernel,Duration\nalpha_selective_tle_kernel,12\n",
                     "Kernel,SQ_WAVES\nalpha_selective_tle_kernel,nan\n"):
        pmc.write_text(contents)
        assert status("pmc") == "PROFILE_ERROR"
    pmc.write_text("Kernel,SQ_WAVES,TCC_HIT\nalpha_selective_tle_kernel,128,20\n")
    assert status("pmc") == "PROFILE_OK"
    assert status("pmc", code=1) == "PROFILE_ERROR"
    assert status("pmc", timed_out=True) == "PROFILE_TIMEOUT"


def test_dtk_counter_modes_keep_per_dispatch_units(tmp_path):
    from tests.hipprof_utils import _target_counters

    csv = tmp_path / "pmc_results_123.csv"
    csv.write_text('kernel-name,dispatch,vgpr,LDSBankConflict,L2ReadReqs,SizeOfL2Read\n'
                   'other,0,100,0,0,0\nrowboundary_stream_kernel,6,48,1.3,116078,7428992\n'
                   'rowboundary_stream_kernel,7,48,1.4,116078,7428992\n')
    records = list(_target_counters(csv, ["rowboundary_stream_kernel"]))
    assert [r["dispatch"] for r in records] == ["6", "7"]
    assert records[0]["SizeOfL2Read"] == 7428992 and records[0]["LDSBankConflict"] == 1.3
    txt = tmp_path / "pmc_results_456.txt"
    txt.write_text('kernel-name:"other"\n L2 cache hit rate 0(%)\n'
                   'kernel-name:"rowboundary_stream_kernel"\n L2 cache hit rate   83.87(%)\n')
    assert list(_target_counters(txt, ["rowboundary_stream_kernel"]))[0]["L2CacheHit"] == 83.87


def test_equal_condition_speedups_require_matching_dtype_samples_and_graph(tmp_path):
    import csv
    from tools.run_hcu_profile_checks import write_dispatch_csv

    def measurement(us):
        return dict(batch=16, repeats=15, warmup=5, event_us=us)

    ours = dict(public=measurement(50), graph=measurement(20), graph_status="verified")
    vendor = dict(public=measurement(70), graph=measurement(30), graph_status="verified")
    tools = {key: dict(status="PROFILE_OK", measurements=values)
             for key, values in [("hcu_dispatch", ours), ("hipsparse_dispatch", vendor)]}
    report = dict(case_id="a", identity=dict(case=dict(dtype="float64")), tools=tools,
                  resolved_metadata=dict(compute_dtype="float64", output_dtype="float64"))

    def read():
        path = tmp_path / "summary.csv"
        write_dispatch_csv(path, [report])
        with path.open() as stream:
            return next(csv.DictReader(stream))

    assert read()["graph_speedup"] == "1.5" and read()["public_speedup"] == "1.4"
    vendor["graph_status"] = "capture_failed"
    assert read()["graph_speedup"] == "" and read()["public_speedup"] == "1.4"
    vendor["public"]["batch"] = 1
    assert read()["public_speedup"] == ""
    vendor["public"]["batch"] = 16
    report["identity"]["case"]["dtype"] = "float32"
    assert read()["comparison_reason"] == "compute dtype mismatch" and read()["public_speedup"] == ""


def test_hipprof_missing_vendor_baseline_still_replays_and_preserves_formal_row(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import json
    from tests import hipprof_utils
    monkeypatch.setattr(hipprof_utils, "find_hipprof", lambda: "hipprof")
    monkeypatch.setitem(sys.modules, "flagsparse.sparse_operations._hcu", SimpleNamespace(is_hcu_runtime=lambda: True))
    saved = {}
    def replay(command, log, timeout, *, cwd=None):
        if saved["dispatch"]:
            assert command[1:4] == ["-m", "tests.benchmark_utils", "--_profile-worker"]
            Path(saved["diagnostics_path"]).write_text(json.dumps(dict(
                status="PROFILE_OK", graph_status="capture_failed", graph_reason="not supported",
                public={"submit_us": 23}, host_profile={"functions": []})))
            return 0, False
        target = Path(command[command.index("-d") + 1]) if "-d" in command else cwd
        assert cwd == (None if "--hip-trace" in command else target)
        Path(saved["diagnostics_path"]).write_text(json.dumps(dict(kernel_names=["shared_multipanel_kernel"])))
        if "--hip-trace" in command:
            (target / "result.json").write_text(json.dumps([dict(name="shared_multipanel_kernel", ph="X", dur=2)]))
        elif "--pmc-read" not in command:
            (target / "result.csv").write_text("Kernel,SQ_WAVES\nshared_multipanel_kernel,128\n")
        return 0, False
    scope = load_functions("tests/benchmark_utils.py", [
        "profile_benchmark_case", "_profile_csv_path", "_profiler_command", "_write_benchmark_state",
        "_profiler_summary_status"], Path=Path, sys=sys, _profile_process=replay,
        _profile_python_launch_state=lambda: ("bootstrap", {}), _profile_environment=lambda d: {},
        _profile_snapshot=lambda t: dict(spec={}, sha256="hash"),
        torch=SimpleNamespace(version=SimpleNamespace(hip="6.1"), save=lambda p, path: saved.update(p)))
    row = dict(status="PASS", alg="csr_shared_multipanel", backend="rocm", vendor_status="SKIP",
               vendor_ms=None, ms=0.25, compute_dtype="float32")
    args = SimpleNamespace(profile="hipprof", warmup=2, profile_iters=1, profile_timeout=20, csv=str(tmp_path / "run.csv"))
    original = row.copy()
    rhs = SimpleNamespace(device=SimpleNamespace(index=0, type="cuda"))
    result = scope["profile_benchmark_case"]("spmm_csr", args, row, (1, 2, 3), rhs, (4, 8), {})
    assert result["status"] == "PROFILE_OK" and row == original
    assert set(result["tools"]) == {"hipprof_trace", "hipprof_pmc"}
    assert saved["hipprof"] and saved["alg"] == row["alg"]
    assert result["formal_result"]["vendor_ms"] is None

    from tools.run_hcu_profile_checks import write_dispatch_csv
    args.hcu_dispatch, args.hipprof_pmc = True, "probe"
    row.update(alg="csr_rowboundary_stream_reduce", dtype="float64", output_dtype="float64")
    result = scope["profile_benchmark_case"]("spmv_csr", args, row, (1, 2, 3), rhs, (4, 8), {})
    tools = result["tools"]
    assert len(tools) == 6 and tools["hipprof_trace"]["status"] == "PROFILE_OK"
    assert tools["hipprof_pmc_read"]["status"] == "PROFILE_ERROR"
    assert "no nonempty files" in tools["hipprof_pmc_read"]["reason"]
    assert "-d" not in tools["hipprof_pmc_default"]["command"]
    assert "--pmc-write" in tools["hipprof_pmc_write"]["command"]
    assert tools["hcu_dispatch"]["status"] == "PROFILE_OK"
    assert "host_profile" not in tools["hcu_dispatch"]["measurements"]
    output = tmp_path / "dispatch.csv"
    write_dispatch_csv(output, [result])
    import csv
    with output.open() as stream:
        entry = next(csv.DictReader(stream))
    assert entry["public_submit_us"] == "23"
    assert entry["trace_kernel_us"] == "2.0"
    assert entry["graph_status"] == "capture_failed" and entry["graph_submit_us"] == ""
    row.update(dtype="float32")
    result = scope["profile_benchmark_case"]("spmv_csr", args, row, (1, 2, 3), rhs, (4, 8), {})
    assert set(result["tools"]) == {"hipprof_trace", "hcu_dispatch"}
    scope["_profile_tensor_spec"] = lambda t: dict(shape=[4], dtype="torch.float64")
    args.hipprof_pmc = "all"
    row.update(dtype="float64", vendor_backend="hipsparse", vendor_status="PASS")
    result = scope["profile_benchmark_case"]("spmv_csr", args, row, (1, 2, 3), rhs, (4, 8), {}, out=object())
    assert set(result["tools"]) == {"hipprof_trace", "hipprof_pmc", "hipprof_pmc_read", "hipprof_pmc_write",
                                    "hcu_dispatch", "hipsparse_dispatch"}
    assert saved["dispatch"] == "hipsparse_dispatch"


@pytest.mark.parametrize("graph_mode", ["valid", "unavailable", "stale", "unsafe"])
def test_dispatch_worker_never_substitutes_eager_for_graph(graph_mode, monkeypatch):
    import copy
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tests import hcu_dispatch
    from tests.ci.test_hip_spmv_policy import policy

    class Tensor:
        device, dtype = 0, "float32"

        def __init__(self, value):
            self.value = value

        def detach(self):
            return self

        def clone(self):
            return Tensor(self.value)

        def data_ptr(self):
            return id(self)

        def fill_(self, value):
            self.value = value

        def neg_(self):
            self.value *= -1

        def __neg__(self):
            return Tensor(-self.value)

    def assert_close(actual, reference, **kwargs):
        assert actual.value == reference.value

    x, out = Tensor(7), Tensor(0)

    def public(prepared, rhs, *, out, return_meta=False, **kwargs):
        out.fill_(2 * rhs.value)
        return (out, 0, {"alg_resolved": "rowboundary"}) if return_meta else out

    def graph():
        assert graph_mode != "unsafe", "unsafe routes must never start capture"
        if graph_mode == "unavailable":
            raise RuntimeError("capture unavailable")
        return SimpleNamespace(replay=lambda: out.fill_(14 if graph_mode == "stale" else 2 * x.value))

    cuda = SimpleNamespace(Stream=lambda device: 1, stream=lambda stream: nullcontext(), synchronize=lambda d: None,
                           CUDAGraph=graph, current_stream=lambda: 1, graph=lambda g, stream: nullcontext())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, testing=SimpleNamespace(assert_close=assert_close)))
    monkeypatch.setitem(sys.modules, "tests.pytest.accuracy_utils", SimpleNamespace(close_tolerances=lambda d: (0, 0)))
    module = SimpleNamespace(flagsparse_spmv_csr_run=public, _csr_config=policy,
                             _execute_spmv_route_with_fallback=lambda p, rhs, y: (public(p, rhs, out=y),))
    prepared = SimpleNamespace(alg="csr_rowboundary_stream_reduce", transpose=graph_mode == "unsafe")
    monkeypatch.setattr(hcu_dispatch, "_sample", lambda cuda, fn, batch=16: dict(batch=batch, event_us=fn().value))
    reports = []
    with pytest.raises(AssertionError) if graph_mode == "stale" else nullcontext():
        hcu_dispatch.study(module, prepared, x, {"out": out}, {"alg_resolved": "rowboundary"},
                           lambda state: reports.append(copy.deepcopy(state)))
    result = reports[-1]
    assert result["public"] == result["route"] and result["host_profile"]["functions"]
    assert result["graph_status"] == {"valid": "verified", "unavailable": "capture_failed",
                                      "stale": "replay_failed", "unsafe": "skipped"}[graph_mode]
    if graph_mode == "unsafe":
        assert "transpose" in result["graph_reason"]
    assert ("graph" in result) == (graph_mode == "valid")
    assert (result["status"] == "PROFILE_ERROR") == (graph_mode == "stale")


@pytest.mark.parametrize("version,hcu,storage,blocked", [
    (300001, True, "bfloat16", True),
    (300001, True, "float16", False),
    (300001, False, "bfloat16", False),
    (301000, True, "bfloat16", False),
])
def test_hipsparse_csr_bf16_guard_precedes_native_descriptor(monkeypatch, version, hcu, storage, blocked):
    import ctypes
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    torch = pytest.importorskip("torch")
    from tests import cusparse_generic_baseline as baseline

    monkeypatch.setitem(sys.modules, "flagsparse.sparse_operations._hcu",
                        SimpleNamespace(is_hcu_runtime=lambda: hcu))
    def set_version(handle, ptr):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = version
        return 0

    lib = Mock()
    lib.hipsparseGetVersion.side_effect = set_version
    lib.hipsparseCreate.return_value = lib.hipsparseSetStream.return_value = 0
    lib.hipsparseCreateCsr.return_value = 3
    monkeypatch.setattr(baseline.ctypes, "CDLL", lambda name: lib)
    monkeypatch.setattr(baseline.ctypes.util, "find_library", lambda name: name)
    monkeypatch.setattr(torch.version, "hip", "6.1.25065")
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=1))

    def tensor(dtype):
        return SimpleNamespace(dtype=dtype, device=torch.device("cuda:0"), ndim=1,
                               is_contiguous=lambda: True, numel=lambda: 1, data_ptr=lambda: 19)

    a, index = tensor(getattr(torch, storage)), tensor(torch.int32)
    with pytest.raises(NotImplementedError if blocked else RuntimeError, match="CreateCsr") as exc:
        baseline.prepare_spmv("csr", (a, index, index), (1, 1), a, tensor(torch.float32),
                              "non", torch.float32, backend="rocm")
    assert lib.hipsparseCreateCsr.call_count == int(not blocked)
    lib.hipsparseDestroy.assert_called_once()
    if blocked:
        assert exc.value.vendor_metadata["vendor_probe_stage"] == "before_CreateCsr"
        assert exc.value.vendor_metadata["vendor_status_code"] is None


def test_dispatch_sample_reports_separate_per_call_intervals(monkeypatch):
    from types import SimpleNamespace
    from tests import hcu_dispatch

    ticks = iter([0, 4000, 10000, 15000, 23000, 29000])
    monkeypatch.setattr(hcu_dispatch, "perf_counter_ns", lambda: next(ticks))
    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None, elapsed_time=lambda end: 0.006)
    result = hcu_dispatch._sample(SimpleNamespace(Event=lambda **kw: event), lambda: None, repeats=2, batch=2)
    assert [result[k] for k in ("submit_us", "event_us", "wall_us")] == [3, 3, 6]


def test_hipprof_tracks_actual_spmv_launches_and_restores_jit(tmp_path):
    from types import SimpleNamespace
    from tests.hipprof_utils import inspect_capture, track_spmv_launches
    import json

    class Jit:
        def run(self, kernel, *, warmup=False):
            return kernel

    original = Jit.run
    names = {"existing_raw_kernel"}
    jit = Jit()
    with pytest.raises(RuntimeError, match="sentinel"):
        with track_spmv_launches(Jit, names):
            jit.fn = SimpleNamespace(__module__="other.module")
            jit.run(SimpleNamespace(name="unrelated"))
            jit.fn.__module__ = "flagsparse.sparse_operations._spmv_csr_kernels"
            jit.run(SimpleNamespace(name="compile_only"), warmup=True)
            kernel = SimpleNamespace(name="segment_kernel")
            assert jit.run(kernel, warmup=False) is kernel
            jit.run(SimpleNamespace(metadata=SimpleNamespace(name="finish_kernel")))
            raise RuntimeError("sentinel")
    assert Jit.run is original
    assert names == {"existing_raw_kernel", "segment_kernel", "finish_kernel"}
    state = tmp_path / "worker.json"
    state.write_text(json.dumps(dict(kernel_names=sorted(names))))
    (tmp_path / "trace.kernel.csv").write_text(
        "Name,Calls,TotalDurationNs\nunrelated,1,500\nsegment_kernel,1,123\nfinish_kernel,1,234\n")
    result = inspect_capture("hipprof_trace", tmp_path, state, 0, False)
    assert result["status"] == "PROFILE_OK" and result["matched_records"] == 2
    (tmp_path / "pmc.csv").write_text("kernel-name,Wavefronts\nunrelated,12\nsegment_kernel,42\n")
    pmc = inspect_capture("hipprof_pmc", tmp_path, state, 0, False)
    assert pmc["status"] == "PROFILE_OK" and pmc["matched_records"] == 1


def test_hip_worker_disables_only_soft_core_limit(monkeypatch):
    from types import SimpleNamespace
    from tests import hipprof_utils

    limits = {}
    monkeypatch.setattr(hipprof_utils, "os", SimpleNamespace(name="posix"))
    monkeypatch.setitem(sys.modules, "resource", SimpleNamespace(
        RLIMIT_CORE=4, getrlimit=lambda key: (65536, 131072), setrlimit=limits.__setitem__))
    hipprof_utils.disable_worker_core_dumps()
    assert limits == {4: (0, 131072)}


@pytest.mark.parametrize("storage", ["float16", "bfloat16"])
@pytest.mark.parametrize("output", ["same", "float32"])
def test_hip_low_precision_candidates_require_native_probe(storage, output):
    reason = load_functions("tests/cusparse_generic_baseline.py", ["hipsparse_precision_reason"])["hipsparse_precision_reason"]
    # A candidate is deliberately not advertised as supported by every DCU SDK.
    assert reason(storage, storage, storage if output == "same" else output, "float32") is None


@pytest.mark.parametrize("types", [
    ("float16", "float16", "float16", "float16"),
    ("float16", "bfloat16", "float32", "float32"),
    ("float16", "float32", "float32", "float32"),
    ("float32", "float32", "float16", "float32"),
    ("bfloat16", "bfloat16", "float64", "float32"),
])
def test_unsupported_low_precision_is_not_replaced_by_promoted_baseline(types):
    reason = load_functions("tests/cusparse_generic_baseline.py", ["hipsparse_precision_reason"])["hipsparse_precision_reason"]
    assert "requested " + "/".join(types) in reason(*types)


@pytest.mark.parametrize("status,exception", [(4, NotImplementedError), (8, NotImplementedError),
    (10, NotImplementedError), (3, RuntimeError), (2, RuntimeError), (6, RuntimeError)])
def test_native_probe_retains_version_and_does_not_hide_invalid_or_execution_errors(status, exception):
    from types import SimpleNamespace

    path = ROOT / "tests/cusparse_generic_baseline.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    prepare = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_prepare_registered_generic")
    check = next(node for node in prepare.body if isinstance(node, ast.FunctionDef) and node.name == "check")
    tensor = SimpleNamespace(dtype="float16")
    namespace = dict(capability=dict(vendor_version=301000, vendor_backend="hipsparse"), hip=True,
                     prefix="hipsparse", fmt="csr", arrays=(tensor,), rhs=tensor, out=tensor, op_a="non", op_b="non")
    exec(compile(ast.Module(body=[check], type_ignores=[]), str(path), "exec"), namespace)
    with pytest.raises(exception) as caught:
        namespace["check"](status, "SpMM_bufferSize")
    assert caught.value.vendor_metadata == dict(vendor_version=301000, vendor_backend="hipsparse",
                                               vendor_status_code=status, vendor_probe_stage="SpMM_bufferSize")


@pytest.mark.parametrize("kind", ["spmv", "spmm"])
@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
def test_all_six_regular_clis_accept_metrics_and_explicit_disable(kind, fmt):
    names = ["add_profiler_arguments", "add_type_combo_arguments", "parse_vendor_options",
             "validate_profiler_arguments", "_profile_csv_path", "run_type_combo_benchmark"]
    scope = load_functions("tests/benchmark_utils.py", names, sys=sys)
    parser = argparse.ArgumentParser()
    scope["add_type_combo_arguments"](parser, spmm=kind == "spmm")
    args = parser.parse_args(["--perf-metrics"])
    assert scope["run_type_combo_benchmark"](kind + "_" + fmt, args, parser, argv=[]) is False
    if kind == "spmv" and fmt == "coo":
        assert args.alg == "auto"
    assert parser.parse_args(["--perf-metrics", "--no-perf-metrics"]).perf_metrics is False
    assert parser.parse_args(["--no-perf-metrics", "--perf-metrics"]).perf_metrics is True


def test_hip_rates_use_full_event_time_and_are_never_hbm_measurements():
    work = load_functions("tests/utils.py", ["sparse_work_metrics"])["sparse_work_metrics"]
    row = work(operator="spmm_csc", shape=(3, 5), nnz=7, dense_cols=9,
               a_dtype="bfloat16", rhs_dtype="bfloat16", output_dtype="float32",
               index_dtype="int64", indptr_dtype="int32", op="trans", ms=4.0, gpu_ms=2.0)
    assert row["logical_bytes"] == 7 * (2 + 8) + 6 * 4 + 7 * 9 * 2 + 5 * 9 * 4
    assert row["useful_flops"] == 126
    assert row["gpu_logical_gbs"] == row["logical_bytes"] / 2e6
    assert row["gpu_gnnz_s"] == 7 / 2e6
    assert row["metrics_gpu_time_basis"] == "full_native_run_gpu_event"
    assert "not_measured_hbm" in row["metrics_traffic_kind"]
    assert "atomics" in row["metrics_excludes"]


def test_unavailable_accounting_does_not_turn_accuracy_into_failure():
    metrics = load_functions("tests/benchmark_utils.py", ["regular_sparse_metrics"])["regular_sparse_metrics"]
    original = dict(status="PASS", ms=2.0, gpu_ms=1.0)
    parameters = dict(operator="spmm_csc", shape=(3, 5), nnz=7, dtype="complex64", index_dtype="int32")
    result = metrics(original, **parameters)
    assert result["metrics_model"] == "not_applicable"
    assert "useful_gflops" not in result
    assert original == dict(status="PASS", ms=2.0, gpu_ms=1.0)
    result = metrics(original, **dict(parameters, dtype="float16"), fallback_reason="FP16 promoted to FP32")
    assert result["metrics_reason"] == "FP16 promoted to FP32"
    assert "gpu_logical_gbs" not in result


def test_reference_bandwidth_requires_provenance_and_is_not_utilization():
    metrics = load_functions("tests/benchmark_utils.py", ["regular_sparse_metrics"])["regular_sparse_metrics"]
    arguments = dict(operator="spmv_csr", shape=(3, 5), nnz=7, dtype="float32", index_dtype="int32")
    with pytest.raises(ValueError, match="source"):
        metrics(dict(ms=2.0, gpu_ms=1.0), **arguments, reference_options=dict(reference_gbs=1000.0))
    result = metrics(dict(ms=2.0, gpu_ms=1.0), **arguments,
                     reference_options=dict(reference_gbs=1000.0, bandwidth_source="measured copy benchmark"))
    assert result["gpu_logical_bw_ratio"] == result["gpu_logical_gbs"] / 1000.0
    assert not any("utilization" in key for key in result)
