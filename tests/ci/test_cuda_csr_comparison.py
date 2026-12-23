"""CPU checks for the CUDA-only public benchmark and its independent controls."""
import argparse
import csv
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

import benchmark_utils as utils
from flagsparse.sparse_operations import _spmv_csr_benchmark as bench
from tests import cusparse_generic_baseline as vendor
from tests import test_spmv_csr as cli
from tools import run_cuda_spmv_csr_raw as sweep


@pytest.mark.parametrize("fs,cu,compute,verified,strict", [
    ("PASS", "PASS", "float32", 2., 2.),
    ("PASS", "PASS", "float64", 2., None),
    ("FAIL", "PASS", "float32", None, None),
    ("PASS", "FAIL", "float32", None, None),
    ("FAIL", "FAIL", "float32", None, None),
])
def test_speedups_are_gated_by_both_statuses(fs, cu, compute, verified, strict):
    row = dict(ms=.25, vendor_ms=.5, compute_dtype=compute,
               vendor_compute_dtype="float32", status=fs, vendor_status=cu)
    result = utils.cuda_csr_comparison(row)
    assert result["raw_speedup_vs_vendor"] == 2
    assert result["speedup_vs_vendor"] == verified
    assert result["strict_speedup_vs_vendor"] == strict
    assert bool(result["comparison_reason"]) == (strict is None)
    row.update(vendor_ms=float("nan"))
    assert utils.cuda_csr_comparison(row)["raw_speedup_vs_vendor"] is None


@pytest.mark.parametrize("prebound", [True, False])
def test_counts_frozen_before_host_and_diagnostic_calls(monkeypatch, prebound):
    plan = SimpleNamespace(data=torch.ones(1), n_rows=1, n_cols=1, transpose=False, calls=0)

    def run(prepared, x, *, out, **kwargs):
        prepared.calls += 1
        if kwargs.get("return_meta"):
            out.fill_(float("nan"))
            return out, dict(process_cpu_ms=0.0)
        return out.copy_(x)

    def events(fn, warmup, iters, *, samples_out):
        for _ in range(1 + warmup):
            fn()
        for _ in range(iters):
            out = fn()
            samples_out.append(.25)
        return out, .25

    def stats(prepared):
        hits = prepared.calls - 1 if prebound else 0
        return dict(cuda_launch_mode="v2", cuda_launch_hits=hits,
                    cuda_prebound_hits=hits, cuda_stage_hits=0,
                    cuda_launch_reason="", cuda_launch_misses=1, cuda_launch_fallbacks=0)

    monkeypatch.setitem(sys.modules, "flagsparse.sparse_operations._spmv_cuda_launch",
                        SimpleNamespace(launch_stats=stats))
    monkeypatch.setattr(bench, "_spmv_device_context", lambda dev: nullcontext())
    monkeypatch.setattr(bench, "event_benchmark", events)
    monkeypatch.setattr(bench, "flagsparse_spmv_csr_run", run)
    def sample_host(fn, iters, *, samples_out):
        samples_out.extend([.1] * iters)
        return float(fn().item())
    monkeypatch.setattr(bench, "cuda_submission_ms", sample_host)
    samples = []
    result, meta = bench.measure_route(plan, torch.ones(1), 2, 4, samples_out=samples, cuda_public=True)
    assert samples == [.25] * 4 and result.item() == 1
    assert meta["cuda_prebound_hits"] == (6 if prebound else 0) and meta["cuda_launch_misses"] == 1
    assert bool(meta["cuda_launch_reason"]) != prebound
    assert plan.calls == 10 and meta["ms"] == .25
    assert meta["host_submit_samples_ms"] == [.1] * 4


def test_host_samples_retain_outliers(monkeypatch):
    monkeypatch.setattr(bench.common, "_ACCEL", SimpleNamespace(synchronize=lambda: None))
    clock = iter([0, 5000, 10000, 15000, 20000, 120000])
    monkeypatch.setattr("time.perf_counter_ns", lambda: next(clock))
    samples = []
    assert bench.cuda_submission_ms(lambda: None, 3, samples_out=samples) == .005
    assert samples == [.005, .005, .1]


def test_legacy_diagnostic_does_not_use_reused_output():
    calls = []
    x = torch.ones(1)
    def run(plan, rhs, **kwargs):
        calls.append(kwargs)
        return rhs.clone(), .25, dict(gpu_ms=.25, process_cpu_ms=0.0)
    data = utils._cuda_csr_internal_control(run, None, x, x.dtype, x, (1.e-6, 1.e-6), 2, 3)
    assert data["legacy_internal_status"] == "PASS" and data["legacy_internal_ms"] == .25
    assert data["legacy_internal_output_reused"] is False
    assert data["legacy_internal_samples_ms"]["gpu_ms"] == [.25] * 3
    assert calls == [dict(out_dtype=x.dtype, return_time=True, return_meta=True)] * 6


@pytest.mark.parametrize("failure", [False, True])
def test_cupy_control_keeps_native_result_on_error(tmp_path, monkeypatch, failure):
    seen = []

    def isolated(payload, log_prefix, **kwargs):
        seen.append(log_prefix)
        if payload.get("cuda_cupy_fp64_control"):
            if failure:
                raise RuntimeError("control failed")
            return dict(vendor_backend="cupy_cusparse", vendor_status="PASS", vendor_ms=.85)
        return dict(vendor_backend="cusparse", vendor_status="PASS", vendor_ms=.5,
                    vendor_cuda_samples_ms="[0.5,0.5]")

    monkeypatch.setattr(vendor, "benchmark_isolated", isolated)
    v = torch.ones(1, dtype=torch.float64)
    i, p = torch.tensor([0]), torch.tensor([0, 1])
    args = argparse.Namespace(cuda_csr_public=True, csv_csr=str(tmp_path / "run.csv"),
                              warmup=2, iters=2, vendor_timeout=30)
    r = cli._csr_native_vendor(v, i, p, v, (1, 1), "non", v, 1e-7, 1e-7, args, 1)
    assert len(set(seen)) == 2
    assert r["vendor_status"] == "PASS" and r["vendor_ms"] == .5
    assert r["vendor_cuda_samples_ms"] == "[0.5,0.5]"
    assert r["cupy_fp64_status"] == ("ERROR" if failure else "PASS")
    assert r["cupy_fp64_ms"] == (None if failure else .85)
    cli._csr_native_vendor(v.float(), i, p, v.float(), (1, 1), "non", v.float(), 1e-5, 1e-5, args, 2)
    assert len(seen) == 3


def test_cupy_control_checks_output_and_rejects_unrelated_backends(monkeypatch):
    x = torch.ones(2, dtype=torch.float64)
    payload = dict(backend="cuda", fmt="csr", op_a="non", output_dtype=x.dtype, matrix=False,
                   shape=(2, 2), warmup=1, iters=2, rtol=1e-7, atol=1e-7, golden=x)
    timing = dict(vendor_backend="cupy_cusparse", vendor_ms=.5, values=torch.zeros_like(x))
    monkeypatch.setattr(bench, "measure_vendor", lambda *args: dict(timing))
    result = vendor._cuda_cupy_fp64_control(payload, (x, None, None), x)
    assert result["vendor_status"] == "FAIL" and result["vendor_ms"] == .5
    timing.update(vendor_backend="torch")
    result = vendor._cuda_cupy_fp64_control(payload, (x, None, None), x)
    assert result["vendor_status"] == "SKIP" and "vendor_ms" not in result


def test_sweep_counts_actual_modes_and_verifies_cli_seed(tmp_path):
    paths = [tmp_path / "example.mtx"]
    output = tmp_path / "run.csv"
    alg = "row_vector"
    args = sweep.command(paths, "non", [alg], "regular", ["float64"], output, cuda_public=True, rhs_seed=2026)
    parser = cli.parser()
    utils.add_type_combo_arguments(parser)
    assert parser.parse_args(args[2:]).cuda_csr_rhs_seed == 2026
    row = dict(matrix=paths[0].name, dtype="float64", op="non", alg=alg, alg_resolved=alg, status="PASS",
               event_time_boundary="outer_event_public_prepared_run", output_reused=True, host_submit_ms=.1,
               cuda_launch_mode="v2", cuda_prebound_hits=60, ms=.12, vendor_backend="cusparse", vendor_status="PASS",
               vendor_ms=.06, vendor_compute_dtype="float64", vendor_host_submit_ms=.03, speedup_vs_vendor=.5,
               cupy_fp64_ms=.095, cupy_fp64_status="PASS")
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    def audit(mode):
        return sweep.audit(output, paths, "non", [alg], ["float64"], cuda_public=True, launch_mode=mode)
    report = audit("v2")
    assert report["all_pass"] and report["verified_vendor_pairs"] == 1
    assert report["cuda_prebound_hits_rows"] == 1 and report["cupy_fp64_valid_matrices"] == 1
    assert not audit("jit")["all_pass"]
