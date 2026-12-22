"""CPU checks for CUDA profiler reports, independent of GPU and Nsight availability."""
from collections import Counter
import csv
import json

import pytest

from tools import run_cuda_spmv_csr_profile as profile


@pytest.mark.parametrize("kernel,instances,ncu,requested,expected", [
    ("portfolio_raw_kernel", 3, "PROFILE_OK", "both", "PASS"),
    ("portfolio_raw_kernel", 3, "PROFILE_UNAVAILABLE", "both", "PARTIAL"),
    ("portfolio_raw_kernel", 3, "PROFILE_UNAVAILABLE", "ncu", "FAILED"),
    ("portfolio_raw_kernel", 3, "PROFILE_TIMEOUT", "both", "FAILED"),
    ("portfolio_raw_kernel", 1, "PROFILE_OK", "nsys", "FAILED"),
    ("fill_kernel", 3, "PROFILE_OK", "nsys", "FAILED"),
    ("", 0, "PROFILE_OK", "nsys", "FAILED"),
])
def test_profile_requires_actual_capture(tmp_path, kernel, instances, ncu, requested, expected):
    folder = tmp_path / "smoke_profiles" / "case"
    folder.mkdir(parents=True)
    alg = "csr_alpha_scalar_raw"
    case = dict(matrix="tiny", dtype="float32", alg=alg, alg_resolved=alg, op="non")
    trace = dict(status="PROFILE_OK", diagnostics_status="WARNINGS", warnings=["CUPTI warning"])
    report = dict(identity=dict(case=case, out_reused=True), formal_result=dict(status="PASS", ms=0.1),
                  tools=dict(nsys=trace, ncu=dict(status=ncu)))
    (folder / "summary.json").write_text(json.dumps(report))
    (folder / "nsys.nsys-rep").write_bytes(b"trace")
    (folder / "nsys_stats_cuda_gpu_kern_sum.csv").write_text(
        f"Instances,Total Time (ns),Avg (ns),Name\n{instances},150,50,{kernel}\n")
    (folder / "ncu.ncu-rep").write_bytes(b"metrics")
    (folder / "ncu_metrics.csv").write_text('ID,Kernel Name,metric\n,,bytes\n0,portfolio_raw_kernel,32\n')
    cases = Counter([("tiny", "float32", alg)])
    assert profile.summarize(tmp_path, cases, requested, 3) == expected
    assert "CUPTI warning" in (tmp_path / "overview.csv").read_text()
    if expected in ("PASS", "PARTIAL"):
        with (tmp_path / "kernels.csv").open() as stream:
            row, = csv.DictReader(stream)
        assert row["kernel"] == kernel and row["avg_ns"] == "50"
    assert profile.summarize(tmp_path, cases + cases, requested, 3) == "FAILED"


def test_ncu_empty_metric_export_fails(tmp_path):
    (tmp_path / "ncu.ncu-rep").write_bytes(b"report")
    (tmp_path / "ncu_metrics.csv").write_text("ID,Kernel Name,metric\n,,bytes\n")
    status = profile.captured("ncu", {"status": "PROFILE_OK"}, tmp_path, "csr_alpha_scalar_raw")
    assert status == "NO_KERNEL_DATA"
