"""CUDA SpMV Non coverage and event boundaries, exercised with CPU test doubles."""
import csv
from contextlib import nullcontext
import importlib
import importlib.metadata
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
import flagsparse as fs
from flagsparse.sparse_operations import _common as common
from flagsparse.sparse_operations import _spmv_csr_benchmark as bench
from flagsparse.sparse_operations import _spmv_csr_config as policy
from tools import run_cuda_spmv_csr_raw as sweep


def test_all_real_non_routes(monkeypatch):
    original = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.7.0" if name == "flagtree" else original(name))
    names = sweep.select(policy, "non", all_algorithms=True)
    raw = sweep.select(policy, "non", raw_only=True)
    assert len(names) == len(set(names)) == 51 and len(raw) == 12
    assert set(policy.ALGORITHMS) - set(names) == {"csr_transpose_sharded_atomic", "csr_alpha_transpose_raw"}
    assert set(raw) <= set(names)
    for combo in sweep.REGULAR + sweep.MIXED:
        parts = combo.split(":")
        actual = fs.list_spmv_csr_algorithms("non", parts[0], "cuda", rhs_dtype=parts[0], out_dtype=parts[-1])
        assert list(actual) == names


def test_submission_timer_excludes_drain(monkeypatch):
    clock = [0]
    def advance(ns):
        clock[0] += ns
    monkeypatch.setattr(common, "_ACCEL", SimpleNamespace(synchronize=lambda: advance(1000000)))
    monkeypatch.setattr("time.perf_counter_ns", lambda: clock[0])
    assert bench.cuda_submission_ms(lambda: advance(2000), 3) == 0.002
    assert clock[0] == 4006000


def test_raw_audit_requires_real_identity_and_valid_fp64(tmp_path):
    path = tmp_path / "results.csv"
    alg = "csr_alpha_vector_raw"
    row = dict(matrix="one.mtx", op="non", alg=alg, alg_resolved=alg, dtype="float64", status="PASS",
               ms=1, host_submit_ms=.5, event_time_boundary="outer_event_public_prepared_run",
               output_reused=True, raw_cache_key="1"*64, raw_compiled_source_sha256="2"*64,
               vendor_backend="cusparse", vendor_status="PASS", vendor_ms=.2,
               vendor_compute_dtype="float64", vendor_host_submit_ms=.1)

    def check(**changes):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(dict(row, **changes))
        return sweep.audit(path, [tmp_path / "one.mtx"], "non", [alg], ["float64"],
                           raw_names=[alg], cuda_public=True, require_fp64=True)

    result = check()
    assert result["all_pass"] and result["raw_pass"] == result["raw_expected"] == 1
    for changes in (dict(vendor_status="SKIP"), dict(vendor_compute_dtype="float32"),
                    dict(raw_cache_key=""), dict(raw_compiled_source_sha256=""), dict(host_submit_ms=0),
                    dict(alg_resolved="legacy_rowpar"), dict(output_reused=False), dict(status="FAIL")):
        assert not check(**changes)["all_pass"]


@pytest.mark.parametrize("group,types", [("mixed", sweep.MIXED), ("regular", sweep.REGULAR)])
def test_public_cli_and_audit(monkeypatch, tmp_path, group, types):
    import benchmark_utils as utils
    from tests import test_spmv_csr as cli
    from tests import cusparse_generic_baseline as vendor
    import tests
    csr = importlib.import_module("flagsparse.sparse_operations.spmv_csr")
    accel = SimpleNamespace(synchronize=lambda: None, manual_seed=lambda seed: None,
                            is_available=lambda: True, get_device_name=lambda device: "test")
    monkeypatch.setattr(common, "_ACCEL", accel)
    monkeypatch.setattr(common, "_ACCEL_DEVICE_TYPE", "cpu")
    monkeypatch.setattr(common, "_backend_name", lambda: "cuda")
    monkeypatch.setattr(utils, "ACCEL", accel)
    monkeypatch.setattr(utils, "accelerator_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(bench, "_spmv_device_context", lambda dev: nullcontext())
    monkeypatch.setitem(sys.modules, "q4_variant_bench", SimpleNamespace())

    def load(path, dtype, device):
        return torch.ones(1, dtype=dtype), torch.tensor([0]), torch.tensor([0, 1]), (1, 1)
    monkeypatch.setattr(tests, "mtx_fast", SimpleNamespace(load_csr=load), raising=False)
    monkeypatch.setattr(cli, "load_mtx_to_csr_torch", load)
    matrix = SimpleNamespace(indptr=[0, 1])
    sparse = SimpleNamespace(csr_matrix=lambda *a, **k: type("Identity", (), {
        "tocsr": lambda self: matrix, "__matmul__": lambda self, x: x})())
    monkeypatch.setitem(sys.modules, "scipy", SimpleNamespace(sparse=sparse))
    monkeypatch.setitem(sys.modules, "scipy.sparse", sparse)
    name = "csr_subgroup_pair_mixed"
    calls = []

    def prepare(data, *args, **kwargs):
        return SimpleNamespace(data=data, n_rows=1, n_cols=1, config={}, transpose=False, backend_caps=None)

    def run(prepared, x, *, out, **kwargs):
        calls.append((out, kwargs))
        if not kwargs.get("return_meta"):
            return out.copy_(x)
        out.fill_(float("nan"))  # A diagnostics overwrite must not change the measured result.
        meta = dict(alg_resolved=name, process_cpu_ms=0., compute_dtype=policy.compute_dtype(name, x.dtype),
                    indptr_dtype="int32", gpu_ms=77.)
        return (out, 77., meta) if kwargs.get("return_time") else (out, meta)

    def events(fn, warmup, iters, *, samples_out):
        assert (warmup, iters) == (10, 50)
        samples_out.extend([0.25] * iters)
        first = fn()
        assert fn() is first and not calls[-1][1] and not calls[-2][1]
        return first, 0.25

    def isolated(payload, **kwargs):
        assert payload["backend"] == "cuda" and payload["cuda_csr_public"] and not payload.get("hcu_csr_event")
        return dict(vendor_status="PASS", vendor_backend="cusparse", vendor_ms=0.125,
                    vendor_compute_dtype=policy.dtype_name(payload["compute_dtype"]), vendor_host_submit_ms=0.01)

    for module in (fs, csr):
        monkeypatch.setattr(module, "prepare_spmv_csr", prepare)
        monkeypatch.setattr(module, "flagsparse_spmv_csr_run", run)
    monkeypatch.setattr(bench, "flagsparse_spmv_csr_run", run)
    monkeypatch.setattr(bench, "event_benchmark", events)
    monkeypatch.setattr(vendor, "benchmark_isolated", isolated)
    paths, output = [tmp_path / "identity.mtx"], tmp_path / "results.csv"
    args = sweep.command(paths, "non", [name], group, types, output, cuda_public=True)
    cli.main(args[2:])
    report = sweep.audit(output, paths, "non", [name], types, cuda_public=True, require_fp64=True)
    assert report["all_pass"], report
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(types)
    for r in rows:
        assert float(r["ms"]) == 0.25 and float(r["vendor_host_submit_ms"]) == 0.01
        assert float(r["speedup_vs_vendor"]) == 0.5 and r["vendor_binding"] == "isolated_c_api"
    assert not sweep.audit(output, paths, "non", [name], types, cuda_public=True, raw_names=[name])["all_pass"]
