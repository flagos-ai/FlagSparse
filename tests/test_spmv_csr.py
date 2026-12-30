#!/usr/bin/env python3
"""CSR SpMV benchmark entry point (not a pytest accuracy module)."""

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path

__test__ = False
ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "matrix",
    "dtype",
    "index_dtype",
    "indptr_dtype",
    "op",
    "alg",
    "m",
    "n",
    "nnz",
    "status",
    "reason",
    "ref",
    "max_error",
    "ms",
    "gpu_ms",
    "process_cpu_ms",
    "vendor_ms",
    "vendor_backend",
    "vendor_alg",
    "vendor_status",
    "vendor_reason",
    "vendor_max_error",
    "speedup_vs_vendor",
    "alg_requested",
    "alg_resolved",
    "implementation_version",
    "backend",
    "target",
    "arch",
    "config",
    "config_source",
    "config_rejections",
    "compute_dtype",
    "component_dtype",
    "transpose_strategy",
    "input_indices_dtype",
    "input_indptr_dtype",
    "indices_dtype",
    "actual_indptr_dtype",
    "index_fallback_applied",
    "index_fallback_reason",
    "device",
    "torch_version",
    "triton_version",
    "hip_version",
    "cuda_version",
    "python_version",
    "commit",
    "warmup",
    "iters",
    "execution_path",
    "workspace_peak_bytes",
    "long_row_capacity",
    "job_capacity",
    "descriptor_bytes",
    "numeric_workspace_bytes",
    "queue_count_readback",
    "plan_strategy",
    "alpha_mode", "boundary_batches", "shared_static_capacity_bytes", "alpha_family",
    "raw_tile_capacity", "raw_shared_capacity_bytes", "raw_cache_key",
    "raw_compiled_source_sha256", "raw_target_arch", "raw_compiler_version",
    "output_buffer_identity",
    "descriptor_peak_bytes",
    "output_shards",
    "atomic_buffer",
    "initialization",
    "output_conversion",
    "x_stride",
    "y_stride",
    "validation",
    "sample_rule",
    "owner_search", "single_row_fastpath", "atomic_mode", "nnz_tile_count",
    "grid_capacity", "task_acquisition", "csr_structure", "row_queue_capacity", "floating_point_atomic",
    "consumer_grid_blocks", "consumer_grid_limit", "consumer_rounds_capacity",
    "cooperative_parts", "row_grid_blocks", "partial_slot_capacity", "medium_queue_capacity", "long_queue_capacity", "medium_grid_blocks", "medium_grid_limit", "medium_rounds_capacity", "long_row_grid_blocks", "long_consumer_grid_blocks",
    "long_schedule", "ticket_batch", "long_worker_programs", "long_worker_limit", "task_capacity", "ticket_counter_dtype", "ticket_counter_max_bound",
]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="*", help="MatrixMarket files or directories")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--standard-input", action="store_true",
                   help="fixed real CSR inputs and extended CPU row checks, native timing")
    p.add_argument("--hcu-mixed-row-check", action="store_true",
                   help="check HCU mixed CSR rows with the original seed-2026 random RHS")
    p.add_argument("--manifest-dir", type=Path,
                   help="verify a standard dataset directory using its JSON and matrix_check.csv")
    p.add_argument("--dtypes", "--dtype", default="float32,float64")
    p.add_argument("--index-dtypes", "--index-dtype", default=None)
    p.add_argument(
        "--indptr-dtypes",
        default=None,
        help="defaults to index dtype; comma-separated for mixed indices",
    )
    p.add_argument("--ops", default="non", help="non,trans,conj or all")
    p.add_argument(
        "--alg",
        default="auto",
        help=(
            "auto, compare (all registered algorithms supported by the selected "
            "dtype/op/backend/indices), or comma-separated concrete algorithms; "
            "all is an alias for compare"
        ),
    )
    p.add_argument(
        "--config",
        type=json.loads,
        default=None,
        help="explicit JSON launch configuration",
    )
    p.add_argument("--csv-csr", "--csv", dest="csv_csr")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--hcu-batch20", action="store_true",
                   help="HCU standard CSR: fixed output, 5 warmups, one Event pair for 20 solves")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--timing", action="store_true")
    p.add_argument("--cuda-csr-public", action="store_true",
                   help="CUDA only: time public prepared launches with reusable outputs and "
                        "the cuSPARSE Generic API, and separately sample host call latency")
    p.add_argument("--cuda-csr-rhs-seed", type=int,
                   help="CUDA public CSR only: draw a common CPU FP64 RHS before rounding to the input dtype")
    p.add_argument(
        "--no-vendor", "--no-cusparse", dest="no_vendor", action="store_true"
    )
    p.add_argument("--exclude-tle", action="store_true", help="exclude experimental TLE candidates from compare")
    p.add_argument("--fail-fast", action="store_true")
    return p


def choices(value, allowed):
    names = list(allowed) if value == "all" else value.replace(" ", ",").split(",")
    names = list(dict.fromkeys(n for n in names if n))
    if not names or any(n not in allowed for n in names):
        raise ValueError(
            f"expected a nonempty selection from {tuple(allowed)}, got {value!r}"
        )
    return names


def compare_selection(specs, dtype, op, backend, index_dtype, indptr_dtype, exclude_tle=False,
                      exclude_raw=False):
    """Select declared support only; prepare still checks device capabilities."""
    selected, excluded = [], {}
    for spec in specs:
        reasons = []
        if exclude_tle and spec.get("uses_tle"):
            reasons.append("excluded TLE")
        if exclude_raw and spec.get("uses_tle_raw"):
            reasons.append("excluded TLE Raw")
        if spec.get("unavailable_reason"):
            reasons.append(spec["unavailable_reason"])
        for value, key in (
            (dtype, "value_dtypes"),
            (op, "ops"),
            (backend, "backends"),
            (index_dtype, "index_dtypes"),
            (indptr_dtype, "indptr_dtypes"),
        ):
            if value not in spec[key]:
                reasons.append(f"{key}={value}; supported={','.join(spec[key])}")
        if reasons:
            excluded[spec["name"]] = "; ".join(reasons)
        else:
            selected.append(spec["name"])
    return tuple(selected), excluded


def load_mtx_to_csr_torch(file_path, dtype=None, device=None):
    import torch
    from tests.mtx_fast import load_csr

    return load_csr(
        file_path, dtype=torch.float32 if dtype is None else dtype, device=device
    )


def synthetic_cases(torch, dtype, device):
    # Boundary rows, irregular tails, empties, and a long row requiring >256 partials.
    cases = [
        ("empty", [], 11),
        ("empty_rows", [0] * 19, 13),
        ("short_tail", [0, 1, 7, 8, 9, 31, 32] * 3, 127),
        ("mixed_boundaries", [0, 33, 1024, 1, 1025, 32, 2049, 7], 4099),
        ("single_long", [1024 * 257 + 1], 1024 * 257 + 7),
    ]
    for name, lengths, n in cases:
        ptr = torch.tensor([0] + lengths, dtype=torch.int64).cumsum(0)
        count = int(ptr[-1])
        col = torch.arange(count, dtype=torch.int64) % n
        a = torch.randn(count, dtype=dtype)
        yield name, (a.to(device), col.to(device), ptr.to(device), (len(lengths), n))


def _csr_native_vendor(data, indices, indptr, x, shape, op, reference, rtol, atol, args, case_id,
                       *, standard_ref=None):
    """Use the isolated vendor C API with the same prepared-run event sampler."""
    import torch
    from tests.cusparse_generic_baseline import benchmark_isolated

    logs = Path(args.csv_csr + ".vendor_logs") if args.csv_csr else Path("vendor_logs/spmv_csr")
    compute = torch.float32 if data.dtype in (torch.float16, torch.bfloat16) else data.dtype
    cuda = getattr(args, "cuda_csr_public", False)
    payload = dict(fmt="csr", backend="cuda" if cuda else "rocm", matrix=False, shape=shape,
                   hcu_csr_event=not cuda, cuda_csr_public=cuda,
                   arrays=tuple(t.detach().cpu() for t in (data, indices, indptr)),
                   rhs=x.detach().cpu(), output_shape=tuple(reference.shape), output_stride=(1,),
                   output_dtype=data.dtype, compute_dtype=compute, op_a=op, op_b="non",
                   golden=reference, rtol=rtol, atol=atol, warmup=args.warmup, iters=args.iters,
                   device_index=x.device.index or 0)
    if not cuda and getattr(args, "perf_metrics", False):
        payload["hcu_record_samples"] = True
    if not cuda and standard_ref is not None:
        payload["hcu_standard"] = True
        if getattr(args, "hcu_batch20", False):
            payload["hcu_batch20"] = True
    result = benchmark_isolated(payload, log_prefix=logs / f"case_{case_id:06d}", timeout=args.vendor_timeout)
    vendor = {k: v for k, v in result.items() if k.startswith("vendor_")}
    vendor.update(vendor_backend="cusparse" if cuda else "hipsparse", vendor_binding="isolated_c_api")
    if vendor.get("vendor_status") not in ("PASS", "FAIL"):
        vendor["vendor_ms"] = None
    elif payload.get("hcu_standard"):
        vendor["vendor_allclose_status"] = vendor["vendor_status"]
        checks = standard_ref.check(result["_hcu_output"])
        vendor.update({"vendor_" + key: value for key, value in checks.items()})
        if checks["row_bound_status"] != "PASS":
            vendor["vendor_status"] = "FAIL"
            vendor["vendor_reason"] = ((vendor.get("vendor_reason") or "") + " row bound failed").strip()
    if cuda and op == "non" and data.dtype == torch.float64:
        # The CuPy reference is deliberately isolated from both timed implementations.
        # Its unavailability or failure must not replace the native cuSPARSE result.
        try:
            control = benchmark_isolated(dict(payload, cuda_cupy_fp64_control=True),
                                         log_prefix=logs / f"case_{case_id:06d}_cupy", timeout=args.vendor_timeout)
            if control.get("vendor_status") in ("PASS", "FAIL") and control.get("vendor_backend") != "cupy_cusparse":
                control = dict(vendor_status="SKIP", vendor_reason="CuPy control unavailable")
        except Exception as exc:
            control = dict(vendor_status="ERROR", vendor_reason=str(exc))
        for key in ("ms", "status", "reason", "max_error", "alg", "stdout", "stderr"):
            vendor["cupy_fp64_" + key] = control.get("vendor_" + key)
    return vendor


def configure_inputs(p, args):
    replay = args.hcu_mixed_row_check
    combos = getattr(args, "type_combos", None)
    if replay and (not combos or args.standard_input):
        p.error("--hcu-mixed-row-check needs --type-combos without --standard-input")
    if args.index_dtypes is None:
        args.index_dtypes = "int32" if args.standard_input or replay else "int32,int64"
    if args.manifest_dir and not args.standard_input:
        p.error("--manifest-dir requires --standard-input")
    if not (args.standard_input or replay):
        return
    if args.synthetic or not args.paths or args.cuda_csr_rhs_seed is not None:
        p.error("row checks require matrix files and exclude synthetic and custom seeded RHS")
    if combos and (args.cuda_csr_public or any(
            item.strip().split(":")[0].strip() not in ("float16", "bfloat16")
            for item in combos.split(","))):
        p.error("mixed row checks require HCU FP16/BF16 type combinations")
    if args.ops != "non" or args.index_dtypes != "int32" or args.indptr_dtypes not in (None, "int32"):
        p.error("--standard-input supports only non and int32/int32")
    requested = set(args.dtypes.replace(" ", ",").split(",")) - {""}
    if not requested or not requested <= {"float32", "float64"}:
        p.error("--standard-input supports only float32 and float64")
    if args.manifest_dir and (len(args.paths) != 1 or not Path(args.paths[0]).is_dir()):
        p.error("--manifest-dir expects one dataset directory")


def main(argv=None):
    p = parser()
    from benchmark_utils import add_type_combo_arguments, run_type_combo_benchmark
    add_type_combo_arguments(p)
    args = p.parse_args(argv)
    configure_inputs(p, args)
    if args.hcu_batch20:
        if (not args.standard_input or args.cuda_csr_public or args.profile or args.timing
                or args.task_diagnostics or args.perf_metrics or args.locality_diagnostics
                or getattr(args, "vendor_diagnostic", False)):
            p.error("--hcu-batch20 requires --standard-input and a separate run without diagnostics or --perf-metrics")
        sys.path.insert(0, str(ROOT / "src"))
        from flagsparse.sparse_operations._hcu import is_hcu_runtime
        if not is_hcu_runtime():
            p.error("--hcu-batch20 requires HCU")
        args.warmup, args.iters = 5, 20
        print("HCU Batch20: prepare wall time separately, one Event pair for 20 solves after 5 warmups")
    if args.cuda_csr_rhs_seed is not None and not args.cuda_csr_public:
        p.error("--cuda-csr-rhs-seed requires --cuda-csr-public")
    if os.environ.get("FLAGSPARSE_CUDA_CSR_REPO"):
        from tools.ci.check_gpu_environment import cuda_csr_sources
        print("csr_source_sha256", cuda_csr_sources()["csr_source_sha256"], flush=True)
    if run_type_combo_benchmark("spmv_csr", args, p, argv):
        return
    args.alg = args.alg.strip()
    if args.alg == "all":
        args.alg = "compare"
    if args.config is not None and (args.alg in ("auto", "compare") or "," in args.alg):
        p.error("--config requires one explicit algorithm")
    if args.warmup < 0 or args.iters < 1:
        p.error("require warmup >= 0 and iters >= 1")
    if args.locality_diagnostics and not args.csv_csr:
        p.error("--locality-diagnostics requires --csv-csr")
    if args.task_diagnostics and not args.csv_csr:
        p.error("--task-diagnostics requires --csv-csr")
    if not args.paths and not args.synthetic:
        p.error("supply .mtx paths or --synthetic")
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    import torch
    import triton
    import flagsparse as fs
    from flagsparse.sparse_operations import _common as common
    from flagsparse.sparse_operations import _spmv_csr_config as csr_policy
    from flagsparse.sparse_operations._spmv_csr_benchmark import (
        measure_route,
        measure_vendor,
        golden_csr,
        check_result,
    )
    from tests.pytest.accuracy_utils import close_tolerances

    dtypes = choices(
        args.dtypes,
        ("float16", "bfloat16", "float32", "float64", "complex64", "complex128"),
    )
    indices = choices(args.index_dtypes, ("int32", "int64"))
    ptrtypes = (
        choices(args.indptr_dtypes, ("int32", "int64")) if args.indptr_dtypes else None
    )
    ops = choices(args.ops, ("non", "trans", "conj"))
    if args.cuda_csr_public and common._backend_name() != "cuda":
        p.error("--cuda-csr-public requires CUDA")
    if not common._ACCEL.is_available():
        raise RuntimeError(f"no accelerator available for {common._backend_name()}")
    device = torch.device(common._ACCEL_DEVICE_TYPE)
    manifest = {}
    if args.standard_input:
        from benchmark.standard.accuracy import CHECK_FIELDS, Reference
        from benchmark.standard.input import load_input
        print("Standard inputs and row bounds for FlagSparse. Native timing.")
    if args.manifest_dir:
        from benchmark.standard.dataset import entries
        manifest = entries(args.paths[0], args.manifest_dir)
    paths = list(manifest)
    if not manifest:
        for item in args.paths:
            path = Path(item)
            paths.extend(sorted(path.rglob("*.mtx")) if path.is_dir() else [path])
    paths = list(dict.fromkeys(paths))
    if args.paths and not paths:
        p.error("no .mtx files found")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip():
            commit += "+dirty"
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    environment = dict(
        device=common._ACCEL.get_device_name(device),
        torch_version=torch.__version__,
        triton_version=triton.__version__,
        hip_version=torch.version.hip,
        cuda_version=torch.version.cuda,
        python_version=platform.python_version(),
        commit=commit,
        warmup=args.warmup,
        iters=args.iters,
    )
    print(json.dumps(environment, ensure_ascii=False))
    if args.cuda_csr_public:
        print("Public prepared run, reused output, outer events. host_submit_ms is a separate, overlapping measurement.")
        if not args.no_vendor:
            print("FP64 non also records a separate historical CuPy CSR matvec when available.")
    print(
        "Native CSR SpMV; Ref=CPU FP64/complex128 (correctness only). ms=process_cpu_ms+gpu_ms; phase diagnostics run separately. Vendor=N/A when native same-device CSR is unavailable."
    )
    registered = fs.list_spmv_csr_algorithms()
    selections = {}
    if args.alg == "compare":
        specs = [fs.get_spmv_csr_algorithm_spec(alg) for alg in registered]
        print(
            "compare selects declared support per input combination; "
            "device capabilities are checked at prepare (may produce SKIP)."
        )
        for dtype_name in dtypes:
            for index_name in indices:
                for ptr_name in ptrtypes or (index_name,):
                    for op in ops:
                        key = (dtype_name, index_name, ptr_name, op)
                        selected, excluded = compare_selection(
                            specs,
                            dtype_name,
                            op,
                            common._backend_name(),
                            index_name,
                            ptr_name,
                            exclude_tle=args.exclude_tle,
                            exclude_raw=args.exclude_raw,
                        )
                        selections[key] = selected
                        print(
                            f"[compare] {dtype_name} {index_name}/{ptr_name} {op}: "
                            f"selected={len(selected)}/{len(registered)} "
                            f"{','.join(selected) or '(none)'}"
                        )
                        for alg, reason in excluded.items():
                            print(f"  excluded {alg}: {reason}")
        if not any(selections.values()):
            p.error("no registered algorithms support the selected combinations")
    else:
        explicit_algorithms = choices(args.alg, ("auto",) + registered)
        if args.exclude_tle and any(fs.get_spmv_csr_algorithm_spec(a).get("uses_tle") for a in explicit_algorithms if a != "auto"):
            p.error("--exclude-tle conflicts with an explicitly selected TLE algorithm")
        if args.exclude_raw and any(fs.get_spmv_csr_algorithm_spec(a).get("uses_tle_raw") for a in explicit_algorithms if a != "auto"):
            p.error("--exclude-raw conflicts with an explicitly selected TLE Raw algorithm")
    fields = FIELDS + ["exclude_raw"] + (["process_gpu_ms", "compute_ms", "fused_plan_compute_ms", "init_ms", "producer_ms", "consumer_ms", "medium_consumer_ms", "long_consumer_ms", "consumer_fused_ms", "finish_ms", "scatter_ms", "reduce_ms"] if args.timing else [])
    fields += ["output_reused", "event_time_boundary", "output_allocation_policy", "consumer_timing_scope", "task_diagnostic_status", "task_diagnostic_reason", "task_diagnostic_path",
               "task_diagnostic_runs", "task_queue_order_variants", "timing_samples", "wall_samples"]
    if args.perf_metrics:
        from benchmark_utils import SPARSE_METRIC_FIELDS
        fields += SPARSE_METRIC_FIELDS
        fields += ["metrics_model", "metrics_time_basis", "useful_flops", "sparse_input_bytes",
                   "rhs_gather_bytes", "output_write_bytes", "logical_bytes", "arithmetic_intensity",
                   "useful_gflops", "logical_gbs", "gnnz_s", "gpu_useful_gflops", "gpu_logical_gbs",
                   "metrics_reason", "prepared_run_ms", "prepared_run_time_basis",
                   "prepared_useful_gflops", "prepared_logical_gbs", "cpu_gpu_overlap_risk"]
    hcu_c_api = False
    hcu_csr = False
    hcu_samples = False
    hcu_standard = False
    if args.cuda_csr_public:
        from tests.utils import benchmark_sample_summary
        from benchmark_utils import HCU_CSR_SAMPLE_FIELDS, CUDA_CSR_PUBLIC_FIELDS, cuda_csr_comparison
        fields += ["host_submit_ms", "vendor_host_submit_ms", "vendor_binding", "vendor_version",
                   "vendor_compute_dtype", "vendor_error_stage", "vendor_stdout", "vendor_stderr",
                   "cupy_fp64_ms", "cupy_fp64_status", "cupy_fp64_reason", "cupy_fp64_max_error",
                   "cupy_fp64_alg", "cupy_fp64_stdout", "cupy_fp64_stderr"]
        fields.extend(CUDA_CSR_PUBLIC_FIELDS)
        fields.extend(HCU_CSR_SAMPLE_FIELDS)
        fields.extend("vendor_" + key for key in HCU_CSR_SAMPLE_FIELDS)
    if common._is_rocm_runtime():
        fields += ["execution_kernel", "nnz_prepare_ms", "nnz_metadata_bytes"]
        from flagsparse.sparse_operations._hcu import is_hcu_runtime
        from benchmark_utils import HCU_CSR_SAMPLE_FIELDS, HCU_CSR_LAUNCH_FIELDS, hcu_csr_launch_counts
        hcu_csr = is_hcu_runtime()
        if hcu_csr:
            from benchmark_utils import hcu_csr_prepare
            hcu_standard = args.standard_input
            from flagsparse.sparse_operations._spmv_csr_config import HCU_VARIANT_FIELDS
            fields.extend(HCU_VARIANT_FIELDS)
            fields.extend(HCU_CSR_LAUNCH_FIELDS)
            if not args.hcu_batch20:
                fields += ["preprocess_ms", "solve_ms", "vendor_preprocess_ms", "vendor_solve_ms"]
            fields += ["vendor_prepare_wall_ms", "vendor_preprocessed", "vendor_preprocess_status"]
        hcu_samples = hcu_csr and args.perf_metrics
        if hcu_samples:
            from tests.utils import benchmark_sample_summary
            fields.extend(HCU_CSR_SAMPLE_FIELDS)
            fields.extend(("hcu_samples_ms", "vendor_hcu_samples_ms"))
        hcu_c_api = not args.no_vendor and hcu_csr and common._vendor_sparse_library() == "hipsparse"
        if args.hcu_batch20:
            from benchmark_utils import HCU_BATCH_FIELDS, hcu_batch20_route
            fields.extend(HCU_BATCH_FIELDS)
            fields.extend("vendor_" + key for key in HCU_BATCH_FIELDS)
            if not args.no_vendor and not hcu_c_api:
                p.error("HCU Batch20 needs the isolated hipSPARSE C API or --no-vendor")
        if hcu_c_api:
            from benchmark_utils import hcu_csr_comparison
            fields += ["vendor_" + key for key in HCU_CSR_SAMPLE_FIELDS]
            fields += ["raw_speedup_vs_vendor"]
            fields += ["vendor_binding", "vendor_version", "vendor_compute_dtype", "comparison_reason", "vendor_status_code",
                       "vendor_probe_stage", "vendor_exit_code", "vendor_error_stage", "vendor_stderr", "vendor_stdout"]
    from benchmark_utils import CSR_LOCALITY_FIELDS, CSR_EXPERIMENT_FIELDS
    fields += CSR_EXPERIMENT_FIELDS
    if args.standard_input:
        if hcu_c_api:
            print("Applying the same standard checks to timed hipSPARSE C API outputs.")
            fields.extend("vendor_" + key for key in ["allclose_status", *CHECK_FIELDS])
        fields += ["input_mode", "dataset_id", "matrix_id", "nnz_file", "nnz_stored",
                   "nnz_numeric", "zero_count", "fp32_underflow_count", "data_fingerprint",
                   "indices_fingerprint", "indptr_fingerprint", "rhs_fingerprint",
                   "ldbl_mant_dig", "reference_platform", "allclose_status"] + CHECK_FIELDS
    if args.locality_diagnostics:
        fields += CSR_LOCALITY_FIELDS
    fields = list(dict.fromkeys(fields))
    csv_file = None
    writer = None
    failures = 0
    vendor_case = 0
    if args.csv_csr:
        Path(args.csv_csr).parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(args.csv_csr, "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()

    def emit(row):
        if args.standard_input and "row_bound_status" in row:
            print(f"allclose={row['allclose_status']} row_bound={row['row_bound_status']} "
                  f"mismatches={row['mismatch_count']} noise_rows={row['noise_rows']}")
        if writer:
            writer.writerow(
                {
                    key: (
                        "N/A"
                        if value is None
                        else (
                            json.dumps(value, sort_keys=True)
                            if isinstance(value, (dict, list))
                            else value
                        )
                    )
                    for key, value in row.items()
                }
            )
            csv_file.flush()
        print(
            f"{row['matrix']} {row['dtype']} {row['index_dtype']}/{row['indptr_dtype']} {row['op']} {row['alg']}: {row['status']} ms={row.get('ms', 'N/A')} max_error={row.get('max_error', 'N/A')} {row.get('reason') or ''}"
        )

    try:
        for dtype_name in dtypes:
            dtype = getattr(torch, dtype_name)
            common._ACCEL.manual_seed(2026)

            def inputs():
                if args.synthetic:
                    yield from synthetic_cases(torch, dtype, device)
                for path in paths:
                    try:
                        if args.standard_input:
                            yield str(path), load_input(path, dtype)
                        else:
                            yield str(path), load_mtx_to_csr_torch(path, dtype, device)
                    except Exception as exc:
                        yield str(path), exc

            for name, source in inputs():
                structure_cache = {}
                for index_name in indices:
                    for ptr_name in ptrtypes or (index_name,):
                        for op in ops:
                            base = dict(
                                environment,
                                matrix=name,
                                dtype=dtype_name,
                                index_dtype=index_name,
                                indptr_dtype=ptr_name,
                                op=op,
                                exclude_raw=args.exclude_raw,
                                sample_rule="median +/-10% filtered mean",
                                ref="CPU FP64/complex128 scatter (correctness only)",
                            )
                            algorithms = (
                                selections[(dtype_name, index_name, ptr_name, op)]
                                if args.alg == "compare"
                                else explicit_algorithms
                            )
                            if not algorithms:
                                continue
                            if args.standard_input:
                                base.update(input_mode="standard", ref="CPU FP64 scatter + long double CSR")
                                entry = manifest.get(Path(name))
                                if entry:
                                    base.update(dataset_id=entry.dataset_id, matrix_id=entry.matrix_id,
                                                nnz_file=entry.nnz_file)
                            try:
                                if isinstance(source, Exception):
                                    raise source
                                if args.standard_input:
                                    if entry:
                                        entry.verify(source)
                                    base.update(source.metadata())
                                    standard_ref = Reference(source)
                                    base.update(standard_ref.metadata())
                                    data, ci, rp, x = (t.to(device) for t in
                                                       (source.data, source.indices, source.indptr, source.x))
                                    shape = source.shape
                                    source = None  # Release host CSR before native scatter.
                                else:
                                    data, ci, rp, shape = source
                                for tensor, requested in (
                                    (ci, index_name),
                                    (rp, ptr_name),
                                ):
                                    if (
                                        requested == "int32"
                                        and tensor.numel()
                                        and int(tensor.max()) > 2147483647
                                    ):
                                        raise ValueError(
                                            "input indices cannot be represented safely as int32"
                                        )
                                ci, rp = ci.to(getattr(torch, index_name)), rp.to(
                                    getattr(torch, ptr_name)
                                )
                                if not args.standard_input:
                                    import hashlib
                                    inner = shape[1] if op == "non" else shape[0]
                                    identity = f"{Path(str(name)).name}:{shape}:{dtype_name}:{op}"
                                    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little") % (2**63 - 1)
                                    source_dtype = dtype
                                    if args.cuda_csr_rhs_seed is not None:
                                        seed, source_dtype = args.cuda_csr_rhs_seed, torch.float64
                                    generator = torch.Generator(device="cpu").manual_seed(seed)
                                    x = torch.randn(inner, dtype=source_dtype, generator=generator)
                                    if args.cuda_csr_public:
                                        x = x.to(dtype)
                                        base.update(input_seed=seed, rhs_source_dtype=str(source_dtype).removeprefix("torch."),
                                                    rhs_fingerprint=hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest())
                                    x = x.to(device)
                                ref = golden_csr(data, ci, rp, x, shape, op)
                                rtol, atol = close_tolerances(dtype)
                                base.update(m=shape[0], n=shape[1], nnz=data.numel())
                                vendor = dict(
                                    vendor_ms=None,
                                    vendor_backend="N/A",
                                    vendor_alg="N/A",
                                    vendor_status="N/A",
                                    vendor_reason=(
                                        "disabled" if args.no_vendor else None
                                    ),
                                )
                                if hcu_c_api or (args.cuda_csr_public and not args.no_vendor):
                                    vendor_case += 1
                                    try:
                                        vendor.update(_csr_native_vendor(
                                            data, ci, rp, x, shape, op, ref, rtol, atol, args, vendor_case,
                                            standard_ref=standard_ref if hcu_c_api and args.standard_input else None))
                                    except Exception as exc:
                                        vendor.update(vendor_backend="cusparse" if args.cuda_csr_public else "hipsparse",
                                                      vendor_binding="isolated_c_api",
                                                      vendor_status="ERROR", vendor_reason=str(exc),
                                                      vendor_error_stage="parent")
                                elif not args.no_vendor:
                                    try:
                                        vendor.update(
                                            measure_vendor(
                                                data,
                                                ci,
                                                rp,
                                                x,
                                                shape,
                                                op,
                                                args.warmup,
                                                args.iters,
                                            )
                                        )
                                        value = vendor.pop("values", None)
                                        if value is not None:
                                            ok, err = check_result(
                                                value, ref, rtol, atol
                                            )
                                            vendor.update(
                                                vendor_status="PASS" if ok else "FAIL",
                                                vendor_max_error=err,
                                            )
                                            if not ok:
                                                vendor["vendor_reason"] = (
                                                    "vendor correctness check failed"
                                                )
                                    except Exception as exc:
                                        vendor.update(
                                            vendor_status="N/A", vendor_reason=str(exc)
                                        )
                                base.update(vendor)
                            except Exception as exc:
                                for alg in algorithms:
                                    emit(
                                        dict(
                                            base,
                                            alg=alg,
                                            status="ERROR" if hcu_standard else "FAIL",
                                            reason=str(exc),
                                        )
                                    )
                                    failures += 1
                                if args.fail_fast:
                                    raise
                                continue
                            for alg in algorithms:
                                row = dict(base, alg=alg, output_reused=True,
                                           event_time_boundary="outer_event_public_prepared_run",
                                           output_allocation_policy="out_allocated_before_sampling")
                                try:
                                    timing_samples = [] if args.task_diagnostics or hcu_samples or args.cuda_csr_public else None
                                    if args.hcu_batch20:
                                        prepared, value, meta = hcu_batch20_route(
                                            fs.prepare_spmv_csr, fs.flagsparse_spmv_csr_run,
                                            (data, ci, rp), shape, x, data.dtype, alg, args.config)
                                        row.update(hcu_csr_launch_counts(prepared))
                                    else:
                                        if hcu_csr:
                                            prepared, row["preprocess_ms"] = hcu_csr_prepare(
                                                fs.prepare_spmv_csr, (data, ci, rp), shape, op, alg, args.config,
                                                torch.cuda.current_stream(x.device))
                                        else:
                                            prepared = fs.prepare_spmv_csr(
                                                data, ci, rp, shape, op=op, alg=alg, config=args.config)
                                        value, meta = measure_route(
                                            prepared, x, args.warmup, args.iters, args.timing,
                                            samples_out=timing_samples, cuda_public=args.cuda_csr_public)
                                        if hcu_csr:
                                            row["solve_ms"] = meta["gpu_ms"]
                                    if hcu_samples or args.cuda_csr_public:
                                        row.update(benchmark_sample_summary(timing_samples))
                                    if hcu_samples:
                                        row.update(hcu_csr_launch_counts(prepared))
                                        row["hcu_samples_ms"] = json.dumps(timing_samples, separators=(",", ":"))
                                    if args.task_diagnostics or args.cuda_csr_public:
                                        row["timing_samples"] = dict(gpu_ms=timing_samples)
                                    actual = value.detach().cpu() if args.standard_input else value
                                    ok, error = check_result(actual, ref, rtol, atol)
                                    if args.standard_input:
                                        row["allclose_status"] = "PASS" if ok else "FAIL"
                                        row.update(standard_ref.check(actual))
                                        ok = ok and row["row_bound_status"] == "PASS"
                                    del actual
                                    row.update(
                                        meta,
                                        indptr_dtype=ptr_name,
                                        actual_indptr_dtype=meta["indptr_dtype"],
                                        max_error=error,
                                        status="PASS" if ok else "FAIL",
                                        reason=(
                                            None if ok else "correctness check failed"
                                        ),
                                    )
                                    if args.perf_metrics:
                                        import numpy as np
                                        import time
                                        from benchmark_utils import csr_tile_structure
                                        from tests.utils import sparse_work_metrics, filtered_avg_ms

                                        key = (op, json.dumps(prepared.config, sort_keys=True))
                                        if key not in structure_cache:
                                            # Reference-only structure work, outside all measurements.
                                            if op == "non":
                                                cpu_ptr = rp.cpu().numpy()
                                            else:
                                                counts = np.bincount(ci.cpu().numpy().astype(np.int64), minlength=shape[1])
                                                cpu_ptr = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
                                            structure_cache[key] = csr_tile_structure(cpu_ptr, config=prepared.config)
                                        row["csr_structure"] = structure_cache[key]
                                        if dtype.is_complex:
                                            row.update(metrics_model="not_applicable",
                                                       metrics_reason="logical-access v1 supports real values only; timing and structure remain available")
                                        else:
                                            row.update(sparse_work_metrics(
                                                operator="spmv_csr", shape=tuple(shape), nnz=data.numel(), dense_cols=1,
                                                a_dtype=dtype_name, rhs_dtype=dtype_name, output_dtype=dtype_name,
                                                index_dtype=index_name, indptr_dtype=ptr_name, op=op,
                                                ms=row["ms"], gpu_ms=row["gpu_ms"]))
                                        wall_samples = []
                                        for _ in range(args.iters):
                                            common._ACCEL.synchronize()
                                            start = time.perf_counter()
                                            wall_result = fs.flagsparse_spmv_csr_run(prepared, x, out=value)
                                            common._ACCEL.synchronize()
                                            wall_samples.append((time.perf_counter() - start) * 1000)
                                            del wall_result
                                        wall = filtered_avg_ms(wall_samples)
                                        if args.task_diagnostics or args.cuda_csr_public:
                                            row["wall_samples"] = wall_samples
                                        row.update(prepared_run_ms=wall,
                                                   prepared_run_time_basis="synchronized_wall_run_without_internal_timing",
                                                   prepared_useful_gflops=row["useful_flops"] / (wall * 1e6) if wall > 0 and row.get("useful_flops") is not None else None,
                                                   prepared_logical_gbs=row["logical_bytes"] / (wall * 1e6) if wall > 0 and row.get("logical_bytes") is not None else None,
                                                   cpu_gpu_overlap_risk=row["process_cpu_ms"] > 0)
                                    if args.locality_diagnostics:
                                        from benchmark_utils import write_csr_locality_diagnostics
                                        row.update(write_csr_locality_diagnostics(args.csv_csr, row, (data, ci, rp), x, shape, op, prepared.config, structure_cache))
                                    if args.task_diagnostics:
                                        from benchmark_utils import write_csr_task_diagnostics
                                        row.update(write_csr_task_diagnostics(args.csv_csr, row, prepared, x, value, args.task_diagnostic_repeats))
                                    if args.cuda_csr_public:
                                        row.update(cuda_csr_comparison(row))
                                    elif hcu_c_api:
                                        row.update(hcu_csr_comparison(row))
                                    else:
                                        row["speedup_vs_vendor"] = (
                                            row["vendor_ms"] / row["ms"]
                                            if isinstance(row.get("vendor_ms"), (int, float))
                                            and math.isfinite(row["vendor_ms"])
                                            and row["vendor_ms"] > 0
                                            and math.isfinite(row["ms"])
                                            and row["ms"] > 0
                                            else None
                                        )
                                    if args.standard_input and not ok:
                                        row["speedup_vs_vendor"] = None
                                    failures += not ok
                                except NotImplementedError as exc:
                                    # New native routes use a precise capability error.
                                    # A compiler/internal NotImplementedError is a fault,
                                    # not evidence that the environment lacks support.
                                    if (alg in csr_policy.PORTFOLIO_ALGORITHMS + csr_policy.ALPHA_ALGORITHMS
                                            and not isinstance(exc, csr_policy.BackendCapabilityUnavailable)):
                                        traceback.print_exc()
                                        row.update(status="ERROR", reason=str(exc))
                                        failures += 1
                                    else:
                                        row.update(status="SKIP", reason=str(exc))
                                except Exception as exc:
                                    traceback.print_exc()
                                    row.update(status="ERROR", reason=str(exc))
                                    failures += 1
                                emit(row)
                                if args.profile and row["status"] in ("PASS", "FAIL") and row.get("ms", 0) > 0:
                                    from benchmark_utils import profile_benchmark_case

                                    profile_benchmark_case("spmv_csr", args, row, (data, ci, rp), x,
                                                           shape, args.config, out=value)
                                if args.fail_fast and row["status"] == "ERROR":
                                    raise RuntimeError(row["reason"])
    finally:
        if csv_file:
            csv_file.close()
    if not args.standard_input and not any(token.split("=", 1)[0] == "--alg" for token in (sys.argv[1:] if argv is None else argv)):
        import q4_variant_bench

        q4_variant_bench.run_and_append(
            "spmv_csr", [str(path) for path in paths], args.csv_csr, args.warmup, args.iters
        )
    # Row-level results live in the `status` column, as in every other benchmark
    # script. The exit code stays 0: the runner treats a non-zero exit as a failed
    # phase and the delivery rows inherit that, so one FAIL matrix in one dtype
    # marked every dtype of spmv_csr Failed. --fail-fast is the explicit way to
    # stop (and exit non-zero) on the first failing row.
    if failures:
        print(f"{failures} row(s) FAILED; see the status column of the results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
