# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Accelerator selection shared by the standalone benchmark CLI scripts."""

import sys
from pathlib import Path

import torch


SPARSE_METRIC_FIELDS = [
    "metrics_model", "metrics_time_basis", "metrics_gpu_time_basis", "metrics_traffic_kind", "metrics_excludes",
    "useful_flops", "sparse_input_bytes", "rhs_gather_bytes", "output_write_bytes", "logical_bytes",
    "arithmetic_intensity", "useful_gflops", "logical_gbs", "gnnz_s", "gpu_useful_gflops",
    "gpu_logical_gbs", "gpu_gnnz_s", "metrics_reason", "reference_bandwidth_gbs",
    "reference_bandwidth_source", "reference_peak_gflops", "reference_peak_source",
    "logical_bw_ratio", "gpu_logical_bw_ratio", "logical_roofline_gflops", "gpu_logical_roofline_ratio",
]


def regular_sparse_metrics(row, *, operator, shape, nnz, dtype, index_dtype,
                           dense_cols=1, op="non", indptr_dtype=None,
                           reference_options=None, fallback_reason=None):
    """Attach comparable logical rates without inventing complex/promoted work.

    Unsupported accounting is independent of correctness: keep the case result
    and explain missing rates. A promoted legacy case must never look like native
    FP16 bandwidth. The type-combination runner measures the native route.
    """
    from tests.utils import sparse_work_metrics, sparse_reference_metrics

    name = str(dtype).removeprefix("torch.")
    if fallback_reason or name not in ("float16", "bfloat16", "float32", "float64"):
        result = dict(metrics_model="not_applicable", metrics_reason=fallback_reason or
                      "logical-access v1 supports real values only; timings remain available")
    else:
        result = sparse_work_metrics(operator=operator, shape=tuple(map(int, shape)), nnz=int(nnz),
            dense_cols=int(dense_cols), a_dtype=dtype, rhs_dtype=dtype, output_dtype=dtype,
            index_dtype=index_dtype, indptr_dtype=indptr_dtype or index_dtype, op=op,
            ms=row.get("ms"), gpu_ms=row.get("gpu_ms"))
    result.update(sparse_reference_metrics(result, **(reference_options or {})))
    return result


CSR_LOCALITY_FIELDS = ["locality_diagnostic_status", "locality_diagnostic_reason", "locality_diagnostic_path",
                       "locality_summary", "structure_fingerprint", "matrix_fingerprint", "rhs_fingerprint"]
CSR_EXPERIMENT_FIELDS = ["compiler_tier", "flagtree_api", "flagtree_version", "tle_module_path", "shared_product_bytes_per_cta", "event_count", "events_per_program", "atomic_scope", "local_ordering_scope",
                         "row_order", "compute_timing_scope", "raw_compiler", "raw_compiler_flags",
                         "raw_compiler_version", "raw_cache_key", "raw_compiled_source_sha256",
                         "raw_source_name", "raw_source_path", "raw_source_sha256", "raw_abi", "raw_arch_flags",
                         "toolchain_validation", "fp_contract", "layout_mode", "elements_per_lane",
                         "nnz_per_warp", "owner_reuse", "flush_mode"]


def row_group_iteration_structure(indptr, *, rows_per_group=8, lanes_per_row=8,
                                  elements_per_lane=1, max_groups=4096, long_threshold=None):
    """Bounded deterministic sample of logical uniform-loop slots, not occupancy."""
    import numpy as np

    p = np.asarray(indptr, dtype=np.int64)
    if p.ndim != 1 or not p.size or p[0] != 0 or np.any(p[1:] < p[:-1]):
        raise ValueError("invalid compressed pointers for group iteration model")
    if any(type(v) is not int or v <= 0 for v in
           (rows_per_group, lanes_per_row, elements_per_lane, max_groups)):
        raise ValueError("group model dimensions must be positive integers")
    lengths = np.diff(p)
    groups = (len(lengths) + rows_per_group - 1) // rows_per_group
    selected = np.unique(np.linspace(0, groups - 1, min(groups, max_groups), dtype=np.int64)) if groups else []
    useful, scheduled, sampled_nnz = 0, 0, 0
    width = lanes_per_row * elements_per_lane
    for group in selected:
        values = lengths[int(group) * rows_per_group:(int(group) + 1) * rows_per_group]
        work = [int(n) if long_threshold is None or n <= long_threshold else 0 for n in values]
        rounds = [(n + width - 1) // width for n in work]
        useful += sum(rounds)
        scheduled += rows_per_group * max(rounds, default=0)
        sampled_nnz += sum(work)
    return dict(model="uniform_row_group_iterations_v1", rows_per_group=rows_per_group,
                lanes_per_row=lanes_per_row, elements_per_lane=elements_per_lane,
                long_threshold=long_threshold, total_groups=groups, sampled_groups=len(selected),
                coverage="exact" if len(selected) == groups else "deterministic_even_groups_not_unbiased",
                useful_row_rounds=useful, scheduled_row_rounds=scheduled,
                group_efficiency=useful / scheduled if scheduled else None,
                sampled_nnz=sampled_nnz, interpretation="logical_loop_slots_not_hardware_occupancy")


def owner_stream_structure(*, owners=None, indptr=None, nnz_per_warp=256, warp_width=32,
                           max_warps=4096, flush_mode="change", owner_reuse=True):
    """Model lane state and adjacent-run flushes without sorting or GPU counters."""
    import numpy as np

    if (owners is None) == (indptr is None):
        raise ValueError("provide either COO owners or compressed pointers")
    if (type(nnz_per_warp) is not int or type(warp_width) is not int or type(max_warps) is not int
            or min(nnz_per_warp, warp_width, max_warps) <= 0 or nnz_per_warp % warp_width
            or flush_mode not in ("change", "chunk") or type(owner_reuse) is not bool):
        raise ValueError("invalid owner-stream model configuration")
    if indptr is not None:
        ptr = np.asarray(indptr, dtype=np.int64)
        if ptr.ndim != 1 or not ptr.size or ptr[0] != 0 or np.any(ptr[1:] < ptr[:-1]):
            raise ValueError("invalid compressed pointers")
        nnz = int(ptr[-1])
    else:
        owner_array = np.asarray(owners, dtype=np.int64)
        if owner_array.ndim != 1 or np.any(owner_array < 0):
            raise ValueError("owners must be a nonnegative vector")
        nnz = len(owner_array)
    if nnz_per_warp > 1048576:
        raise ValueError("owner-stream model supports at most 1048576 positions per warp sample")
    total = (nnz + nnz_per_warp - 1) // nnz_per_warp
    sample_limit = min(max_warps, max(1, 1048576 // nnz_per_warp))
    selected = np.unique(np.linspace(0, total - 1, min(total, sample_limit), dtype=np.int64)) if total else np.empty(0, dtype=np.int64)
    result = dict(model="lane_owner_stream_v1", source="cpu_structure_not_gpu_counters",
                  nnz_per_warp=nnz_per_warp, warp_width=warp_width, flush_mode=flush_mode,
                  owner_reuse=owner_reuse if indptr is not None else None,
                  total_warps=total, sampled_warps=len(selected), total_nnz=nnz, sample_position_limit=1048576,
                  coverage="exact" if len(selected) == total else "deterministic_even_warps_not_unbiased")
    if not total:
        return dict(result, sampled_nnz=0, warp_chunks=0, owner_changes=0,
                    predicted_owner_searches=0 if indptr is not None else None,
                    comparable_lane_transitions=0, stable_lane_transitions=0, stable_lane_fraction=None,
                    state_flushes=0, emitted_runs=0, flush_per_chunk=None)
    position = selected[:, None, None] * nnz_per_warp + np.arange(nnz_per_warp, dtype=np.int64).reshape(1, -1, warp_width)
    valid = position < nnz
    if indptr is not None:
        current = np.searchsorted(ptr, position, side="right") - 1
    else:
        current = owner_array[np.minimum(position, nnz - 1)]
    current = np.where(valid, current, -1)
    previous = np.concatenate((np.full_like(current[:, :1], -1), current[:, :-1]), axis=1)
    previous_valid = np.concatenate((np.zeros_like(valid[:, :1]), valid[:, :-1]), axis=1)
    changed = (valid != previous_valid) | (valid & previous_valid & (current != previous))
    flush = np.any(previous_valid, axis=2) & (np.any(changed, axis=2) if flush_mode == "change" else True)
    heads = valid.copy()
    heads[:, :, 1:] &= ~valid[:, :, :-1] | (current[:, :, 1:] != current[:, :, :-1])
    runs = heads.sum(axis=2)
    old_runs = np.concatenate((np.zeros_like(runs[:, :1]), runs[:, :-1]), axis=1)
    final_flush = np.any(valid[:, -1], axis=1)
    chunks = int(np.count_nonzero(np.any(valid, axis=2)))
    flushes = int(np.count_nonzero(flush) + np.count_nonzero(final_flush))
    comparable = int(np.count_nonzero(valid & previous_valid))
    stable = int(np.count_nonzero(valid & previous_valid & (current == previous)))
    return dict(result, sampled_nnz=int(np.count_nonzero(valid)), warp_chunks=chunks,
                owner_changes=int(np.count_nonzero(valid & previous_valid & (current != previous))),
                comparable_lane_transitions=comparable, stable_lane_transitions=stable,
                stable_lane_fraction=stable / comparable if comparable else None,
                predicted_owner_searches=(int(np.count_nonzero(valid & (~previous_valid | (current != previous))))
                                         if owner_reuse else int(np.count_nonzero(valid))) if indptr is not None else None,
                state_flushes=flushes, emitted_runs=int(old_runs[flush].sum() + runs[:, -1][final_flush].sum()),
                flush_per_chunk=flushes / chunks if chunks else None,
                interpretation="adjacent_runs_only_nonadjacent_equal_owners_are_separate_atomics")


def program_owner_stream_structure(*, owners=None, indptr=None, config=None):
    """Use the same state model at the native kernel's program-wide scope."""
    cfg = config or {}
    width, blocks = cfg.get("block_nnz", 64), cfg.get("blocks_per_program", 4)
    result = owner_stream_structure(owners=owners, indptr=indptr,
        nnz_per_warp=width * blocks, warp_width=width,
        flush_mode=cfg.get("flush_mode", "change"), owner_reuse=cfg.get("owner_reuse", True))
    for old, new in (("nnz_per_warp", "nnz_per_program"), ("warp_width", "block_nnz"),
                     ("total_warps", "total_programs"), ("sampled_warps", "sampled_programs"),
                     ("warp_chunks", "program_rounds")):
        result[new] = result.pop(old)
    result.update(model="program_owner_stream_v1", blocks_per_program=blocks,
                  coverage=result["coverage"].replace("warps", "programs"))
    return result


def work_counter_names(label):
    """Schema for separately instrumented kernels; never infer physical warps."""
    if label == "csr_rowboundary_stream_reduce":
        return ("histogram_calls", "valid_row_fragments", "valid_nnz", "valid_rows", "empty_rows", "scan_elements")
    rounds = ("valid_program_rounds" if label in
              ("csr_owner_state_stream_atomic", "coo_owner_state_stream_atomic") else "valid_warp_chunks")
    return ("searches", rounds, "nonempty_flushes", "emitted_runs", "atomic_components", "owner_reuses")


def sparse_execution_structure(operator, first, second, shape, *, op="non", op_b="non", alg="",
                               config=None, rhs_shape=(), rhs_stride=(), element_bytes=4, a_bytes=4, index_bytes=4):
    """Bounded extra models shared by the existing six benchmark entry points."""
    import numpy as np

    cfg = config or {}
    if isinstance(cfg.get(alg), dict):
        cfg = cfg[alg]
    fmt = operator.rsplit("_", 1)[1]
    result = dict(model="sparse_execution_structure_v1", operator=operator, op=op,
                  alg=alg, metric_scope="software_work_models_not_hardware_counters")
    if fmt == "coo":
        owners = first if op == "non" else second
        if alg == "coo_owner_state_stream_atomic":
            result["owner_stream"] = program_owner_stream_structure(owners=owners, config=cfg)
            result["mapping_status"] = "algorithm_program_mapping"
        else:
            result["owner_stream"] = owner_stream_structure(owners=owners,
                nnz_per_warp=cfg.get("nnz_per_warp", 256), flush_mode=cfg.get("flush_mode", "change"))
            result["mapping_status"] = "algorithm_lane_mapping" if alg == "coo_owner_stream_atomic" else "comparison_mapping_not_algorithm_schedule"
    elif fmt == "csr":
        if op != "non":
            result.update(mapping_status="not_modeled", reason="transpose execution pointers are not supplied to this original-input diagnostic")
        else:
            result["row_group"] = row_group_iteration_structure(second,
                rows_per_group=cfg.get("rows_per_group", cfg.get("rows_per_program", 8)),
                lanes_per_row=cfg.get("lanes_per_row", 8), elements_per_lane=cfg.get("elements_per_lane", 1),
                long_threshold=cfg.get("long_row_threshold"))
            if alg == "csr_owner_state_stream_atomic":
                result["owner_stream"] = program_owner_stream_structure(indptr=second, config=cfg)
                result["mapping_status"] = "algorithm_program_mapping_and_comparison_group"
            else:
                result["owner_stream"] = owner_stream_structure(indptr=second,
                    nnz_per_warp=cfg.get("nnz_per_warp", 256), flush_mode=cfg.get("flush_mode", "change"),
                    owner_reuse=cfg.get("owner_reuse", True))
                result["mapping_status"] = "stream_algorithm_and_comparison_group" if alg == "csr_cursor_stream_atomic" else "explicit_comparison_models_not_hardware_schedule"
    elif fmt == "csc":
        result["column_group"] = row_group_iteration_structure(second,
            rows_per_group=cfg.get("columns_per_program", 4), lanes_per_row=cfg.get("lanes_per_column", 8))
        result["peer_mapping"] = dict(status="not_modeled",
            reason="no verified physical warp/CTA contribution mapping for this algorithm; global hotspots are not local peer counts")
        result["mapping_status"] = "comparison_column_mapping_not_algorithm_schedule"
    else:
        raise ValueError("unsupported native sparse format")
    if operator.startswith("spmm"):
        logical_shape = tuple(rhs_shape if op_b == "non" else reversed(rhs_shape))
        logical_stride = tuple(rhs_stride if op_b == "non" else reversed(rhs_stride))
        n = int(logical_shape[1])
        width = int(cfg.get("block_n", cfg.get("tile_n", 32)))
        panels = (n + width - 1) // width
        nnz = len(np.asarray(first))
        result["panel_reuse"] = dict(model="ideal_sparse_panel_reuse_upper_bound", dense_cols=n,
            panel_width=width, panel_count=panels, rhs_shape=logical_shape, rhs_stride=logical_stride,
            saved_sparse_request_bytes=max(0, panels - 1) * nnz * (a_bytes + index_bytes),
            rhs_request_bytes=nnz * n * element_bytes,
            interpretation="logical_request_bound_before_caches_not_measured_DRAM_or_actual_shared_reuse")
    return result


def csr_locality_structure(indptr, indices, shape, *, op="non", element_bytes=4, rhs_stride=1,
                           window_rows=64, rows_per_group=8, lanes_per_row=8, max_windows=4096):
    """CPU-only proxies; neither hardware cache counters nor execution plans."""
    import numpy as np

    if op not in ("non", "trans", "conj"):
        raise ValueError("invalid locality operation")
    if min(window_rows, rows_per_group, lanes_per_row, max_windows, element_bytes, rhs_stride) <= 0 or window_rows % rows_per_group:
        raise ValueError("invalid locality model dimensions")
    ptr = np.asarray(indptr, dtype=np.int64)
    col = np.asarray(indices, dtype=np.int64)
    if len(ptr) != int(shape[0]) + 1 or ptr[0] != 0 or ptr[-1] != len(col) or np.any(ptr[1:] < ptr[:-1]):
        raise ValueError("invalid CSR structure for locality model")
    if len(col) and (col.min() < 0 or col.max() >= int(shape[1])):
        raise ValueError("locality column index out of range")
    if op != "non":
        order = np.argsort(col, kind="stable")
        owners = np.repeat(np.arange(shape[0], dtype=np.int64), np.diff(ptr))
        counts = np.bincount(col, minlength=shape[1])
        ptr = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(counts, dtype=np.int64)))
        col = owners[order]  # retain duplicates, zeros and stable storage order
    lengths = np.diff(ptr)
    count = (len(lengths) + window_rows - 1) // window_rows
    selected = np.unique(np.linspace(0, count - 1, min(max_windows, count), dtype=np.int64)) if count else np.empty(0, dtype=np.int64)
    def scheduled(values):
        padded = np.zeros(window_rows, dtype=np.int64)
        padded[:len(values)] = values
        # Python integers avoid overflow in aggregate cost proxies.
        return sum(rows_per_group * lanes_per_row * ((int(v) + lanes_per_row - 1) // lanes_per_row)
                   for v in padded.reshape(-1, rows_per_group).max(axis=1))
    def address_blocks(values, size):
        # Object arithmetic avoids overflow for large legal dense strides.
        addresses = values.astype(object) * int(element_bytes) * int(rhs_stride)
        return np.unique(addresses // size)
    def inspect(window):
        lo, hi = window * window_rows, min((window + 1) * window_rows, len(lengths))
        values = col[ptr[lo]:ptr[hi]]
        prev = col[ptr[max(0, lo - window_rows)]:ptr[lo]]
        result = dict(window=int(window), nnz=int(len(values)), rows=int(hi - lo),
                      distinct_x_ratio=float(len(np.unique(values)) / len(values)) if len(values) else None,
                      scheduled_original=scheduled(lengths[lo:hi]),
                      scheduled_grouped=scheduled(np.sort(lengths[lo:hi])[::-1]))
        for size in (32, 64, 128):
            blocks = address_blocks(values, size)
            result[f"model_blocks_{size}"] = int(len(blocks))
            result[f"adjacent_reuse_{size}"] = (float(len(np.intersect1d(blocks, address_blocks(prev, size))) / len(blocks))
                                                   if lo and len(blocks) else None)
        return result
    samples = [inspect(int(w)) for w in selected]
    # Supplemental extreme windows are explicitly separate from the grid sample.
    extremes = np.unique(np.argsort(lengths, kind="stable")[-min(8, len(lengths)):] // window_rows) if len(lengths) else []
    supplemental = sorted(set(map(int, extremes)) | ({0, count - 1} if count else set()))
    original = sum(s["scheduled_original"] for s in samples)
    grouped = sum(s["scheduled_grouped"] for s in samples)
    summary = dict(model="csr_locality_v1", op=op, total_windows=count, sampled_windows=len(samples),
                   coverage="exact" if len(samples) == count else "deterministic_even_windows_not_unbiased",
                   sampled_nnz=sum(s["nnz"] for s in samples), total_nnz=int(len(col)),
                   scheduled_original=original, scheduled_grouped=grouped,
                   grouped_position_ratio=grouped / original if original else None,
                   element_bytes=element_bytes, rhs_stride=rhs_stride,
                   window_rows=window_rows, rows_per_group=rows_per_group, lanes_per_row=lanes_per_row,
                   address_alignment="normalized_zero_offset_not_device_address",
                   metric_scope="logical_proxies_not_hardware_cache_or_occupancy",
                   grouping_scope="hypothetical_window_model_not_claimed_algorithm_schedule")
    return dict(summary=summary, windows=samples, supplemental_windows=[inspect(w) for w in supplemental])


def write_csr_locality_diagnostics(csv_path, row, arrays, rhs, shape, op, config, cache):
    """Best-effort diagnostics after timing; errors never erase the timed result."""
    import gzip
    import hashlib
    import json
    import traceback

    try:
        cfg = config or {}
        # Other algorithms use the same explicit comparison model, not their launch geometry.
        actual_window = row.get("alg") == "csr_window_grouped_reduce"
        w, r, v = ((cfg["window_rows"], cfg["rows_per_group"], cfg["lanes_per_row"])
                   if actual_window else (64, 8, 8))
        source_key = ("locality_source", row["matrix"], tuple(shape),
                      tuple((str(t.dtype), t.data_ptr(), tuple(t.stride())) for t in (*arrays, rhs)))
        if source_key not in cache:
            data, indices, indptr = (t.detach().cpu().contiguous() for t in arrays)
            digest = hashlib.sha256()
            for t in (data, indices, indptr):
                digest.update(str((str(t.dtype), tuple(t.shape))).encode())
                digest.update(t.view(torch.uint8).numpy().tobytes())
            structure = hashlib.sha256(str(tuple(shape)).encode() +
                                       indices.to(torch.int64).numpy().tobytes() +
                                       indptr.to(torch.int64).numpy().tobytes()).hexdigest()
            vector = rhs.detach().cpu().contiguous()
            fingerprint = hashlib.sha256(vector.view(torch.uint8).numpy().tobytes()).hexdigest()
            cache[source_key] = (indices.numpy(), indptr.numpy(), digest.hexdigest(), structure, fingerprint)
        indices, indptr, matrix_hash, structure_hash, rhs_hash = cache[source_key]
        config_key = json.dumps(cfg, sort_keys=True, default=str)
        key = (source_key, op, rhs.element_size(), rhs.stride(0), w, r, v, row.get("alg"), config_key)
        if key not in cache:
            payload = csr_locality_structure(indptr, indices, shape, op=op, element_bytes=rhs.element_size(),
                                             rhs_stride=rhs.stride(0), window_rows=w, rows_per_group=r, lanes_per_row=v)
            payload["execution_models"] = sparse_execution_structure(
                "spmv_csr", indices, indptr, shape, op=op, alg=row.get("alg", ""), config=cfg,
                rhs_shape=tuple(rhs.shape), rhs_stride=tuple(rhs.stride()),
                element_bytes=rhs.element_size(), a_bytes=arrays[0].element_size(), index_bytes=arrays[1].element_size())
            payload["summary"]["execution_models"] = payload["execution_models"]
            identity = dict(matrix=row["matrix"], structure=structure_hash, op=op,
                            element_bytes=rhs.element_size(), stride=rhs.stride(0), w=w, r=r, v=v,
                            alg=row.get("alg"), config=cfg)
            token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
            folder = Path(str(csv_path) + ".locality")
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{token}.json.gz"
            with gzip.open(target, "wt", encoding="utf-8") as handle:
                json.dump(dict(identity=identity, **payload), handle, ensure_ascii=False)
            cache[key] = dict(locality_diagnostic_status="collected", locality_diagnostic_reason="",
                              locality_diagnostic_path=str(target), locality_summary=payload["summary"])
        return dict(cache[key], structure_fingerprint=structure_hash,
                    matrix_fingerprint=row.get("matrix_fingerprint") or matrix_hash,
                    rhs_fingerprint=row.get("rhs_fingerprint") or rhs_hash)
    except Exception as exc:
        print(f"[locality diagnostic ERROR] {row.get('matrix')} {row.get('alg')}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        return dict(locality_diagnostic_status="ERROR", locality_diagnostic_reason=f"{type(exc).__name__}: {exc}")


def write_sparse_locality_diagnostics(operator, csv_path, row, arrays, rhs, shape, op, config, cache):
    """Persist extra structure models outside sampling; never alter formal results."""
    import gzip
    import hashlib
    import json
    import traceback

    try:
        source_key = ("sparse_diagnostic_source", operator, row["matrix"], tuple(shape),
                      tuple((str(t.dtype), t.data_ptr(), tuple(t.stride())) for t in (*arrays, rhs)))
        if source_key not in cache:
            data, first, second = (t.detach().cpu().contiguous() for t in arrays)
            structure = hashlib.sha256(str(tuple(shape)).encode() + first.to(torch.int64).numpy().tobytes()
                                       + second.to(torch.int64).numpy().tobytes()).hexdigest()
            values = hashlib.sha256(structure.encode() + str(data.dtype).encode()
                                    + data.view(torch.uint8).numpy().tobytes()).hexdigest()
            vector = rhs.detach().cpu().contiguous()
            vector_hash = hashlib.sha256(vector.view(torch.uint8).numpy().tobytes()).hexdigest()
            cache[source_key] = first.numpy(), second.numpy(), structure, values, vector_hash
        first, second, structure, values, vector_hash = cache[source_key]
        identity = dict(operator=operator, matrix=row["matrix"], structure=structure, op=op,
                        op_b=row.get("op_b", "non"), alg=row.get("alg"), config=config,
                        rhs_shape=tuple(rhs.shape), rhs_stride=tuple(rhs.stride()),
                        a_bytes=arrays[0].element_size(), index_bytes=arrays[1].element_size(),
                        element_bytes=rhs.element_size())
        token = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:24]
        key = ("sparse_execution_model", token)
        if key not in cache:
            payload = sparse_execution_structure(operator, first, second, shape, op=op,
                op_b=row.get("op_b", "non"), alg=row.get("alg", ""), config=config,
                rhs_shape=tuple(rhs.shape), rhs_stride=tuple(rhs.stride()),
                element_bytes=rhs.element_size(), a_bytes=arrays[0].element_size(), index_bytes=arrays[1].element_size())
            folder = Path(str(csv_path) + ".locality")
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / (token + ".json.gz")
            with gzip.open(target, "wt", encoding="utf-8") as handle:
                json.dump(dict(identity=identity, models=payload), handle, default=str, ensure_ascii=False)
            cache[key] = dict(locality_diagnostic_status="collected", locality_diagnostic_reason="",
                              locality_diagnostic_path=str(target), locality_summary=payload)
        return dict(cache[key], structure_fingerprint=structure,
                    matrix_fingerprint=row.get("matrix_fingerprint") or values,
                    rhs_fingerprint=row.get("rhs_fingerprint") or vector_hash)
    except Exception as exc:
        print(f"[locality diagnostic ERROR] {row.get('matrix')} {row.get('alg')}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        return dict(locality_diagnostic_status="ERROR", locality_diagnostic_reason=f"{type(exc).__name__}: {exc}")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flagsparse.sparse_operations._common import _ACCEL, _ACCEL_DEVICE_TYPE


ACCEL = _ACCEL


def _write_benchmark_state(path, payload):
    """Publish a complete snapshot; readers must never see partial JSON."""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, default=str, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def accelerator_available() -> bool:
    return bool(ACCEL.is_available())


def accelerator_device() -> torch.device:
    return torch.device(_ACCEL_DEVICE_TYPE)


def csr_tile_structure(indptr, *, tiles=(128, 256, 512, 1024), config=None):
    """CPU-only execution-CSR geometry; never kernel-consumed preparation.

    Counts model logical updates, not hardware transactions. Chunking bounds
    temporary memory even for very large input matrices.
    """
    import numpy as np

    p = np.asarray(indptr, dtype=np.int64)
    if p.ndim != 1 or not len(p) or p[0] != 0 or np.any(p[1:] < p[:-1]):
        raise ValueError("expected a monotone, zero-based CPU CSR indptr")
    nnz, rows = int(p[-1]), len(p) - 1
    lengths = np.diff(p)
    nonempty = lengths > 0
    result = dict(model="csr_tile_geometry_v2", source="cpu_execution_csr", rows=rows, nnz=nnz, tiles={})
    result["row_lengths"] = dict(empty_rows=int(np.count_nonzero(~nonempty)),
                                 mean=nnz / rows if rows else 0.0,
                                 maximum=int(lengths.max()) if rows else 0,
                                 p50=float(np.percentile(lengths, 50)) if rows else None,
                                 p90=float(np.percentile(lengths, 90)) if rows else None,
                                 p99=float(np.percentile(lengths, 99)) if rows else None)
    result["long_row_nnz_fraction"] = {
        str(limit): int(lengths[lengths > limit].sum()) / nnz if nnz else None
        for limit in (128, 256, 512, 1024, 4096)}
    result["atomic_count_basis"] = "per_real_component_logical_updates"
    result["scalar_groups"] = {}
    for width in (32, 64, 128):
        full = rows // width * width
        denominator = int(lengths[:full].reshape(-1, width).max(axis=1).sum()) * width if full else 0
        if full != rows:
            denominator += int(lengths[full:].max()) * (rows - full)
        result["scalar_groups"][str(width)] = dict(
            useful_positions=nnz, scheduled_positions=denominator,
            utilization=nnz / denominator if denominator else None,
            ratio_reason=None if denominator else "no_nonzeros",
            interpretation="logical_position_utilization_not_hardware_occupancy")

    for tile in tiles:
        if type(tile) is not int or tile <= 0:
            raise ValueError("tile sizes must be positive integers")
        count = (nnz + tile - 1) // tile
        homogeneous = 0
        # Histogram avoids retaining one span per NNZ tile.
        histogram = {}
        for first in range(0, count, 65536):
            starts = np.arange(first, min(count, first + 65536), dtype=np.int64) * tile
            ends = np.minimum(starts + tile, nnz) - 1
            lo = np.searchsorted(p, starts, side="right") - 1
            hi = np.searchsorted(p, ends, side="right") - 1
            homogeneous += int(np.count_nonzero(lo == hi))
            spans, frequencies = np.unique((hi - lo + 1)[hi != lo], return_counts=True)
            for span, frequency in zip(spans, frequencies):
                histogram[int(span)] = histogram.get(int(span), 0) + int(frequency)
        mixed = count - homogeneous
        def percentile(q):
            if not mixed:
                return None
            rank, cumulative = max(1, int(np.ceil(q * mixed))), 0
            for span, frequency in sorted(histogram.items()):
                cumulative += frequency
                if cumulative >= rank:
                    return span
        parts = (p[1:][nonempty] - 1) // tile - p[:-1][nonempty] // tile + 1
        result["tiles"][str(tile)] = dict(
            tile_count=count, single_owner_tile_count=homogeneous,
            single_owner_tile_ratio=homogeneous / count if count else None,
            ratio_reason=None if count else "no_nonzeros", mixed_tile_count=mixed,
            mixed_tile_row_span_p50=percentile(.5), mixed_tile_row_span_p90=percentile(.9),
            mixed_tile_row_span_max=max(histogram, default=None),
            full_row_count=int(np.count_nonzero(parts == 1)),
            crossing_row_count=int(np.count_nonzero(parts > 1)),
            predicted_boundary_atomic_updates=int(parts[parts > 1].sum()))
    cfg = config or {}
    if {"strips_per_program", "events_per_strip"} <= cfg.keys():
        q = cfg["strips_per_program"] * cfg["events_per_strip"]
        if type(q) is not int or q <= 0:
            raise ValueError("event capacity must be a positive integer")
        total = rows + nnz
        count = (total + q - 1) // q
        empty_tiles = single_tiles = single_nnz = 0
        def corank(diagonal):
            low, high = np.maximum(diagonal - nnz, 0), np.minimum(diagonal, rows)
            while np.any(low < high):
                active = low < high
                mid = (low + high) // 2
                boundary = p[np.minimum(mid + 1, rows)]
                right = boundary < diagonal - mid
                low = np.where(active & right, mid + 1, low)
                high = np.where(active & ~right, mid, high)
            return diagonal - low
        for first in range(0, count, 65536):
            diagonal = np.arange(first, min(first + 65536, count), dtype=np.int64) * q
            begin, end = corank(diagonal), corank(np.minimum(diagonal + q, total))
            live = begin < end
            owner0 = np.searchsorted(p, begin, side="right") - 1
            owner1 = np.searchsorted(p, np.maximum(end - 1, 0), side="right") - 1
            single = live & (owner0 == owner1)
            empty_tiles += int(np.count_nonzero(~live))
            single_tiles += int(np.count_nonzero(single))
            single_nnz += int((end - begin)[single].sum())
        result["event_classification"] = dict(
            events_per_program=q, program_count=count, empty_programs=empty_tiles,
            single_owner_programs=single_tiles, complex_programs=count - empty_tiles - single_tiles,
            single_owner_nnz=single_nnz, single_owner_nnz_fraction=single_nnz / nnz if nnz else None,
            interpretation="CPU structural counts; not time fractions or predicted speedup")
    if "long_row_threshold" in cfg and "segment_nnz" in cfg:
        threshold, segment = cfg["long_row_threshold"], cfg["segment_nnz"]
        if threshold <= 0 or segment <= 0:
            raise ValueError("queue threshold and segment must be positive")
        long_lengths = lengths[lengths > threshold]
        capacity = min(rows, nnz // (threshold + 1))
        jobs = nnz // segment + capacity if capacity else 0
        expected = int(((long_lengths + segment - 1) // segment).sum())
        result["queue"] = dict(expected_long_rows=int(long_lengths.size), expected_jobs=expected,
                               job_capacity=jobs, expected_active_job_ratio=expected / jobs if jobs else None,
                               ratio_reason=None if jobs else "zero_capacity")
    if {"short_row_threshold", "producer_num_warps", "rows_per_program"} <= cfg.keys() and "long_grid_blocks" not in cfg:
        threshold = cfg["short_row_threshold"]
        if type(threshold) is not int or threshold < 0:
            raise ValueError("row-queue threshold must be a nonnegative integer")
        queued = lengths > threshold
        capacity = min(rows, nnz // (threshold + 1))
        queued_rows = int(np.count_nonzero(queued))
        queued_nnz = int(lengths[queued].sum())
        result["row_queue"] = dict(short_row_threshold=threshold,
            expected_queued_rows=queued_rows, expected_queued_nnz=queued_nnz,
            queued_nnz_fraction=queued_nnz / nnz if nnz else None,
            row_queue_capacity=capacity,
            expected_active_program_ratio=queued_rows / capacity if capacity else None,
            ratio_reason=None if capacity else "zero_capacity",
            count_source="cpu_structure_model_not_gpu_readback")
        if "grid_blocks" in cfg:
            limit = cfg["grid_blocks"]
            if type(limit) is not int or not 1 <= limit <= 1024:
                raise ValueError("row-queue grid_blocks must be an integer between 1 and 1024")
            grid = min(capacity, limit)
            result["row_queue"].update(
                consumer_grid_limit=limit, consumer_grid_blocks=grid,
                expected_active_programs=min(queued_rows, grid),
                expected_active_program_ratio=min(queued_rows, grid) / grid if grid else None,
                expected_tasks_per_program=queued_rows / grid if grid else None,
                expected_max_rounds=(queued_rows + grid - 1) // grid if grid else 0,
                consumer_rounds_capacity=(capacity + grid - 1) // grid if grid else 0,
            )
    if "cooperative_parts" in cfg and "long_grid_blocks" not in cfg:
        threshold, parts = cfg["long_row_threshold"], cfg["cooperative_parts"]
        block, limit = cfg["block_nnz"], cfg["grid_blocks"]
        if (any(type(v) is not int for v in (threshold, parts, block, limit)) or threshold < 0
                or parts not in (1, 2, 4, 8, 16) or block <= 0 or not 1 <= limit <= 1024):
            raise ValueError("invalid cooperative structure configuration")
        long_lengths = lengths[lengths > threshold]
        queued = int(long_lengths.size)
        capacity = min(rows, nnz // (threshold + 1))
        grid = min(capacity, limit)
        chunks = (long_lengths + block - 1) // block
        useful_parts = int(np.minimum(chunks, parts).sum())
        result["cooperative_queue"] = dict(
            long_row_threshold=threshold, cooperative_parts=parts,
            expected_queued_rows=queued, expected_queued_nnz=int(long_lengths.sum()),
            queued_nnz_fraction=int(long_lengths.sum()) / nnz if nnz else None,
            row_queue_capacity=capacity, partial_slot_capacity=capacity * parts,
            row_grid_blocks=grid, consumer_grid_blocks=grid * parts,
            expected_partial_slots=queued * parts, expected_nonempty_part_tasks=useful_parts,
            expected_empty_part_tasks=queued * parts - useful_parts,
            expected_max_rounds=(queued + grid - 1) // grid if grid else 0,
            consumer_rounds_capacity=(capacity + grid - 1) // grid if grid else 0,
            # Queue insertion order depends on GPU scheduling; do not invent
            # worker makespan or occupancy from the CPU row order.
            count_source="cpu_structure_model_not_gpu_readback")
    if "long_grid_blocks" in cfg:
        short, long = cfg["short_row_threshold"], cfg["long_row_threshold"]
        parts, block, limit = cfg["cooperative_parts"], cfg["block_nnz"], cfg["long_grid_blocks"]
        if (any(type(v) is not int for v in (short, long, parts, block, limit)) or
                not 0 <= short < long or parts not in (1, 2, 4, 8, 16) or block <= 0 or not 1 <= limit <= 1024):
            raise ValueError("invalid three-tier structure configuration")
        medium = lengths[(lengths > short) & (lengths <= long)]
        long_lengths = lengths[lengths > long]
        cm, cl = min(rows, nnz // (short + 1)), min(rows, nnz // (long + 1))
        medium_limit = cfg.get("medium_grid_blocks", cm)
        if "medium_grid_blocks" in cfg and (type(medium_limit) is not int or not 1 <= medium_limit <= 1024):
            raise ValueError("invalid bounded medium structure configuration")
        medium_grid = min(cm, medium_limit)
        grid = min(cl, limit)
        useful_parts = int(np.minimum((long_lengths + block - 1) // block, parts).sum())
        # Order-independent task sizes. Never infer worker load from CPU row order.
        chunks = (long_lengths + block - 1) // block
        quotient, remainder = chunks // parts, chunks % parts
        histogram = {}
        for values, weights in ((quotient, parts - remainder), (quotient + 1, remainder)):
            for size, weight in zip(values.tolist(), weights.tolist()):
                if weight:
                    histogram[size] = histogram.get(size, 0) + weight
        total_tasks = int(long_lengths.size) * parts
        def task_percentile(q):
            rank, count = max(1, int(np.ceil(q * total_tasks))), 0
            for size in sorted(histogram):
                count += histogram[size]
                if count >= rank:
                    return size
        task_distribution = dict(
            unit="K_sized_chunks_not_time", tasks=total_tasks,
            total_chunks=int(chunks.sum()), zero_tasks=histogram.get(0, 0),
            p50=task_percentile(.5), p90=task_percentile(.9), p99=task_percentile(.99),
            maximum=max(histogram, default=0), histogram=histogram,
            queue_order="not_observed", worker_balance="not_inferred")
        result["three_tier_queue"] = dict(
            short_row_threshold=short, long_row_threshold=long,
            expected_short_rows=int(np.count_nonzero(lengths <= short)),
            expected_medium_rows=int(medium.size), expected_long_rows=int(long_lengths.size),
            expected_medium_nnz=int(medium.sum()), expected_long_nnz=int(long_lengths.sum()),
            medium_nnz_fraction=int(medium.sum()) / nnz if nnz else None,
            long_nnz_fraction=int(long_lengths.sum()) / nnz if nnz else None,
            medium_queue_capacity=cm, long_queue_capacity=cl, medium_grid_blocks=medium_grid,
            long_row_grid_blocks=grid, long_consumer_grid_blocks=grid * parts,
            expected_nonempty_part_tasks=useful_parts,
            expected_empty_part_tasks=int(long_lengths.size) * parts - useful_parts,
            long_part_chunks=task_distribution,
            count_source="cpu_structure_model_not_gpu_readback")
        if "medium_grid_blocks" in cfg:
            result["three_tier_queue"].update(
                medium_grid_limit=medium_limit,
                medium_rounds_capacity=(cm + medium_grid - 1) // medium_grid if medium_grid else 0,
                expected_medium_active_programs=min(int(medium.size), medium_grid),
                expected_medium_empty_programs=max(0, medium_grid - int(medium.size)),
                expected_medium_max_rounds=(int(medium.size) + medium_grid - 1) // medium_grid if medium_grid else 0)
        if "long_schedule" in cfg:
            schedule, batch, requested = cfg["long_schedule"], cfg["ticket_batch"], cfg["long_worker_programs"]
            if (schedule not in ("static", "ticket") or type(batch) is not int or batch not in (1, 4)
                    or type(requested) is not int or requested not in (0, 32, 64, 128, 256, 512, 1024, 2048, 4096)
                    or (schedule == "static" and batch != 1)):
                raise ValueError("invalid ticket structure configuration")
            workers = min(cl * parts, requested) if requested else grid * parts
            tasks = int(long_lengths.size) * parts
            claims = ((tasks - workers + batch - 1) // batch + workers
                      if schedule == "ticket" and tasks > workers else 0)
            result["three_tier_queue"].update(
                long_schedule=schedule, ticket_batch=batch, long_worker_limit=requested,
                long_consumer_grid_blocks=workers, task_capacity=cl * parts,
                expected_long_tasks=tasks, expected_initial_tasks=min(tasks, workers),
                predicted_ticket_acquisitions=claims, predicted_ticket_final_value=batch * claims,
                ticket_model_source="cpu_structure_not_device_counter")
    return result


def csr_queue_work_model(indptr, medium_rows, long_rows, *, block, parts, medium_grid, workers,
                         long_grid, mapping="flat"):
    """Offline work model using the actually observed producer order."""
    import numpy as np

    ptr = np.asarray(indptr, dtype=np.int64)
    medium = np.asarray(medium_rows, dtype=np.int64)
    long = np.asarray(long_rows, dtype=np.int64)
    if (ptr.ndim != 1 or not ptr.size or ptr[0] != 0 or np.any(np.diff(ptr) < 0)
            or mapping not in ("flat", "two_dimensional") or block <= 0 or parts <= 0
            or medium_grid < 0 or workers < 0 or long_grid < 0):
        raise ValueError("invalid task diagnostic model parameters")
    for rows in (medium, long):
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= ptr.size - 1):
            raise ValueError("invalid diagnostic queue owner")
    if len(np.unique(np.concatenate((medium, long)))) != medium.size + long.size:
        raise ValueError("duplicate/overlapping diagnostic row queues")
    if (medium.size and not medium_grid) or (long.size and not workers):
        raise ValueError("nonempty queue requires a nonzero grid")
    if mapping == "two_dimensional" and workers != long_grid * parts:
        raise ValueError("2D grid does not match worker count")
    lengths = np.diff(ptr)
    medium_chunks = (lengths[medium] + block - 1) // block
    long_chunks = (lengths[long] + block - 1) // block
    mt = np.zeros(medium_grid, dtype=np.int64)
    mw = np.zeros(medium_grid, dtype=np.int64)
    if medium.size:
        owners = np.arange(medium.size, dtype=np.int64) % medium_grid
        np.add.at(mt, owners, 1)
        np.add.at(mw, owners, medium_chunks)
    tasks = np.zeros(workers, dtype=np.int64)
    work = np.zeros(workers, dtype=np.int64)
    maxima = np.zeros(workers, dtype=np.int64)
    initial = np.zeros(workers, dtype=np.int64)
    histogram = {}
    slots = np.arange(long.size, dtype=np.int64)
    for part in range(parts):
        sizes = long_chunks * (part + 1) // parts - long_chunks * part // parts
        if not long.size:
            continue
        ids = slots * parts + part
        owners = ids % workers if mapping == "flat" else part * long_grid + slots % long_grid
        np.add.at(tasks, owners, 1)
        np.add.at(work, owners, sizes)
        np.maximum.at(maxima, owners, sizes)
        first = ids < workers if mapping == "flat" else slots < long_grid
        np.add.at(initial, owners[first], sizes[first])
        unique, counts = np.unique(sizes, return_counts=True)
        for size, count in zip(unique.tolist(), counts.tolist()):
            histogram[size] = histogram.get(size, 0) + count
    def summary(values):
        return dict(total=int(values.sum()), maximum=int(values.max()) if values.size else 0,
                    mean=float(values.mean()) if values.size else 0.0,
                    max_over_mean=float(values.max() / values.mean()) if values.size and values.mean() else None,
                    nonzero=int(np.count_nonzero(values)))
    return dict(model="observed_queue_static_chunk_work_v1", unit="K_sized_chunks_not_time_or_occupancy",
                mapping=mapping, block_nnz=block, parts=parts,
                medium_row_ids=medium.tolist(), long_row_ids=long.tolist(),
                medium_row_chunks=medium_chunks.tolist(), long_row_chunks=long_chunks.tolist(),
                long_part_chunk_histogram=histogram,
                medium_worker_tasks=mt.tolist(), medium_worker_chunks=mw.tolist(),
                long_worker_tasks=tasks.tolist(), long_worker_chunks=work.tolist(),
                long_worker_max_task_chunks=maxima.tolist(), long_worker_initial_chunks=initial.tolist(),
                long_worker_remaining_chunks=(work-initial).tolist(),
                medium_summary=summary(mw), long_summary=summary(work),
                task_count=int(tasks.sum()), total_long_chunks=int(work.sum()))


def collect_csr_task_diagnostics(prepared, rhs, expected_output, *, repeats=1):
    """Separate, synchronous diagnostic launches; never used inside benchmark sampling.

    Temporarily wrap the producer to retain this run's real queue tensors. Only
    the ticket consumer uses an instrumented replacement; all overrides restore
    even after compilation/execution failure. Standalone benchmark use is serial.
    """
    import hashlib
    import importlib
    from flagsparse.sparse_operations import _spmv_csr_kernels as kernels
    from flagsparse.sparse_operations import _spmv_csr_config as policy

    if prepared.alg not in policy.THREE_TIER_ALGORITHMS:
        return dict(status="not_applicable", reason="requires a three-tier CSR route")
    if type(repeats) is not int or not 1 <= repeats <= 16:
        raise ValueError("task diagnostic repeats must be between 1 and 16")
    route = importlib.import_module("flagsparse.sparse_operations.spmv_csr")
    producer, ticket = kernels.three_tier_producer_kernel, kernels.three_tier_ticket_consumer_kernel
    ptr = prepared.kernel_indptr.cpu().numpy()
    expected = expected_output.detach().cpu()
    cfg = prepared.config
    results = []
    for iteration in range(repeats):
        captured = {}
        class ProducerCapture:
            def __getitem__(self, grid):
                launch = producer[grid]
                def call(*args, **kwargs):
                    captured.update(counts=args[5], medium=args[6], long=args[7])
                    return launch(*args, **kwargs)
                return call
        class TicketTrace:
            def __getitem__(self, grid):
                def call(*args, **kwargs):
                    trace = torch.empty((kwargs["WORKERS"], 6), dtype=torch.int64, device=rhs.device)
                    captured["trace"] = trace
                    return kernels.three_tier_ticket_trace_kernel[grid](*args, trace, **kwargs)
                return call
        try:
            kernels.three_tier_producer_kernel = ProducerCapture()
            if prepared.alg == "csr_three_tier_ticket_reduce":
                kernels.three_tier_ticket_consumer_kernel = TicketTrace()
            output = route.flagsparse_spmv_csr_run(prepared, rhs, out_dtype=expected_output.dtype)
            # These synchronizations and reads are outside all performance samples.
            torch.testing.assert_close(output.detach().cpu(), expected, rtol=0, atol=0, equal_nan=True)
        finally:
            kernels.three_tier_producer_kernel = producer
            kernels.three_tier_ticket_consumer_kernel = ticket
        stats = policy.three_tier_queue_capacity(prepared.n_rows, prepared.data.numel(), cfg, prepared.data.dtype)
        gm = min(stats["medium_queue_capacity"], cfg.get("medium_grid_blocks", stats["medium_queue_capacity"]))
        gl = min(stats["long_queue_capacity"], cfg["long_grid_blocks"])
        workers = (policy.ticket_queue_capacity(prepared.n_rows, prepared.data.numel(), cfg, prepared.data.dtype)["long_worker_programs"]
                   if prepared.alg == "csr_three_tier_ticket_reduce" else gl * cfg["cooperative_parts"])
        counts = captured["counts"].cpu().tolist() if captured else [0, 0, 0]
        qm, ql = counts[:2]
        medium = captured["medium"][:qm].cpu().numpy() if captured else []
        long = captured["long"][:ql].cpu().numpy() if captured else []
        # Validate actual queues against the CSR, not just their counts.
        import numpy as np
        lengths = np.diff(ptr)
        assert np.array_equal(np.sort(medium), np.flatnonzero((lengths > cfg["short_row_threshold"]) & (lengths <= cfg["long_row_threshold"])))
        assert np.array_equal(np.sort(long), np.flatnonzero(lengths > cfg["long_row_threshold"]))
        mapping = "two_dimensional" if prepared.alg in ("csr_three_tier_queue_reduce", "csr_three_tier_bounded_reduce") else "flat"
        model = csr_queue_work_model(ptr, medium, long, block=cfg["block_nnz"], parts=cfg["cooperative_parts"],
                                     medium_grid=gm, workers=workers, long_grid=gl, mapping=mapping)
        model.update(iteration=iteration, queue_order_sha256=hashlib.sha256(np.asarray(long, dtype="<i8").tobytes()).hexdigest(),
                     medium_queue_sha256=hashlib.sha256(np.asarray(medium, dtype="<i8").tobytes()).hexdigest(),
                     counters=counts, output_matches_uninstrumented=True,
                     worker_model_basis="static_assignment_on_this_actual_queue")
        if "trace" in captured:
            trace = captured["trace"].cpu().numpy()
            total = ql * cfg["cooperative_parts"]
            claims = ((total - workers + cfg["ticket_batch"] - 1) // cfg["ticket_batch"] + workers
                      if cfg["long_schedule"] == "ticket" and total > workers else 0)
            assert int(trace[:, 0].sum()) == total
            assert int(trace[:, 1].sum()) == model["total_long_chunks"]
            assert int(trace[:, 3].sum()) == claims and counts[2] == claims * cfg["ticket_batch"]
            model.update(observed_worker_trace=trace.tolist(),
                         trace_columns=["tasks", "chunks", "max_task_chunks", "claims", "initial_chunks", "remaining_chunks"],
                         trace_scope="separate_instrumented_run_not_timed_run",
                         trace_schedule_perturbation="extra_loads_and_stores_can_change_ticket_acquisition_order")
            if cfg["long_schedule"] == "static":
                assert trace[:, 0].tolist() == model["long_worker_tasks"]
                assert trace[:, 1].tolist() == model["long_worker_chunks"]
        results.append(model)
    return dict(status="collected", algorithm=prepared.alg, config=dict(cfg),
                output_dtype=str(expected_output.dtype), repetitions=results,
                timing_scope="diagnostics_excluded_from_all_performance_samples")


def write_csr_task_diagnostics(csv_path, row, prepared, rhs, expected_output, repeats):
    """Persist detailed queues separately; keep terminal/CSV compact."""
    import gzip
    import hashlib
    import json

    payload = collect_csr_task_diagnostics(prepared, rhs, expected_output, repeats=repeats)
    if payload["status"] == "not_applicable":
        return dict(task_diagnostic_status="not_applicable", task_diagnostic_reason=payload["reason"])
    identity = {k: row.get(k) for k in ("matrix", "dtype", "type_combo", "op", "index_dtype", "indptr_dtype", "alg")}
    identity["config"] = prepared.config
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    folder = Path(str(csv_path) + ".task_diagnostics")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (digest + ".json.gz")
    payload.update(identity=identity, timing_samples={key: row.get(key) for key in ("timing_samples", "wall_samples")},
                   measurement={key: row.get(key) for key in ("ms", "gpu_ms", "prepared_run_ms", "sample_rule",
                       "output_reused", "event_time_boundary", "output_allocation_policy")})
    with gzip.open(target, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False)
    return dict(task_diagnostic_status="collected", task_diagnostic_reason="", task_diagnostic_path=str(target),
                task_diagnostic_runs=len(payload["repetitions"]),
                task_queue_order_variants=len({(r["medium_queue_sha256"], r["queue_order_sha256"]) for r in payload["repetitions"]}))


def coo_run_structure(owners, *, tiles=(32, 64, 128, 256, 512, 1024)):
    """Classify original output-owner order on CPU, with bounded tile batches.

    The single-owner class has priority, including a one-element tail. No-adjacent
    tiles may still repeat an owner non-contiguously. No input sorting is allowed.
    """
    import numpy as np

    owners = np.asarray(owners, dtype=np.int64)
    if owners.ndim != 1:
        raise ValueError("expected nonnegative one-dimensional COO output owners")
    nnz = len(owners)
    for start in range(0, nnz, 2**20):
        if np.any(owners[start:start + 2**20] < 0):
            raise ValueError("expected nonnegative one-dimensional COO output owners")
    result = dict(model="coo_run_geometry_v1", source="cpu_original_output_owner_order",
                  nnz=nnz, tiles={})
    for tile in tiles:
        if type(tile) is not int or tile <= 0 or tile > 2**20:
            raise ValueError("tile must be an integer in [1, 2**20]")
        counts = dict(single_owner=0, no_adjacent_equal=0, segmented=0)
        weights = dict.fromkeys(counts, 0)
        chunk = max(1, 2**20 // tile) * tile
        full = nnz // tile * tile
        for start in range(0, full, chunk):
            group = owners[start:min(full, start + chunk)].reshape(-1, tile)
            single = np.all(group == group[:, :1], axis=1)
            no_adjacent = ~single & ~np.any(group[:, 1:] == group[:, :-1], axis=1)
            for name, count in (("single_owner", np.count_nonzero(single)),
                                ("no_adjacent_equal", np.count_nonzero(no_adjacent)),
                                ("segmented", np.count_nonzero(~single & ~no_adjacent))):
                counts[name] += int(count)
                weights[name] += int(count) * tile
        tail = owners[full:]
        if tail.size:
            name = ("single_owner" if np.all(tail == tail[0]) else
                    "no_adjacent_equal" if not np.any(tail[1:] == tail[:-1]) else "segmented")
            counts[name] += 1
            weights[name] += int(tail.size)
        total = (nnz + tile - 1) // tile
        result["tiles"][str(tile)] = dict(
            tile_count=total, counts=counts, nnz_by_class=weights,
            tile_fraction={key: value / total if total else None for key, value in counts.items()},
            nnz_fraction={key: value / nnz if nnz else None for key, value in weights.items()},
            ratio_reason=None if nnz else "no_nonzeros")
    return result


def csc_column_structure(indptr, indices, n_rows, *, op="non"):
    """CPU-only column lengths and non-scatter row contribution distribution."""
    import numpy as np

    p = np.asarray(indptr, dtype=np.int64)
    idx = np.asarray(indices, dtype=np.int64)
    if (p.ndim != 1 or not p.size or p[0] != 0 or np.any(p[1:] < p[:-1])
            or p[-1] != idx.size or idx.ndim != 1 or n_rows < 0
            or np.any(idx < 0) or np.any(idx >= n_rows)):
        raise ValueError("invalid CPU CSC structure")
    def distribution(lengths):
        total = int(lengths.sum())
        return dict(count=int(lengths.size), empty=int(np.count_nonzero(lengths == 0)),
                    maximum=int(lengths.max()) if lengths.size else 0,
                    percentiles={str(q): float(np.percentile(lengths, q)) if lengths.size else None
                                 for q in (50, 90, 99)},
                    long_nnz_fraction={str(limit): int(lengths[lengths > limit].sum()) / total if total else None
                                       for limit in (32, 128, 256, 1024, 4096)})
    result = dict(model="csc_column_geometry_v1", source="cpu_original_csc", op=op,
                  nnz=int(idx.size), columns=distribution(np.diff(p)))
    if op == "non":
        result["output_row_contributions"] = distribution(np.bincount(idx, minlength=n_rows))
    return result


def add_type_combo_arguments(parser, *, spmm=False):
    """Extend the existing CLIs without changing their legacy defaults."""
    add_profiler_arguments(parser)
    parser.add_argument("--type-combos", help="A:RHS:output triples, comma-separated; "
                        "FP16/BF16 inputs with matching or FP32 output, plus CSR-only float32:float32:float64")
    if spmm:
        parser.add_argument("--op-b", default="non", help="non,trans,conj or all (type-combos or CSR SpMM)")
    parser.add_argument("--vendor-diagnostic", default=None, help="CSC SpMM: ones_fanin,rectangular")
    parser.add_argument("--diagnostic-lengths", default="128,256,512,1024,2048,4096")
    parser.add_argument("--vendor-alg", default="default", help="CUDA SpMM: default,csr_alg1,csr_alg2,csr_alg3")
    parser.add_argument("--vendor-preprocess", default=None, help="off,on; omit to preserve backend defaults")
    for option, kwargs in (
        ("--indptr-dtypes", dict(default=None)),
        ("--config", dict(default=None)),
        ("--fail-fast", dict(action="store_true")),
        ("--exclude-raw", dict(action="store_true", help="Exclude TLE Raw algorithms; retain non-Raw TLE layouts/shared kernels")),
        ("--synthetic", dict(action="store_true")),
        ("--vendor-timeout", dict(type=float, default=180.0)),
        ("--reference-bandwidth-gbs", dict(type=float, default=None)),
        ("--reference-bandwidth-source", dict(default=None)),
        ("--reference-peak-gflops", dict(type=float, default=None)),
        ("--reference-peak-source", dict(default=None)),
        ("--perf-metrics", dict(action="store_true", help="Useful real-value throughput and modeled logical bandwidth for CSR/COO/CSC SpMV/SpMM; not hardware counters")),
        ("--locality-diagnostics", dict(action="store_true", help="Bounded CPU structure/mapping models outside sampling; requires --perf-metrics and CSV")),
        ("--task-diagnostics", dict(action="store_true", help="CSR SpMV only: separate queue/worker diagnostics, outside performance samples")),
        ("--task-diagnostic-repeats", dict(type=int, default=1, help="Separate diagnostic runs per three-tier case (1..16)")),
    ):
        if option not in parser._option_string_actions:
            parser.add_argument(option, **kwargs)
    parser.add_argument("--no-perf-metrics", dest="perf_metrics", action="store_false",
                        default=False, help="Disable modeled metrics, including a runner's backend default")
    for alias, candidates in (
        ("--ops", ("--op",)), ("--dtypes", ("--dtype",)),
        ("--index-dtypes", ("--index-dtype",)),
        ("--no-vendor", ("--no-cusparse",)),
    ):
        if alias not in parser._option_string_actions:
            for candidate in candidates:
                if candidate in parser._option_string_actions:
                    action = parser._option_string_actions[candidate]
                    action.option_strings.append(alias)
                    parser._option_string_actions[alias] = action
                    break
    if spmm and "--dense-cols" in parser._option_string_actions:
        # Preserve ints for old commands; explicit combinations may use an N grid.
        def dense_columns(value):
            return value if "," in value else int(value)
        parser._option_string_actions["--dense-cols"].type = dense_columns


def parse_type_combos(value, argv, *, operator=None):
    """Pure CLI validation; parser defaults are not explicit dtype requests."""
    if any(token.split("=", 1)[0] in ("--dtype", "--dtypes") for token in argv):
        raise ValueError("--type-combos conflicts with explicit --dtype/--dtypes")
    allowed = {
        (storage, storage, output)
        for storage in ("float16", "bfloat16")
        for output in (storage, "float32")
    }
    combos = tuple(dict.fromkeys(tuple(part.strip() for part in item.split(":"))
                                for item in value.split(",")))
    fp32_fp64 = ("float32", "float32", "float64")
    if fp32_fp64 in combos:
        if operator not in ("spmv_csr", "spmm_csr"):
            raise ValueError("float32:float32:float64 requires CSR SpMV or CSR SpMM; "
                             "other formats are not supported")
        allowed.add(fp32_fp64)
    if not combos or any(combo not in allowed for combo in combos):
        raise ValueError("expected FP16/BF16 matching inputs with same-type or FP32 output, "
                         "or float32:float32:float64 for CSR SpMV/SpMM")
    return combos


def algorithm_exclusion_reason(spec, *, exclude_raw=False, exclude_tle=False):
    """Filter declarative specs without preparing a kernel or a Raw compiler."""
    if exclude_raw and spec.get("uses_tle_raw", False):
        return "excluded TLE Raw"
    if exclude_tle and spec.get("uses_tle", False):
        return "excluded TLE"
    return None


def parse_vendor_options(operator, args):
    """Validate explicit diagnostics before device or baseline setup."""
    def tokens(value, allowed):
        values = tuple(dict.fromkeys(value.split(",")))
        if not values or any(v not in allowed for v in values):
            raise ValueError(f"expected values in {allowed}, got {value!r}")
        return values
    algorithms = tokens(args.vendor_alg, ("default", "csr_alg1", "csr_alg2", "csr_alg3"))
    preprocessing = tuple(v == "on" for v in tokens(args.vendor_preprocess, ("off", "on"))) if args.vendor_preprocess else (None,)
    cases = tokens(args.vendor_diagnostic, ("ones_fanin", "rectangular")) if args.vendor_diagnostic else ()
    if cases and operator != "spmm_csc":
        raise ValueError("--vendor-diagnostic currently requires spmm_csc")
    if (algorithms != ("default",) or preprocessing != (None,)) and operator not in ("spmm_csr", "spmm_csc"):
        raise ValueError("vendor algorithm/preprocess scanning requires CSR/CSC SpMM")
    lengths = tuple(dict.fromkeys(int(x) for x in args.diagnostic_lengths.split(",")))
    if not lengths or any(x < 1 or x > 65536 for x in lengths):
        raise ValueError("diagnostic lengths must be in 1..65536")
    if (cases or algorithms != ("default",) or preprocessing != (None,)) and not args.type_combos:
        raise ValueError("vendor diagnostics/scanning require --type-combos")
    return algorithms, preprocessing, cases, lengths


HCU_CSR_SAMPLE_FIELDS = ("sample_count", "sample_kept", "sample_min_ms", "sample_median_ms",
                         "sample_max_ms", "sample_cv")


CUDA_CSR_LAUNCH_FIELDS = ("cuda_launch_mode", "cuda_launch_hits", "cuda_launch_misses",
                          "cuda_prebound_hits", "cuda_stage_hits", "cuda_launch_fallbacks", "cuda_launch_reason")
CUDA_CSR_PUBLIC_FIELDS = CUDA_CSR_LAUNCH_FIELDS + (
    "raw_speedup_vs_vendor", "strict_speedup_vs_vendor", "comparison_reason",
    "vendor_cuda_samples_ms", "host_submit_samples_ms", "vendor_host_submit_samples_ms",
    "input_seed", "rhs_source_dtype", "rhs_fingerprint",
)


def cuda_csr_comparison(row):
    """Separate timed pairs, validated input/output pairs, and matching accumulators."""
    from tests.utils import finite_speedup

    raw = finite_speedup(row.get("vendor_ms"), row.get("ms"))
    verified = row.get("status") == row.get("vendor_status") == "PASS" and raw is not None
    strict = verified and row.get("compute_dtype") and row["compute_dtype"] == row.get("vendor_compute_dtype")
    return dict(raw_speedup_vs_vendor=raw, speedup_vs_vendor=raw if verified else None,
                strict_speedup_vs_vendor=raw if strict else None,
                comparison_reason="" if strict else ("compute dtype mismatch" if verified else "missing validated pair"))


def _cuda_csr_internal_control(run, prepared, rhs, target_dtype, golden, tolerances, warmup, iters):
    """The pre-12.23 mixed API allocated out per call and measured after public validation."""
    from tests.utils import paired_timing_summary, tensor_accuracy_metrics

    diagnostic = dict(legacy_internal_boundary="internal_event_after_public_validation",
                      legacy_internal_output_reused=False)
    try:
        kwargs = dict(out_dtype=target_dtype, return_time=True, return_meta=True)
        for _ in range(1 + warmup):
            run(prepared, rhs, **kwargs)
        gpu, cpu = [], []
        for _ in range(iters):
            value, elapsed, meta = run(prepared, rhs, **kwargs)
            gpu.append(float(meta.get("gpu_ms", elapsed)))
            cpu.append(float(meta.get("process_cpu_ms", 0.0)))
        metrics = tensor_accuracy_metrics(value, golden, *tolerances)
        diagnostic.update(legacy_internal_ms=paired_timing_summary(cpu, gpu)["ms"],
                          legacy_internal_samples_ms=dict(cpu_ms=cpu, gpu_ms=gpu),
                          legacy_internal_status="PASS" if metrics["passed"] else "FAIL",
                          legacy_internal_max_error=metrics["max_error"])
    except Exception as exc:
        diagnostic.update(legacy_internal_status="ERROR", legacy_internal_reason=str(exc))
    return diagnostic


HCU_CSR_LAUNCH_FIELDS = ("hcu_compiled_enabled", "hcu_compiled_hits", "hcu_jit_misses",
                         "hcu_prebound_enabled", "hcu_prebound_hits", "hcu_merge_main_hits",
                         "hcu_merge_fixup_hits", "hcu_merge_main_misses", "hcu_merge_fixup_misses",
                         "hcu_v3_enabled", "hcu_fused_checks", "hcu_segbin_hits", "hcu_segbin_misses",
                         "hcu_v4_enabled", "hcu_native_checks", "hcu_v5_enabled",
                         "hcu_v5_hits", "hcu_v5_binds", "hcu_v5_misses", "hcu_v5_table_bytes",
                         "hcu_launch_version", "hcu_launch_reason", "hcu_launch_kernel", "hcu_launch_grid",
                         "hcu_bound_config")


def hcu_csr_launch_counts(prepared):
    """Snapshot after Event samples, before extra wall/diagnostic runs."""
    launch = getattr(prepared, "_hcu_launch", None)
    main = getattr(launch, "merge_main", None)
    fix = getattr(launch, "merge_fixup", None)
    seg = getattr(launch, "segbin", None)
    light = hasattr(launch, "try_replay")
    snap = getattr(launch, "snapshot", None)
    entry = getattr(launch, "entry", None)
    reason = getattr(launch, "ineligible", "")
    if light and prepared.alg not in launch.routes:
        reason = "outside V5 single-kernel routes"
    elif light and not launch.light_hits:
        reason = reason or "no V5 replay observed"
    elif hasattr(launch, "native_checks") and not launch.native_checks:
        reason = reason or "no successful native check"
    return dict(hcu_compiled_enabled=launch is not None,
                hcu_v5_enabled=light, hcu_v5_hits=getattr(launch, "light_hits", 0),
                hcu_v5_binds=getattr(launch, "light_binds", 0),
                hcu_v5_misses=dict(getattr(launch, "light_misses", {})),
                hcu_v5_table_bytes=snap[0].numel()*snap[0].element_size() if snap else 0,
                hcu_launch_version=type(launch).__name__ if launch else "jit",
                hcu_launch_reason=reason,
                hcu_launch_kernel=(getattr(entry[0], "__name__", None) or
                                   getattr(getattr(entry[0], "fn", None), "__name__", "")) if entry else "",
                hcu_launch_grid=entry[1] if entry else None,
                hcu_bound_config=getattr(prepared, "config", None),
                hcu_v4_enabled=hasattr(launch, "native_checks"),
                hcu_native_checks=getattr(launch, "native_checks", 0),
                hcu_v3_enabled=hasattr(launch, "checked_run"),
                hcu_fused_checks=getattr(launch, "fused_checks", 0),
                hcu_segbin_hits=seg.hits if seg else 0,
                hcu_segbin_misses=seg.misses if seg else 0,
                hcu_compiled_hits=launch.hits if launch else 0,
                hcu_prebound_enabled=hasattr(launch, "prebound_hits"),
                hcu_prebound_hits=getattr(launch, "prebound_hits", 0),
                hcu_merge_main_hits=main.hits if main else 0,
                hcu_merge_fixup_hits=fix.hits if fix else 0,
                hcu_merge_main_misses=main.misses if main else 0,
                hcu_merge_fixup_misses=fix.misses if fix else 0,
                hcu_jit_misses=launch.misses if launch else 0)


def hcu_csr_comparison(row):
    """Preserve measured ratios separately from verified like-for-like speedups."""
    from tests.utils import finite_speedup

    raw = finite_speedup(row.get("vendor_ms"), row.get("ms"))
    reason = ""
    if row.get("vendor_status") != "PASS" or row.get("status") != "PASS" or raw is None:
        reason = "missing validated pair"
    elif not row.get("compute_dtype") or row.get("vendor_compute_dtype") != row["compute_dtype"]:
        reason = "compute dtype mismatch"
    return dict(raw_speedup_vs_vendor=raw, speedup_vs_vendor=None if reason else raw,
                comparison_reason=reason)


HCU_BATCH_FIELDS = ("preprocess_ms", "solve_batch_ms", "solve_ms", "solve_gflops", "batch20_output_init",
                    "event_pairs", "warmup_calls", "solve_calls")


def hcu_csr_prepare(prepare, arrays, shape, op, alg, config, stream):
    """Time one public prepare, including completion of its work on the input stream."""
    from time import perf_counter
    stream.synchronize()
    start = perf_counter()
    plan = prepare(*arrays, shape, op=op, alg=alg, config=config)
    stream.synchronize()
    return plan, (perf_counter() - start) * 1000


def hcu_batch20_solve(fn, accel):
    """One event interval. Never replay after the measured sequence."""
    import math

    stream = accel.current_stream()
    start = accel.Event(enable_timing=True)
    stop = accel.Event(enable_timing=True)
    for _ in range(5):
        fn()
    stream.synchronize()
    start.record(stream)
    for _ in range(20):
        value = fn()
    stop.record(stream)
    stop.synchronize()
    elapsed = start.elapsed_time(stop)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError(f"invalid HCU Batch20 interval: {elapsed}")
    return value, elapsed


def hcu_batch20_fields(preprocess_ms, batch_ms, nnz):
    solve = batch_ms / 20
    return dict(preprocess_ms=preprocess_ms, solve_batch_ms=batch_ms, solve_ms=solve,
                solve_gflops=2 * nnz / (solve * 1e6), event_pairs=1, warmup_calls=5, solve_calls=20)


def _hcu_batch20_fp32_compute(prepared, policy, kernels):
    """Mirror the HCU Non route's accumulation policy without another solve."""
    if (prepared.rocm_nnz_plan is not None
            or (prepared.non_gather_plan is not None and prepared.alg_requested == "auto")):
        return "float32"
    base = policy.HCU_NON_VARIANTS.get(prepared.alg, prepared.alg)
    if (base in ("row_tile", "row_vector", "row_split_reduce", "row_adaptive_split")
            and kernels.uses_native_rocm_fp32_accumulation(prepared)):
        return "float32"
    return policy.compute_dtype(base, prepared.data.dtype)


def hcu_batch20_route(prepare, run, arrays, shape, rhs, output_dtype, alg, config):
    """HCU CSR Non only. Upload, reference and fixed output are outside P."""
    from os import getenv
    init = getenv("FLAGSPARSE_HCU_BATCH20_INIT", "nan")
    if init not in ("nan", "zero"):
        raise ValueError("FLAGSPARSE_HCU_BATCH20_INIT must be nan or zero")
    with torch.cuda.device(rhs.device):
        out = torch.full((shape[0],), float("nan") if init == "nan" else 0., dtype=output_dtype, device=rhs.device)
        prepared, prep_ms = hcu_csr_prepare(prepare, arrays, shape, "non", alg, config,
                                           torch.cuda.current_stream())
        value, batch_ms = hcu_batch20_solve(lambda: run(prepared, rhs, out=out), torch.cuda)
        if value is not out:
            raise RuntimeError("Batch20 requires the supplied output buffer")
        # No return_meta launch. The benchmark validates this exact buffer.
        fields = hcu_batch20_fields(prep_ms, batch_ms, arrays[0].numel())
        fields["batch20_output_init"] = init
        ms = fields["solve_ms"]
        meta = dict(prepared.compiler_environment)
        meta.update(alg=prepared.alg, alg_requested=prepared.alg_requested, alg_resolved=prepared.alg,
                    config=prepared.config, config_source=prepared.config_source,
                    indices_dtype=str(prepared.kernel_indices.dtype).removeprefix("torch."),
                    indptr_dtype=str(prepared.kernel_indptr.dtype).removeprefix("torch."),
                    output_dtype=str(out.dtype).removeprefix("torch."),
                    ms=ms, gpu_ms=ms, op_gpu_ms=ms, op_total_ms=ms, process_cpu_ms=0.0,
                    event_time_boundary="one_event_pair_20_public_runs",
                    sample_rule="one batch / 20", **fields)
        if rhs.dtype in (torch.float16, torch.bfloat16):
            meta["compute_dtype"] = "float32"
        elif rhs.dtype == torch.float64:
            meta["compute_dtype"] = "float64"
        elif rhs.dtype == torch.float32:
            from flagsparse.sparse_operations import _spmv_csr_config, _spmv_csr_kernels
            meta["compute_dtype"] = _hcu_batch20_fp32_compute(prepared, _spmv_csr_config, _spmv_csr_kernels)
        return prepared, out, meta


def _hcu_csr_public_samples(run, prepared, rhs, out, warmup, iters):
    """Match regular HCU CSR and hipSPARSE, including per-call planning in the event."""
    from flagsparse.sparse_operations._spmv_csr_benchmark import event_benchmark

    samples = []
    value, ms = event_benchmark(lambda: run(prepared, rhs, out=out), warmup, iters,
                                samples_out=samples)
    # Keep the actual timed output intact for the correctness check.
    _, meta = run(prepared, rhs, out=torch.empty_like(out), return_meta=True)
    if meta["process_cpu_ms"] != 0:
        raise RuntimeError("HCU CSR event cannot account for separately timed CPU work")
    meta.update(gpu_ms=ms, op_gpu_ms=ms, ms=ms, op_total_ms=ms)
    return value, meta, samples


def run_type_combo_benchmark(operator, args, parser, argv=None):
    """Explicit combinations in the original six CLIs, using registered runs.

    This branch shares prepare, timing and CSV handling across formats. It does
    not call q4/mixed kernels, bind private kernels, or cache extra runtime work.
    Returning False leaves the script's historical delivery path unchanged.
    """
    import csv
    import importlib
    import itertools
    import json
    import traceback

    tokens = list(sys.argv[1:] if argv is None else argv)
    validate_profiler_arguments(operator, args, parser)
    if getattr(args, "locality_diagnostics", False) and not args.perf_metrics:
        parser.error("--locality-diagnostics requires --perf-metrics")
    if getattr(args, "task_diagnostics", False) and (operator != "spmv_csr" or not args.perf_metrics or not 1 <= args.task_diagnostic_repeats <= 16):
        parser.error("--task-diagnostics requires SpMV CSR, --perf-metrics, and diagnostic repeats in 1..16")
    try:
        vendor_algs, vendor_preprocessing, diagnostic_cases, diagnostic_lengths = parse_vendor_options(operator, args)
    except ValueError as exc:
        parser.error(str(exc))
    reference_options = dict(reference_gbs=args.reference_bandwidth_gbs,
                             bandwidth_source=args.reference_bandwidth_source,
                             peak_gflops=args.reference_peak_gflops, peak_source=args.reference_peak_source)
    if any(value is not None for value in reference_options.values()) and not args.perf_metrics:
        parser.error("reference bandwidth/peak options require --perf-metrics")
    if not args.type_combos:
        # All six regular CSR/COO/CSC paths expose the same model. For legacy
        # COO entry points, metrics select the registered default route.
        if operator == "spmv_coo" and getattr(args, "perf_metrics", False) and not getattr(args, "alg", None):
            args.alg = "auto"
        if getattr(args, "op_b", "non") != "non" and operator != "spmm_csr":
            parser.error("--op-b requires --type-combos except CSR SpMM")
        if isinstance(getattr(args, "dense_cols", None), str) and operator != "spmm_csr":
            parser.error("a --dense-cols list requires --type-combos except CSR SpMM")
        return False
    from flagsparse.sparse_operations._common import _backend_name
    from flagsparse.sparse_operations._spmv_csr_config import BackendCapabilityUnavailable
    from tests import cusparse_generic_baseline as vendor
    from tests import mtx_fast
    from tests.pytest.accuracy_utils import close_tolerances
    from tests.utils import (filtered_avg_ms, paired_timing_summary, sparse_work_metrics,
                             benchmark_sample_summary, sparse_reference_metrics, finite_speedup, tensor_accuracy_metrics)

    def selection(value, allowed):
        result = tuple(allowed) if value == "all" else tuple(dict.fromkeys(str(value).split(",")))
        if not result or any(item not in allowed for item in result):
            raise ValueError(f"expected one or more of {allowed}, got {value!r}")
        return result

    def option(*names, default=None):
        # A singular explicit option takes precedence over an unrelated plural
        # parser default (COO SpMM historically has both).
        for name in names:
            flag = "--" + name.replace("_", "-")
            if any(token.split("=", 1)[0] == flag for token in tokens):
                # Aliases can share a destination with their singular option.
                action = parser._option_string_actions[flag]
                return getattr(args, action.dest)
        return next((getattr(args, name) for name in names if getattr(args, name, None) is not None), default)

    matrix = operator.startswith("spmm")
    fmt = operator.rsplit("_", 1)[1]
    try:
        sparse_reference_metrics({}, **reference_options)  # Validate before device work.
        combos = parse_type_combos(args.type_combos, tokens, operator=operator)
        ops = selection(option("ops", "op", default="non") or "non", ("non", "trans", "conj"))
        op_bs = selection(args.op_b, ("non", "trans", "conj")) if matrix else ("non",)
        layouts = selection(option("layout", default="row"), ("row", "col")) if matrix else ("row",)
        indices = selection(option("index_dtypes", "index_dtype", default="int32"), ("int32", "int64"))
        pointers = selection(args.indptr_dtypes, ("int32", "int64")) if args.indptr_dtypes else None
        ns = tuple(int(n) for n in str(getattr(args, "dense_cols", 1)).split(","))
        if any(n < 0 for n in ns) or args.warmup < 0 or args.iters < 1 or args.vendor_timeout <= 0:
            raise ValueError("require N >= 0, warmup >= 0, iters >= 1 and vendor-timeout > 0")
        config = json.loads(args.config) if isinstance(args.config, str) else args.config
        requested = getattr(args, "alg", None) or "auto"
        if config is not None and (requested in ("auto", "compare", "all") or "," in requested):
            raise ValueError("--config requires one explicit algorithm")
        if getattr(args, "csv_tocsr", None):
            raise ValueError("--type-combos tests native COO; --csv-tocsr is a different operation")
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    paths = []
    for item in option("paths", "mtx", "input", default=[]):
        path = Path(item)
        paths.extend(sorted(path.rglob("*.mtx")) if path.is_dir() else [path])
    if not paths and not args.synthetic and not diagnostic_cases:
        parser.error("supply MatrixMarket inputs or --synthetic")
    if not accelerator_available():
        raise RuntimeError("an accelerator is required for type-combination benchmarks")
    module = importlib.import_module("flagsparse.sparse_operations." + operator)
    query = getattr(module, "list_" + operator + "_algorithms")
    get_spec = getattr(module, "get_" + operator + "_algorithm_spec")
    algorithm_specs = {name: get_spec(name) for name in query()}
    exclusions = {name: reason for name, spec in algorithm_specs.items()
                  if (reason := algorithm_exclusion_reason(spec,
                      exclude_raw=getattr(args, "exclude_raw", False),
                      exclude_tle=getattr(args, "exclude_tle", False))) is not None}
    if requested not in ("auto", "all", "compare"):
        conflicts = {name: exclusions[name] for name in requested.split(",") if name in exclusions}
        if conflicts:
            parser.error(f"explicit algorithms conflict with exclusion flags: {conflicts}")
    prepare = getattr(module, "prepare_" + operator + ("_route" if matrix else ""))
    run = getattr(module, "flagsparse_" + operator + "_run")
    backend, device = _backend_name(), accelerator_device()
    cuda_public = getattr(args, "cuda_csr_public", False)
    cuda_rhs_seed = getattr(args, "cuda_csr_rhs_seed", None)
    if cuda_public:
        if operator != "spmv_csr" or backend != "cuda":
            parser.error("--cuda-csr-public requires CUDA CSR SpMV")
        from flagsparse.sparse_operations._spmv_csr_benchmark import measure_route
    hcu_csr = False
    if operator == "spmv_csr" and backend == "rocm":
        from flagsparse.sparse_operations._hcu import is_hcu_runtime
        hcu_csr = is_hcu_runtime()
    batch20 = hcu_csr and getattr(args, "hcu_batch20", False)
    mixed_rows = operator == "spmv_csr" and (
        getattr(args, "standard_input", False) or getattr(args, "hcu_mixed_row_check", False))
    if mixed_rows:
        if not hcu_csr or cuda_public or any(c[0] not in ("float16", "bfloat16") for c in combos):
            parser.error("mixed CSR row checks require the HCU runtime and FP16/BF16 inputs")
        from benchmark.standard import mixed
        manifest = {}
        if args.manifest_dir:
            from benchmark.standard.dataset import entries
            manifest = entries(args.paths[0], args.manifest_dir)
            paths = list(manifest)
        print("HCU mixed Non CSR: quantized A/x, FP32 accumulation, FP64 allclose reference "
              "and extended row bounds outside prepared-run events.")
    metrics_enabled = getattr(args, "perf_metrics", False)
    environment = {}
    if metrics_enabled:
        import platform
        import triton
        environment = dict(torch_version=str(torch.__version__), triton_version=str(triton.__version__),
                           python_version=platform.python_version(), hip_version=getattr(torch.version, "hip", None),
                           cuda_version=getattr(torch.version, "cuda", None), input_seed=2026)
        import subprocess
        try:
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_PROJECT_ROOT,
                                      capture_output=True, text=True, timeout=5)
            state = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=_PROJECT_ROOT,
                                   capture_output=True, text=True, timeout=5)
            environment.update(source_commit=revision.stdout.strip() if revision.returncode == 0 else "unknown",
                               source_dirty=bool(state.stdout.strip()) if state.returncode == 0 else None)
        except (OSError, subprocess.TimeoutExpired) as exc:
            environment.update(source_commit="unknown", source_dirty=None, source_info_reason=str(exc))
        try:
            environment["device_name"] = ACCEL.get_device_name(device)
            properties = ACCEL.get_device_properties(device)
            environment["device_arch"] = str(getattr(properties, "gcnArchName", "") or
                (f"sm_{properties.major}{properties.minor}" if backend == "cuda" else "unknown"))
            environment["subgroup_width"] = getattr(properties, "warp_size", None)
        except (AttributeError, TypeError, RuntimeError) as exc:
            environment.update(device_name=str(device), device_info_reason=str(exc))
    csv_path = option("csv_" + fmt, "csv")
    fields = ["matrix", "dtype", "type_combo", "a_dtype", "rhs_dtype", "compute_dtype", "output_dtype",
              "op", "op_a", "op_b", "layout", "dense_cols", "index_dtype", "indptr_dtype",
              "alg", "alg_requested", "alg_resolved", "backend", "m", "n", "nnz", "status", "reason", "max_error",
              "ms", "gpu_ms", "process_cpu_ms", "process_gpu_ms", "compute_ms", "fused_plan_compute_ms",
              "init_ms", "producer_ms", "consumer_ms", "finish_ms", "scatter_ms", "reduce_ms",
              "vendor_ms", "vendor_backend", "vendor_version", "vendor_alg", "vendor_preprocessed", "vendor_status",
              "vendor_op_a_requested", "vendor_op_b_requested", "vendor_op_a_executed", "vendor_op_b_executed",
              "vendor_operation_mapping", "vendor_reason", "vendor_max_error", "vendor_exit_code", "vendor_error_stage", "vendor_stdout", "vendor_stderr",
              "vendor_output_nonfinite", "source_nonfinite", "source_max_abs", "input_nonfinite", "rhs_nonfinite", "reference_nonfinite", "output_nonfinite", "speedup_vs_vendor", "metadata", "timed", "sample_rule",
              "max_relative_error", "normalized_max_error", "failed_elements", "diagnostic_case",
              "flagsparse_measurement_reused", "vendor_alg_requested", "vendor_preprocess_requested",
              "vendor_prepare_wall_ms", "vendor_workspace_bytes", "vendor_compute_dtype",
              "vendor_max_relative_error", "vendor_normalized_max_error", "vendor_failed_elements", "vendor_reference_nonfinite",
              "vendor_diagnostic_path", "vendor_diagnostics", "vendor_library_name", "vendor_library_path",
              "vendor_library_sha256", "vendor_library_identity_reason", "vendor_algorithm_id",
              "vendor_format", "vendor_a_dtype", "vendor_rhs_dtype", "vendor_output_dtype",
              "vendor_alpha", "vendor_beta", "vendor_capability_source", "vendor_probe_stage", "vendor_status_code",
              "reference", "rtol", "atol", "exclude_raw"]
    if operator == "spmv_csr":
        fields += ["output_reused", "event_time_boundary", "output_allocation_policy", "consumer_fused_ms", "consumer_timing_scope", "task_diagnostic_status", "task_diagnostic_reason",
                   "task_diagnostic_path", "task_diagnostic_runs", "task_queue_order_variants", "timing_samples", "wall_samples"]
        fields += ["medium_consumer_ms", "long_consumer_ms", "row_queue_capacity", "consumer_grid_blocks", "consumer_grid_limit",
                   "consumer_rounds_capacity", "task_acquisition", "cooperative_parts",
                   "row_grid_blocks", "partial_slot_capacity", "medium_queue_capacity", "long_queue_capacity", "medium_grid_blocks", "medium_grid_limit", "medium_rounds_capacity", "long_row_grid_blocks", "long_consumer_grid_blocks", "long_schedule", "ticket_batch", "long_worker_programs", "long_worker_limit", "task_capacity", "ticket_counter_dtype", "ticket_counter_max_bound"]
    if operator == "spmv_csr":
        fields += CSR_EXPERIMENT_FIELDS
        if cuda_public:
            fields += ["host_submit_ms", "vendor_host_submit_ms", "vendor_binding"]
            fields.extend(CUDA_CSR_PUBLIC_FIELDS)
            if metrics_enabled:
                fields += ["legacy_internal_ms", "legacy_internal_boundary", "legacy_internal_output_reused",
                           "legacy_internal_samples_ms", "legacy_internal_status", "legacy_internal_reason",
                           "legacy_internal_max_error"]
            fields.extend("vendor_" + key for key in HCU_CSR_SAMPLE_FIELDS)
        if hcu_csr:
            fields += ["raw_speedup_vs_vendor", "comparison_reason", "vendor_preprocess_status", "vendor_binding"]
            if batch20:
                fields.extend(HCU_BATCH_FIELDS)
                fields.extend("vendor_" + key for key in HCU_BATCH_FIELDS)
            else:
                fields += ["preprocess_ms", "solve_ms", "vendor_preprocess_ms", "vendor_solve_ms"]
            fields.extend(module._csr_config.HCU_VARIANT_FIELDS)
            fields.extend(HCU_CSR_LAUNCH_FIELDS)
            if metrics_enabled:
                fields.extend(("hcu_samples_ms", "vendor_hcu_samples_ms"))
            fields += ["vendor_" + key for key in HCU_CSR_SAMPLE_FIELDS]
    if args.locality_diagnostics:
        fields += CSR_LOCALITY_FIELDS
    if metrics_enabled:
        fields += SPARSE_METRIC_FIELDS
        fields += ["metrics_model", "metrics_time_basis", "useful_flops", "sparse_input_bytes",
                   "rhs_gather_bytes", "output_write_bytes", "logical_bytes", "arithmetic_intensity",
                   "useful_gflops", "logical_gbs", "gnnz_s", "gpu_useful_gflops", "gpu_logical_gbs", "metrics_reason",
                   "sample_count", "sample_kept", "sample_min_ms", "sample_median_ms", "sample_max_ms", "sample_cv",
                   "matrix_fingerprint", "rhs_fingerprint", "input_seed", "device_name", "device_arch", "subgroup_width", "device_info_reason",
                   "torch_version", "triton_version", "python_version", "hip_version", "cuda_version",
                   "source_commit", "source_dirty", "source_info_reason",
                   "prepared_run_ms", "prepared_run_time_basis", "prepared_useful_gflops", "prepared_logical_gbs",
                   "cpu_gpu_overlap_risk", "reference_bandwidth_gbs", "reference_bandwidth_source",
                   "reference_peak_gflops", "reference_peak_source", "logical_bw_ratio", "gpu_logical_bw_ratio",
                   "logical_roofline_gflops", "gpu_logical_roofline_ratio", "csr_structure", "coo_structure", "csc_structure"]
    if mixed_rows:
        fields.extend(mixed.FIELDS)
    fields = list(dict.fromkeys(fields))
    if args.locality_diagnostics and not csv_path:
        parser.error("--locality-diagnostics requires a CSV output path")
    if getattr(args, "task_diagnostics", False) and not csv_path:
        parser.error("--task-diagnostics requires a CSV output path")
    if csv_path:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    stream = open(csv_path, "w", newline="", encoding="utf-8") if csv_path else None
    writer = csv.DictWriter(stream, fields, extrasaction="ignore") if stream else None
    if writer:
        writer.writeheader()
        stream.flush()
    print("Registered type combinations; prepare excluded; full run includes required conversions and reductions.")
    if batch20:
        print("HCU Batch20: ms=solve_batch_ms/20. preprocess_ms is measured separately.")
    elif cuda_public:
        print("Public prepared run, reused output, outer events. host_submit_ms is a separate, overlapping measurement.")
    else:
        print("ms=process_cpu_ms+gpu_ms; paired total median +/-10% mean; phase diagnostics measured separately.")
    print(f"{'Matrix':24} {'A/RHS/Out':23} {'A/B':9} {'Lay/N':9} {'Algorithm':32} {'ms':>9} {'CPU':>8} {'ProcGPU':>8} {'Compute':>8} {'Vendor':>9} {'V/Alg':>8}"
          + (" Wall GPU-GF/s GPU-LGB/s" if metrics_enabled else "") + " Status")
    if metrics_enabled:
        print("Extra columns: Wall=synchronized prepared run; GPU-GF/s and GPU-LGB/s use full GPU event time (NOT DRAM/HBM bandwidth or pure kernel-active time).")
    reported_vendor_reasons = set()
    vendor_log_dir = Path(str(csv_path) + ".vendor_logs") if csv_path else Path("vendor_logs") / operator
    vendor_case = 0
    checkpoint = None
    progress_path = Path(str(csv_path) + ".progress.json") if csv_path else vendor_log_dir / "progress.json"

    def progress(stage, context):
        import os
        import socket
        from datetime import datetime, timezone

        keys = ("matrix", "type_combo", "op_a", "op_b", "layout", "dense_cols",
                "index_dtype", "indptr_dtype", "alg", "status", "vendor_status", "reason")
        _write_benchmark_state(progress_path, dict(
            operator=operator, stage=stage, pid=os.getpid(), hostname=socket.gethostname(),
            updated_at=datetime.now(timezone.utc).isoformat(),
            **{key: context[key] for key in keys if key in context}))

    def emit(row):
        if writer:
            writer.writerow({k: json.dumps(v, default=str, sort_keys=True) if isinstance(v, dict) else v
                             for k, v in row.items()})
            stream.flush()
        if checkpoint is not None:
            _write_benchmark_state(checkpoint, dict(row, checkpoint_state="completed"))
        progress("case_completed", row)
        def number(key):
            value = row.get(key)
            return "N/A" if value is None else f"{value:.4f}"
        combo = "/".join(row[k].replace("float", "f").replace("bf", "bf") for k in ("a_dtype", "rhs_dtype", "output_dtype"))
        vendor_label = (f" V={row.get('vendor_alg_requested', 'default')}/{row.get('vendor_preprocess_requested', 'auto')}"
                        if len(vendor_algs) * len(vendor_preprocessing) > 1 else "")
        print(f"{Path(row['matrix']).name:24} {combo:23} {row['op_a']+'/'+row['op_b']:9} "
              f"{row['layout']+'/'+str(row['dense_cols']):9} {row['alg']:32} "
              + " ".join(f"{number(k):>8}" for k in ("ms", "process_cpu_ms", "process_gpu_ms", "compute_ms", "vendor_ms", "speedup_vs_vendor"))
              + (f" {number('prepared_run_ms')} {number('gpu_useful_gflops')} {number('gpu_logical_gbs')}" if metrics_enabled else "")
              + f" {row['status']}" + vendor_label)
        if row.get("reason"):
            print(row["reason"])
        reason = row.get("vendor_reason")
        if reason and reason not in reported_vendor_reasons:
            print(f"Vendor {row.get('vendor_status', 'SKIP')}: {reason}")
            if row.get("vendor_status") == "ERROR" and row.get("vendor_stderr"):
                print(f"Vendor log: {row['vendor_stderr']}")
                log = Path(row["vendor_stderr"])
                if log.exists():
                    print(log.read_text(encoding="utf-8", errors="replace")[-8000:])
            reported_vendor_reasons.add(reason)

    try:
        sources = paths + ([None] if args.synthetic else [])
        for case in diagnostic_cases:
            sources += [(case, length) for length in (diagnostic_lengths if case == "ones_fanin" else (0,))]
        for source, combo in itertools.product(sources, combos):
            diagnostic = source[0] if isinstance(source, tuple) else None
            source_name = f"diagnostic_{source[0]}_{source[1]}" if diagnostic else str(source or "synthetic")
            context = dict(matrix=source_name, type_combo=":".join(combo))
            progress("source_load", context)
            dtype, rhs_dtype, output_dtype = (getattr(torch, item) for item in combo)
            compute_dtype = torch.float64 if output_dtype == torch.float64 else torch.float32
            # Construct once per matrix/type; quantize before forming the CPU golden.
            if mixed_rows:
                input_info = {}
                try:
                    src, quantized, mixed_rhs, row_ref, mixed_host, mixed_golden = mixed.prepare_input(
                        source, dtype, output_dtype, input_info, entry=manifest.get(source),
                        standard=args.standard_input)
                    a, first, second, shape = src.data, src.indices, src.indptr, src.shape
                except Exception as exc:
                    checkpoint = None
                    status = "SKIP" if isinstance(exc, mixed.OutOfRange) else "ERROR"
                    if status == "ERROR":
                        traceback.print_exc()
                    names = (query(op="non", dtype=dtype, rhs_dtype=rhs_dtype, out_dtype=output_dtype,
                                   backend=backend) if requested in ("all", "compare") else requested.split(","))
                    for name in names:
                        if name not in exclusions:
                            emit(dict(input_info, matrix=source_name, dtype=combo[0], type_combo=":".join(combo),
                                      a_dtype=combo[0], rhs_dtype=combo[1], output_dtype=combo[2],
                                      compute_dtype="float32", op="non", op_a="non", op_b="non",
                                      layout=layouts[0], dense_cols=ns[0], alg=name, backend=backend,
                                      index_dtype="int32", indptr_dtype="int32", status=status, reason=str(exc),
                                      vendor_status="SKIP", vendor_reason="input unavailable"))
                    if args.fail_fast and status == "ERROR":
                        raise
                    continue
            elif source is None or diagnostic:
                import scipy.sparse as sparse
                if diagnostic == "ones_fanin":
                    length = source[1]
                    host = sparse.coo_matrix(([1.] * length, ([0] * length, list(range(length)))), shape=(1, length)).asformat(fmt)
                else:
                    host = sparse.coo_matrix(([1., .00390625, -.125, .5], ([0, 0, 0, 2], [0, 0, 1, 2])), shape=(3, 4)).asformat(fmt)
                a = torch.tensor(host.data, dtype=dtype)
                first = torch.tensor(host.row if fmt == "coo" else host.indices, dtype=torch.int64)
                second = torch.tensor(host.col if fmt == "coo" else host.indptr, dtype=torch.int64)
                shape = host.shape
            else:
                a, first, second, shape = getattr(mtx_fast, "load_" + fmt)(source, dtype=torch.float64, device="cpu")
            progress("input_conversion_and_fingerprint", context)
            source_nonfinite = int((~torch.isfinite(a)).sum())
            source_max_abs = float(a.abs().max()) if a.numel() else 0.0
            a = quantized if mixed_rows else a.to(dtype)
            matrix_fingerprint = None
            if metrics_enabled:
                import hashlib
                digest = hashlib.sha256(f"{fmt}:{tuple(shape)}:{combo[0]}".encode())
                for tensor in (a, first.long(), second.long()):
                    digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
                matrix_fingerprint = digest.hexdigest()
            import scipy.sparse as sparse
            if mixed_rows:
                host = mixed_host
            else:
                values = a.double().numpy()
                host = (sparse.coo_matrix((values, (first.numpy(), second.numpy())), shape=shape)
                        if fmt == "coo" else getattr(sparse, fmt + "_matrix")((values, first.numpy(), second.numpy()), shape=shape))
            for op, op_b, layout, ncols in itertools.product(ops, op_bs, layouts, ns):
                structure_cache = {}
                execution_ptr = ((host if op == "non" else host.T).tocsr().indptr
                                 if metrics_enabled and operator == "spmv_csr" else None)
                # Original storage order matters for COO. These CPU models are
                # outside prepare/run, never consumed by the device algorithm.
                coo_structure = (coo_run_structure((first if op == "non" else second).numpy())
                                 if metrics_enabled and fmt == "coo" else None)
                csc_structure = (csc_column_structure(second.numpy(), first.numpy(), shape[0], op=op)
                                 if metrics_enabled and fmt == "csc" else None)
                context.update(op_a=op, op_b=op_b, layout=layout, dense_cols=ncols)
                progress("reference_and_rhs", context)
                inner = shape[1] if op == "non" else shape[0]
                if mixed_rows:
                    effective = mixed_rhs
                elif cuda_public and cuda_rhs_seed is not None:
                    generator = torch.Generator(device="cpu").manual_seed(cuda_rhs_seed)
                    effective = torch.randn(inner, generator=generator, dtype=torch.float64).to(rhs_dtype)
                else:
                    generator = torch.Generator().manual_seed(2026)
                    effective = torch.randn((inner, ncols) if matrix else (inner,), generator=generator).to(rhs_dtype)
                if diagnostic == "ones_fanin":
                    effective = torch.ones((inner, ncols), dtype=rhs_dtype)
                elif diagnostic == "rectangular":
                    effective = ((torch.arange(inner * ncols).reshape(inner, ncols) % 17 - 8) / 8).to(rhs_dtype)
                rhs_fingerprint = None
                if metrics_enabled or cuda_public:
                    import hashlib
                    rhs_fingerprint = hashlib.sha256(effective.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                golden = mixed_golden if mixed_rows else (host if op == "non" else host.T) @ effective.double().numpy()
                rhs = (effective.T if matrix and op_b != "non" else effective).to(device)
                if matrix:
                    rhs = rhs.contiguous() if layout == "row" else rhs.T.contiguous().T
                supported = query(op=op, dtype=dtype, rhs_dtype=rhs_dtype, out_dtype=output_dtype,
                                  backend=backend, **({"layout": layout} if matrix else {}))
                excluded_tle = dict(exclusions)
                for name, spec in algorithm_specs.items():
                    if spec.get("unavailable_reason"):
                        excluded_tle.setdefault(name, spec["unavailable_reason"])
                supported = tuple(name for name in supported if name not in excluded_tle)
                selected = list(supported) if requested in ("all", "compare") else requested.split(",")
                if requested in ("all", "compare"):
                    print(f"[compare] {combo} {op}/{op_b} {layout}: {', '.join(selected) or '(none)'}")
                    for name in query():
                        if name not in supported:
                            print(f"  excluded {name}: {excluded_tle.get(name, 'unsupported type/op/layout/backend combination')}")
                elif requested != "auto" and any(name not in supported for name in selected):
                    raise ValueError(f"{requested} does not support {combo}, {op}, {layout}, {backend}; {excluded_tle}")
                for index, ptr in ((i, p) for i in indices for p in (pointers or (i,))):
                    context.update(index_dtype=index, indptr_dtype=ptr)
                    progress("input_transfer", context)
                    arrays = (a.to(device), first.to(device=device, dtype=getattr(torch, index)),
                              second.to(device=device, dtype=getattr(torch, ptr)))
                    vendor_results = {}
                    vendor_case += 1
                    for alg in selected:
                        checkpoint = None
                        emitted = False
                        row = dict(matrix=source_name, dtype=combo[0], type_combo=":".join(combo), a_dtype=combo[0],
                                   rhs_dtype=combo[1], compute_dtype=str(compute_dtype).removeprefix("torch."), output_dtype=combo[2], op=op,
                                   op_a=op, op_b=op_b, layout=layout, dense_cols=ncols, index_dtype=index,
                                   indptr_dtype=ptr, alg=alg, alg_requested=alg, backend=backend, m=shape[0], n=shape[1], nnz=a.numel(),
                                   timed="prepared_run", sample_rule="paired total median +/-10% mean", status="ERROR",
                                   source_nonfinite=source_nonfinite, source_max_abs=source_max_abs,
                                   diagnostic_case=diagnostic, flagsparse_measurement_reused=False,
                                   reference="cpu_fp64_quantized_inputs", rtol=close_tolerances(output_dtype)[0],
                                   atol=close_tolerances(output_dtype)[1],
                                   exclude_raw=bool(getattr(args, "exclude_raw", False)))
                        if metrics_enabled:
                            row.update(environment, matrix_fingerprint=matrix_fingerprint, rhs_fingerprint=rhs_fingerprint)
                            if coo_structure is not None:
                                row["coo_structure"] = coo_structure
                            if csc_structure is not None:
                                row["csc_structure"] = csc_structure
                        if mixed_rows:
                            row.update(input_info, reference="cpu_fp64_quantized_inputs+long_double_rows")
                        if cuda_public:
                            row.update(input_seed=cuda_rhs_seed if cuda_rhs_seed is not None else 2026,
                                       rhs_source_dtype="float64" if cuda_rhs_seed is not None else str(torch.get_default_dtype()).removeprefix("torch."),
                                       rhs_fingerprint=rhs_fingerprint)
                        try:
                            if operator == "spmv_csr" and alg != "auto":
                                spec = module.get_spmv_csr_algorithm_spec(alg)
                                if index not in spec["index_dtypes"]:
                                    if requested in ("all", "compare"):
                                        row.update(status="SKIP", reason=f"{alg} requires column indices in {spec['index_dtypes']}")
                                        emit(row)
                                        continue
                                    raise ValueError(f"{alg} does not support column indices {index}")
                            progress("prepare", row)
                            if batch20:
                                prepared, result, meta = hcu_batch20_route(
                                    prepare, run, arrays, shape, rhs, output_dtype, alg, config)
                            elif hcu_csr:
                                prepared, row["preprocess_ms"] = hcu_csr_prepare(
                                    prepare, arrays, shape, op, alg, config, torch.cuda.current_stream(rhs.device))
                            else:
                                prepared = prepare(*arrays, shape, op=op, alg=alg, config=config)
                            if execution_ptr is not None:
                                structure_key = json.dumps(prepared.config, sort_keys=True)
                                if structure_key not in structure_cache:
                                    structure_cache[structure_key] = csr_tile_structure(execution_ptr, config=prepared.config)
                                row["csr_structure"] = structure_cache[structure_key]
                            kwargs = dict(out_dtype=output_dtype, return_time=True, return_meta=True)
                            if matrix:
                                kwargs["op_b"] = op_b
                                if fmt in ("csr", "coo"):
                                    kwargs["dense_layout"] = layout
                            # Compile and validate once even when --warmup=0.
                            progress("first_run_compile_and_execute", row)
                            public_out = None
                            if cuda_public:
                                progress("public_warmup_and_event_samples", row)
                                gpu = []
                                result, meta = measure_route(
                                    prepared, rhs, args.warmup, args.iters, samples_out=gpu,
                                    out_dtype=output_dtype, cuda_public=True)
                                public_out = result
                                cpu = [meta["process_cpu_ms"]] * len(gpu)
                                row.update(gpu_ms=meta["gpu_ms"], process_cpu_ms=meta["process_cpu_ms"],
                                           sample_rule="median +/-10% filtered mean", compute_dtype=meta["compute_dtype"],
                                           host_submit_ms=meta["host_submit_ms"],
                                           host_submit_samples_ms=meta.pop("host_submit_samples_ms", []))
                                row.update({key: meta.get(key) for key in CUDA_CSR_LAUNCH_FIELDS})
                            elif batch20:
                                public_out = result
                                row.update({k: meta[k] for k in HCU_BATCH_FIELDS})
                            elif hcu_csr:
                                size = prepared.n_cols if prepared.transpose else prepared.n_rows
                                public_out = torch.empty(size, dtype=output_dtype, device=rhs.device)
                                kwargs["out"] = public_out
                                progress("public_warmup_and_event_samples", row)
                                result, meta, gpu = _hcu_csr_public_samples(
                                    run, prepared, rhs, public_out, args.warmup, args.iters)
                                row["solve_ms"] = meta["gpu_ms"]
                                if metrics_enabled:
                                    row["hcu_samples_ms"] = json.dumps(gpu, separators=(",", ":"))
                                cpu = [0.0] * len(gpu)
                            else:
                                run(prepared, rhs, **kwargs)
                                progress("warmup", row)
                                for _ in range(args.warmup):
                                    run(prepared, rhs, **kwargs)
                                progress("event_samples", row)
                                gpu, cpu = [], []
                                for _ in range(args.iters):
                                    result, elapsed, meta = run(prepared, rhs, **kwargs)
                                    gpu.append(float(meta.get("gpu_ms", elapsed)))
                                    cpu.append(float(meta.get("process_cpu_ms", 0.0)))
                                row.update(paired_timing_summary(cpu, gpu))
                            if output_dtype == torch.float64:
                                actual_compute = str(meta.get("compute_dtype")).removeprefix("torch.")
                                if result.dtype != output_dtype or actual_compute != "float64":
                                    raise RuntimeError("float32:float32:float64 requires FP64 compute and output; "
                                                       f"got compute={actual_compute}, output={result.dtype}")
                            if hcu_csr:
                                row.update(gpu_ms=meta["gpu_ms"], process_cpu_ms=0.0,
                                           sample_rule=meta["sample_rule"] if batch20 else "median +/-10% filtered mean",
                                           compute_dtype=meta["compute_dtype"])
                                row.update({k: meta.get(k) for k in module._csr_config.HCU_VARIANT_FIELDS})
                                row.update(hcu_csr_launch_counts(prepared))
                            if cuda_public:
                                # The separate diagnostic CPU value is not a CPU sample per event.
                                row["timing_samples"] = dict(gpu_ms=gpu)
                            elif getattr(args, "task_diagnostics", False):
                                row["timing_samples"] = dict(cpu_ms=cpu, gpu_ms=gpu)
                            row["ms"] = row["gpu_ms"] + row["process_cpu_ms"]
                            if metrics_enabled:
                                row.update(sparse_work_metrics(operator=operator, shape=tuple(map(int, shape)), nnz=a.numel(),
                                    dense_cols=ncols, a_dtype=combo[0], rhs_dtype=combo[1], output_dtype=combo[2],
                                    index_dtype=index, indptr_dtype=ptr, op=op, ms=row["ms"], gpu_ms=row["gpu_ms"]))
                                sample_summary = benchmark_sample_summary([c + g for c, g in zip(cpu, gpu)])
                                if public_out is None:
                                    sample_summary.pop("sample_kept", None)  # retain the paired median fallback count
                                row.update(sample_summary)
                                row.update(sparse_reference_metrics(row, **reference_options))
                                # CPU processing inside the outer event can already be included
                                # in its elapsed interval. Keep historical ms, label the risk.
                                row["cpu_gpu_overlap_risk"] = any(value > 0 for value in cpu)
                                import time
                                progress("wall_samples", row)
                                wall_samples = []
                                if public_out is not None:
                                    wall_kwargs = dict(out=torch.empty_like(public_out))
                                else:
                                    wall_kwargs = dict(out_dtype=output_dtype)
                                if matrix:
                                    wall_kwargs["op_b"] = op_b
                                    if fmt in ("csr", "coo"):
                                        wall_kwargs["dense_layout"] = layout
                                # Separate sampling: no internal timing/meta/phase events.
                                for _ in range(args.iters):
                                    ACCEL.synchronize()
                                    started = time.perf_counter()
                                    wall_result = run(prepared, rhs, **wall_kwargs)
                                    ACCEL.synchronize()
                                    wall_samples.append((time.perf_counter() - started) * 1000.0)
                                    del wall_result
                                row["prepared_run_ms"] = filtered_avg_ms(wall_samples)
                                if cuda_public or getattr(args, "task_diagnostics", False):
                                    row["wall_samples"] = wall_samples
                                row["prepared_run_time_basis"] = "synchronized_wall_run_without_internal_timing"
                                wall_ms = row["prepared_run_ms"]
                                row["prepared_useful_gflops"] = row["useful_flops"] / (wall_ms * 1e6) if wall_ms > 0 else None
                                row["prepared_logical_gbs"] = row["logical_bytes"] / (wall_ms * 1e6) if wall_ms > 0 else None
                            progress("accuracy", row)
                            if mixed_rows:
                                if str(row["compute_dtype"]).removeprefix("torch.") != "float32":
                                    raise ValueError("HCU mixed row bounds require FP32 accumulation")
                                row.update(mixed.check_output(row_ref, result, golden, output_dtype,
                                                              *close_tolerances(output_dtype)))
                                row["status"] = ("PASS" if row["allclose_status"] == row["row_bound_status"] == "PASS"
                                                 else "FAIL")
                            else:
                                accuracy = tensor_accuracy_metrics(result, torch.as_tensor(golden).to(output_dtype),
                                                                   *close_tolerances(output_dtype))
                                row.update({key: value for key, value in accuracy.items() if key != "passed"})
                                row["status"] = "PASS" if accuracy["passed"] else "FAIL"
                            if row["status"] == "FAIL":
                                row["reason"] = "correctness check failed"
                            row.update(input_nonfinite=int((~torch.isfinite(a)).sum()),
                                       rhs_nonfinite=int((~torch.isfinite(effective)).sum()),
                                       reference_nonfinite=int((~torch.isfinite(torch.as_tensor(golden).to(output_dtype))).sum()),
                                       output_nonfinite=int((~torch.isfinite(result)).sum()))
                            if any(row[key] for key in ("input_nonfinite", "rhs_nonfinite", "reference_nonfinite", "output_nonfinite")):
                                row.update(status="FAIL", reason="non-finite input/reference/output; see finite-count columns")
                            if cuda_public and metrics_enabled and row.get("cuda_launch_mode") == "jit":
                                row.update(_cuda_csr_internal_control(
                                    run, prepared, rhs, output_dtype, torch.as_tensor(golden).to(output_dtype),
                                    close_tolerances(output_dtype), args.warmup, args.iters))
                            if args.timing:
                                progress("phase_diagnostics", row)
                                if cuda_public:
                                    kwargs["out"] = torch.empty_like(public_out)
                                _, _, diagnostics = run(prepared, rhs, timing=True, **kwargs)
                                row.update({key: diagnostics.get(key) for key in ("process_gpu_ms", "compute_ms", "fused_plan_compute_ms", "init_ms", "producer_ms", "consumer_ms", "finish_ms", "scatter_ms", "reduce_ms")})
                                if operator == "spmv_csr":
                                    row.update({key: diagnostics.get(key) for key in ("medium_consumer_ms", "long_consumer_ms", "consumer_fused_ms")})
                            row["metadata"] = meta
                            if operator == "spmv_csr":
                                row["consumer_timing_scope"] = meta.get("consumer_timing_scope")
                                if public_out is not None:
                                    row.update(output_reused=True, event_time_boundary=(
                                               meta["event_time_boundary"] if batch20 else "outer_event_public_prepared_run"),
                                               output_allocation_policy="out_allocated_before_sampling")
                                else:
                                    row.update(output_reused=False, event_time_boundary="internal_event_after_public_validation",
                                               output_allocation_policy="allocated_inside_each_run")
                                if getattr(args, "task_diagnostics", False):
                                    progress("task_diagnostics_outside_sampling", row)
                                    row.update(write_csr_task_diagnostics(csv_path, row, prepared, rhs, result, args.task_diagnostic_repeats))
                            if operator == "spmv_csr":
                                row.update({key: meta.get(key) for key in
                                            ("row_queue_capacity", "consumer_grid_blocks", "consumer_grid_limit",
                                             "consumer_rounds_capacity", "task_acquisition", "cooperative_parts",
                                             "row_grid_blocks", "partial_slot_capacity", "medium_queue_capacity", "long_queue_capacity", "medium_grid_blocks", "medium_grid_limit", "medium_rounds_capacity", "long_row_grid_blocks", "long_consumer_grid_blocks", "long_schedule", "ticket_batch", "long_worker_programs", "long_worker_limit", "task_capacity", "ticket_counter_dtype", "ticket_counter_max_bound")})
                            if operator == "spmv_csr":
                                row.update({key: meta.get(key) for key in CSR_EXPERIMENT_FIELDS})
                            if args.locality_diagnostics:
                                progress("locality_diagnostics_outside_sampling", row)
                                if operator == "spmv_csr":
                                    row.update(write_csr_locality_diagnostics(csv_path, row, arrays, rhs, shape, op, prepared.config, structure_cache))
                                else:
                                    row.update(write_sparse_locality_diagnostics(operator, csv_path, row, arrays, rhs, shape, op,
                                                meta.get("config", config), structure_cache))
                            row["alg_resolved"] = meta.get("alg_resolved", meta.get("alg", alg))
                            row["vendor_status"] = "SKIP"
                            row["vendor_reason"] = "disabled"
                            if not (getattr(args, "no_vendor", False) or getattr(args, "no_cusparse", False)):
                                vendor_log_dir.mkdir(parents=True, exist_ok=True)
                                native_row = dict(row)
                                output_stride = tuple(result.stride())
                                for variant_index, (vendor_alg, preprocess) in enumerate(itertools.product(vendor_algs, vendor_preprocessing)):
                                    row = dict(native_row, vendor_alg_requested=vendor_alg,
                                               vendor_preprocess_requested="auto" if preprocess is None else "on" if preprocess else "off",
                                               flagsparse_measurement_reused=variant_index > 0)
                                    checkpoint = vendor_log_dir / f"case_{vendor_case:06d}_{alg}_variant_{variant_index}.flagsparse.json"
                                    _write_benchmark_state(checkpoint, dict(row, checkpoint_state="before_vendor",
                                        vendor_status="PENDING", vendor_reason="baseline resolution not completed"))
                                    # Cache only results for this exact input condition, never device plans.
                                    vendor_key = (source_name, combo, tuple(shape), op, op_b, tuple(rhs.stride()),
                                                  output_stride, index, ptr, backend, vendor_alg, preprocess,
                                                  public_out is not None)
                                    vendor_result = vendor_results.get(vendor_key)
                                    if vendor_result is None:
                                        row.update(vendor_status="PENDING", vendor_reason="baseline resolution not completed")
                                        progress("vendor_payload", row)
                                        rtol, atol = close_tolerances(output_dtype)
                                        payload = dict(fmt=fmt, arrays=tuple(t.detach().cpu() for t in arrays),
                                                       shape=shape, rhs=rhs.detach().cpu(),
                                                       output_shape=tuple(result.shape), output_stride=output_stride, output_dtype=output_dtype,
                                                       compute_dtype=compute_dtype,
                                                       op_a=op, op_b=op_b, backend=backend, matrix=matrix,
                                                       golden=torch.as_tensor(golden), rtol=rtol, atol=atol,
                                                       warmup=args.warmup, iters=args.iters,
                                                       device_index=rhs.device.index or 0, vendor_alg=vendor_alg,
                                                       vendor_preprocess=preprocess, diagnostic=bool(diagnostic),
                                                       narrow_tolerances=close_tolerances(dtype))
                                        if cuda_public:
                                            payload["cuda_csr_public"] = True
                                        elif hcu_csr:
                                            payload["hcu_csr_event"] = True
                                            if batch20:
                                                payload["hcu_batch20"] = True
                                            payload["hcu_record_samples"] = metrics_enabled
                                            if mixed_rows:
                                                payload["hcu_standard"] = True
                                        progress("vendor_worker", row)
                                        vendor_result = vendor.benchmark_isolated(
                                            payload, log_prefix=vendor_log_dir / f"case_{vendor_case:06d}_variant_{len(vendor_results)}",
                                            timeout=args.vendor_timeout)
                                        if mixed_rows and vendor_result.get("vendor_status") in ("PASS", "FAIL"):
                                            checks = mixed.check_output(row_ref, vendor_result.pop("_hcu_output"),
                                                                        golden, output_dtype, rtol, atol)
                                            vendor_result.update({"vendor_" + k: v for k, v in checks.items()})
                                            if checks["allclose_status"] != "PASS" or checks["row_bound_status"] != "PASS":
                                                vendor_result.update(vendor_status="FAIL", vendor_reason="mixed accuracy failed")
                                        vendor_results[vendor_key] = vendor_result
                                    row.update({key: value for key, value in vendor_result.items() if key.startswith("vendor_")})
                                    if cuda_public:
                                        row["vendor_binding"] = "isolated_c_api"
                                        row.update(cuda_csr_comparison(row))
                                    elif hcu_csr:
                                        row.update(hcu_csr_comparison(row))
                                    else:
                                        row["speedup_vs_vendor"] = finite_speedup(row.get("vendor_ms"), row.get("ms"))
                                    _write_benchmark_state(checkpoint, dict(row, checkpoint_state="vendor_completed"))
                                    emit(row)
                                    emitted = True
                                    if row["vendor_status"] == "ERROR" and args.fail_fast:
                                        raise SystemExit("vendor execution failed (--fail-fast)")
                        except BackendCapabilityUnavailable as exc:
                            emitted = False
                            row.update(status="SKIP", reason=str(exc))
                        except Exception as exc:
                            emitted = False
                            row.update(status="ERROR", reason=f"{operator}/{alg}/{combo}/{op}/{op_b}: {exc}")
                            if row.get("vendor_status") == "PENDING":
                                row.update(vendor_status="ERROR", vendor_reason=str(exc))
                            traceback.print_exc()
                            if args.fail_fast:
                                emit(row)
                                raise
                        if not emitted:
                            emit(row)
                        if getattr(args, "profile", None) and row["status"] in ("PASS", "FAIL") and row.get("ms", 0) > 0:
                            progress("profiler_outside_sampling", row)
                            profile_kwargs = {} if public_out is not None else dict(out_dtype=output_dtype)
                            if matrix:
                                profile_kwargs["op_b"] = op_b
                                if fmt in ("csr", "coo"):
                                    profile_kwargs["dense_layout"] = layout
                            profile_benchmark_case(operator, args, row, arrays, rhs, shape,
                                                   config, run_kwargs=profile_kwargs, out=public_out)
                            progress("profile_completed", row)
        progress("benchmark_completed", {})
    finally:
        if stream:
            stream.close()
    return True


def add_profiler_arguments(parser):
    """Optional diagnostics; never part of the benchmark's timed samples."""
    parser.add_argument("--profile", choices=("nsys", "ncu", "both", "hipprof"), default=None,
                        help="hipprof runs separate HCU trace and PMC replays after formal sampling")
    parser.add_argument("--profile-iters", type=int, default=3)
    parser.add_argument("--hcu-dispatch", action="store_true",
                        help="separate HCU SpMV dispatch and graph study after formal timing")
    parser.add_argument("--hipprof-pmc", choices=("full", "all", "probe", "off"), default="full",
                        help="probe checks DTK export modes on FP64 only, off retains the trace")
    parser.add_argument("--profile-sync", choices=("batched", "per_run"), default="batched",
                        help="independent capture only: synchronize after the batch or after every run")
    parser.add_argument("--profile-artifacts", action="store_true",
                        help="save exposed resources/IR and opt-in stream work counters from separate diagnostic launches")
    parser.add_argument("--profile-timeout", type=float, default=300.0,
                        help="timeout in seconds per profiler process; formal results are retained")


def _profile_csv_path(args, operator):
    return getattr(args, "csv_" + operator.rsplit("_", 1)[1], None) or getattr(args, "csv", None)


def validate_profiler_arguments(operator, args, parser):
    import math

    if getattr(args, "hcu_dispatch", False) and (operator != "spmv_csr" or args.profile != "hipprof"):
        parser.error("--hcu-dispatch requires SpMV CSR and --profile hipprof")
    if getattr(args, "hipprof_pmc", "full") != "full" and args.profile != "hipprof":
        parser.error("--hipprof-pmc requires --profile hipprof")
    if not getattr(args, "profile", None):
        return
    if args.profile == "hipprof" and operator not in ("spmv_csr", "spmm_csr"):
        parser.error("hipprof replay currently supports CSR SpMV and SpMM")
    supported = ("spmv_csr", "spmv_coo", "spmv_csc", "spmm_csr", "spmm_coo", "spmm_csc")
    if operator not in supported or (operator not in ("spmv_csr", "spmv_coo", "spmm_csr") and not getattr(args, "type_combos", None)):
        parser.error("--profile requires --type-combos, except regular SpMV CSR/COO and SpMM CSR")
    alg = (getattr(args, "alg", None) or "").strip().lower()
    if not alg or alg in ("auto", "all", "compare") or "," in alg:
        parser.error("--profile requires one explicit algorithm, not auto/all/compare")
    if (operator == "spmv_coo" and not getattr(args, "type_combos", None)
            and alg in ("coo_rowrun", "coo_atomic")):
        parser.error("regular COO profiling requires a registered native algorithm; legacy direct bindings have a different lifecycle")
    if not _profile_csv_path(args, operator):
        parser.error("--profile requires a CSV output path")
    if not 1 <= args.profile_iters <= 10 or not math.isfinite(args.profile_timeout) or args.profile_timeout <= 0:
        parser.error("--profile-iters must be 1..10 and --profile-timeout finite and positive")
    if (getattr(args, "vendor_diagnostic", None)
            or "," in str(getattr(args, "vendor_alg", "default"))
            or "," in str(getattr(args, "vendor_preprocess", ""))):
        parser.error("--profile cannot be combined with vendor diagnostic/algorithm scanning")


def _profiler_command(tool, executable, payload_path, output_prefix, sections=()):
    if tool.startswith("hipprof_"):
        # DTK 25.04 joins the application argv and runs it through /bin/sh.
        # Keep Python source out of the command line. _profile_process
        # already supplies the project and interpreter paths in PYTHONPATH.
        import shlex
        worker = [shlex.quote(sys.executable), "-m", "tests.benchmark_utils",
                  "--_profile-worker", shlex.quote(str(payload_path))]
        options = {
            "hipprof_trace": ["--hip-trace", "--output-type", "0"],
            "hipprof_pmc": ["--pmc", "--pmc-type", "3"],
            "hipprof_pmc_default": ["--pmc"],
            "hipprof_pmc_read": ["--pmc-read", "--pmc-type", "3"],
            "hipprof_pmc_write": ["--pmc-write", "--pmc-type", "3"],
        }[tool]
        if tool == "hipprof_pmc_default":
            return [str(executable), *options, *worker]
        return [str(executable), *options, "-d", str(output_prefix),
                "-o", str(output_prefix / "result.csv"), *worker]
    bootstrap, _ = _profile_python_launch_state()
    worker = [sys.executable, "-S", "-c", bootstrap, "tests.benchmark_utils", "--_profile-worker", str(payload_path)]
    if tool == "nsys":
        return [str(executable), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--force-overwrite=true",
                "--output", str(output_prefix), *worker]
    if tool == "ncu":
        command = [str(executable), "--target-processes", "all", "--replay-mode", "application",
                   "--app-replay-mode", "strict", "--profile-from-start", "off",
                   "--clock-control", "none", "--cache-control", "all", "--force-overwrite",
                   "--export", str(output_prefix)]
        for section in sections:
            command += ["--section", section]
        return command + worker
    raise ValueError(f"unknown profiler {tool!r}")


def _profiler_result_status(returncode, log_text, *, timed_out=False, report_exists=True):
    if timed_out:
        return "PROFILE_TIMEOUT", "profiler process exceeded its time limit"
    if "ERR_NVGPUCTRPERM" in log_text or "does not have permission to access NVIDIA GPU Performance Counters" in log_text:
        return "PROFILE_UNAVAILABLE", "GPU performance counter permission denied; see profiler log"
    if returncode != 0:
        return "PROFILE_ERROR", f"profiler/worker exited with code {returncode}; see profiler log"
    if "no kernels were profiled" in log_text.lower():
        return "PROFILE_SKIPPED", "no kernels were captured; no hardware measurements are available"
    if not report_exists:
        return "PROFILE_ERROR", "profiler exited without producing a report (possibly no captured kernels)"
    return "PROFILE_OK", ""


def _profiler_summary_status(statuses):
    """Preserve capture failures while distinguishing usable partial results."""
    statuses = set(statuses)
    for failure in ("PROFILE_ERROR", "PROFILE_TIMEOUT"):
        if failure in statuses:
            return failure
    if statuses == {"PROFILE_OK"}:
        return "PROFILE_OK"
    if "PROFILE_OK" in statuses and statuses <= {"PROFILE_OK", "PROFILE_UNAVAILABLE", "PROFILE_SKIPPED"}:
        return "PROFILE_PARTIAL"
    for incomplete in ("PROFILE_UNAVAILABLE", "PROFILE_SKIPPED"):
        if incomplete in statuses:
            return incomplete
    return "PROFILE_ERROR" if statuses else "PROFILE_UNAVAILABLE"


def _nsys_diagnostic_messages(database_path):
    """Read existing exported warnings; never create or regenerate a database."""
    import sqlite3
    from contextlib import closing

    path = Path(database_path)
    result = dict(diagnostic_database=str(path), diagnostics_status="MISSING",
                  diagnostics_reason="exported Nsight Systems SQLite database is unavailable",
                  warnings=[], diagnostic_records=[])
    if not path.is_file():
        return result
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
            columns = {item[1] for item in database.execute("PRAGMA table_info(DIAGNOSTIC_EVENT)")}
            if not {"severity", "text"} <= columns:
                result.update(diagnostics_status="UNAVAILABLE",
                              diagnostics_reason="DIAGNOSTIC_EVENT severity/text fields are unavailable")
                return result
            records = [dict(severity=severity, text=message) for severity, message in database.execute(
                "SELECT DISTINCT severity, text FROM DIAGNOSTIC_EVENT WHERE severity >= 2 ORDER BY severity DESC, text")]
        messages = list(dict.fromkeys(item["text"] for item in records))
        result.update(diagnostics_status="WARNINGS" if records else "CLEAR", diagnostics_reason="",
                      warnings=messages, diagnostic_records=records)
    except (OSError, sqlite3.Error) as exc:
        result.update(diagnostics_status="ERROR", diagnostics_reason=f"cannot read Nsight Systems diagnostics: {exc}")
    return result


def _profile_python_launch_state():
    """Keep the working container/venv prefix, including pre-site stdlib imports."""
    import encodings
    import os

    paths = list(dict.fromkeys([str(_PROJECT_ROOT), str(Path(encodings.__file__).parent.parent),
                              *(os.path.abspath(path) for path in sys.path if isinstance(path, str))]))
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    bootstrap = (f"import sys; sys.path[:] = {paths!r}; "
                 f"sys.prefix = {sys.prefix!r}; sys.exec_prefix = {sys.exec_prefix!r}; "
                 f"sys.base_prefix = {sys.base_prefix!r}; sys.base_exec_prefix = {sys.base_exec_prefix!r}; "
                 "sys.argv = sys.argv[1:]; import runpy; runpy.run_module(sys.argv[0], run_name='__main__')")
    return bootstrap, environment


def _profile_process(command, log_path, timeout, *, cwd=None):
    """Own one process group and propagate cancellation; never kill by process name."""
    import os
    import signal
    import subprocess
    import threading

    _, environment = _profile_python_launch_state()
    with Path(log_path).open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd or _PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=os.name == "posix", env=environment)
        handlers = {}

        def stop():
            if process.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                except ProcessLookupError:
                    pass
            process.wait()

        def cancelled(signum, frame):
            stop()
            previous = handlers[signum]
            if callable(previous):
                previous(signum, frame)
            elif previous != signal.SIG_IGN:
                raise SystemExit(128 + signum)

        try:
            if os.name == "posix" and threading.current_thread() is threading.main_thread():
                for signum in (signal.SIGTERM, signal.SIGINT):
                    handlers[signum] = signal.getsignal(signum)
                    signal.signal(signum, cancelled)
            try:
                return process.wait(timeout=timeout), False
            except subprocess.TimeoutExpired:
                stop()
                return process.returncode, True
        except BaseException:
            stop()
            raise
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def _profile_tensor_spec(tensor):
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()), storage_offset=tensor.storage_offset(),
                dtype=str(tensor.dtype), conjugated=tensor.is_conj(), negative=tensor.is_neg())


def _profile_snapshot(tensor):
    """Logical values plus original view geometry; no GPU work in captured replay."""
    import hashlib

    if tensor.is_conj() or tensor.is_neg():
        raise ValueError("profiler replay currently requires resolved input views; formal benchmark is unchanged")
    data = tensor.detach().cpu().contiguous()
    return dict(data=data, spec=_profile_tensor_spec(tensor),
                sha256=hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest())


def _profile_restore(snapshot, device):
    spec = snapshot["spec"]
    size, stride, offset = spec["shape"], spec["stride"], spec["storage_offset"]
    if any(step < 0 for step in stride) or offset < 0:
        raise ValueError("profiler replay requires nonnegative strides/storage offset")
    storage_size = offset + (sum((n - 1) * step for n, step in zip(size, stride)) if all(size) else 0) + 1
    base = torch.empty(storage_size, dtype=getattr(torch, spec["dtype"].removeprefix("torch.")), device=device)
    view = base.as_strided(size, stride, offset)
    if "data" in snapshot:
        view.copy_(snapshot["data"])
    return view


def _profile_environment(device):
    import importlib.metadata
    import os
    import platform
    import socket
    import subprocess
    import triton

    result = dict(hostname=socket.gethostname(), python_version=platform.python_version(),
                  python_executable=sys.executable, torch_version=str(torch.__version__),
                  triton_version=str(triton.__version__), cuda_version=torch.version.cuda,
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), logical_device_index=device.index)
    try:
        result["flagtree_version"] = importlib.metadata.version("flagtree")
    except importlib.metadata.PackageNotFoundError:
        result["flagtree_version"] = None
    properties = torch.cuda.get_device_properties(device)
    result.update(device_name=properties.name, gpu_uuid=str(getattr(properties, "uuid", "")) or None)
    if result["gpu_uuid"] is None:
        result["gpu_uuid_reason"] = "torch CUDA device properties do not expose a UUID"
    if getattr(torch.version, "hip", None):
        result.update(hip_version=torch.version.hip, hip_visible_devices=os.environ.get("HIP_VISIBLE_DEVICES"),
                      device_arch=getattr(properties, "gcnArchName", None), subgroup_width=getattr(properties, "warp_size", None))
    else:
        _profile_cuda_driver(result)
    for field, command in (("source_commit", ["git", "rev-parse", "HEAD"]),
                           ("source_dirty", ["git", "status", "--porcelain", "--untracked-files=no"])):
        try:
            found = subprocess.run(command, cwd=_PROJECT_ROOT, capture_output=True, text=True, timeout=5)
            result[field] = ((bool(found.stdout.strip()) if field == "source_dirty" else found.stdout.strip())
                             if found.returncode == 0 else None)
        except (OSError, subprocess.TimeoutExpired) as exc:
            result[field] = None
            result[field + "_reason"] = str(exc)
    return result


def _profile_cuda_driver(result):
    import subprocess
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=5)
        versions = sorted(set(line.strip() for line in driver.stdout.splitlines() if line.strip()))
        result["driver_version"] = versions[0] if driver.returncode == 0 and len(versions) == 1 else None
        if result["driver_version"] is None:
            result["driver_version_reason"] = driver.stderr.strip() or "no unique driver version reported"
    except (OSError, subprocess.TimeoutExpired) as exc:
        result.update(driver_version=None, driver_version_reason=str(exc))


def profile_benchmark_case(operator, args, row, arrays, rhs, shape, config, *, run_kwargs=None, out=None):
    """Call only after the formal row is flushed. All results are diagnostic sidecars."""
    import hashlib
    import json
    import re
    import shutil
    import traceback
    from datetime import datetime, timezone

    if not getattr(args, "profile", None):
        return None
    csv_path = Path(_profile_csv_path(args, operator)).resolve()
    root = csv_path.parent / (csv_path.stem + "_profiles")
    identity = dict(operator=operator, csv_path=str(csv_path),
                    case={key: row.get(key) for key in ("matrix", "dtype", "type_combo", "op", "op_a", "op_b",
                          "layout", "dense_cols", "index_dtype", "indptr_dtype", "alg", "alg_resolved")},
                    shape=list(shape), config=config, run_kwargs=run_kwargs or {}, out_reused=out is not None,
                    profile_sync=getattr(args, "profile_sync", "batched"),
                    profile_artifacts=bool(getattr(args, "profile_artifacts", False)))
    case_id = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:20]
    captured_at = datetime.now(timezone.utc)
    folder = root / (case_id + "_" + captured_at.strftime("%Y%m%dT%H%M%S%f"))
    summary_path = folder / "summary.json"
    summary = dict(case_id=case_id, summary_path=str(summary_path), identity=identity,
                   updated_at=captured_at.isoformat(), tools={}, status="PROFILE_ERROR", reason="",
                   formal_result={key: row.get(key) for key in ("status", "reason", "ms", "gpu_ms", "process_cpu_ms",
                       "prepared_run_ms", "vendor_ms", "vendor_status", "speedup_vs_vendor")})
    payload_path = folder / "input.pt"
    hipprof = args.profile == "hipprof"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if hipprof:
            from flagsparse.sparse_operations._hcu import is_hcu_runtime
            from tests.hipprof_utils import find_hipprof, inspect_capture
        if row.get("status") not in ("PASS", "FAIL") or row.get("ms") is None:
            summary.update(status="PROFILE_SKIPPED", reason="case has no valid formal performance result")
        elif hipprof and (rhs.device.type != "cuda" or not getattr(torch.version, "hip", None)
                          or not is_hcu_runtime() or row.get("backend") not in (None, "rocm", "hip")):
            summary.update(status="PROFILE_UNAVAILABLE", reason="hipprof requires an HCU HIP runtime")
        elif hipprof and row.get("status") != "PASS":
            summary.update(status="PROFILE_SKIPPED", reason="HCU profiling requires a correct formal result")
        elif not hipprof and (rhs.device.type != "cuda" or getattr(torch.version, "hip", None)
                              or row.get("backend") not in (None, "cuda")):
            summary.update(status="PROFILE_UNAVAILABLE", reason="Nsight profiling requires native CUDA")
        else:
            requested = ("nsys", "ncu") if args.profile == "both" else (args.profile,)
            if hipprof:
                executable = find_hipprof()
                executables = dict(hipprof_trace=executable)
                pmc = getattr(args, "hipprof_pmc", "full")
                if pmc in ("full", "all"):
                    executables["hipprof_pmc"] = executable
                    if pmc == "all":
                        executables.update(hipprof_pmc_read=executable, hipprof_pmc_write=executable)
                elif pmc == "probe" and row.get("dtype") == "float64":
                    for suffix in ("", "_default", "_read", "_write"):
                        executables["hipprof_pmc" + suffix] = executable
                if getattr(args, "hcu_dispatch", False):
                    executables["hcu_dispatch"] = sys.executable
                    if (out is not None and not row.get("type_combo") and row.get("dtype") in ("float32", "float64")
                            and row.get("vendor_backend") == "hipsparse" and row.get("vendor_status") == "PASS"):
                        executables["hipsparse_dispatch"] = sys.executable
            else:
                executables = {tool: shutil.which(tool) for tool in requested}
            if not any(executables.values()):
                summary.update(status="PROFILE_UNAVAILABLE", reason="requested profiler executables are not on container PATH")
                summary["tools"] = {tool: dict(status="PROFILE_UNAVAILABLE", reason="executable not found") for tool in executables}
            else:
                inputs = [_profile_snapshot(tensor) for tensor in (*arrays, rhs)]
                summary["environment"] = _profile_environment(rhs.device)
                summary["inputs"] = [{key: item[key] for key in ("spec", "sha256")} for item in inputs]
                summary["out_spec"] = _profile_tensor_spec(out) if out is not None else None
                meta = row.get("metadata") or row
                if isinstance(meta, str):
                    meta = json.loads(meta)
                expected_meta = {key: meta[key] for key in ("alg_resolved", "compute_dtype", "output_dtype", "config")
                                 if key in meta and meta[key] is not None}
                summary["resolved_metadata"] = expected_meta
                payload = dict(operator=operator, arrays=inputs[:-1], rhs=inputs[-1], shape=tuple(shape),
                               op=row.get("op_a") or row.get("op", "non"), alg=row["alg"],
                               config=config, run_kwargs=run_kwargs or {}, out_spec=summary["out_spec"],
                               device_index=rhs.device.index if rhs.device.index is not None else torch.cuda.current_device(),
                               warmup=max(1, args.warmup), iters=args.profile_iters, expected_meta=expected_meta,
                               profile_sync=identity["profile_sync"], profile_artifacts=identity["profile_artifacts"])
                _write_benchmark_state(folder / "manifest.json", summary)
                for tool, executable in executables.items():
                    info = dict(status="PROFILE_UNAVAILABLE", reason="executable not found")
                    summary["tools"][tool] = info
                    if executable is None:
                        continue
                    if hipprof:
                        diagnostics = folder / (tool + "_worker.json")
                        payload.update(hipprof=True, diagnostics_path=str(diagnostics),
                                       artifacts_dir=str(folder / (tool + "_artifacts")),
                                       dispatch=tool if tool in ("hcu_dispatch", "hipsparse_dispatch") else None)
                        torch.save(payload, payload_path)
                        log = folder / (tool + ".log")
                        if payload["dispatch"]:
                            command = [sys.executable, "-m", "tests.benchmark_utils", "--_profile-worker", str(payload_path)]
                            code, timed_out = _profile_process(command, log, args.profile_timeout)
                            info.update(exit_code=code, log_path=str(log), report_path=str(diagnostics),
                                        status="PROFILE_TIMEOUT" if timed_out else "PROFILE_ERROR",
                                        reason="dispatch worker failed or did not finish")
                            if diagnostics.is_file():
                                report = json.loads(diagnostics.read_text(encoding="utf-8"))
                                info["measurements"] = {k: v for k, v in report.items() if k != "host_profile"}
                                if not code and not timed_out:
                                    info.update(status=report["status"], reason=report.get("reason", ""))
                            continue
                        directory = folder / tool
                        directory.mkdir()
                        command = _profiler_command(tool, executable, payload_path, directory)
                        info.update(executable=executable, command=command, log_path=str(log), report_path=str(directory))
                        # Some DTK builds export relative to the process cwd.
                        # Keep each probe isolated, including simultaneous card runs.
                        process_options = {"cwd": directory} if tool.startswith("hipprof_pmc") else {}
                        code, timed_out = _profile_process(command, log, args.profile_timeout, **process_options)
                        info.update(inspect_capture(tool, directory, diagnostics, code, timed_out))
                        continue
                    version_log = folder / (tool + "_version.log")
                    version_code, version_timeout = _profile_process([executable, "--version"], version_log, 15)
                    info.update(executable=executable, version_log=str(version_log),
                                version=version_log.read_text(encoding="utf-8", errors="replace").strip(),
                                version_exit_code=version_code, version_timed_out=version_timeout)
                    sections = ()
                    if tool == "ncu":
                        section_log = folder / "ncu_sections.log"
                        code, timed_out = _profile_process([executable, "--list-sections"], section_log, 15)
                        listing = section_log.read_text(encoding="utf-8", errors="replace")
                        sections = tuple(name for name in ("LaunchStats", "Occupancy", "MemoryWorkloadAnalysis", "SchedulerStats", "WarpStateStats")
                                         if re.search(r"\b" + name + r"\b", listing))
                        info.update(section_log=str(section_log), sections=sections, replay_mode="application",
                                    app_replay_mode="strict", cache_control="all", clock_control="none")
                        if code or timed_out or not sections:
                            status, reason = _profiler_result_status(code, listing, timed_out=timed_out)
                            info.update(status=status if status != "PROFILE_OK" else "PROFILE_UNAVAILABLE",
                                        reason=reason or "no requested Nsight Compute sections available")
                            continue
                    prefix = folder / tool
                    worker_diagnostics = folder / (tool + "_worker.json")
                    payload.update(diagnostics_path=str(worker_diagnostics), artifacts_dir=str(folder / (tool + "_artifacts")))
                    torch.save(payload, payload_path)
                    report = prefix.with_suffix(".nsys-rep" if tool == "nsys" else ".ncu-rep")
                    log_path = folder / (tool + ".log")
                    command = _profiler_command(tool, executable, payload_path, prefix, sections)
                    info.update(command=command, log_path=str(log_path), report_path=str(report))
                    # A repeated invocation must not mistake an old report for a new successful capture.
                    report.unlink(missing_ok=True)
                    print(f"[profile] {row.get('matrix')} {row.get('alg')}: {tool} started; "
                          f"timeout={args.profile_timeout}s log={log_path}", flush=True)
                    code, timed_out = _profile_process(command, log_path, args.profile_timeout)
                    log_text = log_path.read_text(encoding="utf-8", errors="replace")
                    status, reason = _profiler_result_status(code, log_text, timed_out=timed_out, report_exists=report.exists())
                    info.update(status=status, reason=reason, exit_code=code)
                    info["worker_diagnostics_path"] = str(worker_diagnostics)
                    if worker_diagnostics.exists():
                        info["worker_diagnostics"] = json.loads(worker_diagnostics.read_text(encoding="utf-8"))
                    if status == "PROFILE_OK":
                        if tool == "ncu":
                            export = [executable, "--import", str(report), "--page", "raw", "--csv"]
                            export_log = folder / "ncu_metrics.csv"
                        else:
                            export = [executable, "stats", "--report", "cuda_gpu_kern_sum,cuda_api_sum", "--format", "csv",
                                      "--output", str(folder / "nsys_stats"), str(report)]
                            export_log = folder / "nsys_stats.log"
                        export_code, export_timeout = _profile_process(export, export_log, args.profile_timeout)
                        info.update(export_command=export, export_log=str(export_log),
                                    export_exit_code=export_code, export_timed_out=export_timeout)
                        if export_code or export_timeout:
                            info.update(status="PROFILE_TIMEOUT" if export_timeout else "PROFILE_ERROR",
                                        reason="capture succeeded but metric/statistics export failed; see export log")
                        info["exports"] = ([str(export_log)] if tool == "ncu" else
                                           [str(path) for path in folder.glob("nsys_stats_*.csv")])
                        if tool == "nsys":
                            info.update(_nsys_diagnostic_messages(prefix.with_suffix(".sqlite")))
                summary["status"] = _profiler_summary_status(item["status"] for item in summary["tools"].values())
                summary["reason"] = "; ".join(f"{tool}: {item['reason']}" for tool, item in summary["tools"].items() if item.get("reason"))
    except Exception as exc:
        summary.update(status="PROFILE_ERROR", reason=f"{type(exc).__name__}: {exc}")
        summary["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        try:
            payload_path.unlink(missing_ok=True)
            _write_benchmark_state(summary_path, summary)
            with (root / "index.jsonl").open("a", encoding="utf-8") as index:
                index.write(json.dumps(summary, default=str, ensure_ascii=False) + "\n")
        except OSError as exc:
            summary.update(status="PROFILE_ERROR", reason=f"cannot save profiler sidecars: {exc}")
            print(summary["reason"], file=sys.stderr, flush=True)
    tool_statuses = ", ".join(f"{tool}={item['status']}" for tool, item in summary["tools"].items())
    print(f"[profile] {row.get('matrix')} {row.get('alg')}: {summary['status']} "
          f"({tool_statuses or 'no tool capture'}) {summary_path}", flush=True)
    if summary["reason"]:
        print(summary["reason"], flush=True)
    for tool, info in summary["tools"].items():
        for warning in info.get("warnings", ()):
            print(f"[profile] {tool} warning: {warning}", flush=True)
        if info.get("diagnostics_reason"):
            print(f"[profile] {tool} diagnostics {info['diagnostics_status']}: {info['diagnostics_reason']}", flush=True)
    return summary


def _compiled_kernel_artifacts(kernel, label, directory):
    """Read only exposed launch artifacts; unavailable fields are explicit, never zero."""
    import hashlib
    import re

    fields, unavailable = {}, {}
    metadata = getattr(kernel, "metadata", None)
    for name in ("n_regs", "n_spills", "shared", "num_warps", "num_stages", "maxnreg"):
        try:
            value = getattr(kernel, name, None)
            if value is None and metadata is not None:
                value = metadata.get(name) if isinstance(metadata, dict) else getattr(metadata, name, None)
            if value is None:
                unavailable[name] = "not exposed by this CompiledKernel/compiler"
            elif isinstance(value, (str, int, float, bool)):
                fields[name] = value
            else:
                unavailable[name] = "non-scalar compiler field"
        except (AttributeError, RuntimeError) as exc:
            unavailable[name] = str(exc)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    assembly = getattr(kernel, "asm", None)
    if assembly is not None:
        safe_label = re.sub(r"[^A-Za-z0-9_.-]", "_", str(label))[:96]
        for kind in ("ttir", "ttgir", "llir", "ptx", "amdgcn"):
            try:
                content = assembly.get(kind)
                if content is None:
                    unavailable[kind] = "compiler did not expose this representation"
                    continue
                if not isinstance(content, str):
                    unavailable[kind] = "not a textual compiler artifact"
                    continue
                encoded = content.encode("utf-8")
                digest = hashlib.sha256(encoded).hexdigest()
                # Keep collection bounded; no compilation/disassembly is launched here.
                if len(encoded) > 16 * 1024 * 1024:
                    artifacts[kind] = dict(status="not_saved", reason="artifact exceeds 16 MiB", bytes=len(encoded), sha256=digest)
                    continue
                target = directory / f"{safe_label}_{digest[:16]}.{kind}"
                target.write_bytes(encoded)
                artifacts[kind] = dict(status="available", path=str(target), bytes=len(encoded), sha256=digest)
            except (AttributeError, KeyError, RuntimeError) as exc:
                unavailable[kind] = str(exc)
    else:
        unavailable["asm"] = "CompiledKernel has no exposed assembly mapping"
    specialization = {}
    for name in ("name", "hash", "signature", "constants", "target"):
        value = getattr(kernel, name, None)
        if value is None and name in ("signature", "constants"):
            value = getattr(getattr(kernel, "src", None), name, None)
        if value is None and metadata is not None:
            value = metadata.get(name) if isinstance(metadata, dict) else getattr(metadata, name, None)
        if value is None:
            unavailable[name] = "compiler did not expose this specialization field"
        else:
            specialization[name] = str(value)
    return dict(label=str(label), status="available" if fields or artifacts else "unavailable",
                resources=fields, artifacts=artifacts, unavailable=unavailable,
                specialization=specialization,
                interpretation="Compiler metadata, not measured occupancy, bandwidth, or hardware counters")


def _profile_worker(payload_path):
    """Internal diagnostic entry, replaying original inputs without benchmark/vendor paths."""
    import importlib
    import json
    from contextlib import contextmanager
    from flagsparse.sparse_operations._spmv_csr_kernels import _portfolio_diagnostics

    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    hipprof = payload.get("hipprof", False)
    if hipprof:
        from flagsparse.sparse_operations._hcu import is_hcu_runtime
        from tests.hipprof_utils import disable_worker_core_dumps
        disable_worker_core_dumps()
        if not getattr(torch.version, "hip", None) or not is_hcu_runtime() or not torch.cuda.is_available():
            raise RuntimeError("hipprof worker requires HCU HIP")
    elif getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        raise RuntimeError("profiler worker requires native CUDA")
    device = torch.device("cuda", payload["device_index"])
    torch.cuda.set_device(device)
    arrays = [_profile_restore(item, device) for item in payload["arrays"]]
    rhs = _profile_restore(payload["rhs"], device)
    out = _profile_restore(dict(spec=payload["out_spec"]), device) if payload["out_spec"] else None
    if hipprof and payload.get("dispatch") == "hipsparse_dispatch":
        from tests.hcu_dispatch import vendor_study
        vendor_study(arrays, payload["shape"], payload["op"], rhs, out,
                     lambda report: _write_benchmark_state(payload["diagnostics_path"], report),
                     alg=payload["alg"])
        return
    module = importlib.import_module("flagsparse.sparse_operations." + payload["operator"])
    prepare = getattr(module, "prepare_" + payload["operator"] + ("_route" if payload["operator"].startswith("spmm") else ""))
    run = getattr(module, "flagsparse_" + payload["operator"] + "_run")
    prepared = prepare(*arrays, payload["shape"], op=payload["op"], alg=payload["alg"], config=payload["config"])
    kwargs = dict(payload["run_kwargs"], timing=False, return_time=False, return_meta=False)
    if out is not None:
        kwargs["out"] = out
    if hipprof and payload.get("dispatch"):
        from tests.hcu_dispatch import study
        study(module, prepared, rhs, kwargs, payload["expected_meta"],
              lambda report: _write_benchmark_state(payload["diagnostics_path"], report))
        return
    compiled, seen_kernels, stages, counters = [], set(), set(), []

    def compiled_hook(kernel, label):
        key = (id(kernel), str(label))
        if key not in seen_kernels:
            seen_kernels.add(key)
            compiled.append(_compiled_kernel_artifacts(kernel, label, payload["artifacts_dir"]))

    def counter_hook(tensor, label):
        # Keep ownership alive. Do not read device values or synchronize here.
        counters.append((str(label), tensor))

    @contextmanager
    def stage_hook(name):
        stages.add(str(name))
        with torch.cuda.nvtx.range("flagsparse.stage." + str(name)):
            yield

    checked = dict(kwargs, return_time=True, return_meta=True)
    if hipprof:
        # DTK traces the whole process. Keep the worker to the requested
        # launches only, with no vendor, benchmark loop or CUDA range APIs.
        names = set()

        def hcu_hook(kernel, label):
            name = getattr(kernel, "name", None) or getattr(getattr(kernel, "metadata", None), "name", None)
            if name:
                names.add(str(name))
            if payload.get("profile_artifacts"):
                compiled_hook(kernel, label)

        from contextlib import nullcontext
        launches = nullcontext()
        if payload["operator"] == "spmv_csr":
            from triton.runtime.jit import JITFunction
            from tests.hipprof_utils import track_spmv_launches
            launches = track_spmv_launches(JITFunction, names)
        with launches, _portfolio_diagnostics(compiled_hook=hcu_hook):
            for iteration in range(payload["iters"]):
                if iteration == 0:
                    result, _, metadata = run(prepared, rhs, **checked)
                    for name, expected in payload["expected_meta"].items():
                        if name not in metadata or json.dumps(metadata[name], sort_keys=True, default=str) != json.dumps(expected, sort_keys=True, default=str):
                            raise RuntimeError(f"hipprof route mismatch for {name}")
                else:
                    result = run(prepared, rhs, **kwargs)
                if payload["profile_sync"] == "per_run":
                    torch.cuda.synchronize(device)
        torch.cuda.synchronize(device)
        _write_benchmark_state(payload["diagnostics_path"], dict(
            capture_iters=payload["iters"], kernel_names=sorted(names), compiled_artifacts=compiled,
            **(hcu_csr_launch_counts(prepared) if payload["operator"] == "spmv_csr" else {}),
            scope="whole HIP worker including setup and first route check", profile_sync=payload["profile_sync"]))
        return
    with _portfolio_diagnostics(compiled_hook=compiled_hook if payload.get("profile_artifacts") else None):
        with torch.cuda.nvtx.range("flagsparse.compile_and_check"):
            _, _, metadata = run(prepared, rhs, **checked)  # compile and verify, outside capture
    for name, expected in payload["expected_meta"].items():
        if name not in metadata or json.dumps(metadata[name], sort_keys=True, default=str) != json.dumps(expected, sort_keys=True, default=str):
            raise RuntimeError(f"profiler route mismatch for {name}: {metadata.get(name)!r} != {expected!r}")
    if payload.get("profile_artifacts"):
        # Resource artifacts above belong to the ordinary kernel. Counter-enabled
        # code is a different diagnostic specialization, never the captured run.
        with _portfolio_diagnostics(counter_hook=counter_hook):
            with torch.cuda.nvtx.range("flagsparse.work_counter_diagnostic"):
                counter_result = run(prepared, rhs, **kwargs)
                del counter_result
    for iteration in range(payload["warmup"]):
        with torch.cuda.nvtx.range(f"flagsparse.warmup.{iteration}"):
            result = run(prepared, rhs, **kwargs)
    torch.cuda.synchronize(device)
    sync_mode = payload.get("profile_sync", "batched")
    if sync_mode not in ("batched", "per_run"):
        raise ValueError(f"invalid profiler synchronization mode: {sync_mode}")
    has_artifacts = any(item["status"] == "available" for item in compiled)
    diagnostics = dict(profile_sync=sync_mode, capture_iters=payload["iters"], formal_measurement_unchanged=True,
                       stage_status="unavailable", stage_reason="runtime does not expose internal stage hooks",
                       stage_interpretation="NVTX host submission intervals, not GPU kernel durations",
                       output_lifetime="previous result retained until next run returns, matching formal event sampling",
                       compiled_artifacts=compiled,
                       work_counter_status="pending" if counters else "unavailable",
                       work_counter_reason="" if counters else "runtime has no opt-in work-counter hook or --profile-artifacts is disabled",
                       artifact_status=("collected" if has_artifacts else "unavailable") if payload.get("profile_artifacts") else "disabled",
                       artifact_reason="" if has_artifacts else "no exposed compiler resources/artifacts from runtime hooks; see per-kernel missing fields")
    torch.cuda.profiler.start()
    try:
        with _portfolio_diagnostics(stage_hook=stage_hook):
            for iteration in range(payload["iters"]):
                with torch.cuda.nvtx.range(f"flagsparse.run.{iteration}"):
                    result = run(prepared, rhs, **kwargs)
                    if sync_mode == "per_run":
                        torch.cuda.synchronize(device)
            if sync_mode == "batched":
                torch.cuda.synchronize(device)
    finally:
        torch.cuda.profiler.stop()
        if stages:
            diagnostics.update(stage_status="collected", stage_reason="", stages=sorted(stages))
        if counters:
            work = []
            for label, tensor in counters:
                names = work_counter_names(label)
                values = tensor.detach().cpu()
                if values.numel() % len(names):
                    raise RuntimeError(f"unexpected {label} work-counter schema: {tuple(values.shape)}")
                totals = values.reshape(-1, len(names)).sum(dim=0).tolist()
                work.append(dict(label=label, tensor_shape=list(values.shape), counters=dict(zip(names, totals))))
            diagnostics.update(work_counter_status="collected", work_counter_reason="", work_counters=work,
                               work_counter_scope="diagnostic-specialization-not-performance; one separate full run",
                               work_counter_interpretation="instrumented algorithm work, not hardware performance counters")
        _write_benchmark_state(payload["diagnostics_path"], diagnostics)
    del result


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--_profile-worker":
        raise SystemExit("internal profiler entry: --_profile-worker PAYLOAD")
    _profile_worker(Path(sys.argv[2]))
