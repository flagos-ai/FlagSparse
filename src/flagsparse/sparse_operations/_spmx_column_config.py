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

"""COO/CSC extension launch policies; backend identities come from main."""

from . import _spmm_csr_config as _csr_policy

DTYPES = _csr_policy.DTYPES
# COO shares backend capability contracts; kernels remain in the COO modules.
COO_MIXED_ALGORITHMS = ("coo_stream_prefetch_mixed", "coo_stream_panel_prefetch_mixed")
COO_RUNCLASS_ALGORITHMS = ("coo_runclass_atomic", "coo_runclass_panel_atomic")
COO_OWNER_ALGORITHMS = ("coo_owner_stream_atomic",)
COO_OWNER_STATE_ALGORITHMS = ("coo_owner_state_stream_atomic",)
COO_ALGORITHMS = ("coo_segmented_atomic", "coo_rowrun_subgroup",
                  "coo_segmented_panel_atomic", "coo_rowrun_panel",
                  "coo_segmented_stream_atomic", "coo_segmented_stream_panel_atomic", *COO_MIXED_ALGORITHMS,
                  *COO_RUNCLASS_ALGORITHMS, *COO_OWNER_ALGORITHMS, *COO_OWNER_STATE_ALGORITHMS)
COO_ARCH_PROFILES = {}
COO_BACKEND_PROFILES = {name: {} for name in _csr_policy.BACKENDS}


def resolve_hcu_tile_launch(tile_elements, subgroup_width, max_threads_per_block,
                            legal_num_warps=(1, 2, 4, 8), *, max_warps=4):
    """Fit a logical tile to whole HCU waves, bounded by the reported launch limit.

    This is a launch heuristic, not a measured architecture profile. Sparse
    gather/scan tiles smaller than four wave64 groups otherwise launch idle
    waves when Triton's default four-warps setting is left implicit.
    """
    if subgroup_width not in (32, 64) or max_threads_per_block < subgroup_width:
        raise _csr_policy.BackendCapabilityUnavailable("HCU wave/thread capabilities unavailable")
    legal = tuple(w for w in legal_num_warps
                  if type(w) is int and w > 0 and not w & (w - 1)
                  and w <= max_warps and w * subgroup_width <= max_threads_per_block)
    if not legal:
        raise _csr_policy.BackendCapabilityUnavailable("no legal HCU launch for sparse tile")
    needed = max(1, (int(tile_elements) + subgroup_width - 1) // subgroup_width)
    warps = min((w for w in legal if w >= needed), default=max(legal))
    return dict(num_warps=warps, num_stages=1)


def hcu_tile_launch(device, tile_elements, *, max_warps=4):
    """Resolve only HCU launches; an empty mapping preserves other backends."""
    from ._hcu import is_hcu_runtime
    if not is_hcu_runtime():
        return {}
    from ._spmm_csr_runtime import backend_caps
    caps = backend_caps(device)
    if caps.backend != "rocm" or caps.target != "hip":
        raise _csr_policy.BackendCapabilityUnavailable("HCU compiler requires a HIP runtime target")
    return resolve_hcu_tile_launch(tile_elements, caps.subgroup_width,
                                  caps.max_threads_per_block, caps.legal_num_warps,
                                  max_warps=max_warps)


def _hcu_config_warps(cfg, caps, tile_elements):
    if getattr(caps, "compiler_backend", "unknown") == "hcu" and caps.backend == "rocm":
        cfg.update(resolve_hcu_tile_launch(tile_elements, caps.subgroup_width,
                                          caps.max_threads_per_block, caps.legal_num_warps))
        return "hcu_wave_shape_heuristic"
    return "conservative"


def _resolve_coo_owner_config(alg, dtype, caps, overrides):
    """Raw owner-stream policy; no tensor imports or device initialization."""
    if dtype not in DTYPES:
        raise TypeError(f"{alg} does not support {dtype}")
    hcu = (caps.backend == "rocm" and caps.target == "hip" and caps.subgroup_width == 64
           and getattr(caps, "compiler_backend", "unknown") == "hcu")
    if ((not hcu and (caps.backend != "cuda" or caps.subgroup_width != 32)) or
            not caps.max_threads_per_block or not caps.legal_num_warps):
        raise _csr_policy.BackendCapabilityUnavailable(
            "COO owner-stream requires known CUDA warp/launch capabilities")
    required = ["int64", "reduction", "scan",
                "fp64_atomic" if dtype in ("float64", "complex128") else "fp32_atomic"]
    if dtype in ("float64", "complex128"):
        required.append("fp64")
    for feature in required:
        if getattr(caps, feature) is not True:
            raise _csr_policy.BackendCapabilityUnavailable(
                f"COO owner-stream {feature} capability unavailable or unknown")
    cfg = dict(nnz_per_warp=256, num_warps=2 if hcu else 4, num_stages=1, flush_mode="change")
    legal = tuple(w for w in (2, 4, 8) if w in caps.legal_num_warps
                  and w * caps.subgroup_width <= caps.max_threads_per_block)
    if not legal:
        raise _csr_policy.BackendCapabilityUnavailable("no legal CUDA owner-stream launch")
    if cfg["num_warps"] not in legal:
        cfg["num_warps"] = max((w for w in legal if w <= 4), default=min(legal))

    def validate(candidate):
        if set(candidate) != set(cfg):
            raise ValueError("unsupported COO owner-stream configuration fields")
        for key in ("nnz_per_warp", "num_warps", "num_stages"):
            if type(candidate[key]) is not int:
                raise ValueError(f"{key} must be an integer")
        if candidate["nnz_per_warp"] not in (128, 256, 512):
            raise ValueError("nnz_per_warp must be 128, 256 or 512")
        if candidate["num_warps"] not in legal or candidate["num_stages"] != 1:
            raise ValueError("illegal COO owner-stream launch")
        if candidate["flush_mode"] not in ("change", "chunk"):
            raise ValueError("flush_mode must be change or chunk")

    source, rejected = "hcu_wave64_owner" if hcu else "conservative", []
    for origin, profile in (
        ("backend", COO_BACKEND_PROFILES.get(caps.backend, {}).get(alg, {})),
        ("architecture", COO_ARCH_PROFILES.get((caps.backend, caps.arch), {}).get(alg, {})),
    ):
        candidate = dict(cfg, **profile)
        try:
            validate(candidate)
        except ValueError as exc:
            rejected.append(f"{origin}: {exc}")
        else:
            cfg = candidate
            if profile:
                source = origin
    if overrides is not None:
        supplied = dict(cfg, **overrides)
        validate(supplied)
        cfg, source = supplied, "explicit" if overrides else source
    return cfg, dict(backend=caps.backend, target=caps.target, arch=caps.arch,
                     config_source=source, config=cfg, rejected_profiles=rejected,
                     validation="unverified", implementation_version=1,
                     implementation_path="tle_raw_hcu_owner_stream" if hcu else "tle_raw_cuda_owner_stream", timing_contract_version=2)


def _resolve_coo_owner_state_config(alg, dtype, caps, overrides):
    """Pure Triton owner state; COO FP32 retains native FP32 accumulation."""
    if dtype not in DTYPES:
        raise TypeError(f"{alg} does not support {dtype}")
    if (caps.backend not in _csr_policy.BACKENDS or not caps.legal_num_warps
            or not caps.subgroup_width or not caps.max_threads_per_block):
        raise _csr_policy.BackendCapabilityUnavailable("COO state-stream launch capabilities unknown")
    required = ("int64", "reduction", "scan",
                "fp64_atomic" if dtype in ("float64", "complex128") else "fp32_atomic")
    if dtype in ("float64", "complex128"):
        required += ("fp64",)
    for feature in required:
        if getattr(caps, feature) is not True:
            raise _csr_policy.BackendCapabilityUnavailable(f"COO state-stream {feature} capability unavailable or unknown")
    legal = tuple(w for w in caps.legal_num_warps if w * caps.subgroup_width <= caps.max_threads_per_block)
    if not legal:
        raise _csr_policy.BackendCapabilityUnavailable("no legal COO state-stream launch")
    cfg = dict(block_nnz=64, blocks_per_program=4,
               num_warps=max((w for w in legal if w <= 2), default=min(legal)),
               num_stages=1, flush_mode="change")
    default_source = _hcu_config_warps(cfg, caps, cfg["block_nnz"])

    def validate(candidate):
        if set(candidate) != set(cfg):
            raise ValueError("unsupported COO state-stream configuration fields")
        for key in ("block_nnz", "blocks_per_program", "num_warps", "num_stages"):
            if type(candidate[key]) is not int:
                raise ValueError(f"{key} must be an integer")
        if candidate["block_nnz"] not in (32, 64, 128):
            raise ValueError("block_nnz must be 32, 64 or 128")
        if candidate["blocks_per_program"] not in (1, 2, 4, 8):
            raise ValueError("blocks_per_program must be 1, 2, 4 or 8")
        if candidate["num_warps"] not in legal or candidate["num_stages"] != 1:
            raise ValueError("illegal COO state-stream launch")
        if candidate["flush_mode"] not in ("change", "chunk"):
            raise ValueError("flush_mode must be change or chunk")

    source, rejected = default_source, []
    for origin, profile in (("backend", COO_BACKEND_PROFILES.get(caps.backend, {}).get(alg, {})),
                            ("architecture", COO_ARCH_PROFILES.get((caps.backend, caps.arch), {}).get(alg, {}))):
        candidate = dict(cfg, **profile)
        try:
            validate(candidate)
        except ValueError as exc:
            rejected.append(f"{origin}: {exc}")
        else:
            cfg = candidate
            if profile:
                source = origin
    if overrides is not None:
        candidate = dict(cfg, **overrides)
        validate(candidate)
        cfg, source = candidate, "explicit" if overrides else source
    return cfg, dict(backend=caps.backend, target=caps.target, arch=caps.arch,
                     config=cfg, config_source=source, rejected_profiles=rejected,
                     validation="hardware_unverified", implementation_version=1,
                     implementation_path="triton_owner_state_stream", uses_tle_raw=False,
                     timing_contract_version=2)


def _validate_mixed_coo_config(cfg, caps, fields):
    if set(cfg) != fields:
        raise ValueError("unsupported mixed COO configuration fields")
    for key, value in cfg.items():
        if key == "local_reduce":
            if value not in ("segment", "none"):
                raise ValueError("local_reduce must be segment or none")
        elif key == "conversion_mode":
            if value not in ("load", "materialize"):
                raise ValueError("conversion_mode must be load or materialize")
        elif type(value) is not int or value <= 0 or value & (value - 1):
            raise ValueError(f"{key} must be a positive power of two")
    if cfg["prefetch_blocks"] not in (1, 2) or cfg["blocks_per_program"] not in (1, 2, 4, 8) or cfg["blocks_per_program"] % cfg["prefetch_blocks"]:
        raise ValueError("prefetch_blocks must divide blocks_per_program")
    if (cfg["num_warps"] not in caps.legal_num_warps or cfg["num_stages"] != 1 or
            cfg["num_warps"] * caps.subgroup_width > caps.max_threads_per_block):
        raise ValueError("illegal mixed COO launch")
    if cfg["block_nnz"] > 1024 or cfg.get("block_n", 1) > 64:
        raise ValueError("mixed COO prefetch tile exceeds supported bounds")


def resolve_coo_config(alg, dtype, caps, config=None, n=1):
    if alg not in COO_ALGORITHMS:
        raise ValueError(f"unknown COO extension {alg!r}")
    if config is not None and not isinstance(config, dict):
        raise TypeError("config must be a dictionary")
    if alg in COO_OWNER_STATE_ALGORITHMS:
        if n != 1:
            raise ValueError("COO state-stream requires one RHS column")
        return _resolve_coo_owner_state_config(alg, dtype, caps, config)
    if alg in COO_OWNER_ALGORITHMS:
        if n != 1:
            raise ValueError("COO owner-stream is a SpMV algorithm and requires one RHS column")
        return _resolve_coo_owner_config(alg, dtype, caps, config)
    if alg in COO_RUNCLASS_ALGORITHMS and dtype not in DTYPES:
        raise TypeError(f"{alg} does not support {dtype}")
    if caps.backend not in _csr_policy.BACKENDS or not caps.legal_num_warps or not caps.subgroup_width or caps.int64 is not True:
        raise _csr_policy.BackendCapabilityUnavailable(f"COO launch/index capabilities unknown: {caps}")
    if alg in COO_RUNCLASS_ALGORITHMS and not caps.max_threads_per_block:
        raise _csr_policy.BackendCapabilityUnavailable("COO runclass launch thread limit unknown")
    atomic = alg in ("coo_segmented_atomic", "coo_segmented_panel_atomic",
                     "coo_segmented_stream_atomic", "coo_segmented_stream_panel_atomic", *COO_MIXED_ALGORITHMS,
                     *COO_RUNCLASS_ALGORITHMS)
    if alg in COO_MIXED_ALGORITHMS and dtype not in ("float16", "bfloat16"):
        raise TypeError(f"{alg} requires float16/bfloat16 inputs")
    overrides = dict(config or {})
    cfg = dict(num_warps=4 if atomic else 2, num_stages=1)
    if atomic:
        cfg.update(block_nnz=128 if alg in ("coo_segmented_atomic", "coo_segmented_stream_atomic") else 32,
                   local_reduce="segment")
        if alg in ("coo_segmented_panel_atomic", "coo_segmented_stream_panel_atomic"):
            cfg["block_n"] = min(16, (1 << (max(1, n) - 1).bit_length()))
    elif alg == "coo_rowrun_subgroup":
        cfg.update(lanes_per_row=8, rows_per_program=1)
    else:
        cfg.update(tile_rows=4, tile_n=min(16, (1 << (max(1, n) - 1).bit_length())))
    if alg in ("coo_segmented_stream_atomic", "coo_segmented_stream_panel_atomic"):
        cfg["blocks_per_program"] = 2
    if alg in ("coo_segmented_panel_atomic", "coo_segmented_stream_panel_atomic"):
        cfg["conversion_mode"] = "load" if alg == "coo_segmented_stream_panel_atomic" else "materialize"
    if alg in COO_MIXED_ALGORITHMS:
        cfg.update(block_nnz=128 if alg == "coo_stream_prefetch_mixed" else 32,
                   blocks_per_program=2, prefetch_blocks=2)
        if alg == "coo_stream_panel_prefetch_mixed":
            cfg.update(block_n=min(16, 1 << (max(1, n) - 1).bit_length()), conversion_mode="load")
    if alg in COO_RUNCLASS_ALGORITHMS:
        cfg.update(block_nnz=128 if alg == "coo_runclass_atomic" else 32,
                   local_reduce="classify")
        if alg == "coo_runclass_panel_atomic":
            cfg.update(block_n=min(16, 1 << (max(1, n) - 1).bit_length()), conversion_mode="load")
    logical_elements = (cfg["block_nnz"] * cfg.get("block_n", 1) if atomic else
                        cfg["num_warps"] * caps.subgroup_width if alg == "coo_rowrun_subgroup" else
                        cfg["tile_rows"] * cfg["tile_n"])
    default_source = _hcu_config_warps(cfg, caps, logical_elements)
    reduce_modes = ("classify", "segment", "none") if alg in COO_RUNCLASS_ALGORITHMS else ("segment", "none")
    tile_choices = (128, 256, 512, 1024) if alg == "coo_runclass_atomic" else (32, 64, 128)
    unknown = set(overrides) - set(cfg)
    if unknown:
        raise ValueError(f"unsupported {alg} configuration fields: {sorted(unknown)}")
    if cfg["num_warps"] not in caps.legal_num_warps:
        cfg["num_warps"] = max((w for w in caps.legal_num_warps if w <= cfg["num_warps"]),
                               default=min(caps.legal_num_warps))
    if alg in COO_RUNCLASS_ALGORITHMS:
        legal = tuple(w for w in caps.legal_num_warps if w * caps.subgroup_width <= caps.max_threads_per_block)
        if not legal:
            raise _csr_policy.BackendCapabilityUnavailable("no legal COO runclass launch within thread limit")
        if cfg["num_warps"] not in legal:
            cfg["num_warps"] = max((w for w in legal if w <= cfg["num_warps"]), default=min(legal))
    profile = COO_BACKEND_PROFILES.get(caps.backend, {}).get(alg, {})
    arch_profile = COO_ARCH_PROFILES.get((caps.backend, caps.arch), {}).get(alg, {})
    rejected = []
    accepted_keys = set()
    mixed_source = default_source
    runclass_source = default_source
    for source, candidate in (("backend", profile), ("architecture", arch_profile)):
        if alg in COO_MIXED_ALGORITHMS:
            merged = dict(cfg, **candidate)
            try:
                _validate_mixed_coo_config(merged, caps, set(cfg))
            except ValueError as exc:
                rejected.append(f"{source}: {exc}")
            else:
                cfg = merged
                if candidate:
                    mixed_source = source
                accepted_keys.update(candidate)
            continue
        for key, value in candidate.items():
            valid = key in cfg and (
                value in reduce_modes if key == "local_reduce" else
                value in ("load", "materialize") if key == "conversion_mode" else
                type(value) is int and value > 0 and not value & (value - 1))
            valid = valid and (key != "blocks_per_program" or value in (1, 2, 4, 8))
            valid = valid and (key != "num_warps" or value in caps.legal_num_warps)
            valid = valid and (key != "num_stages" or value == 1)
            valid = valid and (key != "lanes_per_row" or value <= caps.subgroup_width)
            if alg in COO_RUNCLASS_ALGORITHMS:
                valid = valid and (key != "block_nnz" or value in tile_choices)
                valid = valid and (key != "block_n" or value in (1, 2, 4, 8, 16, 32))
                valid = valid and (key != "num_warps" or value * caps.subgroup_width <= caps.max_threads_per_block)
            if valid:
                cfg[key] = value
                accepted_keys.add(key)
                if alg in COO_RUNCLASS_ALGORITHMS:
                    runclass_source = source
            else:
                rejected.append(f"{source}: illegal {key}={value!r}")
    mixed_fields = set(cfg)
    cfg.update(overrides)
    if alg in COO_MIXED_ALGORITHMS:
        _validate_mixed_coo_config(cfg, caps, mixed_fields)
    for key, value in cfg.items():
        if key == "conversion_mode":
            if value not in ("load", "materialize"):
                raise ValueError("conversion_mode must be load or materialize")
        elif key == "local_reduce":
            if value not in reduce_modes:
                raise ValueError(f"local_reduce must be one of {reduce_modes}")
        elif type(value) is not int or value <= 0 or value & (value - 1):
            raise ValueError(f"{key} must be a positive power of two")
    if alg in COO_RUNCLASS_ALGORITHMS:
        if cfg["block_nnz"] not in tile_choices or cfg.get("block_n", 1) not in (1, 2, 4, 8, 16, 32):
            raise ValueError("unsupported runclass NNZ/panel tile size")
    if alg in COO_MIXED_ALGORITHMS:
        if cfg["prefetch_blocks"] not in (1, 2) or cfg["blocks_per_program"] % cfg["prefetch_blocks"]:
            raise ValueError("prefetch_blocks must be 1/2 and divide blocks_per_program")
        if cfg["block_nnz"] > 1024 or cfg.get("block_n", 1) > 64:
            raise ValueError("mixed COO prefetch tile exceeds supported bounds")
    if cfg.get("blocks_per_program", 1) not in (1, 2, 4, 8):
        raise ValueError("blocks_per_program must be 1, 2, 4 or 8")
    if (cfg["num_warps"] not in caps.legal_num_warps or cfg["num_stages"] != 1
            or cfg["num_warps"] * caps.subgroup_width > caps.max_threads_per_block):
        raise ValueError("illegal COO launch configuration")
    if alg == "coo_rowrun_subgroup" and "rows_per_program" not in overrides and "rows_per_program" not in accepted_keys:
        cfg["rows_per_program"] = cfg["num_warps"] * caps.subgroup_width // cfg["lanes_per_row"]
    if cfg.get("lanes_per_row", 1) > caps.subgroup_width:
        raise ValueError("lanes_per_row exceeds backend subgroup width")
    if dtype in ("float64", "complex128") and caps.fp64 is not True:
        raise _csr_policy.BackendCapabilityUnavailable("COO FP64 capability unavailable or unknown")
    if atomic:
        feature = "fp64_atomic" if dtype in ("float64", "complex128") else "fp32_atomic"
        supported = getattr(caps, feature)
        if supported is not True:
            raise _csr_policy.BackendCapabilityUnavailable(f"{feature} unavailable or unknown on {caps.backend}")
        if cfg["local_reduce"] in ("segment", "classify") and caps.scan is not True:
            raise _csr_policy.BackendCapabilityUnavailable("COO segmented scan capability unknown")
        if alg in COO_RUNCLASS_ALGORITHMS and cfg["local_reduce"] == "classify" and caps.reduction is not True:
            raise _csr_policy.BackendCapabilityUnavailable("COO run classification reduction capability unknown")
    elif caps.stable_sort is not True or caps.reduction is not True:
        raise _csr_policy.BackendCapabilityUnavailable("COO stable sort/reduction capability unknown")
    return cfg, dict(backend=caps.backend, target=caps.target, arch=caps.arch,
                     config_source="explicit" if overrides else (runclass_source if alg in COO_RUNCLASS_ALGORITHMS else mixed_source if alg in COO_MIXED_ALGORITHMS else "architecture" if arch_profile else "backend" if profile else default_source),
                     validation="unverified", config=cfg, rejected_profiles=rejected, implementation_version=5 if alg in COO_RUNCLASS_ALGORITHMS else 2,
                     timing_contract_version=2)


CSC_MIXED_ALGORITHMS = ("csc_subgroup_pair_mixed", "csc_panel_staged_mixed")
CSC_ALGORITHMS = {
    "csc_col_scalar_tail_reduce": ("trans", "conj"),
    "csc_col_scalar_bound": ("trans", "conj"),
    "csc_subgroup_pair_mixed": ("trans", "conj"),
    "csc_panel_staged_mixed": ("trans", "conj"),
    "csc_col_vector": ("trans", "conj"),
    "csc_col_kparallel": ("trans", "conj"),
    "csc_col_split_reduce": ("trans", "conj"),
    "csc_col_subgroup": ("trans", "conj"),
    "csc_col_tile_atomic": ("non",),
    "csc_col_panel": ("trans", "conj"),
    "csc_col_tile_panel_atomic": ("non",),
    "csc_col_partition_panel_atomic": ("non",),
}
CSC_ARCH_PROFILES = {}
CSC_BACKEND_PROFILES = {}


def resolve_csc_config(algorithm, dtype, n, caps, overrides=None, *, op="non", kind="spmm"):
    """Resolve native CSC launch policy without importing an accelerator runtime."""
    if overrides is not None and not isinstance(overrides, dict):
        raise TypeError("config must be a dictionary")
    if algorithm not in CSC_ALGORITHMS:
        raise ValueError(f"unknown CSC algorithm {algorithm!r}")
    if op not in CSC_ALGORITHMS[algorithm]:
        raise ValueError(f"{algorithm} does not support op={op}")
    if algorithm in ("csc_col_scalar_bound", "csc_col_scalar_tail_reduce") and kind != "spmv":
        raise ValueError(f"{algorithm} requires SpMV")
    if algorithm == "csc_col_partition_panel_atomic" and kind != "spmm":
        raise ValueError("csc_col_partition_panel_atomic requires SpMM")
    if algorithm in CSC_MIXED_ALGORITHMS and dtype not in ("float16", "bfloat16"):
        raise TypeError(f"{algorithm} requires float16/bfloat16 inputs")
    if dtype not in DTYPES:
        raise TypeError(f"unsupported CSC dtype {dtype}")
    if caps.backend not in _csr_policy.BACKENDS or not caps.legal_num_warps or not caps.subgroup_width:
        raise _csr_policy.BackendCapabilityUnavailable("CSC launch capabilities unavailable or unknown")
    required = ["int64"]
    atomic = algorithm in ("csc_col_tile_atomic", "csc_col_tile_panel_atomic", "csc_col_partition_panel_atomic")
    if dtype in ("float64", "complex128"):
        required.append("fp64")
    if atomic:
        required.append("fp64_atomic" if dtype in ("float64", "complex128") else "fp32_atomic")
    else:
        required.append("reduction")
    if algorithm == "csc_col_partition_panel_atomic":
        required.append("reduction")
    for key in required:
        if getattr(caps, key) is not True:
            raise _csr_policy.BackendCapabilityUnavailable(f"CSC {key} capability unavailable for {caps.backend}/{caps.arch}")
    if algorithm == "csc_col_split_reduce" and caps.scan is not True:
        raise _csr_policy.BackendCapabilityUnavailable("CSC GPU prefix-plan capability unavailable")
    warps = 4 if atomic or algorithm in ("csc_col_kparallel", "csc_col_split_reduce") else 2
    if warps not in caps.legal_num_warps:
        warps = max((w for w in caps.legal_num_warps if w <= warps), default=min(caps.legal_num_warps))
    bn = 8 if dtype == "complex128" and not atomic else 16
    cfg = dict(num_warps=warps, num_stages=1)
    if algorithm == "csc_col_partition_panel_atomic":
        bn = 8 if dtype == "complex128" else 16
        cfg.update(segments_per_column=2, output_shards=1, block_nnz=32,
                   block_n=min(bn, 1 << (max(1, n)-1).bit_length()),
                   workspace_bytes=256 * 1024 * 1024)
    elif algorithm in ("csc_col_vector", "csc_col_kparallel", "csc_col_split_reduce"):
        cfg.update(block_nnz=128 if kind == "spmv" or algorithm == "csc_col_vector" else 32,
                   block_n=1 if kind == "spmv" or algorithm == "csc_col_vector" else min(bn, 1 << (max(1, n)-1).bit_length()))
        if algorithm == "csc_col_split_reduce":
            cfg.update(segment_nnz=1024, reduce_block_size=256, workspace_bytes=256 * 1024 * 1024)
    elif algorithm == "csc_col_scalar_bound":
        cfg.update(columns_per_program=64)
    elif algorithm == "csc_col_scalar_tail_reduce":
        cfg.update(columns_per_program=64, scalar_steps=8, block_nnz=32)
    elif algorithm == "csc_col_subgroup":
        cfg.update(lanes_per_column=8, columns_per_program=warps * caps.subgroup_width // 8)
    elif algorithm == "csc_col_tile_atomic":
        cfg.update(columns_per_program=4, block_nnz=32)
    elif algorithm == "csc_col_panel":
        cfg.update(columns_per_program=4, block_n=min(bn, 1 << (max(1, n)-1).bit_length()), panel_accumulators=2)
    else:
        cfg.update(columns_per_program=2, block_nnz=16, block_n=min(bn, 1 << (max(1, n)-1).bit_length()))
    if algorithm == "csc_subgroup_pair_mixed":
        cfg = dict(num_warps=warps, num_stages=1, lanes_per_column=8,
                   columns_per_program=warps * caps.subgroup_width // 8,
                   column_tiles_per_program=4, prefetch_chunks=2)
    elif algorithm == "csc_panel_staged_mixed":
        cfg = dict(num_warps=warps, num_stages=1, columns_per_program=4,
                   block_n=min(16, 1 << (max(1, n)-1).bit_length()),
                   panel_load_nnz=4, panel_accumulators=2, value_stage="storage")
    logical_elements = (cfg.get("columns_per_program", 1) * cfg.get("block_nnz", 1)
                        * cfg.get("lanes_per_column", 1) * cfg.get("block_n", 1))
    default_source = _hcu_config_warps(cfg, caps, logical_elements)
    allowed = set(cfg)
    def validate(candidate):
        if set(candidate) != allowed:
            raise ValueError(f"unsupported CSC config fields: {sorted(set(candidate)-allowed)}")
        for key, value in candidate.items():
            if key == "scalar_steps" and algorithm == "csc_col_scalar_tail_reduce":
                if type(value) is not int or value not in (0, 4, 8, 16, 32):
                    raise ValueError("scalar_steps must be 0/4/8/16/32")
                continue
            if key == "value_stage":
                if value not in ("storage", "compute"):
                    raise ValueError("value_stage must be storage or compute")
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
            if key not in ("num_stages", "workspace_bytes") and value & (value-1):
                raise ValueError(f"{key} must be a power of two")
        if algorithm in ("csc_col_scalar_bound", "csc_col_scalar_tail_reduce") and candidate["columns_per_program"] not in (32, 64, 128):
            raise ValueError("columns_per_program must be 32/64/128")
        if algorithm == "csc_col_scalar_tail_reduce" and candidate["block_nnz"] not in (8, 16, 32, 64):
            raise ValueError("scalar tail block_nnz must be 8/16/32/64")
        if candidate["num_stages"] != 1:
            raise ValueError("CSC num_stages must be 1")
        if algorithm == "csc_col_partition_panel_atomic" and (
                candidate["segments_per_column"] not in (1, 2, 4) or
                candidate["output_shards"] not in (1, 2, 4) or
                candidate["block_nnz"] not in (16, 32, 64) or
                candidate["block_n"] not in (1, 2, 4, 8, 16, 32)):
            raise ValueError("invalid CSC column partition or panel configuration")
        if algorithm == "csc_col_split_reduce" and (not 2 <= candidate["reduce_block_size"] <= 256 or candidate["workspace_bytes"] < 64):
            raise ValueError("split needs 2 <= reduce_block_size <= 256 and workspace_bytes >= 64")
        if candidate["num_warps"] not in caps.legal_num_warps:
            raise ValueError("num_warps is not supported by this target")
        if candidate["num_warps"] * caps.subgroup_width > caps.max_threads_per_block:
            raise ValueError("launch exceeds max_threads_per_block")
        if candidate.get("lanes_per_column", 1) > caps.subgroup_width:
            raise ValueError("lanes_per_column exceeds subgroup width")
        if algorithm in CSC_MIXED_ALGORITHMS:
            if candidate.get("panel_load_nnz", 1) not in (1, 4, 8) or candidate.get("prefetch_chunks", 1) not in (1, 2):
                raise ValueError("invalid mixed loading configuration")
            if candidate.get("column_tiles_per_program", 1) not in (1, 2, 4, 8):
                raise ValueError("column_tiles_per_program must be 1/2/4/8")
            if candidate["columns_per_program"] * candidate.get("block_n", candidate.get("lanes_per_column", 1)) > 4096:
                raise ValueError("mixed CSC tile exceeds supported bounds")
        if candidate.get("panel_accumulators", 1) not in ((1, 2, 4) if algorithm == "csc_panel_staged_mixed" else (1, 2)):
            raise ValueError("panel_accumulators must be 1 or 2")
    source, rejected = default_source, []
    for key, table in ((caps.backend, CSC_BACKEND_PROFILES), ((caps.backend, algorithm), CSC_BACKEND_PROFILES),
                       ((caps.backend, caps.arch, algorithm), CSC_ARCH_PROFILES)):
        if key in table:
            candidate = dict(cfg, **table[key])
            try:
                validate(candidate)
            except ValueError as exc:
                rejected.append(str(exc))
            else:
                cfg, source = candidate, str(key)
    explicit = dict(overrides or {})
    for key, value in explicit.items():
        if key == "scalar_steps" and algorithm == "csc_col_scalar_tail_reduce":
            if type(value) is not int or value not in (0, 4, 8, 16, 32):
                raise ValueError("scalar_steps must be 0/4/8/16/32")
            continue
        if key == "value_stage" and key in allowed:
            if value not in ("storage", "compute"):
                raise ValueError("value_stage must be storage or compute")
            continue
        if key not in allowed or isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"invalid CSC configuration {key}={value!r}")
    if algorithm in ("csc_col_subgroup", "csc_subgroup_pair_mixed") and "columns_per_program" not in explicit:
        cfg["columns_per_program"] = explicit.get("num_warps", cfg["num_warps"]) * caps.subgroup_width // explicit.get("lanes_per_column", cfg["lanes_per_column"])
    cfg.update(explicit)
    validate(cfg)
    return cfg, dict(config_source="explicit" if explicit else source, config_rejections=rejected,
                     backend=caps.backend, target=caps.target, arch=caps.arch,
                     subgroup_width=caps.subgroup_width, validation="unverified")
