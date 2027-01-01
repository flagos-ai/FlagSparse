"""CPU-only CSR SpMV algorithm contracts and backend launch profiles."""

from copy import deepcopy
from dataclasses import dataclass

IMPLEMENTATION_VERSION = 10
NEW_ALGORITHMS = ("row_tile", "row_vector", "row_split_reduce", "row_adaptive_split", "row_subgroup_stream", "csr_nnz_tile_reduce", "csr_subgroup_pair_mixed", "csr_rowgroup_stream_reduce")
TARGETED_ALGORITHMS = ("csr_row_refill_reduce", "csr_transpose_sharded_atomic")
NEW_ALGORITHMS += TARGETED_ALGORITHMS
SHORT_ROW_ALGORITHMS = ("csr_row_scalar_strip", "csr_row_static_tile", "csr_row_scalar_bound", "csr_row_scalar_tail_reduce")
LONGROW_ALGORITHMS = ("csr_longrow_queue_atomic", "csr_longrow_grid_atomic")
ROWQUEUE_ALGORITHMS = ("csr_short_rowqueue_vector", "csr_short_rowqueue_strided_vector")
COOPERATIVE_ALGORITHMS = ("csr_longrow_cooperative_reduce",)
THREE_TIER_ALGORITHMS = ("csr_three_tier_queue_reduce", "csr_three_tier_bounded_reduce", "csr_three_tier_ticket_reduce", "csr_three_tier_fused_static_reduce")
NEW_ALGORITHMS += SHORT_ROW_ALGORITHMS + LONGROW_ALGORITHMS + ROWQUEUE_ALGORITHMS + COOPERATIVE_ALGORITHMS + ("csr_nnz_local_reduce_atomic",)
NON_ONLY_ALGORITHMS = SHORT_ROW_ALGORITHMS + LONGROW_ALGORITHMS + ROWQUEUE_ALGORITHMS + COOPERATIVE_ALGORITHMS
NEW_ALGORITHMS += THREE_TIER_ALGORITHMS
NON_ONLY_ALGORITHMS += THREE_TIER_ALGORITHMS
EXPERIMENT_ALGORITHMS = ("csr_window_grouped_reduce", "csr_merge_event_atomic")
NEW_ALGORITHMS += EXPERIMENT_ALGORITHMS
ABC_A_ALGORITHMS = ("csr_aligned_vector_reduce", "csr_merge_classified_atomic")
ABC_B_ALGORITHMS = ("csr_rowwindow_smem_reduce", "csr_flat_smem_atomic")
ABC_C_ALGORITHMS = ("csr_vector_layout_reduce", "csr_static_layout_reduce", "csr_merge_smem_atomic")
ABC_ALGORITHMS = ABC_A_ALGORITHMS + ABC_B_ALGORITHMS + ABC_C_ALGORITHMS
TLE_ALGORITHMS = ABC_B_ALGORITHMS + ABC_C_ALGORITHMS
ABC_ATOMIC_ALGORITHMS = ("csr_merge_classified_atomic", "csr_flat_smem_atomic", "csr_merge_smem_atomic")
NEW_ALGORITHMS += ABC_ALGORITHMS
PORTFOLIO_ALGORITHMS = ("csr_storage_layout_reduce", "csr_warp_private_reduce", "csr_cursor_stream_atomic")
PORTFOLIO_RAW_ALGORITHMS = ("csr_warp_private_reduce", "csr_cursor_stream_atomic", "coo_owner_stream_atomic")
NEW_ALGORITHMS += PORTFOLIO_ALGORITHMS
NONRAW_ALGORITHMS = ("csr_owner_state_stream_atomic", "csr_rowboundary_stream_reduce")
NEW_ALGORITHMS += NONRAW_ALGORITHMS
# Independent AlphaSparse task decompositions. Flat/ACC and adaptive2/3
# variants share a family only when their producer/consumer contract agrees.
ALPHA_MODES = {
    "csr_alpha_scalar_raw": 16, "csr_alpha_vector_raw": 17,
    "csr_alpha_partition_raw": 18, "csr_owner_selective_raw_atomic": 19,
    "csr_alpha_merge_atomic_raw": 20, "csr_alpha_merge_boundary_raw": 21,
    "csr_alpha_line_raw": 22, "csr_alpha_flat_raw": 23,
    "csr_alpha_adaptive_raw": 24, "csr_alpha_bucket_raw": 25,
    "csr_alpha_transpose_raw": 26,
}
ALPHA_TLE_ALGORITHM = "csr_owner_selective_tle_atomic"
ALPHA_ALGORITHMS = tuple(ALPHA_MODES) + (ALPHA_TLE_ALGORITHM,)
ALPHA_ATOMIC = tuple(n for n, mode in ALPHA_MODES.items() if mode in (19, 20, 23, 24, 26)) + (ALPHA_TLE_ALGORITHM,)
NEW_ALGORITHMS += ALPHA_ALGORITHMS
LEGACY_ALGORITHMS = ("legacy_rowpar", "legacy_segbin", "legacy_bucket_vector")
ALGORITHMS = LEGACY_ALGORITHMS + NEW_ALGORITHMS
# Kept separate from the portable registry. Only the HCU compiler advertises
# these explicit Non routes. Auto selection continues to use the original names.
HCU_LOW_PRECISION = {
    "csr_alpha_pair_raw": "csr_alpha_vector_raw",
    "csr_row_tile_pair": "row_tile",
    "csr_row_register_pair_tle": "csr_static_layout_reduce",
}
HCU_REGISTER_ROUTES = ("csr_row_register_tle", "csr_row_register_pair_tle")
HCU_NON_VARIANTS = {
    "csr_row_dynamic_reduce": "legacy_rowpar",
    "csr_row_tile_bounded": "row_tile",
    "csr_rowwindow_single_smem_reduce": "csr_rowwindow_smem_reduce",
    "csr_alpha_scalar_specialized_raw": "csr_alpha_scalar_raw",
    "csr_alpha_vector_prefetch_raw": "csr_alpha_vector_raw",
    "csr_alpha_partition_prefetch_raw": "csr_alpha_partition_raw",
    "csr_alpha_line_compact_raw": "csr_alpha_line_raw",
    "csr_alpha_merge_run_boundary_raw": "csr_alpha_merge_boundary_raw",
    "csr_row_vector_packed": "row_vector",
    "csr_row_subgroup_dual": "row_subgroup_stream",
    "csr_row_tile_dual": "row_tile",
    "csr_rowwindow_wave_smem_reduce": "csr_rowwindow_smem_reduce",
    "csr_alpha_vector_wave_raw": "csr_alpha_vector_raw",
    "csr_alpha_merge_grid_raw": "csr_alpha_merge_boundary_raw",
    "csr_alpha_nnz_wave_raw": "csr_alpha_merge_boundary_raw",
    "csr_alpha_nnz_batch_raw": "csr_alpha_merge_boundary_raw",
    "csr_row_register_tle": "csr_static_layout_reduce",
    **HCU_LOW_PRECISION,
}
HCU_VARIANT_FIELDS = ("hcu_variant_base", "hcu_variant_path")
BACKENDS = ("cuda", "rocm", "metax", "mthreads", "ascend")
VALUE_DTYPES = ("float16", "bfloat16", "float32", "float64", "complex64", "complex128")


class BackendCapabilityUnavailable(NotImplementedError):
    """Known missing/unknown device capability, distinct from an implementation fault."""


class _AlphaRawSource:
    """File protocol accepted by the reviewed CUDA/HCU Raw constructors.

    Select the Alpha translation unit before the immutable Raw code is bound.
    No temporary file, environment mutation, or cross-call plan is involved.
    """

    def __init__(self, path, *, hcu_resources=None):
        self.path = path
        self.hcu_resources = hcu_resources

    def read_text(self, *args, **kwargs):
        prefix = "#define FLAGSPARSE_ALPHA_RAW 1\n"
        if self.hcu_resources is not None:
            prefix += f"#define FLAGSPARSE_HCU_ALPHA_TILE {self.hcu_resources['tile_capacity']}\n"
            prefix += f"#define FLAGSPARSE_HCU_ALPHA_SCRATCH_BYTES {self.hcu_resources['scratch_bytes']}\n"
            if self.hcu_resources.get("vector_wave"):
                prefix += "#define FLAGSPARSE_HCU_VECTOR_WAVE 1\n"
            if self.hcu_resources.get("vector_pair"):
                prefix += "#define FLAGSPARSE_HCU_VECTOR_PAIR 1\n"
            if self.hcu_resources.get("merge_grid"):
                prefix += "#define FLAGSPARSE_HCU_MERGE_GRID 1\n"
            if self.hcu_resources.get("nnz_wave"):
                prefix += "#define FLAGSPARSE_HCU_NNZ_WAVE 1\n"
            if "non_mode" in self.hcu_resources:
                for key in ("non_mode", "non_q"):
                    prefix += f"#define FLAGSPARSE_HCU_{key.upper()} {int(self.hcu_resources[key])}\n"
        return prefix + self.path.read_text(*args, **kwargs)

    def __fspath__(self):
        return str(self.path)

    def __str__(self):
        return str(self.path)


def portfolio_tle_reason(alg, *, version=None, backend=None):
    """CPU-only distribution gate shared by the native CSR/COO portfolio."""
    alg = HCU_NON_VARIANTS.get(alg, alg)
    if alg in ALPHA_ALGORITHMS:
        alg = "csr_storage_layout_reduce" if alg == ALPHA_TLE_ALGORITHM else "csr_cursor_stream_atomic"
    if alg not in PORTFOLIO_ALGORITHMS + PORTFOLIO_RAW_ALGORITHMS:
        return None
    if backend == "rocm":
        from ._hcu import tle_unavailable_reason
        required = ("gpu.set_layout",) if alg == "csr_storage_layout_reduce" else ("raw.call",)
        return tle_unavailable_reason(required, package_version=version)
    if version is None:
        from importlib.metadata import PackageNotFoundError, version as installed_version
        try:
            version = installed_version("flagtree")
        except PackageNotFoundError:
            return "FlagTree is not installed; this algorithm requires TLE"
    family = ".".join(str(version).split(".")[:2])
    allowed = ("0.7",) if alg == "csr_storage_layout_reduce" else ("0.6", "0.7")
    if family not in allowed:
        return f"{alg} requires FlagTree family {allowed}; installed {version}"
    return None


def portfolio_config_candidates(alg):
    if alg == "csr_storage_layout_reduce":
        return dict(rows_per_group=(4, 8, 16), lanes_per_row=(4, 8, 16, 32),
                    elements_per_lane=(1, 2, 4), layout_mode=("compiler", "explicit"))
    if alg == "csr_warp_private_reduce":
        return dict(num_warps=(2, 4, 8), grid_blocks=(64, 128, 256), elements_per_lane=(1,))
    return dict(nnz_per_warp=(128, 256, 512), num_warps=(2, 4, 8),
                owner_reuse=(False, True), flush_mode=("change", "chunk"))


def resolve_portfolio_config(alg, caps, config=None):
    hcu = is_hcu_caps(caps)
    if ((not hcu and (caps.backend != "cuda" or caps.subgroup_width != 32))
            or not caps.int64 or not caps.reduction or caps.max_threads_per_block <= 0):
        raise BackendCapabilityUnavailable(f"{alg}: requires native CUDA warp32 and known reduction/index capabilities")
    if alg == "csr_storage_layout_reduce":
        cfg = dict(rows_per_group=8, lanes_per_row=8, elements_per_lane=2,
                   layout_mode="explicit", num_warps=2, num_stages=1)
    elif alg == "csr_warp_private_reduce":
        cfg = dict(num_warps=4, grid_blocks=128, elements_per_lane=1, num_stages=1)
    else:
        cfg = dict(nnz_per_warp=256, num_warps=4, num_stages=1,
                   owner_reuse=True, flush_mode="change", workspace_limit_bytes=268435456)
    if hcu:
        # HCU executes 64 lanes per wave. Keep a 128-thread block to bound
        # register pressure of FP64/complex accumulators and owner searches.
        cfg["num_warps"] = 2
        if alg == "csr_storage_layout_reduce":
            cfg.update(rows_per_group=16, lanes_per_row=8, elements_per_lane=1)
        elif alg == "csr_warp_private_reduce":
            # Persistent wave workers scale with this device, not an A800 grid.
            cu_count = max(1, getattr(caps, "multiprocessor_count", 0))
            cfg["grid_blocks"] = min((64, 128, 256), key=lambda n: abs(n - 2 * cu_count))
        else:
            cfg["nnz_per_warp"] = 256  # Four wave64 iterations per owner tile.
    legal_warps = [w for w in (2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
    if not legal_warps:
        raise BackendCapabilityUnavailable(f"{alg}: no legal launch")
    cfg["num_warps"] = max((w for w in legal_warps if w <= cfg["num_warps"]), default=min(legal_warps))
    supplied = {} if config is None else config
    if not isinstance(supplied, dict):
        raise TypeError("portfolio config must be a dictionary")
    if set(supplied) - set(cfg):
        raise ValueError(f"unused {alg} config fields: {sorted(set(supplied) - set(cfg))}")
    cfg.update(supplied)
    for key, value in cfg.items():
        if key == "owner_reuse":
            if type(value) is not bool:
                raise ValueError("owner_reuse must be boolean")
        elif key not in ("layout_mode", "flush_mode") and type(value) is not int:
            raise ValueError(f"{key} must be an integer")
    for key, candidates in portfolio_config_candidates(alg).items():
        if cfg[key] not in candidates:
            raise ValueError(f"invalid {alg} {key}: {cfg[key]}")
    if cfg["num_warps"] not in legal_warps or cfg["num_stages"] != 1:
        raise ValueError("invalid portfolio launch")
    if cfg.get("workspace_limit_bytes", 1) <= 0:
        raise ValueError("workspace_limit_bytes must be positive")
    return cfg, "explicit" if supplied else "hcu-wave64-portfolio-v1" if hcu else "portfolio-conservative-v1"


def abc_tle_reason(alg, *, version=None, backend=None):
    """Distribution-only gate: no Triton import or device initialization.

    B deliberately uses the 0.5 common API on both measured compiler families.
    C is restricted to the reviewed 0.7 family, not an arbitrary newer main.
    """
    alg = HCU_NON_VARIANTS.get(alg, alg)
    if alg not in TLE_ALGORITHMS:
        return None
    if backend == "rocm":
        from ._hcu import tle_unavailable_reason
        required = (("gpu.set_layout",) if alg in ("csr_vector_layout_reduce", "csr_static_layout_reduce")
                    else ("gpu.alloc", "gpu.local_ptr"))
        return tle_unavailable_reason(required, package_version=version)
    if version is None:
        from importlib.metadata import PackageNotFoundError, version as installed_version
        try:
            version = installed_version("flagtree")
        except PackageNotFoundError:
            return "FlagTree is not installed; this algorithm requires TLE"
    family = ".".join(str(version).split(".")[:2])
    allowed = ("0.5", "0.7") if alg in ABC_B_ALGORITHMS else ("0.7",)
    if family not in allowed:
        return f"{alg} requires FlagTree family {allowed}; installed {version}"
    return None


def abc_config_candidates(alg):
    if alg == "csr_aligned_vector_reduce":
        return dict(block_nnz=(128, 256, 512), alignment_nnz=(1, 16, 32, 64))
    if alg in ("csr_merge_classified_atomic", "csr_merge_smem_atomic"):
        return dict(strips_per_program=(32, 64, 128), events_per_strip=(2, 4, 8),
                    single_row_fastpath=(False, True))
    if alg in ABC_B_ALGORITHMS:
        return dict(block_nnz=(128, 256, 512), rows_per_group=(4, 8, 16), lanes_per_row=(4, 8, 16))
    if alg == "csr_vector_layout_reduce":
        return dict(block_nnz=(128, 256, 512), layout_mode=("compiler", "explicit"))
    return dict(rows_per_group=(4, 8, 16), lanes_per_row=(4, 8, 16, 32),
                layout_mode=("compiler", "explicit"))


def resolve_abc_config(alg, caps, config=None):
    if (caps.backend not in algorithm_spec(alg)["backends"] or not caps.int64 or not caps.reduction
            or caps.subgroup_width not in (32, 64) or caps.max_threads_per_block <= 0):
        raise BackendCapabilityUnavailable(f"{alg}: unknown/unsupported launch capabilities")
    hcu = is_hcu_caps(caps)
    if alg in TLE_ALGORITHMS and not hcu and (caps.backend != "cuda" or caps.subgroup_width != 32):
        raise BackendCapabilityUnavailable("reviewed NVIDIA TLE layouts require subgroup width 32")
    if alg == "csr_aligned_vector_reduce":
        cfg = dict(block_nnz=128, alignment_nnz=32)
    elif alg in ("csr_merge_classified_atomic", "csr_merge_smem_atomic"):
        cfg = dict(strips_per_program=128, events_per_strip=4, single_row_fastpath=True)
    elif alg in ABC_B_ALGORITHMS:
        cfg = dict(block_nnz=256, rows_per_group=8, lanes_per_row=8)
    elif alg == "csr_vector_layout_reduce":
        cfg = dict(block_nnz=128, layout_mode="explicit")
    else:
        cfg = dict(rows_per_group=8, lanes_per_row=8, layout_mode="explicit")
    warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
    if not warps:
        raise BackendCapabilityUnavailable("no legal ABC launch")
    desired = 2 if alg in ("csr_aligned_vector_reduce", "csr_vector_layout_reduce", "csr_static_layout_reduce") else 4
    if hcu:
        if alg in ABC_ATOMIC_ALGORITHMS:
            # gfx936 long rows can lose contributions when the single-owner
            # and boundary CTAs use different atomic writeback paths.
            cfg["hcu_vector_write"] = has_gfx936_profile(caps)
        # Row-vector uses one physical wave; short-row layouts fill two waves.
        # SMEM producer and consumer remain in a bounded 128-thread CTA.
        desired = 1 if alg in ("csr_aligned_vector_reduce", "csr_vector_layout_reduce") else 2
        if alg in ABC_B_ALGORITHMS:
            cfg.update(block_nnz=256, rows_per_group=16, lanes_per_row=8)
        elif alg == "csr_static_layout_reduce":
            cfg.update(rows_per_group=16, lanes_per_row=8)
        elif alg in ("csr_merge_classified_atomic", "csr_merge_smem_atomic"):
            cfg["strips_per_program"] = 64
            # Preserve the established device scope. System scope is an explicit
            # diagnostic control, not a validated fix or a production default.
            cfg["hcu_atomic_scope"] = "gpu"
        if alg == "csr_merge_classified_atomic":
            # The HCU long-row sweep did not validate strip atomics and showed
            # less stable results with more atomic submissions. Keep that
            # experiment explicit while retaining the original scan default.
            cfg["hcu_fragment_merge"] = "cta_segmented_scan"
    cfg.update(num_warps=max((w for w in warps if w <= desired), default=min(warps)), num_stages=1)
    if alg in ABC_ATOMIC_ALGORITHMS:
        cfg["workspace_limit_bytes"] = 268435456
    supplied = {} if config is None else config
    if not isinstance(supplied, dict):
        raise TypeError("ABC config must be a dictionary")
    if "hcu_atomic_scope" in cfg and supplied.get("hcu_atomic_scope") == "sys":
        # Preserve the scalar system-scope diagnostic. An explicit incompatible
        # vector request still fails validation below.
        cfg["hcu_vector_write"] = False
    if set(supplied) - set(cfg):
        raise ValueError(f"unused {alg} config fields: {sorted(set(supplied) - set(cfg))}")
    cfg.update(supplied)
    for key, value in cfg.items():
        if key in ("single_row_fastpath", "hcu_vector_write"):
            if type(value) is not bool:
                raise ValueError(f"{key} must be boolean")
        elif key == "layout_mode":
            if value not in ("compiler", "explicit"):
                raise ValueError("invalid layout_mode")
        elif key == "hcu_fragment_merge":
            if value not in ("strip_atomics", "cta_segmented_scan"):
                raise ValueError("invalid hcu_fragment_merge")
        elif key == "hcu_atomic_scope":
            if value not in ("gpu", "sys"):
                raise ValueError("invalid hcu_atomic_scope")
        elif type(value) is not int:
            raise ValueError(f"{key} must be an integer")
    if cfg.get("hcu_vector_write") and cfg.get("hcu_atomic_scope", "gpu") != "gpu":
        raise ValueError("hcu_vector_write requires gpu atomic scope")
    for key, candidates in abc_config_candidates(alg).items():
        if cfg[key] not in candidates:
            raise ValueError(f"invalid {alg} {key}: {cfg[key]}")
    if cfg["num_warps"] not in warps or cfg["num_stages"] != 1:
        raise ValueError("invalid ABC launch")
    if cfg.get("workspace_limit_bytes", 1) <= 0:
        raise ValueError("workspace_limit_bytes must be positive")
    if cfg.get("lanes_per_row", 1) > caps.subgroup_width:
        raise ValueError("lanes_per_row exceeds subgroup width")
    if alg == "csr_aligned_vector_reduce" and cfg["block_nnz"] % cfg["alignment_nnz"]:
        raise ValueError("alignment_nnz must divide block_nnz")
    return cfg, "explicit" if supplied else "hcu-wave64-abc-v1" if hcu else "abc-conservative-v1"


@dataclass(frozen=True)
class BackendCaps:
    backend: str
    arch: str = "unknown"
    target: str = "unknown"
    subgroup_width: int = 0
    max_threads_per_block: int = 0
    fp64: bool = False
    int64: bool = False
    reduction: bool = False
    scan: bool = False
    fp32_atomic: object = None
    fp64_atomic: object = None
    int32_atomic: object = None
    compiler_backend: str = "unknown"
    shared_memory_per_block: int = 0
    multiprocessor_count: int = 0


def is_hcu_caps(caps):
    return (caps.backend == "rocm" and caps.target == "hip" and caps.subgroup_width == 64
            and getattr(caps, "compiler_backend", "unknown") == "hcu")


def hcu_row_launch_size(rows, num_warps):
    """HIP requires gridDim.x * blockDim.x < 2**32. HCU uses wave64."""
    return min(rows, ((1 << 32) - 1) // (64 * num_warps))


def hcu_graph_skip_reason(alg, transpose):
    """Capture eligibility only. Eager execution and hipprof remain available."""
    alg = HCU_NON_VARIANTS.get(alg, alg)
    if transpose:
        if alg in ("csr_transpose_sharded_atomic", "csr_alpha_transpose_raw"):
            return None
        return "HCU CSR transpose rebuild requires device-dependent metadata during capture"
    if alg == "csr_alpha_merge_boundary_raw":
        return "HCU merge boundary scratch initialization is unsafe on HIP graph replay"
    if alg in ("legacy_bucket_vector", "row_split_reduce", "row_adaptive_split",
               "csr_nnz_tile_reduce", "csr_alpha_adaptive_raw", "csr_alpha_bucket_raw"):
        return "HCU row or segment plan has data-dependent sizes during capture"
    return None


def _hcu_default_warps(caps, tile_elements, preferred, legal):
    if not is_hcu_caps(caps):
        return max((w for w in legal if w <= preferred), default=min(legal))
    needed = max(1, (tile_elements + caps.subgroup_width - 1) // caps.subgroup_width)
    ceiling = min(preferred, needed)
    return min((w for w in legal if w >= ceiling), default=max(legal))


def validate_hcu_tle_resources(alg, config, caps, dtype):
    if not is_hcu_caps(caps) or alg not in ("csr_rowwindow_smem_reduce", "csr_flat_smem_atomic", "csr_merge_smem_atomic"):
        return
    elements = config.get("block_nnz", config.get("strips_per_program", 0) * config.get("events_per_strip", 0))
    compute = compute_dtype(alg, dtype)
    width = (8 if compute in ("float64", "complex128") else 4) * (2 if "complex" in compute else 1)
    required = elements * width
    if caps.shared_memory_per_block <= 0 or required > caps.shared_memory_per_block:
        raise BackendCapabilityUnavailable(
            f"{alg}: HCU LDS requires {required} bytes; reported limit {caps.shared_memory_per_block}")


def dtype_name(dtype):
    return str(dtype).removeprefix("torch.")


def set_known_backends(backends):
    """Synchronize legacy-route backend names with the shared runtime registry."""
    global BACKENDS
    normalized = tuple(dict.fromkeys(str(name) for name in backends if name))
    if not normalized:
        raise ValueError("CSR SpMV backend registry must not be empty")
    BACKENDS = normalized


def normalize_alg(alg):
    name = "auto" if alg is None else str(alg).strip().lower()
    if name == "base":
        name = "auto"
    if name not in ("auto",) + ALGORITHMS and name not in HCU_NON_VARIANTS:
        raise ValueError(
            f"unknown CSR SpMV algorithm {name!r}; expected auto or {ALGORITHMS}"
        )
    return name


def compute_dtype(alg, dtype):
    alg = HCU_NON_VARIANTS.get(alg, alg)
    name = dtype_name(dtype)
    if name in ("float16", "bfloat16"):
        return "float32"
    if name == "float32" and alg in NEW_ALGORITHMS + ("legacy_rowpar",):
        return "float64"
    return name


def nonraw_config_candidates(alg):
    if alg == "csr_owner_state_stream_atomic":
        return dict(block_nnz=(32, 64, 128), blocks_per_program=(1, 2, 4, 8),
                    owner_reuse=(False, True), flush_mode=("change", "chunk"))
    return dict(rows_per_program=(8, 16, 32), block_nnz=(64, 128, 256))


def resolve_nonraw_config(alg, caps, config=None):
    if (caps.backend not in ("cuda", "rocm") or caps.subgroup_width not in (32, 64)
            or not caps.int64 or not caps.reduction or not caps.scan
            or type(caps.max_threads_per_block) is not int or caps.max_threads_per_block <= 0):
        raise BackendCapabilityUnavailable(f"{alg}: native index/reduction/scan/launch capabilities unknown")
    warps = tuple(w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block)
    if not warps:
        raise BackendCapabilityUnavailable(f"{alg}: no legal native launch")
    cfg = (dict(block_nnz=64, blocks_per_program=4, owner_reuse=True, flush_mode="change")
           if alg == "csr_owner_state_stream_atomic" else dict(rows_per_program=8, block_nnz=128))
    cfg.update(num_warps=max((w for w in warps if w <= 2), default=min(warps)), num_stages=1)
    supplied = {} if config is None else config
    if not isinstance(supplied, dict):
        raise TypeError("non-Raw CSR configuration must be a dictionary")
    if set(supplied) - set(cfg):
        raise ValueError(f"unused {alg} config fields: {sorted(set(supplied) - set(cfg))}")
    cfg.update(supplied)
    if is_hcu_caps(caps) and "num_warps" not in supplied:
        # The default owner state/scan fits one wave64. Rowboundary carries
        # R*K state, so retain a two-wave reduction for that larger tile.
        useful = cfg["block_nnz"] if alg == "csr_owner_state_stream_atomic" else cfg["rows_per_program"] * cfg["block_nnz"]
        desired = min(2, max(1, (useful + 63) // 64))
        cfg["num_warps"] = max(w for w in warps if w <= desired)
    for key, value in cfg.items():
        if key == "owner_reuse":
            if type(value) is not bool:
                raise ValueError("owner_reuse must be boolean")
        elif key != "flush_mode" and type(value) is not int:
            raise ValueError(f"{key} must be an integer")
    for key, choices in nonraw_config_candidates(alg).items():
        if cfg[key] not in choices:
            raise ValueError(f"invalid {alg} {key}: {cfg[key]}")
    if cfg["num_warps"] not in warps or cfg["num_stages"] != 1:
        raise ValueError("invalid non-Raw CSR launch")
    return cfg, "explicit" if supplied else "hcu-wave64-nonraw-v1" if is_hcu_caps(caps) else "nonraw-conservative-v1"


def algorithm_spec(alg):
    name = normalize_alg(alg)
    if name in HCU_NON_VARIANTS:
        base = HCU_NON_VARIANTS[name]
        spec = algorithm_spec(base)
        spec.update(name=name, ops=("non",), backends=("rocm",), compiler_backend="hcu",
                    hcu_variant_base=base, transpose_strategy="unsupported",
                    runtime_process=False, runtime_process_ops=(), validation="hardware_unverified")
        if name in HCU_LOW_PRECISION:
            spec["value_dtypes"] = ("float16", "bfloat16")
            spec["compute_dtype_by_input"] = {dt: "float32" for dt in spec["value_dtypes"]}
            spec["half_output_dtypes"] = {dt: (dt, "float32") for dt in spec["value_dtypes"]}
            if name == "csr_row_register_pair_tle":
                spec["config_candidates"]["layout_mode"] = ("explicit",)
            if name != "csr_alpha_pair_raw":
                spec["execution_kernel"] = "hcu_low_pair_kernel"
        elif base in ("legacy_rowpar", "row_tile", "row_vector", "row_subgroup_stream") or name in (
                "csr_alpha_vector_wave_raw", "csr_alpha_nnz_wave_raw", "csr_alpha_nnz_batch_raw",
                "csr_row_register_tle"):
            spec["value_dtypes"] = ("float16", "bfloat16", "float32", "float64")
            spec["compute_dtype_by_input"] = {dt: compute_dtype(base, dt) for dt in spec["value_dtypes"]}
        return spec
    if name == "auto":
        raise ValueError("auto is a selection policy, not a concrete algorithm")
    new = name in NEW_ALGORITHMS
    if name in ALPHA_ALGORITHMS:
        return dict(name=name, implementation_version=2,
            ops=("trans", "conj") if name == "csr_alpha_transpose_raw" else ("non", "trans", "conj"),
            value_dtypes=VALUE_DTYPES, index_dtypes=("int32", "int64"), indptr_dtypes=("int32", "int64"),
            backends=("cuda", "rocm"), compute_dtype="input_dependent",
            compute_dtype_by_input={dt: compute_dtype(name, dt) for dt in VALUE_DTYPES},
            half_output_dtypes={dt: (dt, "float32") for dt in ("float16", "bfloat16")},
            uses_tle=True, uses_tle_raw=name in ALPHA_MODES,
            execution_kernel="alpha_raw" if name in ALPHA_MODES else "alpha_selective_tle_kernel",
            raw_mode=ALPHA_MODES.get(name), cross_call_plan_cache=False,
            runtime_process=name != "csr_alpha_transpose_raw",
            runtime_process_ops=(("non", "trans", "conj") if ALPHA_MODES.get(name) in (24, 25)
                                 else () if name == "csr_alpha_transpose_raw" else ("trans", "conj")),
            transpose_strategy="native_csr_scatter" if name == "csr_alpha_transpose_raw" else "per_run_csr_rebuild",
            capability_requirements=("int64", "reduction", "scan") + (("atomic_by_compute_dtype",) if name in ALPHA_ATOMIC else ()),
            config_candidates=alpha_config_candidates(name), validation="hardware_unverified")
    if name in NONRAW_ALGORITHMS:
        atomic = name == "csr_owner_state_stream_atomic"
        return dict(
            name=name, implementation_version=1, ops=("non", "trans", "conj"),
            value_dtypes=VALUE_DTYPES, index_dtypes=("int32", "int64"),
            indptr_dtypes=("int32", "int64"), backends=("cuda", "rocm"),
            runtime_process=True, runtime_process_ops=("trans", "conj"),
            transpose_strategy="per_run_csr_rebuild", cross_call_plan_cache=False,
            capability_requirements=("int64", "reduction", "scan") +
                (("atomic_by_compute_dtype",) if atomic else ("histogram_lowering",)),
            compute_dtype="input_dependent",
            compute_dtype_by_input={dt: compute_dtype(name, dt) for dt in VALUE_DTYPES},
            half_output_dtypes={dt: (dt, "float32") for dt in ("float16", "bfloat16")},
            config_candidates=nonraw_config_candidates(name), uses_tle=False, uses_tle_raw=False,
            execution_kernel="owner_state_stream_kernel" if atomic else "rowboundary_stream_kernel",
            validation="hardware_unverified")
    if name in PORTFOLIO_ALGORITHMS:
        return dict(
            name=name, implementation_version=1, ops=("non", "trans", "conj"),
            value_dtypes=VALUE_DTYPES, index_dtypes=("int32", "int64"),
            indptr_dtypes=("int32", "int64"), backends=("cuda", "rocm"),
            hip_compiler="hcu:0.7.1a1+hcu3.6:wave64",
            runtime_process=True, runtime_process_ops=("trans", "conj"),
            transpose_strategy="per_run_csr_rebuild", cross_call_plan_cache=False,
            capability_requirements=("int64", "reduction") + (("atomic_by_compute_dtype",)
                if name == "csr_cursor_stream_atomic" else ()),
            compute_dtype="input_dependent",
            compute_dtype_by_input={dt: compute_dtype(name, dt) for dt in VALUE_DTYPES},
            half_output_dtypes={dt: (dt, "float32") for dt in ("float16", "bfloat16")},
            config_candidates=portfolio_config_candidates(name), uses_tle=True,
            uses_tle_raw=name in PORTFOLIO_RAW_ALGORITHMS,
            execution_kernel="portfolio_storage_layout_kernel" if name == "csr_storage_layout_reduce" else "portfolio_raw_kernel",
            raw_entry=None if name == "csr_storage_layout_reduce" else "flagsparse_w1_spmv",
            raw_mode=None if name == "csr_storage_layout_reduce" else "csr_warp" if name == "csr_warp_private_reduce" else "csr_stream",
            compiler_tier="storage-layout" if name == "csr_storage_layout_reduce" else "raw-warp",
            flagtree_api="0.7-layout" if name == "csr_storage_layout_reduce" else "0.6/0.7-raw-cuda",
            validation="hardware_unverified")
    if name in ABC_ALGORITHMS:
        atomic = name in ABC_ATOMIC_ALGORITHMS
        return dict(
            name=name, implementation_version=3 if name == "csr_vector_layout_reduce" else 2 if name in (
                "csr_merge_classified_atomic", "csr_rowwindow_smem_reduce",
                "csr_flat_smem_atomic", "csr_merge_smem_atomic", "csr_static_layout_reduce",
            ) else 1,
            ops=("non", "trans", "conj"),
            value_dtypes=VALUE_DTYPES, index_dtypes=("int32", "int64"),
            indptr_dtypes=("int32", "int64"),
            backends=("cuda", "rocm"),
            hip_compiler="hcu:0.7.1a1+hcu3.6:wave64" if name in TLE_ALGORITHMS else None,
            runtime_process=True, runtime_process_ops=("trans", "conj"),
            transpose_strategy="per_run_csr_rebuild", cross_call_plan_cache=False,
            capability_requirements=("int64", "reduction") + (("atomic_by_compute_dtype",) if atomic else ()) + (("scan",) if name == "csr_merge_classified_atomic" else ()),
            compute_dtype="input_dependent",
            compute_dtype_by_input={dt: compute_dtype(name, dt) for dt in VALUE_DTYPES},
            half_output_dtypes={dt: (dt, "float32") for dt in ("float16", "bfloat16")},
            config_candidates=abc_config_candidates(name),
            uses_tle=name in TLE_ALGORITHMS,
            uses_tle_raw=False,
            compiler_tier="C" if name in ABC_C_ALGORITHMS else "B" if name in ABC_B_ALGORITHMS else "A",
            flagtree_api="0.7" if name in ABC_C_ALGORITHMS else "0.5-common" if name in ABC_B_ALGORITHMS else None,
            validation="hardware_unverified",
        )
    return {
        "name": name,
        "uses_tle": False,
        "uses_tle_raw": False,
        "implementation_version": 2 if name == "csr_nnz_local_reduce_atomic" else 1 if name in NON_ONLY_ALGORITHMS + EXPERIMENT_ALGORITHMS else IMPLEMENTATION_VERSION,
        "ops": ("non",) if name in NON_ONLY_ALGORITHMS else ("trans", "conj") if name == "csr_transpose_sharded_atomic" else ("non", "trans", "conj"),
        "value_dtypes": (("float16", "bfloat16", "float32", "float64")
                         if name in ("csr_nnz_tile_reduce", "csr_subgroup_pair_mixed") else VALUE_DTYPES),
        "index_dtypes": (
            ("int32",) if name == "legacy_bucket_vector" else ("int32", "int64")
        ),
        "indptr_dtypes": ("int32", "int64"),
        "backends": ("cuda", "rocm") if new else BACKENDS,
        "runtime_process": name not in SHORT_ROW_ALGORITHMS + ("csr_transpose_sharded_atomic",),
        "runtime_process_ops": ("non",) if name in LONGROW_ALGORITHMS + ROWQUEUE_ALGORITHMS + COOPERATIVE_ALGORITHMS + THREE_TIER_ALGORITHMS else () if name in SHORT_ROW_ALGORITHMS + ("csr_transpose_sharded_atomic",) else (
            ("non", "trans", "conj")
            if name
            in ("row_split_reduce", "row_adaptive_split", "legacy_bucket_vector", "csr_nnz_tile_reduce")
            else ("trans", "conj")
        ),
        "transpose_strategy": "unsupported" if name in NON_ONLY_ALGORITHMS else "native_csr_sharded_scatter" if name == "csr_transpose_sharded_atomic" else "per_run_csr_rebuild",
        "cross_call_plan_cache": False,
        "capability_requirements": ("int64", "reduction", "scan", "int32_atomic") if name in ROWQUEUE_ALGORITHMS + COOPERATIVE_ALGORITHMS + THREE_TIER_ALGORITHMS else ("int64", "reduction", "scan", "int32_atomic", "atomic_by_compute_dtype") if name in LONGROW_ALGORITHMS else ("int64", "reduction", "scan", "atomic_by_compute_dtype") if name in ("csr_nnz_local_reduce_atomic", "csr_merge_event_atomic") else ("int64", "reduction", "atomic_by_compute_dtype") if name == "csr_transpose_sharded_atomic" else ("int64", "reduction", "scan") if name in ("csr_rowgroup_stream_reduce", "csr_row_refill_reduce") else ("int64", "reduction") if new else (),
        "compute_dtype": "input_dependent",
        "compute_dtype_by_input": {dt: compute_dtype(name, dt) for dt in VALUE_DTYPES},
        "half_output_dtypes": {
            dt: (dt, "float32")
            for dt in ("float16", "bfloat16")
        },
        "config_candidates": ({"window_rows": (16, 32, 64, 128), "rows_per_group": (4, 8, 16),
                               "lanes_per_row": (4, 8, 16, 32, 64), "row_order": ("original", "length_desc")}
                              if name == "csr_window_grouped_reduce" else
                              {"strips_per_program": (32, 64, 128), "events_per_strip": (2, 4, 8)}
                              if name == "csr_merge_event_atomic" else {"long_schedule": ("static", "ticket"), "ticket_batch": (1, 4),
                               "long_worker_programs": (0, 256, 512, 1024, 2048),
                               "medium_grid_blocks": (512, 1024), "cooperative_parts": (4, 8, 16)}
                              if name == "csr_three_tier_ticket_reduce" else
                              {"medium_grid_blocks": (256, 512, 1024),
                               "long_grid_blocks": (64, 128, 256), "cooperative_parts": (1, 4, 8, 16),
                               "short_row_threshold": (32, 64, 128), "long_row_threshold": (512, 1024, 2048)}
                              if name in ("csr_three_tier_bounded_reduce", "csr_three_tier_fused_static_reduce") else
                              {"rows_per_program": (64, 128), "short_row_threshold": (16, 32, 64),
                               "long_row_threshold": (128, 256, 512, 1024), "cooperative_parts": (1, 2, 4, 8)}
                              if name in THREE_TIER_ALGORITHMS else {"long_row_threshold": (256, 512, 1024, 2048, 4096),
                               "cooperative_parts": (1, 2, 4, 8, 16), "grid_blocks": (64, 128, 256),
                               "block_nnz": (64, 128, 256)} if name in COOPERATIVE_ALGORITHMS else
                              {"rows_per_program": (32, 64, 128), "short_row_threshold": (0, 8, 16, 32, 64, 128, 256),
                               "block_nnz": (64, 128, 256), "grid_blocks": (128, 256, 512, 1024)}
                              if name == "csr_short_rowqueue_strided_vector" else
                              {"rows_per_program": (32, 64, 128), "short_row_threshold": (0, 8, 16, 32, 64, 128, 256),
                               "block_nnz": (64, 128, 256)} if name in ROWQUEUE_ALGORITHMS else
                              {"block_nnz": (128, 256, 512, 1024), "owner_search": ("bounded", "full"),
                               "single_row_fastpath": (True, False), "atomic_mode": ("boundary", "all")}
                              if name == "csr_nnz_local_reduce_atomic" else {"rows_per_program": (32, 64, 128), "scalar_steps": (0, 4, 8, 16, 32),
                               "block_nnz": (8, 16, 32, 64)} if name == "csr_row_scalar_tail_reduce" else
                              {"rows_per_program": (32, 64, 128)} if name in ("csr_row_scalar_strip", "csr_row_scalar_bound") else
                              {"rows_per_program": (4, 8, 16), "block_nnz": (8, 16, 32, 64)} if name == "csr_row_static_tile" else
                              {"rows_per_program": (8, 16, 32), "block_nnz": (64, 128, 256)}
                              if name == "csr_rowgroup_stream_reduce" else {"prefetch_chunks": (1, 2), "lanes_per_row": (2, 4, 8, 16, 32, 64), "row_tiles_per_program": (1, 2, 4, 8)}
                              if name == "csr_subgroup_pair_mixed" else {"lanes_per_row": (2, 4, 8, 16, 32, 64),
                               "row_tiles_per_program": (1, 2, 4, 8)}
                              if name == "row_subgroup_stream" else {"plan_mode": ("compact", "fixed")}
                              if name == "csr_nnz_tile_reduce" else {}),
    }


def list_algorithms(op=None, dtype=None, backend=None, *, hcu=False):
    if backend is not None and backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}")
    result = []
    names = ALGORITHMS + tuple(HCU_NON_VARIANTS) if hcu and backend in (None, "rocm") else ALGORITHMS
    for name in names:
        spec = algorithm_spec(name)
        if op is not None and op not in spec["ops"]:
            continue
        if dtype is not None and dtype_name(dtype) not in spec["value_dtypes"]:
            continue
        if backend is not None and backend not in spec["backends"]:
            continue
        result.append(name)
    return tuple(result)


def validate_support(alg, op, dtype, indices_dtype, indptr_dtype, caps):
    spec = algorithm_spec(alg)
    if alg in HCU_NON_VARIANTS:
        if not is_hcu_caps(caps):
            raise BackendCapabilityUnavailable(f"{alg} requires the HCU HIP wave64 compiler")
        if op != "non" or dtype_name(dtype) not in spec["value_dtypes"]:
            raise NotImplementedError(f"{alg} does not support {op}/{dtype_name(dtype)}")
        if not caps.int64 or not caps.reduction or (compute_dtype(alg, dtype) == "float64" and not caps.fp64):
            raise BackendCapabilityUnavailable(f"{alg}: required arithmetic capabilities unavailable")
        alg = HCU_NON_VARIANTS[alg]
    if alg in ALPHA_ALGORITHMS:
        if not caps.scan:
            raise BackendCapabilityUnavailable(f"{alg}: scan capability required")
        if alg in ALPHA_ATOMIC:
            feature = "fp64_atomic" if compute_dtype(alg, dtype) in ("float64", "complex128") else "fp32_atomic"
            if getattr(caps, feature) is not True:
                raise BackendCapabilityUnavailable(f"{alg}: {feature} required")
    if alg in ("csr_rowgroup_stream_reduce", "csr_row_refill_reduce", "csr_nnz_local_reduce_atomic", "csr_merge_event_atomic", "csr_merge_classified_atomic") + NONRAW_ALGORITHMS and not caps.scan:
        raise BackendCapabilityUnavailable("rowgroup reduction requires scan capability")
    if alg in ("csr_transpose_sharded_atomic", "csr_nnz_local_reduce_atomic", "csr_merge_event_atomic", "csr_cursor_stream_atomic", "csr_owner_state_stream_atomic") + LONGROW_ALGORITHMS + ABC_ATOMIC_ALGORITHMS:
        feature = "fp64_atomic" if compute_dtype(alg, dtype) in ("float64", "complex128") else "fp32_atomic"
        if getattr(caps, feature) is not True:
            raise BackendCapabilityUnavailable(f"{alg} requires known {feature} capability")
    if alg in LONGROW_ALGORITHMS + ROWQUEUE_ALGORITHMS + COOPERATIVE_ALGORITHMS + THREE_TIER_ALGORITHMS and (caps.int32_atomic is not True or not caps.scan):
        raise BackendCapabilityUnavailable("long-row queue requires known integer atomic and scan capabilities")
    for value, key in (
        (op, "ops"),
        (dtype_name(dtype), "value_dtypes"),
        (dtype_name(indices_dtype), "index_dtypes"),
        (dtype_name(indptr_dtype), "indptr_dtypes"),
        (caps.backend, "backends"),
    ):
        if value not in spec[key]:
            raise NotImplementedError(f"CSR SpMV {alg} does not support {key}={value}")
    if alg in NEW_ALGORITHMS and not (
        caps.int64
        and caps.reduction
        and caps.subgroup_width in (32, 64)
        and caps.max_threads_per_block > 0
    ):
        raise BackendCapabilityUnavailable(
            f"CSR SpMV {alg}: unverified capabilities for {caps.backend}/{caps.arch}"
        )
    if (
        alg in NEW_ALGORITHMS
        and compute_dtype(alg, dtype) in ("float64", "complex128")
        and not caps.fp64
    ):
        raise BackendCapabilityUnavailable(
            f"CSR SpMV {alg}: FP64 capability required for {dtype}"
        )


def _defaults(caps):
    return {
        "short_row_threshold": 32,
        "split_row_threshold": 1024,
        "process": {"block_size": 256, "num_warps": 4},
        "row_tile": {
            "rows_per_program": 2 * caps.subgroup_width // 8,
            "lanes_per_row": 8,
            "num_warps": 2,
            "loop_num_stages": 1,
        },
        "row_subgroup_stream": {
            "rows_per_program": 2 * caps.subgroup_width // 8,
            "lanes_per_row": 8, "num_warps": 2,
            "row_tiles_per_program": 4, "loop_num_stages": 1,
        },
        "row_vector": {"block_nnz": 128, "num_warps": 2, "loop_num_stages": 1},
        "row_split_reduce": {
            "segment_nnz": 1024,
            "block_nnz": 128,
            "num_warps": 2,
            "reduce_block_size": 256,
            "reduce_num_warps": 4,
            "loop_num_stages": 1,
        },
    }


# Architecture-specific overrides may be added only with a recorded benchmark.
# On gfx936, 64 independent rows in a single wave hide FP64 reduction latency
# better than the conservative 16-row/two-wave default on the delivery corpus.
ARCH_PROFILES = {
    ("rocm", "gfx936"): {
        "row_tile": {"rows_per_program": 64, "num_warps": 1},
    },
}


def has_gfx936_profile(caps):
    """A measured wave64 profile must not leak to other HIP architectures."""
    return (caps.backend == "rocm" and caps.target == "hip"
            and caps.arch.split(":", 1)[0] == "gfx936" and caps.subgroup_width == 64)


def select_auto_algorithm(caps, *, mean_row_nnz, transpose, legacy_default,
                          explicit_config=False):
    """Shape-only HIP policy; generic wave profiles still need device tuning.

    Wide rows get a single-wave row reduction, avoiding the cross-wave
    reduction and the shared loop bound of a multirow tile.  Keep the measured
    gfx936 selection and transpose route unchanged.  An explicit config uses
    the established row_tile route so that its meaning is not shape dependent.
    """
    if caps.backend != "rocm":
        return legacy_default
    if (caps.target == "hip" and caps.subgroup_width in (32, 64)
            and not has_gfx936_profile(caps) and not explicit_config
            and not transpose and mean_row_nnz >= caps.subgroup_width):
        return "row_vector"
    return "row_tile"


def hip_row_tile_uses_int32_positions(*, rows, nnz, max_row_nnz, indptr_dtype,
                                     rows_per_program, lanes_per_row):
    """Prove signed position arithmetic safe, including masked tile tails.

    This does not downcast user indices.  int64 row pointers retain an int64
    kernel path; int32 pointers may use int32 induction for every value dtype.
    """
    limit = (1 << 31) - 1
    # All rows share the tile's longest loop. A short row starting near NNZ
    # still computes masked offsets through that longest row's entire length.
    return (dtype_name(indptr_dtype) == "int32" and rows >= 0 and nnz >= 0 and max_row_nnz >= 0
            and rows + rows_per_program <= limit
            and nnz + max_row_nnz + lanes_per_row <= limit)


def hip_row_tile_fixed_steps(caps, *, dtype, max_row_nnz, mean_row_nnz, lanes_per_row):
    """Share the measured gfx936 loop bound with direct benchmark launches."""
    if not has_gfx936_profile(caps):
        return 0
    name = dtype_name(dtype)
    if ((name == "float32" and max_row_nnz <= 32
            and (max_row_nnz <= lanes_per_row or max_row_nnz > 24))
            or (name == "float64" and mean_row_nnz > 7 and max_row_nnz <= 32)):
        return (max_row_nnz + lanes_per_row - 1) // lanes_per_row
    return 0


def _merge(base, overrides):
    if not isinstance(overrides, dict):
        raise TypeError("CSR SpMV config must be a dictionary")
    for key, value in overrides.items():
        if key not in base:
            raise ValueError(f"unknown CSR SpMV config field {key!r}")
        if isinstance(base[key], dict):
            _merge(base[key], value)
        else:
            if key == "plan_mode":
                if value not in ("compact", "fixed"):
                    raise ValueError("plan_mode must be compact or fixed")
            elif isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"config {key} must be an integer")
            base[key] = value


def _validate_config(resolved, caps):
    if (
        resolved["short_row_threshold"] < 0
        or resolved["split_row_threshold"] <= resolved["short_row_threshold"]
    ):
        raise ValueError("require 0 <= short_row_threshold < split_row_threshold")
    for section in ("row_tile", "row_vector", "row_subgroup_stream", "row_split_reduce", "process"):
        for key, value in resolved[section].items():
            if value <= 0:
                raise ValueError(f"{section}.{key} must be positive")
            if key != "loop_num_stages" and value & (value - 1):
                raise ValueError(f"{section}.{key} must be a power of two")
            if key.endswith("num_warps"):
                if (
                    value not in (1, 2, 4, 8, 16, 32)
                    or value * caps.subgroup_width > caps.max_threads_per_block
                ):
                    raise ValueError(f"{section}.{key} exceeds backend launch limits")
                if caps.backend == "rocm" and value > 8:
                    raise ValueError("ROCm CSR SpMV profile limits num_warps to 8")
    tile = resolved["row_tile"]
    if tile["lanes_per_row"] > caps.subgroup_width:
        raise ValueError("lanes_per_row exceeds subgroup width")
    if tile["rows_per_program"] * tile["lanes_per_row"] > 65536:
        raise ValueError("row_tile exceeds the supported tile size")
    stream = resolved["row_subgroup_stream"]
    if stream["lanes_per_row"] > caps.subgroup_width:
        raise ValueError("row_subgroup_stream lanes_per_row exceeds subgroup width")
    if stream["rows_per_program"] * stream["lanes_per_row"] > 65536:
        raise ValueError("row_subgroup_stream exceeds the supported tile size")
    if "csr_subgroup_pair_mixed" in resolved:
        pair = resolved["csr_subgroup_pair_mixed"]
        if pair["prefetch_chunks"] not in (1, 2):
            raise ValueError("prefetch_chunks must be 1 or 2")
        if pair["loop_num_stages"] != 1 or pair["row_tiles_per_program"] not in (1, 2, 4, 8):
            raise ValueError("mixed subgroup requires stage=1 and 1/2/4/8 row tiles")
        for key, value in pair.items():
            if type(value) is not int or value <= 0 or value & (value - 1):
                raise ValueError(f"invalid mixed subgroup {key}")
        if (pair["lanes_per_row"] > caps.subgroup_width or
                pair["rows_per_program"] * pair["lanes_per_row"] > 65536 or
                pair["num_warps"] not in (1, 2, 4, 8) or
                pair["num_warps"] * caps.subgroup_width > caps.max_threads_per_block):
            raise ValueError("mixed subgroup exceeds target launch/tile limits")
    split = resolved["row_split_reduce"]
    if split["reduce_block_size"] < 2:
        raise ValueError("reduce_block_size must be >= 2 to make reduction progress")
    if (
        max(
            split["block_nnz"],
            split["reduce_block_size"],
            resolved["row_vector"]["block_nnz"],
            resolved["process"]["block_size"],
        )
        > 65536
    ):
        raise ValueError("block size exceeds the supported tile size")


def short_rowqueue_capacity(rows, nnz, config):
    """Every queued row owns at least S+1 NNZ; no GPU count readback needed."""
    if type(rows) is not int or type(nnz) is not int or rows < 0 or nnz < 0:
        raise ValueError("row-queue dimensions must be nonnegative integers")
    capacity = min(rows, nnz // (config["short_row_threshold"] + 1))
    if capacity > 2**31 - 1:
        raise ValueError("row-queue count exceeds the supported int32 counter range")
    descriptor_bytes = capacity * 8 + 4
    if descriptor_bytes > config["workspace_limit_bytes"]:
        raise ValueError(f"row-queue workspace requires {descriptor_bytes} bytes")
    return dict(row_queue_capacity=capacity, descriptor_peak_bytes=descriptor_bytes,
                numeric_workspace_bytes=0, workspace_peak_bytes=descriptor_bytes)


def cooperative_queue_capacity(rows, nnz, config, dtype):
    """Bound row IDs and fixed partial slots from dimensions, without device reads."""
    if type(rows) is not int or type(nnz) is not int or rows < 0 or nnz < 0:
        raise ValueError("cooperative queue dimensions must be nonnegative integers")
    capacity = min(rows, nnz // (config["long_row_threshold"] + 1))
    if capacity > 2**31 - 1:
        raise ValueError("cooperative queue count exceeds the supported int32 counter range")
    dt = dtype_name(dtype)
    if dt not in VALUE_DTYPES:
        raise ValueError(f"unsupported cooperative dtype {dt}")
    component_bytes = 8 if dt in ("float32", "float64", "complex128") else 4
    components = 2 if dt.startswith("complex") else 1
    slots = capacity * config["cooperative_parts"]
    numeric = slots * components * component_bytes
    descriptors = capacity * 8 + 4
    if numeric + descriptors > config["workspace_limit_bytes"]:
        raise ValueError(f"cooperative workspace requires {numeric + descriptors} bytes")
    return dict(row_queue_capacity=capacity, partial_slot_capacity=slots,
                numeric_workspace_bytes=numeric, descriptor_peak_bytes=descriptors,
                workspace_peak_bytes=numeric + descriptors)


def three_tier_queue_capacity(rows, nnz, config, dtype):
    """Conservative capacities, without reading either GPU queue count."""
    if any(type(v) is not int or v < 0 for v in (rows, nnz)):
        raise ValueError("three-tier queue dimensions must be nonnegative integers")
    medium = min(rows, nnz // (config["short_row_threshold"] + 1))
    long = min(rows, nnz // (config["long_row_threshold"] + 1))
    if max(medium, long) > 2**31 - 1:
        raise ValueError("three-tier queue count exceeds the supported int32 counter range")
    dt = dtype_name(dtype)
    if dt not in VALUE_DTYPES:
        raise ValueError(f"unsupported three-tier dtype {dt}")
    component_bytes = 8 if dt in ("float32", "float64", "complex128") else 4
    components = 2 if dt.startswith("complex") else 1
    slots = long * config["cooperative_parts"]
    numeric = slots * component_bytes * components
    descriptors = 8 + 8 * (medium + long)
    if numeric + descriptors > config["workspace_limit_bytes"]:
        raise ValueError(f"three-tier workspace requires {numeric + descriptors} bytes")
    return dict(medium_queue_capacity=medium, long_queue_capacity=long,
                partial_slot_capacity=slots, numeric_workspace_bytes=numeric,
                descriptor_peak_bytes=descriptors, workspace_peak_bytes=numeric + descriptors)


def ticket_counter_bound(task_capacity, workers, batch):
    """Int32 fetch-add bound, including padding and each worker's exit claim."""
    if (any(type(v) is not int for v in (task_capacity, workers, batch)) or
            task_capacity < 0 or workers < 0 or workers > task_capacity or
            batch not in (1, 4) or (task_capacity > 0 and workers == 0)):
        raise ValueError("invalid ticket task capacity/workers/batch")
    bound = 0 if task_capacity <= workers else batch * (
        (task_capacity - workers + batch - 1) // batch + workers)
    if bound > 2**31 - 1:
        raise ValueError("ticket counter including exit claims exceeds int32 range")
    return bound


def ticket_queue_capacity(rows, nnz, config, dtype):
    stats = three_tier_queue_capacity(rows, nnz, config, dtype)
    tasks = stats["long_queue_capacity"] * config["cooperative_parts"]
    requested = config["long_worker_programs"]
    workers = (min(tasks, requested) if requested else
               min(stats["long_queue_capacity"], config["long_grid_blocks"]) * config["cooperative_parts"])
    bound = ticket_counter_bound(tasks, workers, config["ticket_batch"]) if config["long_schedule"] == "ticket" else 0
    stats["descriptor_peak_bytes"] += 4
    stats["workspace_peak_bytes"] += 4
    if stats["workspace_peak_bytes"] > config["workspace_limit_bytes"]:
        raise ValueError(f"ticket workspace requires {stats['workspace_peak_bytes']} bytes")
    stats.update(task_capacity=tasks, long_worker_programs=workers,
                 long_worker_limit=requested, ticket_counter_max_bound=bound,
                 ticket_counter_dtype="int32")
    return stats


def fused_static_queue_capacity(rows, nnz, config, dtype):
    """Keep the static control's three counter slots; the third remains unused."""
    stats = three_tier_queue_capacity(rows, nnz, config, dtype)
    stats["descriptor_peak_bytes"] += 4
    stats["workspace_peak_bytes"] += 4
    if stats["workspace_peak_bytes"] > config["workspace_limit_bytes"]:
        raise ValueError(f"fused static workspace requires {stats['workspace_peak_bytes']} bytes")
    medium = min(stats["medium_queue_capacity"], config["medium_grid_blocks"])
    workers = min(stats["long_queue_capacity"], config["long_grid_blocks"]) * config["cooperative_parts"]
    stats.update(long_worker_programs=workers, consumer_grid_blocks=medium + workers)
    return stats


def alpha_config_candidates(alg):
    mode = ALPHA_MODES.get(alg, 19)
    candidates = dict(num_warps=(1, 2, 4, 8), num_stages=(1,))
    if mode == 16:
        candidates.update(unroll=(1, 2, 4, 8))
    elif mode in (17, 18, 26):
        candidates.update(lanes_per_row=(0, 2, 4, 8, 16, 32, 64), aligned=(False, True))
        if mode == 26:
            candidates["lanes_per_row"] = (0, 1, 2, 4, 8, 16, 32, 64)
        if mode == 18:
            candidates.update(grid_blocks=(32, 64, 128, 256))
    elif mode == 19:
        candidates.update(nnz_per_warp=(128, 256, 512, 1024),
                          search_mode=("upper_bound", "predictive"), flush_mode=("all", "selective"))
        if alg == ALPHA_TLE_ALGORITHM:
            candidates.update(layout_mode=("compiler", "explicit"))
    elif mode in (20, 21):
        candidates.update(events_per_thread=(4, 8, 16))
    elif mode in (22, 23, 24):
        candidates.update(block_nnz=(128, 256, 512, 1024), lanes_per_row=(1, 2, 4, 8),
                          reducer=("direct", "vector", "coalesced"))
        if mode != 23:
            candidates.update(rows_per_window=(8, 16, 32, 64, 128))
    elif mode == 25:
        candidates.update(short_threshold=(2, 4, 8), long_threshold=(256, 512, 1024),
                          lanes_per_row=(2, 4, 8, 16, 32, 64), segment_nnz=(256, 512, 1024))
    return candidates


def hcu_alpha_resources(alg, config, caps):
    """Bound the HCU Raw arena across all component types and live phases.

    Merge stages 16-byte values, 8-byte columns and (tile+2) row pointers.
    Boundary export reuses that arena for two (int64, complex128) records
    per thread. Product/compaction phases need at most 16*(tile+threads).
    Taking the maximum is safe because these phases do not overlap.
    """
    if not is_hcu_caps(caps) or alg not in ALPHA_MODES:
        raise ValueError("HCU Alpha Raw resources require an HCU Raw algorithm")
    threads = caps.subgroup_width * config["num_warps"]
    tile = max(threads, config.get("block_nnz", 0),
               threads * config.get("events_per_thread", 1))
    return dict(tile_capacity=tile, scratch_bytes=max(32 * tile + 16, 48 * threads))


def hcu_alpha_vector_width(nnz, rows):
    """Match alpha_width in the HCU source, including half-wave rows."""
    mean = nnz // max(rows, 1)
    return next((v for bound, v in ((4, 2), (8, 4), (16, 8), (32, 16), (64, 32))
                 if mean < bound), 64)


def hcu_row_geometry(route, config, maximum):
    """Return an explicit wave64 tile or decline an unbounded specialization."""
    if route == "csr_row_vector_packed":
        # Instead of one 128-thread program per short row, pack whole rows
        # into a wave. A longer row must never be truncated.
        if maximum > 64:
            return None
        v = max(2, 1 << (max(1, maximum) - 1).bit_length())
        return (128 // v, v, 1, 2)
    if route in ("csr_row_subgroup_dual", "csr_row_tile_dual"):
        section = config[HCU_NON_VARIANTS[route]]
        v = section["lanes_per_row"]
        steps = max(1, (maximum + v - 1) // v)
        if steps > 4:
            return None
        # Tile keeps the tuned parent geometry. Subgroup removes the serial
        # loop over row groups and spreads the work across independent CTAs.
        if route == "csr_row_tile_dual":
            return (section["rows_per_program"], v, steps, section["num_warps"])
        return (128 // v, v, steps, 2)
    return None


def hcu_low_tile(rows, nnz, maximum, indptr_dtype, *, register, override=None):
    """Plan FP32 register work for half inputs. Zero steps means a CTA-local bound."""
    mean = nnz / max(1, rows)
    if override is not None:
        r = override["rows_per_group" if register else "rows_per_program"]
        v, waves = override["lanes_per_row"], override["num_warps"]
    else:
        # Pack uniform short rows. Limit the rows stalled behind one long tail.
        v = 4 if maximum <= 8 else 8 if maximum <= 16 else 16
        if 16 < maximum <= 64 and mean < 21:
            # Most medium rows finish within two or three eight-wide chunks.
            v = 8
        elif maximum > 64 and mean >= 24:
            v = 32
        elif maximum > 64 and mean < 5:
            v = 4
        waves = 2 if maximum <= 4 * v else 1
        per_lane = 4 if maximum <= 8 else 2 if maximum <= 4 * v else 1
        r = waves * 64 // v * per_lane
        if register:
            # A complete wave per group of short rows. Keep explicit layouts
            # within the ABC configuration domain, including round trips.
            r = min(16, max(4, r))
            waves = min(2, r * v // 64)
    steps = max(1, (maximum + v - 1) // v)
    narrow = hip_row_tile_uses_int32_positions(
        rows=rows, nnz=nnz, max_row_nnz=maximum, indptr_dtype=indptr_dtype,
        rows_per_program=r, lanes_per_row=2 * v)
    # On very short rows even a single global outlier can double the number
    # of masked gathers. Plain Triton has a cheap tile-local maximum. For
    # explicit TLE layouts the scalar bound costs R+1 additional loads.
    fixed = steps <= (4 if register else 2)
    if not register and steps == 2 and mean <= v:
        fixed = False
    return r, v, steps if fixed else 0, narrow, waves


def hcu_register_tile(config, maximum, rows, nnz, half):
    """One FP32 accumulator per short-row lane, two independent rows for half inputs."""
    v = config["lanes_per_row"]
    r = config["rows_per_group"] * (2 if half else 1)
    steps = max(1, (maximum + v - 1) // v)
    if config["layout_mode"] != "explicit" or steps > 4:
        return None
    # Include masked tail row IDs, row+1, and all unrolled positions.
    return r, v, steps, max(rows + r, nnz + steps * v) <= (1 << 31) - 1


def hcu_non_raw_constants(alg, config, nnz, rows):
    """Specialize only single-launch Non families. Partition width can be local."""
    mode = ALPHA_MODES[alg]
    if mode == 16:
        q = config["unroll"]
    elif mode == 17:
        q = config["lanes_per_row"] or hcu_alpha_vector_width(nnz, rows)
    elif mode == 18:
        q = config["lanes_per_row"]
    elif mode == 21:
        q = config["events_per_thread"]
    elif mode == 22:
        q = config["block_nnz"]
    else:
        return {}
    return dict(non_mode=mode, non_q=q)


def resolve_alpha_config(alg, caps, config=None):
    if not ((caps.backend == "cuda" and caps.subgroup_width == 32) or is_hcu_caps(caps)):
        raise BackendCapabilityUnavailable("Alpha Raw/TLE requires reviewed CUDA or HCU target")
    supplied = {} if config is None else config
    if not isinstance(supplied, dict):
        raise TypeError("Alpha CSR config must be a dictionary")
    mode = ALPHA_MODES.get(alg, 19)
    cfg = dict(num_warps=4, num_stages=1, workspace_limit_bytes=268435456)
    if mode == 16:
        cfg.update(unroll=4)
    elif mode in (17, 18, 26):
        cfg.update(lanes_per_row=0, aligned=True)
        if mode == 26:
            cfg.update(lanes_per_row=1, aligned=False)
        if mode == 18:
            cfg.update(grid_blocks=128)
    elif mode == 19:
        cfg.update(nnz_per_warp=256, search_mode="predictive", flush_mode="selective")
        if alg == ALPHA_TLE_ALGORITHM:
            cfg.update(layout_mode="explicit")
    elif mode in (20, 21):
        cfg.update(events_per_thread=8)
    elif mode in (22, 23, 24):
        cfg.update(block_nnz=256, lanes_per_row=4, reducer="vector")
        if mode != 23:
            cfg.update(rows_per_window=16 if mode == 22 else 128)
    else:
        cfg.update(short_threshold=2, long_threshold=1024, lanes_per_row=8, segment_nnz=1024)
    legal = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
    if not legal:
        raise BackendCapabilityUnavailable("no legal Alpha CSR launch")
    cfg["num_warps"] = max((w for w in legal if w <= 4), default=min(legal))
    if mode in (20, 21):
        cfg["num_warps"] = max(w for w in legal if w * caps.subgroup_width * cfg["events_per_thread"] <= 1024)
    if is_hcu_caps(caps):
        # Start with 128 physical threads, not CUDA's four warp count.
        # These are correctness-first candidates, not measured winners.
        cfg["num_warps"] = max((w for w in legal if w * 64 <= 128), default=min(legal))
        if mode in (20, 21):
            cfg["events_per_thread"] = 4
        if mode == 18 and caps.multiprocessor_count > 0:
            cfg["grid_blocks"] = min((32, 64, 128, 256),
                                     key=lambda n: abs(n - 2 * caps.multiprocessor_count))
    if set(supplied) - set(cfg):
        raise ValueError(f"unused {alg} config fields: {sorted(set(supplied) - set(cfg))}")
    cfg.update(supplied)
    for key, options in alpha_config_candidates(alg).items():
        value = cfg[key]
        if value not in options or (isinstance(options[0], int) and not isinstance(options[0], bool) and type(value) is not int):
            raise ValueError(f"invalid {alg} {key}: {value}")
    if "aligned" in cfg and type(cfg["aligned"]) is not bool:
        raise ValueError("aligned must be boolean")
    if cfg["num_warps"] not in legal or type(cfg["workspace_limit_bytes"]) is not int or cfg["workspace_limit_bytes"] <= 0:
        raise ValueError("invalid Alpha launch/workspace")
    if cfg.get("lanes_per_row", 0) > caps.subgroup_width:
        raise ValueError("lanes_per_row exceeds physical subgroup")
    if mode in (20, 21) and cfg["num_warps"] * caps.subgroup_width * cfg["events_per_thread"] > 1024:
        raise ValueError("merge event tile exceeds shared staging capacity")
    if mode == 22 and cfg["rows_per_window"] * (1 if cfg["reducer"] == "direct" else cfg["lanes_per_row"]) > cfg["num_warps"] * caps.subgroup_width:
        raise ValueError("line window exceeds resident consumer capacity")
    if is_hcu_caps(caps) and mode in (20, 21, 22, 23, 24, 25):
        if caps.shared_memory_per_block <= 0:
            raise BackendCapabilityUnavailable("unknown HCU LDS capacity")
        needed = hcu_alpha_resources(alg, cfg, caps)["scratch_bytes"]
        if needed > caps.shared_memory_per_block:
            raise BackendCapabilityUnavailable(f"{alg}: insufficient declared LDS for {needed} bytes")
    source = "hcu-wave64-alpha-unverified-v1" if is_hcu_caps(caps) else "alpha-conservative-unverified-v1"
    return cfg, "explicit" if supplied else source


def resolve_config(alg, caps, config=None, *, return_rejections=False, mean_row_nnz=0):
    if alg in HCU_NON_VARIANTS:
        if not is_hcu_caps(caps):
            raise BackendCapabilityUnavailable(f"{alg} requires the HCU HIP wave64 compiler")
        alg = HCU_NON_VARIANTS[alg]
    if alg in ALPHA_ALGORITHMS:
        actual, source = resolve_alpha_config(alg, caps, config)
        return (actual, source, []) if return_rejections else (actual, source)
    if alg in NONRAW_ALGORITHMS:
        actual, source = resolve_nonraw_config(alg, caps, config)
        return (actual, source, []) if return_rejections else (actual, source)
    if alg in PORTFOLIO_ALGORITHMS:
        actual, source = resolve_portfolio_config(alg, caps, config)
        return (actual, source, []) if return_rejections else (actual, source)
    if config is not None and not isinstance(config, dict):
        raise TypeError("CSR SpMV config must be a dictionary")
    if alg in ABC_ALGORITHMS:
        cfg, source = resolve_abc_config(alg, caps, config)
        return (cfg, source, []) if return_rejections else (cfg, source)
    if alg in EXPERIMENT_ALGORITHMS:
        if (caps.backend not in ("cuda", "rocm") or caps.subgroup_width not in (32, 64)
                or not caps.int64 or not caps.reduction
                or type(caps.max_threads_per_block) is not int or caps.max_threads_per_block <= 0):
            raise BackendCapabilityUnavailable("window/merge launch capabilities unknown")
        warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
        if not warps:
            raise BackendCapabilityUnavailable("no legal window/merge launch")
        window = alg == "csr_window_grouped_reduce"
        cfg = (dict(window_rows=64, rows_per_group=8, lanes_per_row=8, row_order="length_desc")
               if window else dict(strips_per_program=64, events_per_strip=4, workspace_limit_bytes=268435456))
        desired = 2 if window else 4
        if is_hcu_caps(caps):
            # Window rows occupy R*V lanes; merge strips each own a scalar
            # event cursor. Match those axes, not the CUDA warp count.
            desired = _hcu_default_warps(caps, 64, desired, warps)
        cfg.update(num_warps=max((w for w in warps if w <= desired), default=min(warps)), num_stages=1)
        supplied = {} if config is None else config
        if not isinstance(supplied, dict):
            raise TypeError("window/merge config must be a dictionary")
        if set(supplied) - set(cfg):
            raise ValueError(f"unused {alg} config fields: {sorted(set(supplied) - set(cfg))}")
        cfg.update(supplied)
        if any(type(v) is not int for k, v in cfg.items() if k != "row_order"):
            raise ValueError("window/merge dimensions must be integers")
        if cfg["num_warps"] not in warps or cfg["num_stages"] != 1:
            raise ValueError("invalid window/merge launch")
        if window:
            if (cfg["window_rows"] not in (16, 32, 64, 128) or cfg["rows_per_group"] not in (4, 8, 16)
                    or cfg["lanes_per_row"] not in (4, 8, 16, 32, 64)
                    or cfg["lanes_per_row"] > caps.subgroup_width
                    or cfg["row_order"] not in ("original", "length_desc")):
                raise ValueError("invalid window grouping configuration")
        elif (cfg["strips_per_program"] not in (32, 64, 128) or cfg["events_per_strip"] not in (2, 4, 8)
              or cfg["workspace_limit_bytes"] <= 0):
            raise ValueError("invalid merge event configuration")
        result = (cfg, "explicit" if supplied else "window-merge-conservative-v1")
        return result + ([],) if return_rejections else result
    if alg == "csr_three_tier_fused_static_reduce":
        cfg, _, rejected = resolve_config("csr_three_tier_bounded_reduce", caps, config, return_rejections=True)
        result = (cfg, "explicit" if config else "three-tier-fused-static-conservative-v1")
        return result + (rejected,) if return_rejections else result
    if alg == "csr_three_tier_ticket_reduce":
        supplied = dict(config or {})
        schedule = supplied.pop("long_schedule", "ticket")
        batch = supplied.pop("ticket_batch", 1)
        workers = supplied.pop("long_worker_programs", 0)
        if (schedule not in ("static", "ticket") or type(batch) is not int or batch not in (1, 4)
                or type(workers) is not int or workers not in (0, 32, 64, 128, 256, 512, 1024, 2048, 4096)
                or (schedule == "static" and batch != 1)):
            raise ValueError("invalid ticket schedule/batch/worker configuration")
        cfg, _, rejected = resolve_config("csr_three_tier_bounded_reduce", caps, supplied, return_rejections=True)
        cfg.update(long_schedule=schedule, ticket_batch=batch, long_worker_programs=workers)
        result = (cfg, "explicit" if config else "three-tier-ticket-conservative-v1")
        return result + (rejected,) if return_rejections else result
    if alg in THREE_TIER_ALGORITHMS:
        if (caps.backend not in ("cuda", "rocm") or caps.subgroup_width not in (32, 64)
                or not caps.scan or caps.int32_atomic is not True):
            raise BackendCapabilityUnavailable("three-tier queue requires known scan/integer-atomic/launch capabilities")
        warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
        if not warps:
            raise BackendCapabilityUnavailable("no legal three-tier queue launch")
        cfg = dict(rows_per_program=128, short_row_threshold=32, long_row_threshold=1024,
                   block_nnz=128, cooperative_parts=4, long_grid_blocks=128,
                   producer_num_warps=max((w for w in warps if w <= 2), default=min(warps)),
                   num_warps=max((w for w in warps if w <= 4), default=min(warps)),
                   num_stages=1, workspace_limit_bytes=268435456)
        if alg == "csr_three_tier_bounded_reduce":
            # Keep every other default identical to the capacity-grid control.
            cfg["medium_grid_blocks"] = 512
        supplied = config or {}
        if set(supplied) - set(cfg):
            raise ValueError(f"unused three-tier config fields: {sorted(set(supplied) - set(cfg))}")
        cfg.update(supplied)
        if (any(type(v) is not int for v in cfg.values()) or
                cfg["rows_per_program"] not in (32, 64, 128) or
                cfg["short_row_threshold"] not in (0, 8, 16, 32, 64, 128) or
                not cfg["short_row_threshold"] < cfg["long_row_threshold"] <= 1048576 or
                cfg["block_nnz"] not in (64, 128, 256) or
                cfg["cooperative_parts"] not in (1, 2, 4, 8, 16) or
                not 1 <= cfg["long_grid_blocks"] <= 1024 or
                cfg["producer_num_warps"] not in warps or cfg["num_warps"] not in warps or
                cfg["num_stages"] != 1 or cfg["workspace_limit_bytes"] <= 0):
            raise ValueError("invalid three-tier queue configuration")
        if "medium_grid_blocks" in cfg and not 1 <= cfg["medium_grid_blocks"] <= 1024:
            raise ValueError("medium_grid_blocks must be an integer between 1 and 1024")
        if is_hcu_caps(caps):
            # Producer holds R scalar row states, while both medium and long
            # consumers hold K NNZ values (including ticket/fused variants).
            # Defaults are 128 elements each: two wave64 groups. Preserve
            # explicit warp tuning and derive omitted counts from final tiles.
            if "producer_num_warps" not in supplied:
                cfg["producer_num_warps"] = _hcu_default_warps(caps, cfg["rows_per_program"], 2, warps)
            if "num_warps" not in supplied:
                cfg["num_warps"] = _hcu_default_warps(caps, cfg["block_nnz"], 4, warps)
        source = "three-tier-bounded-conservative-v1" if alg == "csr_three_tier_bounded_reduce" else "three-tier-conservative-v1"
        result = (cfg, "explicit" if supplied else source)
        return result + ([],) if return_rejections else result
    if alg in COOPERATIVE_ALGORITHMS:
        if (caps.backend not in ("cuda", "rocm") or caps.subgroup_width not in (32, 64)
                or not caps.scan or caps.int32_atomic is not True):
            raise BackendCapabilityUnavailable("cooperative queue requires known scan/integer-atomic/launch capabilities")
        warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
        if not warps:
            raise BackendCapabilityUnavailable("no legal cooperative queue launch")
        cfg = dict(rows_per_program=8, lanes_per_row=16, long_row_threshold=1024,
                   cooperative_parts=8, grid_blocks=128, block_nnz=128,
                   producer_num_warps=max((w for w in warps if w <= 2), default=min(warps)),
                   num_warps=max((w for w in warps if w <= 4), default=min(warps)),
                   num_stages=1, workspace_limit_bytes=268435456)
        supplied = config or {}
        if set(supplied) - set(cfg):
            raise ValueError(f"unused cooperative config fields: {sorted(set(supplied) - set(cfg))}")
        cfg.update(supplied)
        if (any(type(v) is not int for v in cfg.values()) or
                cfg["rows_per_program"] not in (4, 8, 16, 32) or
                cfg["lanes_per_row"] not in (2, 4, 8, 16, 32, 64) or
                cfg["lanes_per_row"] > caps.subgroup_width or
                not 0 <= cfg["long_row_threshold"] <= 1048576 or
                cfg["cooperative_parts"] not in (1, 2, 4, 8, 16) or
                not 1 <= cfg["grid_blocks"] <= 1024 or cfg["block_nnz"] not in (32, 64, 128, 256) or
                cfg["num_warps"] not in warps or cfg["producer_num_warps"] not in warps or
                cfg["num_stages"] != 1 or cfg["workspace_limit_bytes"] <= 0):
            raise ValueError("invalid cooperative queue configuration")
        if is_hcu_caps(caps):
            # Producer accumulates R*V elements, consumer reduces K elements.
            # The default 8*16 producer already fills two HCU waves; retain
            # that budget rather than shrinking all producer kernels to one.
            if "producer_num_warps" not in supplied:
                cfg["producer_num_warps"] = _hcu_default_warps(
                    caps, cfg["rows_per_program"] * cfg["lanes_per_row"], 2, warps)
            if "num_warps" not in supplied:
                cfg["num_warps"] = _hcu_default_warps(caps, cfg["block_nnz"], 4, warps)
        result = (cfg, "explicit" if supplied else "longrow-cooperative-conservative-v1")
        return result + ([],) if return_rejections else result
    if alg == "csr_short_rowqueue_strided_vector":
        supplied = dict(config or {})
        grid_blocks = supplied.pop("grid_blocks", 256)
        if type(grid_blocks) is not int or not 1 <= grid_blocks <= 1024:
            raise ValueError("grid_blocks must be an integer between 1 and 1024")
        supplied.setdefault("short_row_threshold", 128)
        cfg, _, rejected = resolve_config("csr_short_rowqueue_vector", caps, supplied,
                                          return_rejections=True)
        cfg["grid_blocks"] = grid_blocks
        result = (cfg, "explicit" if config else "bounded-rowqueue-conservative-v1")
        return result + (rejected,) if return_rejections else result
    if alg in ROWQUEUE_ALGORITHMS:
        if (caps.backend not in ("cuda", "rocm") or caps.subgroup_width not in (32, 64)
                or not caps.scan or caps.int32_atomic is not True):
            raise BackendCapabilityUnavailable("row queue requires known scan/integer-atomic/launch capabilities")
        warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
        if not warps:
            raise BackendCapabilityUnavailable("no legal row-queue launch")
        cfg = dict(rows_per_program=64, short_row_threshold=32, block_nnz=128,
                   producer_num_warps=_hcu_default_warps(caps, 64, 2, warps),
                   num_warps=_hcu_default_warps(caps, 128, 4, warps),
                   num_stages=1, workspace_limit_bytes=268435456)
        supplied = config or {}
        if set(supplied) - set(cfg):
            raise ValueError(f"unused row-queue config fields: {sorted(set(supplied) - set(cfg))}")
        cfg.update(supplied)
        if (any(type(v) is not int for v in cfg.values()) or
                cfg["rows_per_program"] not in (32, 64, 128) or
                cfg["short_row_threshold"] not in (0, 8, 16, 32, 64, 128, 256) or
                cfg["block_nnz"] not in (64, 128, 256) or cfg["num_stages"] != 1 or
                cfg["num_warps"] not in warps or cfg["producer_num_warps"] not in warps or
                cfg["workspace_limit_bytes"] <= 0):
            raise ValueError("invalid row-queue configuration")
        result = (cfg, "explicit" if supplied else "short-rowqueue-conservative-v1")
        return result + ([],) if return_rejections else result
    if alg == "csr_longrow_grid_atomic":
        if config and "worker_programs" in config:
            raise ValueError("worker_programs is unused by the static long-row grid")
        cfg, source, rejected = resolve_config("csr_longrow_queue_atomic", caps, config, return_rejections=True)
        cfg.pop("worker_programs")
        result = (cfg, "explicit" if config else "long-row-grid-conservative-v1")
        return result + (rejected,) if return_rejections else result
    if alg == "csr_nnz_local_reduce_atomic":
        if caps.backend not in ("cuda", "rocm") or caps.subgroup_width not in (32, 64) or not caps.scan:
            raise BackendCapabilityUnavailable("NNZ local reduction requires known scan/launch capabilities")
        warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
        if not warps:
            raise BackendCapabilityUnavailable("no legal NNZ local reduction launch")
        cfg = dict(block_nnz=256, owner_search="bounded", single_row_fastpath=True,
                   atomic_mode="boundary", num_warps=max((w for w in warps if w <= 4), default=min(warps)), num_stages=1)
        if is_hcu_caps(caps):
            cfg["hcu_vector_write"] = has_gfx936_profile(caps)
        supplied = config or {}
        if set(supplied) - set(cfg):
            raise ValueError(f"unused NNZ local config fields: {sorted(set(supplied) - set(cfg))}")
        cfg.update(supplied)
        if (any(type(cfg[k]) is not int for k in ("block_nnz", "num_warps", "num_stages")) or
                cfg["block_nnz"] not in (128, 256, 512, 1024) or cfg["num_warps"] not in warps or
                cfg["num_stages"] != 1 or type(cfg["single_row_fastpath"]) is not bool or
                type(cfg.get("hcu_vector_write", False)) is not bool or
                cfg["owner_search"] not in ("bounded", "full") or cfg["atomic_mode"] not in ("boundary", "all")):
            raise ValueError("invalid NNZ local reduction configuration")
        result = (cfg, "explicit" if supplied else "nnz-local-conservative-v1")
        return result + ([],) if return_rejections else result
    if alg in SHORT_ROW_ALGORITHMS:
        if caps.backend not in ("cuda", "rocm") or caps.subgroup_width not in (32, 64):
            raise BackendCapabilityUnavailable("short-row launch capabilities unknown")
        warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
        if not warps:
            raise BackendCapabilityUnavailable("no legal short-row launch")
        tail = alg == "csr_row_scalar_tail_reduce"
        scalar = alg in ("csr_row_scalar_strip", "csr_row_scalar_bound") or tail
        cfg = dict(rows_per_program=64 if scalar else 8,
                   num_warps=max((w for w in warps if w <= 2), default=min(warps)), num_stages=1)
        if is_hcu_caps(caps) and scalar and not tail:
            cfg["num_warps"] = _hcu_default_warps(caps, 64, 2, warps)
        if not scalar:
            cfg["block_nnz"] = 16
        if tail:
            cfg.update(scalar_steps=8, block_nnz=32)
        supplied = config or {}
        if set(supplied) - set(cfg):
            raise ValueError(f"unused {alg} config fields: {sorted(set(supplied) - set(cfg))}")
        cfg.update(supplied)
        if any(type(v) is not int for v in cfg.values()):
            raise ValueError("short-row configuration values must be integers")
        if (cfg["num_warps"] not in warps or cfg["num_stages"] != 1 or
                cfg["rows_per_program"] not in ((32, 64, 128) if scalar else (4, 8, 16)) or
                ((not scalar or tail) and cfg["block_nnz"] not in (8, 16, 32, 64)) or
                (tail and cfg["scalar_steps"] not in (0, 4, 8, 16, 32))):
            raise ValueError("invalid short-row tile or launch configuration")
        result = (cfg, "explicit" if supplied else "scalar-tail-conservative-v1" if tail else "short-row-conservative-v1")
        return result + ([],) if return_rejections else result
    if alg == "csr_longrow_queue_atomic":
        if caps.backend not in ("cuda", "rocm") or caps.subgroup_width not in (32, 64):
            raise BackendCapabilityUnavailable("long-row queue launch capabilities unknown")
        if caps.int32_atomic is not True or not caps.scan:
            raise BackendCapabilityUnavailable("long-row queue requires integer atomic and scan")
        warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
        if not warps:
            raise BackendCapabilityUnavailable("no legal queue launch")
        warp = max((w for w in warps if w <= 4), default=min(warps))
        cfg = dict(long_row_threshold=1024, segment_nnz=1024, rows_per_program=8,
                   short_block_nnz=32, block_nnz=128, producer_num_warps=warp,
                   num_warps=warp, worker_programs=128, num_stages=1,
                   workspace_limit_bytes=268435456)
        if is_hcu_caps(caps):
            # Producer tile has 8*32 values; the consumer has a 128-NNZ
            # vector. Size each independently on wave64.
            cfg["producer_num_warps"] = _hcu_default_warps(caps, 256, 4, warps)
            cfg["num_warps"] = _hcu_default_warps(caps, 128, 4, warps)
        _merge(cfg, config or {})
        if (any(v <= 0 for v in cfg.values()) or cfg["num_stages"] != 1 or
                cfg["producer_num_warps"] not in warps or cfg["num_warps"] not in warps or
                cfg["rows_per_program"] not in (4, 8, 16) or
                cfg["short_block_nnz"] not in (8, 16, 32, 64) or
                cfg["block_nnz"] not in (32, 64, 128, 256) or
                cfg["worker_programs"] not in (32, 64, 128, 256) or
                any(cfg[k] & (cfg[k] - 1) for k in ("long_row_threshold", "segment_nnz")) or
                cfg["segment_nnz"] % cfg["block_nnz"]):
            raise ValueError("invalid long-row queue configuration")
        result = (cfg, "explicit" if config else "long-row-queue-conservative-v1")
        return result + ([],) if return_rejections else result
    if alg in TARGETED_ALGORITHMS:
        if caps.backend not in ("cuda", "rocm") or caps.subgroup_width not in (32, 64):
            raise BackendCapabilityUnavailable("targeted CSR launch capabilities unknown")
        warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
        if not warps:
            raise BackendCapabilityUnavailable("no legal targeted CSR launch")
        refill = alg == "csr_row_refill_reduce"
        preferred = 2 if refill else 4
        if is_hcu_caps(caps) and not refill:
            preferred = _hcu_default_warps(caps, 4 * 32, 4, warps)
        warp = max((w for w in warps if w <= preferred), default=min(warps))
        cfg = (dict(rows_per_program=warp * caps.subgroup_width // 8,
                    lanes_per_row=8, window_rows=128, num_warps=warp, num_stages=1)
               if refill else dict(output_shards=4, rows_per_program=4, block_nnz=32,
                                   num_warps=warp, num_stages=1, workspace_limit_bytes=268435456))
        supplied = config or {}
        if set(supplied) - set(cfg):
            raise ValueError(f"unused {alg} config fields: {sorted(set(supplied) - set(cfg))}")
        cfg.update(supplied)
        if any(type(v) is not int for v in cfg.values()):
            raise ValueError("targeted CSR configuration values must be integers")
        if cfg["num_warps"] not in warps or cfg["num_stages"] != 1:
            raise ValueError("invalid targeted CSR launch configuration")
        if refill:
            if not caps.scan:
                raise BackendCapabilityUnavailable("refill requires integer scan")
            if "rows_per_program" not in supplied:
                cfg["rows_per_program"] = cfg["num_warps"] * caps.subgroup_width // cfg["lanes_per_row"] if cfg["lanes_per_row"] > 0 else 0
            r, v, w = (cfg[k] for k in ("rows_per_program", "lanes_per_row", "window_rows"))
            if r not in (4, 8, 16, 32) or v not in (2, 4, 8, 16, 32, 64) or v > caps.subgroup_width:
                raise ValueError("invalid refill row/lane tile")
            if not r <= w <= 1024 or w % r:
                raise ValueError("window_rows must be a row-tile multiple in [R,1024]")
        elif (cfg["output_shards"] not in (1, 2, 4, 8) or cfg["rows_per_program"] not in (1, 2, 4, 8)
              or cfg["block_nnz"] not in (8, 16, 32, 64) or cfg["workspace_limit_bytes"] <= 0):
            raise ValueError("invalid sharded scatter configuration")
        result = (cfg, "explicit" if supplied else "targeted-conservative-v1")
        return result + ([],) if return_rejections else result
    if alg == "csr_rowgroup_stream_reduce":
        if not caps.scan:
            raise BackendCapabilityUnavailable("rowgroup reduction requires scan capability")
        warps = [w for w in (1, 2, 4, 8) if w * caps.subgroup_width <= caps.max_threads_per_block]
        if not warps or caps.subgroup_width not in (32, 64):
            raise BackendCapabilityUnavailable("rowgroup launch capabilities unknown")
        resolved = dict(rows_per_program=16, block_nnz=128,
                        num_warps=max(w for w in warps if w <= 4), num_stages=1)
        _merge(resolved, config or {})
        if (resolved["rows_per_program"] not in (8, 16, 32)
                or resolved["block_nnz"] not in (64, 128, 256)
                or resolved["num_warps"] not in warps or resolved["num_stages"] != 1):
            raise ValueError("invalid rowgroup tile or launch configuration")
        result = (resolved, "explicit" if config else "conservative")
        return result + ([],) if return_rejections else result
    if alg == "csr_nnz_tile_reduce":
        if caps.backend not in ("cuda", "rocm") or not (caps.int64 and caps.reduction and caps.subgroup_width in (32, 64)):
            raise BackendCapabilityUnavailable("NNZ tiles require verified CUDA/ROCm scan and index capabilities")
        resolved = dict(block_nnz=128, num_warps=4, num_stages=1,
                        reduce_block_size=256, workspace_bytes=256 * 1024 * 1024, plan_mode="compact")
        _merge(resolved, config or {})
        for key in ("block_nnz", "reduce_block_size", "num_warps"):
            value = resolved[key]
            if value <= 0 or value & (value - 1):
                raise ValueError(f"{key} must be a positive power of two")
        if not 2 <= resolved["reduce_block_size"] <= 256 or resolved["block_nnz"] > 4096:
            raise ValueError("NNZ tile/reduction block exceeds supported limits")
        if resolved["num_warps"] not in (1, 2, 4, 8) or resolved["num_warps"] * caps.subgroup_width > caps.max_threads_per_block:
            raise ValueError("illegal NNZ tile launch")
        if resolved["num_stages"] != 1 or resolved["workspace_bytes"] < 36:
            raise ValueError("NNZ tiles require stage=1 and at least 36 workspace bytes")
        if resolved["plan_mode"] == "fixed" and resolved["reduce_block_size"] < 4:
            raise ValueError("fixed reduction requires reduce_block_size >= 4")
        source = "explicit" if config else "conservative-nnz-v1"
        return (resolved, source, []) if return_rejections else (resolved, source)
    if config is not None and not isinstance(config, dict):
        raise TypeError("CSR SpMV config must be a dictionary")
    if alg not in NEW_ALGORITHMS:
        if config:
            raise ValueError(
                "legacy CSR SpMV routes do not accept new-algorithm config"
            )
        return ({}, "legacy", []) if return_rejections else ({}, "legacy")
    if (
        caps.backend not in ("cuda", "rocm")
        or caps.subgroup_width not in (32, 64)
        or not (caps.int64 and caps.reduction and caps.max_threads_per_block > 0)
    ):
        raise BackendCapabilityUnavailable(
            f"no verified CSR SpMV profile for {caps.backend}/{caps.arch}"
        )
    candidates = []
    profile = ARCH_PROFILES.get((caps.backend, caps.arch.split(":", 1)[0]))
    if (caps.backend == "rocm" and caps.arch.split(":", 1)[0] == "gfx936"
            and not has_gfx936_profile(caps)):
        profile = None
    if alg == "csr_subgroup_pair_mixed":
        profile = {alg: profile[alg]} if profile and alg in profile else None
    if profile is not None:
        candidates.append((f"{caps.backend}:{caps.arch}", profile))
    candidates.append((f"{caps.backend}:conservative-v1", {}))
    rejections = []
    resolved = None
    source = None
    for name, overrides in candidates:
        candidate = _defaults(caps)
        try:
            _merge(candidate, overrides)
            _validate_config(candidate, caps)
        except (ValueError, TypeError) as exc:
            rejections.append({"profile": name, "reason": str(exc)})
            continue
        resolved, source = candidate, name
        break
    if resolved is None:
        # Internal candidate may shrink launch groups to available resources.
        # Explicit user values below are always validated without modification.
        resolved = _defaults(caps)
        available = caps.max_threads_per_block // caps.subgroup_width
        warps = max((w for w in (1, 2, 4, 8) if w <= available), default=0)
        if not warps:
            raise BackendCapabilityUnavailable(f"no legal launch profile: {rejections}")
        for section in ("row_tile", "row_vector", "row_subgroup_stream", "row_split_reduce", "process"):
            resolved[section]["num_warps"] = min(resolved[section]["num_warps"], warps)
        resolved["row_split_reduce"]["reduce_num_warps"] = min(4, warps)
        _validate_config(resolved, caps)
        source = f"{caps.backend}:resource-conservative-v1"
    if alg == "csr_subgroup_pair_mixed":
        if config is not None and set(config) - {alg}:
            raise ValueError("mixed subgroup config must use its own algorithm section")
        resolved[alg] = dict(resolved["row_subgroup_stream"], prefetch_chunks=2)
        resolved[alg]["rows_per_program"] = resolved[alg]["num_warps"] * caps.subgroup_width // 8
    if alg == "row_subgroup_stream":
        stream = resolved[alg]
        lanes = next((v for bound, v in ((4, 2), (8, 4), (16, 8), (32, 16), (64, 32))
                      if mean_row_nnz < bound), 64)
        stream["lanes_per_row"] = min(lanes, caps.subgroup_width)
        stream["rows_per_program"] = stream["num_warps"] * caps.subgroup_width // stream["lanes_per_row"]
    if caps.backend == "rocm" and caps.target == "hip" and not has_gfx936_profile(caps):
        if alg == "row_tile":
            # Pack complete waves of short rows.  Wider average rows receive
            # wider subgroups, reducing loop iterations without a CUDA warp32
            # assumption.  Leave gfx936's measured row grouping untouched.
            tile = resolved["row_tile"]
            # Keep at least the established eight accumulation lanes: using
            # two/four from only the mean can lengthen an outlier row's FP32
            # dependency chain beyond the existing native-accumulation policy.
            lanes = next((v for bound, v in ((16, 8), (32, 16), (64, 32))
                          if mean_row_nnz < bound), 64)
            tile["lanes_per_row"] = min(lanes, caps.subgroup_width)
            tile["rows_per_program"] = tile["num_warps"] * caps.subgroup_width // tile["lanes_per_row"]
            source += f":wave{caps.subgroup_width}-row-tile-v1"
        elif alg == "row_vector":
            # A whole row belongs to one wave; its tl.sum needs no inter-wave
            # LDS exchange.  Each lane keeps two NNZ positions as before on
            # wave64, while wave32 uses a correspondingly smaller tile.
            resolved["row_vector"].update(block_nnz=2 * caps.subgroup_width, num_warps=1)
            source += f":wave{caps.subgroup_width}-row-vector-v1"
        _validate_config(resolved, caps)
    if config is not None:
        _merge(resolved, config)
        _validate_config(resolved, caps)
        if alg in ("row_subgroup_stream", "csr_subgroup_pair_mixed"):
            override = config.get(alg, {})
            stream = resolved[alg]
            if "rows_per_program" not in override and any(k in override for k in ("lanes_per_row", "num_warps")):
                stream["rows_per_program"] = stream["num_warps"] * caps.subgroup_width // stream["lanes_per_row"]
            _validate_config(resolved, caps)
        source = "explicit"
    result = (deepcopy(resolved), source)
    return (*result, rejections) if return_rejections else result


def assert_route_match(prepared_alg, prepared_config, alg=None, config=None, caps=None, mean_row_nnz=0):
    if alg is not None and normalize_alg(alg) not in ("auto", prepared_alg):
        raise ValueError(f"alg does not match prepared.alg={prepared_alg}")
    if config is not None:
        candidate, _ = resolve_config(prepared_alg, caps, config, mean_row_nnz=mean_row_nnz)
        if candidate != prepared_config:
            raise ValueError("config does not match prepared.config")


def is_index_compatibility_error(exc):
    """Never reinterpret OOM, invalid memory access, or arbitrary failures as index errors."""
    text = str(exc).lower()
    return (
        isinstance(exc, (RuntimeError, TypeError, NotImplementedError))
        and any(
            token in text for token in ("int64", "i64", "64-bit index", "64 bit index")
        )
        and any(
            token in text
            for token in (
                "unsupported",
                "not supported",
                "cannot lower",
                "not implemented",
            )
        )
    )


def longrow_queue_capacity(rows, nnz, config, component_bytes, channels):
    """Host-shape upper bounds; no tensor reads or runtime queue count synchronization."""
    if rows < 0 or nnz < 0 or component_bytes not in (4, 8) or channels not in (1, 2):
        raise ValueError("invalid queue shape or component type")
    long_capacity = min(rows, nnz // (config["long_row_threshold"] + 1))
    jobs = nnz // config["segment_nnz"] + long_capacity if long_capacity else 0
    limit = (1 << 31) - 1
    if long_capacity > limit or jobs + config["worker_programs"] > limit:
        raise ValueError("queue capacity exceeds safe int32 atomic counter range")
    descriptor_bytes = jobs * 24 + long_capacity * 8 + 12
    numeric_bytes = long_capacity * component_bytes * channels
    if descriptor_bytes + numeric_bytes > config["workspace_limit_bytes"]:
        raise ValueError("long-row queue workspace exceeds workspace_limit_bytes")
    return dict(long_row_capacity=long_capacity, job_capacity=jobs,
                descriptor_bytes=descriptor_bytes, numeric_workspace_bytes=numeric_bytes,
                workspace_peak_bytes=descriptor_bytes + numeric_bytes)
