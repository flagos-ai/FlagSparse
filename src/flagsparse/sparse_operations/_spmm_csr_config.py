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

"""Pure Python contracts for the native CSR SpMM extensions (no GPU imports)."""

from dataclasses import asdict, dataclass
from ._spmv_csr_config import BackendCapabilityUnavailable

NEW_ALGORITHMS = (
    "csr_shared_multipanel",
    "csr_nnz_segment_panel_atomic",
    "csr_row_tile", "csr_row_kparallel", "csr_split_nnz_reduce",
    "csr_adaptive_tile_split", "csr_row_panel", "csr_nnz_panel_reduce", "csr_panel_staged_mixed",
)
BACKENDS = ()
DTYPES = ("float16", "bfloat16", "float32", "float64", "complex64", "complex128")
IMPLEMENTATION_VERSION = 8
CONFIG_FIELDS = frozenset((
    "tile_rows", "tile_k", "tile_n", "block_k", "block_n", "panels",
    "segment_nnz", "reduce_block_size", "num_warps", "num_stages",
    "workspace_bytes", "short_row_threshold", "split_row_threshold",
))
# Entries require recorded device evidence; unmeasured defaults are not tuning results.
ARCH_PROFILES = {}
BACKEND_PROFILES = {name: {} for name in BACKENDS}


@dataclass(frozen=True)
class BackendCaps:
    backend: str
    target: str = "unknown"
    arch: str = "unknown"
    subgroup_width: int = 0
    max_threads_per_block: int = 0
    legal_num_warps: tuple = ()
    fp64: object = None
    int64: object = None
    reduction: object = None
    stable_sort: object = None
    scan: object = None
    fp32_atomic: object = None
    fp64_atomic: object = None
    int32_atomic: object = None
    shared_memory_per_block: int = 0
    compiler_backend: str = "unknown"


def algorithm_spec(name):
    if name not in NEW_ALGORITHMS:
        raise ValueError(f"unknown new CSR SpMM algorithm {name!r}")
    if name == "csr_shared_multipanel":
        return dict(name=name, ops=("non", "trans", "conj"), value_dtypes=DTYPES,
                    half_output_dtypes={dt: (dt, "float32") for dt in ("float16", "bfloat16")},
                    layouts=("row", "col", "strided"), backends=("cuda", "rocm"),
                    index_dtypes=("int32", "int64"), execution_column_dtype="int32",
                    compute_dtype="native_component", implementation_version=1,
                    uses_tle=True, uses_tle_raw=False, validation="unverified",
                    transpose_strategy="main_route_preparation",
                    config_candidates=dict(tile_rows=(1, 2), panels=(1, 2, 4),
                                           staging=("shared", "register"), panel_accumulators=(1, 2, 4)))
    return dict(name=name, ops=("non", "trans", "conj"), value_dtypes=("float16", "bfloat16") if name in ("csr_nnz_panel_reduce", "csr_panel_staged_mixed") else DTYPES,
                half_output_dtypes={dt: (dt, "float32") for dt in ("float16", "bfloat16")},
                layouts=("row", "col", "strided"), backends=BACKENDS,
                index_dtypes=("int32", "int64"), execution_column_dtype="int32",
                compute_dtype="float32" if name == "csr_panel_staged_mixed" else "native_component",
                implementation_version=1 if name == "csr_panel_staged_mixed" else IMPLEMENTATION_VERSION,
                config_candidates=({"block_nnz": (32, 64, 128), "block_n": (8, 16, 32), "atomic_mode": ("boundary", "all")}
                                   if name == "csr_nnz_segment_panel_atomic" else {"panel_load_nnz": (1, 4, 8), "value_stage": ("storage", "compute"), "panel_accumulators": (1, 2, 4), "tile_n": (16, 32, 64)}
                                   if name == "csr_panel_staged_mixed" else {"tile_n": (16, 32, 64), "panel_accumulators": (1, 2, 4), "panel_load_nnz": (1, 4, 8)}
                                   if name == "csr_row_panel" else {"plan_mode": ("compact", "fixed")}
                                   if name == "csr_nnz_panel_reduce" else {"tile_n" if name == "csr_row_tile" else "block_n": (16, 32, 64)}),
                transpose_strategy="main_route_preparation", validation="unverified", uses_tle=False, uses_tle_raw=False)


def multipanel_tle_reason(caps, version=None, *, primitives=None):
    """Declared package/API gate, not a claim of hardware validation; no compiler probe."""
    if version is None:
        from importlib.metadata import PackageNotFoundError, version as installed_version
        try:
            version = installed_version("flagtree")
        except PackageNotFoundError:
            return "csr_shared_multipanel requires the reviewed non-Raw FlagTree APIs"
    if caps.backend == "cuda" and caps.target == "cuda":
        # Official NVIDIA wheel is 0.7.0; +triton3.6 is a distinct release tag,
        # not evidence that its distribution metadata/API matches this wheel.
        if str(version) != "0.7.0" or caps.subgroup_width != 32:
            return f"unreviewed NVIDIA non-Raw layout package/width: {version}/{caps.subgroup_width}"
    elif caps.backend == "rocm" and caps.target == "hip":
        from ._hcu import tle_unavailable_reason
        return tle_unavailable_reason(
            ("gpu.alloc", "gpu.local_ptr", "gpu.set_layout"),
            backend=caps.backend, target=caps.target, subgroup_width=caps.subgroup_width,
            package_version=version, compiler_backend=caps.compiler_backend, primitives=primitives)
    else:
        return f"non-Raw multipanel layout is not declared for {caps.backend}/{caps.target}"
    return None


def capability_reason(caps, dtype, *, op="non", algorithm="csr_row_tile"):
    if caps.backend not in BACKENDS:
        return f"unknown backend {caps.backend}"
    if not caps.subgroup_width or not caps.max_threads_per_block or not caps.legal_num_warps:
        return f"launch capabilities unknown for {caps.backend}/{caps.arch}"
    required = ["int64", "reduction"]
    if algorithm == "csr_nnz_segment_panel_atomic":
        required.extend(("scan", "fp64_atomic" if dtype in ("float64", "complex128") else "fp32_atomic"))
    if dtype in ("float64", "complex128"):
        required.append("fp64")
    if op != "non" or algorithm in ("csr_split_nnz_reduce", "csr_adaptive_tile_split", "csr_nnz_panel_reduce"):
        required.extend(("stable_sort", "scan"))
    for key in required:
        if getattr(caps, key) is not True:
            return f"{key} capability unavailable or unknown for {caps.backend}/{caps.arch}"
    return None


def select_hip_auto_algorithm(dtype, op, n, layout, max_row_nnz, caps):
    """Choose a storage-native half route using runtime HIP capabilities.

    No device-name guess, compiler probe, row-statistics synchronization, or TLE
    dependency is needed. FP32 accumulation is the same as the legacy half
    route; only the full A/B FP32 materializations are eliminated. Thresholds
    are conservative shape heuristics, not a measured architecture profile.
    """
    if (caps.backend != "rocm" or caps.target != "hip"
            or caps.subgroup_width not in (32, 64)
            or dtype not in ("float16", "bfloat16") or op != "non"):
        return "csr_base"
    algorithm = ("csr_row_panel" if layout == "row" and n >= 8
                 and 0 <= max_row_nnz <= 64 else "csr_row_kparallel")
    if capability_reason(caps, dtype, op=op, algorithm=algorithm):
        return "csr_base"
    return algorithm


def _hip_launch_defaults(algorithm, dtype, n, layout, caps):
    """Bound live tiles and physical threads for HIP wave32 and wave64.

    Unlike multiplying a CUDA warp count by 64, a 128-thread budget preserves
    the intended occupancy scale on both wave sizes. Dense columns are
    contiguous for row-major B; column-major B benefits from the K dimension.
    The compiler owns the exact lane layout, so these are launch heuristics,
    not assertions about physical lane ownership or measured speedups.
    """
    if caps.backend != "rocm" or caps.target != "hip" or caps.subgroup_width not in (32, 64):
        return {}
    if algorithm not in ("csr_row_panel", "csr_row_kparallel", "csr_row_tile", "csr_panel_staged_mixed"):
        return {}
    legal = tuple(w for w in caps.legal_num_warps
                  if w in (1, 2, 4, 8) and w * caps.subgroup_width <= caps.max_threads_per_block)
    if not legal:
        return {}
    waves = max((w for w in legal if w * caps.subgroup_width <= 128), default=min(legal))
    width = caps.subgroup_width
    dense_width = 1 << (max(1, int(n)) - 1).bit_length()
    wide = dtype in ("float64", "complex64", "complex128")
    panel_n = min(dense_width, 32 if wide else width) if layout == "row" else min(dense_width, 8)
    cfg = dict(num_warps=waves, num_stages=1)
    if algorithm in ("csr_row_panel", "csr_panel_staged_mixed"):
        cfg.update(tile_n=panel_n, tile_rows=max(1, min(8, waves * width // panel_n)))
    elif algorithm == "csr_row_kparallel":
        elements = 512 if wide else 1024
        cfg.update(block_n=panel_n, block_k=min(width, max(4, elements // panel_n)))
    else:
        cfg.update(tile_n=min(panel_n, 32), tile_rows=4, tile_k=4 if wide else 8)
    return cfg


def _is_hcu_wave64(caps):
    return (caps.backend == "rocm" and caps.target == "hip"
            and caps.compiler_backend == "hcu" and caps.subgroup_width == 64)


def _hcu_launch_defaults(algorithm, dtype, n, layout, caps):
    """HCU-specific live-tile budget; estimates are not measured VGPR counts.

    Complex and double elements consume multiple 32-bit registers. Limit the
    K-by-N gather accordingly, and favor K for non-unit dense column strides.
    Keep synchronous loops at one stage: HCU does not expose TLE async pipes.
    """
    if not _is_hcu_wave64(caps):
        return {}
    legal = tuple(w for w in caps.legal_num_warps
                  if w * 64 <= caps.max_threads_per_block)
    if not legal:
        return {}
    waves = max((w for w in legal if w <= 2), default=min(legal))
    registers = {"float64": 2, "complex64": 2, "complex128": 4}.get(dtype, 1)
    dense_width = 1 << (max(1, int(n)) - 1).bit_length()
    panel_n = min(dense_width, 64 if registers == 1 else 32) if layout == "row" else min(dense_width, 8)
    cfg = dict(num_warps=waves, num_stages=1)
    if algorithm in ("csr_row_panel", "csr_panel_staged_mixed"):
        cfg.update(tile_n=panel_n, tile_rows=max(1, min(8, waves * 64 // panel_n)))
    elif algorithm == "csr_row_tile":
        cfg.update(tile_n=min(panel_n, 32), tile_rows=4, tile_k=8 if registers == 1 else 4)
    elif algorithm == "csr_nnz_segment_panel_atomic":
        cfg.update(block_nnz=32, block_n=min(panel_n, 32 if registers == 1 else 16))
    else:
        # Bound the B/product gather to 1024 32-bit component slots per CTA.
        cfg.update(block_n=panel_n, block_k=min(64, max(4, 1024 // (registers * panel_n))))
    return cfg


def _hcu_multipanel_defaults(dtype, n, layout, caps):
    if not _is_hcu_wave64(caps):
        return {}
    element_bytes = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
                     "complex64": 8, "complex128": 16}[dtype]
    # A second panel reuses staged A/I only when it owns live, adjacent B columns.
    panels = 2 if n > 64 and layout == "row" and dtype != "complex128" else 1
    candidates = [(r, p) for r in (1, 2) for p in (1, 2, 4)
                  if r * p in caps.legal_num_warps and r * p * 64 <= caps.max_threads_per_block]
    fitting = [(r, p) for r, p in candidates
               if r * 64 * (element_bytes + 4) <= caps.shared_memory_per_block]
    # Keep a legal launch even when LDS is unknown: an explicit register-stage
    # configuration may still run. The shared-stage capacity check below fails.
    rows, panels = min(fitting or candidates or [(2, panels)],
                       key=lambda pair: (abs(pair[1] - panels), abs(pair[0] - 2)))
    return dict(tile_rows=rows, panels=panels, num_warps=rows * panels)


def hcu_alpha_launch(dtype, n, max_row_nnz, caps):
    """Explicit row/column lane ownership for the HCU Alpha LDS kernel."""
    if not _is_hcu_wave64(caps):
        raise BackendCapabilityUnavailable("HCU Alpha layout requires an hcu wave64 target")
    if dtype not in ("float32", "float64"):
        raise TypeError("HCU Alpha LDS kernel uses real native component types")
    legal = tuple(w for w in caps.legal_num_warps if w * 64 <= caps.max_threads_per_block)
    if not legal:
        raise BackendCapabilityUnavailable("HCU Alpha launch limits are unavailable")
    lanes = min(64, max(4, 1 << (max(1, int(n)) - 1).bit_length()))
    waves = max((w for w in legal if w <= 2), default=min(legal))
    rows = waves * 64 // lanes
    chunk = max(lanes, min(64, 1 << (max(1, int(max_row_nnz)) - 1).bit_length()))
    # Two independent column accumulators reuse each staged sparse element.
    factor = 2 if n > 64 and dtype == "float32" else 1
    slot_bytes = 12 if dtype == "float64" else 8  # native A plus execution int32 I
    while rows * chunk * slot_bytes > caps.shared_memory_per_block and waves > min(legal):
        waves = max(w for w in legal if w < waves)
        rows = waves * 64 // lanes
    shared_bytes = rows * chunk * slot_bytes
    if not caps.shared_memory_per_block or shared_bytes > caps.shared_memory_per_block:
        raise BackendCapabilityUnavailable("HCU Alpha shared-memory capacity is unknown or insufficient")
    return dict(block_rows=rows, block_cols=lanes * factor, block_k=chunk,
                lane_columns=lanes, factor=factor, num_warps=waves, num_stages=1,
                shared_bytes=shared_bytes, physical_wave_size=64,
                config_source="hcu_wave64_heuristic", hardware_validation="unverified")


def hcu_alpha_native_launch(dtype, n, max_row_nnz, caps):
    """Native Alpha host policy, independent of the optional TLE runtime."""
    if not _is_hcu_wave64(caps):
        raise BackendCapabilityUnavailable("HCU native Alpha requires an hcu wave64 target")
    if dtype not in ("float32", "float64", "complex64", "complex128"):
        raise TypeError("native Alpha uses float32/float64/complex64/complex128")
    legal = tuple(w for w in caps.legal_num_warps if w * 64 <= caps.max_threads_per_block)
    if not legal:
        raise BackendCapabilityUnavailable("HCU native Alpha launch limits are unavailable")
    width = 1 << (max(1, int(n)) - 1).bit_length()
    complex_input = dtype.startswith("complex")
    if complex_input:
        block_n = min(width, 128 if dtype == "complex64" else 64)
        desired = max(1, block_n // 64)
        # Short static bodies avoid the previous 256-entry complex unroll.
        block_nnz = min(32 if dtype == "complex64" else 16,
                        1 << (max(1, int(max_row_nnz)) - 1).bit_length())
    else:
        block_n = min(width, 128)
        desired, block_nnz = 1, min(64, block_n)
    waves = min((w for w in legal if w >= desired), default=max(legal))
    lanes = min(64, block_n)
    return dict(block_rows=1, block_cols=block_n, warp_size=lanes,
                factor=max(1, block_n // lanes), block_nnz=block_nnz,
                block_size=waves * 64, num_warps=waves, num_stages=1, physical_wave_size=64,
                shared_bytes=0, uses_tle=False, uses_tle_raw=False,
                execution_path="native_complex" if complex_input else "hcu_native_alpha",
                launch_version="hcu_native_complex_v2" if complex_input else "hcu_native_alpha_v1",
                config_source="hcu_wave64_heuristic", hardware_validation="unverified")


def resolve_config(algorithm, dtype, n, layout, caps, overrides=None, *, op="non",
                   compute_dtype=None):
    algorithm_spec(algorithm)
    if overrides is not None and not isinstance(overrides, dict):
        raise TypeError("config must be a dictionary")
    if dtype not in algorithm_spec(algorithm)["value_dtypes"]:
        raise TypeError(f"{algorithm} does not support {dtype}")
    compute_dtype = dtype if compute_dtype is None else compute_dtype
    if compute_dtype != dtype and (dtype, compute_dtype) != ("float32", "float64"):
        raise TypeError(f"unsupported CSR SpMM storage/compute dtypes: {dtype}/{compute_dtype}")
    reason = capability_reason(caps, compute_dtype, op=op, algorithm=algorithm)
    if reason:
        raise BackendCapabilityUnavailable(reason)
    if algorithm == "csr_shared_multipanel":
        reason = multipanel_tle_reason(caps)
        if reason:
            raise BackendCapabilityUnavailable(reason)
        cfg = dict(tile_rows=2, block_k=caps.subgroup_width, block_n=caps.subgroup_width,
                   panels=2, panel_accumulators=2, num_warps=4, num_stages=1, staging="shared")
        source, rejections = "conservative", []
        hcu_defaults = _hcu_multipanel_defaults(dtype, n, layout, caps)
        if hcu_defaults:
            cfg.update(hcu_defaults)
            source = "hcu_wave64_heuristic"
        for key, profiles in (
            (caps.backend, BACKEND_PROFILES),
            ((caps.backend, algorithm), BACKEND_PROFILES),
            ((caps.backend, caps.arch), ARCH_PROFILES),
            ((caps.backend, caps.arch, algorithm), ARCH_PROFILES),
        ):
            profile = profiles.get(key, {})
            if not profile:
                continue
            candidate = {**cfg, **profile}
            if "num_warps" not in profile:
                candidate["num_warps"] = candidate["tile_rows"] * candidate["panels"]
            try:
                if set(profile) - set(cfg):
                    raise ValueError(f"profile has fields not used by {algorithm}: {sorted(set(profile) - set(cfg))}")
                validate_config(candidate, caps, algorithm=algorithm)
            except ValueError as exc:
                rejections.append(str(exc))
            else:
                cfg, source = candidate, str(key)
        supplied = dict(overrides or {})
        unknown = set(supplied) - set(cfg)
        if unknown:
            raise ValueError(f"unknown multipanel configuration keys: {sorted(unknown)}")
        cfg.update(supplied)
        if "num_warps" not in supplied:
            cfg["num_warps"] = cfg["tile_rows"] * cfg["panels"]
        validate_config(cfg, caps, algorithm=algorithm)
        element_bytes = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
                         "complex64": 8, "complex128": 16}[dtype]
        shared_bytes = cfg["tile_rows"] * cfg["block_k"] * (element_bytes + 4) if cfg["staging"] == "shared" else 0
        if shared_bytes and (not caps.shared_memory_per_block or shared_bytes > caps.shared_memory_per_block):
            raise BackendCapabilityUnavailable("multipanel shared-memory capacity is unknown or insufficient")
        return cfg, dict(config_source="explicit" if supplied else source, config_rejections=rejections,
                         backend_caps=asdict(caps), shared_bytes=shared_bytes,
                         hardware_validation="unverified", uses_tle=True, uses_tle_raw=False)
    cfg = dict(tile_rows=4, tile_k=8, tile_n=8 if dtype == "complex128" else 16,
               block_k=32, block_n=16 if dtype == "complex128" else 32,
               panels=1, segment_nnz=1024, reduce_block_size=256,
               num_warps=4, num_stages=1, workspace_bytes=256 * 1024 * 1024,
               short_row_threshold=32 if layout == "row" and n <= 32 else 16,
               split_row_threshold=4096 if n >= 128 else 2048)
    if algorithm == "csr_row_panel":
        panel_n = 16 if dtype == "complex128" else 32
        cfg.update(tile_rows=4 if dtype == "complex128" else 8,
                   tile_n=min(panel_n, 1 << (max(1, n) - 1).bit_length()),
                   num_warps=2, panel_accumulators=2, panel_load_nnz=1)
    if algorithm == "csr_panel_staged_mixed":
        cfg.update(tile_rows=4, tile_n=min(32, 1 << (max(1, n) - 1).bit_length()),
                   num_warps=2, panel_accumulators=2, panel_load_nnz=4, value_stage="storage")
    if algorithm == "csr_nnz_panel_reduce":
        cfg.update(block_k=32, block_n=16, plan_mode="compact")
    if algorithm == "csr_nnz_segment_panel_atomic":
        cfg.update(block_nnz=32, block_n=min(8 if dtype == "complex128" else 16,
                   1 << (max(1, n) - 1).bit_length()), atomic_mode="boundary")
    source = "conservative"
    rejections = []
    hip_defaults = _hip_launch_defaults(algorithm, compute_dtype, n, layout, caps)
    if hip_defaults:
        cfg.update(hip_defaults)
        source = f"hip_wave{caps.subgroup_width}_heuristic"
    hcu_defaults = _hcu_launch_defaults(algorithm, compute_dtype, n, layout, caps)
    if hcu_defaults:
        cfg.update(hcu_defaults)
        source = "hcu_wave64_heuristic"
    if cfg["num_warps"] not in caps.legal_num_warps:
        rejections.append(f"default num_warps={cfg['num_warps']} is unsupported by target")
        cfg["num_warps"] = (max((w for w in caps.legal_num_warps if w <= cfg["num_warps"]), default=min(caps.legal_num_warps))
                            if algorithm == "csr_panel_staged_mixed" else min(caps.legal_num_warps))
    for key, profiles in (
        (caps.backend, BACKEND_PROFILES),
        ((caps.backend, algorithm), BACKEND_PROFILES),
        ((caps.backend, caps.arch), ARCH_PROFILES),
        ((caps.backend, caps.arch, algorithm), ARCH_PROFILES),
    ):
        profile = profiles.get(key, {})
        if profile:
            candidate = {**cfg, **profile}
            try:
                if set(profile) - set(cfg):
                    raise ValueError(f"profile has fields not used by {algorithm}: {sorted(set(profile) - set(cfg))}")
                validate_config(candidate, caps, algorithm=algorithm)
            except ValueError as exc:
                rejections.append(str(exc))
            else:
                cfg, source = candidate, str(key)
    supplied = dict(overrides or {})
    if algorithm == "csr_nnz_segment_panel_atomic":
        unused = set(supplied) - {"block_nnz", "block_n", "num_warps", "num_stages", "atomic_mode"}
        if unused:
            raise ValueError(f"configuration fields not used by NNZ atomic panel: {sorted(unused)}")
    unknown = set(supplied) - set(cfg)
    if unknown:
        raise ValueError(f"unknown CSR SpMM configuration keys: {sorted(unknown)}")
    cfg.update(supplied)
    if "segment_nnz" in supplied and "split_row_threshold" not in supplied:
        cfg["split_row_threshold"] = cfg["segment_nnz"] * (4 if n >= 128 else 2)
    validate_config(cfg, caps, algorithm=algorithm)
    return cfg, dict(config_source="explicit" if supplied else source,
                     config_rejections=rejections, backend_caps=asdict(caps))


def validate_config(cfg, caps, *, algorithm="csr_adaptive_tile_split"):
    if algorithm == "csr_shared_multipanel":
        fields = {"tile_rows", "block_k", "block_n", "panels", "panel_accumulators",
                  "num_warps", "num_stages", "staging"}
        if set(cfg) != fields:
            raise ValueError(f"invalid multipanel configuration fields: {sorted(set(cfg) ^ fields)}")
        if cfg["staging"] not in ("shared", "register"):
            raise ValueError("staging must be shared or register")
        for key in fields - {"staging"}:
            if isinstance(cfg[key], bool) or not isinstance(cfg[key], int) or cfg[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if cfg["tile_rows"] not in (1, 2) or cfg["panels"] not in (1, 2, 4):
            raise ValueError("multipanel requires tile_rows=1/2 and panels=1/2/4")
        if cfg["block_k"] not in (caps.subgroup_width, 2 * caps.subgroup_width) or cfg["block_n"] not in (caps.subgroup_width, 2 * caps.subgroup_width):
            raise ValueError("multipanel block_k/block_n must cover one or two complete subgroups")
        if cfg["panel_accumulators"] not in (1, 2, 4):
            raise ValueError("panel_accumulators must be 1, 2 or 4")
        if cfg["num_warps"] != cfg["tile_rows"] * cfg["panels"] or cfg["num_warps"] not in caps.legal_num_warps:
            raise ValueError("multipanel num_warps must equal tile_rows*panels and be legal for the target")
        if cfg["num_warps"] * caps.subgroup_width > caps.max_threads_per_block or cfg["num_stages"] != 1:
            raise ValueError("multipanel launch exceeds the thread limit or num_stages is not 1")
        return
    fields = CONFIG_FIELDS | ({"panel_accumulators", "panel_load_nnz"} if algorithm == "csr_row_panel" else set()) | ({"plan_mode"} if algorithm == "csr_nnz_panel_reduce" else set())
    if algorithm == "csr_panel_staged_mixed":
        fields |= {"panel_accumulators", "panel_load_nnz", "value_stage"}
    if algorithm == "csr_nnz_segment_panel_atomic":
        fields |= {"block_nnz", "atomic_mode"}
    if set(cfg) != fields:
        raise ValueError(f"invalid configuration fields: {sorted(set(cfg) ^ CONFIG_FIELDS)}")
    for key, value in cfg.items():
        if key == "atomic_mode":
            if value not in ("boundary", "all"):
                raise ValueError("atomic_mode must be boundary or all")
            continue
        if key == "value_stage":
            if value not in ("storage", "compute"):
                raise ValueError("value_stage must be storage or compute")
            continue
        if key == "plan_mode":
            if value not in ("compact", "fixed"):
                raise ValueError("plan_mode must be compact or fixed")
            continue
        if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 2**63:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("tile_rows", "tile_k", "tile_n", "block_k", "block_n", "panels", "reduce_block_size"):
        if cfg[key] & (cfg[key] - 1):
            raise ValueError(f"{key} must be a power of two")
    if not 2 <= cfg["reduce_block_size"] <= 256:
        raise ValueError("reduce_block_size must be between 2 and 256")
    if cfg["num_warps"] not in caps.legal_num_warps:
        raise ValueError("num_warps is unsupported by target")
    if cfg["num_warps"] * caps.subgroup_width > caps.max_threads_per_block:
        raise ValueError("launch exceeds target thread limit")
    if cfg["num_stages"] != 1:
        raise ValueError("initial CSR SpMM profiles support num_stages=1 only")
    if algorithm == "csr_nnz_segment_panel_atomic":
        if cfg["block_nnz"] not in (32, 64, 128) or cfg["block_n"] not in (1, 2, 4, 8, 16, 32):
            raise ValueError("unsupported NNZ atomic panel tile")
    if algorithm == "csr_panel_staged_mixed" and cfg["tile_rows"] * cfg["tile_n"] * cfg["panel_accumulators"] > 16384:
        raise ValueError("mixed panel accumulator tile exceeds supported bounds")
    if cfg.get("panel_load_nnz", 1) not in (1, 4, 8):
        raise ValueError("panel_load_nnz must be 1, 4 or 8")
    if cfg.get("plan_mode") == "fixed" and cfg["reduce_block_size"] < 4:
        raise ValueError("fixed reduction requires reduce_block_size >= 4")
    if cfg.get("panel_accumulators", 2) not in (1, 2, 4):
        raise ValueError("panel_accumulators must be 1, 2 or 4")
    if algorithm == "csr_adaptive_tile_split" and cfg["short_row_threshold"] >= cfg["split_row_threshold"]:
        raise ValueError("short_row_threshold must be less than split_row_threshold")
    if cfg["workspace_bytes"] < 48:
        raise ValueError("workspace_bytes must hold at least three complex128 elements")
    if algorithm == "csr_nnz_panel_reduce":
        if cfg["workspace_bytes"] < 36 * cfg["block_n"]:
            raise ValueError("workspace_bytes cannot hold one row and one NNZ panel tile")
        if cfg["block_k"] > 4096 or cfg["block_n"] > 256:
            raise ValueError("NNZ panel tile exceeds supported bounds")


def workspace_geometry(n, element_bytes, cfg):
    """Bound numeric partial/reduction buffers, including an allocation transition."""
    if n <= 0 or element_bytes <= 0:
        raise ValueError("workspace geometry requires positive N and element size")
    wave = min(n, cfg["block_n"], cfg["workspace_bytes"] // (3 * element_bytes))
    if wave < 1:
        raise ValueError("workspace cannot hold one output column and reduction buffers")
    capacity = cfg["workspace_bytes"] // (3 * wave * element_bytes)
    return wave, capacity


def set_known_backends(backends):
    """Use the operator runtime registry rather than a separate platform list."""
    global BACKENDS
    BACKENDS = tuple(dict.fromkeys(backends))

