# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the reviewed HCU wave64 SpMV Raw ABI, independently of CUDA."""

from importlib import import_module, metadata
import hashlib
import json
from pathlib import Path
import re
import subprocess


def _tool_version_label(banner):
    # Vendor banners may embed authenticated build-repository URLs. Keep
    # version numbers in exported reports; the full banner still keys cache.
    match = re.search(r"(?:clang|LLVM) version\s+([\w.+-]+)", banner, re.IGNORECASE)
    return match.group(0) if match else "unrecognized version banner"


def prepare_hcu_raw(*, caps, alpha=False, hcu_resources=None):
    """Return ``(Raw handle, compiler metadata)`` for the active input device.

    The caller owns the device context and supplies capabilities from that
    device. Binding is host setup; LLVM compilation remains part of the first
    kernel launch. No AMD/NVIDIA implementation is accepted as an HCU alias.
    """
    from ._hcu import tle_unavailable_reason
    from ._spmv_csr_config import BackendCapabilityUnavailable

    reason = tle_unavailable_reason(
        ("raw.call",), backend=caps.backend, target=caps.target,
        subgroup_width=caps.subgroup_width,
    )
    if reason:
        raise BackendCapabilityUnavailable(reason)

    triton = import_module("triton")
    raw = import_module("triton.experimental.tle.raw")
    source = Path(__file__).with_name("_spmv_tle_hcu.hip")
    if not source.is_file():
        raise RuntimeError(f"missing packaged Raw HCU resource: {source}")

    def marker(*args, **kwargs):
        pass

    # HCU 0.7.1a1 registers this dialect explicitly. A named entry skips AST
    # inference when the translation unit contains multiple device helpers.
    if alpha:
        from ._spmv_csr_config import _AlphaRawSource
        compiled_source = _AlphaRawSource(source, hcu_resources=hcu_resources)
    else:
        compiled_source = source
    function = raw.dialect(
        name="hcu", file=compiled_source, extern_func_name="flagsparse_w1_spmv",
    )(marker)
    runtime = import_module(type(function).__module__)
    if getattr(function, "region_dialect", None) != "hcu":
        raise RuntimeError("HCU Raw resolved to a non-HCU compiler runtime")

    compiler = Path(runtime.HIPBackend.path_to_rocm_clang()).resolve()
    try:
        extractor = Path(runtime._resolve_llvm_tool("llvm-extract")).resolve()
    except RuntimeError as exc:
        if str(exc).startswith("cannot find llvm-extract:"):
            raise BackendCapabilityUnavailable(str(exc)) from exc
        raise
    # Use exactly the backend-selected DTK paths and target; never substitute
    # a system clang or force a guessed gfx target into an HCU compilation.
    if not compiler.is_file():
        raise BackendCapabilityUnavailable(f"HCU Raw DTK Clang unavailable: {compiler}")
    compiler_version = subprocess.check_output(
        [str(compiler), "--version"], text=True, stderr=subprocess.STDOUT,
    ).strip()
    extractor_version = subprocess.check_output(
        [str(extractor), "--version"], text=True, stderr=subprocess.STDOUT,
    ).strip()
    arch = runtime._offload_arch()
    compiler_flags = [
        "-x", "hip", "--offload-device-only", f"--offload-arch={arch}",
        function.opt_level, "-emit-llvm", "-S", "-", "-o", "-",
        *runtime._clang_flags(function.library),
    ]
    package_version = metadata.version("flagtree")
    source_hash = hashlib.sha256(function.code.encode("utf-8")).hexdigest()
    # A constexpr-bound Raw handle needs a source/toolchain cache identity.
    # Include the actual HCU target to distinguish devices in one process.
    identity = dict(
        source_sha256=source_hash, flagtree_version=package_version,
        triton_version=triton.__version__, compiler_path=str(compiler),
        compiler_version=compiler_version, compiler_flags=compiler_flags,
        extractor_path=str(extractor), extractor_version=extractor_version,
        entry="flagsparse_w1_spmv", raw_family="0.7", backend="hcu",
        alpha_translation_unit=alpha,
        subgroup_width=caps.subgroup_width,
    )
    function.cache_key = hashlib.sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    function.__triton_tle_raw_source_cache_key__ = function.cache_key
    function._flagsparse_raw_family = "0.7"
    function._flagsparse_raw_backend = "hcu"
    function._flagsparse_raw_subgroup_width = 64
    environment = dict(
        compiler_tier="raw-wave", flagtree_api="0.7.1a1-hcu-raw",
        flagtree_version=package_version, triton_version=triton.__version__,
        tle_module_path=runtime.__file__, raw_compiler=str(compiler),
        raw_compiler_version=_tool_version_label(compiler_version), raw_compiler_flags=compiler_flags,
        raw_compiler_version_sha256=hashlib.sha256(compiler_version.encode()).hexdigest(),
        raw_llvm_extract=str(extractor), raw_llvm_extract_version=_tool_version_label(extractor_version),
        raw_llvm_extract_version_sha256=hashlib.sha256(extractor_version.encode()).hexdigest(),
        raw_cache_key=function.cache_key, raw_compiled_source_sha256=source_hash,
        raw_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        raw_source_name=source.name, raw_source_path=str(source),
        raw_abi="global_address_space_1_single_entry", raw_subgroup_width=64,
        alpha_translation_unit=alpha,
        raw_arch_flags="compiler_owned_no_override", raw_target_arch=arch,
        toolchain_validation="unverified_compile_on_compute_node",
        fp_contract="off_separate_products_and_additions",
    )
    if hcu_resources is not None:
        environment.update(raw_tile_capacity=hcu_resources["tile_capacity"],
                           raw_shared_capacity_bytes=hcu_resources["scratch_bytes"])
        if "non_mode" in hcu_resources:
            environment.update(hcu_non_mode=hcu_resources["non_mode"], hcu_non_q=hcu_resources["non_q"])
    return function, environment
