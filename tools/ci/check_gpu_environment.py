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

"""Validate and record CUDA or HIP/DCU runtime capabilities before GPU tests."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# Support both `python tools/ci/check_gpu_environment.py` and package imports.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ci.flagtree_environment import _same_path, collect_flagtree_identity, flagtree_identity_errors


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    required = parser.add_mutually_exclusive_group()
    required.add_argument(
        "--require-cuda",
        action="store_true",
        help="Require a native CUDA PyTorch build and an available device (HIP does not qualify).",
    )
    required.add_argument("--require-hip", action="store_true", help="Require a HIP/DCU PyTorch build and an available device.")
    required.add_argument("--require-hcu", action="store_true", help="Require HIP with the actual FlagTree HCU compiler build.")
    required.add_argument("--require-gpu", action="store_true", help="Require an available CUDA or HIP device, detected automatically.")
    parser.add_argument("--require-triton", action="store_true", help="Require a matching Triton target and a successful native JIT, kernel launch and result check.")
    parser.add_argument("--require-flagtree", action="store_true", help="Also verify that loaded Triton belongs to FlagTree installed in this Python environment; implies --require-triton.")
    parser.add_argument("--expected-triton-version", help="Require FlagTree's actual Triton version, e.g. 3.6 matches the 3.6 series; implies --require-flagtree.")
    parser.add_argument("--expected-python-prefix", help="Require the calling parent's Python environment prefix.")
    parser.add_argument("--require-hcu-tle", action="store_true", help="Require reviewed HCU 0.7.1a1+hcu3.6 SMEM/layout declarations.")
    parser.add_argument("--require-hcu-raw", action="store_true", help="Also check HCU Raw declarations and DTK compiler/extractor (no Raw kernel compilation).")
    parser.add_argument(
        "--min-device-count",
        type=int,
        default=1,
        help="Minimum visible device count when a GPU runtime is required.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Optional JSON path for environment metadata.",
    )
    return parser.parse_args()


def cuda_csr_sources() -> Dict[str, Any]:
    """Check imports in the actual runner, before any measured work."""
    src = Path(os.environ["FLAGSPARSE_CUDA_CSR_REPO"]).resolve(strict=True) / "src"
    files = {}
    digest = hashlib.sha256()
    for name in ("__init__", "spmv_csr", "_spmv_csr_config", "_spmv_csr_kernels",
                 "_spmv_csr_nnz", "_spmv_cuda_launch", "_spmv_csr_benchmark", "_spmv_tle_cuda"):
        package = "flagsparse" if name == "__init__" else "flagsparse.sparse_operations"
        suffix = ".cu" if name == "_spmv_tle_cuda" else ".py"
        path = src.joinpath(*package.split("."), name + suffix)
        if suffix == ".py":
            module = importlib.import_module(package if name == "__init__" else f"{package}.{name}")
            if Path(module.__file__).resolve() != path.resolve(strict=True):
                raise RuntimeError(f"Unexpected FlagSparse import: {module.__file__}, expected {path}")
        files[name] = str(path)
        digest.update(path.relative_to(src).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return {"csr_source_sha256": digest.hexdigest(), "sources": files}


def _cuda_csr_environment() -> Dict[str, Any]:
    # Probe the configured paths explicitly. tempfile can silently fall back
    # to another filesystem if its preferred directory is full.
    dirs = {}
    for key in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "CUPY_CACHE_DIR",
                "TRITON_HOME", "TRITON_CACHE_DIR"):
        if key not in os.environ:  # Hand-activated sessions may omit optional caches.
            continue
        path = Path(os.environ[key])
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path) as probe:
            probe.write(b"x" * 4096)
            probe.flush()
            os.fsync(probe.fileno())
        dirs[key] = {"path": str(path), "filesystem_free_bytes": shutil.disk_usage(path).free}
    profilers = {}
    for name in ("nsys", "ncu"):
        program = shutil.which(name)
        if not program:
            profilers[name] = {"error": "not found on PATH"}
            continue
        try:
            result = subprocess.run([program, "--version"], capture_output=True, text=True, timeout=10)
            profilers[name] = {"path": program, "version": (result.stdout + result.stderr).strip(),
                               "exit_code": result.returncode}
        except (OSError, subprocess.TimeoutExpired) as exc:
            profilers[name] = {"path": program, "error": str(exc)}
    if profilers["nsys"].get("exit_code") != 0:
        print("WARNING: nsys --version failed or was unavailable. Check Nsight Systems before tracing.",
              file=sys.stderr)
    return {"directories": dirs, "profilers": profilers, **cuda_csr_sources()}


def _nvidia_smi() -> Dict[str, Any]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {"available": False, "error": "nvidia-smi not found"}

    proc = subprocess.run(
        [
            nvidia_smi,
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "available": proc.returncode == 0,
        "return_code": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _torch_cuda_metadata() -> Dict[str, Any]:
    metadata: Dict[str, Any] = {}
    try:
        import torch
    except Exception as exc:
        metadata["torch_import_error"] = repr(exc)
        metadata["cuda_available"] = False
        metadata["cuda_device_count"] = 0
        return metadata

    metadata["torch_version"] = getattr(torch, "__version__", "unknown")
    metadata["torch_module_path"] = getattr(torch, "__file__", None)
    metadata["torch_cuda_version"] = getattr(torch.version, "cuda", None)
    metadata["torch_hip_version"] = getattr(torch.version, "hip", None)
    metadata["backend"] = ("rocm" if metadata["torch_hip_version"] else
                           "cuda" if metadata["torch_cuda_version"] else "cpu")
    metadata["cuda_available"] = bool(torch.cuda.is_available())
    metadata["cuda_device_count"] = (
        int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    )
    devices: List[Dict[str, Any]] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": f"{properties.major}.{properties.minor}",
                    "total_memory": int(properties.total_memory),
                    "gcn_arch_name": getattr(properties, "gcnArchName", None),
                    "warp_size": getattr(properties, "warp_size", getattr(properties, "warpSize", None)),
                    "multiprocessor_count": getattr(properties, "multi_processor_count", None),
                }
            )
    metadata["devices"] = devices
    return metadata


def _triton_metadata(available: bool) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    try:
        import triton
        result["version"] = getattr(triton, "__version__", "unknown")
        result["module_path"] = getattr(triton, "__file__", None)
        try:
            result["compiler_backend"] = importlib.import_module("triton._flagtree_backend").FLAGTREE_BACKEND
        except (ImportError, AttributeError):
            result["compiler_backend"] = "unknown"
        if result["compiler_backend"] == "hcu":
            try:
                result["tle_primitives"] = list(importlib.import_module(
                    "triton.backends.hcu.tle_supported").TLE_SUPPORTED_PRIMITIVES)
            except (ImportError, AttributeError) as exc:
                result["tle_error"] = repr(exc)
        if available:
            target = triton.runtime.driver.active.get_current_target()
            result["target"] = {"backend": target.backend, "arch": str(target.arch),
                                "warp_size": target.warp_size}
    except Exception as exc:
        result["error"] = repr(exc)
    return result


def _hcu_raw_metadata() -> Dict[str, Any]:
    result: Dict[str, Any] = {"kernel_compilation": "not_run"}
    try:
        runtime = importlib.import_module("triton.experimental.tle.raw.hcu.runtime")
        paths = {"clang": runtime.HIPBackend.path_to_rocm_clang(),
                 "llvm_extract": runtime._resolve_llvm_tool("llvm-extract")}
        for name, path in paths.items():
            proc = subprocess.run([str(path), "--version"], text=True, capture_output=True,
                                  check=True, timeout=15)
            result[name] = {"path": str(path), "version": proc.stdout.strip()}
        result["arch"] = runtime._offload_arch()
    except Exception as exc:
        result["error"] = repr(exc)
    return result


def _run_triton_smoke() -> Dict[str, Any]:
    """Compile and launch ordinary Triton on the current CUDA/HIP device.

    This validates the driver/compiler path without relying on FlagSparse or
    TLE/Raw. It is an environment gate, not operator accuracy or performance
    evidence. Both PyTorch CUDA and HIP builds expose devices as ``cuda``.
    """
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def affine_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(X + offsets, offsets < N, 0)
        tl.store(Y + offsets, values * 2.0 + 1.0, offsets < N)

    index = torch.cuda.current_device()
    device = torch.device("cuda", index)
    # Odd length exercises a masked tail; integer-valued results are exact in
    # FP32, so no permissive numeric tolerance can hide a failed write.
    count = 257
    source = torch.arange(count, dtype=torch.float32, device=device)
    output = torch.full_like(source, float("nan"))
    affine_kernel[(triton.cdiv(count, 128),)](source, output, count, 128)
    torch.cuda.synchronize(device)
    expected = source * 2.0 + 1.0
    if not torch.equal(output, expected):
        raise RuntimeError("Native Triton smoke kernel produced incorrect or nonfinite values")
    return dict(status="PASS", device=str(device), device_index=index,
                elements=count, dtype="float32", operation="2*x+1",
                kernel_kind="native_triton_no_tle", scope="current_device_only",
                jit_launch_verified=True)


def _triton_smoke_metadata(metadata: Dict[str, Any], *, required: bool) -> Dict[str, Any]:
    if not required:
        return dict(status="NOT_RUN", reason="Triton execution was not required")
    if not metadata.get("cuda_available"):
        return dict(status="NOT_RUN", reason="No available CUDA/HIP device")
    triton = metadata.get("triton", {})
    if triton.get("error") or not triton.get("target"):
        return dict(status="NOT_RUN", reason="Triton compiler target unavailable")
    try:
        return _run_triton_smoke()
    except Exception as exc:
        return dict(status="FAILED", error=repr(exc), traceback=traceback.format_exc(),
                    jit_launch_verified=False)


def validation_errors(metadata: Dict[str, Any], args: argparse.Namespace) -> List[str]:
    errors = []
    raw = getattr(args, "require_hcu_raw", False)
    tle = getattr(args, "require_hcu_tle", False) or raw
    hcu = getattr(args, "require_hcu", False) or tle
    flagtree_required = getattr(args, "require_flagtree", False) or bool(getattr(args, "expected_triton_version", None))
    expected_prefix = getattr(args, "expected_python_prefix", None)
    if expected_prefix and not _same_path(metadata.get("prefix", ""), expected_prefix):
        errors.append(f"Python environment prefix changed: expected {expected_prefix!r}, got {metadata.get('prefix')!r}.")
    if flagtree_required:
        errors.extend(flagtree_identity_errors(metadata.get("flagtree_identity", {}),
                                               getattr(args, "expected_triton_version", None)))
    if args.require_cuda or args.require_hip or args.require_gpu or hcu:
        expected = "rocm" if args.require_hip or hcu else "cuda" if args.require_cuda else None
        if not metadata.get("cuda_available"):
            errors.append("An accelerator is required but torch.cuda.is_available() is false (this API also covers HIP).")
        if expected and metadata.get("backend") != expected:
            errors.append(f"Expected {expected} runtime, detected {metadata.get('backend', 'unavailable')}.")
        if int(metadata.get("cuda_device_count", 0)) < args.min_device_count:
            errors.append(f"Visible device count is below required {args.min_device_count}.")
    if args.require_triton or hcu or flagtree_required:
        triton = metadata.get("triton", {})
        target = triton.get("target", {})
        expected_target = {"rocm": "hip", "cuda": "cuda"}.get(metadata.get("backend"))
        if triton.get("error") or not target:
            errors.append(f"Triton compiler target unavailable: {triton.get('error', 'no active device')}.")
        elif expected_target and target.get("backend") != expected_target:
            errors.append(f"Triton target {target.get('backend')!r} does not match runtime {metadata.get('backend')!r}.")
        smoke = metadata.get("triton_smoke", {})
        if smoke.get("status") != "PASS":
            errors.append("Native Triton compile/launch/result check did not pass: "
                          f"{smoke.get('error', smoke.get('reason', 'execution probe missing'))}.")
    if hcu and metadata.get("triton", {}).get("compiler_backend") != "hcu":
        errors.append("HCU requires triton._flagtree_backend.FLAGTREE_BACKEND == 'hcu'; HIP alone is insufficient.")
    if tle:
        triton = metadata.get("triton", {})
        if metadata.get("flagtree") != "0.7.1a1+hcu3.6":
            errors.append("HCU TLE requires reviewed flagtree==0.7.1a1+hcu3.6.")
        if triton.get("target", {}).get("warp_size") != 64:
            errors.append("Reviewed HCU TLE profiles require wave64.")
        required = {"gpu.alloc", "gpu.local_ptr", "gpu.set_layout"}
        if raw:
            required.add("raw.call")
        missing = required - set(triton.get("tle_primitives", ()))
        if missing:
            errors.append(f"HCU TLE declarations missing: {', '.join(sorted(missing))}.")
    if raw:
        tools = metadata.get("hcu_raw", {})
        if tools.get("error") or not tools.get("clang") or not tools.get("llvm_extract"):
            errors.append(f"HCU Raw toolchain unavailable: {tools.get('error', 'missing compiler/extractor')}.")
    return errors


def _write_metadata(path: Path, metadata: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")


def main() -> int:
    args = _parse_args()
    metadata: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "visible_devices": {key: os.environ.get(key) for key in
                            ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")},
    }
    if os.environ.get("FLAGSPARSE_CUDA_CSR_REPO"):
        metadata["cuda_csr"] = _cuda_csr_environment()
    metadata.update(_torch_cuda_metadata())
    metadata["triton"] = _triton_metadata(bool(metadata.get("cuda_available")))
    flagtree_required = getattr(args, "require_flagtree", False) or bool(getattr(args, "expected_triton_version", None))
    identity_errors = []
    if flagtree_required:
        metadata["flagtree_identity"] = collect_flagtree_identity()
        identity_errors = flagtree_identity_errors(metadata["flagtree_identity"],
                                                  getattr(args, "expected_triton_version", None))
    require_execution = (args.require_triton or args.require_hcu
                         or args.require_hcu_tle or args.require_hcu_raw or flagtree_required)
    expected_prefix = getattr(args, "expected_python_prefix", None)
    prefix_mismatch = expected_prefix and not _same_path(expected_prefix, sys.prefix)
    if identity_errors or prefix_mismatch:
        metadata["triton_smoke"] = dict(status="NOT_RUN", reason="Python/FlagTree identity validation failed before JIT")
    else:
        metadata["triton_smoke"] = _triton_smoke_metadata(metadata, required=require_execution)
    if args.require_hcu_raw and metadata["triton"].get("compiler_backend") == "hcu":
        metadata["hcu_raw"] = _hcu_raw_metadata()
    if metadata.get("backend") != "rocm":
        metadata["nvidia_smi"] = _nvidia_smi()
    for package in ("hip-python", "flagtree"):
        try:
            metadata[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            metadata[package] = None
    errors = validation_errors(metadata, args)
    metadata["validation_errors"] = errors

    if args.metadata:
        _write_metadata(args.metadata, metadata)

    print(json.dumps(metadata, indent=2, sort_keys=True))

    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
