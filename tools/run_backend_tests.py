#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the test suite owned by one FlagSparse backend profile."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUITES_DIR = ROOT / "tests" / "backends"


def load_suite(backend: str) -> dict[str, object]:
    """Load and minimally validate one backend-owned suite description."""
    path = SUITES_DIR / backend / "suite.json"
    if not path.is_file():
        raise ValueError(f"unknown backend {backend!r}; expected {path}")
    with path.open(encoding="utf-8") as stream:
        suite = json.load(stream)
    required = {
        "backend",
        "selector",
        "capi_backend",
        "capi_buildable",
        "pytest_paths",
        "benchmark_runner",
    }
    missing = required.difference(suite)
    if missing:
        raise ValueError(
            f"{path} is missing required keys: {', '.join(sorted(missing))}"
        )
    if suite["backend"] != backend:
        raise ValueError(
            f"{path} declares backend {suite['backend']!r}, expected {backend!r}"
        )
    return suite


def backend_choices() -> list[str]:
    return sorted(path.parent.name for path in SUITES_DIR.glob("*/suite.json"))


def resolve_backend(requested: str) -> str:
    """Resolve aliases/auto without treating HIP's torch.cuda API as NVIDIA."""
    aliases = {"hip": "rocm", "dcu": "rocm", "metax": "maca", "mthreads": "musa"}
    if requested != "auto":
        return aliases.get(requested, requested)
    override = os.environ.get("FLAGSPARSE_BACKEND", "").strip().lower()
    if override:
        backend = aliases.get(override, override)
        if backend not in backend_choices():
            raise ValueError(f"unsupported FLAGSPARSE_BACKEND={override!r}")
        return backend
    source = str(ROOT / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    try:
        common = importlib.import_module("flagsparse.sparse_operations._common")
        backend = aliases.get(common._backend_name(), common._backend_name())
    except ImportError:
        # The environment checker will give a precise missing Triton error.
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise ValueError("auto detection requires the target PyTorch runtime; use --backend for a dry run") from exc
        backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
    if backend not in backend_choices():
        raise ValueError(f"no test profile for detected backend {backend!r}")
    return backend


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto", choices=["auto", "hip", "dcu", *backend_choices()])
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved command without requiring or executing a GPU runtime.")
    parser.add_argument("--require-flagtree", action="store_true", help="Require this Python environment's FlagTree before CUDA/HIP tests.")
    parser.add_argument("--expected-triton-version", help="Optional expected Triton major.minor, e.g. 3.6; enables the FlagTree check.")
    parser.add_argument(
        "--phase", choices=("accuracy", "benchmark", "both"), default="accuracy"
    )
    parser.add_argument("--mode", choices=("quick", "normal"), default="quick")
    parser.add_argument(
        "--ops", help="Comma-separated operator ids passed to the shared runner."
    )
    parser.add_argument("--gpus", help="GPU ids passed to the shared runner.")
    parser.add_argument(
        "--results-dir", help="Result directory passed to the shared runner."
    )
    parser.add_argument(
        "--benchmark-input", help="Benchmark input passed to the shared runner."
    )
    parser.add_argument(
        "--benchmark-warmup",
        type=int,
        help="Benchmark warmup passed to the shared runner.",
    )
    parser.add_argument(
        "--benchmark-iters",
        type=int,
        help="Benchmark iterations passed to the shared runner.",
    )
    args, extra = parser.parse_known_args()

    try:
        suite = load_suite(resolve_backend(args.backend))
    except ValueError as exc:
        parser.error(str(exc))
    runner_phase = "performance" if args.phase == "benchmark" else args.phase
    command = [
        sys.executable,
        str(ROOT / str(suite["benchmark_runner"])),
        "--phase",
        runner_phase,
        "--mode",
        args.mode,
    ]
    for option, value in (
        ("--ops", args.ops),
        ("--gpus", args.gpus),
        ("--results-dir", args.results_dir),
        ("--benchmark-input", args.benchmark_input),
        ("--benchmark-warmup", args.benchmark_warmup),
        ("--benchmark-iters", args.benchmark_iters),
    ):
        if value is not None:
            command.extend((option, str(value)))
    command.extend(extra)

    env = os.environ.copy()
    env["FLAGSPARSE_BACKEND"] = str(suite["selector"])
    source_dir = str(ROOT / "src")
    env["PYTHONPATH"] = source_dir + os.pathsep + env.get("PYTHONPATH", "")
    print(
        f"backend={suite['backend']} selector={suite['selector']} "
        f"capi={suite['capi_backend']} buildable={suite['capi_buildable']}",
        flush=True,
    )
    if args.dry_run:
        print(json.dumps({"command": command, "FLAGSPARSE_BACKEND": env["FLAGSPARSE_BACKEND"]}, indent=2))
        return 0
    if suite["backend"] in ("cuda", "rocm"):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from run_flagsparse_pytest import _base_env, parse_gpus

        gpu_ids = parse_gpus(args.gpus or "0")
        for gpu_id in gpu_ids:
            try:
                child_env = _base_env(ROOT, gpu_id, source_env=env)
            except ValueError as exc:
                parser.error(str(exc))
            # Checking only the parent permits --gpus 999 to produce an all-SKIP
            # accuracy run. Probe the exact mask each worker will inherit.
            check = [sys.executable, str(ROOT / "tools/ci/check_gpu_environment.py"),
                     "--require-hip" if suite["backend"] == "rocm" else "--require-cuda",
                     "--require-triton"]
            if args.require_flagtree or args.expected_triton_version:
                check.extend(("--require-flagtree", "--expected-python-prefix", sys.prefix))
                if args.expected_triton_version:
                    check.extend(("--expected-triton-version", args.expected_triton_version))
            if args.results_dir:
                name = "gpu_environment.json" if len(gpu_ids) == 1 else f"gpu_environment_{gpu_id}.json"
                check.extend(("--metadata", str(Path(args.results_dir) / name)))
            result = subprocess.run(check, cwd=ROOT, env=child_env, check=False)
            if result.returncode:
                return result.returncode
    elif args.require_flagtree or args.expected_triton_version:
        parser.error("--require-flagtree/--expected-triton-version preflight currently supports CUDA/HIP profiles only")
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
