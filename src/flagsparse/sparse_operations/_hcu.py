# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lazy HCU identity and versioned TLE capabilities; no driver initialization.

The HIP target is shared by AMD and HCU.  Neither ``torch.version.hip`` nor
Triton's language version identifies the compiler providing TLE lowering.
"""

from importlib import import_module, metadata
from functools import wraps


FLAGTREE_VERSION = "0.7.1a1+hcu3.6"
REVIEWED_TLE_PRIMITIVES = frozenset(("cumsum", "gpu.alloc", "gpu.copy", "gpu.local_ptr",
                                    "gpu.set_layout", "extract_tile", "raw.call", "raw.call_smem"))


def compiler_backend():
    try:
        return str(import_module("triton._flagtree_backend").FLAGTREE_BACKEND)
    except (ImportError, AttributeError):
        return "unknown"


def is_hcu_runtime():
    return compiler_backend() == "hcu"


def hcu_device_guard(function):
    """Bind an HCU entry point's kernels and timing to its input device.

    Modules install this wrapper only for the HCU compiler.  Prepared native
    formats expose ``data`` (legacy COO exposes ``data_non``); raw tensor
    arguments expose ``device`` directly. No driver is touched at decoration.
    """
    @wraps(function)
    def guarded(*args, **kwargs):
        device = None
        for argument in (*args, *kwargs.values()):
            device = getattr(argument, "device", None)
            if device is None:
                data = getattr(argument, "data", None)
                if data is None:
                    data = getattr(argument, "data_non", None)
                device = getattr(data, "device", None)
            if getattr(device, "type", None) == "cuda":
                break
            device = None
        if device is None:
            # Preserve each entry point's validation for missing/CPU inputs.
            return function(*args, **kwargs)
        from ._common import _ACCEL
        with _ACCEL.device(device):
            return function(*args, **kwargs)
    return guarded


def tle_unavailable_reason(required, *, backend="rocm", target="hip", subgroup_width=64,
                           package_version=None, compiler_backend=None, primitives=None):
    """Return a precise unsupported reason, without probing another GPU backend.

    Explicit arguments permit host-only policy tests.  Passing this gate is not
    a compilation or correctness certificate; unsupported primitives stay off.
    """
    if backend != "rocm" or target != "hip" or subgroup_width != 64:
        return "HCU TLE requires the HIP backend and a reported wave64 target"
    if package_version is None:
        try:
            package_version = metadata.version("flagtree")
        except metadata.PackageNotFoundError:
            return f"HCU TLE requires FlagTree {FLAGTREE_VERSION}; package not installed"
    if str(package_version) != FLAGTREE_VERSION:
        return f"HCU TLE requires reviewed FlagTree {FLAGTREE_VERSION}; installed {package_version}"
    if compiler_backend is None:
        compiler_backend = globals()["compiler_backend"]()
    if compiler_backend != "hcu":
        return f"HCU TLE requires the hcu compiler build; imported {compiler_backend}"
    if primitives is None:
        try:
            primitives = import_module("triton.backends.hcu.tle_supported").TLE_SUPPORTED_PRIMITIVES
        except (ImportError, AttributeError) as exc:
            return f"HCU TLE primitive declarations unavailable: {exc}"
    missing = sorted(set(required) - (set(primitives) & REVIEWED_TLE_PRIMITIVES))
    if missing:
        return f"HCU TLE primitives unsupported by this build: {', '.join(missing)}"
    return None
