# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-only HCU Raw ABI/binding checks and wave64 algorithm models.

These models test the lane schedule against scalar native-format references;
they do not claim to compile or validate the HIP source on a device.
"""

from bisect import bisect_right
import ast
import hashlib
import importlib.util
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "src/flagsparse/sparse_operations"
HCU_SOURCE = OPS / "_spmv_tle_hcu.hip"


def _wave_flush(owner, active, accum, output):
    """Model simultaneous HIP shuffle-up steps, with a full 64-lane wave."""
    previous = np.r_[-1, owner[:-1]]
    previous_active = np.r_[False, active[:-1]]
    following = np.r_[owner[1:], -1]
    following_active = np.r_[active[1:], False]
    head = ~active | ~previous_active | (previous != owner)
    head[0] = True
    tail = active & (~following_active | (following != owner))
    tail[-1] = active[-1]
    work = accum.copy()
    for distance in (1, 2, 4, 8, 16, 32):
        old_head, old_work = head.copy(), work.copy()
        for lane in range(distance, 64):
            if not old_head[lane]:
                work[lane] = old_work[lane - distance] + old_work[lane]
            head[lane] = old_head[lane] | old_head[lane - distance]
    for lane in np.flatnonzero(tail):
        output[owner[lane]] += work[lane]
    return int(active.any()), int(tail.sum())


def _stream_model(values, columns, owners_or_ptr, rhs, rows, *, coo, q,
                  reuse, flush_chunk, waves, conjugate=False):
    output = np.zeros(rows, dtype=np.result_type(values, rhs))
    searches = reuses = runs = flushes = chunks = 0
    for wave in range(waves):
        for first in range(wave * q, len(values), waves * q):
            active = np.zeros(64, dtype=bool)
            owner = np.full(64, -1, dtype=np.int64)
            ends = np.zeros(64, dtype=np.int64)
            accum = np.zeros(64, dtype=output.dtype)
            for k in range(0, q, 64):
                positions = first + k + np.arange(64)
                valid = (k + np.arange(64) < q) & (positions < len(values))
                next_owner = np.full(64, -1, dtype=np.int64)
                next_end = np.zeros(64, dtype=np.int64)
                for lane in np.flatnonzero(valid):
                    pos = positions[lane]
                    if coo:
                        next_owner[lane] = owners_or_ptr[pos]
                    elif reuse and active[lane] and pos < ends[lane]:
                        next_owner[lane], next_end[lane] = owner[lane], ends[lane]
                        reuses += 1
                    else:
                        row = bisect_right(owners_or_ptr, pos) - 1
                        next_owner[lane], next_end[lane] = row, owners_or_ptr[row + 1]
                        searches += 1
                changed = (valid != active) | (valid & (next_owner != owner))
                # This models an unsigned 64-bit vote, including lane 63.
                ballot = sum(int(flag) << lane for lane, flag in enumerate(changed | flush_chunk))
                if ballot:
                    f, r = _wave_flush(owner, active, accum, output)
                    flushes += f
                    runs += r
                    accum.fill(0)
                owner, ends, active = next_owner, next_end, valid
                for lane in np.flatnonzero(valid):
                    pos = positions[lane]
                    value = values[pos].conjugate() if conjugate else values[pos]
                    accum[lane] += value * rhs[columns[pos]]
                chunks += int(valid.any())
            f, r = _wave_flush(owner, active, accum, output)
            flushes += f
            runs += r
    return output, dict(searches=searches, reuses=reuses, runs=runs,
                        flushes=flushes, chunks=chunks)


def _row_model(values, columns, ptr, rhs, *, waves, conjugate=False):
    output = np.zeros(len(ptr) - 1, dtype=np.result_type(values, rhs))
    for wave in range(waves):
        for row in range(wave, len(output), waves):
            accum = np.zeros(64, dtype=output.dtype)
            for base in range(ptr[row], ptr[row + 1], 64):
                for lane in range(min(64, ptr[row + 1] - base)):
                    pos = base + lane
                    value = values[pos].conjugate() if conjugate else values[pos]
                    accum[lane] += value * rhs[columns[pos]]
            for distance in (32, 16, 8, 4, 2, 1):
                old = accum.copy()
                accum[:-distance] = old[:-distance] + old[distance:]
            output[row] = accum[0]
    return output


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("mode", ["row", "csr_stream", "coo_stream"])
@pytest.mark.parametrize("conjugate", [False, True])
def test_hcu_wave64_native_models_match_scalar_reference(dtype, mode, conjugate):
    rng = np.random.default_rng(487)
    lengths = np.array([0, 1, 31, 32, 33, 63, 64, 65, 0, 128, 517, 0], dtype=np.int64)
    ptr = np.r_[np.int64(0), np.cumsum(lengths)]
    owners = np.repeat(np.arange(len(lengths)), lengths)
    columns = rng.integers(0, 19, ptr[-1], dtype=np.int64)
    values = rng.integers(-4, 5, ptr[-1]).astype(dtype) / 4
    rhs = rng.integers(-4, 5, 19).astype(dtype) / 4
    if np.issubdtype(dtype, np.complexfloating):
        values += 1j * rng.integers(-3, 4, ptr[-1]).astype(dtype) / 4
        rhs += 1j * rng.integers(-3, 4, 19).astype(dtype) / 4
    if mode == "coo_stream":
        order = rng.permutation(len(values))
        values, columns, owners = values[order], columns[order], owners[order]
    reference = np.zeros(len(lengths), dtype=dtype)
    np.add.at(reference, owners, (values.conj() if conjugate else values) * rhs[columns])
    # Include a partial Q to verify the source's per-chunk tail guard as well
    # as the normal 128/256/512 configuration candidates.
    for waves in (1, 3, 8):
        if mode == "row":
            actual = _row_model(values, columns, ptr, rhs, waves=waves, conjugate=conjugate)
            np.testing.assert_array_equal(actual, reference)
            continue
        for q in (63, 128, 256, 512):
            for reuse, flush in ((False, False), (True, False), (True, True)):
                actual, counters = _stream_model(
                    values, columns, owners if mode == "coo_stream" else ptr,
                    rhs, len(lengths), coo=mode == "coo_stream", q=q,
                    reuse=reuse, flush_chunk=flush, waves=waves, conjugate=conjugate,
                )
                np.testing.assert_array_equal(actual, reference)
                if mode == "csr_stream":
                    assert counters["searches"] + counters["reuses"] == len(values)
                else:
                    assert counters["searches"] == counters["reuses"] == 0


@pytest.mark.parametrize("count", [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129])
def test_hcu_stream_empty_and_partial_waves(count):
    values = np.ones(count, dtype=np.float32)
    owners = np.arange(count, dtype=np.int64) % 3
    actual, _ = _stream_model(values, np.zeros(count, np.int64), owners,
                              np.ones(1, np.float32), 4, coo=True,
                              q=128, reuse=False, flush_chunk=False, waves=2)
    np.testing.assert_array_equal(actual, np.bincount(owners, minlength=4))


@pytest.mark.parametrize("lane", [32, 47, 63])
def test_hcu_owner_change_in_upper_half_triggers_full_wave_flush(lane):
    # The only owner change in the second chunk is above bit 31. Truncating
    # ballot to unsigned would merge this lane's old value into the new row.
    owners = np.zeros(128, dtype=np.int64)
    owners[64 + lane] = 1
    values = np.ones(128, dtype=np.float32)
    values[lane] = 9
    actual, _ = _stream_model(values, np.zeros(128, np.int64), owners,
                              np.ones(1, np.float32), 2, coo=True,
                              q=128, reuse=False, flush_chunk=False, waves=1)
    np.testing.assert_array_equal(actual, [135, 1])


def test_hcu_owner_search_preserves_int64_positions_and_empty_rows():
    ptr = [0, 0, (1 << 31) + 5, (1 << 31) + 5, (1 << 32) + 11]
    for pos, expected in [(0, 1), ((1 << 31) + 4, 1), ((1 << 31) + 5, 3), ((1 << 32) + 10, 3)]:
        lo, hi = 0, len(ptr) - 1
        while lo < hi:
            mid = lo + (hi - lo + 1) // 2
            if ptr[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        assert lo == expected == bisect_right(ptr, pos) - 1


@pytest.mark.parametrize("storage", ["float16", "bfloat16"])
@pytest.mark.parametrize("mode", ["row", "csr_stream", "coo_stream"])
def test_hcu_reduced_storage_products_accumulate_in_fp32(storage, mode):
    values = np.linspace(-0.9, 0.8, 195, dtype=np.float32)
    rhs = np.linspace(-0.7, 0.6, 13, dtype=np.float32)
    if storage == "float16":
        values, rhs = values.astype(np.float16).astype(np.float32), rhs.astype(np.float16).astype(np.float32)
    else:
        def quantize(array):
            bits = array.view(np.uint32)
            rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
            return rounded.view(np.float32)
        values, rhs = quantize(values), quantize(rhs)
    ptr = np.array([0, 0, 65, 65, 195], dtype=np.int64)
    owners = np.repeat(np.arange(4), np.diff(ptr))
    columns = np.arange(len(values), dtype=np.int64) % len(rhs)
    if mode == "coo_stream":
        order = np.random.default_rng(17).permutation(len(values))
        values, columns, owners = values[order], columns[order], owners[order]
    reference = np.zeros(4, dtype=np.float64)
    np.add.at(reference, owners, values.astype(np.float64) * rhs[columns].astype(np.float64))
    if mode == "row":
        actual = _row_model(values, columns, ptr, rhs, waves=2)
    else:
        actual, _ = _stream_model(values, columns, owners if mode == "coo_stream" else ptr,
                                  rhs, 4, coo=mode == "coo_stream", q=128,
                                  reuse=True, flush_chunk=False, waves=2)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("bits,expected", [
    (0x3F808000, 0x3F80), (0x3F818000, 0x3F82),
    (0xBF808000, 0xBF80), (0xBF818000, 0xBF82),
    (0x00000000, 0x0000), (0x80000000, 0x8000),
    (0x7F800000, 0x7F80), (0xFF800000, 0xFF80),
    (0x7F800001, 0x7FC0), (0xFF800001, 0xFFC0),
    (0x00008000, 0x0000), (0x00018000, 0x0002),
])
def test_hcu_bf16_bit_rounding_preserves_ties_specials_and_subnormals(bits, expected):
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        converted = (bits >> 16) | 0x0040
    else:
        converted = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF
    assert converted == expected


def test_hcu_raw_source_uses_matching_abi_and_hip_collectives():
    source = HCU_SOURCE.read_text(encoding="utf-8")
    cuda = (OPS / "_spmv_tle_cuda.cu").read_text(encoding="utf-8")
    signature = r'extern "C" __device__ void flagsparse_w1_spmv\((.*?)\)\s*\{'
    assert re.search(signature, source, re.S).group(1).split() == re.search(signature, cuda, re.S).group(1).split()
    assert "HCU_WAVE_SIZE = 64" in source
    assert "unsigned long long needs_flush=__ballot" in source
    assert "__popcll(__ballot" in source
    assert "const bool valid=k+lane<q && p<z;" in source
    assert "#pragma clang fp contract(off)" in source
    assert "#pragma clang fp reassociate(off)" in source
    assert "atomicAdd(" in source
    code = re.sub(r"//[^\n]*", "", source)
    assert not re.search(r"\b(?:asm|__global__)\b|__shfl_\w+_sync|cuda_fp|0xffffffff", code)
    # Legacy wave-private modes must remain barrier-free. New Alpha modes
    # exchange data between waves through LDS and require CTA barriers.
    legacy = code.split("#if defined(FLAGSPARSE_ALPHA_RAW)", 1)[0]
    assert "__syncthreads" not in legacy
    assert source.count('extern "C" __device__ void ') == 1


@pytest.fixture
def hcu_binding(monkeypatch, tmp_path):
    package = "_flagsparse_hcu_raw_test"
    parent = ModuleType(package)
    parent.__path__ = []
    monkeypatch.setitem(sys.modules, package, parent)
    policy = ModuleType(package + "._spmv_csr_config")
    policy.BackendCapabilityUnavailable = type("BackendCapabilityUnavailable", (RuntimeError,), {})
    tree = ast.parse((OPS / "_spmv_csr_config.py").read_text(encoding="utf-8"))
    adapter = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_AlphaRawSource")
    exec(compile(ast.Module(body=[adapter], type_ignores=[]), "raw-source-adapter", "exec"), policy.__dict__)
    monkeypatch.setitem(sys.modules, policy.__name__, policy)
    capability = ModuleType(package + "._hcu")
    calls = []
    capability.tle_unavailable_reason = lambda required, **kwargs: calls.append((required, kwargs))
    monkeypatch.setitem(sys.modules, capability.__name__, capability)
    spec = importlib.util.spec_from_file_location(package + "._spmv_hcu_raw", OPS / "_spmv_hcu_raw.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compiler, extractor = tmp_path / "clang", tmp_path / "llvm-extract"
    compiler.touch()
    extractor.touch()
    runtime = ModuleType("_fake_hcu_raw_runtime")
    runtime.__file__ = str(tmp_path / "runtime.py")
    runtime.HIPBackend = SimpleNamespace(path_to_rocm_clang=lambda: compiler)
    runtime._resolve_llvm_tool = lambda name: extractor
    runtime._offload_arch = lambda: "gfx936"
    runtime._clang_flags = lambda library: ["-fgpu-rdc", "-nogpulib", "-include", "hip/hip_runtime.h"]
    handle_type = type("HCUJITFunction", (), {"__module__": runtime.__name__})

    def dialect(**kwargs):
        calls.append(kwargs)
        def bind(marker):
            handle = handle_type()
            handle.code = kwargs["file"].read_text(encoding="utf-8")
            handle.region_dialect, handle.opt_level, handle.library = "hcu", "-O3", ""
            return handle
        return bind

    modules = {"triton": SimpleNamespace(__version__="3.6.0"),
               "triton.experimental.tle.raw": SimpleNamespace(dialect=dialect),
               runtime.__name__: runtime}
    monkeypatch.setattr(module, "import_module", modules.__getitem__)
    monkeypatch.setattr(module.metadata, "version", lambda name: "0.7.1a1+hcu3.6")
    monkeypatch.setattr(module.subprocess, "check_output", lambda command, **kwargs: f"{command[0]} DTK reviewed compiler")
    caps = SimpleNamespace(backend="rocm", target="hip", subgroup_width=64)
    return module, caps, runtime, capability, policy, calls


def test_hcu_raw_binding_uses_explicit_dialect_actual_caps_and_dtk_tools(hcu_binding):
    module, caps, runtime, capability, policy, calls = hcu_binding
    handle, metadata = module.prepare_hcu_raw(caps=caps)
    assert calls[0] == (("raw.call",), dict(backend="rocm", target="hip", subgroup_width=64))
    assert calls[1]["name"] == "hcu"
    assert calls[1]["extern_func_name"] == "flagsparse_w1_spmv"
    assert calls[1]["file"].suffix == ".hip"
    assert handle._flagsparse_raw_family == "0.7"
    assert handle._flagsparse_raw_subgroup_width == 64
    assert metadata["raw_compiler_flags"][:4] == ["-x", "hip", "--offload-device-only", "--offload-arch=gfx936"]
    assert metadata["raw_source_sha256"] == hashlib.sha256(HCU_SOURCE.read_bytes()).hexdigest()
    assert metadata["raw_compiled_source_sha256"] == hashlib.sha256(handle.code.encode("utf-8")).hexdigest()
    assert metadata["toolchain_validation"] == "unverified_compile_on_compute_node"
    same_handle, _ = module.prepare_hcu_raw(caps=caps)
    assert same_handle.cache_key == handle.cache_key
    runtime._offload_arch = lambda: "gfx942"
    other_handle, _ = module.prepare_hcu_raw(caps=caps)
    assert other_handle.cache_key != handle.cache_key


def test_hcu_pair_cache_identity_and_wave_boundary(hcu_binding):
    module, caps, *_ = hcu_binding
    options = dict(tile_capacity=1, scratch_bytes=0, vector_wave=True, non_mode=17, non_q=8)
    wave, _ = module.prepare_hcu_raw(caps=caps, alpha=True, hcu_resources=options)
    pair, _ = module.prepare_hcu_raw(caps=caps, alpha=True, hcu_resources=dict(options, vector_pair=True))
    assert wave.cache_key != pair.cache_key
    assert "#define FLAGSPARSE_HCU_VECTOR_PAIR 1" in pair.code
    assert "#define FLAGSPARSE_HCU_VECTOR_PAIR 1" not in wave.code
    for offset in (0, 1):
        for width in (1, 2, 4, 8, 16, 32, 64):
            for begin in (0, 1):
                for size in (0, 1, 2, 3, 2 * width - 1, 2 * width, 2 * width + 1, 513):
                    end = begin + size
                    peel = size > 0 and (offset + begin) % 2
                    seen = [begin] if peel else []
                    for lane in range(width):
                        p = begin + peel + 2 * lane
                        while p + 1 < end:
                            assert (offset + p) % 2 == 0
                            seen.extend((p, p + 1))
                            p += 2 * width
                        if p < end:
                            seen.append(p)
                    assert sorted(seen) == list(range(begin, end))


def test_hcu_raw_capability_rejection_precedes_raw_binding(hcu_binding):
    module, caps, runtime, capability, policy, calls = hcu_binding
    capability.tle_unavailable_reason = lambda required, **kwargs: "HCU wave64 required"
    with pytest.raises(policy.BackendCapabilityUnavailable, match="wave64"):
        module.prepare_hcu_raw(caps=caps)
    assert calls == []


def test_hcu_alpha_source_selection_and_cache_identity(hcu_binding):
    module, caps, runtime, capability, policy, calls = hcu_binding
    legacy, old_meta = module.prepare_hcu_raw(caps=caps)
    alpha, new_meta = module.prepare_hcu_raw(caps=caps, alpha=True)
    again, _ = module.prepare_hcu_raw(caps=caps, alpha=True)
    assert alpha.code == "#define FLAGSPARSE_ALPHA_RAW 1\n" + legacy.code
    assert alpha.cache_key == again.cache_key != legacy.cache_key
    assert alpha.__triton_tle_raw_source_cache_key__ == alpha.cache_key
    assert legacy.__triton_tle_raw_source_cache_key__ == legacy.cache_key
    assert new_meta["alpha_translation_unit"] and not old_meta["alpha_translation_unit"]
    assert new_meta["raw_source_sha256"] == old_meta["raw_source_sha256"]
    assert new_meta["raw_compiled_source_sha256"] != old_meta["raw_compiled_source_sha256"]
    assert HCU_SOURCE.read_text(encoding="utf-8") == legacy.code
    bindings = [call for call in calls if isinstance(call, dict)]
    assert all(call["extern_func_name"] == "flagsparse_w1_spmv" for call in bindings)


def test_hcu_non_raw_mode_and_width_change_compiled_identity(hcu_binding):
    module, caps, *_ = hcu_binding
    keys = set()
    for mode, q in [(16, 4), (17, 4), (17, 8), (18, 0), (21, 4), (22, 256)]:
        handle, info = module.prepare_hcu_raw(caps=caps, alpha=True,
            hcu_resources=dict(tile_capacity=256, scratch_bytes=8208, non_mode=mode, non_q=q))
        assert f"#define FLAGSPARSE_HCU_NON_MODE {mode}\n" in handle.code
        assert f"#define FLAGSPARSE_HCU_NON_Q {q}\n" in handle.code
        assert info["hcu_non_mode"] == mode and info["hcu_non_q"] == q
        assert handle.cache_key not in keys
        keys.add(handle.cache_key)


@pytest.mark.parametrize("mode,key", [(17, "vector_wave"), (21, "merge_grid"), (21, "nnz_wave")])
def test_hcu_wave_and_grid_are_separate_raw_sources(hcu_binding, mode, key):
    module, caps, *_ = hcu_binding
    options = dict(tile_capacity=256, scratch_bytes=8208, non_mode=mode, non_q=4)
    parent, _ = module.prepare_hcu_raw(caps=caps, alpha=True, hcu_resources=options)
    variant, _ = module.prepare_hcu_raw(caps=caps, alpha=True, hcu_resources=dict(options, **{key: True}))
    macro = f"#define FLAGSPARSE_HCU_{key.upper()} 1"
    assert macro in variant.code and macro not in parent.code
    assert parent.cache_key != variant.cache_key


def test_hcu_alpha_arena_specialization_is_bound_and_cache_distinct(hcu_binding):
    module, caps, *_ = hcu_binding
    small, meta = module.prepare_hcu_raw(caps=caps, alpha=True,
        hcu_resources=dict(tile_capacity=256, scratch_bytes=8208))
    large, _ = module.prepare_hcu_raw(caps=caps, alpha=True,
        hcu_resources=dict(tile_capacity=512, scratch_bytes=16400))
    assert "#define FLAGSPARSE_HCU_ALPHA_TILE 256\n" in small.code
    assert "#define FLAGSPARSE_HCU_ALPHA_SCRATCH_BYTES 8208\n" in small.code
    assert small.cache_key != large.cache_key
    assert meta["raw_tile_capacity"] == 256
    assert meta["raw_shared_capacity_bytes"] == 8208


def test_hcu_toolchain_metadata_does_not_export_authenticated_build_urls(hcu_binding, monkeypatch):
    module, caps, *_ = hcu_binding
    banner = "clang version 18.0.0 (https://builder:secret@example.invalid/build)"
    monkeypatch.setattr(module.subprocess, "check_output", lambda *args, **kwargs: banner)
    handle, meta = module.prepare_hcu_raw(caps=caps)
    assert meta["raw_compiler_version"] == "clang version 18.0.0"
    assert meta["raw_compiler_version_sha256"] == hashlib.sha256(banner.encode()).hexdigest()
    assert "secret" not in str(meta)


def test_hcu_raw_missing_clang_has_explicit_capability_reason(hcu_binding):
    module, caps, runtime, capability, policy, calls = hcu_binding
    runtime.HIPBackend.path_to_rocm_clang = lambda: ROOT / "missing-dtk-compiler"
    with pytest.raises(policy.BackendCapabilityUnavailable, match="DTK Clang unavailable"):
        module.prepare_hcu_raw(caps=caps)


def test_hcu_raw_missing_extractor_has_explicit_capability_reason(hcu_binding):
    module, caps, runtime, capability, policy, calls = hcu_binding
    def missing(name):
        raise RuntimeError("cannot find llvm-extract: /missing/dtk/bin/llvm-extract")
    runtime._resolve_llvm_tool = missing
    with pytest.raises(policy.BackendCapabilityUnavailable, match="cannot find llvm-extract"):
        module.prepare_hcu_raw(caps=caps)


@pytest.mark.parametrize("hcu", [False, True])
@pytest.mark.parametrize("return_time,return_meta,timing", [
    (False, False, False), (False, True, False),
    (True, False, False), (True, True, True),
])
@pytest.mark.parametrize("fail", [False, True])
def test_coo_measure_run_executes_events_and_callbacks_in_hcu_input_context(
        monkeypatch, hcu, return_time, return_meta, timing, fail):
    """Execute the production wrapper with real context-manager semantics."""
    import ast
    from contextlib import contextmanager

    tree = ast.parse((OPS / "spmv_coo.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "_coo_measure_run")
    package = "_hcu_coo_timing_test"
    parent = ModuleType(package)
    parent.__path__ = []
    monkeypatch.setitem(sys.modules, package, parent)
    runtime = ModuleType(package + "._spmm_csr_runtime")
    current, history = [0], []
    expected = 1 if hcu else 0

    @contextmanager
    def device(index):
        previous = current[0]
        current[0] = index
        history.append(("enter", index))
        try:
            yield
        finally:
            history.append(("exit", current[0]))
            current[0] = previous

    class Event:
        def __init__(self, **kwargs):
            assert kwargs == dict(enable_timing=True)
            history.append(("event", current[0]))
            assert current[0] == expected

        def record(self):
            history.append(("record", current[0]))
            assert current[0] == expected

        def synchronize(self):
            history.append(("synchronize", current[0]))
            assert current[0] == expected

        def elapsed_time(self, other):
            history.append(("elapsed", current[0]))
            assert current[0] == expected
            return 1.25

    class Phases:
        def __init__(self, enabled):
            self.enabled = enabled

        def results(self):
            assert current[0] == expected
            return dict(process_gpu_ms=0.25, compute_ms=0.75)

    runtime.Phases = Phases
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    accelerator = SimpleNamespace(device=device, Event=Event)
    namespace = dict(__name__=package + ".spmv_coo", __package__=package,
                     is_hcu_runtime=lambda: hcu, _ACCEL=accelerator,
                     _common_mod=SimpleNamespace(_ACCEL=accelerator))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(OPS / "spmv_coo.py"), "exec"), namespace)

    def execute(phases):
        history.append(("diagnostics" if phases.enabled else "execute", current[0]))
        assert current[0] == expected
        if fail:
            raise RuntimeError("injected compute failure")
        return "output", {"native": True}

    wrapper = namespace["_coo_measure_run"]
    if fail:
        with pytest.raises(RuntimeError, match="injected compute failure"):
            wrapper(execute, return_time, return_meta, timing, device=1)
    else:
        result = wrapper(execute, return_time, return_meta, timing, device=1)
        if not (return_time or return_meta):
            assert result == "output"
        else:
            assert result[0] == "output"
        if return_time:
            assert result[1] == 1.25
        if return_meta:
            metadata = result[-1]
            assert metadata["gpu_ms"] == 1.25
            if timing:
                assert metadata["process_gpu_ms"] == 0.25
        assert sum(kind == "diagnostics" for kind, _ in history) == int(timing)
    assert current[0] == 0
    assert sum(kind == "enter" for kind, _ in history) == int(hcu)
    assert sum(kind == "exit" for kind, _ in history) == int(hcu)
    assert sum(kind == "event" for kind, _ in history) == 2 * int(return_time or return_meta or timing)
