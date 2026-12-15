#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproduce finite mixed SpMV failures on HCU. No timing or tolerance changes."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import scipy.sparse as sp
import torch

# 35 historical combinations with finite failures, plus pkustk12 BF16
# (a dispatch-only mismatch). Each is checked on all three routes.
CASES = {
    "float16:float32": """EternityII_E Si87H76 TSOPF_RS_b162_c3 bbmat bibd_22_8 engine
        mc2depi model9 nos3 pkustk04 pkustk12 scircuit""",
    "bfloat16:float32": """Chebyshev4 Si87H76 atmosmodj bbmat bibd_22_8 bmwcra_1 c-64 c-72
        cz5108 engine mac_econ_fwd500 mc2depi model9 nos2 nos7 pkustk12 rajat30 rma10
        scircuit shipsec1 sme3Dc std1_Jac2_db thermomech_dK""",
    "bfloat16:bfloat16": "shipsec1",
}
OWNER = "csr_owner_state_stream_atomic"
BOUNDARY = "csr_rowboundary_stream_reduce"
SELECTIVE = "csr_owner_selective_tle_atomic"
ALGS = (OWNER, BOUNDARY, SELECTIVE)


def fingerprints(a, col, ptr, shape, x):
    # Same byte order and quantization point as tests/benchmark_utils.py.
    h = hashlib.sha256(f"csr:{tuple(shape)}:{str(a.dtype).split('.')[-1]}".encode())
    for t in (a, col.long(), ptr.long()):
        h.update(memoryview(t.contiguous().view(torch.uint8).numpy()))
    return h.hexdigest(), hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def segmented_sum(v, reverse=False):
    # Model a 64-lane inclusive scan with offsets 1, 2, 4, ... .
    # Only the last value of this segment is consumed.
    t = (v[::-1] if reverse else v).copy()
    stride = 1
    while stride < len(t):
        t[stride:] += t[:-stride]
        stride *= 2
    return t[-1]


def fragments(products, start, group_start, alg):
    """Model the perf run's default wave64 configurations, without emulating scheduling."""
    end = start + len(products)
    if alg == BOUNDARY:
        base = start - (start - group_start) % 128
        total = np.float32(0)
        for tile in range(base, end, 128):
            part = np.float32(0)
            for wave in (tile, tile + 64):
                lo, hi = max(start, wave), min(end, wave + 64)
                if lo < hi:
                    part += segmented_sum(products[lo-start:hi-start])
            total += part
        return [total]
    # One 256-element worker, four 64-lane rounds. With monotone owners,
    # no lane changes iff both adjacent full waves belong to this row.
    partials = []
    acc = np.zeros(64, np.float32)
    for wave in range(start - start % 64, end, 64):
        lo, hi = max(start-wave, 0), min(end-wave, 64)
        acc[lo:hi] += products[wave+lo-start:wave+hi-start]
        last = wave % 256 == 192 or wave + 64 >= end
        if not last and lo == 0 and end >= wave + 128:
            continue
        value = segmented_sum(acc[lo:hi], reverse=alg == SELECTIVE)
        acc.fill(0)
        if alg == SELECTIVE and not last and wave + 64 + lo < end:
            acc[lo] = value
        else:
            partials.append(value)
    return partials


def replay(products, start, group_start, alg, output_dtype):
    parts = fragments(products, start, group_start, alg)
    if not parts:
        return {0.0}
    # A match is evidence for an accumulation order, not a proof of the
    # hardware schedule. For many atomics only try two representative orders.
    orders = itertools.permutations(parts) if len(parts) <= 4 else [parts, parts[::-1]]
    values = [np.cumsum(v, dtype=np.float32)[-1] for v in orders]
    return set(torch.tensor(np.array(values)).to(output_dtype).double().tolist())


def load_case(path, combo):
    from tests.mtx_fast import load_csr
    dtype, output_dtype = (getattr(torch, s) for s in combo.split(":"))
    a, col, ptr, shape = load_csr(str(path), dtype=torch.float64, device="cpu")
    a = a.to(dtype)
    x = torch.randn((shape[1],), generator=torch.Generator().manual_seed(2026)).to(dtype)
    if not torch.isfinite(a).all() or not torch.isfinite(x).all():
        raise ValueError("nonfinite quantized input; this diagnostic targets finite failures")
    if max(*shape, a.numel()) > 2**31 - 1:
        raise ValueError("int32 index limit exceeded")
    hashes = fingerprints(a, col, ptr, shape, x)
    c, p = col.numpy(), ptr.numpy()
    host = sp.csr_matrix((a.double().numpy(), c, p), shape=shape)
    xd = x.double().numpy()
    golden = host @ xd
    mass = abs(host) @ abs(xd)
    # Every intermediate integer partial is exactly representable in FP32.
    # Exercise the same mixed input + output types with no rounding ambiguity.
    if np.diff(p).max(initial=0) * 2 >= 2**24:
        raise ValueError("row too long for integer control")
    weights = (np.arange(len(c), dtype=np.int32) % 5 - 2).astype(np.float32)
    signs = ((np.arange(shape[1], dtype=np.int64) * 48271 % 97 < 47) * 2 - 1).astype(np.float32)
    exact = sp.csr_matrix((weights, c, p), shape=shape) @ signs
    return dict(a=a.cuda(), x=x.cuda(), col=col.int().cuda(), ptr=ptr.int().cuda(), shape=shape,
                p=p, c=c, data=host.data, xd=xd, golden=golden, mass=mass, dtype=output_dtype,
                hashes=hashes, integer_a=torch.from_numpy(weights).to("cuda", dtype),
                integer_x=torch.from_numpy(signs).to("cuda", dtype),
                integer_y=torch.from_numpy(exact).to(output_dtype))


def apply(case, alg, a, x, dtype, repeats, config=None):
    import flagsparse as fs
    plan = fs.prepare_spmv_csr(a, case["col"], case["ptr"], case["shape"], op="non",
                               alg=alg, config=config)
    out = torch.empty(case["shape"][0], device=x.device, dtype=dtype)
    _, meta = fs.flagsparse_spmv_csr_run(plan, x, out=out, return_meta=True)
    expected = "float64" if a.dtype == torch.float32 else "float32"
    if (meta.get("alg_resolved") != alg or meta.get("compute_dtype") != expected
            or meta.get("uses_tle_raw") or meta.get("compiler_backend") != "hcu"):
        raise RuntimeError(f"unexpected route or precision: {meta}")
    if config is not None and config != meta["config"]:
        raise RuntimeError("control changed launch configuration")
    outputs = []
    for _ in range(repeats):
        out.fill_(float("nan"))
        if fs.flagsparse_spmv_csr_run(plan, x, out=out) is not out:
            raise RuntimeError("returned a different output")
        outputs.append(out.cpu())
    return torch.stack(outputs), meta["config"]


def inspect(case, alg, repeats, label, rows):
    from tests.pytest.accuracy_utils import close_tolerances
    a, x, dtype = case["a"], case["x"], case["dtype"]
    ys, cfg = apply(case, alg, a, x, dtype, repeats)
    # Widen the very same quantized values. The three registered FP32
    # input routes accumulate in FP64, then store FP32.
    required = {
        OWNER: dict(block_nnz=64, blocks_per_program=4, flush_mode="change", num_warps=1),
        BOUNDARY: dict(rows_per_program=8, block_nnz=128, num_warps=2),
        SELECTIVE: dict(nnz_per_warp=256, layout_mode="explicit", flush_mode="selective", num_warps=2),
    }[alg]
    if any(cfg.get(k) != v for k, v in required.items()):
        raise RuntimeError(f"unexpected parameters for FP32 replay: {cfg}")
    wide, _ = apply(case, alg, a.float(), x.float(), torch.float32, 2, cfg)
    integer, _ = apply(case, alg, case["integer_a"], case["integer_x"], dtype, 2, cfg)
    g = torch.from_numpy(case["golden"])
    ref = g.to(dtype)
    if not torch.isfinite(ref).all():
        raise ValueError("nonfinite output reference")
    rtol, atol = close_tolerances(dtype)
    strict = ~torch.isclose(ys, ref[None, :], rtol=rtol, atol=atol) | ~ys.isfinite()
    high_rtol, high_atol = close_tolerances(torch.float32)
    high_bad = (~torch.isclose(wide, g.float()[None, :], rtol=high_rtol, atol=high_atol)
                | ~wide.isfinite()).any(0)
    integer_bad = (integer != case["integer_y"][None, :]).any(0)
    varying = (ys != ys[:1]).any(0)
    # Conservative screen only. Never use this bound as a passing tolerance.
    # Normal FP16/BF16 products here fit in FP32. Account for final narrowing.
    p = case["p"]
    n = np.diff(p).astype(np.float64)
    u = 2.**-24
    bound = ((n+1)*u/(1-(n+1)*u) + (n+1)*2.**-52) * case["mass"]
    radius = torch.from_numpy(bound)
    outside = ((ys < (g-radius).float().to(dtype)) | (ys > (g+radius).float().to(dtype))
               | ~ys.isfinite()).any(0)
    affected = strict.any(0) | high_bad | integer_bad | outside
    matched = 0
    for i in affected.nonzero().flatten().tolist():
        l, h = int(p[i]), int(p[i+1])
        products = case["data"][l:h] * case["xd"][case["c"][l:h]]
        predicted = replay(products.astype(np.float32), l, int(p[i//8*8]), alg, dtype)
        actual = sorted(set(ys[:, i].double().tolist()))
        failing = set(ys[strict[:, i], i].double().tolist())
        match = bool(failing) and failing <= predicted
        matched += int(match)
        rows.writerow([*label, i, h-l, l % 64, float(g[i]), float(ref[i]), case["mass"][i],
                       float(bound[i]), int(strict[:, i].sum()), actual, sorted(predicted), int(match),
                       wide[:, i].tolist(), int(high_bad[i]), int(integer_bad[i]), int(outside[i])])
    return [*label, *case["hashes"], json.dumps(cfg, sort_keys=True), strict.sum(1).tolist(),
            int((varying & strict.any(0)).sum()),
            int(strict.any(0).sum()), matched, int(varying.sum()), int(high_bad.sum()),
            int(integer_bad.sum()), int(outside.sum())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="optional matrix stems")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--device", type=int, default=0, help="index among visible HCU devices")
    args = parser.parse_args()
    if not args.matrix_dir.is_dir() or args.repeats < 2:
        parser.error("need a matrix directory and at least two repeats")
    # mtx_fast also imports benchmark_utils by its script-level module name.
    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo / "src"), str(repo)]
    sys.path.append(str(repo / "tests"))
    if not torch.version.hip or not 0 <= args.device < torch.cuda.device_count():
        parser.error("select an available HIP device")
    torch.cuda.set_device(args.device)
    import flagsparse
    import triton
    from triton._flagtree_backend import FLAGTREE_BACKEND
    target = triton.runtime.driver.active.get_current_target()
    if (FLAGTREE_BACKEND != "hcu" or target.backend != "hip"
            or target.warp_size != 64 or Path(flagsparse.__file__).resolve() !=
            (Path(__file__).resolve().parents[1]/"src/flagsparse/__init__.py").resolve()):
        parser.error("requires this checkout on an HCU wave64 device")
    print(torch.__version__, torch.version.hip, triton.__version__, args.device,
          target, flagsparse.__file__, flush=True)
    torch.set_num_threads(1)
    paths = {}
    wanted = set(args.only or " ".join(CASES.values()).split())
    if not wanted <= set(" ".join(CASES.values()).split()):
        parser.error("unknown matrix name in --only")
    for path in args.matrix_dir.rglob("*.mtx"):
        if path.stem in wanted:
            if path.stem in paths:
                parser.error(f"duplicate name: {path.stem}")
            paths[path.stem] = path
    errors = len(wanted - paths.keys())
    if errors:
        print("missing:", sorted(wanted - paths.keys()))
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    with (args.output/"cases.csv").open("x", newline="") as summary, (args.output/"rows.csv").open("x", newline="") as detail:
        cases, rows = csv.writer(summary), csv.writer(detail)
        cases.writerow("matrix combo alg matrix_sha256 rhs_sha256 config failures_per_run varying_failed_rows failed_rows matched_rows varying_rows fp64_control_bad integer_bad outside_bound".split())
        rows.writerow("matrix combo alg row length offset64 golden64 reference abs_sum bound failures actual_values replay_values matched wide_values fp64_control_bad integer_bad outside_bound".split())
        for combo, names in CASES.items():
            for name in names.split():
                if name not in paths:
                    continue
                try:
                    case = load_case(paths[name], combo)
                except Exception:
                    traceback.print_exc()
                    errors += 1
                    continue
                for alg in ALGS:
                    try:
                        result = inspect(case, alg, args.repeats, (name, combo, alg), rows)
                        cases.writerow(result)
                        print(name, combo, alg, result[-6:], flush=True)
                        count += 1
                    except Exception:
                        traceback.print_exc()
                        errors += 1
                    summary.flush()
                    detail.flush()
                del case
    print(f"diagnosed={count}, collection_errors={errors}; see cases.csv and rows.csv")
    return int(errors > 0 or not count)


if __name__ == "__main__":
    sys.exit(main())
