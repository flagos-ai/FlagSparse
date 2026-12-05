# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HCU Alpha CSR row staging with explicit layouts and CTA synchronization.

Imported only after the exact HCU capability gate. Uses no Raw, asynchronous
pipeline, warp specialization, named barriers, or NVIDIA lane instructions.
"""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle


def alpha_layout(config):
    gpu = tle.gpu
    parent = gpu.BlockEncoding([1, 1], [64 // config["lane_columns"], config["lane_columns"]],
                               [config["num_warps"], 1], [1, 0])
    return parent, gpu.SlicedEncoding(1, parent), gpu.SlicedEncoding(0, parent)


@triton.jit
def alpha_hcu_kernel(A, I, P, B, C, M, N,
                     B0: tl.constexpr, B1: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr,
                     R: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, LANES: tl.constexpr,
                     ACC: tl.constexpr, LAYOUT: tl.constexpr):
    r = tle.gpu.set_layout(tl.arange(0, R), LAYOUT[1])
    k = tle.gpu.set_layout(tl.arange(0, K), LAYOUT[2])
    n = tle.gpu.set_layout(tl.arange(0, BN), LAYOUT[2])
    # Widen before tile/stride products: a valid strided output may address
    # more than INT32_MAX elements even when both dimensions fit int32.
    first_row = tl.program_id(0).to(tl.int64) * R
    rows = first_row + r.to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BN + n.to(tl.int64)
    start = tl.load(P + rows, rows < M, 0).to(tl.int64)
    end = tl.load(P + rows + 1, rows < M, 0).to(tl.int64)
    # Reducing the sliced row layout to a scalar creates an invalid rank-zero
    # SliceEncoding in HCU 0.7. Keep this CTA-wide loop bound scalar so all
    # lanes take the same iterations and barriers, including partial tiles.
    longest = tl.full((), 0, tl.int64)
    for row_offset in tl.static_range(R):
        control_row = first_row + row_offset
        control_start = tl.load(P + control_row, control_row < M, 0).to(tl.int64)
        control_end = tl.load(P + control_row + 1, control_row < M, 0).to(tl.int64)
        longest = tl.maximum(longest, control_end - control_start)
    # Literal allocation types are required by the reviewed HCU frontend.
    if ACC == tl.float64:
        values = tle.gpu.alloc((R, K), tl.float64, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    else:
        values = tle.gpu.alloc((R, K), tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    indices = tle.gpu.alloc((R, K), tl.int32, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    stage_r = tle.gpu.set_layout(tl.broadcast_to(r[:, None], (R, K)), LAYOUT[0])
    stage_k = tle.gpu.set_layout(tl.broadcast_to(k[None, :], (R, K)), LAYOUT[0])
    # Neighboring narrow row groups otherwise access identical LDS banks.
    # XOR rotates each row's power-of-two chunk without padding allocations;
    # apply the identical permutation to both producer and consumer offsets.
    shared_k = stage_k ^ ((stage_r * LANES) % K)
    ptr_a = tle.gpu.set_layout(tle.gpu.local_ptr(values, (stage_r, shared_k)), LAYOUT[0])
    ptr_i = tle.gpu.set_layout(tle.gpu.local_ptr(indices, (stage_r, shared_k)), LAYOUT[0])
    out_r = tle.gpu.set_layout(tl.broadcast_to(r[:, None], (R, BN)), LAYOUT[0])
    acc = tle.gpu.set_layout(tl.zeros((R, BN), ACC), LAYOUT[0])
    base = tl.full((), 0, tl.int64)
    while base < longest:
        pos = start[:, None] + base + stage_k
        valid = (rows[:, None] < M) & (pos < end[:, None])
        a = tle.gpu.set_layout(tl.load(A + pos, valid, 0), LAYOUT[0])
        idx = tle.gpu.set_layout(tl.load(I + pos, valid, 0).to(tl.int32), LAYOUT[0])
        # R*K covers all physical lanes: each slot has a single writer.
        # Tail slots are explicitly reset on every overwrite.
        tl.store(ptr_a, a)
        tl.store(ptr_i, idx)
        tl.debug_barrier()
        for j in tl.static_range(K):
            sj = tle.gpu.set_layout(tl.full((R, BN), j, tl.int32) ^ ((out_r * LANES) % K), LAYOUT[0])
            active = (rows[:, None] < M) & (start[:, None] + base + j < end[:, None]) & (cols[None, :] < N)
            active = tle.gpu.set_layout(active, LAYOUT[0])
            pa = tle.gpu.set_layout(tle.gpu.local_ptr(values, (out_r, sj)), LAYOUT[0])
            pi = tle.gpu.set_layout(tle.gpu.local_ptr(indices, (out_r, sj)), LAYOUT[0])
            value = tl.load(pa, active, 0).to(ACC)
            column = tl.load(pi, active, 0).to(tl.int64)
            rhs = tl.load(B + column * B0 + cols[None, :] * B1, active, 0).to(ACC)
            acc += value * rhs
        tl.debug_barrier()
        base += K
    ptr_c = tle.gpu.set_layout(C + rows[:, None] * C0 + cols[None, :] * C1, LAYOUT[0])
    mask = tle.gpu.set_layout((rows[:, None] < M) & (cols[None, :] < N), LAYOUT[0])
    tl.store(ptr_c, tle.gpu.set_layout(acc, LAYOUT[0]), mask)
