"""Application-only Triton update for contiguous (N,) or row-major (N,B) states."""
import torch
import triton
import triton.language as tl


@triton.jit
def _update_kernel(product, personalization, bias, state_out, rhs_out, count,
                   B: tl.constexpr, ALPHA: tl.constexpr, DOUBLE: tl.constexpr,
                   BLOCK: tl.constexpr, WRITE_STATE: tl.constexpr, WRITE_RHS: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < count
    y = tl.load(product + idx, mask=valid, other=0.)
    v = tl.load(personalization + idx, mask=valid, other=0.)
    shift = tl.load(bias + idx % B, mask=valid, other=0.)
    if DOUBLE:
        value = y.to(tl.float64) * tl.full((BLOCK,), ALPHA, tl.float64) + v * shift
    else:
        value = y.to(tl.float32) * tl.full((BLOCK,), ALPHA, tl.float32) + v * shift
    if WRITE_STATE:
        tl.store(state_out + idx, value, mask=valid)
    if WRITE_RHS:
        tl.store(rhs_out + idx, value, mask=valid)


def launch(product, personalization, bias, state_out, rhs_out, alpha, *, write_state=True, write_rhs=True):
    tensors = (product, personalization, state_out, rhs_out)
    width = 1 if state_out.ndim == 1 else state_out.shape[1]
    if (state_out.ndim not in (1, 2) or bias.numel() != width
            or any(t.shape != state_out.shape for t in tensors)
            or any(t.device != state_out.device or not t.is_contiguous() for t in (*tensors, bias))):
        raise ValueError("expected contiguous, same-device PageRank buffers and one bias per column")
    count = state_out.numel()
    with torch.cuda.device(state_out.device):
        _update_kernel[(triton.cdiv(count, 256),)](
            product, personalization, bias, state_out, rhs_out, count,
            B=width, ALPHA=alpha, DOUBLE=state_out.dtype == torch.float64,
            BLOCK=256, WRITE_STATE=write_state, WRITE_RHS=write_rhs,
            num_warps=4, enable_fp_fusion=False)
