"""Compare each fused step, including the pre-encoded next RHS, to the original."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from applications.pagerank.adaptive import iteration_step
from applications.pagerank.models import Mode, PRECISIONS, SolveConfig
from applications.pagerank.update_variants import Update

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")]


class IdentityProduct:
    def apply(self, rhs, *, out):
        return out.copy_(rhs)


@pytest.mark.parametrize("precision", ["fp16_fp16", "fp16_fp32", "fp32", "fp64"])
@pytest.mark.parametrize("shape", [(271,), (273, 3), (17, 32)])
@pytest.mark.parametrize("sinks", [False, True])
def test_fused_step(precision, shape, sinks):
    spec = PRECISIONS[precision]
    def empty(dtype):
        return torch.empty(shape, dtype=getattr(torch, dtype), device="cuda")
    v = empty(spec.state_dtype)
    v.copy_((torch.arange(v.numel(), device=v.device).reshape(shape) % 37) + 1)
    v /= v.sum(dim=0)
    def mode():
        return Mode(spec, IdentityProduct(), empty(spec.storage_dtype), empty(spec.output_dtype), v)
    plain, fused = mode(), mode()
    d = torch.zeros(shape[0], device=v.device, dtype=torch.bool)
    d[0] = sinks
    cfg = SolveConfig(scale=256)
    update = Update("fused" if sinks else "combined", fused, d, cfg, dangling_count=int(sinks))
    for initial in (v, v.flip(0)):
        state = initial * cfg.scale
        for i in range(4):
            expected, actual = torch.empty_like(state), torch.empty_like(state)
            iteration_step(state, expected, plain, d, alpha=cfg.alpha, scale=cfg.scale)
            update.step(state, actual, first=i == 0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(fused.rhs, expected.to(fused.rhs.dtype), rtol=0, atol=0)
            state = actual


@pytest.mark.parametrize("precision", ["fp16_fp16", "fp16_fp32", "fp32", "fp64"])
@pytest.mark.parametrize("sinks", [False, True])
def test_stream_restarts_with_poisoned_buffers(precision, sinks):
    spec = PRECISIONS[precision]
    v = torch.arange(1, 274, device="cuda", dtype=getattr(torch, spec.state_dtype))
    v = v / v.sum()
    def mode():
        return Mode(spec, IdentityProduct(), v.to(getattr(torch, spec.storage_dtype)).clone(),
                    v.to(getattr(torch, spec.output_dtype)).clone(), v)
    plain, fast = mode(), mode()
    d = torch.zeros_like(v, dtype=torch.bool)
    d[::17] = sinks
    cfg = SolveConfig(scale=256)
    update = Update("stream", fast, d, cfg, dangling_count=int(d.sum().item()))
    for initial in (v, v.flip(0)):
        fast.rhs.fill_(float("nan"))
        actual = expected = initial * cfg.scale
        for i in range(1, 12):
            expected = iteration_step(expected, torch.empty_like(v), plain, d, alpha=cfg.alpha, scale=cfg.scale)
            target = torch.full_like(v, float("nan"))
            observe = i in (5, 10, 11)
            update.step(actual, target, i == 1, need_state=observe)
            actual = target
            if observe or sinks or update.direct:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            else:
                assert actual.isnan().all()
            if not update.direct:
                torch.testing.assert_close(fast.rhs, expected.to(fast.rhs.dtype), rtol=0, atol=0)
        assert update.skipped_state_writes == (0 if sinks or update.direct else 8)
