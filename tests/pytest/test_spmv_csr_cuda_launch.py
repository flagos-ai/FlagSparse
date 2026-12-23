"""On-device validation of the optional CUDA CSR Non launch cache."""
import pytest
import torch

import flagsparse as fs
from flagsparse.sparse_operations import _common as common
from flagsparse.sparse_operations import _spmv_csr_config as policy
from flagsparse.sparse_operations import _spmv_cuda_launch as launch


def _cases():
    for name in policy.ALGORITHMS:
        if launch.supports_algorithm(name):
            raw = policy.algorithm_spec(name).get("uses_tle_raw")
            yield pytest.param(name, marks=pytest.mark.tle_raw if raw else ())


@pytest.mark.spmv_csr
@pytest.mark.skipif(not torch.cuda.is_available() or common._backend_name() != "cuda",
                    reason="requires CUDA")
@pytest.mark.parametrize("alg", list(_cases()))
@pytest.mark.parametrize("dtype,output_dtype", [
    (torch.float64, torch.float64), (torch.float32, torch.float32),
    (torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float32), (torch.bfloat16, torch.float32),
    (torch.float32, torch.float64)])
def test_spmv_csr_cuda_launch(alg, dtype, output_dtype):
    # Power-of-two inputs keep sums exact in compute precision, even for
    # atomics. Include empty, short and long rows, with two pointer alignments.
    n, rows = 4096, [0, 0, 1, 5, 128, 4096]
    m = len(rows) - 1
    a = torch.full((n,), 1 / 128, device="cuda", dtype=dtype)
    ci = torch.arange(n, device=a.device, dtype=torch.int32)
    rp = torch.tensor(rows, device=a.device, dtype=torch.int32)
    plan = fs.prepare_spmv_csr(a, ci, rp, (m, n), op="non", alg=alg)
    xs = [torch.ones(n + k, device=a.device, dtype=dtype)[k:] for k in (0, 1)]
    ys = [torch.empty(m + k, device=a.device, dtype=output_dtype)[k:] for k in (0, 1)]
    expected = torch.tensor([(b - a) / 128 for a, b in zip(rows, rows[1:])], dtype=output_dtype)
    default, other = torch.cuda.current_stream(), torch.cuda.Stream()
    for mode in ("v1", "v2"):
        launch.set_launch_mode(plan, mode)
        if dtype == output_dtype:
            with pytest.raises(ValueError, match="overlap"):
                fs.flagsparse_spmv_csr_run(plan, xs[0], out=xs[0][:m])
        default.synchronize()
        for index, stream, sign in [(0, default, 1), (0, other, -1), (1, other, 1),
                                    (1, default, -1), (0, default, 1)]:
            x, out = xs[index], ys[index]
            before = launch.launch_stats(plan)
            with torch.cuda.stream(stream):
                x.fill_(sign)
                out.fill_(float("nan"))
                assert fs.flagsparse_spmv_csr_run(plan, x, out=out) is out
                actual = out.cpu()
            torch.testing.assert_close(actual, expected * sign, rtol=0, atol=0)
            if sign < 0:
                field = ("cuda_launch_hits" if mode == "v1" else
                         "cuda_prebound_hits" if alg in launch._SINGLE else "cuda_stage_hits")
                stats = launch.launch_stats(plan)
                assert stats[field] > before[field], (alg, stats)
