"""Check state lifetimes with an explicit CPU test double. No GPU performance claims."""
import json

import pytest

torch = pytest.importorskip("torch")
from applications.pagerank import update_variants as variants
from applications.pagerank.benchmark import main
from applications.pagerank.models import SolveConfig
from applications.pagerank.pagerank import solve
from applications.pagerank.precision_policy import FixedPolicy
from applications.pagerank.results import aggregate, pair_summaries
from applications.pagerank.tests.solver_cpu.test_adaptive_solver import fixture
from applications.pagerank.tests.solver_cpu.test_ranking_solver import monitor

pytestmark = pytest.mark.solver_cpu


def simulated(y, v, bias, state, rhs, alpha, *, write_state, write_rhs):
    value = y.to(v.dtype) * alpha + v * bias
    if write_state:
        state.copy_(value)
    else:
        state.fill_(float("nan"))
    if write_rhs:
        rhs.copy_(value)


@pytest.mark.parametrize("name", ["fp16_fp32", "fp16_fp16", "fp32"])
@pytest.mark.parametrize("sinks", [True, False])
@pytest.mark.parametrize("budget,delayed", [(11, False), (None, True), (None, False)])
def test_stream_lifetime(monkeypatch, name, sinks, budget, delayed):
    monkeypatch.setattr(variants, "_device_update", lambda rhs: simulated)
    _, _, _, v, d, modes, checker = fixture(names=(name,))
    d.fill_(False)
    d[0] = sinks
    cfg = SolveConfig(scale=256, max_iter=11, check_every=5)
    args = dict(initial_state=v, dangling=d, modes=modes, checker=checker, config=cfg,
                policy=FixedPolicy(name), delay_checks=delayed, fixed_rounds=budget)
    expected = solve(**args, ranking_monitor=monitor())
    update = variants.Update("stream", modes[name], d, cfg, dangling_count=int(sinks))
    for _ in range(2):
        result = solve(**args, update=update, ranking_monitor=monitor())
        assert result.iterations == 11
        torch.testing.assert_close(result.scores, expected.scores, rtol=0, atol=0)
        checkpoints = [] if budget else [10, 11] if delayed else [0, 5, 10, 11]
        assert [r["iteration"] for r in result.ranking_trace] == checkpoints
        assert result.runtime_counters["rank_observations"] == len(checkpoints)
        skipped = 10 if budget else 9 if delayed else 8
        assert update.skipped_state_writes == (0 if sinks or name == "fp32" else skipped)


def test_delayed_summary_separate_from_original(tmp_path):
    out = tmp_path / "late"
    assert main(["run", "--synthetic", "ranktoy", "--goal", "ranking", "--rank-ablation",
                 "--rank-updates", "original,late", "--scaled-study", "--fixed-rounds", "45",
                 "--task", "pr", "--operator", "spmv", "--backend", "torch", "--device", "cpu",
                 "--online-check", "cpu", "--repeat", "1", "--max-iter", "100", "--output", str(out)]) == 0
    rows = [json.loads(line) for line in (out / "application.jsonl").read_text().splitlines()]
    assert len(rows) == 7 and len({r["comparison_key"] for r in rows}) == 3
    late, = [r for r in pair_summaries(aggregate(rows)) if r["rank_update"] == "late"]
    assert late["eligible"] and not late["vs_original_update"]
    assert late["observed_rank_observations"] >= 3 and late["observed_fp64_checker_calls"] >= 1
