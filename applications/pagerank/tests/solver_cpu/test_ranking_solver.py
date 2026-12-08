"""Application stopping does not inherit numerical tolerance or accept probes."""

import pytest

torch = pytest.importorskip("torch")

from applications.pagerank.models import SolveConfig
from applications.pagerank.pagerank import solve
from applications.pagerank.precision_policy import AdaptivePolicy, FixedPolicy
from applications.pagerank.ranking import RankingProtocol
from applications.pagerank.ranking_runtime import RankingMonitor
from applications.pagerank.tests.solver_cpu.test_adaptive_solver import fixture

pytestmark = pytest.mark.solver_cpu


def monitor(**extra):
    return RankingMonitor(RankingProtocol(k=2, min_recall=1.0, min_ndcg=.99, **extra))


def test_loose_numerical_tolerance_cannot_stop_rank_at_initial_state():
    _, _, _, v, d, modes, checker = fixture(names=("fp64",))
    # The fixture's initial residual exceeds (1 - alpha) * 1.  Use a
    # deliberately permissive target so only numerical mode can stop at zero.
    cfg = SolveConfig(epsilon_l1=100., max_iter=100, check_every=5)
    args = dict(initial_state=v, dangling=d, modes=modes, checker=checker,
                policy=FixedPolicy("fp64"), config=cfg)
    numeric = solve(**args)
    events = []
    ranked = solve(**args, ranking_monitor=monitor(), event_sink=lambda kind, row: events.append((kind, row)))
    assert numeric.iterations == 0 and numeric.termination_reason == "NUMERICAL_TARGET"
    assert ranked.status == "PASS" and ranked.termination_reason == "RANK_RULE"
    assert ranked.iterations >= 15
    assert ranked.ranking_output["valid"] and len(ranked.ranking_output["ids"][0]) == 2
    assert ranked.rank_output_ms > 0 and ranked.rank_check_ms > 0 and ranked.rank_confirm_ms > 0
    assert all(kind in {"checkpoint", "rank_checkpoint"} for kind, _ in events)
    assert [r["iteration"] for kind, r in events if kind == "rank_checkpoint"] == [r["iteration"] for r in ranked.ranking_trace]


def test_rank_confirmation_never_updates_fixed_half_output_or_formal_step_count():
    _, _, _, v, d, modes, checker = fixture(names=("fp16_fp32",))
    args = dict(initial_state=v, dangling=d, modes=modes, checker=checker, policy=FixedPolicy("fp16_fp32"))
    ranked = solve(**args, config=SolveConfig(epsilon_l1=1e-14, max_iter=100, check_every=5),
                   ranking_monitor=monitor())
    assert ranked.status == "PASS" and ranked.termination_reason == "RANK_RULE"
    assert modes["fp16_fp32"].product.calls == ranked.iterations
    assert not ranked.switches
    assert ranked.trace[-1]["max_rho_l1"] > .15e-14
    exact_steps = solve(**args, config=SolveConfig(epsilon_l1=1e-30, initial_check=False,
                                                  max_iter=ranked.iterations, check_every=5))
    torch.testing.assert_close(ranked.scores, exact_steps.scores, rtol=0, atol=0)
    assert ranked.rank_check_ms == pytest.approx(sum(r["rank_check_ms"] for r in ranked.ranking_trace))
    assert ranked.rank_confirm_ms == pytest.approx(sum(r["rank_confirm_ms"] for r in ranked.ranking_trace))


def test_budget_is_not_misreported_as_rank_rule_and_history_resets_each_solve():
    _, _, _, v, d, modes, checker = fixture(batch=2, names=("fp32",))
    rank = monitor(stable_checks=8)
    args = dict(initial_state=v, dangling=d, modes=modes, checker=checker, policy=FixedPolicy("fp32"),
                config=SolveConfig(epsilon_l1=1., max_iter=5, check_every=1), ranking_monitor=rank)
    first, second = solve(**args), solve(**args)
    assert first.status == second.status == "MAX_ITER"
    assert first.termination_reason == second.termination_reason == "MAX_ITER"
    assert first.iterations == second.iterations == 5
    assert first.ranking_output["valid"] and len(first.ranking_output["ids"]) == 2
    assert [r["stable_counts_by_column"] for r in first.ranking_trace] == [r["stable_counts_by_column"] for r in second.ranking_trace]
    torch.testing.assert_close(first.scores, second.scores, rtol=0, atol=0)


def test_ranking_policy_requires_online_monitor():
    _, _, _, v, d, modes, checker = fixture(names=("fp32", "fp64"))
    with pytest.raises(ValueError, match="ranking monitor"):
        solve(initial_state=v, dangling=d, modes=modes, checker=checker,
              policy=AdaptivePolicy(kind="adaptive_rank_cost", candidates=list(modes), probe_strategy="cached"),
              config=SolveConfig())


def test_numerical_checker_without_reference_cannot_silently_confirm_ranking():
    _, _, _, v, d, modes, checker = fixture(names=("fp64",))
    class ResidualOnly:
        evaluate = checker.evaluate

    with pytest.raises(TypeError, match="reference_step"):
        solve(initial_state=v, dangling=d, modes=modes, checker=ResidualOnly(),
              policy=FixedPolicy("fp64"), config=SolveConfig(), ranking_monitor=monitor())
