"""Ranking candidate guards are fresh, per-column, and distinct from L1 guards."""

import pytest

torch = pytest.importorskip("torch")

from applications.pagerank import adaptive
from applications.pagerank.models import SolveConfig
from applications.pagerank.pagerank import solve
from applications.pagerank.precision_policy import AdaptivePolicy
from applications.pagerank.ranking import RankingProtocol
from applications.pagerank.ranking_runtime import RankingMonitor
from applications.pagerank.tests.solver_cpu.test_adaptive_solver import fixture

pytestmark = pytest.mark.solver_cpu


def policy(names, **extra):
    return AdaptivePolicy(kind="adaptive_rank_cost", candidates=list(names), probe_strategy="cached", **extra)


def test_rank_guards_can_accept_l1_error_with_zero_residual_budget():
    _, _, _, v, d, modes, checker = fixture(names=("fp32", "fp64"))
    args = dict(state=v, current_precision="fp64", modes=modes, checker=checker, dangling=d,
                config=SolveConfig(), iterations=0, rho_l1_by_column=(0.,))
    numeric = adaptive.probe_checkpoint(**args, policy=AdaptivePolicy(candidates=list(modes), probe_repeats=1))
    ranked = adaptive.probe_checkpoint(**args, policy=policy(modes, probe_repeats=1),
                                      ranking_monitor=RankingMonitor(RankingProtocol(k=2)))
    assert not numeric["candidates"][0]["feasible"]
    assert ranked["candidates"][0]["max_eta_l1"] > 0
    assert ranked["candidates"][0]["feasible"]
    assert ranked["error_budget_l1_by_column"] is None
    assert ranked["feasibility_rule"] == "same_state_rank_step"
    assert ranked["rank_probe_ms"] > 0
    assert ranked["rank_probe_ms"] == pytest.approx(sum(c["rank_probe_ms"] for c in ranked["candidates"]))


def test_rank_errors_are_refreshed_when_step_timings_are_cached():
    _, _, _, v, d, modes, checker = fixture(batch=2, names=("fp32", "fp64"))
    class ControlledRankGuard:
        reject_second = False
        calls = 0

        def compare_step(self, candidate, reference, *, scale):
            self.calls += 1
            flags = [True, not (self.reject_second and candidate.dtype == torch.float32)]
            return dict(feasible=all(flags), feasible_by_column=flags,
                        recall_tie_at_k_by_column=[1., 1. if flags[1] else 0.],
                        ndcg_ref_at_k_by_column=[1., 1. if flags[1] else 0.])

    guard, cache = ControlledRankGuard(), {}
    args = dict(state=v, current_precision="fp64", modes=modes, checker=checker, dangling=d,
                config=SolveConfig(), rho_l1_by_column=(1., 1.), policy=policy(modes, probe_repeats=2),
                ranking_monitor=guard, timing_cache=cache)
    first = adaptive.probe_checkpoint(**args, iterations=0)
    assert first["timed_probe_step_count"] == 4 and guard.calls == 4
    guard.reject_second = True
    second = adaptive.probe_checkpoint(**args, iterations=5)
    assert second["timed_probe_step_count"] == 0 and guard.calls == 6
    assert second["candidates"][0]["feasible_by_column"] == [True, False]
    assert second["candidates"][0]["reject_reason"] == "ranking_step_quality"
    assert second["selected_precision"] == "fp64"


def test_current_mode_ranking_failure_triggers_emergency_full_search():
    _, _, _, v, d, modes, checker = fixture(names=("fp32", "fp64"))
    class RejectLow:
        def compare_step(self, candidate, reference, *, scale):
            ok = candidate.dtype == torch.float64
            return dict(feasible=ok, feasible_by_column=[ok],
                        recall_tie_at_k_by_column=[float(ok)], ndcg_ref_at_k_by_column=[float(ok)])

    before = v.float()
    snapshot = before.clone()
    row = adaptive.probe_checkpoint(state=before, current_precision="fp32", modes=modes, checker=checker,
                                    dangling=d, config=SolveConfig(), iterations=5, rho_l1_by_column=(1.,),
                                    policy=policy(modes, probe_repeats=1, min_gain=.9),
                                    ranking_monitor=RejectLow(), full_search=False, timing_cache={})
    assert row["probe_scope"] == "guard_escalated" and row["selected_precision"] == "fp64"
    assert torch.equal(before, snapshot)


def test_rank_solver_reuses_current_reference_and_records_ranking_decisions():
    _, _, _, v, d, modes, checker = fixture(batch=2, names=("fp16_fp32", "fp32", "fp64"))
    before = v.clone()
    result = solve(initial_state=v, dangling=d, modes=modes, checker=checker,
                   policy=policy(modes, probe_repeats=1, probe_interval=10),
                   config=SolveConfig(epsilon_l1=1e-15, max_iter=100),
                   ranking_monitor=RankingMonitor(RankingProtocol(k=2)))
    assert result.status == "PASS" and result.termination_reason == "RANK_RULE"
    assert all(row["reference_reused"] for row in result.decisions)
    assert all(row["feasibility_rule"] == "same_state_rank_step" for row in result.decisions)
    assert result.adaptive_profile_ms >= sum(row["rank_probe_ms"] for row in result.decisions)
    # Keep the target-node GPU assertions tied to actual solver decision
    # fields, including selected-candidate and per-column ranking evidence.
    assert any(candidate["precision"] == "fp16_fp32"
               for row in result.decisions for candidate in row["candidates"])
    for row in result.decisions:
        assert row["error_budget_l1_by_column"] is None
        assert row["probe_step_count"] == sum(c["probe_step_count"] for c in row["candidates"])
        assert row["profile_ms"] >= row["rank_probe_ms"] >= 0
        chosen = next(c for c in row["candidates"] if c["precision"] == row["selected_precision"])
        assert len(chosen["rank_recall_tie_at_k_by_column"]) == 2
        assert len(chosen["rank_ndcg_step_at_k_by_column"]) == 2
        if not row["fallback"]:
            assert chosen["feasible"] and all(chosen["feasible_by_column"])
            assert all(value >= .99 for value in chosen["rank_recall_tie_at_k_by_column"])
            assert all(value >= .99 for value in chosen["rank_ndcg_step_at_k_by_column"])
    assert result.iterations >= 15
    assert torch.equal(v, before)


def test_rank_policy_disallows_legacy_and_missing_monitor():
    with pytest.raises(ValueError, match="cached"):
        AdaptivePolicy(kind="adaptive_rank_cost")
    _, _, _, v, d, modes, checker = fixture(names=("fp64",))
    with pytest.raises(TypeError, match="ranking monitor"):
        adaptive.probe_checkpoint(state=v, current_precision="fp64", modes=modes, checker=checker,
                                  dangling=d, config=SolveConfig(), iterations=0, rho_l1_by_column=(1.,),
                                  policy=policy(modes))
