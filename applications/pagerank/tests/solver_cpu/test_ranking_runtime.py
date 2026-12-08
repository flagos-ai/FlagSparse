"""Online monitoring uses only current states and independent one-step maps."""

import pytest

torch = pytest.importorskip("torch")

from applications.pagerank.ranking import RankingProtocol, evaluate_ranking
from applications.pagerank.ranking_runtime import RankingMonitor

pytestmark = pytest.mark.solver_cpu


def values():
    return torch.tensor([.45, .25, .15, .1, .05], dtype=torch.float64)


class StepChecker:
    def __init__(self, reference=None):
        self.reference = reference
        self.calls = 0

    def reference_step(self, state, *, scale):
        self.calls += 1
        return state.detach().double().clone() / scale if self.reference is None else self.reference.clone()


def monitor(**kwargs):
    return RankingMonitor(RankingProtocol(k=2, **kwargs))


def test_device_selection_resolves_boundary_ties_and_excludes_seeds():
    state = torch.tensor([[.4, .2], [.2, .2], [.2, .4], [.1, .1], [.1, .1]], dtype=torch.float64)
    m = RankingMonitor(RankingProtocol(k=2), excluded_nodes=[0, 2])
    output = m.extract(state * 1024, scale=1024)
    assert output["ids"] == [[1, 2], [0, 1]]
    assert output["scores"] == [[.2, .2], [.2, .2]]
    assert output["candidate_counts"] == [4, 4]
    assert output["gaps"] == [.1, .1]
    assert output["full_state_transferred"] is False
    assert output["selection_ms"] >= 0 and output["transfer_ms"] >= 0


def test_local_step_metrics_match_independent_numpy_evaluation():
    reference = torch.tensor([.4, .2, .2, .1, .1], dtype=torch.float64)
    state = torch.tensor([.4, .19, .21, .1, .1], dtype=torch.float64)
    m = monitor()
    local = m.compare_step(state * 1024, reference, scale=1024)
    offline = evaluate_ranking(state.numpy(), reference.numpy(), protocol=m.protocol)
    assert local["feasible"]
    assert local["recall_tie_at_k_by_column"] == offline["recall_tie_at_k_by_column"]
    assert local["ndcg_ref_at_k_by_column"] == offline["ndcg_ref_at_k_by_column"]
    assert local["comparison"] == "same_state_fp64_step_not_final_reference"


def test_initial_observation_does_not_count_toward_stability_window():
    m, state, checker = monitor(), values(), StepChecker()
    assert not m.observe(state, iteration=0, checker=checker)["ready"]
    assert m.observe(state, iteration=5, checker=checker)["checkpoint"]["stable_counts_by_column"] == [1]
    assert not m.observe(state, iteration=10, checker=checker)["ready"]
    final = m.observe(state, iteration=15, checker=checker)
    assert final["ready"] and checker.calls == 1
    assert final["checkpoint"]["confirmation_is_probe_only"]
    assert m.total_check_ms > 0 and m.total_confirm_ms > 0


def test_stable_but_wrong_ranking_fails_confirmation_without_state_mutation():
    state = values()
    before = state.clone()
    m = monitor(stable_checks=2)
    checker = StepChecker(torch.tensor([.1, .15, .25, .45, .05], dtype=torch.float64))
    assert not m.observe(state, iteration=5, checker=checker)["ready"]
    final = m.observe(state, iteration=10, checker=checker)
    assert not final["ready"]
    assert final["checkpoint"]["confirmed_by_column"] == [False]
    assert checker.calls == 1
    torch.testing.assert_close(state, before, rtol=0, atol=0)


def test_each_column_rechecks_stability_instead_of_latching_old_pass():
    state = torch.column_stack((values(), values()))
    m, checker = monitor(stable_checks=2), StepChecker()
    m.observe(state, iteration=5, checker=checker)
    changed_second = state.clone()
    changed_second[[0, 1], 1] = changed_second[[1, 0], 1]
    second = m.observe(changed_second, iteration=10, checker=checker)
    assert second["checkpoint"]["stable_counts_by_column"] == [2, 1]
    assert not second["ready"] and checker.calls == 0
    changed_first = changed_second.clone()
    changed_first[[0, 1], 0] = changed_first[[1, 0], 0]
    third = m.observe(changed_first, iteration=15, checker=checker)
    assert third["checkpoint"]["stable_counts_by_column"] == [1, 2]
    assert not third["ready"] and checker.calls == 0
    final = m.observe(changed_first, iteration=20, checker=checker)
    assert final["ready"] and checker.calls == 1


def test_reused_same_checkpoint_map_avoids_a_second_reference_call():
    state, m, checker = values(), monitor(stable_checks=1), StepChecker()
    out = m.observe(state, iteration=5, checker=checker, reference=state.clone())
    assert out["ready"] and checker.calls == 0
    assert out["checkpoint"]["confirmation_reference_reused"]


@pytest.mark.parametrize("invalid", [torch.zeros(5, dtype=torch.float64),
                                    torch.tensor([float("nan"), .25, .15, .1, .05]),
                                    torch.tensor([-.01, .25, .15, .1, .05])])
def test_invalid_state_never_reaches_confirmation(invalid):
    m, checker = monitor(stable_checks=1), StepChecker()
    out = m.observe(invalid, iteration=5, checker=checker)
    assert not out["valid"] and not out["ready"] and checker.calls == 0
    assert out["checkpoint"]["stable_counts_by_column"] == [0]


def test_monitor_reset_prevents_previous_query_history_from_leaking():
    m, state = monitor(stable_checks=2), values()
    m.observe(state, iteration=5, reference=state.clone())
    assert m.observe(state, iteration=10, reference=state.clone())["ready"]
    with pytest.raises(ValueError, match="increase"):
        m.observe(state, iteration=5, reference=state.clone())
    m.reset()
    out = m.observe(state, iteration=5, reference=state.clone())
    assert not out["ready"]
    assert out["checkpoint"]["stable_counts_by_column"] == [1]
    assert m.total_confirm_ms == 0


def test_candidate_comparison_requires_matching_shapes():
    m = monitor()
    with pytest.raises(ValueError, match="matching"):
        m.compare_step(values(), torch.ones(6, dtype=torch.float64))


def test_zero_candidate_domain_cannot_signal_ready():
    state = values()
    m = RankingMonitor(RankingProtocol(k=2, stable_checks=1), excluded_nodes=[[0, 1, 2, 3, 4]])
    out = m.observe(state, iteration=5, checker=StepChecker())
    assert not out["ready"] and out["checkpoint"]["candidate_counts"] == [0]
