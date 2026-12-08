"""Ranking fidelity is independent of whole-vector numerical tolerance."""

import json

import numpy as np
import pytest

from applications.pagerank.ranking import RankingProtocol, evaluate_ranking, normalize_excluded


REFERENCE = np.array([.45, .25, .15, .10, .05])


def evaluate(scores=REFERENCE, reference=REFERENCE, *, k=3, **kwargs):
    return evaluate_ranking(scores, reference, protocol=RankingProtocol(k=k), **kwargs)


def test_exact_reference_and_compact_evidence_are_self_consistent():
    report = evaluate()
    assert report["ranking_quality"] == "PASS"
    assert report["recall_tie_at_k_by_column"] == [1.0]
    assert report["ndcg_ref_at_k_by_column"] == [1.0]
    detail, = report["topk_details"]
    assert detail["ids"] == [0, 1, 2]
    assert detail["reference_scores"] == REFERENCE[:3].tolist()
    assert len(detail["reference_gains"]) == 3
    discounts = np.log2(np.arange(2, 5))
    reconstructed = np.sum(np.array(detail["reference_gains"]) / discounts)
    ideal = np.sum((np.array(detail["reference_topk_scores"]) / REFERENCE.max()) / discounts)
    assert reconstructed / ideal == pytest.approx(1)
    json.dumps(report, allow_nan=False)


def test_large_score_error_can_preserve_application_ranking():
    scores = np.array([.60, .20, .11, .06, .03])
    assert np.linalg.norm(scores - REFERENCE, ord=1) > .1
    report = evaluate(scores)
    assert report["ranking_quality"] == "PASS"
    assert report["ndcg_ref_at_k_by_column"] == [1.0]


def test_same_topk_members_do_not_hide_reversed_order():
    scores = np.array([.15, .25, .45, .10, .05])
    report = evaluate(scores)
    assert report["recall_tie_at_k_by_column"] == [1.0]
    assert report["ndcg_ref_at_k_by_column"][0] < .99
    assert report["ranking_quality"] == "FAIL"


def test_tiny_score_error_can_change_strict_order_quality():
    reference = np.array([.300001, .30, .20, .11, .089999])
    scores = reference.copy()
    scores[[0, 1]] = scores[[1, 0]]
    report = evaluate_ranking(scores, reference, protocol=RankingProtocol(k=2, min_ndcg=1.0))
    assert np.linalg.norm(scores - reference, ord=1) < 1e-5
    assert report["recall_tie_at_k_by_column"] == [1.0]
    assert report["ndcg_ref_at_k_by_column"][0] < 1.0
    assert report["ranking_quality"] == "FAIL"


def test_boundary_tie_can_return_an_equivalent_node():
    reference = np.array([.4, .2, .2, .1, .1])
    report = evaluate(reference, reference, k=2, returned_ids=[[0, 2]])
    assert report["recall_at_k_by_column"] == [.5]
    assert report["recall_tie_at_k_by_column"] == [1.0]
    assert report["ndcg_ref_at_k_by_column"] == [1.0]
    assert report["ranking_quality"] == "PASS"
    assert report["by_column"][0]["reference_boundary_tie_count"] == 2


@pytest.mark.parametrize("ids,reason", [
    ([0, 0], "duplicate_output_id"), ([0, 8], "out_of_range_output_id"),
    ([0, -1], "out_of_range_output_id"), ([True, 1], "noninteger_output_id"),
    ([0., 1], "noninteger_output_id"), ([0], "wrong_output_length"),
    ([0, 1, 2], "wrong_output_length"),
])
def test_invalid_output_cannot_gain_rank_credit(ids, reason):
    report = evaluate(k=2, returned_ids=[ids])
    assert report["ranking_quality"] == "FAIL"
    row, = report["by_column"]
    assert row["reason"] == reason
    assert row["ndcg_ref_at_k"] is None and row["recall_tie_at_k"] is None


def test_excluded_seed_cannot_be_returned_even_when_highly_ranked():
    report = evaluate(k=2, excluded_nodes=[0], returned_ids=[[0, 1]])
    assert report["ranking_quality"] == "FAIL"
    assert report["by_column"][0]["reason"] == "excluded_output_id"
    valid = evaluate(k=2, excluded_nodes=[0])
    assert valid["topk_details"][0]["ids"] == [1, 2]
    assert valid["ranking_quality"] == "PASS"


@pytest.mark.parametrize("scores", [np.zeros(5), np.array([np.nan, .25, .15, .1, .05]),
                                    np.array([np.inf, .25, .15, .1, .05]),
                                    np.array([-.01, .25, .15, .1, .05])])
def test_nonfinite_negative_and_zero_scores_fail_without_nan_json(scores):
    report = evaluate(scores)
    assert report["ranking_quality"] == "FAIL"
    assert report["ranking_pass_by_column"] == [False]
    json.dumps(report, allow_nan=False)


def test_invalid_reference_is_not_a_ranking_pass():
    report = evaluate(reference=np.zeros(5))
    assert report["ranking_quality"] == "REFERENCE_INVALID"
    assert report["ranking_pass_by_column"] == [False]


@pytest.mark.parametrize("reference,k", [(REFERENCE, 5), (REFERENCE, 100), (np.ones(5) / 5, 2)])
def test_trivial_domains_are_not_performance_quality_evidence(reference, k):
    report = evaluate(reference, reference, k=k)
    assert report["ranking_quality"] == "NOT_APPLICABLE"
    assert report["ranking_pass_by_column"] == [False]
    assert report["by_column"][0]["meets_threshold"]


def test_every_column_must_pass_and_seed_masks_are_per_query():
    reference = np.column_stack((REFERENCE, REFERENCE[::-1]))
    scores = reference.copy()
    scores[:, 1] = REFERENCE
    report = evaluate(scores, reference, k=2, excluded_nodes=[0, 4])
    assert report["ranking_quality_by_column"] == ["PASS", "FAIL"]
    assert report["ranking_quality"] == "FAIL"
    assert report["topk_details"][0]["ids"] == [1, 2]
    assert 4 not in report["topk_details"][1]["ids"]


def test_reference_uncertainty_is_diagnostic_not_a_claimed_certificate():
    report = evaluate(k=3, reference_error_bound=.1)
    assert report["reference_boundary_uncertain_by_column"] == [True]
    assert report["by_column"][0]["reference_ambiguity_is_diagnostic"]
    assert report["ranking_quality"] == "PASS"


def test_protocol_and_candidate_identities_distinguish_quality_requirements():
    a = evaluate(k=2)
    b = evaluate(k=3)
    c = evaluate(k=2, excluded_nodes=[4])
    assert a["ranking_protocol_id"] != b["ranking_protocol_id"]
    assert a["candidate_mask_hash"] != c["candidate_mask_hash"]
    assert normalize_excluded([[3, 1]], 5, 1) == ((1, 3),)


@pytest.mark.parametrize("values", [{"k": 0}, {"k": True}, {"stable_checks": 0},
                                   {"min_recall": 0}, {"min_ndcg": 1.1},
                                   {"min_ndcg": float("nan")}, {"exclude_seeds": 1}])
def test_invalid_protocol_is_rejected(values):
    with pytest.raises(ValueError):
        RankingProtocol(**values)


@pytest.mark.parametrize("excluded", [[[0, 0]], [[5]], [True], [[-1]], [0, 1]])
def test_invalid_exclusion_spec_is_rejected(excluded):
    with pytest.raises(ValueError):
        evaluate(k=2, excluded_nodes=excluded)
