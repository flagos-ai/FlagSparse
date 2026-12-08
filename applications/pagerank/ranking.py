"""Independent ranking quality, with no GPU or FlagSparse dependency.

Scores are compared with an independent PageRank reference, not relevance labels.
This module does not decide when an online solver should stop.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class RankingProtocol:
    k: int = 100
    min_recall: float = .99
    min_ndcg: float = .99
    stable_checks: int = 3
    exclude_seeds: bool = True

    def __post_init__(self):
        for key in ("k", "stable_checks"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"ranking {key} must be a positive integer")
        for key in ("min_recall", "min_ndcg"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"ranking {key} must satisfy 0 < value <= 1")
        if type(self.exclude_seeds) is not bool:
            raise ValueError("ranking exclude_seeds must be boolean")

    def as_dict(self):
        return asdict(self)

    @property
    def identity(self):
        return _identity({"metric_version": "pagerank-topk-v1", **self.as_dict()})


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def normalize_excluded(excluded_nodes, n, columns, *, enabled=True):
    """Return one sorted tuple of internal row IDs per query column.

    Entries may be None, a single ID, or a group of IDs. A scalar is accepted
    for a single-column query; a group for that query is written as [[i, j]].
    """
    if not enabled or excluded_nodes is None:
        return tuple(() for _ in range(columns))
    if isinstance(excluded_nodes, (int, np.integer)) and not isinstance(excluded_nodes, (bool, np.bool_)):
        excluded_nodes = [excluded_nodes]
    if not isinstance(excluded_nodes, (list, tuple, np.ndarray)) or len(excluded_nodes) != columns:
        raise ValueError("excluded_nodes must have one entry per query column")
    result = []
    for entry in excluded_nodes:
        values = [] if entry is None else list(entry) if isinstance(entry, (list, tuple, np.ndarray)) else [entry]
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not 0 <= int(v) < n for v in values):
            raise ValueError("excluded node IDs must be valid internal row indices")
        if len(set(int(v) for v in values)) != len(values):
            raise ValueError("excluded node IDs must not repeat within a query")
        result.append(tuple(sorted(int(v) for v in values)))
    return tuple(result)


def candidate_mask_identity(n, excluded):
    return _identity({"n": int(n), "excluded": excluded})


def _matrix(values, label):
    values = np.asarray(values)
    if (values.ndim not in (1, 2) or not values.shape[0] or
            (values.ndim == 2 and not values.shape[1]) or np.iscomplexobj(values)):
        raise ValueError(f"{label} must be a nonempty real vector or matrix")
    try:
        values = values.astype(np.float64, copy=False)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} must contain real numeric scores") from exc
    return values[:, None] if values.ndim == 1 else values


def _valid_scores(values):
    with np.errstate(over="ignore", invalid="ignore"):
        mass = float(np.sum(values, dtype=np.float64))
    return bool(np.isfinite(values).all() and (values >= 0).all() and math.isfinite(mass) and mass > 0)


def _number(value):
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _returned_columns(returned_ids, columns):
    if returned_ids is None:
        return None
    if isinstance(returned_ids, np.ndarray):
        returned_ids = returned_ids.tolist()
    if not isinstance(returned_ids, (list, tuple)):
        raise ValueError("returned_ids must be lists of node IDs, one list per query")
    if columns == 1 and (not returned_ids or not isinstance(returned_ids[0], (list, tuple, np.ndarray))):
        return [list(returned_ids)]
    if len(returned_ids) != columns:
        raise ValueError("returned_ids must contain one ID list per query column")
    return list(returned_ids)


def _list_valid(ids, n, excluded, expected):
    if not isinstance(ids, (list, tuple, np.ndarray)) or len(ids) != expected:
        return False, "wrong_output_length"
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in ids):
        return False, "noninteger_output_id"
    if any(not 0 <= int(i) < n for i in ids):
        return False, "out_of_range_output_id"
    if len(set(int(i) for i in ids)) != len(ids):
        return False, "duplicate_output_id"
    if any(int(i) in excluded for i in ids):
        return False, "excluded_output_id"
    return True, None


def evaluate_ranking(scores, reference_scores, *, protocol=None, excluded_nodes=None,
                     returned_ids=None, reference_error_bound=None):
    """Return JSON-safe aggregate, per-query metrics and O(KB) final evidence.

    `returned_ids`, when present, describes the actual returned order and is
    validated before any metric is evaluated. Its layout is [column][rank].
    `reference_error_bound` is optional diagnostic evidence, not a certified
    floating-point bound and not a new criterion for declaring rank PASS.
    """
    protocol = RankingProtocol() if protocol is None else RankingProtocol(**protocol) if isinstance(protocol, dict) else protocol
    if not isinstance(protocol, RankingProtocol):
        raise TypeError("protocol must be RankingProtocol or its configuration dictionary")
    values, reference = _matrix(scores, "scores"), _matrix(reference_scores, "reference_scores")
    if values.shape != reference.shape:
        raise ValueError("scores and reference_scores must have matching shapes")
    n, columns = values.shape
    excluded = normalize_excluded(excluded_nodes, n, columns, enabled=protocol.exclude_seeds)
    returned = _returned_columns(returned_ids, columns)
    bounds = [None] * columns
    if reference_error_bound is not None:
        bounds = ([reference_error_bound] * columns if isinstance(reference_error_bound, Real)
                  else list(reference_error_bound))
        if len(bounds) != columns or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v < 0 for v in bounds):
            raise ValueError("reference_error_bound must be finite nonnegative scalar or one value per query")
    node_ids = np.arange(n)
    rows, details = [], []
    for col in range(columns):
        eligible = np.ones(n, dtype=bool)
        eligible[list(excluded[col])] = False
        domain = node_ids[eligible]
        count = len(domain)
        k = min(protocol.k, count)
        actual_valid, ref_valid = _valid_scores(values[:, col]), _valid_scores(reference[:, col])
        ref_order = (domain[np.lexsort((domain, -reference[domain, col]))] if ref_valid else np.array([], dtype=np.int64))
        ids = (list(returned[col]) if returned is not None and isinstance(returned[col], (list, tuple, np.ndarray)) else
               returned[col] if returned is not None else
               domain[np.lexsort((domain, -values[domain, col]))][:k].tolist() if actual_valid else [])
        output_valid, reason = _list_valid(ids, n, set(excluded[col]), k)
        if output_valid:
            ids = [int(i) for i in ids]
        row = dict(column=col, k_requested=protocol.k, k_effective=k, candidate_count=count,
                   valid_scores=actual_valid, valid_reference=ref_valid, valid_output=output_valid,
                   quality="FAIL", reason=reason, recall_at_k=None, recall_tie_at_k=None,
                   ndcg_ref_at_k=None, reference_gap=None, reference_boundary_score=None,
                   reference_error_bound=_number(bounds[col]), reference_boundary_uncertain=None,
                   reference_ambiguity_is_diagnostic=True, reference_boundary_tie_count=None,
                   meets_threshold=False, applicable=False)
        detail = dict(column=col, ids=ids if output_valid else [], scores=[], reference_scores=[],
                      reference_gains=[], reference_topk_ids=ref_order[:k].tolist(), reference_topk_scores=[])
        if ref_valid:
            detail["reference_topk_scores"] = reference[ref_order[:k], col].tolist()
        if output_valid:
            detail["scores"] = [_number(v) for v in values[ids, col]]
            detail["reference_scores"] = [_number(v) for v in reference[ids, col]]
        if not output_valid:
            pass
        elif not actual_valid:
            row["reason"] = "invalid_scores"
        elif not ref_valid:
            row.update(quality="REFERENCE_INVALID", reason="invalid_reference_scores")
        elif k == 0:
            row.update(quality="NOT_APPLICABLE", reason="empty_candidate_domain")
        else:
            top = ref_order[:k]
            cutoff = float(reference[top[-1], col])
            maximum = float(reference[top[0], col])
            gap = float(cutoff - reference[ref_order[k], col]) if count > k else None
            better = int(np.count_nonzero(reference[domain, col] > cutoff))
            tie_count = int(np.count_nonzero(reference[domain, col] == cutoff))
            selected_ref = reference[ids, col]
            strict_hits = int(np.count_nonzero(selected_ref > cutoff))
            tied_hits = int(np.count_nonzero(selected_ref == cutoff))
            recall = len(set(ids).intersection(int(i) for i in top)) / k
            tie_recall = (strict_hits + min(tied_hits, k - better)) / k
            gains = selected_ref / maximum if maximum > 0 else np.zeros(k)
            ideal_gains = reference[top, col] / maximum if maximum > 0 else np.zeros(k)
            discounts = np.log2(np.arange(2, k + 2, dtype=np.float64))
            idcg = float(np.sum(ideal_gains / discounts))
            ndcg = min(1.0, max(0.0, float(np.sum(gains / discounts)) / idcg)) if idcg > 0 else None
            informative = count > protocol.k and maximum > 0 and not np.all(reference[domain, col] == maximum)
            meets = ndcg is not None and tie_recall >= protocol.min_recall and ndcg >= protocol.min_ndcg
            row.update(recall_at_k=recall, recall_tie_at_k=tie_recall, ndcg_ref_at_k=ndcg,
                       reference_gap=gap, reference_boundary_score=cutoff, reference_boundary_tie_count=tie_count,
                       reference_boundary_uncertain=(gap <= 2 * bounds[col] if bounds[col] is not None and gap is not None else None),
                       meets_threshold=meets, applicable=informative,
                       quality="PASS" if informative and meets else "FAIL" if informative else "NOT_APPLICABLE",
                       reason=None if informative and meets else "ranking_threshold" if informative else
                              "candidate_count_not_above_k" if count <= protocol.k else "uninformative_reference")
            detail["reference_gains"] = gains.tolist()
        row["ranking_quality"] = row["quality"]
        rows.append(row)
        details.append(detail)
    qualities = [r["quality"] for r in rows]
    quality = next((q for q in ("REFERENCE_INVALID", "FAIL", "NOT_APPLICABLE") if q in qualities), "PASS")
    recalls = [r["recall_tie_at_k"] for r in rows]
    ndcgs = [r["ndcg_ref_at_k"] for r in rows]
    return dict(ranking_quality=quality, ranking_protocol=protocol.as_dict(), ranking_protocol_id=protocol.identity,
                candidate_mask_hash=candidate_mask_identity(n, excluded),
                ranking_pass_by_column=[q == "PASS" for q in qualities],
                ranking_quality_by_column=qualities, applicable_by_column=[r["applicable"] for r in rows],
                recall_at_k_by_column=[r["recall_at_k"] for r in rows],
                recall_tie_at_k_by_column=recalls, ndcg_ref_at_k_by_column=ndcgs,
                min_recall_tie_at_k=min(recalls) if all(v is not None for v in recalls) else None,
                min_ndcg_ref_at_k=min(ndcgs) if all(v is not None for v in ndcgs) else None,
                reference_boundary_uncertain_by_column=[r["reference_boundary_uncertain"] for r in rows],
                by_column=rows, topk_details=details)
