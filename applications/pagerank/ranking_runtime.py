"""Online Top-K observation using current states, never final reference answers.

Selection remains on the tensor device. Only O(KB) IDs/scores and O(B)
diagnostics are transferred to the host. All selection/confirmation work belongs
inside the application's timer, including the synchronizations below.
"""

import math
import time

from .ranking import RankingProtocol, candidate_mask_identity, normalize_excluded


def _sync(tensor):
    if tensor.device.type == "cuda":
        import torch
        torch.cuda.synchronize(tensor.device)


class RankingMonitor:
    # Registered performance runs use the enclosing query clock. The ordinary
    # diagnostic path still fences individual phases for attribution.
    primary_query = False
    registered_mask_hash = None

    def _phase_sync(self, tensor):
        if not self.primary_query:
            _sync(tensor)

    def __init__(self, protocol=None, excluded_nodes=None):
        self.protocol = RankingProtocol() if protocol is None else RankingProtocol(**protocol) if isinstance(protocol, dict) else protocol
        if not isinstance(self.protocol, RankingProtocol):
            raise TypeError("protocol must be RankingProtocol or its configuration dictionary")
        self.excluded_nodes = excluded_nodes
        self.reset()

    def reset(self):
        self._previous = None
        self._stable_counts = None
        self._last_iteration = None
        self.last_output = None
        self.total_check_ms = 0.0
        self.total_confirm_ms = 0.0

    @staticmethod
    def _validate(state, scale):
        import torch
        if (not torch.is_tensor(state) or not state.is_floating_point() or state.ndim not in (1, 2)
                or not state.shape[0] or (state.ndim == 2 and not state.shape[1])):
            raise ValueError("ranking state must be a nonempty real floating tensor")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("ranking scale must be finite and positive")
        return state[:, None] if state.ndim == 1 else state

    def extract(self, state, *, scale=1.0):
        """Return deterministic small Top-K output without copying the full state.

        torch.topk locates a threshold. Boundary ties are resolved by ascending
        node ID on the device; only at most K+1 selected entries are sorted.
        This prevents unstable tie selection from masquerading as rank changes.
        """
        import torch
        values = self._validate(state, scale)
        n, columns = values.shape
        excluded = normalize_excluded(self.excluded_nodes, n, columns, enabled=self.protocol.exclude_seeds)
        self._phase_sync(state)
        start = time.perf_counter()
        with torch.no_grad():
            mass = values.sum(dim=0, dtype=torch.float64) / scale
            finite = torch.isfinite(values).all(dim=0) & torch.isfinite(mass)
            valid = finite & (values >= 0).all(dim=0) & (mass > 0)
            finite_columns = finite.cpu().tolist()
            valid_columns = valid.cpu().tolist()
            picked_ids, picked_scores, counts = [], [], []
            for col in range(columns):
                count = n - len(excluded[col])
                counts.append(count)
                width = min(self.protocol.k + 1, count)
                if not valid_columns[col] or width == 0:
                    picked_ids.append(torch.empty(0, dtype=torch.int64, device=state.device))
                    picked_scores.append(torch.empty(0, dtype=torch.float64, device=state.device))
                    continue
                masked = values[:, col].detach().clone()
                if excluded[col]:
                    masked[torch.tensor(excluded[col], dtype=torch.long, device=state.device)] = -torch.inf
                threshold = torch.topk(masked, width, sorted=False).values.min()
                above = torch.nonzero(masked > threshold, as_tuple=False).flatten()
                # nonzero yields ascending row indices. Ties may span the whole
                # graph, but they stay on-device and are never copied to CPU.
                ties = torch.nonzero(masked == threshold, as_tuple=False).flatten()
                indices = torch.cat((above, ties[:width - above.numel()]))
                indices = indices[torch.argsort(indices)]
                order = torch.argsort(masked[indices], descending=True, stable=True)
                indices = indices[order]
                picked_ids.append(indices)
                picked_scores.append(values[indices, col].double() / scale)
            self._phase_sync(state)
            selection_ms = (time.perf_counter() - start) * 1000
            transfer_start = time.perf_counter()
            raw_ids = [ids.cpu().tolist() for ids in picked_ids]
            raw_scores = [scores.cpu().tolist() for scores in picked_scores]
            self._phase_sync(state)
            transfer_ms = (time.perf_counter() - transfer_start) * 1000
        ids, scores, gaps, boundary = [], [], [], []
        for col in range(columns):
            k = min(self.protocol.k, counts[col])
            ids.append(raw_ids[col][:k])
            scores.append(raw_scores[col][:k])
            gaps.append(raw_scores[col][k - 1] - raw_scores[col][k] if len(raw_scores[col]) > k and k else None)
            boundary.append(raw_scores[col][k - 1] if len(raw_scores[col]) >= k and k else None)
        return dict(ids=ids, scores=scores, gaps=gaps, boundary_scores=boundary,
                    valid=bool(all(valid_columns)), finite=bool(all(finite_columns)),
                    valid_by_column=[bool(v) for v in valid_columns],
                    finite_by_column=[bool(v) for v in finite_columns], candidate_counts=counts,
                    k_effective_by_column=[min(self.protocol.k, c) for c in counts],
                    candidate_mask_hash=self.registered_mask_hash or candidate_mask_identity(n, excluded),
                    selection_ms=selection_ms, transfer_ms=transfer_ms,
                    algorithm="device_topk_threshold_stable_ties", full_state_transferred=False)

    def compare_step(self, candidate, reference, *, scale=1.0):
        """Compare candidate/scale with a same-state FP64 *one-step* map.

        These are local feasibility diagnostics, not final-reference quality.
        `reference` is already in probability units. The inputs are unmodified.
        """
        import torch
        candidate_values = self._validate(candidate, scale)
        reference_values = self._validate(reference, 1.0)
        if candidate_values.shape != reference_values.shape or candidate.device != reference.device:
            raise ValueError("candidate and reference must have matching shape/device")
        self._phase_sync(candidate)
        start = time.perf_counter()
        output = self.extract(candidate, scale=scale)
        ref = self.extract(reference, scale=1.0)
        recalls, ndcgs, feasible = [], [], []
        for col, ids in enumerate(output["ids"]):
            k = len(ref["ids"][col])
            if not output["valid_by_column"][col] or not ref["valid_by_column"][col] or k == 0:
                recalls.append(None)
                ndcgs.append(None)
                feasible.append(False)
                continue
            picked = torch.tensor(ids, dtype=torch.long, device=reference.device)
            selected_ref = reference_values[picked, col].double().cpu().tolist()
            ref_scores = ref["scores"][col]
            cutoff, maximum = ref_scores[-1], ref_scores[0]
            better = sum(value > cutoff for value in ref_scores)
            strict_hits = sum(value > cutoff for value in selected_ref)
            tied_hits = sum(value == cutoff for value in selected_ref)
            recall = (strict_hits + min(tied_hits, k - better)) / k
            if maximum > 0:
                discounts = [math.log2(i + 2) for i in range(k)]
                ideal = sum((v / maximum) / d for v, d in zip(ref_scores, discounts))
                actual = sum((v / maximum) / d for v, d in zip(selected_ref, discounts))
                ndcg = min(1.0, max(0.0, actual / ideal)) if ideal > 0 else None
            else:
                ndcg = None
            recalls.append(recall)
            ndcgs.append(ndcg)
            feasible.append(ndcg is not None and recall >= self.protocol.min_recall and ndcg >= self.protocol.min_ndcg)
        self._phase_sync(candidate)
        return dict(feasible=all(feasible), feasible_by_column=feasible,
                    recall_tie_at_k_by_column=recalls, ndcg_ref_at_k_by_column=ndcgs,
                    recall_by_column=recalls, ndcg_by_column=ndcgs,
                    rank_compare_ms=(time.perf_counter() - start) * 1000,
                    candidate_boundary_gaps=output["gaps"], reference_boundary_gaps=ref["gaps"],
                    comparison="same_state_fp64_step_not_final_reference")

    def observe(self, state, *, iteration, scale=1.0, checker=None, reference=None):
        """Observe one checkpoint; confirmation never replaces the state.

        Timing fields are for this call only. `reference` may reuse an already
        computed same-checkpoint independent FP64 map; its earlier construction
        cost must remain in the caller's inclusive application timer.
        """
        if type(iteration) is not int or iteration < 0:
            raise ValueError("ranking checkpoint iteration must be a nonnegative integer")
        if self._last_iteration is not None and iteration <= self._last_iteration:
            raise ValueError("ranking checkpoint iterations must increase; reset between solves")
        self._phase_sync(state)
        start = time.perf_counter()
        output = self.extract(state, scale=scale)
        columns = len(output["ids"])
        if self._stable_counts is None:
            self._stable_counts = [0] * columns
        elif len(self._stable_counts) != columns:
            raise ValueError("query count changed without resetting ranking monitor")
        previous = self._previous
        for col in range(columns):
            if iteration == 0 or not output["valid_by_column"][col] or not output["ids"][col]:
                self._stable_counts[col] = 0
            elif previous is not None and output["ids"][col] == previous[col]:
                self._stable_counts[col] += 1
            else:
                self._stable_counts[col] = 1
        self._previous = [list(ids) for ids in output["ids"]] if iteration > 0 else None
        self._last_iteration = iteration
        self.last_output = output
        stable = [count >= self.protocol.stable_checks for count in self._stable_counts]
        check_ms = (time.perf_counter() - start) * 1000
        confirm_ms, confirmed, comparison = 0.0, [None] * columns, None
        reference_reused = False
        require_confirmation = getattr(self, "require_confirmation", True)
        if require_confirmation and output["valid"] and iteration > 0 and all(stable):
            self._phase_sync(state)
            confirm_start = time.perf_counter()
            reference_reused = reference is not None
            if reference is None:
                if checker is None or not callable(getattr(checker, "reference_step", None)):
                    raise TypeError("ranking confirmation requires checker.reference_step")
                reference = checker.reference_step(state, scale=scale)
            comparison = self.compare_step(state, reference, scale=scale)
            confirmed = comparison["feasible_by_column"]
            self._phase_sync(state)
            confirm_ms = (time.perf_counter() - confirm_start) * 1000
        ready = output["valid"] and all(stable) and (not require_confirmation or all(v is True for v in confirmed))
        self.total_check_ms += check_ms
        self.total_confirm_ms += confirm_ms
        checkpoint = dict(iteration=iteration, valid=output["valid"], finite=output["finite"],
                          valid_by_column=output["valid_by_column"], stable_counts_by_column=list(self._stable_counts),
                          stable_by_column=stable, confirmed_by_column=confirmed, ready=ready,
                          candidate_counts=output["candidate_counts"], boundary_gaps=output["gaps"],
                          rank_check_ms=check_ms, rank_confirm_ms=confirm_ms,
                          confirmation_reference_reused=reference_reused,
                          confirmation_recall_by_column=None if comparison is None else comparison["recall_by_column"],
                          confirmation_ndcg_by_column=None if comparison is None else comparison["ndcg_by_column"],
                          confirmation_is_probe_only=True)
        return dict(ready=ready, finite=output["finite"], valid=output["valid"], checkpoint=checkpoint,
                    check_ms=check_ms, confirm_ms=confirm_ms, rank_check_ms=check_ms, rank_confirm_ms=confirm_ms)
