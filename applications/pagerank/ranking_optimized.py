"""Checkpoint-local ranking reuse, batched extraction, and bounded confirmation.

The converged offline reference never enters this module. Cache entries hold
their tensors and include PyTorch mutation versions; begin_checkpoint clears
them before another accepted iterate is observed.
"""
import math
import time

from .ranking import candidate_mask_identity, normalize_excluded
from .ranking_runtime import RankingMonitor


class OptimizedRankingMonitor(RankingMonitor):
    def __init__(self, protocol=None, excluded_nodes=None, *, stop_rule="strict", confirm_backoff=1):
        self.stop_rule = stop_rule
        self.confirm_backoff = confirm_backoff
        super().__init__(protocol, excluded_nodes)

    def reset(self):
        super().reset()
        self._cache = {}
        self._cache_targets = set()
        self.extractions = self.cache_hits = self.confirm_attempts = 0
        self.confirm_skips = self._failures = self._checks = 0
        self._next_confirm = 0
        self._previous_output = None
        self.force_confirmation = False

    def begin_checkpoint(self):
        self._cache.clear()
        self._cache_targets.clear()

    def extract(self, state, *, scale=1.0):
        import torch
        values = self._validate(state, scale)
        key = (id(state), state._version, scale)
        if key in self._cache:
            self.cache_hits += 1
            return dict(self._cache[key][1], transfer_ms=0.0, selection_ms=0.0, cache_reused=True)
        self._phase_sync(state)
        start = time.perf_counter()
        n, b = values.shape
        excluded = normalize_excluded(self.excluded_nodes, n, b, enabled=self.protocol.exclude_seeds)
        counts = [n-len(e) for e in excluded]
        # Variable-sized or empty domains retain the well-tested generic path.
        if len(set(counts)) != 1 or counts[0] == 0:
            result = super().extract(state, scale=scale)
        else:
            width = min(self.protocol.k+1, counts[0])
            mass = values.sum(0, dtype=torch.float64)/scale
            finite = torch.isfinite(values).all(0) & torch.isfinite(mass)
            valid = finite & (values >= 0).all(0) & (mass > 0)
            masked = values.detach().clone()
            rr, cc = [], []
            for col, ids in enumerate(excluded):
                rr.extend(ids)
                cc.extend([col]*len(ids))
            if rr:
                masked[torch.tensor(rr, device=state.device), torch.tensor(cc, device=state.device)] = -torch.inf
            vals, ids = torch.topk(masked, width, dim=0, sorted=True)
            cutoff = vals[-1:]
            # Resolve boundary ties using the smallest IDs, even for a huge
            # zero-score tie. Only K+1 results per column are sorted afterward.
            indices = torch.arange(n, device=state.device)[:, None].expand(n,b)
            tie_ids = torch.where(masked == cutoff, indices, n)
            first_ties = torch.topk(tie_ids, width, dim=0, largest=False, sorted=True).values
            above = (vals > cutoff).sum(0)
            slots = torch.arange(width, device=state.device)[:, None].expand(width,b)
            replace = first_ties.gather(0, (slots-above).clamp(0,width-1))
            ids = torch.where(slots >= above, replace, ids)
            ids = ids.sort(dim=0).values
            vals = masked.gather(0, ids.clamp(max=n-1))
            order = torch.argsort(vals, dim=0, descending=True, stable=True)
            ids = ids.gather(0,order)
            vals = values.gather(0,ids.clamp(max=n-1)).double()/scale
            self._phase_sync(state)
            selection_ms = (time.perf_counter()-start)*1000
            transfer = time.perf_counter()
            raw_ids = ids.T.cpu().tolist()
            raw_scores = vals.T.cpu().tolist()
            flags = torch.stack((valid,finite)).cpu().tolist()
            self._phase_sync(state)
            k = min(self.protocol.k,counts[0])
            result = dict(ids=[v[:k] if ok else [] for v,ok in zip(raw_ids,flags[0])],
                scores=[v[:k] if ok else [] for v,ok in zip(raw_scores,flags[0])],
                gaps=[v[k-1]-v[k] if len(v)>k and ok else None for v,ok in zip(raw_scores,flags[0])],
                boundary_scores=[v[k-1] if ok else None for v,ok in zip(raw_scores,flags[0])],
                valid=all(flags[0]),finite=all(flags[1]),valid_by_column=flags[0],finite_by_column=flags[1],
                candidate_counts=counts,k_effective_by_column=[k]*b,
                candidate_mask_hash=self.registered_mask_hash or candidate_mask_identity(n,excluded),selection_ms=selection_ms,
                transfer_ms=(time.perf_counter()-transfer)*1000,
                algorithm="batched_topk_stable_boundary_ties",full_state_transferred=False)
        self.extractions += 1
        if id(state) in self._cache_targets:
            self._cache[key] = (state,result)
        return result

    def compare_step(self, candidate, reference, *, scale=1.0):
        import torch
        values = self._validate(reference,1.0)
        current = self._validate(candidate,scale)
        if values.shape != current.shape or candidate.device != reference.device:
            raise ValueError("candidate/reference must have matching shape/device")
        start = time.perf_counter()
        self._cache_targets.add(id(reference))
        out, ref = self.extract(candidate,scale=scale), self.extract(reference)
        # Generic path covers invalid/variable domains and shares our cache.
        if not out["valid"] or not ref["valid"] or len(set(map(len,out["ids"]))) != 1 or not out["ids"][0]:
            return super().compare_step(candidate,reference,scale=scale)
        ids = torch.tensor(out["ids"],device=reference.device,dtype=torch.long).T
        gains = values.gather(0,ids).double()
        ref_scores = torch.tensor(ref["scores"],device=reference.device,dtype=torch.float64).T
        k = ids.shape[0]
        cutoff = ref_scores[-1]
        better = (ref_scores > cutoff).sum(0)
        recall = ((gains > cutoff).sum(0)+torch.minimum((gains == cutoff).sum(0), k-better)).double()/k
        maximum = ref_scores[0]
        discounts = torch.log2(torch.arange(k,device=reference.device,dtype=torch.float64)+2)[:,None]
        ideal = ((ref_scores/maximum)/discounts).sum(0)
        ndcg = (((gains/maximum)/discounts).sum(0)/ideal).clamp(0,1)
        numbers = torch.stack((recall,ndcg)).cpu().tolist()
        recalls, ndcgs = numbers
        ndcgs = [n if math.isfinite(n) else None for n in ndcgs]
        flags = [n is not None and r>=self.protocol.min_recall and n>=self.protocol.min_ndcg
                 for r,n in zip(recalls,ndcgs)]
        return dict(feasible=all(flags),feasible_by_column=flags,
            recall_tie_at_k_by_column=recalls,ndcg_ref_at_k_by_column=ndcgs,
            recall_by_column=recalls,ndcg_by_column=ndcgs,
            rank_compare_ms=(time.perf_counter()-start)*1000,
            candidate_boundary_gaps=out['gaps'],reference_boundary_gaps=ref['gaps'])

    def observe(self,state,*,iteration,scale=1.0,checker=None,reference=None):
        # The base observer retains strict behavior and uses cached extraction.
        # Quality stability uses only previous/current local rankings, never an oracle.
        self._phase_sync(state)
        observe_start = time.perf_counter()
        self._cache_targets.add(id(state))
        output = self.extract(state,scale=scale)
        if self.stop_rule == "quality" and self._previous_output is not None:
            previous = self._previous_output
            relaxed = []
            for ids, old, scores in zip(output['ids'],previous['ids'],previous['scores']):
                if not ids or len(ids)!=len(old):
                    relaxed.append(False)
                    continue
                recall = len(set(ids)&set(old))/len(ids)
                gains = dict(zip(old,scores))
                ideal = sum(s/math.log2(i+2) for i,s in enumerate(scores))
                actual = sum(gains.get(node,0)/math.log2(i+2) for i,node in enumerate(ids))
                relaxed.append(recall>=self.protocol.min_recall and ideal>0 and actual/ideal>=self.protocol.min_ndcg)
            self._previous = [ids if ok else old for ids,old,ok in zip(output['ids'],previous['ids'],relaxed)]
        changed = self._previous_output is None or output['ids'] != self._previous_output['ids']
        if changed:
            self._next_confirm = self._checks
            self._failures = 0
        self._checks += 1
        defer = self._checks < self._next_confirm and not self.force_confirmation
        # Temporarily raise the window so base observe records no confirmation;
        # restore the actual protocol before returning (no accepted-state change).
        pre_ms = (time.perf_counter()-observe_start)*1000
        if defer:
            from dataclasses import replace
            original = self.protocol
            self.protocol = replace(original,stable_checks=10**12)
            try:
                result = super().observe(state,iteration=iteration,scale=scale,checker=checker,reference=reference)
            finally:
                self.protocol = original
            self.confirm_skips += 1
        else:
            result = super().observe(state,iteration=iteration,scale=scale,checker=checker,reference=reference)
            confirmed = result['checkpoint']['confirmed_by_column']
            if any(v is not None for v in confirmed):
                self.confirm_attempts += 1
                if not result['ready']:
                    self._failures += 1
                    self._next_confirm = self._checks + min(self.confirm_backoff,2**min(self._failures,20))
                else:
                    self._failures = 0
        result['rank_check_ms'] += pre_ms
        result['check_ms'] += pre_ms
        result['checkpoint']['rank_check_ms'] += pre_ms
        self.total_check_ms += pre_ms
        result['checkpoint']['stable_by_column'] = [v>=self.protocol.stable_checks for v in self._stable_counts]
        result['checkpoint'].update(confirmation_deferred=defer,stop_rule=self.stop_rule)
        self._previous_output = output
        return result
