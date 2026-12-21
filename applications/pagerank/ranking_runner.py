"""Ranking application composition, timing and compact evidence storage.

No kernel internals are inspected here. Independent final references are used
only after the timed query; the solver sees only the online one-step checker.
"""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from .results import append_jsonl, identity, write_json


RANK_TIMING_CONTRACT = "query_materialization_to_host_topk_v3"
PRIMARY_TIMING_CONTRACT = "registered_query_to_host_topk_v4"
STOP_RULE = "three_or_configured_noninitial_exact_lists_then_fp64_step_v1"


def protocol_identity(cfg):
    topk = (cfg.get("rank_runtime") or {}).get("check_policy") == "topk"
    return identity({"ranking": cfg["ranking"], "check_every": cfg["check_every"],
                     "stop_rule": "local_topk_v1" if topk else STOP_RULE,
                     "confirmation": "none" if topk else "same_state_fp64_step_probe_only",
                     "metric": "tie_recall_linear_gain_ndcg_v1",
                     "runtime": cfg.get("rank_runtime")})


def excluded_indices(graph, queries, protocol):
    """Map external seed IDs into internal matrix rows once per query request."""
    if not protocol.exclude_seeds or not queries.seed_nodes:
        return None
    import numpy as np
    node_ids = np.asarray(graph.node_ids if graph.node_ids is not None else np.arange(graph.n))
    contiguous = np.array_equal(node_ids, np.arange(graph.n) + int(node_ids[0]))
    index = None if contiguous else {int(value): i for i, value in enumerate(node_ids)}
    output = []
    for seed in queries.seed_nodes:
        group = seed if isinstance(seed, (list, tuple)) else [seed]
        output.append([int(value) - int(node_ids[0]) if contiguous else index[int(value)] for value in group])
    return output


def shared_root(out, requested=None):
    from .config import REPO_ROOT
    root = Path(requested).expanduser().absolute() if requested else Path(out) / "shared"
    if root.resolve().is_relative_to((REPO_ROOT / "applications" / "pagerank").resolve()):
        raise ValueError("shared artifacts must be outside applications/pagerank")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _immutable_json(path, value):
    """Hash-addressed artifacts must never silently overwrite another run."""
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != value:
            raise ValueError(f"shared artifact identity collision: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, value)


def save_shared_source(out, requested, snapshot, patch):
    from .benchmark import archive_application, snapshot_identity
    root = shared_root(out, requested)
    key = identity(snapshot_identity(snapshot))
    directory = root / "sources" / key
    directory.mkdir(parents=True, exist_ok=True)
    _immutable_json(directory / "identity.json", snapshot_identity(snapshot))
    if not (directory / "application_source.zip").exists():
        archive_application(directory, snapshot)
        write_json(directory / "source_manifest.json", snapshot)
        (directory / "tracked_changes.patch").write_text(patch, encoding="utf-8")
    return {"identity": snapshot_identity(snapshot),
            "source_manifest": os.path.relpath(directory / "source_manifest.json", out),
            "application_source": os.path.relpath(directory / "application_source.zip", out)}


def _write_rank_details(out, artifact_root, graph, queries, cfg, reference_id, rank_report,
                        case_id, repeat, previous_hash):
    details = rank_report.get("topk_details", [])
    digest = identity(details)
    filename = None
    if repeat == 0 or rank_report["ranking_quality"] != "PASS" or digest != previous_hash:
        directory = Path(out) / "rankings"
        directory.mkdir(exist_ok=True)
        filename = f"rankings/{case_id}_{repeat}.json"
        write_json(Path(out) / filename, {"case_id": case_id, "repeat": repeat,
                   "reference_id": reference_id, "ranking_protocol_id": protocol_identity(cfg),
                   "id_namespace": queries.id_namespace, "internal_ids": "matrix_row_0based",
                   "details_hash": digest, "topk_details": details})
    return digest, filename


def _product_sample(mode, initial, scale, calls):
    """Synchronized wall time per public API call on a prepared, constant RHS."""
    from .adaptive import measure_ms
    mode.rhs.copy_(initial * scale)

    def block():
        for _ in range(calls):
            mode.product.apply(mode.rhs, out=mode.out)

    return measure_ms(block, initial.device)[1] / calls


def run_ranking_case(graph, queries, cfg, precision, algorithm, reference, base_record,
                     out_dir, save_scores, *, artifact_root=None, backend_override=None):
    import numpy as np
    import torch
    from .benchmark import (_backend, _bind_mode, _checker, _environment, _policy, queries_for)
    from .backends import UnsupportedError
    from .checkers import CPUResidualChecker, TorchResidualChecker
    from .config import solve_config
    from .models import PRECISIONS
    from .pagerank import solve
    from .precision_policy import AdaptivePolicy
    from .ranking import RankingProtocol, evaluate_ranking
    from .ranking_runtime import RankingMonitor
    from .reference import check_original_residual, compare_solution

    runtime = cfg['rank_runtime']
    compact = "rank_update" in base_record or "pilot_arm" in base_record
    variant = base_record.get("rank_update", "original")
    from .update_variants import DELAYED
    delayed = variant in DELAYED
    timing_contract = RANK_TIMING_CONTRACT if runtime['preparation']=='legacy' else 'registered_query_to_host_topk_v3'
    primary = (compact and runtime['engine'] == 'optimized' and runtime['preparation'] == 'compact'
               and runtime['check_policy'] in ('topk', 'on_demand') and not runtime['profile_phases'])
    if primary:
        timing_contract = PRIMARY_TIMING_CONTRACT
    budget = base_record.get("fixed_rounds")
    if budget is not None:
        timing_contract += "_fixed_rounds_v1"
    if runtime['profile_phases']:
        timing_contract += '_synchronized_profile'
    if runtime['engine']=='optimized':
        from .ranking_optimized import OptimizedRankingMonitor
        make_monitor = lambda: OptimizedRankingMonitor(protocol,excluded_nodes=excluded,
            stop_rule=runtime['stop_rule'],confirm_backoff=runtime['confirm_backoff'])
    else:
        make_monitor = lambda: RankingMonitor(protocol,excluded_nodes=excluded)
    backend = _backend(cfg) if backend_override is None else backend_override
    policy = _policy(cfg, precision)
    adaptive = isinstance(policy, AdaptivePolicy)
    protocol = RankingProtocol(**cfg["ranking"])
    sc = solve_config(cfg, graph.n)
    excluded = excluded_indices(graph, queries, protocol)
    if primary:
        from .ranking import normalize_excluded, candidate_mask_identity
        registered_mask = candidate_mask_identity(graph.n, normalize_excluded(
            excluded, graph.n, base_record['batch_size'], enabled=protocol.exclude_seeds))
    candidate_hash = identity({"n": graph.n, "excluded": excluded})
    reference_id = identity({"graph": graph.graph_hash, "query": queries.input_hash,
                             "alpha": sc.alpha, "reference": cfg["reference"]})
    rank_protocol_id = protocol_identity(cfg)
    setup_start = time.perf_counter()
    backend.environment()
    modes, products, unavailable, reports = {}, {}, {}, {}
    initial = torch.tensor(np.array(queries.initial64, copy=True), dtype=torch.float64, device=backend.device)
    dangling = torch.tensor(np.array(graph.dangling, copy=True), dtype=torch.bool, device=backend.device)
    for name in policy.required_precisions:
        try:
            mode, product = _bind_mode(backend, graph, queries, PRECISIONS[name],
                                      cfg["execution"]["product_mode"], algorithm)
            mode.rhs.copy_(initial * sc.scale)
            for _ in range(max(1, cfg["warmup_steps"])):
                mode.product.apply(mode.rhs, out=mode.out)
            product.report["capability_status"] = "preflight_executed"
            # Optional public backend diagnostics capture the route actually
            # resolved by FlagSparse, after preflight and outside query timing.
            if hasattr(backend, "diagnostics") and cfg["execution"]["product_mode"] != "columnwise_spmv":
                try:
                    backend.diagnostics(product, mode.rhs, mode.out)
                except Exception as exc:
                    product.report["diagnostics_error"] = f"{type(exc).__name__}: {exc}"
            modes[name], products[name] = mode, product
            reports[name] = copy.deepcopy(product.report)
        except UnsupportedError as exc:
            if not adaptive or name == "fp64":
                raise
            unavailable[name] = {"status": "UNSUPPORTED", "reason": str(exc)}
            append_jsonl(out_dir / "adaptive_capabilities.jsonl", {
                "case_id": base_record["case_id"], "precision": name, **unavailable[name]})
    if adaptive:
        policy = AdaptivePolicy(**{**cfg["policy"], "candidates": list(modes)})
    update = None
    if compact:
        from .update_variants import Update
        from .adaptive import iteration_step
        # Give every arm one complete warmup, including the actual update specialization.
        warm = initial.to(modes[precision].personalization.dtype) * sc.scale
        if primary and not make_monitor().extract(warm, scale=sc.scale)["valid"]:
            raise ValueError("invalid registered scaled initial ranking state")
        if variant in ("original", "late"):
            for prepared in modes.values():
                probe = warm.to(prepared.personalization.dtype)
                iteration_step(probe, torch.empty_like(probe), prepared, dangling, alpha=sc.alpha, scale=sc.scale)
            del probe
        else:
            update = Update(variant, modes[precision], dangling, sc, dangling_count=base_record["dangling_count"])
            update.step(warm, torch.empty_like(warm), True)
            if update.stream and update.skip and not update.direct:
                update.step(warm, torch.empty_like(warm), True, need_state=False)
        del warm
    checker, check_product = _checker(backend, graph, queries, cfg)
    checker.evaluate(initial)
    checker.reference_step(initial)
    if check_product is not None:
        check_product.report["capability_status"] = "preflight_executed"
    make_monitor().extract(initial)
    prepared_checker = checker
    query_runtime = None
    if runtime['preparation']=='compact':
        from .query_runtime import QueryRuntime
        query_runtime = QueryRuntime(graph,queries,cfg,backend.device)
        if primary:
            # Preflight the actual registered descriptor once. Materialization
            # of a fresh request still runs inside every query.
            x0, v0, _ = query_runtime.materialize(measure=False)
            v_ref = torch.as_tensor(np.array(queries.V64, copy=True), device=backend.device)
            if not torch.equal(initial, x0) or not torch.equal(v_ref, v0):
                raise RuntimeError("registered request differs from the verified input")
            del x0, v0, v_ref
    backend.synchronize()
    setup_ms = (time.perf_counter() - setup_start) * 1000
    environment = _environment(backend)
    comparison_key = identity({
        "delay_checks": delayed,
        "goal": "ranking", "protocol": rank_protocol_id, "candidates": candidate_hash,
        "graph": graph.graph_hash, "queries": queries.input_hash, "alpha": sc.alpha,
        "reference_id": reference_id, "max_iter": sc.max_iter, "check_every": sc.check_every,
        "initial_check": sc.initial_check, "checker": cfg["online_check"],
        "extra_checks": sorted({s["after_iterations"] for s in cfg["policy"].get("switches", [])
                                if s["after_iterations"] < sc.max_iter and s["after_iterations"] % sc.check_every}),
        "timing": timing_contract, "environment": environment,
        "repeat": cfg["repeat"], "code": base_record["code_identity"]})
    append_jsonl(out_dir / "backend.jsonl", {
        "case_id": base_record["case_id"], "environment": environment, "products": reports,
        "checker": None if check_product is None else check_product.report,
        "setup_wall_ms": setup_ms, "adaptive_available_candidates": list(modes) if adaptive else [],
        "adaptive_unavailable_candidates": unavailable,
        "query_timing": timing_contract})

    # Shared, O(K B) reference output. Full reference stays in memory for audit.
    # Residual-derived L1 bound is a sensitivity diagnostic, not a proof of
    # exact real-arithmetic ordering near the K-th boundary.
    reference_bound = reference.trace[-1]["max_rho_l1"] / (1 - sc.alpha)
    ref_report = evaluate_ranking(reference.scores, reference.scores, protocol=protocol,
                                  excluded_nodes=excluded, reference_error_bound=reference_bound)
    reference_artifact = {"reference_id": reference_id, "protocol": asdict(protocol),
                          "ranking_protocol_id": rank_protocol_id, "candidate_mask_hash": candidate_hash,
                          "query_ids": queries.query_ids, "seed_nodes": queries.seed_nodes,
                          "reference_quality": ref_report["ranking_quality"],
                          "reference_error_bound": reference_bound,
                          "reference_diagnostics": ref_report.get("by_column", []),
                          "topk_details": ref_report.get("topk_details", [])}
    root = shared_root(out_dir, artifact_root)
    key = identity({"reference": reference_id, "protocol": rank_protocol_id, "mask": candidate_hash})
    reference_path = root / "ranking_references" / f"{key}.json"
    _immutable_json(reference_path, reference_artifact)
    rows, first_details_hash = [], None
    for repeat in range(cfg["repeat"]):
        if torch.device(backend.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(backend.device)
        backend.synchronize()
        events, ready_at = [], []
        if primary:
            monitor = make_monitor()
            monitor.primary_query = True
            monitor.registered_mask_hash = registered_mask
        query_start = time.perf_counter()
        materialize_start = time.perf_counter()
        if query_runtime is None:
            request = queries_for(graph,cfg,base_record['batch_size'])
            if request.input_hash != queries.input_hash:
                raise RuntimeError('query materialization changed between registered repetitions')
            query_cpu_ms = (time.perf_counter()-materialize_start)*1000
            upload_start = time.perf_counter()
            initial = torch.tensor(np.array(request.initial64,copy=True),dtype=torch.float64,device=backend.device)
            v64 = torch.tensor(np.array(request.V64,copy=True),dtype=torch.float64,device=backend.device)
            backend.synchronize()
            query_device_ms = (time.perf_counter()-upload_start)*1000
        else:
            request = queries
            initial,v64,query_device_ms = query_runtime.materialize(measure=not primary)
            query_cpu_ms = 0.0  # registered descriptor; no dense hashing online
        bind_start = time.perf_counter()
        for mode in modes.values():
            mode.personalization.copy_(v64)
        checker = prepared_checker if query_runtime is not None else (
            CPUResidualChecker(graph,request,sc.alpha) if check_product is None else
            TorchResidualChecker(check_product,v64,dangling,sc.alpha))
        if not primary:
            monitor = make_monitor()
            backend.synchronize()
        query_bind_ms = None if primary else (time.perf_counter()-bind_start)*1000
        solve_start = time.perf_counter()
        prepare_ms = (solve_start - query_start) * 1000
        try:
            result = solve(initial_state=initial, dangling=dangling, modes=modes, checker=checker,
                           fixed_rounds=budget, delay_checks=delayed,
                           on_ranking_ready=ready_at.append,
                           policy=policy, config=sc, ranking_monitor=monitor, runtime=runtime, update=update,
                           event_sink=None if compact else lambda kind, point: events.append((kind, point)))
            backend.synchronize()
            audit_ready = time.perf_counter()
            if len(ready_at) != int(result.ranking_output is not None):
                raise RuntimeError("missing or duplicate Top-K completion timestamp")
            # Failed runs without a ranking output retain the diagnostic duration.
            solve_end = ready_at[0] if ready_at else audit_ready
            wall_ms, query_ms = (solve_end - solve_start) * 1000, (solve_end - query_start) * 1000
        finally:
            for kind, point in events:
                stem = {"checkpoint": "checkpoints", "decision": "adaptive_decisions",
                        "rank_checkpoint": "rank_checkpoints"}.get(kind)
                if stem is None:
                    raise ValueError(f"unknown solver evidence event: {kind}")
                append_jsonl(out_dir / f"{stem}.jsonl", {"case_id": base_record["case_id"], "repeat": repeat, **point})

        verify_start = time.perf_counter()
        scores = result.scores.detach().cpu().numpy()
        residual = check_original_residual(scores, graph, request, sc.alpha)
        quality = compare_solution(scores, reference.scores)
        numeric_ok = (residual.finite and residual.max_rho_l1 <= (1-sc.alpha)*sc.epsilon_l1
                      and quality["finite"] and quality["metrics_finite"]
                      and quality["l1_error_max"] <= sc.epsilon_l1 + reference_bound
                      and quality["mass_error_max"] <= sc.epsilon_l1 and quality["min_value"] >= 0)
        output = result.ranking_output or {}
        rank = evaluate_ranking(scores, reference.scores, protocol=protocol,
                                excluded_nodes=excluded, returned_ids=output.get("ids"),
                                reference_error_bound=reference_bound)
        execution_ok = result.status not in {"ERROR", "NONFINITE", "INVALID_STATE"}
        overall = "PASS" if execution_ok and rank["ranking_quality"] == "PASS" else (
            result.status if not execution_ok else "RANKING_FAIL")
        row = dict(base_record, repeat=repeat, expected_repeats=cfg["repeat"], comparison_key=comparison_key,
                   goal="ranking", status=overall, solver_status=result.status,
                   execution_status="OK" if execution_ok else result.status,
                   termination_reason=result.termination_reason, numerical_quality="PASS" if numeric_ok else "FAIL",
                   ranking_quality=rank["ranking_quality"], ranking_protocol_id=rank_protocol_id,
                   ranking_protocol=asdict(protocol), candidate_mask_hash=candidate_hash,
                   reference_id=reference_id, reference_artifact=os.path.relpath(reference_path, out_dir),
                   delay_checks=delayed,
                   ranking_stop_rule_id=identity({"rule": ({"fixed_rounds": budget} if budget else
                                                 "local_topk_v1" if runtime["check_policy"] == "topk" else STOP_RULE),
                                                  "delay_checks": delayed,
                                                  "protocol": rank_protocol_id}),
                   rank_timing_contract=timing_contract, rank_runtime=runtime,
                   phase_timings=result.phase_timings, runtime_counters=result.runtime_counters,
                   query_cpu_materialization_ms=query_cpu_ms, query_device_materialization_ms=query_device_ms,
                   query_bind_ms=query_bind_ms,
                   reason=result.reason, iterations=result.iterations,
                   max_iter=sc.max_iter, check_every=sc.check_every,
                   stopped_before_budget=(result.termination_reason == "RANK_RULE" and result.iterations < sc.max_iter),
                   solve_wall_ms=wall_ms, rank_solve_wall_ms=wall_ms, rank_query_wall_ms=query_ms,
                   query_prepare_ms=prepare_ms, rank_check_ms=result.rank_check_ms,
                   rank_confirm_ms=result.rank_confirm_ms, rank_output_ms=result.rank_output_ms,
                   output_transfer_ms=output.get("transfer_ms", 0.0),
                   setup_wall_ms=setup_ms, setup_plus_first_solve_ms=setup_ms+query_ms if repeat == 0 else None,
                   max_rho_l1=residual.max_rho_l1, original_rho_l1_by_column=list(residual.rho_l1_by_column),
                   switches=result.switches, **quality)
        for name in ("recall_tie_at_k_by_column", "ndcg_ref_at_k_by_column", "ranking_quality_by_column"):
            row[name] = rank.get(name, [])
        if primary:
            row["initial_check_in_setup"] = True
            # Without internal device fences a host stopwatch can attribute pending
            # work to the next phase. Only the complete query and the independently
            # bounded fixed iteration block are valid device-complete durations.
            row["host_prepare_submit_ms"] = prepare_ms
            row["query_prepare_ms"] = row["rank_check_ms"] = None
            if budget:
                row["rank_check_ms"] = 0.0
            row["output_transfer_ms"] = None
            for key in ("fp64_checker_ms", "checker_inside_confirmation_ms",
                        "ranking_confirm_exclusive_ms", "ranking_observe_ms"):
                row["phase_timings"][key] = None
        row["first_stable_iteration"] = next((point["iteration"] for point in result.ranking_trace
                                              if point["valid"] and all(point["stable_by_column"])), None)
        row["ranking_checkpoints"] = len(result.ranking_trace)
        if not compact:
            row["ranking_by_column"] = rank.get("by_column", [])
        else:
            # Keep failed column diagnostics and the first online confirmation, not every Top-K list.
            row["failed_columns"] = [detail for detail in rank.get("by_column", [])
                                     if detail.get("ranking_quality") != "PASS"]
            first_probe = next((point for point in result.ranking_trace
                                if any(v is not None for v in point["confirmed_by_column"])), None)
            row["first_confirmation"] = None if first_probe is None else dict(
                iteration=first_probe["iteration"],
                failed=[i for i, ok in enumerate(first_probe["confirmed_by_column"]) if ok is False])
        row["resolved_algorithms"] = {name: report.get("alg_resolved", "unknown") for name, report in reports.items()}
        row["declared_compute_dtypes"] = {name: report.get("declared_compute_dtype", "unknown") for name, report in reports.items()}
        used, last, active = {}, 0, precision
        for change in result.switches:
            boundary = change["after_iterations"]
            used[active] = used.get(active, 0) + boundary-last
            last, active = boundary, change["to"]
        used[active] = used.get(active, 0) + result.iterations-last
        row.update(final_precision=active, precision_steps={p: n for p, n in used.items() if n})
        if adaptive:
            row.update(adaptive_profile_ms=result.adaptive_profile_ms,
                       adaptive_decision_count=len(result.decisions), adaptive_probe_strategy=policy.probe_strategy,
                       adaptive_available_candidates=list(modes), adaptive_unavailable_candidates=unavailable,
                       adaptive_full_search_count=sum(d.get("probe_scope", "full") in {"full", "guard_escalated"} for d in result.decisions),
                       adaptive_guard_only_count=sum(d.get("probe_scope") == "current_only" for d in result.decisions),
                       adaptive_guard_escalation_count=sum(d.get("probe_scope") == "guard_escalated" for d in result.decisions),
                       adaptive_probe_step_count=sum(d.get("probe_step_count", 0) for d in result.decisions),
                       adaptive_timed_probe_step_count=sum(d.get("timed_probe_step_count", 0) for d in result.decisions),
                       adaptive_reference_reuse_count=sum(bool(d.get("reference_reused")) for d in result.decisions))
        if torch.device(backend.device).type == "cuda":
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(backend.device)
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(backend.device)
        if compact:
            digest, details_file = identity(rank.get("topk_details", [])), None
        else:
            digest, details_file = _write_rank_details(out_dir, artifact_root, graph, queries, cfg, reference_id,
                                                      rank, row["case_id"], repeat, first_details_hash)
        if repeat == 0:
            first_details_hash = digest
        row.update(ranking_details_hash=digest, ranking_details_file=details_file,
                   ranking_details_reuse_repeat=0 if not compact and details_file is None else None)
        for col, query_id in enumerate(() if compact else request.query_ids):
            detail = rank.get("by_column", [{}] * len(request.query_ids))[col]
            append_jsonl(out_dir / "ranking_columns.jsonl", {
                "case_id": row["case_id"], "repeat": repeat, "query_id": query_id,
                "termination_reason": result.termination_reason, **detail})
        if save_scores:
            directory = out_dir / "solutions"
            directory.mkdir(exist_ok=True)
            np.save(directory / f"{row['case_id']}_{repeat}.npy", scores, allow_pickle=False)
        row["post_query_diagnostics_ms"] = (audit_ready - solve_end) * 1000
        row["offline_verify_ms"] = (time.perf_counter() - verify_start)*1000
        if base_record.get("product_calls_per_sample"):
            with torch.no_grad():
                row["product_ms"] = _product_sample(modes[precision], initial, sc.scale,
                                                    base_record["product_calls_per_sample"])
        append_jsonl(out_dir / "application.jsonl", row)
        rows.append(row)
        del scores, result, rank, request, initial, v64, checker, monitor
    return rows
