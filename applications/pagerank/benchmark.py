"""CLI and experiment composition. GPU imports only occur in device commands."""

import argparse
import copy
import hashlib
import importlib.metadata
import itertools
import json
import math
import platform
import random
import sys
import time
import traceback
import uuid
import zipfile
from dataclasses import asdict
from pathlib import Path

from .config import (REPO_ROOT, algorithm_tokens, graph_specs, load_config, resolve_path,
                     solve_config, validate_config)
from .models import PRECISIONS, Mode, SolveConfig
from .results import append_jsonl, create_output, identity, summarize, write_csv, write_json


def parser():
    root = argparse.ArgumentParser(description="PageRank / PPR with isolated FlagSparse products")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("audit", "reference", "run", "smoke"):
        p = commands.add_parser(name)
        p.add_argument("input", nargs="?", help="MatrixMarket adjacency file (row is source)")
        p.add_argument("--matrix")
        p.add_argument("--config")
        p.add_argument("--manifest")
        p.add_argument("--graph-ids")
        p.add_argument("--synthetic", nargs="?", const="tiny4", choices=["tiny4", "sink3", "all_dangling", "ranktoy"])
        p.add_argument("--weighted", action="store_true", help="preserve nonnegative weights; default unweighted")
        p.add_argument("--orientation", choices=["row_to_col", "col_to_row"])
        p.add_argument("--task", choices=["pr", "ppr"])
        p.add_argument("--operator", choices=["spmv", "spmm", "columnwise_spmv"])
        p.add_argument("--backend", choices=["flagsparse", "torch"])
        p.add_argument("--device")
        p.add_argument("--alg", help="auto/default, all, or comma-separated explicit algorithm names")
        p.add_argument("--algorithm-config", help="JSON object of backend tuning options")
        p.add_argument("--profile")
        p.add_argument("--precisions", help="all or comma-separated names, e.g. fp32,fp64,fp16_fp32")
        p.add_argument("--batch-sizes", help="comma-separated PPR batch sizes")
        p.add_argument("--personalization", choices=["uniform", "seed", "random"])
        p.add_argument("--initialization", choices=["personalization", "uniform", "random"])
        p.add_argument("--seed-nodes", help="comma-separated IDs in the manifest's node namespace")
        p.add_argument("--seed", type=int)
        p.add_argument("--alpha", type=float)
        p.add_argument("--epsilon", type=float)
        p.add_argument("--goal", choices=["numerical", "ranking"])
        p.add_argument("--rank-runtime", choices=["legacy", "optimized", "controlled", "topk"])
        p.add_argument("--profile-phases", action="store_true")
        p.add_argument("--rank-k", type=int)
        p.add_argument("--rank-min-recall", type=float)
        p.add_argument("--rank-min-ndcg", type=float)
        p.add_argument("--rank-stable-checks", type=int)
        p.add_argument("--rank-include-seed", action="store_true", help="include PPR query seeds in ranking candidates")
        p.add_argument("--artifact-root", help="shared small reference/source artifacts; no full score arrays are stored here")
        p.add_argument("--max-iter", type=int)
        p.add_argument("--check-every", type=int)
        p.add_argument("--no-initial-check", action="store_true")
        p.add_argument("--repeat", type=int)
        p.add_argument("--warmup", type=int)
        p.add_argument("--scale", help="positive multiplier or n (explicitly experimental)")
        p.add_argument("--rank-ablation", action="store_true",
                       help="compact fixed ranking sweep: compare scale 1 and --scale (default 256)")
        p.add_argument("--rank-updates", help="ablation variants, including original")
        p.add_argument("--scaled-study", action="store_true", help="only original FP32 and FP64 at scale 1")
        p.add_argument("--switch-pilot", metavar="A,B|fixed", help="scaled five strategies at A,B or just three fixed precisions")
        p.add_argument("--fixed-rounds", help="also benchmark independent fixed-length queries, e.g. 10,20,30,45,60")
        p.add_argument("--start-precision", choices=list(PRECISIONS))
        p.add_argument("--switches", help="e.g. 10:fp32,40:fp64; completed iterations before switch")
        p.add_argument("--policy", choices=["fixed", "fixed_switch", "adaptive_error", "adaptive_cost", "adaptive_rank_cost"])
        p.add_argument("--adaptive-candidates", help="ordered precision names; must include fp64")
        p.add_argument("--adaptive-theta", type=float, help="per-column one-step error / original residual budget")
        p.add_argument("--adaptive-probe-repeats", type=int, help="same-state full-step samples per candidate")
        p.add_argument("--adaptive-horizon", type=int, help="switch-cost amortization horizon; default check_every")
        p.add_argument("--adaptive-probe-strategy", choices=["legacy", "cached"],
                       help="legacy probes all candidates each check; cached reuses timings with fresh error guards")
        p.add_argument("--adaptive-probe-interval", type=int,
                       help="cached full-search interval in completed iterations; multiple of check_every")
        p.add_argument("--adaptive-timing-refresh-interval", type=int,
                       help="cached timing age in completed iterations before remeasurement; default 50")
        p.add_argument("--adaptive-min-gain", type=float,
                       help="minimum relative cost improvement before leaving a feasible current mode; default 0")
        p.add_argument("--online-check", choices=["cpu", "device"])
        p.add_argument("--checker-alg", help="one fixed FP64 algorithm; independent of --alg")
        p.add_argument("--reference-epsilon", type=float)
        p.add_argument("--save-scores", action="store_true")
        p.add_argument("--save-reference-scores", action="store_true",
                       help="save full FP64 reference arrays for run; quality checks always use the reference, even without this flag")
        p.add_argument("--fail-fast", action="store_true")
        p.add_argument("--output", required=True, help="new/empty output directory")
    p = commands.add_parser("algorithms", help="list public registered algorithms (not a device verification)")
    p.add_argument("--operator", choices=["spmv", "spmm"], default="spmv")
    p.add_argument("--backend", choices=["flagsparse", "torch"], default="flagsparse")
    p.add_argument("--device", default=None)
    p = commands.add_parser("summarize")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--baseline-precision", default="fp32", choices=list(PRECISIONS))
    p.add_argument("--baseline-mode", choices=["spmv", "spmm", "columnwise_spmv"])
    p.add_argument("--baseline-alg")
    p.add_argument("--baseline-policy", default="fixed", choices=["fixed", "fixed_switch", "adaptive_error", "adaptive_cost", "adaptive_rank_cost"])
    p.add_argument("--baseline-probe-strategy", choices=["legacy", "cached"],
                   help="disambiguate adaptive baseline variants")
    p.add_argument("--plots", action="store_true", help="export PNG/SVG using matplotlib")
    return root


def configuration(args):
    overrides = {}
    if args.switch_pilot is not None:
        if (not args.rank_ablation or args.scaled_study or args.rank_updates not in (None, "original")
                or args.switches or args.start_precision or args.policy or args.precisions):
            raise ValueError("--switch-pilot requires --rank-ablation and provides its own policies and precisions")
        args.rank_updates = "original"
        args.precisions = "fp32,fp16_fp32,fp16_fp16"
        if args.switch_pilot != "fixed":
            args.fixed_rounds = args.fixed_rounds or "45"
    if args.fixed_rounds is not None and not args.rank_ablation:
        raise ValueError("--fixed-rounds requires --rank-ablation")
    if (args.rank_updates is not None or args.scaled_study) and not args.rank_ablation:
        raise ValueError("--rank-updates requires --rank-ablation")
    if args.rank_ablation:
        from .update_variants import parse_updates
        if args.command != "run" or args.save_scores or args.save_reference_scores:
            raise ValueError("--rank-ablation requires run without full score exports")
        args.scale = args.scale or "256"
        if args.precisions is None and not args.config and args.backend != "torch":
            args.precisions = "fp32,fp64,fp16_fp16,fp16_fp32"
        args.rank_runtime = args.rank_runtime or "controlled"
        args.rank_updates = args.rank_updates or ("original,skip" if args.backend == "torch"
                                                else "original,skip,fused,combined")
        parse_updates(args.rank_updates)
    simple = {"task": "task", "alpha": "alpha", "epsilon": "epsilon_l1", "max_iter": "max_iter",
              "check_every": "check_every", "repeat": "repeat", "warmup": "warmup_steps", "seed": "run_order_seed"}
    for arg, key in simple.items():
        if getattr(args, arg) is not None:
            overrides[key] = getattr(args, arg)
    if args.rank_runtime is not None:
        from .ranking_options import preset
        overrides["rank_runtime"] = preset(args.rank_runtime)
    if args.profile_phases:
        overrides.setdefault("rank_runtime", {})["profile_phases"] = True
    if args.goal is not None:
        overrides["goal"] = args.goal
    for arg, key in (("rank_k", "k"), ("rank_min_recall", "min_recall"),
                     ("rank_min_ndcg", "min_ndcg"), ("rank_stable_checks", "stable_checks")):
        if getattr(args, arg) is not None:
            overrides.setdefault("ranking", {})[key] = getattr(args, arg)
    if args.rank_include_seed:
        overrides.setdefault("ranking", {})["exclude_seeds"] = False
    execution = {}
    for arg, key in [("backend", "provider"), ("device", "device"), ("alg", "algorithm"),
                     ("operator", "product_mode"), ("profile", "profile")]:
        if getattr(args, arg) is not None:
            execution[key] = getattr(args, arg)
    if args.algorithm_config is not None:
        execution["algorithm_config"] = json.loads(args.algorithm_config)
    if args.backend == "torch" and args.device is None:
        execution["device"] = "cpu"
    if args.task and not args.operator:
        execution["product_mode"] = "spmv" if args.task == "pr" else "spmm"
    if args.operator and not args.task:
        overrides["task"] = "pr" if args.operator == "spmv" else "ppr"
    if execution:
        overrides["execution"] = execution
    if args.precisions:
        overrides["precisions"] = list(PRECISIONS) if args.precisions == "all" else args.precisions.split(",")
    if args.batch_sizes:
        overrides["batch_sizes"] = [int(b) for b in args.batch_sizes.split(",")]
    if args.no_initial_check:
        overrides["initial_check"] = False
    if args.scale:
        overrides["scale"] = {"kind": "n"} if args.scale == "n" else {"kind": "fixed", "value": float(args.scale)}
    if args.personalization:
        overrides["personalization"] = {"kind": args.personalization}
    if args.seed_nodes:
        overrides.setdefault("personalization", {})["seed_nodes"] = [int(x) for x in args.seed_nodes.split(",")]
    if args.initialization:
        overrides["initialization"] = {"kind": args.initialization}
    if args.online_check or args.checker_alg:
        overrides["online_check"] = {}
        if args.online_check:
            overrides["online_check"]["placement"] = args.online_check
        if args.checker_alg:
            overrides["online_check"]["algorithm"] = args.checker_alg
    if args.reference_epsilon is not None:
        overrides["reference"] = {"epsilon_l1": args.reference_epsilon}
    if args.policy is not None:
        overrides["policy"] = {"kind": args.policy}
    if args.switches is not None or args.start_precision is not None:
        if args.policy is not None and args.policy != "fixed_switch":
            raise ValueError("--start-precision/--switches require fixed_switch, not an adaptive/fixed policy")
        if not args.start_precision or not args.switches:
            raise ValueError("provide both --start-precision and --switches")
        switches = []
        for item in args.switches.split(","):
            count, precision = item.split(":", 1)
            switches.append({"after_iterations": int(count), "precision": precision})
        overrides["policy"] = {"kind": "fixed_switch", "start_precision": args.start_precision, "switches": switches}
    adaptive_options = {
        "candidates": args.adaptive_candidates.split(",") if args.adaptive_candidates is not None else None,
        "theta": args.adaptive_theta, "probe_repeats": args.adaptive_probe_repeats,
        "horizon": args.adaptive_horizon,
        "probe_strategy": args.adaptive_probe_strategy,
        "probe_interval": args.adaptive_probe_interval,
        "timing_refresh_interval": args.adaptive_timing_refresh_interval,
        "min_gain": args.adaptive_min_gain,
    }
    for key, value in adaptive_options.items():
        if value is not None:
            overrides.setdefault("policy", {})[key] = value
    if args.input and args.matrix:
        raise ValueError("choose positional matrix or --matrix, not both")
    matrix = args.matrix or args.input
    if sum(bool(x) for x in (matrix, args.synthetic, args.manifest)) > 1:
        raise ValueError("choose one of matrix, synthetic, or manifest")
    if matrix or args.synthetic:
        overrides["manifest"] = None
        overrides["graph_ids"] = None
        overrides["graph"] = {"id": Path(matrix).stem if matrix else args.synthetic,
                              "orientation": args.orientation or "row_to_col",
                              "weight_mode": "weighted" if args.weighted else "unweighted"}
        overrides["graph"].update({"path": matrix} if matrix else {"synthetic": args.synthetic})
    elif args.weighted or args.orientation:
        raise ValueError("--weighted/--orientation require --matrix or --synthetic; use manifest fields otherwise")
    if args.manifest:
        overrides["manifest"] = args.manifest
        overrides["graph"] = None
    if args.graph_ids:
        overrides["graph_ids"] = args.graph_ids.split(",")
    cfg = load_config(args.config, overrides)
    if args.switch_pilot is not None:
        from .switch_pilot import pilot_arms
        pilot_arms(args.switch_pilot, cfg["check_every"], cfg["max_iter"], args.fixed_rounds)
        if float(args.scale) != 256 or cfg["rank_runtime"]["profile_phases"]:
            raise ValueError("switch pilot requires scale 256 and uninstrumented queries")
    if args.fixed_rounds is not None:
        from .update_variants import parse_rounds
        parse_rounds(args.fixed_rounds)
        if cfg["rank_runtime"]["profile_phases"]:
            raise ValueError("--fixed-rounds measures uninterrupted propagation without --profile-phases")
    if args.rank_ablation:
        if cfg["goal"] != "ranking" or cfg["policy"]["kind"] != "fixed":
            raise ValueError("--rank-ablation requires --goal ranking and a fixed policy")
        if args.scale == "n" or float(args.scale) <= 1:
            raise ValueError("ablation scale must be a fixed number greater than one")
        if cfg["execution"]["provider"] == "torch" and set(parse_updates(args.rank_updates)) - {"original", "skip", "late"}:
            raise ValueError("CPU diagnostics cannot run Triton updates")
    if cfg["goal"] != "ranking" and "ranking" in overrides:
        raise ValueError("ranking options require --goal ranking (or goal=ranking in config)")
    if cfg["goal"] == "ranking" and args.command not in {"run", "audit", "reference"}:
        raise ValueError("ranking goal applies to full run, not operator smoke")
    if cfg["policy"]["kind"].startswith("adaptive_"):
        if args.command != "run":
            raise ValueError("adaptive policies apply to full run, not audit/reference/smoke")
        if args.precisions is not None:
            raise ValueError("adaptive runs use --adaptive-candidates, not a fixed --precisions sweep")
    return cfg


def code_snapshot(provider=None):
    from .source_snapshot import build_code_snapshot, flagsparse_package

    return build_code_snapshot(REPO_ROOT, operator_root=flagsparse_package() if provider == "flagsparse" else None)


def snapshot_identity(snapshot):
    return {key: snapshot.get(key) for key in (
        "commit", "tracked_patch_sha256", "application_source_hash", "operator_source_hash")}


def archive_application(out, snapshot):
    """Keep the actual uncommitted application code, not only its hashes."""
    with zipfile.ZipFile(out / "application_source.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, digest in snapshot["application_files"].items():
            content = (REPO_ROOT / relative).read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                raise RuntimeError("application source changed during snapshot; rerun with a frozen checkout")
            archive.writestr(relative.replace("\\", "/"), content)


def queries_for(graph, cfg, batch):
    from .inputs import make_queries
    return make_queries(graph, task=cfg["task"], batch_size=batch, seed=cfg["run_order_seed"],
                        personalization=cfg["personalization"]["kind"],
                        initialization=cfg["initialization"]["kind"],
                        seed_nodes=cfg["personalization"].get("seed_nodes"))


def _backend(cfg):
    from .backends import FlagSparseBackend, TorchBackend
    ex = cfg["execution"]
    profile = json.loads(resolve_path(ex["profile"]).read_text(encoding="utf-8")) if ex.get("profile") else {}
    if ex["algorithm_config"]:
        form = "batch" if ex["product_mode"] == "spmm" else "vector"
        tokens = algorithm_tokens(ex["algorithm"])
        if len(tokens) != 1 or tokens[0] in {"all", "auto"}:
            raise ValueError("--algorithm-config requires one explicit algorithm, not auto/default/all")
        profile[form] = {"algorithm": tokens[0], "config": ex["algorithm_config"]}
    cls = FlagSparseBackend if ex["provider"] == "flagsparse" else TorchBackend
    return cls(device=ex["device"], profile=profile)


def _environment(backend):
    import torch
    env = backend.environment()
    env.update(python_version=platform.python_version(), host_platform=platform.platform(),
               numpy_version=importlib.metadata.version("numpy"),
               scipy_version=importlib.metadata.version("scipy"),
               torch_num_threads=torch.get_num_threads(),
               torch_num_interop_threads=torch.get_num_interop_threads())
    return env


def _reference(graph, queries, cfg):
    from .reference import cpu_reference_solve
    params = SolveConfig(alpha=cfg["alpha"], epsilon_l1=cfg["reference"]["epsilon_l1"],
                         max_iter=cfg["reference"]["max_iter"], check_every=5)
    start = time.perf_counter()
    result = cpu_reference_solve(graph, queries, params)
    if result.status != "PASS":
        raise ValueError(f"independent FP64 reference did not converge: {result.status}; increase reference budget or inspect data")
    return result, (time.perf_counter() - start) * 1000


def _policy(cfg, precision):
    from .precision_policy import AdaptivePolicy, FixedPolicy, FixedSwitchPolicy
    p = cfg["policy"]
    if p["kind"].startswith("adaptive_"):
        return AdaptivePolicy(**p)
    return FixedPolicy(precision) if p["kind"] == "fixed" else FixedSwitchPolicy(p["start_precision"], p["switches"])


def _bind_mode(backend, graph, queries, spec, operator, algorithm):
    import numpy as np
    import torch
    from .columnwise_product import ColumnwiseProduct
    form = "batch" if operator == "spmm" else "vector"
    batch = queries.V64.shape[1] if queries.V64.ndim == 2 else None
    base = backend.bind_product(graph.P64, spec, form=form,
                                batch_size=batch if form == "batch" else None, algorithm=algorithm)
    product = base
    if operator == "columnwise_spmv":
        product = ColumnwiseProduct(base, graph.n, batch, backend.device, spec)
    shape = queries.V64.shape
    rhs = torch.empty(shape, dtype=getattr(torch, spec.storage_dtype), device=backend.device)
    out = torch.empty(shape, dtype=getattr(torch, spec.output_dtype), device=backend.device)
    v = torch.tensor(np.array(queries.V64, copy=True), dtype=getattr(torch, spec.state_dtype), device=backend.device)
    return Mode(spec, product, rhs, out, v), base


def _checker(backend, graph, queries, cfg):
    import numpy as np
    import torch
    from .checkers import CPUResidualChecker, TorchResidualChecker
    if cfg["online_check"]["placement"] == "cpu":
        return CPUResidualChecker(graph, queries, cfg["alpha"]), None
    # Candidate tuning must never alter the common original-problem checker.
    check_cfg = copy.deepcopy(cfg)
    check_cfg["execution"].update(profile=None, algorithm_config={},
                                   algorithm=cfg["online_check"]["algorithm"])
    checker_backend = _backend(check_cfg)
    form = "vector" if queries.V64.ndim == 1 else "batch"
    product = checker_backend.bind_product(graph.P64, PRECISIONS["fp64"], form=form,
                                   batch_size=None if form == "vector" else queries.V64.shape[1],
                                   algorithm=algorithm_tokens(cfg["online_check"]["algorithm"])[0])
    v = torch.tensor(np.array(queries.V64, copy=True), dtype=torch.float64, device=backend.device)
    dangling = torch.tensor(np.array(graph.dangling, copy=True), dtype=torch.bool, device=backend.device)
    return TorchResidualChecker(product, v, dangling, cfg["alpha"]), product


def _solve_case(graph, queries, cfg, precision, algorithm, reference, base_record, out_dir, save_scores, artifact_root=None):
    if cfg.get("goal") == "ranking":
        from .ranking_runner import run_ranking_case
        return run_ranking_case(graph, queries, cfg, precision, algorithm, reference,
                                base_record, out_dir, save_scores, artifact_root=artifact_root)
    import numpy as np
    import torch
    from .pagerank import solve
    from .reference import check_original_residual, compare_solution
    from .backends import UnsupportedError
    from .precision_policy import AdaptivePolicy
    backend = _backend(cfg)
    policy = _policy(cfg, precision)
    adaptive = isinstance(policy, AdaptivePolicy)
    sc = solve_config(cfg, graph.n)
    setup_start = time.perf_counter()
    backend.environment()  # Explicit runtime validation, never inside solver.
    modes, products, unavailable = {}, {}, {}

    def unavailable_candidate(name, exc, stage):
        if not adaptive or name == "fp64":
            raise exc
        unavailable[name] = {"status": "UNSUPPORTED", "stage": stage, "reason": str(exc)}
        append_jsonl(out_dir / "adaptive_capabilities.jsonl", {
            "case_id": base_record["case_id"], "precision": name, **unavailable[name]})

    for name in policy.required_precisions:
        try:
            modes[name], products[name] = _bind_mode(backend, graph, queries, PRECISIONS[name],
                                                    cfg["execution"]["product_mode"], algorithm)
        except UnsupportedError as exc:
            unavailable_candidate(name, exc, "binding")
    initial = torch.tensor(np.array(queries.initial64, copy=True), dtype=torch.float64, device=backend.device)
    dangling = torch.tensor(np.array(graph.dangling, copy=True), dtype=torch.bool, device=backend.device)
    checker, check_product = _checker(backend, graph, queries, cfg)
    reports = {}
    # All planned modes are exercised before timing; use current graph and batch width.
    for name, mode in list(modes.items()):
        mode.rhs.copy_(initial * sc.scale)
        try:
            for _ in range(max(1, cfg["warmup_steps"])):
                mode.product.apply(mode.rhs, out=mode.out)
        except UnsupportedError as exc:
            unavailable_candidate(name, exc, "preflight")
            del modes[name], products[name]
            continue
        base = products[name]
        base.report["capability_status"] = "preflight_executed"
        if hasattr(backend, "diagnostics") and cfg["execution"]["product_mode"] != "columnwise_spmv":
            try:
                backend.diagnostics(base, mode.rhs, mode.out)
            except Exception as exc:
                base.report["diagnostics_error"] = f"{type(exc).__name__}: {exc}"
        reports[name] = copy.deepcopy(base.report)
    if adaptive:
        # Only explicitly unsupported optional candidates may be removed. A
        # compiler/launch failure remains an ERROR, and FP64 is mandatory.
        policy = AdaptivePolicy(**{**cfg["policy"], "candidates": list(modes)})
    checker.evaluate(initial, scale=1.0)
    if check_product is not None:
        check_product.report["capability_status"] = "preflight_executed"
    backend.synchronize()
    setup_ms = (time.perf_counter() - setup_start) * 1000
    environment = _environment(backend)
    checker_identity = {"placement": cfg["online_check"]["placement"],
                        "algorithm": cfg["online_check"]["algorithm"], "precision": "fp64",
                        "provider": cfg["execution"]["provider"] if check_product is not None else "scipy_cpu_fp64",
                        "effective_config": None if check_product is None else check_product.report.get("config"),
                        "profile": None,
                        "form": "vector" if queries.V64.ndim == 1 else "batch"}
    problem = {"graph": graph.graph_hash, "queries": queries.input_hash, "alpha": sc.alpha,
               "epsilon_l1": sc.epsilon_l1, "max_iter": sc.max_iter, "check_every": sc.check_every,
               "initial_check": sc.initial_check, "checker": checker_identity,
               "environment": environment, "code": base_record["code_identity"], "repeat": cfg["repeat"]}
    # Non-periodic fixed switches add online observations. Distinguish that
    # protocol rather than silently pairing with a periodic adaptive run.
    problem["extra_check_iterations"] = sorted({s["after_iterations"] for s in cfg["policy"].get("switches", [])
                                                if s["after_iterations"] < sc.max_iter and s["after_iterations"] % sc.check_every})
    comparison_key = identity(problem)
    backend_record = {"case_id": base_record["case_id"], "environment": environment,
                      "products": reports, "checker": None if check_product is None else check_product.report,
                      "setup_wall_ms": setup_ms,
                      "adaptive_requested_candidates": cfg["policy"].get("candidates", []),
                      "adaptive_available_candidates": list(modes) if adaptive else [],
                      "adaptive_unavailable_candidates": unavailable,
                      "adaptive_preparation": "all available candidates prebound in setup; no lazy preparation during switching" if adaptive else None}
    append_jsonl(out_dir / "backend.jsonl", backend_record)
    rows = []
    for repeat in range(cfg["repeat"]):
        if torch.device(backend.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(backend.device)
        backend.synchronize()
        start = time.perf_counter()
        events = []
        try:
            result = solve(initial_state=initial, dangling=dangling, modes=modes,
                           checker=checker, policy=policy, config=sc,
                           event_sink=lambda kind, point: events.append((kind, point)))
            backend.synchronize()
            wall_ms = (time.perf_counter() - start) * 1000
        finally:
            # Preserve completed observations if a later probe/kernel raises,
            # while keeping disk I/O outside successful solve_wall_ms.
            for kind, point in events:
                stem = "checkpoints" if kind == "checkpoint" else "adaptive_decisions"
                append_jsonl(out_dir / f"{stem}.jsonl", {
                    "case_id": base_record["case_id"], "repeat": repeat, **point})
        verify_start = time.perf_counter()
        scores = result.scores.detach().cpu().numpy()
        residual = check_original_residual(scores, graph, queries, sc.alpha)
        quality = compare_solution(scores, reference.scores)
        reference_rho = reference.trace[-1]["max_rho_l1"]
        reference_bound = reference_rho / (1 - sc.alpha)
        quality_ok = (residual.finite and residual.max_rho_l1 <= (1 - sc.alpha) * sc.epsilon_l1
                      and quality["finite"] and quality["metrics_finite"]
                      and quality["l1_error_max"] <= sc.epsilon_l1 + reference_bound
                      and quality["mass_error_max"] <= sc.epsilon_l1 and quality["min_value"] >= 0)
        status = result.status
        if status == "PASS" and not quality_ok:
            status = "QUALITY_FAIL"
        offline_ms = (time.perf_counter() - verify_start) * 1000
        row = dict(base_record, repeat=repeat, expected_repeats=cfg["repeat"], comparison_key=comparison_key,
                   status=status, reason=result.reason if status == result.status else "independent offline quality check failed",
                   iterations=result.iterations, solve_wall_ms=wall_ms, setup_wall_ms=setup_ms,
                   setup_plus_first_solve_ms=setup_ms + wall_ms if repeat == 0 else None,
                   offline_verify_ms=offline_ms, max_rho_l1=residual.max_rho_l1,
                   original_rho_l1_by_column=residual.rho_l1_by_column, switches=result.switches,
                   resolved_algorithms={name: report.get("alg_resolved", "unknown") for name, report in reports.items()},
                   declared_compute_dtypes={name: report.get("declared_compute_dtype", "unknown") for name, report in reports.items()},
                   **quality)
        if adaptive:
            row.update(adaptive_profile_ms=result.adaptive_profile_ms,
                       adaptive_decision_count=len(result.decisions),
                       adaptive_available_candidates=list(modes),
                       adaptive_unavailable_candidates=unavailable)
            row.update(
                adaptive_probe_strategy=policy.probe_strategy,
                adaptive_full_search_count=sum(d.get("probe_scope", "full") in ("full", "guard_escalated")
                                               for d in result.decisions),
                adaptive_guard_only_count=sum(d.get("probe_scope") == "current_only" for d in result.decisions),
                adaptive_guard_escalation_count=sum(d.get("probe_scope") == "guard_escalated" for d in result.decisions),
                adaptive_probe_step_count=sum(d.get("probe_step_count", 0) for d in result.decisions),
                adaptive_timed_probe_step_count=sum(d.get("timed_probe_step_count", 0) for d in result.decisions),
                adaptive_reference_reuse_count=sum(bool(d.get("reference_reused")) for d in result.decisions),
            )
        # Count formal steps only; candidate probes are never iterations.
        used, last, active = {}, 0, precision
        for change in result.switches:
            boundary = change["after_iterations"]
            used[active] = used.get(active, 0) + boundary - last
            last, active = boundary, change["to"]
        used[active] = used.get(active, 0) + result.iterations - last
        row.update(final_precision=active, precision_steps={p: n for p, n in used.items() if n})
        if torch.device(backend.device).type == "cuda":
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(backend.device)
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(backend.device)
        for col, query_id in enumerate(queries.query_ids):
            append_jsonl(out_dir / "ppr_columns.jsonl", {"case_id": row["case_id"], "repeat": repeat,
                         "query_id": query_id, "rho_l1": residual.rho_l1_by_column[col],
                         "l1_error": quality["l1_error_by_column"][col],
                         "pass": math.isfinite(residual.rho_l1_by_column[col])
                         and residual.rho_l1_by_column[col] <= (1-sc.alpha)*sc.epsilon_l1
                         and quality["l1_error_by_column"][col] is not None
                         and quality["l1_error_by_column"][col] <= sc.epsilon_l1 + reference_bound
                         and quality["mass_error_by_column"][col] is not None
                         and quality["mass_error_by_column"][col] <= sc.epsilon_l1
                         and quality["min_value_by_column"][col] is not None
                         and quality["min_value_by_column"][col] >= 0})
        if save_scores:
            target = out_dir / "solutions"
            target.mkdir(exist_ok=True)
            np.save(target / f'{row["case_id"]}_{repeat}.npy', scores, allow_pickle=False)
        append_jsonl(out_dir / "application.jsonl", row)
        rows.append(row)
        del scores, result  # Do not carry the previous GPU result into the next repetition's peak.
    return rows


def _smoke_case(graph, queries, cfg, precision, algorithm, base_record, out_dir):
    import numpy as np
    import torch
    backend = _backend(cfg)
    backend.environment()
    spec = PRECISIONS[precision]
    mode, base = _bind_mode(backend, graph, queries, spec, cfg["execution"]["product_mode"], algorithm)
    dtype = getattr(torch, spec.storage_dtype)
    quantized = graph.P64.copy()
    quantized.data = torch.tensor(graph.P64.data.copy(), dtype=dtype).double().numpy()
    inputs = [queries.initial64, np.random.default_rng(1927).random(queries.initial64.shape)]
    errors, times = [], []
    original_errors = []
    # Use scale-relative tolerance; a tiny probability vector must not pass as all zeros.
    tolerance = {"float64": 1e-11, "float32": 2e-5, "float16": 5e-3, "bfloat16": 5e-2}[spec.output_dtype]
    passed = True
    for values in inputs:
        values = values / values.sum(axis=0)
        mode.rhs.copy_(torch.tensor(values.copy(), dtype=dtype, device=backend.device))
        rhs_before = mode.rhs.clone()
        mode.out.fill_(19)
        backend.synchronize()
        start = time.perf_counter()
        result = mode.product.apply(mode.rhs, out=mode.out)
        backend.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        if result is not mode.out or not torch.equal(rhs_before, mode.rhs):
            raise RuntimeError("product violated out identity or RHS read-only contract")
        actual = result.double().cpu().numpy()
        expected = quantized @ mode.rhs.double().cpu().numpy()
        original = graph.P64 @ values
        magnitude = max(float(np.max(np.abs(expected))), np.finfo(np.float64).tiny)
        errors.append(float(np.max(np.abs(actual - expected))))
        original_errors.append(float(np.max(np.abs(actual - original))))
        passed &= bool(np.allclose(actual, expected, rtol=tolerance, atol=tolerance*magnitude))
    if hasattr(backend, "diagnostics") and cfg["execution"]["product_mode"] != "columnwise_spmv":
        try:
            backend.diagnostics(base, mode.rhs, mode.out)
        except Exception as exc:
            base.report["diagnostics_error"] = str(exc)
    base.report["capability_status"] = "smoke_verified" if passed else "smoke_quality_failed"
    append_jsonl(out_dir / "backend.jsonl", {"case_id": base_record["case_id"], "product": base.report,
                                             "environment": _environment(backend)})
    row = dict(base_record, status="PASS" if passed else "QUALITY_FAIL", repeat=0,
               quantized_input_linf_errors=errors, original_input_linf_errors=original_errors,
               full_call_wall_ms=times, reason="" if passed else "quantized-input independent reference mismatch")
    append_jsonl(out_dir / "application.jsonl", row)
    return [row]


def run_experiments(cfg, args):
    import numpy as np
    from .backends import UnsupportedError
    from .graph_loader import load_graph
    smoke = args.command == "smoke"
    command_start = time.perf_counter()
    out = create_output(args.output)
    snapshot, patch = code_snapshot(cfg["execution"]["provider"])
    ablate = getattr(args, "rank_ablation", False)
    pilot = None
    if getattr(args, "switch_pilot", None) is not None:
        from .switch_pilot import pilot_arms
        pilot = pilot_arms(args.switch_pilot, cfg["check_every"], cfg["max_iter"], args.fixed_rounds)
    budgets = ()
    if ablate:
        from .update_variants import ablation_cases, parse_updates, parse_rounds, PRODUCT_CALLS, DELAYED, STREAM
        budgets = parse_rounds(args.fixed_rounds)
        updates = parse_updates(args.rank_updates)
        saved_snapshot = {"identity": snapshot_identity(snapshot), "ablation_updates": updates}
        if pilot:
            saved_snapshot.update(fixed_rounds=budgets, pilot_arms=pilot)
        elif budgets:
            saved_snapshot.update(fixed_rounds=budgets, product_calls_per_sample=PRODUCT_CALLS)
    elif cfg.get("goal") == "ranking" and not smoke:
        from .ranking_runner import save_shared_source
        saved_snapshot = save_shared_source(out, getattr(args, "artifact_root", None), snapshot, patch)
    else:
        archive_application(out, snapshot)
        (out / "tracked_changes.patch").write_text(patch, encoding="utf-8")
        saved_snapshot = snapshot
    run_id = uuid.uuid4().hex
    cfg = copy.deepcopy(cfg)
    profile_snapshot = None
    if cfg["execution"].get("profile"):
        profile_snapshot = json.loads(resolve_path(cfg["execution"]["profile"]).read_text(encoding="utf-8"))
        write_json(out / "backend_profile.json", profile_snapshot)
        cfg["execution"]["profile"] = str((out / "backend_profile.json").resolve())
    write_json(out / "run.json", {"run_id": run_id, "configuration": cfg, "snapshot": saved_snapshot,
                                  "profile_snapshot": profile_snapshot,
                                  "kind": "operator_smoke" if smoke else "solve",
                                  "timing": "setup includes all candidate binding/JIT; solve includes casts, updates, checks, all adaptive reference/candidate probes, decisions, switches and synchronization; ranking query time also includes per-query materialization, upload and host Top-K output; offline verification separate; setup_plus_first_solve_ms is not an isolated cold-start measurement"})
    selector = algorithm_tokens(cfg["execution"]["algorithm"])
    rows, audits, queries_log = [], [], []
    # Do not hide unavailable runtimes as a list of successful skips.
    try:
        probe_backend = _backend(cfg)
        environment = _environment(probe_backend)
        form = "batch" if cfg["execution"]["product_mode"] == "spmm" else "vector"
        algorithms = probe_backend.list_algorithms(form) if selector == ["all"] else selector
        if not algorithms:
            raise RuntimeError("no registered algorithms returned")
        write_json(out / "environment.json", environment)
    except Exception as exc:
        write_json(out / "startup_failure.json", {"status": "ERROR", "error": str(exc), "traceback": traceback.format_exc()})
        raise
    for graph_spec in graph_specs(cfg):
        graph = load_graph(graph_spec, base_dir=REPO_ROOT)
        audits.append({"id": graph_spec.get("id", graph_spec.get("path", "graph")), **graph.audit})
        write_json(out / "graphs.json", audits)
        batches = [1] if cfg["task"] == "pr" else cfg["batch_sizes"]
        for batch in batches:
            queries = queries_for(graph, cfg, batch)
            queries_log.append({"graph_hash": graph.graph_hash, "batch_size": batch, "input_hash": queries.input_hash,
                                "query_ids": queries.query_ids, "seed_nodes": queries.seed_nodes, "id_namespace": queries.id_namespace})
            write_json(out / "queries.json", queries_log)
            reference, reference_ms = (None, None) if smoke else _reference(graph, queries, cfg)
            if reference is not None:
                directory = out / "references"
                directory.mkdir(exist_ok=True)
                ref_key = identity({"graph": graph.graph_hash, "query": queries.input_hash,
                                    "alpha": cfg["alpha"], "reference": cfg["reference"]})
                scores_file = f"{ref_key}.npy" if getattr(args, "save_reference_scores", False) else None
                if scores_file is not None:
                    np.save(directory / scores_file, reference.scores, allow_pickle=False)
                write_json(directory / f"{ref_key}.json", {"reference_wall_ms": reference_ms,
                           "trace": reference.trace[-1:] if ablate else reference.trace,
                           "status": reference.status, "graph_hash": graph.graph_hash,
                           "input_hash": queries.input_hash, "configuration": cfg["reference"], "alpha": cfg["alpha"],
                           "reference_id": ref_key, "scores_file": scores_file,
                           "scores_shape": list(reference.scores.shape), "scores_dtype": str(reference.scores.dtype),
                           "scores_bytes": int(reference.scores.nbytes)})
            precisions = (cfg["precisions"] if cfg["policy"]["kind"] == "fixed" or smoke else
                          ["fp64"] if cfg["policy"]["kind"].startswith("adaptive_") else [cfg["policy"]["start_precision"]])
            if pilot:
                cases = [(start, alg, arm, 256.0) for arm, (start, _) in pilot.items() for alg in algorithms]
            elif ablate:
                dangling_count = int(graph.dangling.sum())
                cases = ablation_cases(precisions, algorithms, updates, float(args.scale), dangling_count,
                                       study=args.scaled_study)
            else:
                cases = [(p, a, "original", solve_config(cfg, graph.n).scale)
                         for p in precisions for a in algorithms]
            random.Random(cfg["run_order_seed"]).shuffle(cases)
            # Preserve the online order. Each budget starts from the same registered input.
            for budget, (precision, algorithm, update, scale) in itertools.product((None, *budgets), cases):
                if budget is not None and update in DELAYED:
                    continue  # no online checks in a fixed-length query
                case_cfg = dict(cfg, scale={"kind": "fixed", "value": scale}) if ablate else cfg
                if pilot:
                    case_cfg["policy"] = pilot[update][1]
                record = {"kind": "operator_smoke" if smoke else "solve", "run_id": run_id,
                          "graph_id": graph_spec.get("id", Path(graph_spec.get("path", "synthetic")).stem),
                          "graph_hash": graph.graph_hash, "n": graph.n, "nnz": graph.P64.nnz,
                          "code_stable": False,
                          "query_hash": queries.input_hash, "batch_size": batch,
                          "operator": cfg["execution"]["product_mode"], "algorithm": algorithm,
                          "precision": precision, "policy_kind": case_cfg["policy"]["kind"],
                          "policy": case_cfg["policy"], "scale": scale,
                          "backend": cfg["execution"]["provider"], "device": cfg["execution"]["device"],
                          "code_identity": identity(snapshot_identity(snapshot)),
                          "evidence": "REAL_GPU" if cfg["execution"]["provider"] == "flagsparse" else "CPU_SOLVER",
                          "reference_wall_ms": reference_ms, "epsilon_l1": cfg["epsilon_l1"], "alpha": cfg["alpha"]}
                if pilot:
                    record.update(pilot_arm=update, fixed_rounds=budget)
                    if budget is not None:
                        case_cfg["max_iter"] = budget
                elif ablate:
                    if budgets:
                        record["fixed_rounds"] = budget
                        if budget is not None:
                            case_cfg = dict(case_cfg, max_iter=budget)
                        elif update == "original":
                            record["product_calls_per_sample"] = PRODUCT_CALLS
                    record.update(rank_update=update, dangling_count=dangling_count,
                                  skip_dangling=update in ("skip", "combined") or
                                                (update in STREAM and not dangling_count),
                                  fused_update=update in ("fused", "combined", *STREAM))
                if cfg.get("goal") == "ranking":
                    from .ranking_runner import protocol_identity
                    record.update(goal="ranking", ranking_protocol=cfg["ranking"],
                                  ranking_protocol_id=protocol_identity(cfg), reference_id=ref_key)
                record["case_id"] = identity({k: v for k, v in record.items() if k != "run_id"})[:20]
                start = time.perf_counter()
                try:
                    current = (_smoke_case(graph, queries, cfg, precision, algorithm, record, out) if smoke else
                               _solve_case(graph, queries, case_cfg, precision, algorithm, reference, record, out, args.save_scores,
                                           artifact_root=getattr(args, "artifact_root", None)))
                except Exception as exc:
                    error_name = type(exc).__name__
                    status = "UNSUPPORTED" if isinstance(exc, UnsupportedError) else "OOM" if isinstance(exc, MemoryError) or error_name == "OutOfMemoryError" else "ERROR"
                    log = out / "application.jsonl"
                    completed = ([r for r in (json.loads(line) for line in log.read_text(encoding="utf-8").splitlines())
                                  if r["run_id"] == run_id and r["case_id"] == record["case_id"]] if log.exists() else [])
                    failed_repeat = max((r["repeat"] for r in completed), default=-1) + 1
                    failed = dict(record, status=status, reason=f"{error_name}: {exc}", repeat=failed_repeat,
                                  expected_repeats=cfg["repeat"], elapsed_failure_wall_ms=(time.perf_counter()-start)*1000,
                                  comparison_key=None)
                    if cfg.get("goal") == "ranking":
                        failed.update(execution_status=status, termination_reason="EXECUTION_ERROR",
                                      numerical_quality="NOT_EVALUATED", ranking_quality="NOT_EVALUATED")
                    append_jsonl(out / "failures.jsonl", {**failed, "traceback": traceback.format_exc()})
                    append_jsonl(out / "application.jsonl", failed)
                    # pytest captures this even when its temporary result directory
                    # is not returned with a collector bundle.
                    print(f'{record["case_id"]} repeat={failed_repeat}: {failed["reason"]}', file=sys.stderr, flush=True)
                    current = completed + [failed]
                rows.extend(current)
                if cfg.get("goal") != "ranking":
                    write_csv(out / "application.csv", rows)
                label = f" {update} scale={scale:g}" if ablate else ""
                if budget is not None:
                    label += f" rounds={budget}"
                print(f'{record["graph_id"]} B={batch} {record["operator"]} {algorithm} {case_cfg["policy"]["kind"]}/{precision}{label}: ' + ",".join(r["status"] for r in current), flush=True)
                if args.fail_fast and any(r["status"] != "PASS" for r in current):
                    return 2
    for stem in ("ppr_columns", "adaptive_decisions", "adaptive_capabilities"):
        if cfg.get("goal") == "ranking":
            continue  # Detailed JSONL is authoritative; avoid duplicate nested CSV traces.
        path = out / f"{stem}.jsonl"
        if path.exists():
            write_csv(out / f"{stem}.csv", [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()])
    final_snapshot, _ = code_snapshot(cfg["execution"]["provider"])
    stable = snapshot_identity(snapshot) == snapshot_identity(final_snapshot)
    write_json(out / "run_timing.json", {"command_wall_ms": (time.perf_counter()-command_start)*1000,
               "includes": "all selected cases, input loading, independent references, setup, solves, verification and output",
               "code_stable": stable, "isolated_cold_start_measured": False})
    for row in rows:
        row["code_stable"] = stable
    failures_path = out / "failures.jsonl"
    if failures_path.exists():
        failures = [json.loads(line) for line in failures_path.read_text(encoding="utf-8").splitlines()]
        failures_path.write_text("", encoding="utf-8")
        for failure in failures:
            failure["code_stable"] = stable
            append_jsonl(failures_path, failure)
    (out / "application.jsonl").write_text("", encoding="utf-8")
    for row in rows:
        append_jsonl(out / "application.jsonl", row)
    if cfg.get("goal") != "ranking":
        write_csv(out / "application.csv", rows)
    ok = any(r["status"] == "PASS" for r in rows)
    bad = any(r["status"] not in {"PASS", "UNSUPPORTED"} for r in rows)
    explicit_unsupported = selector != ["all"] and any(r["status"] == "UNSUPPORTED" for r in rows)
    return 0 if ok and not bad and not explicit_unsupported and stable else 2


def cpu_command(cfg, args):
    import numpy as np
    from .graph_loader import load_graph
    out = create_output(args.output)
    snapshot, _ = code_snapshot()
    archive_application(out, snapshot)
    write_json(out / "run.json", {"configuration": cfg, "snapshot": snapshot, "evidence": "CPU_CORE", "gpu_validation": "NOT_RUN"})
    reports = []
    for spec in graph_specs(cfg):
        graph = load_graph(spec, base_dir=REPO_ROOT)
        record = {"id": spec.get("id", spec.get("path", "graph")), "graph_hash": graph.graph_hash, **graph.audit}
        reports.append(record)
        write_json(out / "graphs.json", reports)
        if args.command == "reference":
            for batch in ([1] if cfg["task"] == "pr" else cfg["batch_sizes"]):
                queries = queries_for(graph, cfg, batch)
                result, wall_ms = _reference(graph, queries, cfg)
                key = identity({"graph": graph.graph_hash, "queries": queries.input_hash, "alpha": cfg["alpha"], "reference": cfg["reference"]})
                np.save(out / f"{key}.npy", result.scores, allow_pickle=False)
                write_json(out / f"{key}.json", {"graph_hash": graph.graph_hash, "input_hash": queries.input_hash,
                           "query_ids": queries.query_ids, "seed_nodes": queries.seed_nodes,
                           "status": result.status, "iterations": result.iterations, "trace": result.trace,
                           "reference_wall_ms": wall_ms, "configuration": cfg["reference"]})
    print(f'{args.command}: {len(reports)} graph(s), results in {out}', flush=True)
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "summarize":
            rows = summarize(args.input, args.output, baseline_precision=args.baseline_precision,
                             baseline_mode=args.baseline_mode, baseline_alg=args.baseline_alg,
                             baseline_policy=args.baseline_policy, plots=args.plots,
                             baseline_probe_strategy=args.baseline_probe_strategy)
            print(f"summarized {len(rows)} cases in {args.output}")
            return 0
        if args.command == "algorithms":
            cfg = load_config(overrides={"task": "pr" if args.operator == "spmv" else "ppr",
                              "execution": {"provider": args.backend, "device": args.device or ("cpu" if args.backend == "torch" else "cuda:0"),
                                            "product_mode": args.operator}})
            backend = _backend(cfg)
            print(json.dumps({"algorithms": backend.list_algorithms("vector" if args.operator == "spmv" else "batch"),
                              "note": "registered names, not runtime or numerical verification"}, indent=2))
            return 0
        cfg = configuration(args)
        return cpu_command(cfg, args) if args.command in {"audit", "reference"} else run_experiments(cfg, args)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
