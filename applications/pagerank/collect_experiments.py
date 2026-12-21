"""Run existing PageRank CLIs and retain an inspectable result directory.

This module uses only the standard library. It never imports a GPU runtime,
changes the solver, installs dependencies, or copies the input matrices.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET


REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = Path(__file__).resolve().parent
PRECISIONS = ("fp64", "fp32", "fp16_fp16", "fp16_fp32", "bf16_bf16", "bf16_fp32")
LOW_PRECISIONS = PRECISIONS[2:]
DEFAULT_SPMV = "legacy_segbin"
DEFAULT_SPMM = "csr_row_panel"
GPU_REQUIREMENTS = {"auto": "--require-gpu", "cuda": "--require-cuda",
                    "hip": "--require-hip", "dcu": "--require-hcu"}
ADAPTIVE_POLICIES = ("adaptive_error", "adaptive_cost")
ADAPTIVE_VARIANTS = ("legacy", "cached")
DEFAULT_EPSILONS = "1e-6,1e-3"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["cpu", "gpu-smoke", "pr", "ppr", "all"], default="cpu")
    p.add_argument("--suite", choices=["numerical", "ranking"], default="numerical",
                   help="numerical retains the original experiment grid; ranking uses the compact application comparisons")
    p.add_argument("--output", required=True, help="new/empty bundle directory, outside applications/pagerank")
    sources = p.add_mutually_exclusive_group()
    sources.add_argument("--matrix", action="append", help="MatrixMarket adjacency; repeat for several graphs")
    sources.add_argument("--manifest", help="default: applications/pagerank/configs/graphs_local.json")
    p.add_argument("--weighted", action="store_true", help="preserve matrix weights; default deduplicates edges")
    p.add_argument("--orientation", choices=["row_to_col", "col_to_row"], default=None)
    p.add_argument("--spmv-alg", default=DEFAULT_SPMV)
    p.add_argument("--spmm-alg", default=DEFAULT_SPMM)
    p.add_argument("--device", default="cuda:0", help="PyTorch device, e.g. cuda:0 on both NVIDIA and HIP/DCU")
    p.add_argument("--gpu-platform", choices=tuple(GPU_REQUIREMENTS), default="auto",
                   help="require a matching GPU runtime before collecting; dcu also requires FlagTree HCU")
    p.add_argument("--expected-triton-version", help="GPU stages require current-environment FlagTree; optionally pin its actual Triton series, e.g. 3.6")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--batch-sizes", help="default numerical: 1,8,32; default ranking: 32")
    p.add_argument("--personalization", choices=["seed", "random"], default="seed", help="PPR queries; ordinary PR remains uniform")
    p.add_argument("--max-iter", type=int, help="default numerical: 200; default ranking: 500")
    p.add_argument("--check-every", type=int, default=5)
    p.add_argument("--scale", help="numerical default 1024; ranking ablation compares 1 vs this value (default 256)")
    p.add_argument("--rank-ablation", action="store_true",
                   help="fixed precision/output, scale and update controls with compact evidence")
    p.add_argument("--rank-updates", help="comma-separated ablation updates including original (default all)")
    p.add_argument("--scaled-study", action="store_true", help="keep only original FP32/64 at scale 1")
    p.add_argument("--switch-pilot", metavar="A,B|fixed", help="scaled five strategies at A,B or just three fixed precisions")
    p.add_argument("--fixed-rounds", help="also measure independent fixed-length queries and product latency")
    p.add_argument("--start-precision", choices=LOW_PRECISIONS, default="fp16_fp32")
    p.add_argument("--switches", default="10:fp32,40:fp64", help="completed iterations; every boundary must be a multiple of K")
    p.add_argument("--fp32-switch-after", type=int, help="FP32-to-FP64 control boundary; default matches the low-precision schedule's final FP64 boundary")
    adaptive = p.add_mutually_exclusive_group()
    adaptive.add_argument("--policy", choices=(*ADAPTIVE_POLICIES, "adaptive_rank_cost"), help="restrict adaptive groups to one policy in the selected suite")
    adaptive.add_argument("--skip-adaptive", action="store_true", help="diagnose the existing fixed/switch groups only")
    p.add_argument("--adaptive-candidates", help="unique precision names including fp64; ranking defaults fp16_fp32,fp32,fp64; CPU groups always use fp32,fp64")
    p.add_argument("--adaptive-theta", type=float, default=0.05)
    p.add_argument("--adaptive-probe-repeats", type=int, default=2)
    p.add_argument("--adaptive-horizon", type=int)
    p.add_argument("--adaptive-variants", help="numerical default legacy,cached; ranking requires cached")
    p.add_argument("--adaptive-probe-interval", type=int, help="cached full-search interval in completed iterations; default 2*check_every; current-mode error is still checked every K")
    p.add_argument("--adaptive-timing-refresh-interval", type=int, default=50, help="cached timing refresh interval in completed iterations")
    p.add_argument("--adaptive-min-gain", type=float, default=0.05, help="cached cost policy's minimum relative gain before leaving a feasible current mode")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha", type=float, default=0.85)
    quality = p.add_mutually_exclusive_group()
    quality.add_argument("--epsilon", type=float, default=1e-6, help="single quality target (backward-compatible default)")
    quality.add_argument("--epsilons", nargs="?", const=DEFAULT_EPSILONS,
                         help=f"quality sweep, including strict 1e-6; without a value uses {DEFAULT_EPSILONS}")
    p.add_argument("--rank-runtime", choices=["legacy","optimized","controlled","topk"], default=None,
                   help="ranking runtime; legacy preserves the original implementation as a control")
    p.add_argument("--profile-phases", action="store_true", help="diagnostic synchronized phase timings; separate from primary timings")
    p.add_argument("--rank-k", type=int, default=100)
    p.add_argument("--rank-min-recall", type=float, default=0.99)
    p.add_argument("--rank-min-ndcg", type=float, default=0.99)
    p.add_argument("--rank-stable-checks", type=int, default=3)
    p.add_argument("--rank-include-seed", action="store_true", help="include the PPR query seed in ranking candidates (default excludes it)")
    p.add_argument("--save-scores", action="store_true")
    p.add_argument("--save-reference-scores", action="store_true",
                   help="also save full FP64 reference arrays for each run; default retains reference metadata and quality checks only")
    p.add_argument("--plots", action="store_true", help="requires matplotlib; forwarded to summarize")
    p.add_argument("--dry-run", action="store_true", help="write command plan and environment without executing commands")
    p.add_argument("--no-archive", action="store_true",
                   help="compatibility option; collection never creates bundle.zip")
    return p


def _algorithms(value):
    tokens = ["auto" if s.strip() == "default" else s.strip() for s in value.split(",")]
    if not tokens or any(not t for t in tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("algorithm selection must contain unique, nonempty names")
    if "all" in tokens and len(tokens) != 1:
        raise ValueError("all cannot be combined with other algorithms")
    return ",".join(tokens)


def _epsilon_label(value):
    """Canonical scientific label without collapsing distinct float targets."""
    mantissa, exponent = format(Decimal(str(value)).normalize(), "E").lower().split("e")
    return f"epsilon_{mantissa.replace('.', 'p')}e{int(exponent)}"


def _quality_levels(args):
    if args.epsilons is None:
        return [args.epsilon]
    try:
        levels = [float(value.strip()) for value in args.epsilons.split(",")]
    except ValueError as exc:
        raise ValueError("--epsilons must contain comma-separated finite positive numbers") from exc
    if (not levels or any(not math.isfinite(value) or value <= 0 for value in levels)
            or len(set(levels)) != len(levels)):
        raise ValueError("--epsilons must contain unique finite positive numbers")
    if 1e-6 not in levels:
        raise ValueError("--epsilons must retain the strict 1e-6 quality target; use --epsilon for a single target")
    return levels


def _validate(args):
    ranking = args.suite == "ranking"
    if args.switch_pilot is not None:
        if (not args.rank_ablation or args.stage not in ("pr", "ppr") or args.scaled_study
                or args.rank_updates not in (None, "original") or float(args.scale or 256) != 256):
            raise ValueError("--switch-pilot requires original update, scale 256, --rank-ablation and stage pr or ppr")
        from .switch_pilot import pilot_arms
        args.rank_updates = "original"
        if args.switch_pilot != "fixed":
            args.fixed_rounds = args.fixed_rounds or "45"
        pilot_arms(args.switch_pilot, args.check_every, args.max_iter if args.max_iter is not None else 500, args.fixed_rounds)
    if args.stage != "cpu" and args.device.split(":")[0] in ("hip", "rocm", "hcu", "dcu"):
        raise ValueError("PyTorch HIP/DCU uses --device cuda:0. Select Hygon with --gpu-platform dcu.")
    if args.fixed_rounds is not None:
        from .update_variants import parse_rounds
        parse_rounds(args.fixed_rounds)
        if not args.rank_ablation or args.profile_phases:
            raise ValueError("--fixed-rounds requires --rank-ablation without --profile-phases")
    if (args.rank_updates is not None or args.scaled_study) and not args.rank_ablation:
        raise ValueError("--rank-updates requires --rank-ablation")
    if args.rank_ablation:
        from .update_variants import parse_updates, UPDATES
        if not ranking or args.policy or args.fp32_switch_after is not None:
            raise ValueError("--rank-ablation requires --suite ranking without adaptive/switch options")
        if args.save_scores or args.save_reference_scores or args.plots:
            raise ValueError("compact ablation does not export arrays or plots")
        args.rank_updates = ",".join(parse_updates(args.rank_updates or ",".join(UPDATES)))
        args.rank_runtime = args.rank_runtime or "controlled"
        args.skip_adaptive = True
        args.scale = args.scale or "256"
        if args.scale == "n" or float(args.scale) <= 1:
            raise ValueError("--rank-ablation needs a fixed --scale greater than 1")
    if ranking and args.rank_runtime is None:
        args.rank_runtime = 'optimized'
    if not ranking and (args.rank_runtime is not None or args.profile_phases):
        raise ValueError('--rank-runtime/--profile-phases require --suite ranking')
    for name, default in (("batch_sizes", "32" if ranking else "1,8,32"),
                          ("max_iter", 500 if ranking else 200),
                          ("scale", "1" if ranking else "1024"),
                          ("adaptive_candidates", "fp16_fp32,fp32,fp64" if ranking else "fp16_fp32,bf16_fp32,fp32,fp64"),
                          ("adaptive_variants", "cached" if ranking else ",".join(ADAPTIVE_VARIANTS))):
        if getattr(args, name) is None:
            setattr(args, name, default)
    if args.rank_k < 1 or args.rank_stable_checks < 2:
        raise ValueError("--rank-k must be positive and --rank-stable-checks must be at least 2")
    for name in ("rank_min_recall", "rank_min_ndcg"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and in (0, 1]")
    if ranking:
        if args.epsilons is not None:
            raise ValueError("ranking suite has one ranking protocol; --epsilons is a numerical diagnostic only")
        if not args.rank_ablation and (args.scale == "n" or float(args.scale) != 1):
            raise ValueError("ranking suite requires --scale 1 unless --rank-ablation is set")
        if args.adaptive_variants.strip() != "cached":
            raise ValueError("ranking suite requires --adaptive-variants cached")
        if args.policy not in (None, "adaptive_cost", "adaptive_rank_cost"):
            raise ValueError("ranking suite adaptive controls are adaptive_cost and adaptive_rank_cost")
        if args.start_precision != "fp16_fp32":
            raise ValueError("ranking suite fixes its low-precision control to fp16_fp32")
    elif args.policy == "adaptive_rank_cost":
        raise ValueError("adaptive_rank_cost requires --suite ranking")
    for name in ("repeat", "max_iter", "check_every"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0 or args.seed < 0:
        raise ValueError("--warmup and --seed must be nonnegative")
    if not math.isfinite(args.alpha) or not 0 <= args.alpha < 1:
        raise ValueError("--alpha must satisfy 0 <= alpha < 1")
    if not math.isfinite(args.epsilon) or args.epsilon <= 0:
        raise ValueError("--epsilon must be finite and positive")
    _quality_levels(args)
    batches = [int(b.strip()) for b in args.batch_sizes.split(",")]
    if not batches or min(batches) < 1 or len(set(batches)) != len(batches):
        raise ValueError("--batch-sizes must be unique positive integers")
    args.batch_sizes = ",".join(map(str, batches))
    args.spmv_alg = _algorithms(args.spmv_alg)
    args.spmm_alg = _algorithms(args.spmm_alg)
    candidates = [s.strip() for s in args.adaptive_candidates.split(",")]
    if not candidates or len(candidates) != len(set(candidates)) or set(candidates) - set(PRECISIONS) or "fp64" not in candidates:
        raise ValueError("--adaptive-candidates must contain unique known precision names including fp64")
    args.adaptive_candidates = ",".join(candidates)
    if not math.isfinite(args.adaptive_theta) or not 0 < args.adaptive_theta < 1:
        raise ValueError("--adaptive-theta must be finite and satisfy 0 < theta < 1")
    if args.adaptive_probe_repeats < 1:
        raise ValueError("--adaptive-probe-repeats must be positive")
    if args.adaptive_horizon is not None and args.adaptive_horizon < 1:
        raise ValueError("--adaptive-horizon must be positive")
    variants = [value.strip() for value in args.adaptive_variants.split(",")]
    if (not variants or len(set(variants)) != len(variants)
            or set(variants) - set(ADAPTIVE_VARIANTS)):
        raise ValueError("--adaptive-variants must contain unique legacy/cached names")
    args.adaptive_variants = ",".join(variants)
    if args.adaptive_probe_interval is not None and (args.adaptive_probe_interval < 1
            or args.adaptive_probe_interval % args.check_every):
        raise ValueError("--adaptive-probe-interval must be a positive multiple of --check-every")
    if args.adaptive_timing_refresh_interval < 1:
        raise ValueError("--adaptive-timing-refresh-interval must be positive")
    if not math.isfinite(args.adaptive_min_gain) or not 0 <= args.adaptive_min_gain < 1:
        raise ValueError("--adaptive-min-gain must be finite and satisfy 0 <= gain < 1")
    if args.scale != "n":
        scale = float(args.scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("--scale must be n or a finite positive number")
    if (args.weighted or args.orientation is not None) and not args.matrix:
        raise ValueError("--weighted/--orientation require --matrix; manifest fields define their own semantics")
    if args.stage in {"pr", "ppr", "all"} and not args.rank_ablation:
        previous, precision = 0, args.start_precision
        for item in args.switches.split(","):
            point, target = item.strip().split(":", 1)
            point = int(point)
            if not previous < point < args.max_iter:
                raise ValueError("switch boundaries must increase and be strictly below --max-iter")
            if point % args.check_every:
                raise ValueError("each switch boundary must be a multiple of --check-every for fair checks")
            if target not in PRECISIONS or target == precision:
                raise ValueError("each switch must change to a known precision")
            previous, precision = point, target
        if precision != "fp64":
            raise ValueError("the low-precision switch schedule must end in fp64 for the paired FP32-to-FP64 control")
        boundary = args.fp32_switch_after if args.fp32_switch_after is not None else previous
        if not 0 < boundary < args.max_iter or boundary % args.check_every:
            raise ValueError("--fp32-switch-after must be positive, below --max-iter and a multiple of --check-every")
    elif args.fp32_switch_after is not None and (not 0 < args.fp32_switch_after < args.max_iter
                                               or args.fp32_switch_after % args.check_every):
        raise ValueError("--fp32-switch-after must be positive, below --max-iter and a multiple of --check-every")


def _sources(args):
    if args.stage not in {"pr", "ppr", "all"}:
        return []
    if args.matrix:
        return [dict(id=f"matrix_{i:03d}", label=Path(value).stem,
                     selection=["--matrix", str(Path(value).expanduser().resolve()),
                                "--orientation", args.orientation or "row_to_col"] +
                               (["--weighted"] if args.weighted else []),
                     semantics={"orientation": args.orientation or "row_to_col",
                                "weight_mode": "weighted" if args.weighted else "unweighted"})
                for i, value in enumerate(args.matrix)]
    manifest = (Path(args.manifest).expanduser().resolve() if args.manifest else
                APP_ROOT / "configs" / "graphs_local.json")
    document = json.loads(manifest.read_text(encoding="utf-8"))
    graphs = document["graphs"]
    ids = [g["id"] for g in graphs]
    if not ids or any(not isinstance(g, str) or not g or "," in g for g in ids) or len(ids) != len(set(ids)):
        raise ValueError("manifest must contain unique nonempty graph IDs without commas")
    return [dict(id=f"graph_{i:03d}", label=graph["id"], semantics=graph,
                 selection=["--manifest", str(manifest), "--graph-ids", graph["id"]])
            for i, graph in enumerate(graphs)]


def _gpu_probe(args, out):
    # HIP PyTorch exposes cuda:N too. Require the actual HCU compiler for a DCU run.
    flags = [sys.executable, "tools/ci/check_gpu_environment.py", GPU_REQUIREMENTS[args.gpu_platform],
             "--require-triton", "--require-flagtree", "--expected-python-prefix", sys.prefix,
             "--metadata", str(out / "gpu_environment.json")]
    if args.expected_triton_version:
        flags += ["--expected-triton-version", args.expected_triton_version]
    return flags


def build_plan(args):
    """Build only argv lists. No backend is imported and no matrix is opened."""
    _validate(args)
    if args.suite == "ranking":
        return _build_ranking_plan(args)
    out = Path(args.output).expanduser().absolute()
    if out.resolve().is_relative_to(APP_ROOT):
        raise ValueError("--output must be outside applications/pagerank to keep source snapshots stable")
    sources = _sources(args)
    commands = []
    stages = ["cpu", "gpu-smoke", "pr", "ppr"] if args.stage == "all" else [args.stage]
    # A POSIX venv's Python is commonly a symlink to the system binary. Resolving
    # it drops pyvenv.cfg discovery and silently changes every child's packages.
    # Preserve the executable entry point, even when its target is the same file.
    python = sys.executable
    cli = [python, "-m", "applications.pagerank"]

    def add(stage, kind, name, argv, output=None, junit=None):
        cid = f"{len(commands):03d}_{name}"
        gpu = kind in {"gpu_pytest", "algorithms"} or (kind in {"run", "smoke"} and "flagsparse" in argv) or (kind == "summarize" and stage in {"pr", "ppr"})
        commands.append(dict(id=cid, stage=stage, kind=kind, argv=argv, cwd=str(REPO_ROOT),
                             output=None if output is None else str(output),
                             junit=None if junit is None else str(junit),
                             requires_gpu=gpu, log=f"logs/{cid}.log", record=f"commands/{cid}.json", status="PLANNED"))

    def run_cli(stage, name, command, flags, dest):
        add(stage, command, name, cli + [command, *flags, "--output", str(dest)], dest)

    def pytest(stage, folder):
        junit = out / "junit" / f"{folder}.xml"
        add(stage, "gpu_pytest" if folder == "gpu" else "pytest", f"pytest_{folder}",
            [python, "-m", "pytest", "-c", "applications/pagerank/pytest.ini",
             f"applications/pagerank/tests/{folder}", "-q", f"--junitxml={junit}"] +
            (["--require-flagtree"] + (["--expected-triton-version", args.expected_triton_version]
             if args.expected_triton_version else []) if folder == "gpu" else []), junit=junit)

    def summary(stage, source, root, mode, algorithm, label, *, policy="fixed", precisions=("fp32", "fp64"), quality=None, strategy=None):
        for precision in precisions:
            dest = out / "summaries" / stage / source
            if quality is not None:
                dest /= quality
            dest /= f"{label}_{precision}"
            flags = ["--input", str(root), "--baseline-mode", mode,
                     "--baseline-alg", algorithm, "--baseline-precision", precision, "--baseline-policy", policy]
            if strategy is not None:
                flags += ["--baseline-probe-strategy", strategy]
            run_cli(stage, f"summary_{stage}_{source}_{quality + '_' if quality else ''}{label}_{precision}", "summarize",
                    flags + (["--plots"] if args.plots else []), dest)

    policies = () if args.skip_adaptive else (args.policy,) if args.policy else ADAPTIVE_POLICIES
    adaptive_variants = args.adaptive_variants.split(",")
    quality_levels = _quality_levels(args)
    quality_groups = [(epsilon, _epsilon_label(epsilon) if args.epsilons is not None else None)
                      for epsilon in quality_levels]
    fp32_boundary = args.fp32_switch_after
    if fp32_boundary is None and args.stage in {"pr", "ppr", "all"}:
        fp32_boundary = int(args.switches.split(",")[-1].split(":", 1)[0])

    def adaptive_options(policy, variant, *, cpu=False):
        options = ["--policy", policy, "--adaptive-candidates", "fp32,fp64" if cpu else args.adaptive_candidates,
                   "--adaptive-theta", str(args.adaptive_theta), "--adaptive-probe-repeats", str(args.adaptive_probe_repeats),
                   "--adaptive-probe-strategy", variant]
        if args.adaptive_horizon is not None:
            options += ["--adaptive-horizon", str(args.adaptive_horizon)]
        if variant == "cached":
            options += ["--adaptive-probe-interval", str(args.adaptive_probe_interval or 2 * args.check_every),
                        "--adaptive-timing-refresh-interval", str(args.adaptive_timing_refresh_interval),
                        "--adaptive-min-gain", str(args.adaptive_min_gain)]
        return options

    def adaptive_groups(stage, source, root, name, flags, mode, baseline, *, quality, cpu=False):
        label = f"{mode}_{root.name}"
        for variant in adaptive_variants:
            variant_root = root / variant
            for policy in policies:
                run_cli(stage, f"{name}_{variant}_{policy}", "run",
                        flags + adaptive_options(policy, variant, cpu=cpu), variant_root / policy)
            if len(policies) == 2:
                summary(stage, source, variant_root, mode, baseline,
                        f"{label}_{variant}_cost_vs_error", policy="adaptive_error",
                        precisions=("fp64",), quality=quality, strategy=variant)
        if "legacy" in adaptive_variants and "cached" in adaptive_variants:
            for policy in policies:
                summary(stage, source, root, mode, baseline, f"{label}_vs_legacy_{policy}",
                        policy=policy, precisions=("fp64",), quality=quality, strategy="legacy")

    common = ["--max-iter", str(args.max_iter), "--check-every", str(args.check_every),
              "--repeat", str(args.repeat), "--warmup", str(args.warmup), "--seed", str(args.seed),
              "--alpha", str(args.alpha)]
    if args.save_scores:
        common += ["--save-scores"]
    if args.save_reference_scores:
        common += ["--save-reference-scores"]
    if any(stage != "cpu" for stage in stages):
        add("gpu-environment", "environment_probe", "gpu_environment", _gpu_probe(args, out))
    if "cpu" in stages:
        for folder in ("cpu", "solver_cpu"):
            pytest("cpu", folder)
        root = out / "experiments" / "cpu"
        for name in ("audit", "reference"):
            run_cli("cpu", f"cpu_{name}", name, ["--synthetic", "tiny4"], root / name)
        for epsilon, quality in quality_groups:
            quality_root = root / quality if quality else root
            for task, mode in (("pr", "spmv"), ("ppr", "spmm"), ("ppr", "columnwise_spmv")):
                name = f"cpu_{quality + '_' if quality else ''}{mode}"
                flags = ["--synthetic", "tiny4", "--backend", "torch", "--device", "cpu", "--alg", "auto",
                         "--task", task, "--operator", mode, "--online-check", "cpu",
                         "--batch-sizes", "1,8", "--personalization", args.personalization if task == "ppr" else "uniform",
                         *common, "--epsilon", str(epsilon)]
                run_cli("cpu", name, "run", flags + ["--precisions", "fp64,fp32"], quality_root / task / mode / "fixed")
                # A small CPU control exercises the switch at the first check;
                # it does not claim to measure the large-graph GPU schedule.
                cpu_boundary = args.fp32_switch_after or args.check_every
                run_cli("cpu", f"{name}_fp32_switch", "run", flags + ["--start-precision", "fp32",
                        "--switches", f"{cpu_boundary}:fp64"], quality_root / task / mode / "fp32_switch")
                adaptive_groups("cpu", task, quality_root / task / mode / "adaptive_unscaled", name,
                                flags, mode, "auto", quality=quality, cpu=True)
            summary("cpu", "pr", quality_root / "pr", "spmv", "auto", "spmv", quality=quality)
            for mode in ("spmm", "columnwise_spmv"):
                summary("cpu", "ppr", quality_root / "ppr", mode, "auto", mode, quality=quality)
    if "gpu-smoke" in stages:
        for mode in ("spmv", "spmm"):
            add("gpu-smoke", "algorithms", f"algorithms_{mode}",
                cli + ["algorithms", "--operator", mode, "--backend", "flagsparse", "--device", args.device])
        pytest("gpu-smoke", "gpu")
        for graph in ("tiny4", "sink3", "all_dangling"):
            for task, mode, algorithm in (("pr", "spmv", args.spmv_alg), ("ppr", "spmm", args.spmm_alg)):
                flags = ["--synthetic", graph, "--task", task, "--operator", mode, "--backend", "flagsparse",
                         "--device", args.device, "--alg", algorithm, "--precisions", ",".join(PRECISIONS),
                         "--batch-sizes", "1,8,7,33", "--seed", str(args.seed),
                         "--personalization", args.personalization if task == "ppr" else "uniform"]
                run_cli("gpu-smoke", f"smoke_{graph}_{mode}", "smoke", flags,
                        out / "experiments" / "gpu-smoke" / graph / mode)
    baselines = dict(spmv=DEFAULT_SPMV if args.spmv_alg == "all" else args.spmv_alg.split(",")[0],
                     spmm=DEFAULT_SPMM if args.spmm_alg == "all" else args.spmm_alg.split(",")[0])
    for stage in ("pr", "ppr"):
        if stage not in stages:
            continue
        for source in sources:
            root = out / "experiments" / stage / source["id"]
            run_cli(stage, f"{stage}_{source['id']}_audit", "audit", source["selection"], root / "audit")
            modes = [("spmv", args.spmv_alg)] if stage == "pr" else [("spmm", args.spmm_alg), ("columnwise_spmv", args.spmv_alg)]
            checker = DEFAULT_SPMV if stage == "pr" else DEFAULT_SPMM
            for epsilon, quality in quality_groups:
                quality_root = root / quality if quality else root
                name = f"{stage}_{source['id']}_{quality + '_' if quality else ''}"
                for mode, algorithm in modes:
                    flags = [*source["selection"], "--task", stage, "--operator", mode,
                             "--backend", "flagsparse", "--device", args.device, "--alg", algorithm,
                             "--batch-sizes", args.batch_sizes, "--personalization", args.personalization if stage == "ppr" else "uniform",
                             "--online-check", "device", "--checker-alg", checker, *common, "--epsilon", str(epsilon)]
                    variants = [
                        ("fixed", ["--precisions", ",".join(PRECISIONS)]),
                        ("scaled_fixed", ["--precisions", ",".join(LOW_PRECISIONS), "--scale", args.scale]),
                        ("switch", ["--start-precision", args.start_precision, "--switches", args.switches]),
                        ("scaled_switch", ["--start-precision", args.start_precision, "--switches", args.switches,
                                           "--scale", args.scale]),
                        ("fp32_switch", ["--start-precision", "fp32", "--switches", f"{fp32_boundary}:fp64"]),
                        ("scaled_fp32_switch", ["--start-precision", "fp32", "--switches", f"{fp32_boundary}:fp64",
                                                "--scale", args.scale]),
                    ]
                    for variant, options in variants:
                        run_cli(stage, f"{name}{mode}_{variant}", "run", flags + options, quality_root / mode / variant)
                    for scaling, scale_flags in (("unscaled", []), ("scaled", ["--scale", args.scale])):
                        adaptive_groups(stage, source["id"], quality_root / mode / f"adaptive_{scaling}",
                                        f"{name}{mode}_{scaling}", flags + scale_flags, mode,
                                        baselines["spmm" if mode == "spmm" else "spmv"], quality=quality)
                if stage == "pr":
                    summary(stage, source["id"], quality_root, "spmv", baselines["spmv"], "spmv", quality=quality)
                else:
                    summary(stage, source["id"], quality_root, "spmm", baselines["spmm"], "spmm", quality=quality)
                    summary(stage, source["id"], quality_root, "columnwise_spmv", baselines["spmv"], "columnwise_spmv", quality=quality)
    return dict(schema_version=1, suite="numerical", stage=args.stage, dry_run=args.dry_run, output=str(out),
                gpu_platform=args.gpu_platform,
                sources=sources, baselines=baselines, adaptive_policies=list(policies),
                adaptive_variants=adaptive_variants if policies else [], quality_levels=quality_levels,
                quality_sweep=args.epsilons is not None, fp32_switch_after=fp32_boundary, commands=commands,
                save_reference_scores=args.save_reference_scores,
                notes=["CPU stage always uses tiny4 and never evaluates the large graph manifest.",
                       "Collection never creates bundle.zip; --no-archive is accepted for compatibility.",
                       "Runs calculate and verify the FP64 reference but save full reference arrays only with --save-reference-scores. The explicit reference command still exports its array.",
                       "GPU smoke is product correctness/contract evidence, not steady-state performance.",
                       "Fixed-switch boundaries are aligned with K; all variants share query seed and checker.",
                       "Adaptive policy probing/profile cost stays inside solve time. All runner files, including decisions, are retained.",
                       "Adaptive runs report initial precision fp64; policy/decisions/precision_steps describe actual mixed-precision execution.",
                       "CPU adaptive candidates are fp32,fp64 only, with no GPU capability or performance claim.",
                       "Adaptive cost/error comparisons use the same operator and scale subtree to avoid ambiguous baselines.",
                       "Each quality level contains the same precision/policy variants and its own summary roots; speedups never pool epsilon targets.",
                       "The quality sweep retains 1e-6. --epsilon still selects one explicitly requested quality target.",
                       "FP32-to-FP64 controls match the low-precision schedule's final FP64 boundary unless --fp32-switch-after explicitly overrides it.",
                       f"FP32 GPU control boundary={fp32_boundary}; explicit override={args.fp32_switch_after is not None}. CPU switch smoke uses the first check unless explicitly overridden.",
                       "Legacy full-probe and cached adaptive variants are separately labeled; cached candidates always receive fresh same-state error checks.",
                       "Adaptive vs-legacy summaries include both policies, with the selected legacy policy explicitly named as baseline.",
                       "A list uses its first algorithm as explicit summary baseline; all uses the default named baseline.",
                       f"PPR personalization={args.personalization}; SpMM and columnwise SpMV share queries and stop the entire batch together.",
                       f"CLI algorithms/smoke/run use {args.device}; environment probe and GPU pytest use the runtime default device. Match visible devices when selecting a nondefault device.",
                       "Package discovery is environment inventory, not proof that a GPU runtime works.",
                       "Source matrices are referenced, never copied; relative matrix/manifest arguments use the caller cwd."])


def _build_ranking_plan(args):
    """Compact ranking protocol; no matrix, torch, or GPU is opened here."""
    out = Path(args.output).expanduser().absolute()
    if out.resolve().is_relative_to(APP_ROOT):
        raise ValueError("--output must be outside applications/pagerank to keep source snapshots stable")
    sources, commands = _sources(args), []
    stages = ["cpu", "gpu-smoke", "pr", "ppr"] if args.stage == "all" else [args.stage]
    python = sys.executable
    cli = [python, "-m", "applications.pagerank"]
    policies = () if args.skip_adaptive else (args.policy,) if args.policy else ("adaptive_cost", "adaptive_rank_cost")
    boundary = None if args.rank_ablation else (args.fp32_switch_after or int(args.switches.split(",")[-1].split(":", 1)[0]))
    baselines = dict(spmv=DEFAULT_SPMV if args.spmv_alg == "all" else args.spmv_alg.split(",")[0],
                     spmm=DEFAULT_SPMM if args.spmm_alg == "all" else args.spmm_alg.split(",")[0])

    def add(stage, kind, name, argv, dest=None, junit=None, gpu=False):
        cid = f"{len(commands):03d}_{name}"
        commands.append(dict(id=cid, stage=stage, kind=kind, argv=argv, cwd=str(REPO_ROOT),
                             output=None if dest is None else str(dest),
                             junit=None if junit is None else str(junit), requires_gpu=gpu,
                             log=f"logs/{cid}.log", record=f"commands/{cid}.json", status="PLANNED"))

    def run(stage, name, command, flags, dest, *, gpu=False):
        add(stage, command, name, cli + [command, *flags, "--output", str(dest)], dest, gpu=gpu)

    def tests(stage, folder):
        junit = out / "junit" / f"{folder}.xml"
        argv = [python, "-m", "pytest", "-c", "applications/pagerank/pytest.ini",
                f"applications/pagerank/tests/{folder}", "-q", f"--junitxml={junit}"]
        if folder == "gpu":
            argv += ["--require-flagtree"]
            if args.gpu_platform == "dcu" and (os.environ.get("PAGERANK_FLAGSPARSE_INIT")
                                               or importlib.util.find_spec("flagsparse") is not None):
                # Do not let pytest.ini prepend the bundled src over an explicitly selected library.
                argv += ["-o", "pythonpath=../.."]
            if args.rank_ablation and not {"combined", "fused", "stream", "stream_late"}.intersection(args.rank_updates.split(",")):
                argv += ["--ignore=applications/pagerank/tests/gpu/test_fused_update.py"]
            if args.expected_triton_version:
                argv += ["--expected-triton-version", args.expected_triton_version]
        add(stage, "gpu_pytest" if folder == "gpu" else "pytest", f"pytest_{folder}", argv,
            junit=junit, gpu=folder == "gpu")

    common = ["--goal", "ranking", "--rank-runtime", args.rank_runtime, "--rank-k", str(args.rank_k),
              "--rank-min-recall", str(args.rank_min_recall), "--rank-min-ndcg", str(args.rank_min_ndcg),
              "--rank-stable-checks", str(args.rank_stable_checks),
              "--max-iter", str(args.max_iter), "--check-every", str(args.check_every),
              "--repeat", str(args.repeat), "--warmup", str(args.warmup), "--seed", str(args.seed),
              "--alpha", str(args.alpha), "--epsilon", str(args.epsilon), "--scale", args.scale,
              "--artifact-root", str(out / "shared")]
    for flag, enabled in (("--profile-phases", args.profile_phases), ("--rank-include-seed", args.rank_include_seed),
                          ("--save-scores", args.save_scores), ("--save-reference-scores", args.save_reference_scores)):
        if enabled:
            common.append(flag)

    def adaptive(policy, *, cpu=False):
        flags = ["--policy", policy, "--adaptive-probe-strategy", "cached",
                 "--adaptive-candidates", "fp32,fp64" if cpu else args.adaptive_candidates,
                 "--adaptive-theta", str(args.adaptive_theta),
                 "--adaptive-probe-repeats", str(args.adaptive_probe_repeats),
                 "--adaptive-probe-interval", str(args.adaptive_probe_interval or 2 * args.check_every),
                 "--adaptive-timing-refresh-interval", str(args.adaptive_timing_refresh_interval),
                 "--adaptive-min-gain", str(args.adaptive_min_gain)]
        if args.adaptive_horizon is not None:
            flags += ["--adaptive-horizon", str(args.adaptive_horizon)]
        return flags

    def groups(stage, name, flags, root, *, cpu=False):
        if args.rank_ablation:
            updates = args.rank_updates.split(",")
            if cpu:
                updates = [u for u in updates if u in ("original", "skip")]
            opts = ["--rank-ablation", "--rank-updates", ",".join(updates),
                    "--precisions", "fp32,fp64" if cpu else "fp32,fp64,fp16_fp16,fp16_fp32"]
            if args.switch_pilot:
                opts = ["--rank-ablation", "--switch-pilot", args.switch_pilot]
            if args.scaled_study:
                opts += ["--scaled-study"]
            if args.fixed_rounds is not None:
                opts += ["--fixed-rounds", args.fixed_rounds]
            run(stage, f"{name}_ablation", "run", [*flags, *opts], root / "ablation", gpu=not cpu)
            return
        variants = [("fp64", ["--precisions", "fp64"]), ("fp32", ["--precisions", "fp32"])]
        if not cpu:
            variants += [("fp16_fp32", ["--precisions", "fp16_fp32"])]
        # CPU exercises the schedule boundary early on a small graph; it is not a GPU performance control.
        switch_after = args.fp32_switch_after or args.check_every if cpu else boundary
        variants += [("fp32_switch", ["--start-precision", "fp32", "--switches", f"{switch_after}:fp64"])]
        if not cpu:
            variants += [("mixed_switch", ["--start-precision", "fp16_fp32", "--switches", args.switches])]
        variants += [(policy, adaptive(policy, cpu=cpu)) for policy in policies]
        for label, options in variants:
            run(stage, f"{name}_{label}", "run", [*flags, *options], root / label, gpu=not cpu)

    def summaries(stage, source, mode, alg, root, *, cpu=False):
        if args.rank_ablation:
            run(stage, f"summary_{stage}_{source}_{mode}_ablation", "summarize", ["--input", str(root)],
                out / "summaries" / stage / source / mode, gpu=not cpu)
            return
        controls = [("fp32", "fixed", None), ("fp64", "fixed", None)]
        if "adaptive_cost" in policies:
            controls.append(("fp64", "adaptive_cost", "cached"))
        for precision, policy, strategy in controls:
            label = f"{mode}_vs_{policy}_{precision}"
            flags = ["--input", str(root), "--baseline-mode", mode, "--baseline-alg", alg,
                     "--baseline-precision", precision, "--baseline-policy", policy]
            if strategy:
                flags += ["--baseline-probe-strategy", strategy]
            if args.plots:
                flags.append("--plots")
            run(stage, f"summary_{stage}_{source}_{label}", "summarize", flags,
                out / "summaries" / stage / source / label, gpu=not cpu)

    if any(stage != "cpu" for stage in stages):
        add("gpu-environment", "environment_probe", "gpu_environment", _gpu_probe(args, out))
    if "cpu" in stages:
        for folder in ("cpu", "solver_cpu"):
            tests("cpu", folder)
        for task, mode in (("pr", "spmv"), ("ppr", "spmm")):
            root = out / "experiments" / "cpu" / task / mode
            flags = ["--synthetic", "ranktoy", "--backend", "torch", "--device", "cpu", "--alg", "auto",
                     "--task", task, "--operator", mode, "--online-check", "cpu",
                     "--batch-sizes", args.batch_sizes, "--personalization", args.personalization if task == "ppr" else "uniform", *common]
            groups("cpu", f"cpu_{task}_{mode}", flags, root, cpu=True)
            summaries("cpu", "ranktoy", mode, "auto", root, cpu=True)
    if "gpu-smoke" in stages:
        for mode in ("spmv", "spmm"):
            add("gpu-smoke", "algorithms", f"algorithms_{mode}",
                cli + ["algorithms", "--operator", mode, "--backend", "flagsparse", "--device", args.device], gpu=True)
        tests("gpu-smoke", "gpu")
        for task, mode, alg in (("pr", "spmv", args.spmv_alg), ("ppr", "spmm", args.spmm_alg)):
            root = out / "experiments" / "gpu-smoke" / "ranktoy" / mode
            flags = ["--synthetic", "ranktoy", "--backend", "flagsparse", "--device", args.device,
                     "--task", task, "--operator", mode, "--alg", alg,
                     "--online-check", "device", "--checker-alg", DEFAULT_SPMV if task == "pr" else DEFAULT_SPMM,
                     "--batch-sizes", args.batch_sizes, "--personalization", args.personalization if task == "ppr" else "uniform", *common]
            if args.rank_ablation:
                groups("gpu-smoke", f"rank_smoke_{mode}", flags, root)
                summaries("gpu-smoke", "ranktoy", mode, alg, root)
                continue
            run("gpu-smoke", f"rank_smoke_{mode}_fixed", "run", flags + ["--precisions", "fp32,fp64"], root / "fixed", gpu=True)
            if "adaptive_rank_cost" in policies:
                run("gpu-smoke", f"rank_smoke_{mode}_adaptive", "run", flags + adaptive("adaptive_rank_cost"), root / "adaptive", gpu=True)
    for stage in ("pr", "ppr"):
        if stage not in stages:
            continue
        mode, alg = ("spmv", args.spmv_alg) if stage == "pr" else ("spmm", args.spmm_alg)
        for source in sources:
            root = out / "experiments" / stage / source["id"]
            if not args.rank_ablation:  # run already records the graph audit
                run(stage, f"{stage}_{source['id']}_audit", "audit", source["selection"], root / "audit")
            flags = [*source["selection"], "--task", stage, "--operator", mode, "--backend", "flagsparse",
                     "--device", args.device, "--alg", alg, "--batch-sizes", args.batch_sizes,
                     "--personalization", args.personalization if stage == "ppr" else "uniform",
                     "--online-check", "device", "--checker-alg", DEFAULT_SPMV if stage == "pr" else DEFAULT_SPMM, *common]
            groups(stage, f"{stage}_{source['id']}_{mode}", flags, root / mode)
            summaries(stage, source["id"], mode, baselines[mode], root / mode)
    return dict(schema_version=1, suite="ranking", rank_runtime=args.rank_runtime, profile_phases=args.profile_phases, stage=args.stage, dry_run=args.dry_run, output=str(out),
                gpu_platform=args.gpu_platform, rank_ablation=args.rank_ablation, rank_updates=args.rank_updates,
                fixed_rounds=args.fixed_rounds, scaled_study=args.scaled_study,
                switch_pilot=args.switch_pilot,
                scales=[256] if args.switch_pilot else [1, float(args.scale)] if args.rank_ablation else [1],
                sources=sources, baselines=baselines, adaptive_policies=list(policies),
                adaptive_variants=["cached"] if policies else [], quality_levels=[], quality_sweep=False,
                numerical_diagnostic_epsilon=args.epsilon, fp32_switch_after=boundary,
                ranking_protocol=dict(k=args.rank_k, min_recall=args.rank_min_recall, min_ndcg=args.rank_min_ndcg,
                                      stable_checks=args.rank_stable_checks, exclude_seeds=not args.rank_include_seed),
                save_reference_scores=args.save_reference_scores, commands=commands,
                notes=["Ranking comparisons use one application protocol; epsilon is retained only as a numerical diagnostic.",
                       ("Fixed FP32, mixed and FP16 output only, all at scale 256." if args.switch_pilot == "fixed" else
                        "Switch pilot: fixed FP32, mixed, FP16 output and two schedules at scale 256."
                        if args.switch_pilot else "Fixed ablation: one reference per graph/batch, FP64 at scale 1, CPU without fusion, skip aliases collapsed when sinks exist."
                        if args.rank_ablation else "Ranking stages use seven GPU strategy groups and only SpMM for PPR; explicit algorithms/batches may expand individual groups."),
                       "CPU ranktoy uses FP32/FP64 controls only and is CPU_DIAGNOSTIC, never GPU performance evidence.",
                       "Ranking quality is checked per query; failed, non-applicable or incomplete results receive no speedup.",
                       ("Local ranking stability only, no online FP64 checker. Checks and output transfer stay in query timing."
                        if args.rank_runtime == "topk" else
                        "Online ranking checks, confirmation, precision probes, switches and output transfer stay in application timing."),
                       "Offline FP64 reference generation and final quality evaluation are reported separately, never a free online oracle.",
                       "Candidate filters, protocol and reference identities are required for ranking comparisons.",
                       "Collection never creates bundle.zip and never copies source matrices.",
                       "Full score/reference arrays are exported only when explicitly requested.",
                       "All subprocesses use this environment's sys.executable; GPU work requires a successful FlagTree preflight."])


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def environment_inventory():
    packages = {}
    for name in ("numpy", "scipy", "pytest", "torch", "triton", "flagtree", "flagsparse", "matplotlib", "setuptools"):
        entry = {}
        try:
            entry["version"] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            entry["version"] = None
        try:
            spec = importlib.util.find_spec(name)
            entry["origin"] = None if spec is None else spec.origin
        except (ImportError, ValueError, AttributeError) as exc:
            entry["origin"] = None
            entry["discovery_error"] = f"{type(exc).__name__}: {exc}"
        packages[name] = entry
    # platform.platform()/machine() can spawn `ver` on Windows; dry-run must not spawn.
    os_version = str(sys.getwindowsversion()) if sys.platform == "win32" else str(os.uname()) if hasattr(os, "uname") else "unknown"
    return dict(python=sys.version, executable=sys.executable, platform=sys.platform, os_version=os_version,
                python_bitness=64 if sys.maxsize > 2**32 else 32, packages=packages,
                gpu_runtime_probed=False, note="No environment-variable values or credentials are collected.")


def _junit_counts(path):
    cases = ET.parse(path).getroot().findall(".//testcase")
    return dict(total=len(cases), passed=sum(not any(c.find(t) is not None for t in ("skipped", "failure", "error")) for c in cases),
                skipped=sum(c.find("skipped") is not None for c in cases),
                failures=sum(c.find("failure") is not None for c in cases), errors=sum(c.find("error") is not None for c in cases))


def execute_command(command, out):
    result = dict(command, status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat())
    _write_json(out / command["record"], result)
    log = out / command["log"]
    log.parent.mkdir(parents=True, exist_ok=True)
    if command["junit"]:
        Path(command["junit"]).parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with log.open("wb") as handle:
        try:
            proc = subprocess.run(command["argv"], cwd=command["cwd"], stdout=handle,
                                  stderr=subprocess.STDOUT, check=False, shell=False)
            result.update(exit_code=proc.returncode, effective_exit_code=proc.returncode,
                          status="PASS" if proc.returncode == 0 else "FAILED")
        except KeyboardInterrupt:
            result.update(exit_code=None, effective_exit_code=130, status="INTERRUPTED")
            handle.write(b"\nCollector interrupted by user.\n")
        except OSError as exc:
            result.update(exit_code=None, effective_exit_code=2, status="LAUNCH_ERROR", error=str(exc))
            handle.write(traceback.format_exc().encode("utf-8", errors="replace"))
    result["wall_seconds"] = time.perf_counter() - start
    result["ended_utc"] = datetime.now(timezone.utc).isoformat()
    if command["junit"]:
        try:
            result["junit_counts"] = _junit_counts(command["junit"])
        except (OSError, ET.ParseError) as exc:
            result["junit_error"] = str(exc)
        if command["kind"] == "gpu_pytest" and (not result.get("junit_counts", {}).get("passed", 0)):
            result["gpu_evidence"] = "NOT_VERIFIED"
            if result["effective_exit_code"] == 0:
                result.update(effective_exit_code=2, status="GPU_NOT_VERIFIED")
        elif command["kind"] == "gpu_pytest":
            result["gpu_evidence"] = "TESTS_EXECUTED; inspect failures/skips and per-route coverage"
    _write_json(out / command["record"], result)
    return result


def _is_link(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _bundle_files(root):
    """Do not traverse symlinks, Windows junctions/reparse points, or the archive."""
    for current, dirs, files in os.walk(root, followlinks=False):
        parent = Path(current)
        dirs[:] = sorted(d for d in dirs if not _is_link(parent / d))
        for name in sorted(files):
            path = parent / name
            if path == root / "bundle.zip" or _is_link(path) or not path.is_file():
                continue
            yield path


def collect(args):
    plan = build_plan(args)
    out = Path(plan["output"])
    if out.is_symlink() or (out.exists() and (_is_link(out) or not out.is_dir() or any(out.iterdir()))):
        raise ValueError("--output must be a new or empty ordinary directory; existing content is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "commands.json", plan)
    _write_json(out / "environment.json", environment_inventory())
    results = []
    interrupted = False
    gpu_blocker = None
    for command in plan["commands"]:
        blocked = gpu_blocker is not None and command.get("requires_gpu", False)
        if args.dry_run or interrupted or blocked:
            result = dict(command, status="PLANNED" if args.dry_run else "NOT_RUN", exit_code=None, effective_exit_code=None)
            if blocked:
                result.update(blocked_by=gpu_blocker, reason="GPU environment preflight failed; dependent command was not executed")
            elif interrupted:
                result["reason"] = "Collection interrupted by user"
            log = out / command["log"]
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(result.get("reason", "Dry-run: command planned, not executed") + "\n", encoding="utf-8")
            _write_json(out / command["record"], result)
        else:
            print(f"[{command['id']}] running", flush=True)
            result = execute_command(command, out)
            print(f"[{command['id']}] {result['status']} (exit={result['exit_code']})", flush=True)
            interrupted = result["status"] == "INTERRUPTED"
            if command["kind"] == "environment_probe" and result["effective_exit_code"] != 0:
                gpu_blocker = command["id"]
        results.append(result)
    failures = [r["id"] for r in results if r.get("effective_exit_code") not in (None, 0)]
    inventory = [{"path": path.relative_to(out).as_posix(), "bytes": path.stat().st_size}
                 for path in _bundle_files(out)]
    manifest = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(), stage=args.stage,
                    gpu_platform=plan.get("gpu_platform", "auto"),
                    rank_ablation=plan.get("rank_ablation",False), rank_updates=plan.get("rank_updates"), scales=plan.get("scales"),
                    fixed_rounds=plan.get("fixed_rounds"), scaled_study=plan.get("scaled_study", False),
                    switch_pilot=plan.get("switch_pilot"),
                    suite=plan.get("suite", "numerical"), ranking_protocol=plan.get("ranking_protocol"),
                    dry_run=args.dry_run, status="PLANNED" if args.dry_run else "FAILED" if failures else "PASS",
                    failed_commands=failures, command_count=len(results), commands=results, sources=plan["sources"],
                    quality_levels=plan.get("quality_levels", []), quality_sweep=plan.get("quality_sweep", False),
                    adaptive_variants=plan.get("adaptive_variants", []), fp32_switch_after=plan.get("fp32_switch_after"),
                    save_reference_scores=plan.get("save_reference_scores", False),
                    archive=None, artifacts=inventory,
                    notes=plan["notes"] + ["Artifact inventory excludes this manifest and bundle.zip.",
                                          "PASS describes collection commands; individual solver quality statuses remain in runner files."])
    _write_json(out / "bundle_manifest.json", manifest)
    print(f"{manifest['status']}: {out / 'bundle_manifest.json'}", flush=True)
    return 130 if interrupted else 2 if failures else 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return collect(args)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
