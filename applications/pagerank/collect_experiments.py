"""Run existing PageRank CLIs and retain a portable, inspectable result bundle.

This module uses only the standard library. It never imports a GPU runtime,
changes the solver, installs dependencies, or copies the input matrices.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
import zipfile


REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = Path(__file__).resolve().parent
PRECISIONS = ("fp64", "fp32", "fp16_fp16", "fp16_fp32", "bf16_bf16", "bf16_fp32")
LOW_PRECISIONS = PRECISIONS[2:]
DEFAULT_SPMV = "legacy_segbin"
DEFAULT_SPMM = "csr_row_panel"
ADAPTIVE_POLICIES = ("adaptive_error", "adaptive_cost")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["cpu", "gpu-smoke", "pr", "ppr", "all"], default="cpu")
    p.add_argument("--output", required=True, help="new/empty bundle directory, outside applications/pagerank")
    sources = p.add_mutually_exclusive_group()
    sources.add_argument("--matrix", action="append", help="MatrixMarket adjacency; repeat for several graphs")
    sources.add_argument("--manifest", help="default: applications/pagerank/configs/graphs_local.json")
    p.add_argument("--weighted", action="store_true", help="preserve matrix weights; default deduplicates edges")
    p.add_argument("--orientation", choices=["row_to_col", "col_to_row"], default=None)
    p.add_argument("--spmv-alg", default=DEFAULT_SPMV)
    p.add_argument("--spmm-alg", default=DEFAULT_SPMM)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--expected-triton-version", help="GPU stages require current-environment FlagTree; optionally pin its actual Triton series, e.g. 3.6")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--batch-sizes", default="1,8,32")
    p.add_argument("--personalization", choices=["seed", "random"], default="seed", help="PPR queries; ordinary PR remains uniform")
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--check-every", type=int, default=5)
    p.add_argument("--scale", default="1024", help="scaled variants: finite positive value or n")
    p.add_argument("--start-precision", choices=LOW_PRECISIONS, default="fp16_fp32")
    p.add_argument("--switches", default="10:fp32,40:fp64", help="completed iterations; every boundary must be a multiple of K")
    adaptive = p.add_mutually_exclusive_group()
    adaptive.add_argument("--policy", choices=ADAPTIVE_POLICIES, help="restrict adaptive groups to one policy; default includes both")
    adaptive.add_argument("--skip-adaptive", action="store_true", help="diagnose the existing fixed/switch groups only")
    p.add_argument("--adaptive-candidates", default="fp16_fp32,bf16_fp32,fp32,fp64", help="unique precision names including fp64; CPU groups always use fp32,fp64")
    p.add_argument("--adaptive-theta", type=float, default=0.05)
    p.add_argument("--adaptive-probe-repeats", type=int, default=2)
    p.add_argument("--adaptive-horizon", type=int)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha", type=float, default=0.85)
    p.add_argument("--epsilon", type=float, default=1e-6)
    p.add_argument("--save-scores", action="store_true")
    p.add_argument("--plots", action="store_true", help="requires matplotlib; forwarded to summarize")
    p.add_argument("--dry-run", action="store_true", help="write command plan and environment without executing commands")
    p.add_argument("--no-archive", action="store_true")
    return p


def _algorithms(value):
    tokens = ["auto" if s.strip() == "default" else s.strip() for s in value.split(",")]
    if not tokens or any(not t for t in tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("algorithm selection must contain unique, nonempty names")
    if "all" in tokens and len(tokens) != 1:
        raise ValueError("all cannot be combined with other algorithms")
    return ",".join(tokens)


def _validate(args):
    for name in ("repeat", "max_iter", "check_every"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0 or args.seed < 0:
        raise ValueError("--warmup and --seed must be nonnegative")
    if not math.isfinite(args.alpha) or not 0 <= args.alpha < 1:
        raise ValueError("--alpha must satisfy 0 <= alpha < 1")
    if not math.isfinite(args.epsilon) or args.epsilon <= 0:
        raise ValueError("--epsilon must be finite and positive")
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
    if args.scale != "n":
        scale = float(args.scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("--scale must be n or a finite positive number")
    if (args.weighted or args.orientation is not None) and not args.matrix:
        raise ValueError("--weighted/--orientation require --matrix; manifest fields define their own semantics")
    if args.stage in {"pr", "ppr", "all"}:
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


def build_plan(args):
    """Build only argv lists. No backend is imported and no matrix is opened."""
    _validate(args)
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

    def summary(stage, source, root, mode, algorithm, label, *, policy="fixed", precisions=("fp32", "fp64")):
        for precision in precisions:
            dest = out / "summaries" / stage / source / f"{label}_{precision}"
            flags = ["--input", str(root), "--baseline-mode", mode,
                     "--baseline-alg", algorithm, "--baseline-precision", precision, "--baseline-policy", policy]
            run_cli(stage, f"summary_{stage}_{source}_{label}_{precision}", "summarize",
                    flags + (["--plots"] if args.plots else []), dest)

    policies = () if args.skip_adaptive else (args.policy,) if args.policy else ADAPTIVE_POLICIES

    def adaptive_options(policy, *, cpu=False):
        options = ["--policy", policy, "--adaptive-candidates", "fp32,fp64" if cpu else args.adaptive_candidates,
                   "--adaptive-theta", str(args.adaptive_theta), "--adaptive-probe-repeats", str(args.adaptive_probe_repeats)]
        if args.adaptive_horizon is not None:
            options += ["--adaptive-horizon", str(args.adaptive_horizon)]
        return options

    common = ["--max-iter", str(args.max_iter), "--check-every", str(args.check_every),
              "--repeat", str(args.repeat), "--warmup", str(args.warmup), "--seed", str(args.seed),
              "--alpha", str(args.alpha), "--epsilon", str(args.epsilon)]
    if args.save_scores:
        common += ["--save-scores"]
    if any(stage != "cpu" for stage in stages):
        add("gpu-environment", "environment_probe", "gpu_environment",
            [python, "tools/ci/check_gpu_environment.py", "--require-gpu", "--require-triton", "--require-flagtree",
             "--expected-python-prefix", sys.prefix,
             "--metadata", str(out / "gpu_environment.json")] +
            (["--expected-triton-version", args.expected_triton_version] if args.expected_triton_version else []))
    if "cpu" in stages:
        for folder in ("cpu", "solver_cpu"):
            pytest("cpu", folder)
        root = out / "experiments" / "cpu"
        for name in ("audit", "reference"):
            run_cli("cpu", f"cpu_{name}", name, ["--synthetic", "tiny4"], root / name)
        for task, mode in (("pr", "spmv"), ("ppr", "spmm"), ("ppr", "columnwise_spmv")):
            flags = ["--synthetic", "tiny4", "--backend", "torch", "--device", "cpu", "--alg", "auto",
                     "--task", task, "--operator", mode, "--online-check", "cpu",
                     "--batch-sizes", "1,8", "--personalization", args.personalization if task == "ppr" else "uniform", *common]
            run_cli("cpu", f"cpu_{mode}", "run", flags + ["--precisions", "fp64,fp32"], root / task / mode / "fixed")
            adaptive_root = root / task / mode / "adaptive_unscaled"
            for policy in policies:
                run_cli("cpu", f"cpu_{mode}_{policy}", "run", flags + adaptive_options(policy, cpu=True), adaptive_root / policy)
            if len(policies) == 2:
                summary("cpu", task, adaptive_root, mode, "auto", f"{mode}_adaptive_cost_vs_error",
                        policy="adaptive_error", precisions=("fp64",))
        summary("cpu", "pr", root / "pr", "spmv", "auto", "spmv")
        for mode in ("spmm", "columnwise_spmv"):
            summary("cpu", "ppr", root / "ppr", mode, "auto", mode)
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
            for mode, algorithm in modes:
                flags = [*source["selection"], "--task", stage, "--operator", mode,
                         "--backend", "flagsparse", "--device", args.device, "--alg", algorithm,
                         "--batch-sizes", args.batch_sizes, "--personalization", args.personalization if stage == "ppr" else "uniform",
                         "--online-check", "device", "--checker-alg", checker, *common]
                variants = [
                    ("fixed", ["--precisions", ",".join(PRECISIONS)]),
                    ("scaled_fixed", ["--precisions", ",".join(LOW_PRECISIONS), "--scale", args.scale]),
                    ("switch", ["--start-precision", args.start_precision, "--switches", args.switches]),
                    ("scaled_switch", ["--start-precision", args.start_precision, "--switches", args.switches,
                                       "--scale", args.scale]),
                ]
                for variant, options in variants:
                    run_cli(stage, f"{stage}_{source['id']}_{mode}_{variant}", "run", flags + options, root / mode / variant)
                for scaling, scale_flags in (("unscaled", []), ("scaled", ["--scale", args.scale])):
                    adaptive_root = root / mode / f"adaptive_{scaling}"
                    for policy in policies:
                        run_cli(stage, f"{stage}_{source['id']}_{mode}_{scaling}_{policy}", "run",
                                flags + adaptive_options(policy) + scale_flags, adaptive_root / policy)
                    if len(policies) == 2:
                        summary(stage, source["id"], adaptive_root, mode,
                                baselines["spmm" if mode == "spmm" else "spmv"], f"{mode}_{scaling}_adaptive_cost_vs_error",
                                policy="adaptive_error", precisions=("fp64",))
            if stage == "pr":
                summary(stage, source["id"], root, "spmv", baselines["spmv"], "spmv")
            else:
                summary(stage, source["id"], root, "spmm", baselines["spmm"], "spmm")
                summary(stage, source["id"], root, "columnwise_spmv", baselines["spmv"], "columnwise_spmv")
    return dict(schema_version=1, stage=args.stage, dry_run=args.dry_run, output=str(out),
                sources=sources, baselines=baselines, adaptive_policies=list(policies), commands=commands,
                notes=["CPU stage always uses tiny4 and never evaluates the large graph manifest.",
                       "GPU smoke is product correctness/contract evidence, not steady-state performance.",
                       "Fixed-switch boundaries are aligned with K; all variants share query seed and checker.",
                       "Adaptive policy probing/profile cost stays inside solve time. All runner files, including decisions, are retained.",
                       "Adaptive runs report initial precision fp64; policy/decisions/precision_steps describe actual mixed-precision execution.",
                       "CPU adaptive candidates are fp32,fp64 only, with no GPU capability or performance claim.",
                       "Adaptive cost/error comparisons use the same operator and scale subtree to avoid ambiguous baselines.",
                       "A list uses its first algorithm as explicit summary baseline; all uses the default named baseline.",
                       f"PPR personalization={args.personalization}; SpMM and columnwise SpMV share queries and stop the entire batch together.",
                       f"CLI algorithms/smoke/run use {args.device}; environment probe and GPU pytest use the runtime default device. Match visible devices when selecting a nondefault device.",
                       "Package discovery is environment inventory, not proof that a GPU runtime works.",
                       "Source matrices are referenced, never copied; relative matrix/manifest arguments use the caller cwd."])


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


def archive_bundle(out):
    dest = out / "bundle.zip"
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for path in _bundle_files(out):
            archive.write(path, path.relative_to(out).as_posix())
    return dest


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
                    dry_run=args.dry_run, status="PLANNED" if args.dry_run else "FAILED" if failures else "PASS",
                    failed_commands=failures, command_count=len(results), commands=results, sources=plan["sources"],
                    archive=None if args.no_archive else "bundle.zip", artifacts=inventory,
                    notes=plan["notes"] + ["Artifact inventory excludes this manifest and bundle.zip.",
                                          "PASS describes collection commands; individual solver quality statuses remain in runner files."])
    _write_json(out / "bundle_manifest.json", manifest)
    if not args.no_archive:
        try:
            archive_bundle(out)
        except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
            manifest.update(status="FAILED", archive_error=f"{type(exc).__name__}: {exc}")
            _write_json(out / "bundle_manifest.json", manifest)
            print(f"Archive failed: {exc}", file=sys.stderr)
            return 2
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
