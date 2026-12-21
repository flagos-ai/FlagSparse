"""DCU: all registered HIP CSR algorithms vs native hipSPARSE FP64."""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

from . import benchmark
from .backends import FlagSparseBackend, UnsupportedError
from .backends.hipsparse_backend import HipSparseBackend, HELPER
from .collect_dcu import select_package
from .collect_spmv_study import CONTROLS, CANDIDATES, resolve_files, screen
from .config import REPO_ROOT
from .graph_loader import load_graph
from .hip_study import cases, compact, discover, save_tables, strategies
from .ranking_runner import run_ranking_case
from .results import append_jsonl, identity, write_json
from .source_snapshot import build_code_snapshot

EXTRA_GRAPHS = ("NACA0015", "wave")


def default_paths(data):
    local = REPO_ROOT / "tests/data"
    extras = [local / (name + ".mtx") for name in EXTRA_GRAPHS]
    return (resolve_files(CONTROLS, local, data) + extras + resolve_files(CANDIDATES, local, data))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def configuration(path, operator, repeat):
    pr = operator == "spmv"
    args = benchmark.parser().parse_args([
        "run", "--goal", "ranking", "--rank-ablation", "--rank-updates", "original",
        "--rank-runtime", "topk", "--online-check", "cpu", "--backend", "flagsparse", "--alg", "all",
        "--matrix", str(path), "--task", "pr" if pr else "ppr", "--operator", operator,
        "--batch-sizes", "32", "--personalization", "uniform" if pr else "seed",
        "--scale", "256", "--max-iter", "500", "--seed", "42", "--repeat", str(repeat),
        "--output", "."])
    return benchmark.configuration(args)


def snapshot(package):
    source, _ = build_code_snapshot(REPO_ROOT, operator_root=package)
    return dict(benchmark.snapshot_identity(source),
                vendor_helper=hashlib.sha256(HELPER.read_bytes()).hexdigest() if HELPER.exists() else None)


def preflight(plan, root):
    from tools.ci.flagtree_environment import flagtree_identity_errors
    backend = FlagSparseBackend()
    env = benchmark._environment(backend)
    write_json(root / "environment.json", env)
    errors = flagtree_identity_errors(env["compiler_identity"], expected_triton_version="3.6")
    if errors or (env.get("accelerator"), env["platform"], env.get("compiler_backend")) != ("dcu", "rocm", "hcu"):
        raise RuntimeError(f"requires DCU/HIP and FlagTree HCU 3.6: {errors}")
    registry = {op: discover(backend, op) for op in plan["operators"]}
    write_json(root / "registry.json", registry)
    for op, info in registry.items():
        print(op, len(info["algorithms"]), *info["algorithms"], flush=True)


def run_case(graph, queries, reference, cfg, arm, record, backend):
    record = dict(record, query_hash=queries.input_hash, alpha=cfg["alpha"])
    if not record["fixed_rounds"] and arm[1]["kind"] == "fixed":
        record["product_calls_per_sample"] = 20
    case_cfg = dict(cfg, policy=arm[1], max_iter=record["fixed_rounds"] or cfg["max_iter"])
    # Only keep compact per-repeat evidence. The existing runner's verbose audit
    # files are scratch files, never full score arrays or a source archive.
    with TemporaryDirectory(prefix="pr_case_") as tmp:
        folder = Path(tmp)
        rows = run_ranking_case(graph, queries, case_cfg, arm[0], record["algorithm"],
                                reference, record, folder, False, backend_override=backend)
        route = read(folder / "backend.jsonl")
        return compact(rows, route, arm, record, cfg["repeat"])


def jobs(plan, op, graph, vendor, registry):
    arms = strategies(plan["switch_after"], plan["rounds"])
    items = list(cases(registry[op], arms, plan["rounds"], vendor))
    random.Random(42).shuffle(items)
    for alg, name, arm, budget, missing in items:
        record = dict(graph=Path(graph["path"]).stem, graph_hash=graph["graph_hash"], operator=op,
                      algorithm=alg, arm=name, pilot_arm=name, fixed_rounds=budget,
                      backend="hipsparse" if vendor else "flagsparse", batch_size=1 if op == "spmv" else 32,
                      scale=256., policy=arm[1], policy_kind=arm[1]["kind"], precision=arm[0],
                      code_identity=identity(plan["source"]))
        record["case_id"] = identity(record)[:20]
        yield record, arm, missing


def worker(root, plan, op, index, provider):
    vendor = provider == "hipsparse"
    spec = plan["graphs"][index]
    registry = read(root / "registry.json")
    cfg = configuration(spec["path"], op, plan["repeat"])
    env = read(root / "environment.json")
    backend = HipSparseBackend() if vendor else FlagSparseBackend()
    actual = backend.environment()
    for key in ("device", "platform", "device_name", "hip_version", "torch_version"):
        if actual[key] != env[key]:
            raise RuntimeError(f"device mismatch: {key}")
    if not vendor and (actual.get("compiler_backend") != "hcu" or
                       actual["flagsparse_import_path"] != env["flagsparse_import_path"]):
        raise RuntimeError("compiler or selected package changed after preflight")
    graph = load_graph(cfg["graph"])
    if graph.graph_hash != spec["graph_hash"]:
        raise RuntimeError("matrix changed after screening")
    queries = benchmark.queries_for(graph, cfg, 1 if op == "spmv" else 32)
    reference, _ = benchmark._reference(graph, queries, cfg)
    cursor = root / "active.json"
    start = read(cursor)["next"]
    for position, (record, arm, missing) in enumerate(jobs(plan, op, spec, vendor, registry)):
        if missing or position < start:
            continue
        write_json(cursor, {"next": position + 1, "case_id": record["case_id"]})
        try:
            # Each vendor plan owns descriptors for exactly one case's buffers.
            resource = closing(HipSparseBackend()) if vendor else nullcontext(backend)
            with resource as product_backend:
                result = run_case(graph, queries, reference, cfg, arm, record, product_backend)
        except Exception as exc:
            result = dict(status="UNSUPPORTED" if isinstance(exc, (UnsupportedError, NotImplementedError)) else "ERROR",
                          reason=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc(limit=5)[-2000:])
        append_jsonl(root / "cases.jsonl", dict(record, **result))
        print(index, op, record["algorithm"], record["arm"], record["fixed_rounds"] or "online",
              result["status"], result.get("reason", "")[:200], flush=True)
        gc.collect()


def launch(root, *args):
    return subprocess.run([sys.executable, "-m", "applications.pagerank.collect_hip_study",
                           "--output", str(root), "--worker", *args], cwd=REPO_ROOT).returncode


def collect(root, plan):
    if launch(root, "probe"):
        print("DCU preflight failed. See the error above.", file=sys.stderr)
        return 1
    registry = read(root / "registry.json")
    if plan["probe_only"]:
        return 0
    failures = []
    expected = {}
    for index, graph in enumerate(plan["graphs"]):
        for op in plan["operators"]:
            for provider in ("hipsparse", "flagsparse"):
                for record, _, missing in jobs(plan, op, graph, provider == "hipsparse", registry):
                    expected[record["case_id"]] = record
                    if missing:
                        append_jsonl(root / "cases.jsonl", dict(record, status="UNSUPPORTED",
                                     reason="not registered on HIP: " + ",".join(missing)))
                # A native compiler or vendor crash should not mask later algorithms.
                cursor = root / "active.json"
                write_json(cursor, {"next": 0})
                while True:
                    start = read(cursor)["next"]
                    rc = launch(root, op, str(index), provider)
                    if not rc:
                        break
                    stopped = read(cursor)
                    failures.append(dict(graph=graph["path"], operator=op, provider=provider,
                                         returncode=rc, cursor=stopped))
                    if rc in (-2, 130):
                        raise KeyboardInterrupt
                    if stopped["next"] <= start or provider == "hipsparse":
                        break
    (root / "active.json").unlink(missing_ok=True)
    path = root / "cases.jsonl"
    results = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["case_id"]
                if key in results or key not in expected:
                    raise ValueError(f"unexpected or duplicate case {key}")
                results[key] = row
    for key in expected.keys() - results.keys():
        results[key] = dict(expected[key], status="MISSING", reason="worker did not complete case")
        append_jsonl(path, results[key])
    stable = snapshot(plan["package"]) == plan["source"]
    counts = Counter(r["status"] for r in results.values())
    vendor_ok = all(r["status"] == "PASS" for r in results.values() if r["backend"] == "hipsparse")
    coverage = {}
    for op, info in registry.items():
        coverage[op] = {alg: dict(Counter(r["status"] for r in results.values()
                                         if r["operator"] == op and r["algorithm"] == alg))
                        for alg in info["algorithms"]}
    incomplete = any(not (d.get("PASS") or d.get("RANKING_FAIL")) for group in coverage.values()
                     for d in group.values())
    audit = dict(planned=len(expected), counts=dict(counts), code_stable=stable, worker_failures=failures,
                 vendor_all_pass=vendor_ok, coverage=coverage, rejected_graphs=plan["rejected_graphs"])
    write_json(root / "audit.json", audit)
    print(root, counts, "stable:", stable, "vendor_all_pass:", vendor_ok, flush=True)
    if stable:
        save_tables(root, [results[k] for k in expected])
    if failures or not stable or counts["MISSING"] or counts["ERROR"] or incomplete:
        return 1
    return 0 if vendor_ok and not plan["rejected_graphs"] else 2


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=("pr", "ppr", "all"), default="all")
    p.add_argument("--matrix", type=Path, action="append", help="repeat to replace the default twelve matrices")
    p.add_argument("--data", type=Path, default=REPO_ROOT.parent / "matrix")
    p.add_argument("--flagsparse-src", type=Path)
    p.add_argument("--switch-after", type=int, default=10)
    p.add_argument("--fixed-rounds", type=int, default=45)
    p.add_argument("--repeat", type=int, default=5)
    checks = p.add_mutually_exclusive_group()
    checks.add_argument("--dry-run", action="store_true")
    checks.add_argument("--probe-only", action="store_true", help="enumerate algorithms on the DCU without timing")
    p.add_argument("--worker", nargs="+", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    root = args.output.expanduser().resolve()
    if args.worker:
        plan = read(root / "plan.json")
        if args.worker == ["probe"]:
            return preflight(plan, root)
        op, index, provider = args.worker
        return worker(root, plan, op, int(index), provider)
    if args.repeat < 1:
        p.error("repeat must be positive")
    try:
        strategies(args.switch_after, args.fixed_rounds)
        package = select_package(args.flagsparse_src)
        paths = ([x.expanduser().resolve() for x in args.matrix] if args.matrix else
                 default_paths(args.data.expanduser().resolve()))
        if len({x.stem for x in paths}) != len(paths):
            raise ValueError("use distinct matrix names for unambiguous CSV reports")
        if root.is_relative_to(Path(__file__).resolve().parent) or root.is_relative_to(package):
            raise ValueError("write results outside the measured application and operator sources")
        root.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    os.environ.update(FLAGSPARSE_BACKEND="rocm", AMDGCN_USE_BUFFER_OPS="1", PYTHONUNBUFFERED="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                      PAGERANK_FLAGSPARSE_INIT=str(package / "__init__.py"))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(package.parent), str(REPO_ROOT),
                                                           os.getenv("PYTHONPATH"))))
    selected = screen(paths, root)
    if not selected:
        p.error(f"no eligible matrices, see {root / 'screen.json'}")
    screened = read(root / "screen.json")
    graphs = [r for r in screened if Path(r["path"]) in selected and r["status"] == "eligible"]
    operators = {"pr": ["spmv"], "ppr": ["spmm"], "all": ["spmv", "spmm"]}[args.stage]
    plan = dict(package=str(package), python=sys.executable, source=snapshot(package),
                operators=operators, algorithm_selection="all supported HIP CSR, non-transpose, row layout",
                repeat=args.repeat, rounds=args.fixed_rounds, switch_after=args.switch_after,
                graphs=graphs, rejected_graphs=len(screened) - len(graphs),
                protocols={op: {k: v for k, v in configuration(graphs[0]["path"], op, args.repeat).items()
                                if k not in ("graph", "precisions", "policy")} for op in operators},
                strategies=strategies(args.switch_after, args.fixed_rounds),
                dry_run=args.dry_run, probe_only=args.probe_only)
    write_json(root / "plan.json", plan)
    print(sys.executable, package, root, len(graphs), "graphs", operators, flush=True)
    if args.dry_run:
        print("Plan only. Algorithm enumeration requires DCU preflight.")
        return 0
    return collect(root, plan)


if __name__ == "__main__":
    sys.exit(main())
