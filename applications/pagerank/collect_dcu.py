"""Run the PageRank ranking ablation on HCU with the existing collector."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from . import collect_experiments as collector
from .screen_matrices import DEFAULT_DATA_DIR
from .source_snapshot import flagsparse_package
from .update_variants import UPDATES, PRODUCT_CALLS, DELAYED, ablation_cases, parse_rounds, parse_updates


GRAPHS = {
    "pr": ("amazon0601", "auto", "cage12", "NACA0015", "roadNet-TX", "wave"),
    "ppr": ("amazon0601", "auto", "cage12", "roadNet-TX"),
}
PILOT = ("cage12", "amazon0601")
PRECISIONS = ("fp64", "fp32", "fp16_fp16", "fp16_fp32")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "pilot", "pr", "ppr", "all"), default="all")
    p.add_argument("--output", required=True, type=Path, help="new results directory")
    p.add_argument("--flagsparse-src", type=Path, help="explicit src directory containing flagsparse/")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="graph list produced by screen_matrices")
    source.add_argument("--matrix", action="append", type=Path, metavar="FILE.mtx",
                   help="replace default graph lists for both tasks; repeat for more files, relative to --data-dir or absolute")
    p.add_argument("--spmv-alg", default="csr_rowboundary_stream_reduce,csr_owner_state_stream_atomic")
    p.add_argument("--spmm-alg", default="csr_row_panel,csr_shared_multipanel")
    updates = p.add_mutually_exclusive_group()
    updates.add_argument("--plain", action="store_true", help="only original and skip, without Triton update")
    updates.add_argument("--rank-updates", help="explicit update list including original")
    p.add_argument("--fixed-rounds", help="extra independent query lengths and product benchmark")
    p.add_argument("--scaled-study", action="store_true", help="keep only original FP32/64 at scale 1")
    p.add_argument("--switch-pilot", metavar="A,B|fixed", help="scale 256, five strategies at A,B or just three fixed precisions")
    p.add_argument("--repeat", type=int, help="repetitions per case (default 5, smoke/pilot 1)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--rank-runtime", choices=("controlled", "topk"), default="controlled")
    return p


def stages(args):
    if args.switch_pilot is not None:
        from .switch_pilot import pilot_arms
        if args.stage not in ("pilot", "pr", "ppr") or args.plain or args.scaled_study or args.rank_updates:
            raise ValueError("--switch-pilot requires --stage pilot, pr or ppr without update overrides")
        if args.switch_pilot != "fixed":
            args.fixed_rounds = args.fixed_rounds or "45"
        pilot_arms(args.switch_pilot, 5, 500, args.fixed_rounds)
    parse_rounds(args.fixed_rounds)
    updates = parse_updates(args.rank_updates if args.rank_updates is not None else
                            ("original,skip" if args.plain else ",".join(UPDATES)))
    if args.repeat is not None and args.repeat < 1:
        raise ValueError("--repeat must be positive")
    selected = {"all": ("smoke", "pr", "ppr"), "pilot": ("pr", "ppr")}.get(args.stage, (args.stage,))
    for stage in selected:
        smoke = stage == "smoke"
        pilot = args.stage == "pilot"
        flags = ["--suite", "ranking", "--rank-ablation", "--rank-runtime", args.rank_runtime,
                 "--gpu-platform", "dcu", "--device", "cuda:0", "--expected-triton-version", "3.6",
                 "--stage", "gpu-smoke" if smoke else stage, "--output", str(args.output / stage),
                 "--spmv-alg", args.spmv_alg, "--spmm-alg", args.spmm_alg,
                 "--batch-sizes", "32", "--personalization", "seed", "--seed", "42", "--alpha", "0.85",
                 "--scale", "256", "--max-iter", "500", "--check-every", "5", "--warmup", "2",
                 "--repeat", str(args.repeat or (1 if smoke or pilot else 5)), "--rank-k", "100",
                 "--rank-min-recall", "0.99", "--rank-min-ndcg", "0.99", "--rank-stable-checks", "3",
                 "--rank-updates", "original" if args.switch_pilot else ",".join(updates)]
        if args.switch_pilot:
            flags += ["--switch-pilot", args.switch_pilot]
        if args.fixed_rounds is not None:
            flags += ["--fixed-rounds", args.fixed_rounds]
        if args.scaled_study:
            flags.append("--scaled-study")
        if not smoke and args.manifest:
            flags += ["--manifest", str(args.manifest.expanduser().resolve())]
        elif not smoke:
            files = args.matrix or [Path(graph + ".mtx") for graph in (PILOT if pilot else GRAPHS[stage])]
            matrices = [(args.data_dir.expanduser() / file.expanduser()).resolve() for file in files]
            if len(set(matrices)) != len(matrices):
                raise ValueError("duplicate --matrix path")
            for matrix in matrices:
                if not args.dry_run and not matrix.is_file():
                    raise ValueError(f"missing matrix {matrix}, check --data-dir")
                flags += ["--matrix", str(matrix)]
        if args.dry_run:
            flags.append("--dry-run")
        yield collector.parser().parse_args(flags)


def read_lines(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def verify_run(cmd):
    """Distinguish low ranking quality from missing runs or the wrong operator."""
    root, argv = Path(cmd["output"]), cmd["argv"]
    def option(key):
        return argv[argv.index(key) + 1]

    operator = option("--operator")
    repeat = int(option("--repeat"))
    width = 1 if operator == "spmv" else int(option("--batch-sizes"))
    graph, = json.loads((root / "graphs.json").read_text(encoding="utf-8"))
    expected = ablation_cases(PRECISIONS, option("--alg").split(","), option("--rank-updates").split(","),
                              float(option("--scale")), graph["dangling_count"], study="--scaled-study" in argv)
    budgets = parse_rounds(option("--fixed-rounds") if "--fixed-rounds" in argv else None)
    expected = [(*case, n) for n in (None, *budgets) for case in expected if not n or case[2] not in DELAYED]
    bindings = list(read_lines(root / "backend.jsonl"))
    routes = {r["case_id"]: r for r in bindings}
    if len(routes) != len(expected) or len(bindings) != len(expected):
        raise ValueError(f"missing or duplicate binding, see {root / 'backend.jsonl'}")
    seen = Counter()
    failed = 0
    for row in read_lines(root / "application.jsonl"):
        cid, precision, alg = row["case_id"], row["precision"], row["algorithm"]
        if (row.get("execution_status") != "OK" or row.get("status") not in ("PASS", "RANKING_FAIL")
                or not row.get("code_stable") or row.get("evidence") != "REAL_GPU"
                or row.get("ranking_quality") not in ("PASS", "FAIL", "NOT_APPLICABLE")
                or row.get("operator") != operator or row.get("batch_size") != width
                or row.get("expected_repeats") != repeat or row.get("goal") != "ranking"
                or len(row.get("ranking_quality_by_column", [])) != width):
            raise ValueError(f"{cid}: {row.get('status')} / incomplete evidence, see {root}")
        route = routes[cid]
        env, product, checker = route["environment"], route["products"][precision], route["checker"]
        if (env["accelerator"] != "dcu" or env["platform"] != "rocm" or env["compiler_backend"] != "hcu"
                or product["alg_requested"] != alg or product["alg_resolved"] != alg
                or product.get("diagnostics_error") or checker["precision"] != "fp64"
                or checker["alg_requested"] != option("--checker-alg")
                or checker["capability_status"] != "preflight_executed"):
            raise ValueError(f"{cid}: unexpected DCU route, see {root / 'backend.jsonl'}")
        n = row.get("fixed_rounds")
        if n is not None:
            counters = row["runtime_counters"]
            ms = row["phase_timings"]["formal_iteration_ms"]
            if (row["iterations"] != n or row["max_iter"] != n or row["termination_reason"] != "FIXED_ROUNDS"
                    or counters["fp64_checker_calls"] != 0 or counters["topk_extractions"] != 1
                    or row["rank_check_ms"] != 0 or row["rank_confirm_ms"] != 0
                    or not math.isfinite(ms) or not 0 < ms <= row["rank_query_wall_ms"]):
                raise ValueError(f"{cid}: invalid fixed-round timing or extra checks")
        elif budgets and row["rank_update"] == "original":
            if (row["product_calls_per_sample"] != PRODUCT_CALLS or not math.isfinite(row["product_ms"])
                    or row["product_ms"] <= 0):
                raise ValueError(f"{cid}: missing product timing")
        failed += row["ranking_quality"] != "PASS"
        seen[precision, alg, row["rank_update"], row["scale"], n, row["repeat"]] += 1
    if seen != Counter((*case, i) for case in expected for i in range(repeat)):
        raise ValueError(f"incomplete or duplicate results in {root}")
    if cmd["effective_exit_code"] != (2 if failed else 0):
        raise ValueError(f"unexpected run exit, see {cmd['log']}")
    return set(routes), failed


def overview(cases):
    """Observed best qualified configuration per precision, not a deployment policy."""
    if len({(c["run_id"], c["comparison_key"]) for c in cases}) != 1:
        raise ValueError("mismatched workloads in summary")
    best = {}
    for precision in PRECISIONS:
        valid = [c for c in cases if c["eligible"] and c["precision"] == precision]
        best[precision] = min(valid, key=lambda c: c["median_rank_query_ms"], default=None)
    for precision, winner in best.items():
        group = [c for c in cases if c["precision"] == precision]
        row = dict(graph=cases[0]["graph_id"], operator=cases[0]["operator"], precision=precision,
                   delay_checks=cases[0].get("rank_update") in DELAYED,
                   fixed_rounds=cases[0].get("fixed_rounds"),
                   eligible=sum(c["eligible"] for c in group), total=len(group))
        for key in ("algorithm", "rank_update", "scale", "case_id", "median_rank_query_ms",
                    "vs_same_scale_fp32", "vs_original_update"):
            row[key] = winner.get(key) if winner else None
        for base in ("fp32", "fp64"):
            row["vs_best_" + base] = (best[base]["median_rank_query_ms"] / winner["median_rank_query_ms"]
                                      if winner and best[base] else None)
        yield row


def timing_rows(cases):
    """One graph and one budget. Raw diagnostics never qualify a query."""
    controls = {(c["algorithm"], c["rank_update"], c["scale"]): c
                for c in cases if c["precision"] == "fp32"}
    for c in cases:
        row = {k: c.get(k) for k in (
            "graph_id", "operator", "algorithm", "rank_update", "precision", "scale", "fixed_rounds",
            "eligible", "passed", "expected", "worst_recall_tie_at_k", "worst_ndcg_ref_at_k",
            "observed_iterations", "observed_product_ms", "observed_propagation_ms", "observed_step_ms",
            "observed_skipped_state_writes", "observed_rank_observations", "observed_fp64_checker_calls",
            "observed_topk_extractions", "dangling_count", "false_stop_query_count",
            "observed_prepare_ms", "observed_check_ms", "observed_confirm_ms", "observed_output_ms", "observed_query_ms",
            "vs_same_scale_fp32", "vs_original_fp32", "vs_fp64", "vs_unscaled", "case_id")}
        row["mode"] = "fixed" if c.get("fixed_rounds") else "online"
        base = controls[c["algorithm"], c["rank_update"], c["scale"]]
        for phase in ("product", "step"):
            field = f"observed_{phase}_ms"
            row[f"raw_{phase}_ratio_fp32"] = base[field] / c[field] if c.get(field) and base.get(field) else None
        yield row


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit(stage):
    root = Path(stage.output)
    commands = json.loads((root / "bundle_manifest.json").read_text(encoding="utf-8"))["commands"]
    rows, failures, errors = [], 0, []
    timings = []
    pending = None
    for cmd in commands:
        try:
            if cmd["kind"] == "run":
                pending, missed = verify_run(cmd)
                failures += missed
                print(f"{cmd['id']}: {len(pending)} configurations, {missed} solves below ranking criteria")
            elif cmd["effective_exit_code"] != 0:
                raise ValueError(f"exit={cmd['effective_exit_code']}")
            elif cmd["kind"] == "gpu_pytest" and {"fused", "combined", "stream", "stream_late"}.intersection(stage.rank_updates.split(",")):
                tests = ET.parse(cmd["junit"]).findall(".//testcase")
                fused = [t for t in tests if "test_fused_update" in t.get("classname", "")]
                if not fused or any(t.find("skipped") is not None for t in fused):
                    raise ValueError("fused update tests missing or skipped")
            elif cmd["kind"] == "summarize":
                path = Path(cmd["output"]) / "summary.json"
                cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
                if pending != {c["case_id"] for c in cases} or len(cases) != len(pending):
                    raise ValueError("missing or duplicate summary rows")
                if any(not c["eligible"] and c["ranking_status_counts"].get("PASS") == c["expected"]
                       for c in cases):
                    raise ValueError("ranking passed but timing or repeat evidence is invalid")
                for n in (None, *parse_rounds(stage.fixed_rounds)):
                    group = [c for c in cases if c.get("fixed_rounds") == n]
                    for delayed in (False, True):
                        cohort = [c for c in group if (c["rank_update"] in DELAYED) == delayed]
                        if cohort:
                            rows.extend(overview(cohort))
                    if stage.fixed_rounds:
                        timings.extend(timing_rows(group))
                pending = None
        except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
            errors.append(f"{cmd['log']}: {exc}")
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return "ERROR"
    if not rows or pending is not None:
        return "ERROR"
    write_table(root / "best.csv", rows)
    if timings:
        write_table(root / "timings.csv", timings)
        for n in (None, *parse_rounds(stage.fixed_rounds)):
            group = [t for t in timings if t["fixed_rounds"] == n]
            print(f"{n or 'online'}: {sum(t['eligible'] for t in group)}/{len(group)} qualified configurations")
    return "QUALITY_MISS" if failures else "PASS"


def select_package(src):
    local = collector.REPO_ROOT / "src" / "flagsparse"
    if src is not None:
        package = src.expanduser().resolve() / "flagsparse"
    elif (local / "__init__.py").is_file():
        package = local
    else:
        package = flagsparse_package()
        print(f"No bundled source. Using Python environment: {package}", file=sys.stderr)
    if package is None or not (package / "__init__.py").is_file():
        raise ValueError("FlagSparse not found. Specify --flagsparse-src pointing to its src directory.")
    return package.resolve()


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if (args.matrix or args.manifest) and args.stage == "smoke":
        p.error("smoke uses ranktoy; select pilot, pr, ppr or all to use --matrix")
    args.output = args.output.expanduser().absolute()
    for algs in (args.spmv_alg, args.spmm_alg):
        names = algs.split(",")
        if len(set(names)) != len(names) or any(not a.isidentifier() or a in {"auto", "all"} for a in names):
            p.error("use distinct, explicit algorithm names separated by commas")
    try:
        package = select_package(args.flagsparse_src)
        if args.manifest:
            graphs = json.loads(args.manifest.expanduser().read_text(encoding="utf-8")).get("graphs")
            if not graphs:
                raise ValueError("empty graph manifest; inspect screen.csv")
            for graph in graphs:
                if not Path(graph.get("path", "")).is_file():
                    raise ValueError(f"missing matrix in manifest: {graph.get('path')}")
        jobs = list(stages(args))
        args.output.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    os.environ.update(FLAGSPARSE_BACKEND="rocm", AMDGCN_USE_BUFFER_OPS="1", PYTHONUNBUFFERED="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    os.environ["PAGERANK_FLAGSPARSE_INIT"] = str((package / "__init__.py").resolve())
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(package.parent),
                                                           str(collector.REPO_ROOT), os.getenv("PYTHONPATH"))))
    print(f"Python {sys.executable} | results {args.output.resolve()}", flush=True)
    print(f"FlagSparse: {package}", flush=True)
    status = {}
    for job in jobs:
        if job.matrix:
            print(f"{job.stage} matrices:", *job.matrix, sep="\n  ", flush=True)
        elif job.manifest:
            print(f"{job.stage} manifest: {job.manifest} ({len(graphs)} matrices)", flush=True)
        code = collector.collect(job)
        if code == 130:
            return code
        if args.dry_run:
            state = "PLANNED"
        elif args.switch_pilot:
            from .switch_pilot import audit_pilot
            state = audit_pilot(job)
        else:
            state = audit(job)
        status[job.stage] = state
        (args.output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"{job.stage}: {state}", flush=True)
        if state == "ERROR" and job.stage == "gpu-smoke":
            break
    return 1 if "ERROR" in status.values() else 2 if "QUALITY_MISS" in status.values() else 0


if __name__ == "__main__":
    sys.exit(main())
