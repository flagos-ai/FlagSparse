import json
import sys

import pytest

from applications.pagerank import collect_dcu as dcu
from applications.pagerank import collect_experiments as collector
from applications.pagerank.benchmark import configuration, parser


def test_custom_matrices_from_arbitrary_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "my graphs"
    data.mkdir()
    first, second = data / "custom.mtx", tmp_path / "outside.mtx"
    first.touch()
    second.touch()
    args = dcu.parser().parse_args(["--stage", "all", "--output", "out", "--data-dir", "my graphs",
                                    "--matrix", first.name, "--matrix", str(second)])
    smoke, pr, ppr = dcu.stages(args)
    assert not smoke.matrix
    assert pr.matrix == ppr.matrix == [str(first.resolve()), str(second.resolve())]
    args.matrix.append(first)
    with pytest.raises(ValueError, match="duplicate"):
        list(dcu.stages(args))
    args.matrix[-1] = tmp_path / "missing.mtx"
    with pytest.raises(ValueError, match="missing matrix"):
        list(dcu.stages(args))


def test_external_package_used_by_gpu_checks(tmp_path, monkeypatch):
    from applications.pagerank import source_snapshot
    package = tmp_path / "chosen" / "flagsparse"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise AssertionError('must not import kernels for a plan')")
    monkeypatch.syspath_prepend(str(package.parent))
    monkeypatch.setattr(dcu.os, "environ", dict(dcu.os.environ))
    assert source_snapshot.flagsparse_package() == package.resolve()
    assert dcu.select_package(None) == (collector.REPO_ROOT / "src/flagsparse").resolve()
    with pytest.raises(ValueError, match="FlagSparse not found"):
        dcu.select_package(tmp_path / "missing")
    out = tmp_path / "out"
    assert dcu.main(["--stage", "smoke", "--output", str(out), "--dry-run",
                     "--flagsparse-src", str(package.parent)]) == 0
    assert dcu.os.environ["PAGERANK_FLAGSPARSE_INIT"] == str((package / "__init__.py").resolve())
    assert str(package.parent.resolve()) in dcu.os.environ["PYTHONPATH"].split(dcu.os.pathsep)
    plan = json.loads((out / "smoke/commands.json").read_text())
    command, = [c for c in plan["commands"] if c["kind"] == "gpu_pytest"]
    assert "pythonpath=../.." in command["argv"]


@pytest.mark.parametrize("stage,counts", [("all", [2, 6, 4]), ("pilot", [2, 2]), ("ppr", [4])])
def test_plan(tmp_path, stage, counts):
    args = dcu.parser().parse_args(["--dry-run", "--stage", stage, "--output", str(tmp_path)])
    plans = [collector.build_plan(job) for job in dcu.stages(args)]
    assert len(plans) == len(counts)
    for plan, count in zip(plans, counts):
        assert "--require-hcu" in plan["commands"][0]["argv"]
        runs = [c for c in plan["commands"] if c["kind"] == "run"]
        assert len(runs) == count
        for cmd in runs:
            assert cmd["argv"][0] == sys.executable
            cli = parser().parse_args(cmd["argv"][3:])
            config = configuration(cli)
            assert cli.goal == "ranking" and cli.rank_ablation and cli.rank_runtime == "controlled"
            assert not cli.save_scores and not cli.save_reference_scores
            assert cli.repeat == (1 if stage == "pilot" or plan["stage"] == "gpu-smoke" else 5)
            assert cli.alg == (args.spmv_alg if cli.task == "pr" else args.spmm_alg)
            assert config["execution"]["product_mode"] == ("spmv" if cli.task == "pr" else "spmm")
            assert config["batch_sizes"] == [32]


def test_verify_route_and_incomplete_repeats(tmp_path):
    args = dcu.parser().parse_args(["--dry-run", "--stage", "pr", "--plain", "--output", str(tmp_path)])
    job = next(dcu.stages(args))
    plan = collector.build_plan(job)
    cmd = next(c for c in plan["commands"] if c["kind"] == "run")
    cmd.update(output=str(tmp_path), effective_exit_code=2)
    (tmp_path / "graphs.json").write_text('[{"dangling_count": 3}]')
    cases = dcu.ablation_cases(dcu.PRECISIONS, args.spmv_alg.split(","), ["original", "skip"], 256, 3)
    rows, routes = [], []
    for cid, (p, alg, u, scale) in enumerate(cases):
        routes.append(dict(case_id=cid, environment=dict(accelerator="dcu", platform="rocm", compiler_backend="hcu"),
                           products={p: dict(alg_requested=alg, alg_resolved=alg)},
                           checker=dict(precision="fp64", alg_requested="legacy_segbin",
                                        capability_status="preflight_executed")))
        for i in range(5):
            rows.append(dict(case_id=cid, precision=p, algorithm=alg, operator="spmv", rank_update=u,
                             scale=scale, repeat=i, expected_repeats=5, execution_status="OK", status="PASS",
                             evidence="REAL_GPU", code_stable=True, batch_size=1, goal="ranking",
                             ranking_quality="PASS", ranking_quality_by_column=["PASS"]))
    rows[-1].update(status="RANKING_FAIL", ranking_quality="FAIL", ranking_quality_by_column=["FAIL"])

    def write(name, data):
        (tmp_path / name).write_text("\n".join(map(json.dumps, data)))

    write("backend.jsonl", routes)
    write("application.jsonl", rows)
    assert dcu.verify_run(cmd) == (set(range(14)), 1)
    summary = [dict(case_id=i, run_id="r", comparison_key="q", graph_id="g", operator="spmv",
                    precision=case[0], eligible=i != 13, median_rank_query_ms=5,
                    ranking_status_counts={"PASS": 5 if i != 13 else 4}, expected=5)
               for i, case in enumerate(cases)]
    write("summary.json", [{"cases": summary}])
    job.output = str(tmp_path)
    write("bundle_manifest.json", [{"commands": [cmd, dict(kind="summarize", effective_exit_code=0,
                                                         output=str(tmp_path), log="summary.log")]}])
    assert dcu.audit(job) == "QUALITY_MISS"
    assert len((tmp_path / "best.csv").read_text().splitlines()) == 5
    write("application.jsonl", rows[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        dcu.verify_run(cmd)
    routes[0]["products"]["fp64"]["alg_resolved"] = "fallback"
    write("backend.jsonl", routes)
    with pytest.raises(ValueError, match="route"):
        dcu.verify_run(cmd)


def test_best_uses_only_qualified_and_same_workload():
    def case(name, ms, eligible=True):
        return dict(graph_id="g", operator="spmv", precision=name, eligible=eligible,
                    run_id="run", comparison_key="common", median_rank_query_ms=ms)
    cases = [case("fp64", 6), case("fp32", 5), case("fp32", 4),
             case("fp16_fp16", 1, False), case("fp16_fp32", 3)]
    rows = list(dcu.overview(cases))
    assert rows[2]["vs_best_fp32"] is None
    assert rows[3]["vs_best_fp32"] == 4/3 and rows[3]["vs_best_fp64"] == 2
    cases[0]["comparison_key"] = "other"
    with pytest.raises(ValueError, match="mismatched"):
        list(dcu.overview(cases))


@pytest.mark.parametrize("smoke,expected,code", [("QUALITY_MISS", ["gpu-smoke","pr","ppr"], 2),
                                               ("ERROR", ["gpu-smoke"], 1)])
def test_gate(tmp_path, monkeypatch, smoke, expected, code):
    monkeypatch.setattr(dcu.os, "environ", dict(dcu.os.environ))
    monkeypatch.setattr(dcu, "GRAPHS", {"pr": (), "ppr": ()})
    monkeypatch.setattr(collector, "collect", lambda job: 2 if job.stage == "gpu-smoke" else 0)
    monkeypatch.setattr(dcu, "audit", lambda job: smoke if job.stage == "gpu-smoke" else "PASS")
    assert dcu.main(["--output", str(tmp_path / "run")]) == code
    assert list(json.loads((tmp_path / "run/status.json").read_text())) == expected
