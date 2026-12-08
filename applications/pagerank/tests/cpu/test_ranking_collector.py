"""Rank-oriented collection remains compact, runnable and environment-bound."""

import json
from pathlib import Path

import pytest

from applications.pagerank import collect_experiments as collector
from applications.pagerank.benchmark import configuration, parser as runner_parser


def arguments(tmp_path, *flags):
    return collector.parser().parse_args(["--suite", "ranking", "--output", str(tmp_path / "collected"), *flags])


def runs(plan):
    return [c for c in plan["commands"] if c["kind"] == "run"]


def configs(plan):
    return [configuration(runner_parser().parse_args(c["argv"][3:])) for c in runs(plan)]


@pytest.mark.parametrize("stage", ["cpu", "gpu-smoke", "pr", "ppr", "all"])
def test_ranking_argv_is_valid_and_outputs_are_distinct(stage, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", stage))
    outputs = []
    for command in plan["commands"]:
        assert Path(command["cwd"]) == collector.REPO_ROOT
        if command["argv"][1:3] != ["-m", "applications.pagerank"]:
            continue
        parsed = runner_parser().parse_args(command["argv"][3:])
        if hasattr(parsed, "output"):
            outputs.append(parsed.output)
        if parsed.command not in {"summarize", "algorithms"}:
            configuration(parsed)
    assert len(outputs) == len(set(outputs))


@pytest.mark.parametrize("stage,mode", [("pr", "spmv"), ("ppr", "spmm")])
def test_main_ranking_protocol_has_seven_controls_and_one_quality_target(stage, mode, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", stage, "--matrix", str(tmp_path / "graph.mtx")))
    cases = configs(plan)
    assert len(cases) == 7
    assert {c["execution"]["product_mode"] for c in cases} == {mode}
    assert all(c["goal"] == "ranking" and c["batch_sizes"] == [32] for c in cases)
    assert all(c["max_iter"] == 500 and c["scale"] == {"kind": "fixed", "value": 1.0} for c in cases)
    assert {tuple(c["precisions"]) for c in cases if c["policy"]["kind"] == "fixed"} == {
        ("fp32",), ("fp64",), ("fp16_fp32",)}
    switched = [c["policy"] for c in cases if c["policy"]["kind"] == "fixed_switch"]
    assert {c["start_precision"] for c in switched} == {"fp32", "fp16_fp32"}
    assert all(c["switches"][-1] == {"after_iterations": 40, "precision": "fp64"} for c in switched)
    adaptive = [c["policy"] for c in cases if c["policy"]["kind"].startswith("adaptive_")]
    assert {c["kind"] for c in adaptive} == {"adaptive_cost", "adaptive_rank_cost"}
    assert all(c["probe_strategy"] == "cached" and c["candidates"] == ["fp16_fp32", "fp32", "fp64"] for c in adaptive)
    assert plan["quality_levels"] == [] and not plan["quality_sweep"]
    assert plan["ranking_protocol"] == cases[0]["ranking"]
    for command in runs(plan):
        argv = command["argv"]
        assert argv[argv.index("--artifact-root") + 1] == str(tmp_path / "collected" / "shared")
        assert "--save-scores" not in argv and "--save-reference-scores" not in argv


def test_cpu_ranking_uses_five_supported_controls_per_task(tmp_path):
    plan = collector.build_plan(arguments(tmp_path))
    cases = configs(plan)
    assert len(cases) == 10
    for task, mode in (("pr", "spmv"), ("ppr", "spmm")):
        subset = [c for c in cases if c["task"] == task]
        assert len(subset) == 5
        assert all(c["execution"]["product_mode"] == mode for c in subset)
        assert all(c["execution"]["provider"] == "torch" and c["execution"]["device"] == "cpu" for c in subset)
        assert all(c["graph"]["synthetic"] == "ranktoy" for c in subset)
        assert all("fp16" not in str(c["policy"]) and "bf16" not in str(c["policy"]) for c in subset)
        switched = next(c for c in subset if c["policy"]["kind"] == "fixed_switch")
        assert switched["policy"]["switches"][0]["after_iterations"] == switched["check_every"]
    assert not any(c["requires_gpu"] for c in plan["commands"])


@pytest.mark.parametrize("selector,baseline", [("default", "auto"), ("all", collector.DEFAULT_SPMV),
                                               ("vector,legacy_segbin", "vector")])
def test_ranking_spmv_algorithm_selector_is_preserved(selector, baseline, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--spmv-alg", selector))
    assert all(c["execution"]["algorithm"] == ("auto" if selector == "default" else selector) for c in configs(plan))
    assert plan["baselines"]["spmv"] == baseline
    summaries = [runner_parser().parse_args(c["argv"][3:]) for c in plan["commands"] if c["kind"] == "summarize"]
    assert all(s.baseline_alg == baseline for s in summaries)


@pytest.mark.parametrize("selector,baseline", [("default", "auto"), ("all", collector.DEFAULT_SPMM),
                                               ("csr_row_panel,auto", "csr_row_panel")])
def test_ranking_spmm_algorithm_selector_is_preserved(selector, baseline, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "ppr", "--spmm-alg", selector))
    assert all(c["execution"]["algorithm"] == ("auto" if selector == "default" else selector) for c in configs(plan))
    assert plan["baselines"]["spmm"] == baseline


def test_ranking_subprocesses_preserve_virtualenv_entrypoint_and_require_flagtree(tmp_path, monkeypatch):
    executable = tmp_path / "vpy" / "bin" / "python"
    original_resolve = Path.resolve
    monkeypatch.setattr(collector.sys, "executable", str(executable))
    monkeypatch.setattr(Path, "resolve", lambda p, *a, **kw: tmp_path / "system-python" if p == executable else original_resolve(p, *a, **kw))
    plan = collector.build_plan(arguments(tmp_path, "--stage", "all", "--expected-triton-version", "3.6"))
    assert all(c["argv"][0] == str(executable) for c in plan["commands"])
    guarded = [c for c in plan["commands"] if c["kind"] in {"environment_probe", "gpu_pytest"}]
    assert len(guarded) == 2
    for command in guarded:
        assert "--require-flagtree" in command["argv"]
        assert command["argv"][command["argv"].index("--expected-triton-version") + 1] == "3.6"


@pytest.mark.parametrize("flags", [
    ["--epsilons"], ["--scale", "n"], ["--scale", "1024"],
    ["--adaptive-variants", "legacy,cached"], ["--policy", "adaptive_error"],
    ["--start-precision", "bf16_fp32"], ["--rank-min-recall", "nan"],
    ["--rank-min-ndcg", "0"], ["--rank-stable-checks", "1"],
])
def test_incompatible_ranking_protocol_is_rejected(flags, tmp_path):
    with pytest.raises(ValueError):
        collector.build_plan(arguments(tmp_path, *flags))


def test_ranking_protocol_and_probe_overrides_are_forwarded(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "ppr", "--rank-k", "50",
        "--rank-min-recall", ".95", "--rank-min-ndcg", ".97", "--rank-stable-checks", "4",
        "--rank-include-seed", "--adaptive-probe-interval", "15", "--adaptive-timing-refresh-interval", "30",
        "--adaptive-min-gain", ".1", "--adaptive-horizon", "25", "--fp32-switch-after", "30"))
    cases = configs(plan)
    assert all(c["ranking"] == dict(k=50, min_recall=.95, min_ndcg=.97, stable_checks=4, exclude_seeds=False) for c in cases)
    for case in cases:
        policy = case["policy"]
        if policy["kind"].startswith("adaptive_"):
            assert (policy["probe_interval"], policy["timing_refresh_interval"], policy["min_gain"], policy["horizon"]) == (15, 30, .1, 25)
        elif policy["kind"] == "fixed_switch" and policy["start_precision"] == "fp32":
            assert policy["switches"] == [{"after_iterations": 30, "precision": "fp64"}]


@pytest.mark.parametrize("flags,expected", [(["--skip-adaptive"], 5), (["--policy", "adaptive_rank_cost"], 6)])
def test_filtered_suite_does_not_request_absent_adaptive_baseline(flags, expected, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", *flags))
    assert len(runs(plan)) == expected * len(plan["sources"])
    assert all("--baseline-probe-strategy" not in c["argv"] for c in plan["commands"] if c["kind"] == "summarize")


@pytest.mark.parametrize("flags", [[], ["--no-archive"], ["--save-scores"], ["--save-reference-scores"]])
def test_ranking_dry_run_never_launches_or_archives_and_exports_are_opt_in(flags, tmp_path, monkeypatch):
    monkeypatch.setattr(collector.subprocess, "run", lambda *a, **kw: pytest.fail("dry-run spawned a process"))
    args = arguments(tmp_path, "--dry-run", *flags)
    assert collector.collect(args) == 0
    out = Path(args.output)
    manifest = json.loads((out / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["suite"] == "ranking" and manifest["archive"] is None
    assert manifest["status"] == "PLANNED" and not list(out.rglob("*.zip"))
    for command in manifest["commands"]:
        if command["kind"] == "run":
            assert ("--save-scores" in command["argv"]) == ("--save-scores" in flags)
            assert ("--save-reference-scores" in command["argv"]) == ("--save-reference-scores" in flags)
