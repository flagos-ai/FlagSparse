"""Collector policy and subprocess tests; never initialize a GPU."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from applications.pagerank import collect_experiments as collector
from applications.pagerank.benchmark import configuration, parser as runner_parser


def arguments(tmp_path, *flags):
    return collector.parser().parse_args(["--output", str(tmp_path / "bundle"), *flags])


def runner_commands(plan, command=None):
    return [c for c in plan["commands"] if c["argv"][1:3] == ["-m", "applications.pagerank"]
            and (command is None or c["argv"][3] == command)]


def runner_configs(plan, command="run"):
    return [configuration(runner_parser().parse_args(c["argv"][3:])) for c in runner_commands(plan, command)]


def test_default_is_independent_cpu_small_graph(tmp_path):
    plan = collector.build_plan(arguments(tmp_path))
    assert plan["stage"] == "cpu" and not plan["sources"]
    assert plan["quality_levels"] == [1e-6] and not plan["quality_sweep"]
    assert not plan["save_reference_scores"]
    assert all(c["stage"] == "cpu" for c in plan["commands"])
    cfgs = runner_configs(plan)
    assert {c["execution"]["product_mode"] for c in cfgs} == {"spmv", "spmm", "columnwise_spmv"}
    assert all(c["graph"]["synthetic"] == "tiny4" for c in cfgs)
    assert all(c["execution"]["provider"] == "torch" for c in cfgs)
    assert all(c["online_check"]["placement"] == "cpu" for c in cfgs)


def test_every_stage_preserves_venv_python_entrypoint(tmp_path, monkeypatch):
    entrypoint = tmp_path / "vpy" / "bin" / "python"
    system_python = tmp_path / "system" / "python"
    original_resolve = Path.resolve

    def resolve(path, *args, **kwargs):
        return system_python if path == entrypoint else original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(collector.sys, "executable", str(entrypoint))
    monkeypatch.setattr(Path, "resolve", resolve)
    plan = collector.build_plan(arguments(tmp_path, "--stage", "all"))
    assert plan["commands"]
    assert all(c["argv"][0] == str(entrypoint) for c in plan["commands"])


@pytest.mark.parametrize("stage", ["cpu", "gpu-smoke", "pr", "ppr", "all"])
def test_generated_argv_matches_existing_runner(stage, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", stage))
    outputs = []
    for cmd in runner_commands(plan):
        parsed = runner_parser().parse_args(cmd["argv"][3:])
        if hasattr(parsed, "output"):
            outputs.append(parsed.output)
        if parsed.command not in {"summarize", "algorithms"}:
            configuration(parsed)
    assert len(outputs) == len(set(outputs))
    assert all(Path(c["cwd"]) == collector.REPO_ROOT for c in plan["commands"])
    if stage != "cpu":
        probes = [c for c in plan["commands"] if c["kind"] == "environment_probe"]
        assert len(probes) == 1 and "--require-triton" in probes[0]["argv"]
        assert "--require-flagtree" in probes[0]["argv"]
        assert probes[0]["argv"][probes[0]["argv"].index("--expected-python-prefix") + 1] == sys.prefix


def test_gpu_plan_requires_flagtree_and_propagates_expected_version(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "all", "--expected-triton-version", "3.6"))
    guarded = [c for c in plan["commands"] if c["kind"] in {"environment_probe", "gpu_pytest"}]
    assert len(guarded) == 2
    for command in guarded:
        assert "--require-flagtree" in command["argv"]
        assert command["argv"][command["argv"].index("--expected-triton-version") + 1] == "3.6"
    assert all("--require-flagtree" not in c["argv"] for c in plan["commands"] if c["kind"] == "pytest")


def test_weighted_matrix_orientation_and_repeat_sources_are_preserved(tmp_path):
    first, second = tmp_path / "a b.mtx", tmp_path / "other.mtx"
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--matrix", str(first),
                                          "--matrix", str(second), "--weighted", "--orientation", "col_to_row"))
    assert len(plan["sources"]) == 2
    cfgs = runner_configs(plan) + runner_configs(plan, "audit")
    assert {c["graph"]["path"] for c in cfgs} == {str(first), str(second)}
    assert all(c["graph"]["weight_mode"] == "weighted" and c["graph"]["orientation"] == "col_to_row" for c in cfgs)


def test_pr_variants_and_single_baseline_per_algorithm(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--matrix", str(tmp_path / "a.mtx")))
    cfgs = runner_configs(plan)
    assert len(cfgs) == 14
    assert cfgs[0]["precisions"] == list(collector.PRECISIONS)
    assert cfgs[1]["precisions"] == list(collector.LOW_PRECISIONS)
    assert cfgs[1]["scale"] == {"kind": "fixed", "value": 1024.0}
    assert cfgs[2]["policy"]["kind"] == cfgs[3]["policy"]["kind"] == "fixed_switch"
    assert cfgs[4]["policy"] == cfgs[5]["policy"] == {
        "kind": "fixed_switch", "start_precision": "fp32",
        "switches": [{"after_iterations": 40, "precision": "fp64"}]}
    assert [c["policy"]["kind"] for c in cfgs[6:]] == ["adaptive_error", "adaptive_cost"] * 4
    assert all(c["execution"]["algorithm"] == "legacy_segbin" for c in cfgs)
    assert all(c["online_check"]["algorithm"] == "legacy_segbin" for c in cfgs)


def test_ppr_paired_queries_checker_and_explicit_baselines(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "ppr", "--matrix", str(tmp_path / "a.mtx"),
                                          "--batch-sizes", "1,8,7,33", "--seed", "7", "--scale", "n"))
    cfgs = runner_configs(plan)
    assert len(cfgs) == 28
    for left, right in zip(cfgs[:14], cfgs[14:]):
        for key in ("graph", "personalization", "initialization", "run_order_seed", "batch_sizes", "online_check", "policy", "scale"):
            assert left[key] == right[key]
        assert left["execution"]["product_mode"] == "spmm"
        assert right["execution"]["product_mode"] == "columnwise_spmv"
        assert left["online_check"]["algorithm"] == "csr_row_panel"
    summaries = [runner_parser().parse_args(c["argv"][3:]) for c in runner_commands(plan, "summarize")]
    assert {(s.baseline_mode, s.baseline_alg, s.baseline_precision) for s in summaries if s.baseline_policy == "fixed"} == {
        (mode, alg, precision) for mode, alg in (("spmm", "csr_row_panel"), ("columnwise_spmv", "legacy_segbin"))
        for precision in ("fp32", "fp64")}


@pytest.mark.parametrize("selector,normalized,baseline", [("default", "auto", "auto"), ("auto", "auto", "auto"),
                         ("all", "all", "legacy_segbin"), ("some,other", "some,other", "some")])
def test_algorithm_override_is_never_silently_replaced(selector, normalized, baseline, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--spmv-alg", selector,
                                          "--matrix", str(tmp_path / "a.mtx")))
    assert all(c["execution"]["algorithm"] == normalized for c in runner_configs(plan))
    assert plan["baselines"]["spmv"] == baseline


@pytest.mark.parametrize("flags", [
    ["--stage", "pr", "--switches", "11:fp32,40:fp64"],
    ["--stage", "pr", "--max-iter", "40"],
    ["--stage", "pr", "--switches", "10:fp32,10:fp64"],
    ["--stage", "pr", "--switches", "10:unknown"],
    ["--weighted"], ["--orientation", "col_to_row"], ["--scale", "nan"],
    ["--batch-sizes", "1,1"], ["--spmv-alg", "all,auto"], ["--repeat", "0"],
    ["--adaptive-candidates", "fp16_fp32,fp32"], ["--adaptive-candidates", "fp64,fp64"],
    ["--adaptive-candidates", "fp64,made_up"], ["--adaptive-theta", "nan"], ["--adaptive-theta", "0"],
    ["--adaptive-theta", "1"], ["--adaptive-theta", "1.1"],
    ["--adaptive-probe-repeats", "0"], ["--adaptive-horizon", "0"],
    ["--epsilons", "1e-4,1e-3"], ["--epsilons", "1e-6,0.000001"],
    ["--epsilons", "1e-6,nan"], ["--epsilons", "1e-6,inf"],
    ["--epsilons", "1e-6,0"], ["--epsilons", "1e-6,-1"], ["--epsilons", ""],
    ["--adaptive-variants", "cached,cached"], ["--adaptive-variants", "unknown"],
    ["--adaptive-probe-interval", "0"], ["--adaptive-probe-interval", "7"],
    ["--adaptive-timing-refresh-interval", "0"], ["--adaptive-min-gain", "nan"],
    ["--adaptive-min-gain", "1"], ["--adaptive-min-gain", "-0.1"],
    ["--stage", "pr", "--switches", "10:fp32"],
    ["--stage", "pr", "--fp32-switch-after", "41"],
    ["--stage", "pr", "--fp32-switch-after", "200"],
])
def test_invalid_protocol_is_rejected_before_execution(flags, tmp_path):
    with pytest.raises(ValueError):
        collector.build_plan(arguments(tmp_path, *flags))


def test_output_inside_application_is_rejected(tmp_path):
    args = collector.parser().parse_args(["--output", str(collector.APP_ROOT / "accidental_results")])
    with pytest.raises(ValueError, match="outside applications"):
        collector.build_plan(args)


def test_dry_run_writes_argv_without_archive_or_spawning(tmp_path, monkeypatch):
    monkeypatch.setattr(collector.subprocess, "run", lambda *a, **k: pytest.fail("dry-run spawned a process"))
    assert collector.main(["--stage", "ppr", "--output", str(tmp_path / "bundle"), "--dry-run"]) == 0
    out = tmp_path / "bundle"
    plan = json.loads((out / "commands.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert plan["commands"][0]["argv"] and manifest["status"] == "PLANNED"
    assert all(c["exit_code"] is None for c in manifest["commands"])
    assert manifest["archive"] is None
    assert not (out / "bundle.zip").exists()
    assert not list(out.rglob("*.mtx"))


def test_existing_output_is_not_overwritten(tmp_path):
    out = tmp_path / "bundle"
    out.mkdir()
    sentinel = out / "old.txt"
    sentinel.write_text("keep", encoding="utf-8")
    assert collector.main(["--output", str(out), "--dry-run"]) == 2
    assert sentinel.read_text() == "keep"
    assert list(out.iterdir()) == [sentinel]


def _command(tmp_path, name, code):
    return dict(id=name, stage="cpu", kind="test", argv=[sys.executable, "-c", code],
                cwd=str(tmp_path), output=None, junit=None, log=f"logs/{name}.log", record=f"commands/{name}.json")


def test_failure_continues_captures_both_streams_without_archive(tmp_path, monkeypatch):
    cmds = [_command(tmp_path, "failure", "import sys; print('stdout'); print('stderr', file=sys.stderr); sys.exit(3)"),
            _command(tmp_path, "next", "print('continued')")]
    plan = dict(output=str(tmp_path / "bundle"), sources=[], notes=[], commands=cmds)
    monkeypatch.setattr(collector, "build_plan", lambda args: plan)
    assert collector.collect(arguments(tmp_path)) == 2
    out = tmp_path / "bundle"
    assert "stdout" in (out / "logs/failure.log").read_text()
    assert "stderr" in (out / "logs/failure.log").read_text()
    assert "continued" in (out / "logs/next.log").read_text()
    manifest = json.loads((out / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["failed_commands"] == ["failure"]
    assert [c["exit_code"] for c in manifest["commands"]] == [3, 0]
    assert manifest["archive"] is None
    assert (out / "commands/next.json").exists()
    assert not (out / "bundle.zip").exists()


@pytest.mark.parametrize("flags", [[], ["--no-archive"]])
def test_success_never_archives_with_or_without_compatibility_option(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(collector, "build_plan", lambda args: dict(output=str(tmp_path / "bundle"), sources=[], notes=[], commands=[]))
    assert collector.collect(arguments(tmp_path, *flags)) == 0
    assert not (tmp_path / "bundle/bundle.zip").exists()


def test_failed_gpu_probe_blocks_gpu_but_cpu_work_continues(tmp_path, monkeypatch):
    commands = [dict(_command(tmp_path, "probe", "import sys; sys.exit(2)"), kind="environment_probe"),
                dict(_command(tmp_path, "gpu", "raise RuntimeError('must not execute')"), requires_gpu=True),
                _command(tmp_path, "audit", "print('audit continued')")]
    monkeypatch.setattr(collector, "build_plan", lambda args: dict(output=str(tmp_path / "bundle"), sources=[], notes=[], commands=commands))
    assert collector.collect(arguments(tmp_path)) == 2
    out = tmp_path / "bundle"
    rows = json.loads((out / "bundle_manifest.json").read_text(encoding="utf-8"))["commands"]
    assert rows[1]["status"] == "NOT_RUN" and rows[1]["blocked_by"] == "probe"
    assert rows[2]["status"] == "PASS"
    assert "preflight failed" in (out / "logs/gpu.log").read_text()


def test_running_record_is_persisted_before_launch(tmp_path, monkeypatch):
    command = _command(tmp_path, "record", "")

    def run(*args, **kwargs):
        record = json.loads((tmp_path / "commands/record.json").read_text(encoding="utf-8"))
        assert record["status"] == "RUNNING"
        assert kwargs["shell"] is False
        return subprocess.CompletedProcess(args[0], 0)

    monkeypatch.setattr(collector.subprocess, "run", run)
    assert collector.execute_command(command, tmp_path)["status"] == "PASS"


def test_missing_executable_is_recorded(tmp_path):
    command = _command(tmp_path, "absent", "")
    command["argv"] = [str(tmp_path / "no_such_executable")]
    result = collector.execute_command(command, tmp_path)
    assert result["status"] == "LAUNCH_ERROR" and result["effective_exit_code"] != 0
    assert (tmp_path / "commands/absent.json").exists()


def test_all_skipped_gpu_tests_are_not_reported_verified(tmp_path, monkeypatch):
    xml = tmp_path / "junit/gpu.xml"
    xml.parent.mkdir()
    xml.write_text('<testsuites><testsuite><testcase><skipped message="no GPU"/></testcase></testsuite></testsuites>')
    command = dict(_command(tmp_path, "gpu", ""), kind="gpu_pytest", junit=str(xml))
    monkeypatch.setattr(collector.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0))
    result = collector.execute_command(command, tmp_path)
    assert result["exit_code"] == 0 and result["effective_exit_code"] == 2
    assert result["status"] == "GPU_NOT_VERIFIED" and result["junit_counts"]["skipped"] == 1


def test_artifact_inventory_does_not_traverse_link_entries(tmp_path, monkeypatch):
    out = tmp_path / "bundle"
    out.mkdir()
    (out / "safe.txt").write_text("safe")
    link = out / "linked"
    link.mkdir()
    (link / "secret.txt").write_text("external stand-in")
    ignored = out / "linked_file.txt"
    ignored.write_text("external stand-in")
    original = collector._is_link
    monkeypatch.setattr(collector, "_is_link", lambda p: p in (link, ignored) or original(p))
    assert [path.relative_to(out).as_posix() for path in collector._bundle_files(out)] == ["safe.txt"]


def test_environment_inventory_does_not_import_torch_or_read_secrets(monkeypatch):
    monkeypatch.setenv("COLLECTOR_TEST_SECRET", "must-not-be-copied")
    inventory = collector.environment_inventory()
    assert "must-not-be-copied" not in json.dumps(inventory)
    assert inventory["gpu_runtime_probed"] is False
    assert {"torch", "triton", "flagtree"} <= set(inventory["packages"])


def test_adaptive_overrides_are_forwarded_without_changing_fixed_protocol(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--matrix", str(tmp_path / "a.mtx"),
                                          "--adaptive-candidates", "fp32, fp64", "--adaptive-theta", "0.1",
                                          "--adaptive-probe-repeats", "3", "--adaptive-horizon", "60"))
    runs = runner_commands(plan, "run")
    assert len(runs) == 14
    for command in runs[:6]:
        assert "--adaptive-candidates" not in command["argv"]
    for command in runs[6:]:
        argv = command["argv"]
        for flag, expected in (("--adaptive-candidates", "fp32,fp64"), ("--adaptive-theta", "0.1"),
                               ("--adaptive-probe-repeats", "3"), ("--adaptive-horizon", "60")):
            assert argv[argv.index(flag) + 1] == expected


def test_cpu_adaptive_uses_only_cpu_supported_precisions(tmp_path):
    plan = collector.build_plan(arguments(tmp_path))
    runs = runner_commands(plan, "run")
    adaptive = [c for c in runs if "--policy" in c["argv"]]
    assert len(runs) == 18 and len(adaptive) == 12
    assert all(c["argv"][c["argv"].index("--adaptive-candidates") + 1] == "fp32,fp64" for c in adaptive)
    assert all("--scale" not in c["argv"] for c in runs)


def test_adaptive_comparison_scope_is_operator_and_scale_specific(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "ppr", "--matrix", str(tmp_path / "a.mtx")))
    summaries = [c for c in runner_commands(plan, "summarize") if "_cost_vs_error_" in c["id"]]
    assert len(summaries) == 8
    for command in summaries:
        argv = command["argv"]
        source = Path(argv[argv.index("--input") + 1])
        assert source.name in {"legacy", "cached"}
        assert source.parent.name in {"adaptive_scaled", "adaptive_unscaled"}
        assert source.parent.parent.name == argv[argv.index("--baseline-mode") + 1]
        assert argv[argv.index("--baseline-precision") + 1] == "fp64"
        assert argv[argv.index("--baseline-probe-strategy") + 1] == source.name
        members = [c for c in runner_commands(plan, "run") if Path(c["output"]).parent == source]
        assert {c["argv"][c["argv"].index("--policy") + 1] for c in members} == set(collector.ADAPTIVE_POLICIES)


@pytest.mark.parametrize("stage,expected", [("cpu", 6), ("pr", 6), ("ppr", 12)])
def test_skip_adaptive_keeps_existing_baseline_groups(stage, expected, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", stage, "--skip-adaptive", "--matrix", str(tmp_path / "a.mtx")))
    assert len(runner_commands(plan, "run")) == expected
    assert not plan["adaptive_policies"]
    assert all("--policy" not in c["argv"] for c in runner_commands(plan, "run"))
    assert all("adaptive_error" not in c["argv"] for c in runner_commands(plan, "summarize"))


@pytest.mark.parametrize("policy", collector.ADAPTIVE_POLICIES)
def test_optional_policy_filter_does_not_create_missing_adaptive_baseline(policy, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--policy", policy, "--matrix", str(tmp_path / "a.mtx")))
    assert len(runner_commands(plan, "run")) == 10
    assert plan["adaptive_policies"] == [policy]
    adaptive_summaries = [c for c in runner_commands(plan, "summarize") if "--baseline-probe-strategy" in c["argv"]]
    assert len(adaptive_summaries) == 2
    assert all(c["argv"][c["argv"].index("--baseline-policy") + 1] == policy for c in adaptive_summaries)


def test_quality_sweep_retains_strict_and_repeats_identical_controls(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "ppr", "--epsilons",
                                          "--matrix", str(tmp_path / "a.mtx")))
    assert plan["quality_levels"] == [1e-6, 1e-3]
    assert plan["quality_sweep"]
    runs = runner_commands(plan, "run")
    assert len(runs) == 2 * 28
    signatures = {}
    for command in runs:
        cfg = configuration(runner_parser().parse_args(command["argv"][3:]))
        epsilon = cfg.pop("epsilon_l1")
        assert collector._epsilon_label(epsilon) in Path(command["output"]).parts
        signatures.setdefault(epsilon, []).append(json.dumps(cfg, sort_keys=True))
    assert all(sorted(values) == sorted(signatures[1e-6]) for values in signatures.values())
    for command in runner_commands(plan, "summarize"):
        argv = command["argv"]
        source = Path(argv[argv.index("--input") + 1])
        quality = [part for part in source.parts if part.startswith("epsilon_")]
        assert len(quality) == 1 and quality[0] in Path(command["output"]).parts


@pytest.mark.parametrize("flags", [[], ["--save-scores"], ["--save-reference-scores"],
                                  ["--save-scores", "--save-reference-scores"]])
def test_dense_array_exports_are_independent_opt_ins(tmp_path, flags):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "ppr", *flags))
    assert plan["save_reference_scores"] == ("--save-reference-scores" in flags)
    for command in runner_commands(plan, "run"):
        args = runner_parser().parse_args(command["argv"][3:])
        assert args.save_scores == ("--save-scores" in flags)
        assert args.save_reference_scores == ("--save-reference-scores" in flags)


def test_epsilon_single_target_remains_supported_and_exclusive(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--epsilon", "2e-6"))
    assert plan["quality_levels"] == [2e-6] and not plan["quality_sweep"]
    assert all(c["epsilon_l1"] == 2e-6 for c in runner_configs(plan))
    with pytest.raises(SystemExit):
        arguments(tmp_path, "--epsilon", "1e-4", "--epsilons")


def test_nearby_distinct_tolerances_have_unique_canonical_paths(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--epsilons", "1e-6,1.0000000000000002e-6",
                                          "--matrix", str(tmp_path / "a.mtx"), "--skip-adaptive"))
    runs = runner_commands(plan, "run")
    assert len({c["output"] for c in runs}) == len(runs)
    assert collector._epsilon_label(0.000001) == collector._epsilon_label(1e-6)
    assert collector._epsilon_label(1e-6) != collector._epsilon_label(1.0000000000000002e-6)


def test_fp32_handoff_matches_final_low_precision_boundary_or_explicit_override(tmp_path):
    for extra, expected in (([], 60), (["--fp32-switch-after", "80"], 80)):
        plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--switches", "15:fp32,60:fp64",
                                              "--matrix", str(tmp_path / "a.mtx"), *extra))
        assert plan["fp32_switch_after"] == expected
        runs = [c for c in runner_commands(plan, "run") if Path(c["output"]).name in {"fp32_switch", "scaled_fp32_switch"}]
        assert len(runs) == 2
        for command in runs:
            cfg = configuration(runner_parser().parse_args(command["argv"][3:]))
            assert cfg["policy"] == {"kind": "fixed_switch", "start_precision": "fp32",
                                      "switches": [{"after_iterations": expected, "precision": "fp64"}]}


def test_cached_controls_do_not_change_legacy_full_probe_configuration(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--matrix", str(tmp_path / "a.mtx"),
                                          "--adaptive-probe-interval", "20", "--adaptive-timing-refresh-interval", "60",
                                          "--adaptive-min-gain", "0.1"))
    adaptive = [cfg["policy"] for cfg in runner_configs(plan) if cfg["policy"]["kind"].startswith("adaptive_")]
    assert {p["probe_strategy"] for p in adaptive} == {"legacy", "cached"}
    for policy in adaptive:
        if policy["probe_strategy"] == "cached":
            assert policy["probe_interval"] == 20
            assert policy["timing_refresh_interval"] == 60
            assert policy["min_gain"] == 0.1
        else:
            assert policy.get("probe_interval") is None
            assert policy.get("min_gain", 0.0) == 0.0


@pytest.mark.parametrize("variant", collector.ADAPTIVE_VARIANTS)
def test_one_adaptive_variant_does_not_create_missing_legacy_baseline(variant, tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "pr", "--matrix", str(tmp_path / "a.mtx"),
                                          "--adaptive-variants", variant))
    assert len(runner_commands(plan, "run")) == 10
    assert not any("_vs_legacy_" in c["id"] for c in runner_commands(plan, "summarize"))
