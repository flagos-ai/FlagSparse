"""Collector policy and subprocess tests; never initialize a GPU."""

import json
from pathlib import Path
import subprocess
import sys
import zipfile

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
    assert all(c["stage"] == "cpu" for c in plan["commands"])
    cfgs = runner_configs(plan)
    assert {c["execution"]["product_mode"] for c in cfgs} == {"spmv", "spmm", "columnwise_spmv"}
    assert all(c["graph"]["synthetic"] == "tiny4" for c in cfgs)
    assert all(c["execution"]["provider"] == "torch" for c in cfgs)
    assert all(c["online_check"]["placement"] == "cpu" for c in cfgs)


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
    assert len(cfgs) == 4
    assert cfgs[0]["precisions"] == list(collector.PRECISIONS)
    assert cfgs[1]["precisions"] == list(collector.LOW_PRECISIONS)
    assert cfgs[1]["scale"] == {"kind": "fixed", "value": 1024.0}
    assert cfgs[2]["policy"]["kind"] == cfgs[3]["policy"]["kind"] == "fixed_switch"
    assert all(c["execution"]["algorithm"] == "legacy_segbin" for c in cfgs)
    assert all(c["online_check"]["algorithm"] == "legacy_segbin" for c in cfgs)


def test_ppr_paired_queries_checker_and_explicit_baselines(tmp_path):
    plan = collector.build_plan(arguments(tmp_path, "--stage", "ppr", "--matrix", str(tmp_path / "a.mtx"),
                                          "--batch-sizes", "1,8,7,33", "--seed", "7", "--scale", "n"))
    cfgs = runner_configs(plan)
    assert len(cfgs) == 8
    for left, right in zip(cfgs[:4], cfgs[4:]):
        for key in ("graph", "personalization", "initialization", "run_order_seed", "batch_sizes", "online_check", "policy", "scale"):
            assert left[key] == right[key]
        assert left["execution"]["product_mode"] == "spmm"
        assert right["execution"]["product_mode"] == "columnwise_spmv"
        assert left["online_check"]["algorithm"] == "csr_row_panel"
    summaries = [runner_parser().parse_args(c["argv"][3:]) for c in runner_commands(plan, "summarize")]
    assert {(s.baseline_mode, s.baseline_alg, s.baseline_precision) for s in summaries} == {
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
])
def test_invalid_protocol_is_rejected_before_execution(flags, tmp_path):
    with pytest.raises(ValueError):
        collector.build_plan(arguments(tmp_path, *flags))


def test_output_inside_application_is_rejected(tmp_path):
    args = collector.parser().parse_args(["--output", str(collector.APP_ROOT / "accidental_results")])
    with pytest.raises(ValueError, match="outside applications"):
        collector.build_plan(args)


def test_dry_run_writes_argv_and_archive_without_spawning(tmp_path, monkeypatch):
    monkeypatch.setattr(collector.subprocess, "run", lambda *a, **k: pytest.fail("dry-run spawned a process"))
    assert collector.main(["--stage", "ppr", "--output", str(tmp_path / "bundle"), "--dry-run"]) == 0
    out = tmp_path / "bundle"
    plan = json.loads((out / "commands.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert plan["commands"][0]["argv"] and manifest["status"] == "PLANNED"
    assert all(c["exit_code"] is None for c in manifest["commands"])
    with zipfile.ZipFile(out / "bundle.zip") as archive:
        names = archive.namelist()
        assert "commands.json" in names and "bundle_manifest.json" in names
        assert "bundle.zip" not in names and not any(n.endswith(".mtx") for n in names)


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


def test_failure_continues_captures_both_streams_and_archives(tmp_path, monkeypatch):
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
    with zipfile.ZipFile(out / "bundle.zip") as archive:
        assert "logs/failure.log" in archive.namelist() and "commands/next.json" in archive.namelist()


def test_no_archive_option(tmp_path, monkeypatch):
    monkeypatch.setattr(collector, "build_plan", lambda args: dict(output=str(tmp_path / "bundle"), sources=[], notes=[], commands=[]))
    assert collector.collect(arguments(tmp_path, "--no-archive")) == 0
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


def test_archive_does_not_traverse_link_entries(tmp_path, monkeypatch):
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
    with zipfile.ZipFile(collector.archive_bundle(out)) as archive:
        assert archive.namelist() == ["safe.txt"]


def test_environment_inventory_does_not_import_torch_or_read_secrets(monkeypatch):
    monkeypatch.setenv("COLLECTOR_TEST_SECRET", "must-not-be-copied")
    inventory = collector.environment_inventory()
    assert "must-not-be-copied" not in json.dumps(inventory)
    assert inventory["gpu_runtime_probed"] is False
    assert {"torch", "triton", "flagtree"} <= set(inventory["packages"])
