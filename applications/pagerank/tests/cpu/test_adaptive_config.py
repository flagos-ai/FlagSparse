"""Reject ambiguous adaptive experiments before any runtime is initialized."""

import json

import pytest

from applications.pagerank.benchmark import configuration, parser
from applications.pagerank.config import load_config


def cli(*options):
    return configuration(parser().parse_args(["run", "--output", "unused", *options]))


@pytest.mark.parametrize("kind", ["adaptive_error", "adaptive_cost"])
def test_adaptive_cli_freezes_explicit_numeric_policy(kind):
    cfg = cli("--policy", kind, "--adaptive-candidates", "fp32,fp64", "--adaptive-theta", "0.02",
              "--adaptive-probe-repeats", "3", "--adaptive-horizon", "4")
    assert cfg["policy"] == dict(kind=kind, candidates=["fp32", "fp64"], theta=.02,
                                 probe_repeats=3, horizon=4, probe_strategy="legacy",
                                 probe_interval=None, timing_refresh_interval=50, min_gain=0.0)
    assert cfg["initial_check"] is True


@pytest.mark.parametrize("options", [
    ["--adaptive-candidates", "fp32"], ["--adaptive-candidates", "fp32,fp32,fp64"],
    ["--adaptive-theta", "0"], ["--adaptive-theta", "1"], ["--adaptive-theta", "nan"],
    ["--adaptive-probe-repeats", "0"], ["--adaptive-horizon", "0"], ["--no-initial-check"],
    ["--precisions", "fp32,fp64"], ["--start-precision", "fp32", "--switches", "10:fp64"],
])
def test_invalid_adaptive_protocol_is_rejected(options):
    with pytest.raises(ValueError):
        cli("--policy", "adaptive_cost", *options)


def test_adaptive_parameters_cannot_silently_modify_a_fixed_policy():
    with pytest.raises(ValueError):
        cli("--adaptive-theta", "0.2")
    with pytest.raises(ValueError):
        cli("--policy", "fixed_switch", "--start-precision", "fp32", "--switches", "10:fp64",
            "--adaptive-theta", "0.2")


def test_cli_policy_replacement_does_not_inherit_a_stale_schedule(tmp_path):
    path = tmp_path / "switch.json"
    path.write_text(json.dumps({"policy": {"kind": "fixed_switch", "start_precision": "fp32",
                                          "switches": [{"after_iterations": 10, "precision": "fp64"}]}}))
    cfg = cli("--config", str(path), "--policy", "adaptive_cost")
    assert cfg["policy"]["kind"] == "adaptive_cost"
    assert "switches" not in cfg["policy"]
    assert cfg["policy"]["theta"] == .05
    path.write_text(json.dumps({"policy": cfg["policy"]}))
    assert cli("--config", str(path), "--policy", "fixed")["policy"] == {"kind": "fixed"}
    assert cli("--config", str(path), "--adaptive-theta", ".1")["policy"]["theta"] == .1


@pytest.mark.parametrize("field,value", [("theta", True), ("probe_repeats", True), ("horizon", True)])
def test_json_boolean_is_not_a_numeric_adaptive_parameter(field, value):
    with pytest.raises(ValueError):
        load_config(overrides={"policy": {"kind": "adaptive_cost", field: value}})


def test_smoke_does_not_pretend_to_run_an_adaptive_solver():
    with pytest.raises(ValueError, match="full run"):
        configuration(parser().parse_args(["smoke", "--policy", "adaptive_error", "--output", "unused"]))
