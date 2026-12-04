"""Validate user configurations and command-line override combinations."""

import copy
import json

import pytest

from applications.pagerank.benchmark import configuration, parser
from applications.pagerank.config import DEFAULTS, REPO_ROOT, graph_specs, load_config, solve_config


@pytest.mark.parametrize("filename", [
    "cpu_demo.json", "pr_cpu_smoke.json", "pr_fp32_fp64.json", "pr_fixed.json",
    "ppr_spmm_fixed.json", "ppr_columnwise_spmv_fixed.json", "pr_switch.json", "ppr_switch.json",
])
def test_shipped_run_configuration_is_valid(filename):
    cfg = load_config(REPO_ROOT / "applications/pagerank/configs" / filename)
    assert graph_specs(cfg)
    assert solve_config(cfg, 4).max_iter > 0


@pytest.mark.parametrize("override", [
    {"schema_version": 2}, {"task": "unknown"}, {"alpha": 1.}, {"alpha": True},
    {"epsilon_l1": 0}, {"max_iter": 0}, {"check_every": True}, {"repeat": -1},
    {"warmup_steps": -1}, {"initial_check": "true"}, {"run_order_seed": -1},
    {"precisions": []}, {"precisions": ["fp32", "fp32"]}, {"precisions": ["float"]},
    {"batch_sizes": [1, 1]}, {"batch_sizes": [0]}, {"batch_sizes": [True]},
    {"execution": {"provider": "fake"}}, {"execution": {"algorithm": "all,auto"}},
    {"execution": {"product_mode": "spmm"}},
    {"task": "ppr", "execution": {"product_mode": "spmv"}},
    {"online_check": {"placement": "none"}}, {"online_check": {"algorithm": "all"}},
    {"scale": {"kind": "fixed", "value": 0}},
    {"policy": {"kind": "fixed", "switches": []}},
    {"policy": {"kind": "fixed_switch", "start_precision": "fp32", "switches": [
        {"after_iterations": 2, "precision": "fp64"},
        {"after_iterations": 1, "precision": "fp32"},
    ]}},
    {"personalization": {"kind": "unknown"}}, {"reference": {"epsilon_l1": -1}},
])
def test_invalid_configuration_is_rejected(override):
    with pytest.raises(ValueError):
        load_config(overrides=override)


@pytest.mark.parametrize("payload", [[1, 2], {"epsilon_typo": 1e-6}])
def test_malformed_or_unknown_json_fields_are_rejected(tmp_path, payload):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_nested_overrides_preserve_defaults_and_do_not_mutate_source():
    before = copy.deepcopy(DEFAULTS)
    cfg = load_config(overrides={"task": "ppr", "execution": {"provider": "torch"}, "scale": {"kind": "n"}})
    assert cfg["execution"]["product_mode"] == "spmm"
    assert cfg["execution"]["algorithm"] == "auto"
    assert solve_config(cfg, 17).scale == 17.
    cfg["precisions"].append("fp16_fp32")
    assert DEFAULTS == before


def test_cli_infers_ppr_and_cpu_and_parses_switch_schedule(tmp_path):
    args = parser().parse_args([
        "run", "--synthetic", "tiny4", "--backend", "torch", "--operator", "columnwise_spmv",
        "--batch-sizes", "1,3", "--personalization", "random", "--precisions", "fp32,fp64",
        "--start-precision", "fp32", "--switches", "2:fp64", "--scale", "n", "--output", str(tmp_path / "run"),
    ])
    cfg = configuration(args)
    assert cfg["task"] == "ppr" and cfg["execution"]["device"] == "cpu"
    assert cfg["execution"]["product_mode"] == "columnwise_spmv"
    assert cfg["batch_sizes"] == [1, 3]
    assert cfg["policy"]["switches"] == [{"after_iterations": 2, "precision": "fp64"}]
    assert cfg["personalization"]["kind"] == "random"


@pytest.mark.parametrize("options", [
    ["--synthetic", "tiny4", "--matrix", "some.mtx"],
    ["--start-precision", "fp32"], ["--switches", "2:fp64"],
    ["--orientation", "row_to_col"], ["--weighted"],
])
def test_incompatible_cli_options_are_rejected(tmp_path, options):
    args = parser().parse_args(["run", *options, "--output", str(tmp_path / "run")])
    with pytest.raises(ValueError):
        configuration(args)


def test_manifest_selection_rejects_missing_and_duplicate_ids(tmp_path):
    path = tmp_path / "graphs.json"
    path.write_text(json.dumps({"graphs": [{"id": "tiny", "synthetic": "tiny4"}]}), encoding="utf-8")
    cfg = load_config(overrides={"manifest": str(path), "graph_ids": ["tiny"]})
    assert graph_specs(cfg) == [{"id": "tiny", "synthetic": "tiny4"}]
    cfg["graph_ids"] = ["missing"]
    with pytest.raises(ValueError, match="missing"):
        graph_specs(cfg)
    path.write_text(json.dumps({"graphs": [{"id": "same"}, {"id": "same"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        graph_specs(cfg)

