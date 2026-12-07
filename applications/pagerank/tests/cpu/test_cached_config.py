"""Reject unsafe/ambiguous cached-probe configurations at the CLI boundary."""

import pytest

from applications.pagerank.benchmark import configuration, parser
from applications.pagerank.config import load_config


def test_cached_cli_settings_survive_configuration():
    args = parser().parse_args([
        "run", "--output", "unused", "--policy", "adaptive_cost",
        "--adaptive-probe-strategy", "cached", "--adaptive-probe-interval", "10",
        "--adaptive-timing-refresh-interval", "50", "--adaptive-min-gain", "0.05",
    ])
    policy = configuration(args)["policy"]
    assert policy["probe_strategy"] == "cached"
    assert policy["probe_interval"] == 10 and policy["timing_refresh_interval"] == 50
    assert policy["min_gain"] == .05


@pytest.mark.parametrize("option", [
    {"probe_strategy": "approximate"}, {"probe_interval": 0}, {"probe_interval": 7},
    {"probe_interval": True}, {"timing_refresh_interval": 0}, {"timing_refresh_interval": True},
    {"min_gain": -1}, {"min_gain": 1}, {"min_gain": float("nan")}, {"min_gain": True},
])
def test_invalid_cached_configuration_is_rejected(option):
    with pytest.raises(ValueError):
        load_config(overrides={"policy": {"kind": "adaptive_cost", "probe_strategy": "cached", **option}})


def test_fixed_policy_rejects_probe_tuning_instead_of_ignoring_it():
    args = parser().parse_args(["run", "--output", "unused", "--adaptive-probe-strategy", "cached"])
    with pytest.raises(ValueError):
        configuration(args)
