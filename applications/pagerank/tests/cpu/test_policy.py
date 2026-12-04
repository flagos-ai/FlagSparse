import pytest

from applications.pagerank.precision_policy import FixedPolicy, FixedSwitchPolicy


def test_fixed_precision_and_schedule_boundaries():
    fixed = FixedPolicy("fp32")
    assert fixed.initial_precision == "fp32"
    assert fixed.required_precisions == ("fp32",)
    assert [fixed.precision_after(k) for k in (0, 1, 200)] == ["fp32"] * 3
    switches = [
        {"after_iterations": 10, "precision": "fp32"},
        {"after_iterations": 20, "precision": "fp64"},
    ]
    policy = FixedSwitchPolicy("fp16_fp32", switches)
    assert policy.required_precisions == ("fp16_fp32", "fp32", "fp64")
    assert [policy.precision_after(k) for k in (0, 9, 10, 19, 20, 30)] == [
        "fp16_fp32", "fp16_fp32", "fp32", "fp32", "fp64", "fp64"
    ]
    switches[0]["precision"] = "fp64"
    switches.clear()
    assert policy.precision_after(10) == "fp32"


@pytest.mark.parametrize("precision", [None, 16, "", "fp16", "float32", "FP32"])
def test_unknown_modes_rejected(precision):
    with pytest.raises(ValueError):
        FixedPolicy(precision)


@pytest.mark.parametrize("switches", [
    None, (), {},
    [{"after_iterations": 0, "precision": "fp32"}],
    [{"after_iterations": True, "precision": "fp32"}],
    [{"after_iterations": 1.5, "precision": "fp32"}],
    [{"after_iterations": 1, "precision": "unknown"}],
    [{"after_iterations": 1, "precision": "fp16_fp32"}],
    [{"after_iterations": 1}],
    [{"after_iterations": 1, "precision": "fp32", "extra": 1}],
    [{"after_iterations": 2, "precision": "fp32"}, {"after_iterations": 2, "precision": "fp64"}],
    [{"after_iterations": 2, "precision": "fp32"}, {"after_iterations": 1, "precision": "fp64"}],
    [{"after_iterations": 1, "precision": "fp32"}, {"after_iterations": 2, "precision": "fp32"}],
])
def test_bad_schedules_rejected(switches):
    with pytest.raises(ValueError):
        FixedSwitchPolicy("fp16_fp32", switches)


@pytest.mark.parametrize("iterations", [-1, True, 1.0, "2", None])
def test_iteration_argument_validation(iterations):
    for policy in (FixedPolicy("fp32"), FixedSwitchPolicy("fp32", [])):
        with pytest.raises(ValueError):
            policy.precision_after(iterations)
