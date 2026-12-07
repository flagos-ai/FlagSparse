"""Fresh-error guards and timing-cache savings, using CPU-only products."""
import math

import pytest

torch = pytest.importorskip("torch")

from applications.pagerank import adaptive
from applications.pagerank.adaptive import probe_checkpoint, select_candidate
from applications.pagerank.checkers import TorchResidualChecker
from applications.pagerank.models import PRECISIONS, SolveConfig
from applications.pagerank.pagerank import solve
from applications.pagerank.precision_policy import AdaptivePolicy
from applications.pagerank.tests.solver_cpu.test_adaptive_solver import fixture, SimulatedProduct

pytestmark = pytest.mark.solver_cpu


def probe_fixture(*, repeats=2, refresh=50, batch=None):
    _, _, _, v, d, modes, checker = fixture(batch=batch, names=("fp32", "fp64"))
    policy = AdaptivePolicy(candidates=list(modes), probe_strategy="cached",
                            probe_repeats=repeats, timing_refresh_interval=refresh)
    args = dict(state=v, current_precision="fp64", modes=modes, checker=checker,
                policy=policy, dangling=d, config=SolveConfig(max_iter=200),
                rho_l1_by_column=(1.,) * (batch or 1), timing_cache={})
    return args


@pytest.mark.parametrize("field,value", [
    ("probe_strategy", "unknown"), ("probe_interval", 0), ("probe_interval", True),
    ("probe_interval", 2.5), ("probe_interval", 5), ("timing_refresh_interval", 0),
    ("timing_refresh_interval", True), ("min_gain", -0.01),
    ("min_gain", 1), ("min_gain", math.nan), ("min_gain", True),
])
def test_cached_policy_validates_new_fields(field, value):
    with pytest.raises(ValueError):
        AdaptivePolicy(**{field: value})


def test_cached_reuses_timing_but_not_errors_or_trial_iterates():
    args = probe_fixture()
    before = args["state"].clone()
    first = probe_checkpoint(**args, iterations=0)
    second = probe_checkpoint(**args, iterations=5)
    assert first["probe_step_count"] == first["timed_probe_step_count"] == 4
    assert second["probe_step_count"] == 2 and second["timed_probe_step_count"] == 0
    assert all(r["step_timing_source"] == "cached" for r in second["candidates"])
    assert second["selected_precision"] == "fp32"
    # Timing remains reusable, but changed numeric behavior must be caught now.
    args["modes"]["fp32"].product.matrix.add_(1)
    third = probe_checkpoint(**args, iterations=10)
    assert third["timed_probe_step_count"] == 0
    assert third["candidates"][0]["reject_reason"] == "error_budget"
    assert third["selected_precision"] == "fp64"
    assert torch.equal(args["state"], before)


def test_current_only_guard_escalates_immediately_when_fresh_error_is_invalid():
    args = probe_fixture()
    probe_checkpoint(**args, iterations=0)
    args.update(current_precision="fp32", state=args["state"].float())
    guard = probe_checkpoint(**args, iterations=5, full_search=False)
    assert guard["probe_scope"] == "current_only" and guard["probe_step_count"] == 1
    assert [r["precision"] for r in guard["candidates"]] == ["fp32"]
    assert guard["selected_precision"] == "fp32"
    args["modes"]["fp32"].product.matrix.add_(1)
    emergency = probe_checkpoint(**args, iterations=10, full_search=False)
    assert emergency["probe_scope"] == "guard_escalated"
    assert emergency["selected_precision"] == "fp64"
    assert [r["precision"] for r in emergency["candidates"]] == ["fp32", "fp64"]
    assert len(emergency["candidates"][0]["eta_samples_l1_by_column"]) == 1


def test_cache_refreshes_on_completed_iteration_age():
    args = probe_fixture(refresh=10)
    first = probe_checkpoint(**args, iterations=0)
    before_expiry = probe_checkpoint(**args, iterations=9)
    expired = probe_checkpoint(**args, iterations=10)
    assert first["timed_probe_step_count"] == expired["timed_probe_step_count"] == 4
    assert before_expiry["timed_probe_step_count"] == 0
    assert all(r["step_timing_iteration"] == 10 for r in expired["candidates"])


def test_switch_cost_cache_is_directional_and_current_cost_always_zero():
    args = probe_fixture()
    probe_checkpoint(**args, iterations=0)
    args.update(current_precision="fp32", state=args["state"].float())
    reverse = probe_checkpoint(**args, iterations=5)
    low, high = reverse["candidates"]
    assert low["switch_estimate_ms"] == 0
    assert low["switch_timing_source"] == "current_no_switch"
    assert high["step_timing_source"] == "cached"
    assert high["switch_timing_source"] == "measured"
    assert high["switch_timing_iteration"] == 5
    again = probe_checkpoint(**args, iterations=10)
    assert again["candidates"][1]["switch_timing_source"] == "cached"
    assert ("switch", "fp64", "fp32") in args["timing_cache"]
    assert ("switch", "fp32", "fp64") in args["timing_cache"]


def test_minimum_gain_never_retains_an_infeasible_current_mode():
    policy = AdaptivePolicy(kind="adaptive_cost", min_gain=.05)
    rows = [dict(precision="fp32", feasible=True, cost_ms_per_iteration=.994),
            dict(precision="fp64", feasible=True, cost_ms_per_iteration=1.)]
    assert select_candidate(policy, rows, "fp64") == (
        "fp64", False, "current_feasible_below_min_gain")
    rows[1]["feasible"] = False
    assert select_candidate(policy, rows, "fp64")[0] == "fp32"
    rows[1]["feasible"] = True
    rows[0]["cost_ms_per_iteration"] = .9
    assert select_candidate(policy, rows, "fp64")[0] == "fp32"


@pytest.mark.parametrize("backend", ["cpu", "tensor"])
@pytest.mark.parametrize("batch", [None, 3])
def test_combined_check_uses_one_product_and_returns_owned_original_map(backend, batch):
    _, _, matrix, v, d, _, cpu = fixture(batch=batch, names=("fp64",))
    product = SimulatedProduct(matrix, PRECISIONS["fp64"])
    checker = cpu if backend == "cpu" else TorchResidualChecker(product, v, d, .85)
    state = v.float() * 1024
    observation, reference = checker.evaluate_with_reference(state, scale=1024)
    if backend == "tensor":
        assert product.calls == 1
    expected = checker.reference_step(state, scale=1024)
    assert observation == checker.evaluate(state, scale=1024)
    torch.testing.assert_close(reference, expected, rtol=0, atol=2e-16)
    snapshot = reference.clone()
    checker.evaluate_with_reference(state.roll(1, dims=0), scale=1024)
    assert torch.equal(reference, snapshot)
    reference.zero_()
    _, again = checker.evaluate_with_reference(state, scale=1024)
    torch.testing.assert_close(again, expected, rtol=0, atol=2e-16)


def test_reused_reference_is_checked_for_aliasing_and_nonfinite_columns():
    args = probe_fixture(batch=2)
    with pytest.raises(RuntimeError, match="independent storage"):
        probe_checkpoint(**args, iterations=0, reference=args["state"])
    ref = args["checker"].reference_step(args["state"], scale=1)
    ref[:, 1] = math.nan
    result = probe_checkpoint(**args, iterations=0, reference=ref)
    assert result["reference_reused"] and result["fallback"]
    assert all(r["feasible_by_column"] == [True, False] for r in result["candidates"])


def test_cached_ppr_guard_cannot_hide_a_strict_column():
    args = probe_fixture(batch=2)
    probe_checkpoint(**args, iterations=0)
    args.update(current_precision="fp32", state=args["state"].float(), rho_l1_by_column=(1., 1e-12))
    result = probe_checkpoint(**args, iterations=5, full_search=False)
    assert result["probe_scope"] == "guard_escalated"
    assert result["candidates"][0]["feasible_by_column"] == [True, False]
    assert result["selected_precision"] == "fp64"


@pytest.mark.parametrize("batch", [None, 3])
@pytest.mark.parametrize("kind", ["adaptive_error", "adaptive_cost"])
def test_cached_solver_meets_strict_quality_with_fewer_probes_and_fresh_caches(batch, kind):
    _, _, _, v, d, modes, checker = fixture(batch=batch)
    cfg = SolveConfig(epsilon_l1=1e-10, max_iter=250, check_every=5)
    old = solve(initial_state=v, dangling=d, modes=modes, checker=checker,
                policy=AdaptivePolicy(kind=kind, candidates=list(modes)), config=cfg)
    policy = AdaptivePolicy(kind=kind, candidates=list(modes), probe_strategy="cached",
                            probe_interval=20, timing_refresh_interval=50, min_gain=.05)
    new = solve(initial_state=v, dangling=d, modes=modes, checker=checker, policy=policy, config=cfg)
    assert old.status == new.status == "PASS"
    assert new.trace[-1]["max_rho_l1"] <= .15e-10
    assert all(d["reference_reused"] for d in new.decisions)
    assert any(d["probe_scope"] == "current_only" for d in new.decisions)
    assert sum(d["probe_step_count"] for d in new.decisions) < sum(d["probe_step_count"] for d in old.decisions)
    for decision in new.decisions:
        selected = next(r for r in decision["candidates"] if r["precision"] == decision["selected_precision"])
        assert decision["fallback"] or selected["feasible"]
    again = solve(initial_state=v, dangling=d, modes=modes, checker=checker, policy=policy, config=cfg)
    assert again.decisions[0]["timed_probe_step_count"] == len(modes) * policy.probe_repeats
    assert all(r["step_timing_iteration"] == 0 for r in again.decisions[0]["candidates"])


def test_cached_solver_falls_back_to_compatible_checker_without_combined_method():
    _, _, _, v, d, modes, checker = fixture(names=("fp32", "fp64"))
    class Compatible:
        evaluate = checker.evaluate
        reference_step = checker.reference_step
    result = solve(initial_state=v, dangling=d, modes=modes, checker=Compatible(),
                   policy=AdaptivePolicy(candidates=list(modes), probe_strategy="cached", probe_interval=10),
                   config=SolveConfig(epsilon_l1=1e-10, max_iter=250))
    assert result.status == "PASS"
    assert all(not d["reference_reused"] for d in result.decisions)


def test_nonperiodic_probe_interval_is_rejected_without_changing_check_protocol():
    _, _, _, v, d, modes, checker = fixture()
    with pytest.raises(ValueError, match="multiple of check_every"):
        solve(initial_state=v, dangling=d, modes=modes, checker=checker,
              policy=AdaptivePolicy(candidates=list(modes), probe_strategy="cached", probe_interval=7),
              config=SolveConfig(check_every=5))
