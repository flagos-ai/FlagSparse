"""Numerical adaptive contracts with explicit CPU-only simulated products."""

import copy
import math

import pytest

torch = pytest.importorskip("torch")

from applications.pagerank.adaptive import probe_checkpoint, select_candidate
from applications.pagerank.checkers import CPUResidualChecker, TorchResidualChecker
from applications.pagerank.graph_loader import load_graph
from applications.pagerank.inputs import make_queries
from applications.pagerank.models import Mode, PRECISIONS, SolveConfig
from applications.pagerank.pagerank import solve
from applications.pagerank.precision_policy import AdaptivePolicy, FixedPolicy

pytestmark = pytest.mark.solver_cpu


class SimulatedProduct:
    """Quantized inputs, FP32 accumulation for halfs; not a GPU capability claim."""
    def __init__(self, matrix, spec):
        self.matrix = matrix.to(getattr(torch, spec.storage_dtype))
        self.calls = 0

    def apply(self, rhs, *, out):
        self.calls += 1
        dtype = torch.float64 if rhs.dtype == torch.float64 else torch.float32
        out.copy_(self.matrix.to(dtype) @ rhs.to(dtype))
        return out


def fixture(batch=None, names=("fp16_fp32", "fp32", "fp64")):
    graph = load_graph({"synthetic": "tiny4"})
    query = make_queries(graph, task="pr" if batch is None else "ppr", batch_size=batch or 1,
                         personalization="uniform" if batch is None else "random", seed=11)
    matrix = torch.tensor(graph.P64.toarray(), dtype=torch.float64)
    v = torch.tensor(query.V64.copy(), dtype=torch.float64)
    d = torch.tensor(graph.dangling.copy(), dtype=torch.bool)
    modes = {}
    for name in names:
        spec = PRECISIONS[name]
        modes[name] = Mode(spec, SimulatedProduct(matrix, spec),
                           torch.empty(v.shape, dtype=getattr(torch, spec.storage_dtype)),
                           torch.empty(v.shape, dtype=getattr(torch, spec.output_dtype)),
                           v.to(getattr(torch, spec.state_dtype)).clone())
    return graph, query, matrix, v, d, modes, CPUResidualChecker(graph, query, .85)


def test_half_error_floor_is_resolved_by_observed_adaptive_upgrade():
    _, _, _, v, d, modes, checker = fixture()
    before = v.clone()
    cfg = SolveConfig(epsilon_l1=1e-10, max_iter=250, check_every=5)
    fixed = solve(initial_state=v, dangling=d, modes={"fp16_fp32": modes["fp16_fp32"]},
                  checker=checker, policy=FixedPolicy("fp16_fp32"), config=cfg)
    policy = AdaptivePolicy(candidates=list(modes), probe_repeats=1)
    result = solve(initial_state=v, dangling=d, modes=modes, checker=checker, policy=policy, config=cfg)
    assert fixed.status == "MAX_ITER" and result.status == "PASS"
    assert result.decisions[0]["selected_precision"] == "fp16_fp32"
    assert any(s["to"] == "fp64" for s in result.switches)
    assert result.trace[-1]["max_rho_l1"] <= .15e-10
    assert torch.equal(v, before)
    again = solve(initial_state=v, dangling=d, modes=modes, checker=checker, policy=policy, config=cfg)
    assert again.iterations == result.iterations
    assert [x["selected_precision"] for x in again.decisions] == [x["selected_precision"] for x in result.decisions]
    torch.testing.assert_close(again.scores, result.scores, rtol=0, atol=0)


def test_probe_does_not_advance_or_mutate_the_accepted_state():
    _, _, matrix, v, d, modes, checker = fixture(names=("fp32", "fp64"))
    cfg = SolveConfig(max_iter=1, epsilon_l1=1e-14)
    result = solve(initial_state=v, dangling=d, modes=modes, checker=checker,
                   policy=AdaptivePolicy(candidates=list(modes), probe_repeats=3), config=cfg)
    expected = .85 * (matrix.float() @ v.float()) + v.float() * (.85*v.float()[d].sum() + .15)
    assert result.iterations == 1 and len(result.decisions) == 1
    assert modes["fp32"].product.calls == 4  # three same-state probes + one accepted step
    assert modes["fp64"].product.calls == 3
    torch.testing.assert_close(result.scores, expected.double(), rtol=0, atol=0)


def test_a_strict_ppr_column_cannot_be_hidden_by_a_loose_column():
    _, _, _, v, d, modes, checker = fixture(batch=2, names=("fp32", "fp64"))
    report = probe_checkpoint(state=v.clone(), current_precision="fp64", modes=modes, checker=checker,
                              policy=AdaptivePolicy(candidates=list(modes), probe_repeats=1), dangling=d,
                              config=SolveConfig(), iterations=0, rho_l1_by_column=(1., 1e-12))
    low = report["candidates"][0]
    assert low["feasible_by_column"] == [True, False]
    assert not low["feasible"] and report["selected_precision"] == "fp64"


def test_scaled_probes_use_original_probability_error_units():
    _, _, _, v, d, modes, checker = fixture(batch=2, names=("fp32", "fp64"))
    reports = []
    for scale in (1., 1024.):
        state = v.clone() * scale
        before = state.clone()
        reports.append(probe_checkpoint(state=state, current_precision="fp64", modes=modes, checker=checker,
                       policy=AdaptivePolicy(candidates=list(modes), probe_repeats=2), dangling=d,
                       config=SolveConfig(scale=scale), iterations=0, rho_l1_by_column=(.1, .2)))
        assert torch.equal(state, before)
    for a, b in zip(reports[0]["candidates"], reports[1]["candidates"]):
        assert a["eta_l1_by_column"] == pytest.approx(b["eta_l1_by_column"], rel=0, abs=1e-15)
        assert a["feasible"] == b["feasible"]


def test_nonfinite_trial_is_rejected_without_poisoning_the_state():
    _, _, _, v, d, modes, checker = fixture()
    state = v.clone() * 1e6
    before = state.clone()
    report = probe_checkpoint(state=state, current_precision="fp64", modes=modes, checker=checker,
                              policy=AdaptivePolicy(candidates=list(modes), probe_repeats=1), dangling=d,
                              config=SolveConfig(scale=1e6), iterations=0, rho_l1_by_column=(1.,))
    assert report["candidates"][0]["reject_reason"] == "nonfinite"
    assert report["selected_precision"] != "fp16_fp32"
    assert torch.equal(state, before) and torch.isfinite(state).all()


def test_switch_amortization_changes_selection_and_invalid_fast_mode_is_excluded():
    policy = AdaptivePolicy(kind="adaptive_cost", candidates=["fp16_fp32", "fp32", "fp64"])
    def reports(horizon):
        return [dict(precision="fp16_fp32", feasible=False, cost_ms_per_iteration=.001),
                dict(precision="fp32", feasible=True, cost_ms_per_iteration=1 + 12/horizon),
                dict(precision="fp64", feasible=True, cost_ms_per_iteration=2)]
    assert select_candidate(policy, reports(5), "fp64")[0] == "fp64"
    assert select_candidate(policy, reports(20), "fp64")[0] == "fp32"
    equal = reports(12)
    assert select_candidate(policy, equal, "fp64")[0] == "fp64"
    error = AdaptivePolicy(kind="adaptive_error", candidates=list(policy.candidates))
    assert select_candidate(error, reports(5), "fp64")[0] == "fp32"
    invalid = copy.deepcopy(equal)
    for item in invalid:
        item["feasible"] = False
    name, fallback, reason = select_candidate(policy, invalid, "fp32")
    assert name == "fp64" and fallback and "no_feasible" in reason


def test_cost_samples_include_state_switch_but_do_not_charge_it_each_step(monkeypatch):
    from applications.pagerank import adaptive
    _, _, _, v, d, modes, checker = fixture(names=("fp32", "fp64"))
    values = iter([12., 1., 2.])  # fp64->fp32 conversion, fp32 step, fp64 step
    monkeypatch.setattr(adaptive, "measure_ms", lambda action, device: (action(), next(values)))
    report = probe_checkpoint(state=v, current_precision="fp64", modes=modes, checker=checker,
                              policy=AdaptivePolicy(kind="adaptive_cost", candidates=list(modes), probe_repeats=1),
                              dangling=d, config=SolveConfig(check_every=5), iterations=0, rho_l1_by_column=(1.,))
    low, high = report["candidates"]
    assert low["step_ms"] == 1 and low["switch_estimate_ms"] == 12
    assert low["cost_ms_per_iteration"] == pytest.approx(3.4)
    assert high["switch_estimate_ms"] == 0 and report["selected_precision"] == "fp64"


def test_fp64_reference_step_keeps_original_data_and_owns_its_result():
    graph, query, matrix, v, d, modes, cpu = fixture(batch=2, names=("fp64",))
    device = TorchResidualChecker(SimulatedProduct(matrix, PRECISIONS["fp64"]), v, d, .85)
    state = v * 1024
    expected = .85*(matrix @ v) + v*(.85*v[d].sum(dim=0) + .15)
    for checker in (cpu, device):
        actual = checker.reference_step(state, scale=1024)
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-16)
        snapshot = actual.clone()
        checker.evaluate(state * .5, scale=1024)
        assert torch.equal(actual, snapshot)
        actual.zero_()
        again = checker.reference_step(state, scale=1024)
        torch.testing.assert_close(again, expected, rtol=0, atol=2e-16)
    assert torch.equal(state, v*1024)


def test_probe_kernel_exception_is_not_disguised_as_unavailable_precision():
    _, _, _, v, d, modes, checker = fixture(names=("fp32", "fp64"))
    class Broken:
        def apply(self, rhs, *, out):
            raise RuntimeError("compiler or execution failure")
    modes["fp32"].product = Broken()
    events = []
    with pytest.raises(RuntimeError, match="execution failure") as caught:
        solve(initial_state=v, dangling=d, modes=modes, checker=checker,
              policy=AdaptivePolicy(candidates=list(modes)), config=SolveConfig(),
              event_sink=lambda kind, value: events.append((kind, value)))
    assert events[0][0] == "checkpoint" and events[0][1]["iteration"] == 0
    if hasattr(caught.value, "__notes__"):
        assert any("candidate=fp32" in note for note in caught.value.__notes__)
