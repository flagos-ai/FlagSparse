import math

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy.sparse")

from applications.pagerank.checkers import CPUResidualChecker, TorchResidualChecker
from applications.pagerank.models import GraphCSR, QueryBatch

pytestmark = pytest.mark.solver_cpu


class DenseFP64:
    def __init__(self, matrix):
        self.matrix = torch.as_tensor(matrix, dtype=torch.float64)

    def apply(self, rhs, *, out):
        assert rhs.dtype == out.dtype == torch.float64
        out.copy_(self.matrix @ rhs)
        return out


def problem(batch=None):
    matrix = np.array([[0, 0, 1, 0], [0.5, 0, 0, 0], [0.5, 1, 0, 0], [0, 0, 0, 0]])
    dangling = np.array([False, False, False, True])
    v = np.array([0.1, 0.2, 0.3, 0.4])
    state = np.array([0.4, 0.3, 0.2, 0.1])
    if batch:
        v = np.stack([np.roll(v, i % 4) for i in range(batch)], axis=1)
        state = np.stack([np.roll(state, (2 * i) % 4) for i in range(batch)], axis=1)
    graph = GraphCSR(4, sp.csr_matrix(matrix), dangling, "test-graph")
    queries = QueryBatch(v, state, [str(i) for i in range(batch or 1)], "test-queries")
    return graph, queries


@pytest.mark.parametrize("batch", [None, 1, 3, 7])
@pytest.mark.parametrize("scale", [1.0, 1024.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_and_tensor_checkers_agree_preserve_inputs_and_use_probability_units(batch, scale, dtype):
    graph, queries = problem(batch)
    state = torch.tensor(queries.initial64, dtype=dtype) * scale
    v = torch.tensor(queries.V64, dtype=torch.float64)
    dangling = torch.tensor(graph.dangling)
    state_before, v_before, d_before = state.clone(), v.clone(), dangling.clone()
    cpu = CPUResidualChecker(graph, queries, 0.85)
    device = TorchResidualChecker(DenseFP64(graph.P64.toarray()), v, dangling, 0.85)
    expected = cpu.evaluate(state, scale=scale)
    actual = device.evaluate(state, scale=scale)
    assert expected.finite and actual.finite
    assert actual.rho_l1_by_column == pytest.approx(expected.rho_l1_by_column, rel=1e-12, abs=1e-15)
    assert actual.max_rho_l1 == pytest.approx(expected.max_rho_l1, rel=1e-12, abs=1e-15)
    assert torch.equal(state, state_before)
    assert torch.equal(v, v_before) and torch.equal(dangling, d_before)
    # A second call must read the new input, not the prior checked iterate.
    changed = state.roll(1, dims=0)
    second = device.evaluate(changed, scale=scale)
    assert second.rho_l1_by_column == pytest.approx(cpu.evaluate(changed, scale=scale).rho_l1_by_column)


def test_nonfinite_is_reported_per_query_without_poisoning_other_columns():
    graph, queries = problem(3)
    state = torch.tensor(queries.initial64)
    state[1, 1] = math.nan
    cpu = CPUResidualChecker(graph, queries, 0.85)
    device = TorchResidualChecker(DenseFP64(graph.P64.toarray()), torch.tensor(queries.V64),
                                  torch.tensor(graph.dangling), 0.85)
    for checker in (cpu, device):
        observation = checker.evaluate(state, scale=1.0)
        assert not observation.finite and math.isinf(observation.max_rho_l1)
        assert math.isinf(observation.rho_l1_by_column[1])
        assert math.isfinite(observation.rho_l1_by_column[0])
        assert math.isfinite(observation.rho_l1_by_column[2])


def test_all_dangling_checker_uses_each_personalization_column():
    graph, queries = problem(3)
    graph.P64 = sp.csr_matrix((4, 4), dtype=np.float64)
    graph.dangling[:] = True
    device = TorchResidualChecker(DenseFP64(graph.P64.toarray()), torch.tensor(queries.V64),
                                  torch.tensor(graph.dangling), 0.85)
    assert device.evaluate(torch.tensor(queries.V64), scale=1).max_rho_l1 < 1e-15


def test_cpu_checker_detaches_tensor_and_also_accepts_numpy():
    graph, queries = problem()
    checker = CPUResidualChecker(graph, queries, 0.85)
    state = torch.tensor(queries.initial64, requires_grad=True)
    tensor_observation = checker.evaluate(state, scale=1)
    assert tensor_observation == checker.evaluate(queries.initial64, scale=1)
    assert state.requires_grad and state.grad is None
    with pytest.raises(ValueError, match="real"):
        checker.evaluate(state.to(torch.complex128) + 1j, scale=1)


def test_torch_checker_rejects_incorrect_reference_precision_and_shape():
    graph, queries = problem()
    product = DenseFP64(graph.P64.toarray())
    dangling = torch.tensor(graph.dangling)
    with pytest.raises(ValueError, match="FP64"):
        TorchResidualChecker(product, torch.tensor(queries.V64).float(), dangling, 0.85)
    checker = TorchResidualChecker(product, torch.tensor(queries.V64), dangling, 0.85)
    with pytest.raises(ValueError, match="shape/device"):
        checker.evaluate(torch.ones((4, 1)), scale=1)
    with pytest.raises(ValueError, match="scale"):
        checker.evaluate(torch.ones(4), scale=0)


def test_torch_checker_freezes_v_and_dangling_not_solver_workspaces():
    graph, queries = problem()
    v = torch.tensor(queries.V64)
    dangling = torch.tensor(graph.dangling)
    checker = TorchResidualChecker(DenseFP64(graph.P64.toarray()), v, dangling, 0.85)
    state = torch.tensor(queries.initial64)
    before = checker.evaluate(state, scale=1)
    v.zero_()
    dangling.logical_not_()
    assert checker.evaluate(state, scale=1) == before
