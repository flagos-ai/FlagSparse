"""Run the real solver with independent CPU tensor products and checkers."""

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from applications.pagerank.columnwise_product import ColumnwiseProduct
from applications.pagerank.interfaces import ResidualObservation
from applications.pagerank.models import Mode, PRECISIONS, SolveConfig
from applications.pagerank.pagerank import solve
from applications.pagerank.precision_policy import FixedPolicy, FixedSwitchPolicy

pytestmark = pytest.mark.solver_cpu


class DenseProduct:
    def __init__(self, matrix, spec):
        self.matrix = matrix.to(getattr(torch, spec.storage_dtype))
        self.calls = []

    def apply(self, rhs, *, out):
        self.calls.append(rhs.clone())
        dtype = torch.float32 if rhs.dtype in (torch.float16, torch.bfloat16) else rhs.dtype
        out.copy_(self.matrix.to(dtype) @ rhs.to(dtype))
        return out


class OriginalChecker:
    def __init__(self, matrix, dangling, personalization, alpha=0.85):
        self.matrix = matrix.double()
        self.dangling = dangling
        self.personalization = personalization.double()
        self.alpha = alpha

    def evaluate(self, state, *, scale):
        r = state.double() / scale
        mass = r[self.dangling].sum(dim=0)
        target = self.alpha * (self.matrix @ r) + self.personalization * (self.alpha * mass + 1 - self.alpha)
        rho = (target - r).abs().sum(dim=0).reshape(-1)
        values = tuple(rho.tolist())
        return ResidualObservation(values, max(values), all(math.isfinite(x) for x in values))


def graph():
    matrix = torch.tensor([
        [0, 0, 1, 0], [0.5, 0, 0, 0], [0.5, 1, 0, 0], [0, 0, 0, 0],
    ], dtype=torch.float64)
    return matrix, torch.tensor([False, False, False, True])


def mode_for(matrix, personalization, name, *, product=None):
    spec = PRECISIONS[name]
    return Mode(
        spec=spec,
        product=product if product is not None else DenseProduct(matrix, spec),
        rhs=torch.empty(personalization.shape, dtype=getattr(torch, spec.storage_dtype)),
        out=torch.empty(personalization.shape, dtype=getattr(torch, spec.output_dtype)),
        personalization=personalization.to(getattr(torch, spec.state_dtype)).clone(),
    )


def run_fixed(matrix, dangling, personalization, *, initial=None, name="fp64", **kwargs):
    config = SolveConfig(**kwargs)
    mode = mode_for(matrix, personalization, name)
    result = solve(
        initial_state=personalization if initial is None else initial,
        dangling=dangling, modes={name: mode},
        checker=OriginalChecker(matrix, dangling, personalization, config.alpha),
        policy=FixedPolicy(name), config=config,
    )
    return result, mode


def test_fp64_original_residual_and_independent_linear_solution():
    matrix, dangling = graph()
    v = torch.full((4,), 0.25, dtype=torch.float64)
    result, _ = run_fixed(matrix, dangling, v, epsilon_l1=1e-10)
    stochastic = matrix + v[:, None] * dangling.double()[None, :]
    expected = torch.linalg.solve(torch.eye(4, dtype=torch.float64) - 0.85 * stochastic, 0.15 * v)
    assert result.status == "PASS"
    assert torch.linalg.vector_norm(result.scores - expected, ord=1) <= 1e-10
    assert result.scores.dtype == torch.float64
    assert result.trace[-1]["max_rho_l1"] <= 0.15e-10


def test_scaled_and_unscaled_problem_match_without_normalizing_output():
    matrix, dangling = graph()
    v = torch.full((4,), 0.25, dtype=torch.float64)
    ordinary, _ = run_fixed(matrix, dangling, v, epsilon_l1=1e-10)
    scaled, _ = run_fixed(matrix, dangling, v, epsilon_l1=1e-10, scale=1024.0)
    assert ordinary.status == scaled.status == "PASS"
    assert ordinary.iterations == scaled.iterations
    torch.testing.assert_close(ordinary.scores, scaled.scores, rtol=0, atol=0)
    assert ordinary.trace == scaled.trace


def test_last_iteration_is_checked_when_not_a_period_boundary():
    matrix, dangling = graph()
    v = torch.full((4,), 0.25, dtype=torch.float64)
    result, mode = run_fixed(matrix, dangling, v, max_iter=7, check_every=5, epsilon_l1=1e-14, initial_check=False)
    assert result.status == "MAX_ITER"
    assert result.iterations == len(mode.product.calls) == 7
    assert [item["iteration"] for item in result.trace] == [5, 7]


def test_initial_check_and_all_dangling_are_protocol_controlled():
    matrix = torch.zeros((4, 4), dtype=torch.float64)
    dangling = torch.ones(4, dtype=torch.bool)
    v = torch.tensor([0.5, 0.25, 0.125, 0.125], dtype=torch.float64)
    checked, mode = run_fixed(matrix, dangling, v)
    assert checked.status == "PASS" and checked.iterations == 0
    assert mode.product.calls == []
    unchecked, mode = run_fixed(matrix, dangling, v, initial_check=False, check_every=3)
    assert unchecked.status == "PASS" and unchecked.iterations == 3
    assert len(mode.product.calls) == 3
    r0 = torch.full((4,), 0.25, dtype=torch.float64)
    one_step, _ = run_fixed(matrix, dangling, v, initial=r0, check_every=1)
    assert one_step.iterations == 1
    torch.testing.assert_close(one_step.scores, v)


def test_unchanged_wrong_iterate_cannot_claim_convergence():
    matrix, dangling = graph()
    v = torch.full((4,), 0.25, dtype=torch.float64)

    class FreezeAtUniform:
        def apply(self, rhs, *, out):
            # Cancel the legitimate update's teleport/dangling term so that
            # the state never moves, although this is not a true fixed point.
            bias = 0.85 * rhs[dangling].sum() + 0.15
            out.copy_((rhs - bias * v) / 0.85)
            return out

    result = solve(initial_state=v, dangling=dangling,
                   modes={"fp64": mode_for(matrix, v, "fp64", product=FreezeAtUniform())},
                   checker=OriginalChecker(matrix, dangling, v), policy=FixedPolicy("fp64"),
                   config=SolveConfig(max_iter=6, check_every=2, initial_check=False))
    assert result.status == "MAX_ITER"
    torch.testing.assert_close(result.scores, v)
    assert all(item["max_rho_l1"] > 0.01 for item in result.trace)


@pytest.mark.parametrize("scale", [1.0, 1024.0])
def test_switch_uses_current_state_and_original_fp64_personalization(scale):
    matrix, dangling = graph()
    # Non-binary values distinguish V64 from a widened V32 copy.
    v = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    modes = {name: mode_for(matrix, v, name) for name in ("fp16_fp32", "fp64")}
    result = solve(initial_state=v, dangling=dangling, modes=modes,
                   checker=OriginalChecker(matrix, dangling, v),
                   policy=FixedSwitchPolicy("fp16_fp32", [{"after_iterations": 1, "precision": "fp64"}]),
                   config=SolveConfig(max_iter=2, check_every=5, epsilon_l1=1e-14, initial_check=False, scale=scale))
    low = modes["fp16_fp32"]
    input32 = v.float() * scale
    low_product = (matrix.half().float() @ input32.half().float()).float()
    step1 = 0.85 * low_product + v.float() * (0.85 * input32[dangling].sum() + 0.15 * scale)
    torch.testing.assert_close(modes["fp64"].product.calls[0], step1.double(), rtol=0, atol=0)
    expected = (0.85 * (matrix @ step1.double()) + v * (0.85 * step1.double()[dangling].sum() + 0.15 * scale)) / scale
    torch.testing.assert_close(result.scores, expected, rtol=0, atol=1e-15)
    assert result.switches == [{"after_iterations": 1, "from": "fp16_fp32", "to": "fp64"}]
    assert [item["state_dtype"] for item in result.trace] == ["float32", "float64"]
    assert not torch.equal(modes["fp64"].personalization, v.float().double())


@pytest.mark.parametrize("batch", [1, 7, 8, 33])
def test_ppr_columns_match_independent_spmv_at_same_fixed_iteration(batch):
    matrix, dangling = graph()
    columns = torch.stack([torch.eye(4, dtype=torch.float64)[:, i % 4] for i in range(batch)], dim=1)
    config = dict(max_iter=7, check_every=3, epsilon_l1=1e-14, initial_check=False)
    batched, _ = run_fixed(matrix, dangling, columns, **config)
    individual = [run_fixed(matrix, dangling, columns[:, i].clone(), **config)[0].scores for i in range(batch)]
    torch.testing.assert_close(batched.scores, torch.stack(individual, dim=1), rtol=0, atol=1e-15)
    assert all(len(row["rho_l1_by_column"]) == batch for row in batched.trace)


def test_repeated_solve_resets_state_and_does_not_modify_inputs():
    matrix, dangling = graph()
    v = torch.full((4,), 0.25, dtype=torch.float64)
    modes = {"fp32": mode_for(matrix, v, "fp32")}
    kwargs = dict(initial_state=v, dangling=dangling, modes=modes,
                  checker=OriginalChecker(matrix, dangling, v), policy=FixedPolicy("fp32"),
                  config=SolveConfig(epsilon_l1=1e-5))
    first = solve(**kwargs)
    modes["fp32"].out.fill_(999)
    modes["fp32"].rhs.fill_(-1)
    second = solve(**kwargs)
    assert first.status == second.status == "PASS"
    assert first.trace == second.trace
    torch.testing.assert_close(first.scores, second.scores, rtol=0, atol=0)
    assert torch.equal(v, torch.full((4,), 0.25, dtype=torch.float64))


def test_nonfinite_output_is_numerical_failure_not_success():
    matrix, dangling = graph()
    v = torch.full((4,), 0.25, dtype=torch.float64)

    class NonfiniteProduct:
        def apply(self, rhs, *, out):
            out.fill_(math.inf)
            return out

    result = solve(initial_state=v, dangling=dangling,
                   modes={"fp32": mode_for(matrix, v, "fp32", product=NonfiniteProduct())},
                   checker=OriginalChecker(matrix, dangling, v), policy=FixedPolicy("fp32"),
                   config=SolveConfig(initial_check=False, check_every=2, max_iter=3))
    assert result.status == "NONFINITE" and result.iterations == 2
    assert not result.trace[-1]["finite"]


def test_nonfinite_ppr_column_keeps_other_column_residuals():
    matrix, dangling = graph()
    v = torch.eye(4, dtype=torch.float64)[:, :2].contiguous()

    class OneBadColumn(DenseProduct):
        def apply(self, rhs, *, out):
            super().apply(rhs, out=out)
            out[:, 1].fill_(math.inf)
            return out

    result = solve(initial_state=v, dangling=dangling,
                   modes={"fp64": mode_for(matrix, v, "fp64", product=OneBadColumn(matrix, PRECISIONS["fp64"]))},
                   checker=OriginalChecker(matrix, dangling, v), policy=FixedPolicy("fp64"),
                   config=SolveConfig(initial_check=False, check_every=1))
    assert result.status == "NONFINITE"
    assert math.isfinite(result.trace[-1]["rho_l1_by_column"][0])
    assert math.isinf(result.trace[-1]["rho_l1_by_column"][1])


def test_personalization_dtype_cannot_silently_promote_fp32_state():
    matrix, dangling = graph()
    v = torch.full((4,), 0.25, dtype=torch.float64)
    mode = mode_for(matrix, v, "fp32")
    mode.personalization = v
    with pytest.raises(ValueError, match="personalization dtype"):
        solve(initial_state=v, dangling=dangling, modes={"fp32": mode},
              checker=OriginalChecker(matrix, dangling, v), policy=FixedPolicy("fp32"), config=SolveConfig())


@pytest.mark.parametrize("name", list(PRECISIONS))
def test_all_six_numeric_modes_use_matching_rhs_and_output(name):
    matrix, dangling = graph()
    v = torch.full((4,), 0.25, dtype=torch.float64)
    result, mode = run_fixed(matrix, dangling, v, name=name, max_iter=2, check_every=1, initial_check=False)
    assert result.iterations == 2
    assert all(rhs.dtype == getattr(torch, mode.spec.storage_dtype) for rhs in mode.product.calls)
    assert mode.out.dtype == getattr(torch, mode.spec.output_dtype)
    assert all(row["state_dtype"] == mode.spec.state_dtype for row in result.trace)


def test_columnwise_product_packs_changes_rhs_and_covers_empty_rows():
    matrix, _ = graph()
    spec = PRECISIONS["fp16_fp32"]
    vector = DenseProduct(matrix, spec)
    product = ColumnwiseProduct(vector, 4, 3, "cpu", spec)
    rhs = torch.arange(12, dtype=torch.float16).reshape(4, 3) / 16
    original = rhs.clone()
    out = torch.full((4, 3), 999.0)
    assert product.apply(rhs, out=out) is out
    torch.testing.assert_close(out, matrix.float() @ rhs.float())
    assert torch.equal(rhs, original)
    assert all(tensor.is_contiguous() for tensor in vector.calls)
    rhs.add_(0.25)
    out.fill_(-123)
    product.apply(rhs, out=out)
    torch.testing.assert_close(out, matrix.float() @ rhs.float())
    assert torch.equal(out[-1], torch.zeros(3))
    assert len(vector.calls) == 6


def test_columnwise_contract_rejects_alias_and_wrong_shape_dtype():
    matrix, _ = graph()
    spec = PRECISIONS["fp32"]
    product = ColumnwiseProduct(DenseProduct(matrix, spec), 4, 2, "cpu", spec)
    rhs = torch.ones((4, 2))
    with pytest.raises(ValueError, match="overlap"):
        product.apply(rhs, out=rhs)
    with pytest.raises(ValueError, match="shape/dtype/device"):
        product.apply(rhs.double(), out=torch.empty_like(rhs))
    with pytest.raises(ValueError, match="shape/dtype/device"):
        product.apply(rhs[:, :1], out=torch.empty_like(rhs))


def test_columnwise_and_batched_products_are_interchangeable_in_real_solver():
    matrix, dangling = graph()
    v = torch.eye(4, dtype=torch.float64)[:, :3].contiguous()
    config = SolveConfig(max_iter=11, check_every=4, epsilon_l1=1e-14, initial_check=False)
    batched_mode = mode_for(matrix, v, "fp64")
    column_product = ColumnwiseProduct(DenseProduct(matrix, PRECISIONS["fp64"]), 4, 3, "cpu", PRECISIONS["fp64"])
    column_mode = mode_for(matrix, v, "fp64", product=column_product)
    common = dict(initial_state=v, dangling=dangling,
                  checker=OriginalChecker(matrix, dangling, v), policy=FixedPolicy("fp64"), config=config)
    batched = solve(modes={"fp64": batched_mode}, **common)
    columnwise = solve(modes={"fp64": column_mode}, **common)
    assert batched.status == columnwise.status and batched.iterations == columnwise.iterations
    torch.testing.assert_close(batched.scores, columnwise.scores, rtol=0, atol=1e-15)


def test_fp64_scalar_reduction_keeps_vector_update_and_state_fp32():
    matrix, dangling = graph()
    v = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    mode = mode_for(matrix, v, "fp32")
    mode.spec = replace(mode.spec, reduction_policy="fp64_scalar")
    result = solve(initial_state=v, dangling=dangling, modes={"fp32": mode},
                   checker=OriginalChecker(matrix, dangling, v), policy=FixedPolicy("fp32"),
                   config=SolveConfig(max_iter=1, initial_check=False, epsilon_l1=1e-14))
    coefficient = (0.85 * v.float()[dangling].sum(dtype=torch.float64) + (1.0 - 0.85)).float()
    expected = 0.85 * (matrix.float() @ v.float()) + v.float() * coefficient
    torch.testing.assert_close(result.scores, expected.double(), rtol=0, atol=0)
    assert result.trace[-1]["state_dtype"] == "float32"


@pytest.mark.parametrize("field,value", [("alpha", 1), ("alpha", math.nan), ("epsilon_l1", 0),
                                         ("scale", -1), ("check_every", True), ("max_iter", 1.5)])
def test_invalid_solver_configuration_is_rejected(field, value):
    matrix, dangling = graph()
    v = torch.full((4,), 0.25, dtype=torch.float64)
    with pytest.raises(ValueError):
        solve(initial_state=v, dangling=dangling, modes={"fp64": mode_for(matrix, v, "fp64")},
              checker=OriginalChecker(matrix, dangling, v), policy=FixedPolicy("fp64"),
              config=replace(SolveConfig(), **{field: value}))
