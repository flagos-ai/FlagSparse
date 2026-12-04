"""Independent graph semantics and FP64 reference checks; no torch dependency."""

import json

import numpy as np
import pytest

from applications.pagerank.graph_loader import audit_graph, load_graph
from applications.pagerank.inputs import make_queries, validate_probabilities
from applications.pagerank.models import SolveConfig
from applications.pagerank.reference import check_original_residual, compare_solution, cpu_reference_solve


def _write(tmp_path, body, header="real general", shape="3 3 1"):
    path = tmp_path / "graph.mtx"
    path.write_text(f"%%MatrixMarket matrix coordinate {header}\n{shape}\n{body}", encoding="utf-8")
    return {"path": str(path)}


def test_direction_and_independent_one_step():
    graph = load_graph({"synthetic": "tiny4"})
    expected = [[0, 0, 1, 0], [.5, 0, 0, 0], [.5, 1, 0, 0], [0, 0, 0, 0]]
    np.testing.assert_array_equal(graph.P64.toarray(), expected)
    np.testing.assert_array_equal(graph.dangling, [False, False, False, True])
    queries = make_queries(graph)
    result = cpu_reference_solve(graph, queries, SolveConfig(max_iter=1, check_every=5, initial_check=False))
    np.testing.assert_allclose(result.scores, np.array([97, 63, 131, 29]) / 320, rtol=0, atol=1e-16)
    assert result.iterations == 1 and result.trace[-1]["iteration"] == 1
    assert result.status == "MAX_ITER"


def test_symmetric_expands_once_and_preserves_isolate(tmp_path):
    graph = load_graph(_write(tmp_path, "2 1\n3 2\n", "pattern symmetric", "4 4 2"))
    assert graph.P64.nnz == 4 and graph.n == 4
    assert graph.audit["stored_entries"] == 2 and graph.audit["expanded_entries"] == 4
    assert graph.audit["isolated_count"] == 1
    assert graph.node_ids.tolist() == [1, 2, 3, 4]
    assert graph.audit["id_namespace"] == "matrix_row_1based"
    np.testing.assert_allclose(graph.P64.toarray().sum(axis=0), [1, 1, 1, 0])


def test_orientation_transposes_before_normalization(tmp_path):
    spec = _write(tmp_path, "1 2\n2 3\n", "pattern general", "3 3 2")
    graph = load_graph({**spec, "orientation": "col_to_row"})
    np.testing.assert_array_equal(graph.dangling, [True, False, False])
    assert graph.P64[0, 1] == 1 and graph.P64[1, 2] == 1


@pytest.mark.parametrize("body,header,shape,match", [
    ("1 2 -1\n1 2 2\n", "real general", "3 3 2", "nonnegative"),
    ("1 2 nan\n", "real general", "3 3 1", "finite"),
    ("1 2 inf\n", "real general", "3 3 1", "finite"),
    ("1 2 1 0\n", "complex general", "3 3 1", "complex"),
    ("1 2\n", "pattern general", "3 2 1", "square"),
])
def test_reject_raw_invalid_before_duplicate_coalescing(tmp_path, body, header, shape, match):
    with pytest.raises(ValueError, match=match):
        load_graph(_write(tmp_path, body, header, shape))


def test_duplicates_weights_zero_and_self_loop(tmp_path):
    spec = _write(tmp_path, "1 2 1\n1 2 2\n1 1 1\n2 3 0\n", shape="3 3 4")
    weighted = load_graph(spec)
    np.testing.assert_allclose(weighted.P64[:, 0].toarray().ravel(), [.25, .75, 0])
    assert weighted.audit["explicit_zero_entries"] == 1
    assert weighted.audit["duplicate_entries_merged"] == 1
    assert weighted.audit["self_loops"] == 1
    unweighted = load_graph({**spec, "weight_mode": "unweighted"})
    np.testing.assert_allclose(unweighted.P64[:, 0].toarray().ravel(), [.5, .5, 0])
    assert weighted.source_hash == unweighted.source_hash
    assert weighted.graph_hash != unweighted.graph_hash
    with pytest.raises(ValueError, match="deduplicate"):
        load_graph({**spec, "weight_mode": "unweighted", "duplicate_policy": "sum"})


def test_source_expectations_and_undirected_request(tmp_path):
    spec = _write(tmp_path, "1 2\n", "pattern general", "3 3 1")
    with pytest.raises(ValueError, match="shape"):
        load_graph({**spec, "expected_shape": [2, 2]})
    with pytest.raises(ValueError, match="SHA256"):
        load_graph({**spec, "expected_source_hash": "wrong"})
    with pytest.raises(ValueError, match="symmetric"):
        load_graph({**spec, "directed": False})
    report = audit_graph(spec)
    json.dumps(report, allow_nan=False)
    assert report["status"] == "PASS" and report["orientation_defaulted"]


@pytest.mark.parametrize("body,match", [
    ("1 2 1e308\n1 2 1e308\n", "summation overflowed"),
    ("1 2 1e-308\n1 3 1e308\n", "underflow"),
])
def test_reference_graph_rejects_destructive_normalization(tmp_path, body, match):
    with pytest.raises(ValueError, match=match):
        load_graph(_write(tmp_path, body, shape="3 3 2"))


def test_dangling_and_frozen_mother_data():
    graph = load_graph({"synthetic": "all_dangling", "n": 5})
    queries = make_queries(graph, personalization="random", initialization="random", seed=7)
    result = cpu_reference_solve(graph, queries, SolveConfig(max_iter=1, check_every=5, initial_check=False))
    assert result.status == "PASS" and result.iterations == 1
    np.testing.assert_allclose(result.scores, queries.V64, atol=1e-16)
    same = make_queries(graph)
    assert cpu_reference_solve(graph, same, SolveConfig()).iterations == 0
    assert not graph.P64.data.flags.writeable
    assert not queries.V64.flags.writeable and not queries.initial64.flags.writeable


@pytest.mark.parametrize("personalization", ["uniform", "seed", "random"])
def test_query_prefixes_and_shapes(personalization):
    graph = load_graph({"synthetic": "tiny4"})
    small = make_queries(graph, task="ppr", batch_size=1, personalization=personalization, initialization="random")
    large = make_queries(graph, task="ppr", batch_size=7, personalization=personalization, initialization="random")
    assert small.V64.shape == (4, 1) and large.V64.shape == (4, 7)
    np.testing.assert_array_equal(small.V64, large.V64[:, :1])
    np.testing.assert_array_equal(small.initial64, large.initial64[:, :1])
    assert small.seed_nodes == large.seed_nodes[:1]
    assert make_queries(graph).V64.shape == (4,)
    assert make_queries(graph).input_hash == make_queries(graph).input_hash
    if personalization == "seed":
        assert len(large.seed_nodes) == 7 and len(set(large.seed_nodes)) < 7


def test_seed_id_namespace_and_groups(tmp_path):
    graph = load_graph(_write(tmp_path, "1 2\n", "pattern general", "3 3 1"))
    queries = make_queries(graph, task="ppr", batch_size=2, seed_nodes=[1, [2, 3]])
    np.testing.assert_array_equal(queries.V64, [[1, 0], [0, .5], [0, .5]])
    assert queries.seed_nodes == [1, [2, 3]] and queries.id_namespace == "matrix_row_1based"
    with pytest.raises(ValueError, match="does not exist"):
        make_queries(graph, task="ppr", seed_nodes=[0])
    with pytest.raises(ValueError, match="cover"):
        make_queries(graph, task="ppr", batch_size=2, seed_nodes=[1])
    with pytest.raises(ValueError, match="requires"):
        make_queries(graph, personalization="uniform", seed_nodes=[1])


def test_auto_personalization_matches_cli_defaults():
    graph = load_graph({"synthetic": "tiny4"})
    assert make_queries(graph, personalization="auto").input_hash == make_queries(graph).input_hash
    assert make_queries(graph, task="ppr", personalization="auto").seed_nodes


@pytest.mark.parametrize("values", [[-.1, 1.1], [1., 1.], [float("nan"), 1.], [0., 0.]])
def test_probability_validation_rejects_instead_of_repairing(values):
    with pytest.raises(ValueError):
        validate_probabilities(values)


@pytest.mark.parametrize("name", ["tiny4", "sink3", "all_dangling"])
def test_reference_matches_independent_linear_solve(name):
    graph = load_graph({"synthetic": name})
    queries = make_queries(graph, task="ppr", batch_size=3, personalization="random", initialization="random")
    config = SolveConfig(epsilon_l1=1e-12, max_iter=500, check_every=7)
    result = cpu_reference_solve(graph, queries, config)
    assert result.status == "PASS"
    reference = []
    for v in queries.V64.T:
        transition = graph.P64.toarray() + np.outer(v, graph.dangling)
        reference.append(np.linalg.solve(np.eye(graph.n) - config.alpha * transition, (1 - config.alpha) * v))
    expected = np.column_stack(reference)
    np.testing.assert_allclose(result.scores, expected, rtol=0, atol=1e-12)
    quality = compare_solution(result.scores, expected)
    assert quality["l1_error_max"] <= 1e-12
    assert quality["mass_error_max"] < 1e-12


def test_scaled_check_uses_probability_units_and_original_problem():
    graph = load_graph({"synthetic": "tiny4"})
    queries = make_queries(graph)
    a = check_original_residual(queries.initial64, graph, queries, .85)
    b = check_original_residual(queries.initial64 * 1024, graph, queries, .85, 1024)
    assert a == b and a.max_rho_l1 > 1e-7
    unscaled = cpu_reference_solve(graph, queries, SolveConfig(epsilon_l1=1e-12))
    scaled = cpu_reference_solve(graph, queries, SolveConfig(epsilon_l1=1e-12, scale=1024))
    np.testing.assert_array_equal(unscaled.scores, scaled.scores)
    invalid = queries.initial64.copy()
    invalid[0] = np.nan
    assert not check_original_residual(invalid, graph, queries, .85).finite


def test_quality_columns_and_nonfinite_are_not_hidden():
    reference = np.array([[.7, .1], [.3, .9]])
    scores = np.array([[.6, .2], [.4, .8]])
    quality = compare_solution(scores, reference)
    np.testing.assert_allclose(quality["l1_error_by_column"], [.2, .2])
    assert quality["finite"] and quality["top100_overlap"] == 1
    scores[0, 1] = np.nan
    quality = compare_solution(scores, reference)
    assert not quality["finite"] and quality["l1_error_max"] is None
    assert quality["l1_error_by_column"][0] is not None
    json.dumps(quality, allow_nan=False)


def test_finite_extremes_do_not_write_nonstandard_json_numbers():
    quality = compare_solution(np.array([1e308, 1e308]), np.array([-1e308, -1e308]))
    assert quality["finite"] and not quality["metrics_finite"]
    assert quality["l1_error_by_column"] == [None] and quality["mass_error_max"] is None
    json.dumps(quality, allow_nan=False)
