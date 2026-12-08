"""Ranking CLI semantics and external node IDs must survive composition."""

from dataclasses import replace
import json

import numpy as np
import pytest

from applications.pagerank.benchmark import configuration, parser, queries_for
from applications.pagerank.config import graph_specs, load_config
from applications.pagerank.graph_loader import load_graph
from applications.pagerank.inputs import make_queries
from applications.pagerank.models import SolveConfig
from applications.pagerank.ranking import RankingProtocol, evaluate_ranking
from applications.pagerank.ranking_runner import excluded_indices
from applications.pagerank.reference import cpu_reference_solve


def configure(tmp_path, *options, command="run"):
    args = parser().parse_args([command, *options, "--output", str(tmp_path / "out")])
    return configuration(args)


def test_existing_cli_defaults_keep_numerical_goal_and_fixed_precisions(tmp_path):
    cfg = configure(tmp_path, "--synthetic", "tiny4", "--backend", "torch")
    assert cfg["goal"] == "numerical"
    assert cfg["policy"] == {"kind": "fixed"}
    assert cfg["precisions"] == ["fp64", "fp32"]
    assert cfg["epsilon_l1"] == 1e-6
    assert cfg["execution"]["product_mode"] == "spmv"
    assert cfg["execution"]["device"] == "cpu"


def test_ranking_cli_keeps_one_shared_quality_protocol(tmp_path):
    cfg = configure(tmp_path, "--goal", "ranking", "--synthetic", "ranktoy",
                    "--rank-k", "20", "--rank-min-recall", ".95",
                    "--rank-min-ndcg", ".98", "--rank-stable-checks", "4",
                    "--rank-include-seed", "--precisions", "fp32,fp64,fp16_fp32")
    assert cfg["goal"] == "ranking"
    assert cfg["ranking"] == {"k": 20, "min_recall": .95, "min_ndcg": .98,
                              "stable_checks": 4, "exclude_seeds": False}
    assert cfg["precisions"] == ["fp32", "fp64", "fp16_fp32"]


@pytest.mark.parametrize("goal_options", [[], ["--goal", "numerical"]])
@pytest.mark.parametrize("rank_options", [
    ["--rank-k", "20"], ["--rank-min-recall", ".95"],
    ["--rank-min-ndcg", ".98"], ["--rank-stable-checks", "4"],
    ["--rank-include-seed"],
])
def test_explicit_rank_flags_cannot_be_silently_ignored(tmp_path, goal_options, rank_options):
    with pytest.raises(ValueError, match="ranking"):
        configure(tmp_path, *goal_options, *rank_options)


def test_ranking_goal_may_be_inherited_from_json(tmp_path):
    path = tmp_path / "ranking.json"
    path.write_text(json.dumps({"goal": "ranking", "ranking": {"k": 7}}), encoding="utf-8")
    cfg = configure(tmp_path, "--config", str(path), "--rank-min-recall", ".97")
    assert cfg["goal"] == "ranking" and cfg["ranking"]["k"] == 7
    assert cfg["ranking"]["min_recall"] == .97


@pytest.mark.parametrize("options", [
    ["--rank-k", "0"], ["--rank-k", "-1"],
    ["--rank-min-recall", "0"], ["--rank-min-recall", "1.1"],
    ["--rank-min-ndcg", "nan"], ["--rank-min-ndcg", "inf"],
    ["--rank-stable-checks", "0"],
])
def test_invalid_cli_ranking_protocol_is_rejected(tmp_path, options):
    with pytest.raises(ValueError):
        configure(tmp_path, "--goal", "ranking", *options)


@pytest.mark.parametrize("overrides", [
    {"goal": "rank"}, {"ranking": {"k": True}},
    {"ranking": {"exclude_seeds": 1}}, {"ranking": {"unknown_metric": .99}},
])
def test_invalid_json_ranking_fields_are_rejected(overrides):
    with pytest.raises(ValueError):
        load_config(overrides=overrides)


def test_rank_cost_policy_uses_cached_probing_by_default(tmp_path):
    cfg = configure(tmp_path, "--goal", "ranking", "--policy", "adaptive_rank_cost")
    assert cfg["policy"]["probe_strategy"] == "cached"
    assert cfg["policy"]["candidates"] == ["fp16_fp32", "fp32", "fp64"]
    assert cfg["ranking"]["exclude_seeds"] is True


@pytest.mark.parametrize("options,match", [
    (["--policy", "adaptive_rank_cost"], "goal=ranking"),
    (["--goal", "ranking", "--policy", "adaptive_rank_cost",
      "--adaptive-probe-strategy", "legacy"], "cached"),
    (["--goal", "ranking", "--policy", "adaptive_rank_cost",
      "--adaptive-candidates", "fp16_fp32,fp32"], "fp64"),
    (["--goal", "ranking", "--policy", "adaptive_rank_cost",
      "--precisions", "fp32,fp64"], "adaptive-candidates"),
    (["--goal", "ranking", "--policy", "adaptive_rank_cost",
      "--no-initial-check"], "initial"),
])
def test_rank_cost_rejects_incompatible_configuration(tmp_path, options, match):
    with pytest.raises(ValueError, match=match):
        configure(tmp_path, *options)


def test_operator_smoke_cannot_be_mistaken_for_ranking_experiment(tmp_path):
    with pytest.raises(ValueError, match="smoke"):
        configure(tmp_path, "--goal", "ranking", command="smoke")


def test_ranktoy_cli_graph_has_nontrivial_default_top100(tmp_path):
    cfg = configure(tmp_path, "--goal", "ranking", "--synthetic", "ranktoy")
    graph = load_graph(graph_specs(cfg)[0])
    queries = queries_for(graph, cfg, 1)
    ref = cpu_reference_solve(graph, queries, SolveConfig(epsilon_l1=1e-12, max_iter=1000))
    assert graph.n > cfg["ranking"]["k"]
    assert graph.audit["dangling_count"] == 0
    assert ref.status == "PASS"
    assert np.ptp(ref.scores) > 0
    report = evaluate_ranking(ref.scores, ref.scores, protocol=RankingProtocol(**cfg["ranking"]))
    assert report["ranking_quality"] == "PASS"


@pytest.mark.parametrize("node_ids,seeds,expected", [
    ([1, 2, 3, 4], [1, [2, 4]], [[0], [1, 3]]),
    ([10, 30, 20, 70], [30, [10, 70]], [[1], [0, 3]]),
])
def test_external_seed_namespace_maps_to_internal_exclusion(node_ids, seeds, expected):
    original = load_graph({"synthetic": "tiny4"})
    graph = replace(original, node_ids=np.asarray(node_ids), audit={"id_namespace": "test_external_ids"})
    queries = make_queries(graph, task="ppr", batch_size=2, seed_nodes=seeds)
    protocol = RankingProtocol(k=1)
    excluded = excluded_indices(graph, queries, protocol)
    assert excluded == expected
    assert queries.seed_nodes == seeds
    assert queries.id_namespace == "test_external_ids"
    for column, indices in enumerate(expected):
        assert np.flatnonzero(queries.V64[:, column]).tolist() == sorted(indices)
    scores = np.array([[.4, .4], [.3, .3], [.2, .2], [.1, .1]])
    report = evaluate_ranking(scores, scores, protocol=protocol, excluded_nodes=excluded)
    assert report["ranking_quality"] == "PASS"
    for column, details in enumerate(report["topk_details"]):
        assert not set(details["ids"]) & set(expected[column])
    assert excluded_indices(graph, queries, RankingProtocol(k=1, exclude_seeds=False)) is None


def test_no_seed_mask_is_invented_for_uniform_or_random_queries():
    graph = load_graph({"synthetic": "tiny4"})
    for kind in ("uniform", "random"):
        queries = make_queries(graph, task="ppr", batch_size=2, personalization=kind)
        assert not queries.seed_nodes
        assert excluded_indices(graph, queries, RankingProtocol(k=1)) is None


def test_cli_seed_ids_keep_manifest_namespace_until_query_mapping(tmp_path):
    cfg = configure(tmp_path, "--goal", "ranking", "--task", "ppr",
                    "--seed-nodes", "1,4", "--batch-sizes", "2")
    graph = load_graph({"synthetic": "tiny4", "id_namespace": "matrix_row_1based"})
    queries = queries_for(graph, cfg, 2)
    assert queries.seed_nodes == [1, 4]
    assert excluded_indices(graph, queries, RankingProtocol(k=1)) == [[0], [3]]
    np.testing.assert_array_equal(queries.V64, [[1, 0], [0, 0], [0, 0], [0, 1]])
