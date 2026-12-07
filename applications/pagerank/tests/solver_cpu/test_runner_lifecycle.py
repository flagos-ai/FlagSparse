"""End-to-end record and lifetime contracts around the real CPU solver."""

import csv
import copy
import json
import weakref

import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

from applications.pagerank import benchmark, pagerank

pytestmark = pytest.mark.solver_cpu


def command(output):
    return ["run", "--synthetic", "all_dangling", "--backend", "torch", "--device", "cpu",
            "--precisions", "fp64", "--repeat", "2", "--warmup", "0",
            "--online-check", "cpu", "--output", str(output)]


def test_later_repeat_failure_preserves_prior_rows_and_actual_repeat_index(tmp_path, monkeypatch, capsys):
    original = pagerank.solve
    calls = 0

    def fail_second(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected second-repeat failure")
        return original(**kwargs)

    monkeypatch.setattr(pagerank, "solve", fail_second)
    assert benchmark.main(command(tmp_path / "failure")) == 2
    output = tmp_path / "failure"
    records = [json.loads(line) for line in (output / "application.jsonl").read_text(encoding="utf-8").splitlines()]
    with (output / "application.csv").open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    assert [(row["repeat"], row["status"]) for row in records] == [(0, "PASS"), (1, "ERROR")]
    assert [(int(row["repeat"]), row["status"]) for row in table] == [(0, "PASS"), (1, "ERROR")]
    failures = [json.loads(line) for line in (output / "failures.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(failures) == 1 and failures[0]["code_stable"] == records[1]["code_stable"]
    assert failures[0]["code_stable"]
    assert "injected second-repeat failure" in failures[0]["traceback"]
    assert "injected second-repeat failure" in capsys.readouterr().err


def test_repeat_does_not_retain_previous_device_score_tensor(tmp_path, monkeypatch):
    original = pagerank.solve
    previous = []

    def track_scores(**kwargs):
        # A retained prior device score tensor adds N*B*8 bytes to the next
        # solve's peak and can spuriously OOM large PPR repetitions.
        assert not previous or previous[-1]() is None, "previous result scores still live at next solve"
        result = original(**kwargs)
        previous.append(weakref.ref(result.scores))
        return result

    monkeypatch.setattr(pagerank, "solve", track_scores)
    assert benchmark.main(command(tmp_path / "lifetime")) == 0
    assert len(previous) == 2


def test_online_checker_is_bound_independently_of_candidate_profile(monkeypatch):
    import torch

    from applications.pagerank.backends.torch_backend import TorchBackend
    from applications.pagerank.config import load_config
    from applications.pagerank.graph_loader import load_graph

    cfg = load_config(overrides={
        "execution": {"provider": "torch", "device": "cpu", "algorithm": "torch_csr",
                      "profile": "candidate-only-profile.json", "algorithm_config": {"candidate_only": 17}},
        "online_check": {"placement": "device", "algorithm": "torch_csr"},
    })
    original = copy.deepcopy(cfg)
    graph = load_graph({"id": "tiny4", "synthetic": "tiny4", "weight_mode": "unweighted"})
    queries = benchmark.queries_for(graph, cfg, 1)
    candidate = TorchBackend(device="cpu", profile={"vector": {"config": {"candidate_only": 17}}})
    records = []

    def independent_backend(check_cfg):
        records.append(copy.deepcopy(check_cfg))
        return TorchBackend(device="cpu")

    monkeypatch.setattr(benchmark, "_backend", independent_backend)
    checker, _ = benchmark._checker(candidate, graph, queries, cfg)
    assert records and records[0]["execution"]["profile"] is None
    assert records[0]["execution"]["algorithm_config"] == {}
    assert records[0]["execution"]["algorithm"] == "torch_csr"
    assert cfg == original
    observation = checker.evaluate(torch.tensor(queries.initial64), scale=1)
    assert observation.finite


def test_ppr_column_quality_is_not_a_copy_of_whole_batch_finiteness(tmp_path, monkeypatch):
    original = pagerank.solve

    def damage_one_column(**kwargs):
        result = original(**kwargs)
        result.scores[:, 1].fill_(float("nan"))
        result.status = "NONFINITE"
        return result

    monkeypatch.setattr(pagerank, "solve", damage_one_column)
    output = tmp_path / "partial_columns"
    args = ["run", "--synthetic", "all_dangling", "--task", "ppr", "--batch-sizes", "2",
            "--backend", "torch", "--device", "cpu", "--precisions", "fp64", "--repeat", "1",
            "--warmup", "0", "--online-check", "cpu", "--output", str(output)]
    assert benchmark.main(args) == 2
    records = [json.loads(line) for line in (output / "ppr_columns.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["pass"] for row in records] == [True, False]
