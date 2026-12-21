import json

import pytest

from applications.pagerank import collect_spmv_study as study
from applications.pagerank.benchmark import configuration, parser
from applications.pagerank.study_report import means, paired
from applications.pagerank.update_variants import STUDY_UPDATES, DELAYED, ablation_cases


def test_dry_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(study.dcu.os, "environ", study.dcu.os.environ.copy())
    out = tmp_path / "dry"
    assert study.main(["--output", str(out), "--dry-run"]) == 0
    for stage, count in [("check", 1), ("formal", 10)]:
        info = json.loads((out / stage / "pr/bundle_manifest.json").read_text(encoding="utf-8"))
        assert info["archive"] is None and info["scaled_study"]
        commands = [c for c in info["commands"] if c["kind"] == "run"]
        assert len(commands) == count
        for cmd in commands:
            cli = parser().parse_args(cmd["argv"][3:])
            cfg = configuration(cli)
            assert cfg["execution"]["product_mode"] == "spmv"
            assert cli.scaled_study and cli.alg.split(",") == list(study.ALGORITHMS)
            assert cli.fixed_rounds == ("10" if stage == "check" else "45")
            assert cli.repeat == (1 if stage == "check" else 5)
            assert not cli.save_scores and not cli.save_reference_scores
    assert not any(p.suffix in {".npy", ".npz", ".zip"} for p in out.rglob("*"))


@pytest.mark.parametrize("sinks,counts", [(0, (20, 14)), (101, (17, 11))])
def test_cases(sinks, counts):
    cases = ablation_cases(study.dcu.PRECISIONS, ["a"], STUDY_UPDATES, 256, sinks, study=True)
    assert (len(cases), sum(u not in DELAYED for p, a, u, s in cases)) == counts
    assert all((u == "original" and p in ("fp32", "fp64")) or s == 256 for p, a, u, s in cases)


def test_geomean_never_rewards_quality_miss():
    rows = []
    for graph in ("one", "two"):
        for alg in ("a", "b"):
            for update in ("original", "stream"):
                for p in ("fp32", "fp16_fp32", "fp16_fp16"):
                    good = not (p != "fp32" and graph == "two" and update == "stream")
                    ms = (8 if alg == "a" else 4) if p == "fp32" else (4 if update == "original" else 2)
                    rows.append(dict(graph_id=graph, fixed_rounds="", algorithm=alg, rank_update=update,
                                     precision=p, eligible=str(good), scale="256.0", observed_query_ms=str(ms)))
    groups = {r["algorithm"]: r for r in means(paired(rows)) if r["update"] == "stream"}
    a = groups["a"]
    assert a["graphs"] == 2 and a["vs_fp32_n"] == a["precision_gain_n"] == 1
    assert a["vs_fp32"] == 4 and a["precision_gain"] == a["vs_fastest_arm"] == 2
    assert groups["best_per_graph"]["vs_fp32"] == 2


def test_invalid_graph_and_missing_file_are_recorded(tmp_path):
    path = tmp_path / "negative.mtx"
    path.write_text("%%MatrixMarket matrix coordinate real general\n120 120 1\n1 2 -10\n")
    assert study.screen([path, tmp_path / "missing.mtx"], tmp_path) == []
    rows = json.loads((tmp_path / "screen.json").read_text())
    assert len(rows) == 2 and all(r["status"] == "rejected" and r["reason"] for r in rows)
