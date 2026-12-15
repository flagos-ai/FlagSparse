import csv
import json
from pathlib import Path

import pytest

from applications.pagerank import collect_dcu, collect_experiments, screen_matrices
from applications.pagerank.graph_loader import load_graph


def test_screen_and_share_manifest(tmp_path):
    data = tmp_path / "matrix"
    data.mkdir()
    valid = "%%MatrixMarket matrix coordinate real general\n120 120 2\n1 2 1\n2 3 1\n"
    for label, content in {
        "amazon0601.mtx": valid,
        "copy.MTX": valid,
        "bad.mtx": "no header",
        "negative.mtx": valid.replace("1 2 1", "1 2 -1"),
        "nan.mtx": valid.replace("1 2 1", "1 2 nan"),
        "huge.mtx": valid.replace("120", "9000000"),
        "too_small.mtx": valid.replace("120", "101"),
        "rectangular.mtx": valid.replace("120 120", "120 121"),
        "diagonal.mtx": valid.replace("1 2 1", "1 1 1").replace("2 3 1", "2 2 1"),
        "nested/different.mtx": valid.replace("1 2 1", "5 6 1"),
    }.items():
        path = data / label
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
    out = tmp_path / "screen"
    assert screen_matrices.main(["--data-dir", str(data), "--output", str(out), "--limit", "1"]) == 0
    with (out / "screen.csv").open(encoding="utf-8-sig") as f:
        rows = {Path(row["path"]).name: row for row in csv.DictReader(f)}
    assert rows["copy.MTX"]["status"] == "duplicate"
    assert rows["huge.mtx"]["status"] == "deferred"
    assert rows["different.mtx"]["status"] == "eligible"
    assert sum(row["status"] == "rejected" for row in rows.values()) == 6
    assert len(json.loads((out / "eligible.json").read_text())["graphs"]) == 2
    selected = out / "selected.json"
    graph, = json.loads(selected.read_text())["graphs"]
    assert graph["id"] == "amazon0601"
    args = collect_dcu.parser().parse_args(["--output", str(tmp_path / "run"), "--stage", "all",
                                            "--manifest", str(selected), "--dry-run"])
    smoke, pr, ppr = [collect_experiments.build_plan(job) for job in collect_dcu.stages(args)]
    assert not smoke["sources"]
    assert pr["sources"] == ppr["sources"] and pr["sources"][0]["semantics"] == graph
    assert load_graph(graph).n == 120
    Path(graph["path"]).write_text(valid.replace("1 2 1", "2 4 1"))
    with pytest.raises(ValueError, match="SHA256"):
        load_graph(graph)


def test_no_valid_input_has_a_report_and_cannot_start(tmp_path):
    data = tmp_path / "matrix"
    data.mkdir()
    (data / "empty.mtx").write_text("%%MatrixMarket matrix coordinate pattern general\n102 102 0\n")
    out = tmp_path / "report"
    assert screen_matrices.main(["--data-dir", str(data), "--output", str(out)]) == 2
    assert (out / "screen.csv").exists()
    with pytest.raises(SystemExit):
        collect_dcu.main(["--manifest", str(out / "selected.json"), "--output", str(tmp_path / "run")])
    assert not (tmp_path / "run").exists()
