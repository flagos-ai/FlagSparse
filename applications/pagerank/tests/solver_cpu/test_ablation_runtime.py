import json
import pytest

torch = pytest.importorskip("torch")
from applications.pagerank.benchmark import main
from applications.pagerank.results import aggregate, pair_summaries

pytestmark = pytest.mark.solver_cpu


@pytest.mark.parametrize("task,operator", [("pr", "spmv"), ("ppr", "spmm")])
def test_scale_skip_and_summary(tmp_path, task, operator):
    out = tmp_path / "abl"
    assert main(["run", "--synthetic", "ranktoy", "--goal", "ranking", "--rank-ablation",
                 "--task", task, "--operator", operator, "--backend", "torch", "--device", "cpu",
                 "--online-check", "cpu", "--batch-sizes", "3", "--max-iter", "100", "--repeat", "2",
                 "--output", str(out)]) == 0
    assert not any(p.suffix in (".zip", ".npy", ".npz") for p in out.rglob("*"))
    assert not (out/"rankings").exists() and not (out/"rank_checkpoints.jsonl").exists()
    rows = [json.loads(line) for line in (out/"application.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and len({r["reference_id"] for r in rows}) == 1
    assert all(r["dangling_count"] == 0 and r["ranking_quality"] == "PASS" for r in rows)
    for precision in ("fp32", "fp64"):
        matching = [r for r in rows if r["precision"] == precision]
        assert len({r["ranking_details_hash"] for r in matching}) == 1
    summaries = pair_summaries(aggregate(rows))
    assert len(summaries) == 6
    assert all(s["eligible"] and s["speedup"] and s["vs_fp64"] and s["vs_original_update"]
               and s["vs_fastest_fp32"] for s in summaries)
    failed = next(r for r in rows if r["rank_update"] == "skip" and r["scale"] == 256)
    failed.update(ranking_quality="FAIL", status="RANKING_FAIL")
    summary = next(s for s in pair_summaries(aggregate(rows)) if s["case_id"] == failed["case_id"])
    assert not summary["eligible"] and summary["speedup"] is None and not summary.get("vs_fp64")
