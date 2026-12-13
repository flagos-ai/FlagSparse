import pytest

from applications.pagerank import collect_experiments as collector
from applications.pagerank.benchmark import configuration, parser
from applications.pagerank.update_variants import UPDATES, ablation_cases


@pytest.mark.parametrize("stage,op", [("pr", "spmv"), ("ppr", "spmm")])
def test_one_process_per_graph(tmp_path, stage, op):
    args = collector.parser().parse_args([
        "--suite", "ranking", "--rank-ablation", "--stage", stage, "--output", str(tmp_path),
        "--matrix", "one.mtx", "--matrix", "two.mtx", "--spmv-alg", "a,b", "--spmm-alg", "c,d"])
    plan = collector.build_plan(args)
    assert not plan["adaptive_policies"] and plan["scales"] == [1, 256]
    runs = [c for c in plan["commands"] if c["kind"] == "run"]
    assert len(runs) == 2 and not any(c["kind"] == "audit" for c in plan["commands"])
    for run in runs:
        cli = parser().parse_args(run["argv"][3:])
        cfg = configuration(cli)
        assert cli.rank_ablation and not cli.save_scores and not cli.save_reference_scores
        assert cfg["execution"]["product_mode"] == op and cfg["policy"]["kind"] == "fixed"
        assert cfg["rank_runtime"]["stop_rule"] == "quality"
        assert cfg["precisions"] == ["fp32", "fp64", "fp16_fp16", "fp16_fp32"]
        for count, expected in [(0, 28), (3, 14)]:
            cases = ablation_cases(cfg["precisions"], ["a"], UPDATES, 256, count)
            assert len(set(cases)) == len(cases) == expected
            assert not any(p == "fp64" and s != 1 for p, _, u, s in cases)
            if count:
                assert {u for p, _, u, s in cases} == {"original", "fused"}


@pytest.mark.parametrize("flags", [["--scale", "1"], ["--scale", "n"], ["--rank-updates", "fused"],
                                   ["--save-scores"], ["--save-reference-scores"], ["--rank-updates", "original,bad"]])
def test_invalid_ablation(tmp_path, flags):
    args = collector.parser().parse_args(["--suite", "ranking", "--rank-ablation",
                                          "--output", str(tmp_path), *flags])
    with pytest.raises(ValueError):
        collector.build_plan(args)


def test_aliases_do_not_change_control_semantics():
    cases = ablation_cases(["fp32"], ["auto"], ("original", "combined"), 256, 4)
    assert {u for _, _, u, _ in cases} == {"original", "fused"}
    cases = ablation_cases(["fp32"], ["auto"], ("original", "combined"), 256, 0)
    assert {u for _, _, u, _ in cases} == {"original", "combined"}
