import pytest

from applications.pagerank import collect_dcu as dcu
from applications.pagerank import collect_experiments as collector
from applications.pagerank.benchmark import configuration, parser
from applications.pagerank.switch_pilot import pilot_arms, check_schedule, geomeans


@pytest.mark.parametrize("value", ["10", "10,10", "15,10", "0,15", "10,13", "15,45", "15,50"])
def test_pilot_invalid(value):
    with pytest.raises(ValueError):
        pilot_arms(value, 5, 500, "45")


def test_pilot_plan(tmp_path):
    args = dcu.parser().parse_args(["--stage", "pilot", "--output", str(tmp_path), "--dry-run",
                                    "--matrix", "auto.mtx", "--repeat", "5", "--switch-pilot", "10,15"])
    for job in dcu.stages(args):
        plan = collector.build_plan(job)
        assert plan["scales"] == [256] and plan["switch_pilot"] == "10,15"
        run, = [c for c in plan["commands"] if c["kind"] == "run"]
        cli = parser().parse_args(run["argv"][3:])
        cfg = configuration(cli)
        assert cli.fixed_rounds == "45" and cli.switch_pilot == "10,15"
        assert cli.repeat == 5 and cfg["precisions"] == ["fp32", "fp16_fp32", "fp16_fp16"]
        assert "--require-hcu" in plan["commands"][0]["argv"]
        assert not cli.save_reference_scores and not cli.save_scores


@pytest.mark.parametrize("runtime", ["controlled", "topk"])
def test_topk_plan(tmp_path, runtime):
    args = dcu.parser().parse_args(["--stage", "pilot", "--output", str(tmp_path), "--dry-run",
                                    "--matrix", "auto.mtx", "--rank-runtime", runtime, "--switch-pilot", "fixed"])
    for job in dcu.stages(args):
        plan = collector.build_plan(job)
        run, = [c for c in plan["commands"] if c["kind"] == "run"]
        cli = parser().parse_args(run["argv"][3:])
        cfg = configuration(cli)
        assert cfg["rank_runtime"]["check_policy"] == ("topk" if runtime == "topk" else "on_demand")
        assert cli.fixed_rounds is None and len(pilot_arms(cli.switch_pilot, 5, 500, None)) == 3
        assert not cli.save_reference_scores and not cli.save_scores


def test_check_at_switch_precedes_transition():
    arm = pilot_arms("10,15", 5, 500, "45")["staged"]
    row = dict(case_id="x", iterations=15, precision="fp16_fp16", scale=256,
               policy=arm[1], policy_kind="fixed_switch", final_precision="fp16_fp32",
               switches=[{"after_iterations": 10, "from": "fp16_fp16", "to": "fp16_fp32"}],
               precision_steps={"fp16_fp16": 10, "fp16_fp32": 5})
    assert len(check_schedule(row, arm)) == 3
    row["precision_steps"] = {"fp16_fp16": 15}
    with pytest.raises(ValueError):
        check_schedule(row, arm)


def test_means_use_same_pairs():
    sample = dict(operator="spmv", algorithm="a", rounds=45, arm="staged", eligible=True,
                  vs_fp32=2, vs_mixed=1.5, vs_staged=1, vs_direct=1.1, vs_fp16=None)
    result, = geomeans([sample, dict(sample, vs_fp32=10, vs_direct=None)])
    assert result["matched_n"] == result["wins_vs_both"] == 1
    assert result["vs_fp32_n"] == 2 and result["matched_vs_fp32"] == 2
