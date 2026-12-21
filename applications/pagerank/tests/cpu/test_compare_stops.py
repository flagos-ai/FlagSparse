import pytest
from applications.pagerank.compare_stops import summarize, means


def test_matched_stop_groups():
    data = {"controlled": {}, "topk": {}}
    for rule, pool in data.items():
        for graph in ("a", "b"):
            for arm, ms in (("fp32", 6), ("mixed", 3), ("fp16", 2)):
                missed = graph == "b" and arm == "fp16" and rule == "topk"
                pool["spmv", "alg", graph, arm] = [
                    dict(graph_hash=graph, query_hash="q", reference_id="ref", candidate_mask_hash="mask",
                         check_every=5, alpha=.85, max_iter=500, expected_repeats=1,
                         rank_timing_contract="contract", ranking_protocol={}, batch_size=1, precision=arm,
                         policy={}, repeat=0, ranking_quality="FAIL" if missed else "PASS",
                         termination_reason="RANK_RULE", iterations=15,
                         rank_query_wall_ms=ms+(rule=="controlled"), rank_confirm_ms=int(rule=="controlled"))]
    rows = {r["precision"]: r for r in means(summarize(data)) if r["algorithm"] == "all"}
    assert rows["mixed"]["common_n"] == 2 and rows["mixed"]["three_precision_n"] == 1
    assert rows["mixed"]["topk_vs_fp32"] == 2 and rows["mixed"]["controlled_vs_fp32"] == 7/4
    assert rows["fp16"]["common_n"] == 1 and rows["fp16"]["topk_wrong_stops"] == 1
    data["topk"]["spmv", "alg", "a", "mixed"][0]["query_hash"] = "other"
    with pytest.raises(ValueError, match="unmatched"):
        summarize(data)
