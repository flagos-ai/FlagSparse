"""Only CPU simulations. No HIP timing or device evidence produced here."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from applications.pagerank import benchmark, collect_hip_study as collect
from applications.pagerank.backends import hipsparse_backend as vendor
from applications.pagerank.hip_study import discover, cases, strategies, paired
from applications.pagerank.models import PRECISIONS, Mode
from applications.pagerank.tests.solver_cpu.test_adaptive_solver import SimulatedProduct

pytestmark = pytest.mark.solver_cpu


class Registry:
    def supported_algorithms(self, form, spec):
        return ["regular", "only64"] if spec.name == "fp64" else ["regular", "half"] if spec.name == "fp16_fp16" else ["regular"]

    def list_algorithms(self, form):
        return ["regular", "only64", "half", "other"]


def test_all_modes_and_unsupported():
    registry = discover(Registry(), "spmv")
    assert registry["outside_request"] == ["other"]
    assert registry["algorithms"] == ["half", "only64", "regular"]
    rows = list(cases(registry, strategies(10, 45), 45, False))
    assert any(a == "half" and name == "fp16" and not missing for a, name, _, _, missing in rows)
    assert any(a == "only64" and name == "fp32_to_fp64" and missing == ["fp32"] for a, name, _, _, missing in rows)
    with pytest.raises(ValueError):
        strategies(7, 45)


@pytest.mark.parametrize("op", ["spmv", "spmm"])
def test_real_solver_staged_timing(op, monkeypatch):
    cfg = collect.configuration("unused.mtx", op, 2)
    graph = collect.load_graph({"synthetic": "ranktoy"})
    width = 1 if op == "spmv" else 32
    queries = benchmark.queries_for(graph, cfg, width)
    ref, _ = benchmark._reference(graph, queries, cfg)
    class Fake:
        device = torch.device("cpu")

        def environment(self):
            return dict(device_name="test", platform="mock", device="cpu", torch_version="mock", hip_version=None)

        def synchronize(self):
            pass

    def bind(backend, graph, queries, spec, operator, algorithm):
        v = torch.tensor(queries.V64.copy(), dtype=getattr(torch, spec.state_dtype))
        product = SimulatedProduct(torch.tensor(graph.P64.toarray()), spec)
        product.report = dict(alg_resolved=algorithm, alg_requested=algorithm)
        return Mode(spec, product, torch.empty_like(v, dtype=getattr(torch, spec.storage_dtype)),
                    torch.empty_like(v, dtype=getattr(torch, spec.output_dtype)), v), product

    monkeypatch.setattr(benchmark, "_bind_mode", bind)
    plan = dict(switch_after=10, rounds=45, source="simulated")
    records = []
    for rec, arm, missing in collect.jobs(plan, op, dict(path="toy", graph_hash=graph.graph_hash),
                                          False, {op: discover(Registry(), op)}):
        if rec["algorithm"] != "regular" or rec["arm"] not in ("fp32", "fp64", "fp32_to_fp64", "mixed"):
            continue
        summary = collect.run_case(graph, queries, ref, cfg, arm, rec, Fake())
        records.append(dict(rec, **summary))
        if rec["arm"] == "fp32_to_fp64":
            assert summary["switched_runs"] == 2
            if rec["fixed_rounds"]:
                assert summary["samples"][0]["steps"] == {"fp32": 10, "fp64": 35}
                assert summary["core_ms"] > 0
            else:
                assert summary["core_ms"] is None
    assert len(records) == 8
    assert len({r["match"] for r in records}) == 2


@pytest.mark.parametrize("batch", [None, 32])
def test_vendor_fp64_descriptors(monkeypatch, batch):
    import scipy.sparse as sp
    calls = []
    def prepare(*args, **kwargs):
        calls.append("prepare")
        assert args[0] == "csr" and args[-1] == torch.float64 and kwargs["backend"] == "rocm"
        assert args[5:-1] == (("non", "non") if batch else ("non",))
        assert [t.dtype for t in args[1]] == [torch.float64, torch.int32, torch.int32]
        return SimpleNamespace(metadata={"vendor_backend": "hipsparse"}, run=lambda: args[4].copy_(args[3]),
                               close=lambda: calls.append("close"))

    backend = object.__new__(vendor.HipSparseBackend)
    backend.device, backend.plans = torch.device("cpu"), []
    monkeypatch.setattr(backend, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(vendor, "_helper", lambda: SimpleNamespace(prepare_spmv=prepare, prepare_spmm=prepare))
    product = backend.bind_product(sp.eye(3, format="csr"), PRECISIONS["fp64"],
                                   form="batch" if batch else "vector", batch_size=batch)
    rhs = torch.ones((3, batch) if batch else (3,), dtype=torch.float64)
    out = torch.empty_like(rhs)
    for _ in range(2):
        assert product.apply(rhs, out=out) is out and torch.equal(rhs, out)
    with pytest.raises(ValueError, match="registered"):
        product.apply(rhs.clone(), out=out)
    backend.close()
    assert calls == ["prepare", "close"]


def test_paired_coverage():
    rows = []
    for g, baseline, status in [("a", 4, "PASS"), ("b", 1, "PASS"), ("c", 10, "RANKING_FAIL")]:
        base = dict(graph=g, operator="spmv", match=g, fixed_rounds=None, arm="fp64", status="PASS")
        rows += [dict(base, algorithm=vendor.ALGORITHM, query_ms=baseline, status=status),
                 dict(base, algorithm="alg", query_ms=2, arm="fp32"),
                 dict(base, algorithm="alg", query_ms=1, arm="mixed"),
                 dict(base, algorithm="alg", query_ms=9, match="different" + g)]
    _, summary = paired(rows)
    mixed = next(r for r in summary if r["arm"] == "mixed")
    assert mixed["vendor64_gm"] == pytest.approx(2) and mixed["vendor64_pairs"] == 2
    assert mixed["same32_gm"] == pytest.approx(2) and mixed["same32_pairs"] == 3
    assert mixed["same64_gm"] is None


@pytest.mark.parametrize("crash", [False, True])
def test_missing_vendor_and_crash_recovery(tmp_path, monkeypatch, crash):
    graph = dict(path="mock.mtx", graph_hash="input")
    plan = dict(operators=["spmv"], graphs=[graph], package="simulated", source="test",
                switch_after=10, rounds=45, rejected_graphs=0, probe_only=False)
    registry = {"spmv": discover(Registry(), "spmv")}
    monkeypatch.setattr(collect, "snapshot", lambda package: "test")
    attempts = []

    def launch(root, op, *args):
        if op == "probe":
            collect.write_json(root / "registry.json", registry)
            return 0
        vendor_case = args[1] == "hipsparse"
        start = collect.read(root / "active.json")["next"]
        if not vendor_case:
            attempts.append(start)
        for i, (rec, _, missing) in enumerate(collect.jobs(plan, op, graph, vendor_case, registry)):
            if i < start or missing:
                continue
            if not vendor_case and crash and not start:
                collect.write_json(root / "active.json", dict(next=i + 1, case_id=rec["case_id"]))
                return -11
            result = (dict(status="UNSUPPORTED", reason="hipSPARSE unavailable") if vendor_case
                      else dict(status="PASS", query_ms=1, core_ms=0.9, product_ms=0.01, match=str(rec["fixed_rounds"])))
            collect.append_jsonl(root / "cases.jsonl", dict(rec, **result))
        return 0

    monkeypatch.setattr(collect, "launch", launch)
    assert collect.collect(tmp_path, plan) == (1 if crash else 2)
    audit = collect.read(tmp_path / "audit.json")
    assert audit["planned"] == 3 * 9 * 2 + 2 and not audit["vendor_all_pass"]
    assert audit["counts"].get("MISSING", 0) == int(crash)
    assert len(attempts) == 1 + int(crash)
    import csv
    with (tmp_path / "summary.csv").open(encoding="utf-8-sig") as table:
        assert all(not r["vendor64_gm"] and r["vendor64_pairs"] == "0" for r in csv.DictReader(table))
    assert not list(tmp_path.glob("*.zip")) and not list(tmp_path.glob("*.npy"))
