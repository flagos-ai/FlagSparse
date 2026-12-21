"""Optimization must preserve ranking semantics and expose its real costs."""
import json
import math

import numpy as np
import pytest
torch=pytest.importorskip('torch')
from applications.pagerank.ranking import RankingProtocol
from applications.pagerank.ranking_runtime import RankingMonitor
from applications.pagerank.ranking_optimized import OptimizedRankingMonitor
from applications.pagerank.ranking_options import preset
from applications.pagerank.tests.solver_cpu.test_adaptive_solver import fixture
from applications.pagerank.precision_policy import FixedPolicy, AdaptivePolicy
from applications.pagerank.models import SolveConfig
from applications.pagerank.pagerank import solve

pytestmark=pytest.mark.solver_cpu

@pytest.fixture(autouse=True)
def one_thread():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)

@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('pattern',['random','ties','zero_tail','invalid','negative'])
def test_batched_topk_matches_legacy_with_masks(dtype,pattern):
    g=torch.Generator().manual_seed(5)
    v=torch.rand(128,4,generator=g,dtype=dtype)
    if pattern=='ties': v=(v*5).floor()
    if pattern=='zero_tail': v[20:]=0
    if pattern=='invalid': v[2,1]=float('nan')
    if pattern=='negative': v[2,1]=-1
    protocol=RankingProtocol(k=30)
    old=RankingMonitor(protocol,[[0],[1],[2],[3]])
    new=OptimizedRankingMonitor(protocol,[[0],[1],[2],[3]])
    a,b=old.extract(v),new.extract(v)
    for key in ('ids','scores','gaps','valid_by_column','finite_by_column','candidate_counts'):
        assert a[key]==b[key],key
    if pattern not in ('invalid','negative'):
        a,b=old.compare_step(v,v.double()),new.compare_step(v,v.double())
        assert a['feasible_by_column']==b['feasible_by_column']
        np.testing.assert_allclose(a['ndcg_by_column'],b['ndcg_by_column'],atol=1e-14,rtol=0)
        assert a['recall_by_column']==b['recall_by_column']

def test_cache_scope_mutation_and_no_candidate_tensor_retention():
    v=torch.arange(1,129,dtype=torch.float64)
    m=OptimizedRankingMonitor(RankingProtocol(k=5))
    class Checker:
        def reference_step(self,state,scale=1): return state.clone()
    m.begin_checkpoint(); m.observe(v,iteration=0,checker=Checker())
    first=m.extractions
    m.extract(v)
    assert m.extractions==first and m.cache_hits>0
    ref=v.clone()
    for i in range(5): m.compare_step(v.clone(),ref)
    assert len(m._cache)==2  # accepted state and reference only, not N*B trials
    v[0]=10000
    assert m.extract(v)['ids'][0][0]==0
    m.begin_checkpoint()
    assert not m._cache
    m.reset()
    assert m.extractions==m.cache_hits==0

def test_optimized_strict_preserves_fixed_solution_and_reuses_output():
    _,_,_,v,d,modes,checker=fixture(batch=2,names=('fp32',))
    args=dict(initial_state=v,dangling=d,modes=modes,checker=checker,policy=FixedPolicy('fp32'),
              config=SolveConfig(max_iter=100,check_every=5))
    protocol=RankingProtocol(k=2)
    old=solve(**args,ranking_monitor=RankingMonitor(protocol))
    new=solve(**args,ranking_monitor=OptimizedRankingMonitor(protocol),runtime=preset('optimized'))
    assert old.iterations==new.iterations and old.termination_reason==new.termination_reason
    torch.testing.assert_close(old.scores,new.scores,atol=0,rtol=0)
    assert new.runtime_counters['topk_cache_hits']>0
    assert new.ranking_output['cache_reused']
    assert new.phase_timings['fp64_checker_ms']>0
    assert new.phase_timings['formal_iteration_ms'] is None

def test_topk_timer_stops_before_offline_full_vector_conversion(monkeypatch):
    _, _, _, v, d, modes, checker = fixture(batch=2, names=('fp32',))
    events = []
    monitor = OptimizedRankingMonitor(RankingProtocol(k=2))
    original = torch.Tensor.double

    def after_output(timestamp):
        assert timestamp > 0
        assert monitor.extractions == 1
        events.append("ready")

    def record_double(tensor, *args, **kwargs):
        if events and tensor.shape == v.shape:
            events.append("scores")
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "double", record_double)
    result = solve(initial_state=v, dangling=d, modes=modes, checker=checker, policy=FixedPolicy("fp32"),
                   config=SolveConfig(max_iter=5, check_every=5), fixed_rounds=5, ranking_monitor=monitor,
                   runtime=preset("topk"), on_ranking_ready=after_output)
    assert events == ["ready", "scores"]
    assert result.scores.dtype == torch.float64 and result.ranking_output["valid"]
    assert result.runtime_counters["fp64_checker_calls"] == 0


def test_on_demand_checks_and_profile_counts_are_real():
    _,_,_,v,d,modes,checker=fixture(batch=2,names=('fp64',))
    runtime=preset('controlled');runtime['profile_phases']=True
    result=solve(initial_state=v,dangling=d,modes=modes,checker=checker,policy=FixedPolicy('fp64'),
        config=SolveConfig(max_iter=100,check_every=5),
        ranking_monitor=OptimizedRankingMonitor(RankingProtocol(k=2),stop_rule='quality',confirm_backoff=4),runtime=runtime)
    assert result.status=='PASS'
    assert result.runtime_counters['fp64_checker_calls'] < len(result.trace)
    assert result.phase_timings['formal_iteration_ms']>0
    assert result.phase_timings['checker_inside_confirmation_ms']>0
    assert result.phase_timings['ranking_confirm_exclusive_ms']>=0
    assert any(x['max_rho_l1'] is None for x in result.trace)

def test_confirmation_backoff_never_turns_failure_into_ready_and_forces_final_check():
    v=torch.tensor([.8,.1,.06,.04],dtype=torch.float64)
    class Rejecting:
        calls=0
        def reference_step(self,state,scale=1):
            self.calls+=1
            return state.flip(0).clone()
    checker=Rejecting()
    m=OptimizedRankingMonitor(RankingProtocol(k=2),confirm_backoff=4)
    for i in range(20):
        m.begin_checkpoint()
        assert not m.observe(v,iteration=i,checker=checker)['ready']
    assert m.confirm_skips>0 and checker.calls<18
    count=checker.calls
    m.force_confirmation=True;m.begin_checkpoint()
    assert not m.observe(v,iteration=20,checker=checker)['ready']
    assert checker.calls==count+1


def test_local_quality_window_accepts_near_tie_swaps_but_strict_window_does_not():
    class Identity:
        def reference_step(self,state,scale=1): return state.clone()
    strict=OptimizedRankingMonitor(RankingProtocol(k=2))
    relaxed=OptimizedRankingMonitor(RankingProtocol(k=2),stop_rule='quality')
    for i in range(4):
        v=torch.tensor([.4999,.5,.0001] if i%2 else [.5,.4999,.0001],dtype=torch.float64)
        strict.begin_checkpoint();relaxed.begin_checkpoint()
        assert not strict.observe(v,iteration=i,checker=Identity())['ready']
        result=relaxed.observe(v,iteration=i,checker=Identity())
        assert result['ready']==(i==3)


def test_zero_candidate_domain_gains_remain_unqualified_and_json_safe():
    v=torch.tensor([1.,0.,0.,0.],dtype=torch.float64)
    m=OptimizedRankingMonitor(RankingProtocol(k=2),excluded_nodes=[0])
    r=m.compare_step(v,v.clone())
    assert not r['feasible'] and r['ndcg_by_column']==[None]
    json.dumps(r,allow_nan=False)

@pytest.mark.parametrize('personalization,initialization,task',[
    ('seed','personalization','ppr'),('seed','uniform','ppr'),('uniform','uniform','pr'),
    ('random','random','ppr'),('uniform','personalization','ppr')])
def test_compact_request_matches_registered_query(personalization,initialization,task):
    from applications.pagerank.config import load_config
    from applications.pagerank.benchmark import queries_for
    from applications.pagerank.graph_loader import load_graph
    from applications.pagerank.query_runtime import QueryRuntime
    graph=load_graph({'synthetic':'ranktoy'})
    cfg=load_config(overrides=dict(goal='ranking',task=task,personalization={'kind':personalization},
        initialization={'kind':initialization}))
    queries=queries_for(graph,cfg,1 if task=='pr' else 4)
    runtime=QueryRuntime(graph,queries,cfg,'cpu')
    for _ in range(2):
        initial,v,ms=runtime.materialize()
        np.testing.assert_array_equal(initial.numpy(),queries.initial64)
        np.testing.assert_array_equal(v.numpy(),queries.V64)
        assert ms>0
        initial.fill_(-99);v.fill_(-99)

def test_cost_budget_defers_optional_search_but_failed_guard_escalates():
    from applications.pagerank import adaptive
    _,_,_,v,d,modes,checker=fixture(names=('fp32','fp64'))
    class Guard:
        fail=False
        def compare_step(self,candidate,reference,scale=1):
            good=not self.fail or candidate.dtype==torch.float64
            return dict(feasible=good,feasible_by_column=[good],recall_tie_at_k_by_column=[1 if good else 0],ndcg_ref_at_k_by_column=[1.])
    guard=Guard(); cache={}
    control={'step_estimates':{'fp32':1.,'fp64':1.1},'full_search_ms':1000.,'switch_ms':0.,'last_full_iteration':0}
    args=dict(state=v.float(),current_precision='fp32',modes=modes,checker=checker,dangling=d,
        config=SolveConfig(),rho_l1_by_column=(1.,),timing_cache=cache,search_control=control,
        ranking_monitor=guard,policy=AdaptivePolicy(kind='adaptive_rank_cost',candidates=list(modes),probe_strategy='cached',probe_repeats=1))
    r=adaptive.probe_checkpoint(**args,iterations=10)
    assert r['search_deferred'] and r['probe_scope']=='current_only'
    guard.fail=True
    r=adaptive.probe_checkpoint(**args,iterations=20)
    assert r['probe_scope']=='guard_escalated' and r['selected_precision']=='fp64'

@pytest.mark.parametrize('variant',['optimized','controlled'])
def test_real_optimized_cli_and_compact_storage(tmp_path,variant):
    from applications.pagerank.benchmark import main
    out=tmp_path/variant
    assert main(['run','--synthetic','ranktoy','--goal','ranking','--rank-runtime',variant,
        '--backend','torch','--device','cpu','--online-check','cpu','--operator','spmm','--batch-sizes','4',
        '--policy','adaptive_rank_cost','--adaptive-candidates','fp32,fp64','--repeat','1','--max-iter','150',
        '--output',str(out)])==0
    r=json.loads((out/'application.jsonl').read_text())
    assert r['ranking_quality']=='PASS' and r['rank_runtime']['engine']=='optimized'
    assert r['rank_timing_contract']=='registered_query_to_host_topk_v3'
    assert r['post_query_diagnostics_ms'] > 0
    assert r['rank_query_wall_ms'] == pytest.approx(r['query_prepare_ms'] + r['rank_solve_wall_ms'])
    assert r['runtime_counters']['topk_cache_hits']>0
    assert r['query_cpu_materialization_ms']==0
    assert not list(out.rglob('*.npy')) and not (out/'bundle.zip').exists()
