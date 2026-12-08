import pytest
from applications.pagerank.benchmark import parser,configuration
from applications.pagerank.collect_experiments import parser as cp,build_plan
from applications.pagerank.config import load_config
from applications.pagerank.ranking_options import preset
from applications.pagerank.ranking_runner import protocol_identity

@pytest.mark.parametrize('name',['legacy','optimized','controlled'])
def test_presets_propagate_through_all_seven_controls(tmp_path,name):
    plan=build_plan(cp().parse_args(['--suite','ranking','--stage','ppr','--matrix','tests/data/amazon0601.mtx','--rank-runtime',name,
                                   '--output',str(tmp_path/'out')]))
    configs=[configuration(parser().parse_args(c['argv'][3:])) for c in plan['commands'] if c['kind']=='run']
    assert len(configs)==7 and all(c['rank_runtime']==preset(name) for c in configs)
    assert len({protocol_identity(c) for c in configs})==1
    assert all(c['ranking']['min_recall']==.99 and c['ranking']['min_ndcg']==.99 for c in configs)

def test_runtime_and_profiling_cannot_mix_comparison_protocols():
    configs=[load_config(overrides={'goal':'ranking','rank_runtime':preset(n)}) for n in ['legacy','optimized','controlled']]
    profile=load_config(overrides={'goal':'ranking','rank_runtime':dict(preset('optimized'),profile_phases=True)})
    assert len({protocol_identity(c) for c in [*configs,profile]})==4

@pytest.mark.parametrize('patch',[{'engine':'oops'},{'confirm_backoff':0},{'search_horizon':False},
                                  {'profile_phases':1},{'stop_rule':'quality'}])
def test_invalid_runtime_settings_rejected(patch):
    with pytest.raises(ValueError):
        load_config(overrides={'goal':'ranking','rank_runtime':patch})

def test_numerical_command_cannot_silently_accept_runtime_flags(tmp_path):
    with pytest.raises(ValueError):
        configuration(parser().parse_args(['run','--synthetic','ranktoy','--rank-runtime','controlled','--output',str(tmp_path)]))
    with pytest.raises(ValueError):
        build_plan(cp().parse_args(['--rank-runtime','controlled','--output',str(tmp_path)]))
