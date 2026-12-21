"""Versioned application runtime presets; offline ranking gates stay unchanged."""
from copy import deepcopy

LEGACY = dict(engine="legacy", preparation="legacy", stop_rule="strict",
              check_policy="periodic", confirm_backoff=1, search_budget=False,
              search_horizon=10, profile_phases=False)
PRESETS = {
    "legacy": LEGACY,
    "optimized": dict(LEGACY,engine="optimized",preparation="compact"),
    "controlled": dict(LEGACY,engine="optimized",preparation="compact",stop_rule="quality",
                       check_policy="on_demand",confirm_backoff=4,search_budget=True),
}
PRESETS["topk"] = dict(PRESETS["controlled"], check_policy="topk")

def preset(name):
    return deepcopy(PRESETS[name])

def validate(options):
    if not isinstance(options,dict) or set(options)!=set(LEGACY):
        raise ValueError("invalid rank_runtime fields")
    for key,allowed in dict(engine={'legacy','optimized'},preparation={'legacy','compact'},
                            stop_rule={'strict','quality'},check_policy={'periodic','on_demand','topk'}).items():
        if options[key] not in allowed:
            raise ValueError(f"invalid rank_runtime.{key}")
    for key in ('confirm_backoff','search_horizon'):
        if type(options[key]) is not int or options[key]<1:
            raise ValueError(f"rank_runtime.{key} must be a positive integer")
    for key in ('search_budget','profile_phases'):
        if type(options[key]) is not bool:
            raise ValueError(f"rank_runtime.{key} must be boolean")
    if options['engine']=='legacy' and (options['stop_rule']!='strict' or options['confirm_backoff']!=1):
        raise ValueError("quality stopping/backoff requires optimized ranking engine")
