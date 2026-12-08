"""JSON and CLI configuration. This module never initializes a GPU."""

import copy
import json
import math
from pathlib import Path

from .models import PRECISIONS, SolveConfig
from .ranking_options import LEGACY, validate as validate_runtime

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "schema_version": 1, "experiment_id": "pagerank", "task": "pr",
    "execution": {"provider": "flagsparse", "device": "cuda:0", "algorithm": "auto",
                  "product_mode": None, "profile": None, "algorithm_config": {}},
    "precisions": ["fp64", "fp32"], "batch_sizes": [8],
    "alpha": 0.85, "epsilon_l1": 1e-6, "max_iter": 200, "check_every": 5,
    "initial_check": True, "repeat": 5, "warmup_steps": 2, "run_order_seed": 42,
    "personalization": {"kind": "auto"}, "initialization": {"kind": "personalization"},
    "policy": {"kind": "fixed"}, "scale": {"kind": "none"},
    "reference": {"epsilon_l1": 1e-12, "max_iter": 2000},
    "online_check": {"placement": "device", "algorithm": "auto"},
    "goal": "numerical",
    "rank_runtime": dict(LEGACY),
    "ranking": {"k": 100, "min_recall": 0.99, "min_ndcg": 0.99,
                "stable_checks": 3, "exclude_seeds": True},
}


def merged(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merged(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_path(path, base_dir=REPO_ROOT):
    path = Path(path).expanduser()
    return path if path.is_absolute() else Path(base_dir) / path


def load_config(path=None, overrides=None):
    raw = {}
    if path:
        raw = json.loads(resolve_path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("configuration must be a JSON object")
        unknown = set(raw) - (set(DEFAULTS) | {"graph", "manifest", "graph_ids"})
        if unknown:
            raise ValueError(f"unknown configuration fields: {sorted(unknown)}")
    cfg = merged(merged(DEFAULTS, raw), overrides or {})
    # Selecting another policy replaces its schema, not just its name. Keep
    # partial tuning overrides when the policy kind itself was not changed.
    requested_policy = (overrides or {}).get("policy", {})
    if "kind" in requested_policy and requested_policy["kind"] != raw.get("policy", DEFAULTS["policy"]).get("kind"):
        cfg["policy"] = copy.deepcopy(requested_policy)
    validate_config(cfg)
    return cfg


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def algorithm_tokens(value):
    if not isinstance(value, (str, list, tuple)):
        raise ValueError("algorithm selection must be a string or list")
    tokens = [s.strip() for s in value.split(",")] if isinstance(value, str) else list(value)
    tokens = ["auto" if s == "default" else s for s in tokens]
    if not tokens or any(not isinstance(s, str) or not s for s in tokens):
        raise ValueError("algorithm selection cannot be empty")
    if len(set(tokens)) != len(tokens) or ("all" in tokens and len(tokens) != 1):
        raise ValueError("use one of auto, all, or a comma-separated list without duplicates")
    return tokens


def validate_config(cfg):
    unknown = set(cfg) - (set(DEFAULTS) | {"graph", "manifest", "graph_ids"})
    if unknown:
        raise ValueError(f"unknown configuration fields: {sorted(unknown)}")
    nested = {
        "execution": set(DEFAULTS["execution"]),
        "personalization": {"kind", "seed_nodes"}, "initialization": {"kind"},
        "reference": {"kind", "epsilon_l1", "max_iter"},
        "online_check": {"kind", "placement", "algorithm"},
        "ranking": set(DEFAULTS["ranking"]),
        "rank_runtime": set(LEGACY),
        "policy": {"kind", "start_precision", "switches", "candidates", "theta", "probe_repeats", "horizon",
                   "probe_strategy", "probe_interval", "timing_refresh_interval", "min_gain"},
    }
    for key, allowed in nested.items():
        if not isinstance(cfg[key], dict) or set(cfg[key]) - allowed:
            raise ValueError(f"invalid or unknown fields in {key}")
    if type(cfg["schema_version"]) is not int or cfg["schema_version"] != 1:
        raise ValueError("only schema_version=1 is supported")
    if cfg["task"] not in {"pr", "ppr"}:
        raise ValueError("task must be pr or ppr")
    if cfg["goal"] not in {"numerical", "ranking"}:
        raise ValueError("goal must be numerical or ranking")
    from .ranking import RankingProtocol
    RankingProtocol(**cfg["ranking"])
    validate_runtime(cfg["rank_runtime"])
    if cfg["goal"] != "ranking" and cfg["rank_runtime"] != LEGACY:
        raise ValueError("rank_runtime requires goal=ranking")
    alpha = cfg["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 <= alpha < 1:
        raise ValueError("alpha must satisfy 0 <= alpha < 1")
    for name, value in [("epsilon_l1", cfg["epsilon_l1"]), ("reference epsilon_l1", cfg["reference"]["epsilon_l1"])]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("max_iter", "check_every", "repeat"):
        _positive_integer(cfg[name], name)
    _positive_integer(cfg["reference"]["max_iter"], "reference max_iter")
    if type(cfg["warmup_steps"]) is not int or cfg["warmup_steps"] < 0:
        raise ValueError("warmup_steps must be a nonnegative integer")
    if type(cfg["run_order_seed"]) is not int or cfg["run_order_seed"] < 0:
        raise ValueError("run_order_seed must be a nonnegative integer")
    if type(cfg["initial_check"]) is not bool:
        raise ValueError("initial_check must be boolean")
    modes = cfg["precisions"]
    if not isinstance(modes, list) or not modes or len(set(modes)) != len(modes) or set(modes) - set(PRECISIONS):
        raise ValueError(f"precisions must be a nonempty unique subset of {list(PRECISIONS)}")
    batches = cfg["batch_sizes"]
    if not isinstance(batches, list) or not batches:
        raise ValueError("batch_sizes must be a nonempty list")
    for batch in batches:
        _positive_integer(batch, "batch_size")
    if len(set(batches)) != len(batches):
        raise ValueError("batch_sizes cannot contain duplicates")
    execution = cfg["execution"]
    if execution["provider"] not in {"flagsparse", "torch"}:
        raise ValueError("provider must be flagsparse or torch")
    if not isinstance(execution["device"], str) or not execution["device"]:
        raise ValueError("execution.device must be a nonempty device string")
    if cfg["reference"].get("kind", "cpu_float64") != "cpu_float64":
        raise ValueError("the independent reference kind must be cpu_float64")
    if cfg["online_check"].get("kind", "original_fp64") != "original_fp64":
        raise ValueError("online_check.kind must be original_fp64")
    algorithm_tokens(execution["algorithm"])
    if not isinstance(execution["algorithm_config"], dict):
        raise ValueError("algorithm_config must be an object")
    mode = execution["product_mode"] or ("spmv" if cfg["task"] == "pr" else "spmm")
    if mode not in ({"spmv"} if cfg["task"] == "pr" else {"spmm", "columnwise_spmv"}):
        raise ValueError("pr requires spmv; ppr requires spmm or columnwise_spmv")
    execution["product_mode"] = mode
    if cfg["online_check"]["placement"] not in {"cpu", "device"}:
        raise ValueError("online_check placement must be cpu or device")
    check_tokens = algorithm_tokens(cfg["online_check"]["algorithm"])
    if len(check_tokens) != 1 or check_tokens == ["all"]:
        raise ValueError("the checker must use one fixed algorithm")
    cfg["online_check"]["algorithm"] = check_tokens[0]
    policy = cfg["policy"]
    if policy["kind"] not in {"fixed", "fixed_switch", "adaptive_error", "adaptive_cost", "adaptive_rank_cost"}:
        raise ValueError("unknown precision policy")
    if policy["kind"] == "fixed_switch":
        if set(policy) - {"kind", "start_precision", "switches"}:
            raise ValueError("fixed_switch cannot contain adaptive parameters")
        from .precision_policy import FixedSwitchPolicy
        FixedSwitchPolicy(policy.get("start_precision"), policy.get("switches", []))
    elif policy["kind"].startswith("adaptive_"):
        if set(policy) - {"kind", "candidates", "theta", "probe_repeats", "horizon", "probe_strategy",
                          "probe_interval", "timing_refresh_interval", "min_gain"}:
            raise ValueError("adaptive policies cannot contain a fixed switch schedule")
        if not cfg["initial_check"]:
            raise ValueError("adaptive policies require the initial original-problem residual check")
        from .precision_policy import AdaptivePolicy
        rank_policy = policy["kind"] == "adaptive_rank_cost"
        if rank_policy and cfg["goal"] != "ranking":
            raise ValueError("adaptive_rank_cost requires goal=ranking")
        policy.setdefault("candidates", ["fp16_fp32", "fp32", "fp64"] if rank_policy else
                          ["fp16_fp32", "bf16_fp32", "fp32", "fp64"])
        policy.setdefault("theta", 0.05)
        policy.setdefault("probe_repeats", 2)
        policy.setdefault("horizon", None)
        policy.setdefault("probe_strategy", "cached" if rank_policy else "legacy")
        policy.setdefault("probe_interval", None)
        policy.setdefault("timing_refresh_interval", 50)
        policy.setdefault("min_gain", 0.0)
        AdaptivePolicy(**policy)
        if policy["probe_interval"] is not None and policy["probe_interval"] % cfg["check_every"]:
            raise ValueError("adaptive probe_interval must be a multiple of check_every")
    elif set(policy) - {"kind"}:
        raise ValueError("fixed policy cannot contain schedule or adaptive parameters")
    for obj, allowed, label in [
        (cfg["personalization"], {"auto", "uniform", "seed", "random"}, "personalization"),
        (cfg["initialization"], {"personalization", "uniform", "random"}, "initialization"),
    ]:
        if obj.get("kind") not in allowed:
            raise ValueError(f"invalid {label}")
    resolve_scale(cfg, 4)  # Validate kind/value without touching graph data.


def resolve_scale(cfg, n):
    scale = cfg["scale"]
    if isinstance(scale, dict):
        kind = scale.get("kind")
        if kind == "none":
            value = 1.0
        elif kind == "n":
            value = n
        elif kind == "fixed":
            value = scale.get("value")
        else:
            raise ValueError("scale.kind must be none, n, or fixed")
    else:
        value = scale
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("scale must be finite and positive")
    return float(value)


def solve_config(cfg, n):
    return SolveConfig(alpha=cfg["alpha"], epsilon_l1=cfg["epsilon_l1"],
                       max_iter=cfg["max_iter"], check_every=cfg["check_every"],
                       scale=resolve_scale(cfg, n), initial_check=cfg["initial_check"])


def graph_specs(cfg):
    if cfg.get("manifest"):
        document = json.loads(resolve_path(cfg["manifest"]).read_text(encoding="utf-8"))
        specs = document["graphs"]
        ids = [s["id"] for s in specs]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate graph IDs in manifest")
        requested = cfg.get("graph_ids")
        if requested:
            if set(requested) - set(ids):
                raise ValueError("requested graph IDs are missing from manifest")
            specs = [s for s in specs if s["id"] in requested]
    else:
        specs = [cfg.get("graph") or {"id": "tiny4", "synthetic": "tiny4", "weight_mode": "unweighted"}]
    if not specs:
        raise ValueError("no graphs selected")
    return specs
