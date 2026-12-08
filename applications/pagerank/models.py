"""Application data; deliberately free of torch and FlagSparse imports."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GraphCSR:
    n: int
    P64: Any
    dangling: Any
    graph_hash: str
    source_hash: str = ""
    audit: dict = field(default_factory=dict)
    node_ids: Any = None


@dataclass
class QueryBatch:
    V64: Any
    initial64: Any
    query_ids: list[str]
    input_hash: str
    seed_nodes: list = field(default_factory=list)
    id_namespace: str = "matrix_row_0based"


@dataclass(frozen=True)
class PrecisionSpec:
    name: str
    storage_dtype: str
    output_dtype: str
    state_dtype: str
    reduction_policy: str = "state"


PRECISIONS = {
    "fp64": PrecisionSpec("fp64", "float64", "float64", "float64"),
    "fp32": PrecisionSpec("fp32", "float32", "float32", "float32"),
    "fp16_fp16": PrecisionSpec("fp16_fp16", "float16", "float16", "float32"),
    "fp16_fp32": PrecisionSpec("fp16_fp32", "float16", "float32", "float32"),
    "bf16_bf16": PrecisionSpec("bf16_bf16", "bfloat16", "bfloat16", "float32"),
    "bf16_fp32": PrecisionSpec("bf16_fp32", "bfloat16", "float32", "float32"),
}


@dataclass(frozen=True)
class SolveConfig:
    alpha: float = 0.85
    epsilon_l1: float = 1e-6
    max_iter: int = 200
    check_every: int = 5
    scale: float = 1.0
    initial_check: bool = True


@dataclass
class Mode:
    spec: PrecisionSpec
    product: Any
    rhs: Any
    out: Any
    personalization: Any


@dataclass
class SolveResult:
    status: str
    scores: Any
    iterations: int
    trace: list[dict] = field(default_factory=list)
    switches: list[dict] = field(default_factory=list)
    reason: str = ""
    decisions: list[dict] = field(default_factory=list)
    adaptive_profile_ms: float = 0.0
    termination_reason: str = ""
    ranking_trace: list[dict] = field(default_factory=list)
    rank_check_ms: float = 0.0
    rank_confirm_ms: float = 0.0
    rank_output_ms: float = 0.0
    ranking_output: dict | None = None
    phase_timings: dict = field(default_factory=dict)
    runtime_counters: dict = field(default_factory=dict)
