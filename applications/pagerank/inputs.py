"""Frozen CPU FP64 personalization and initial probability distributions."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from .models import QueryBatch


def validate_probabilities(array) -> None:
    values = np.asarray(array)
    if np.iscomplexobj(values) or values.ndim not in (1, 2) or not values.shape[0]:
        raise ValueError("probabilities must be a real nonempty vector or matrix")
    if values.ndim == 2 and not values.shape[1]:
        raise ValueError("probability matrix must have at least one column")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    sums = values.sum(axis=0, dtype=np.float64)
    if not np.allclose(sums, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("each probability column must sum to one; external inputs are not silently normalized")


def _rng(seed: int, stream: int, column: int):
    return np.random.default_rng(np.random.SeedSequence([seed, stream, column]))


def _random_probability(n, seed, stream, column):
    values = _rng(seed, stream, column).random(n)
    total = values.sum(dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("random probability construction produced invalid mass")
    return values / total


def make_queries(graph, *, task="pr", batch_size=1, seed=42,
                 personalization=None, initialization="personalization", seed_nodes=None) -> QueryBatch:
    """Create reproducible columns; increasing B preserves existing column inputs.

    Node identifiers refer to graph.node_ids, not an assumed SNAP numbering.
    Default PR personalization is uniform; default PPR selects seed vertices.
    Repeated seed vertices are allowed, including when B exceeds N, and recorded.
    """
    if task not in {"pr", "ppr"}:
        raise ValueError("task must be pr or ppr")
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if task == "pr" and batch_size != 1:
        raise ValueError("ordinary PR uses one vector; use task=ppr for multiple queries")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if personalization in (None, "auto"):
        personalization = "uniform" if task == "pr" else "seed"
    if personalization not in {"uniform", "seed", "random"}:
        raise ValueError("unknown personalization kind")
    if initialization not in {"personalization", "uniform", "random"}:
        raise ValueError("unknown initialization kind")
    if seed_nodes is not None and personalization != "seed":
        raise ValueError("seed_nodes requires seed personalization")
    n, batch_size, seed = int(graph.n), int(batch_size), int(seed)
    if n <= 0:
        raise ValueError("graph must have at least one node")
    node_ids = np.asarray(graph.node_ids if graph.node_ids is not None else np.arange(n))
    if node_ids.shape != (n,) or len(np.unique(node_ids)) != n:
        raise ValueError("graph node identifiers must be unique and match graph size")
    # The loader uses contiguous matrix-row IDs. Avoid a large Python dictionary
    # for uniform inputs and retain a mapping only for noncontiguous external IDs.
    contiguous = np.array_equal(node_ids, np.arange(n, dtype=np.int64) + int(node_ids[0]))
    id_to_index = ({int(node): index for index, node in enumerate(node_ids)}
                   if personalization == "seed" and not contiguous else None)

    def node_index(node):
        if contiguous:
            index = node - int(node_ids[0])
            return index if 0 <= index < n else None
        return id_to_index.get(node)
    if seed_nodes is not None:
        if isinstance(seed_nodes, (int, np.integer)):
            seed_nodes = [seed_nodes]
        if len(seed_nodes) < batch_size:
            raise ValueError("seed_nodes must cover every requested query column")

    v = np.empty((n, batch_size), dtype=np.float64)
    initial = np.empty_like(v)
    used_seeds, query_ids = [], []
    for column in range(batch_size):
        if personalization == "uniform":
            v[:, column] = 1.0 / n
        elif personalization == "random":
            v[:, column] = _random_probability(n, seed, 1, column)
        else:
            chosen = (seed_nodes[column] if seed_nodes is not None
                      else int(node_ids[_rng(seed, 0, column).integers(n)]))
            group = list(chosen) if isinstance(chosen, (list, tuple, np.ndarray)) else [chosen]
            if not group or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in group):
                raise ValueError("seed IDs must be nonempty integer nodes/groups")
            group = [int(x) for x in group]
            if len(set(group)) != len(group):
                raise ValueError("a seed group must not contain duplicate node IDs")
            indices = [node_index(x) for x in group]
            if any(index is None for index in indices):
                raise ValueError("seed node does not exist in the graph's declared ID namespace")
            v[:, column] = 0
            v[indices, column] = 1.0 / len(group)
            used_seeds.append(group[0] if len(group) == 1 else group)
        query_ids.append(f"q{column:04d}:{personalization}")
        if initialization == "personalization":
            initial[:, column] = v[:, column]
        elif initialization == "uniform":
            initial[:, column] = 1.0 / n
        else:
            initial[:, column] = _random_probability(n, seed, 2, column)

    if task == "pr":
        v, initial = v[:, 0].copy(), initial[:, 0].copy()
    validate_probabilities(v)
    validate_probabilities(initial)
    namespace = graph.audit.get("id_namespace", "matrix_row_0based")
    digest = hashlib.sha256(json.dumps({"graph_hash": graph.graph_hash, "task": task,
                                        "query_ids": query_ids, "seed_nodes": used_seeds,
                                        "id_namespace": namespace}, sort_keys=True).encode())
    for array in (v, initial):
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(np.asarray(array, dtype="<f8").tobytes(order="C"))
        array.flags.writeable = False
    return QueryBatch(V64=v, initial64=initial, query_ids=query_ids,
                      input_hash=digest.hexdigest(), seed_nodes=used_seeds,
                      id_namespace=namespace)
