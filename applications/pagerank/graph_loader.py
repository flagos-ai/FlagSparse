"""CPU graph validation and original FP64 PageRank transition matrices."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmread

from .models import GraphCSR


REPO_ROOT = Path(__file__).resolve().parents[2]


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_matrix_header(path: str | Path) -> dict:
    """Read dimensions without loading or coalescing MatrixMarket entries."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as source:
        header = source.readline().strip().split()
        if len(header) != 5 or [s.lower() for s in header[:3]] != [
            "%%matrixmarket", "matrix", "coordinate"
        ]:
            raise ValueError("expected a coordinate MatrixMarket matrix")
        field, symmetry = (s.lower() for s in header[3:])
        if field not in {"pattern", "real", "integer"}:
            raise ValueError("PageRank requires real, nonnegative entries; complex input is rejected")
        if symmetry not in {"general", "symmetric"}:
            raise ValueError(f"unsupported MatrixMarket symmetry: {symmetry}")
        for line in source:
            if line.strip() and not line.lstrip().startswith("%"):
                dimensions = line.split()
                if len(dimensions) != 3:
                    raise ValueError("invalid MatrixMarket dimension line")
                nrows, ncols, entries = map(int, dimensions)
                if nrows <= 0 or ncols <= 0 or entries < 0:
                    raise ValueError("matrix dimensions must be positive and entries nonnegative")
                return {"field": field, "symmetry": symmetry,
                        "shape": [nrows, ncols], "stored_entries": entries}
    raise ValueError("missing MatrixMarket dimensions")


def _synthetic(spec: dict) -> tuple[sparse.coo_matrix, dict, str]:
    name = spec["synthetic"]
    if name == "tiny4":
        n, rows, cols = 4, [0, 0, 1, 2], [1, 2, 2, 0]
    elif name == "sink3":
        n, rows, cols = 3, [0, 1], [1, 2]
    elif name == "ranktoy":
        # Connected, asymmetric, deterministic graph with >100 candidates.
        # Unequal in-degrees make global/PPR ranking meaningful without files.
        n, rows, cols = 128, [], []
        for i in range(n):
            for j in {(i + 1) % n, (i * 7 + 3) % n, i % 17, (i * i + 11) % n}:
                rows.append(i)
                cols.append(j)
    elif name == "all_dangling":
        n = spec.get("n", 4)
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
            raise ValueError("synthetic n must be a positive integer")
        n, rows, cols = int(n), [], []
    else:
        raise ValueError(f"unknown synthetic graph: {name}")
    identity = json.dumps({"synthetic": name, "n": n, "rows": rows, "cols": cols},
                          sort_keys=True).encode()
    matrix = sparse.coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n, n))
    return matrix, {"field": "pattern", "symmetry": "general", "shape": [n, n],
                    "stored_entries": len(rows)}, hashlib.sha256(identity).hexdigest()


def _canonical_hash(matrix, dangling, node_ids, semantics: dict) -> str:
    digest = hashlib.sha256(json.dumps(semantics, sort_keys=True).encode())
    digest.update(np.asarray(matrix.shape, dtype="<i8").tobytes())
    for data, dtype in ((matrix.indptr, "<i8"), (matrix.indices, "<i8"),
                        (matrix.data, "<f8"), (dangling, "u1"), (node_ids, "<i8")):
        digest.update(np.asarray(data, dtype=dtype).tobytes())
    return digest.hexdigest()


def load_graph(spec: dict, base_dir: str | Path = REPO_ROOT) -> GraphCSR:
    """Load an explicitly interpreted graph; never turn negative weights positive.

    MatrixMarket expansion is performed once by SciPy. COO values are validated
    before any duplicate summation, so cancelling invalid entries cannot hide.
    """
    if not isinstance(spec, dict):
        raise TypeError("graph spec must be a dictionary")
    if bool(spec.get("path")) == bool(spec.get("synthetic")):
        raise ValueError("specify exactly one of path or synthetic")
    if spec.get("format", "matrix_market") != "matrix_market":
        raise ValueError("only matrix_market inputs are implemented")
    if spec.get("input_kind", "adjacency") != "adjacency":
        raise ValueError("input_kind must be adjacency")
    if spec.get("self_loops", "keep") != "keep":
        raise ValueError("this graph version preserves self loops")
    if spec.get("node_universe", "matrix_shape") != "matrix_shape":
        raise ValueError("this loader preserves the matrix_shape node universe")

    orientation = spec.get("orientation", "row_to_col")
    if orientation not in {"row_to_col", "col_to_row"}:
        raise ValueError("orientation must be row_to_col or col_to_row")
    source_path = None
    if spec.get("synthetic"):
        raw, header, source_hash = _synthetic(spec)
        namespace_default = "synthetic_node_0based"
    else:
        path = Path(spec["path"])
        path = path if path.is_absolute() else Path(base_dir) / path
        path = path.resolve()
        header = inspect_matrix_header(path)
        if header["shape"][0] != header["shape"][1]:
            raise ValueError("PageRank requires a square matrix")
        source_hash = _file_hash(path)
        expected_hash = spec.get("expected_source_hash", spec.get("sha256"))
        if expected_hash and source_hash != expected_hash:
            raise ValueError("source SHA256 does not match graph spec")
        # SciPy 1.14 lacks this keyword; newer versions warn about its default.
        read_options = {"spmatrix": False} if "spmatrix" in inspect.signature(mmread).parameters else {}
        raw = mmread(path, **read_options)
        source_path = str(path)
        namespace_default = "matrix_row_1based"

    if "expected_shape" in spec and list(spec["expected_shape"]) != header["shape"]:
        raise ValueError("source shape does not match expected_shape")
    if "expected_stored_entries" in spec and spec["expected_stored_entries"] != header["stored_entries"]:
        raise ValueError("source entries do not match expected_stored_entries")
    if not sparse.issparse(raw) or raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] <= 0:
        raise ValueError("PageRank requires a nonempty square sparse matrix")
    raw = sparse.coo_matrix(raw, copy=True)
    if np.iscomplexobj(raw.data):
        raise ValueError("complex graph weights are not supported")
    if not np.isfinite(raw.data).all():
        raise ValueError("raw graph entries must be finite")
    if np.any(raw.data < 0):
        raise ValueError("raw graph entries must be nonnegative, before merging duplicates")

    weight_mode = spec.get("weight_mode", "unweighted" if header["field"] == "pattern" else "weighted")
    if weight_mode not in {"unweighted", "weighted"}:
        raise ValueError("weight_mode must be unweighted or weighted")
    duplicate_policy = spec.get("duplicate_policy", "deduplicate" if weight_mode == "unweighted" else "sum")
    if duplicate_policy != ("deduplicate" if weight_mode == "unweighted" else "sum"):
        raise ValueError("unweighted graphs require deduplicate; weighted graphs require sum")
    directed = spec.get("directed", header["symmetry"] != "symmetric")
    if not isinstance(directed, bool):
        raise ValueError("directed must be a boolean")

    expanded_entries = int(raw.nnz)
    explicit_zeros = int(np.count_nonzero(raw.data == 0))
    positive = raw.data > 0
    values = np.asarray(raw.data[positive], dtype=np.float64)
    if weight_mode == "unweighted":
        values = np.ones(values.size, dtype=np.float64)
    adjacency = sparse.coo_matrix((values, (raw.row[positive], raw.col[positive])), shape=raw.shape)
    with np.errstate(over="ignore", invalid="ignore"):
        adjacency = adjacency.tocsr()
        adjacency.sum_duplicates()
    if not np.isfinite(adjacency.data).all():
        raise ValueError("duplicate weight summation overflowed")
    if weight_mode == "unweighted":
        adjacency.data.fill(1.0)
    adjacency.eliminate_zeros()
    adjacency.sort_indices()
    if orientation == "col_to_row":
        adjacency = adjacency.T.tocsr()
        adjacency.sort_indices()
    if not directed and (adjacency != adjacency.T).nnz:
        raise ValueError("directed=false requires symmetric weights; this loader does not invent reverse edges")

    with np.errstate(over="ignore", invalid="ignore"):
        degree = np.asarray(adjacency.sum(axis=1), dtype=np.float64).ravel()
    if not np.isfinite(degree).all():
        raise ValueError("outgoing weight sums must be finite")
    dangling = degree == 0
    transition = adjacency.copy()
    denominators = np.repeat(degree, np.diff(adjacency.indptr))
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        transition.data /= denominators
    if not np.isfinite(transition.data).all() or np.any(transition.data == 0):
        raise ValueError("normalization overflow or positive-to-zero underflow; original reference would lose edges")
    transition = transition.T.tocsr()
    transition.sort_indices()
    column_sums = np.asarray(transition.sum(axis=0)).ravel()
    expected_sums = (~dangling).astype(np.float64)
    column_error = float(np.max(np.abs(column_sums - expected_sums)))
    if not np.allclose(column_sums, expected_sums, rtol=1e-10, atol=1e-14):
        raise ValueError("normalized transition column sums are invalid")

    namespace = spec.get("id_namespace", namespace_default)
    if namespace not in {"matrix_row_1based", "matrix_row_0based", "synthetic_node_0based"}:
        raise ValueError("unsupported id_namespace; an explicit original-node mapping is not available")
    node_ids = np.arange(raw.shape[0], dtype=np.int64) + (namespace == "matrix_row_1based")
    semantics = {"orientation": orientation, "directed": directed, "weight_mode": weight_mode,
                 "duplicate_policy": duplicate_policy, "node_universe": "matrix_shape",
                 "self_loops": "keep", "id_namespace": namespace}
    graph_hash = _canonical_hash(transition, dangling, node_ids, semantics)
    row_lengths = np.diff(transition.indptr)
    out_lengths = np.diff(adjacency.indptr)
    isolated = dangling & (row_lengths == 0)
    audit = {"id": spec.get("id", spec.get("synthetic", Path(source_path).stem if source_path else "graph")),
             "source_path": source_path, "source_url": spec.get("source_url"),
             "source_hash": source_hash, "graph_hash": graph_hash, "header": header,
             "n": int(raw.shape[0]), "shape": list(raw.shape), "nnz": int(transition.nnz),
             "stored_entries": header["stored_entries"], "expanded_entries": expanded_entries,
             "explicit_zero_entries": explicit_zeros,
             "duplicate_entries_merged": expanded_entries - explicit_zeros - int(adjacency.nnz),
             "self_loops": int(np.count_nonzero(adjacency.diagonal())),
             "dangling_count": int(np.count_nonzero(dangling)),
             "isolated_count": int(np.count_nonzero(isolated)),
             "max_transition_column_sum_error": column_error,
             "adjacency_max_row_nnz": int(out_lengths.max()),
             "transition_max_row_nnz": int(row_lengths.max()),
             "transition_mean_row_nnz": float(row_lengths.mean()),
             "orientation_defaulted": "orientation" not in spec, "semantics": semantics,
             "id_namespace": namespace, "status": "PASS"}
    for array in (transition.data, transition.indices, transition.indptr, dangling, node_ids):
        array.flags.writeable = False
    return GraphCSR(n=int(raw.shape[0]), P64=transition, dangling=dangling,
                    graph_hash=graph_hash, source_hash=source_hash, audit=audit, node_ids=node_ids)


def audit_graph(spec: dict, base_dir: str | Path = REPO_ROOT) -> dict:
    """Audit the same data transformations that will be used by the solver."""
    return load_graph(spec, base_dir=base_dir).audit
