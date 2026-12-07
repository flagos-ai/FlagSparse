"""Verify the loaded Triton belongs to FlagTree installed in this environment.

No GPU runtime is initialized here. Distribution presence alone is insufficient:
an upstream Triton can overwrite the same import package while FlagTree's
metadata remains installed. Wheel files are checked against FlagTree's RECORD;
editable installs must point to the actual source tree through direct_url.json.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlparse
from urllib.request import url2pathname


def _same_path(left, right):
    """Recognize symlinks and bind-mount aliases without rewriting launch paths."""
    left, right = Path(left), Path(right)
    try:
        return left.samefile(right)
    except OSError:
        return left.resolve() == right.resolve()


def _inside(path, directory):
    path, directory = Path(path).resolve(), Path(directory).resolve()
    if path.is_relative_to(directory):
        return True
    # resolve() cannot normalize two bind mounts of the same directory. Match
    # an ancestor's filesystem identity instead of rejecting that environment.
    return any(_same_path(parent, directory) for parent in (path, *path.parents))


def _metadata_path(distribution):
    for entry in distribution.files or ():
        if entry.name == "METADATA" and any(part.endswith(".dist-info") for part in entry.parts):
            return Path(distribution.locate_file(entry)).parent.resolve()
    # Editable dist-info can have no package files in RECORD. PathDistribution
    # uses _path for its metadata location; record that location, never infer it
    # from an unrelated package's origin.
    path = getattr(distribution, "_path", None)
    return Path(path).resolve() if path is not None else None


def _record_evidence(distribution, path):
    target = Path(path).resolve()
    entry = next((item for item in distribution.files or ()
                  if _same_path(distribution.locate_file(item), target)), None)
    if entry is None:
        return {"path": str(target), "verified": False, "reason": "not_owned_by_flagtree_record"}
    if entry.hash is None:
        return {"path": str(target), "record_entry": str(entry), "verified": False,
                "reason": "record_hash_missing"}
    try:
        digest = hashlib.new(entry.hash.mode, target.read_bytes()).digest()
        actual = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    except (OSError, ValueError) as exc:
        return {"path": str(target), "verified": False, "reason": str(exc)}
    return {"path": str(target), "record_entry": str(entry), "hash_algorithm": entry.hash.mode,
            "record_hash": entry.hash.value, "actual_hash": actual,
            "verified": actual == entry.hash.value,
            "reason": None if actual == entry.hash.value else "record_hash_mismatch"}


def _editable_root(distribution):
    text = distribution.read_text("direct_url.json")
    if not text:
        return None
    document = json.loads(text)
    if document.get("dir_info", {}).get("editable") is not True:
        return None
    parsed = urlparse(document["url"])
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        raise ValueError("editable FlagTree requires a local file direct_url")
    return Path(url2pathname(parsed.path)).resolve()


def collect_flagtree_identity():
    """Inspect the actual imported package and return JSON-safe evidence.

    ``executable`` is intentionally not resolved: resolving a venv's Python
    symlink changes which environment a subsequently launched child discovers.
    Source paths are resolved only for ownership comparisons.
    """
    result = {"schema_version": 1, "executable": sys.executable,
              "prefix": sys.prefix, "base_prefix": sys.base_prefix,
              "virtual_env": os.environ.get("VIRTUAL_ENV"),
              "conda_prefix": os.environ.get("CONDA_PREFIX"),
              "triton": {}, "flagtree": {}, "markers": [],
              "ownership": {"kind": "unverified", "verified": False, "evidence": []},
              "errors": []}
    errors = result["errors"]
    if result["virtual_env"] and not _same_path(result["virtual_env"], sys.prefix):
        errors.append("VIRTUAL_ENV does not match sys.prefix; the selected Python is outside the activated virtual environment")
    try:
        distribution = importlib.metadata.distribution("flagtree")
        metadata = _metadata_path(distribution)
        distribution_root = Path(distribution.locate_file("")).resolve()
        result["flagtree"] = {"version": distribution.version,
                              "distribution_root": str(distribution_root),
                              "metadata_path": None if metadata is None else str(metadata)}
        if metadata is None or not _inside(metadata, sys.prefix):
            errors.append("FlagTree distribution metadata is outside the current Python prefix or unavailable")
    except Exception as exc:
        errors.append(f"FlagTree distribution unavailable: {type(exc).__name__}: {exc}")
        distribution = None
    try:
        triton = importlib.import_module("triton")
        origin = getattr(triton, "__file__", None)
        result["triton"] = {"version": getattr(triton, "__version__", None), "module_path": origin}
        if not origin or not Path(origin).is_file():
            raise ValueError("loaded Triton has no inspectable module file")
        origin = Path(origin).resolve()
        root = origin.parent
        # Both are FlagTree-specific. NVIDIA's _flagtree_backend can contain an
        # empty FLAGTREE_BACKEND string, which is not a missing compiler.
        markers = [path for path in (root / "_flagtree_spec.py", root / "_flagtree_spec" / "__init__.py",
                                    root / "_flagtree_backend.py")
                   if path.is_file() and _inside(path, root)]
        result["markers"] = [str(path.resolve()) for path in markers]
        if not markers:
            errors.append("The loaded Triton package has no FlagTree-specific marker in its package tree")
    except Exception as exc:
        errors.append(f"Triton import/identity unavailable: {type(exc).__name__}: {exc}")
        origin, markers = None, []
    if distribution is not None and origin is not None:
        try:
            editable = _editable_root(distribution)
            if editable is not None:
                expected = {editable / "python" / "triton" / "__init__.py",
                            editable / "src" / "triton" / "__init__.py",
                            editable / "triton" / "__init__.py"}
                if editable.name == "triton":
                    expected.add(editable / "__init__.py")
                verified = any(_same_path(origin, path) for path in expected) and bool(markers)
                result["ownership"] = {"kind": "editable_direct_url", "verified": verified,
                                       "source_root": str(editable), "evidence": [str(origin)]}
                if not verified:
                    errors.append("Loaded Triton does not match the FlagTree editable source tree and markers")
            else:
                evidence = [_record_evidence(distribution, origin)]
                marker_evidence = [_record_evidence(distribution, path) for path in markers]
                evidence.extend(marker_evidence)
                verified = evidence[0]["verified"] and any(row["verified"] for row in marker_evidence)
                result["ownership"] = {"kind": "wheel_record", "verified": verified, "evidence": evidence}
                if not _inside(origin, sys.prefix):
                    errors.append("Loaded Triton is outside the current Python prefix")
                if not verified:
                    errors.append("Loaded Triton/FlagTree marker does not match FlagTree RECORD ownership and hashes")
        except Exception as exc:
            errors.append(f"FlagTree ownership inspection failed: {type(exc).__name__}: {exc}")
    result["status"] = "PASS" if not errors and result["ownership"]["verified"] else "FAILED"
    return result


def flagtree_identity_errors(identity, expected_triton_version=None):
    """Return identity errors plus an optional numeric release-prefix check."""
    errors = list(identity.get("errors", ()))
    if identity.get("status") != "PASS" or not identity.get("ownership", {}).get("verified"):
        if not errors:
            errors.append("FlagTree identity was not verified for the loaded Triton")
    if expected_triton_version is not None:
        expected = str(expected_triton_version)
        if re.fullmatch(r"\d+(?:\.\d+)*", expected) is None:
            errors.append("Expected Triton version must be a numeric release prefix, for example 3.6 or 3.6.0")
        else:
            actual = str(identity.get("triton", {}).get("version") or "")
            match = re.match(r"^(\d+(?:\.\d+)*)", actual)
            requested = tuple(map(int, expected.split(".")))
            loaded = tuple(map(int, match.group(1).split("."))) if match else ()
            if loaded[:len(requested)] != requested:
                errors.append(f"Expected Triton {expected}, but actually loaded {actual or 'unknown'}")
    return errors
