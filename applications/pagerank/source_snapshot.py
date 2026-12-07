"""Bounded source identities for both the application and sparse operators."""

import hashlib
import platform
import subprocess
import sys
from pathlib import Path

from .results import identity


OPERATOR_SOURCE_SUFFIXES = frozenset({
    ".py", ".cu", ".cuh", ".hip", ".cpp", ".cc", ".c", ".h", ".hpp",
    ".json", ".yaml", ".yml", ".toml", ".ini",
})
_CACHE_DIRECTORIES = frozenset({"__pycache__", ".cache", ".pytest_cache", ".triton_cache"})


def _git(repo_root, *args):
    try:
        result = subprocess.run(["git", "-C", str(repo_root), *args],
                                capture_output=True, check=False)
    except OSError:
        return None
    return result.stdout.decode("utf-8", errors="replace") if result.returncode == 0 else None


def _files(repo_root, directory, suffixes):
    """Use repository-relative names; never read an external linked source file."""
    manifest = {}
    for path in sorted(directory.rglob("*")):
        if (not path.is_file() or path.suffix not in suffixes
                or _CACHE_DIRECTORIES.intersection(path.parts)):
            continue
        if not path.resolve().is_relative_to(repo_root):
            raise ValueError(f"source file resolves outside repository: {path.relative_to(repo_root)}")
        manifest[path.relative_to(repo_root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest


def build_code_snapshot(repo_root, application_root=None):
    """Return manifest and patch without inheriting an enclosing Git repository.

    Source hashes remain available for uploaded directories without their own
    Git checkout. Operator coverage includes Python, native kernel source and
    configuration text under src/flagsparse, excluding caches and binaries.
    """
    repo_root = Path(repo_root).resolve()
    application_root = (Path(application_root).resolve() if application_root is not None
                        else repo_root / "applications" / "pagerank")
    if not application_root.is_relative_to(repo_root):
        raise ValueError("application source directory must be inside repository")
    top = _git(repo_root, "rev-parse", "--show-toplevel")
    own_repository = top is not None and Path(top.strip()).resolve() == repo_root
    if own_repository:
        commit = (_git(repo_root, "rev-parse", "HEAD") or "unknown").strip()
        status = _git(repo_root, "status", "--short") or ""
        diff = _git(repo_root, "diff", "--binary", "HEAD") or ""
        git_reason = None
    else:
        commit, status, diff = "unversioned", "", ""
        git_reason = "repository_root_mismatch" if top is not None else "git_unavailable_or_not_a_repository"
    application = _files(repo_root, application_root, {".py", ".json", ".ini", ".txt"})
    operators = _files(repo_root, repo_root / "src" / "flagsparse", OPERATOR_SOURCE_SUFFIXES)
    snapshot = {
        "commit": commit, "status": status,
        "git_scope": "repository" if own_repository else "unversioned",
        "git_unavailable_reason": git_reason,
        "tracked_patch_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "application_source_hash": identity(application), "application_files": application,
        "operator_source_hash": identity(operators), "operator_files": operators,
        "operator_source_scope": "src/flagsparse/**/*{" + ",".join(sorted(OPERATOR_SOURCE_SUFFIXES)) + "}; excluding caches/binaries",
        "operator_source_available": bool(operators),
        "python": sys.version, "platform": platform.platform(),
    }
    return snapshot, diff
