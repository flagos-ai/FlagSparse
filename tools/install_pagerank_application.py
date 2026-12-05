"""Install a verified PageRank application overlay into an existing FlagSparse checkout.

The delivery archive includes this file as INSTALL.py beside MANIFEST.json.
Only allowlisted application/probe/launcher/document paths may be changed.
Existing changed files are backed up; sparse kernels and environments are never installed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import uuid


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"unsafe payload path: {name}")
    allowed = (name == "applications/__init__.py" or name.startswith("applications/pagerank/")
               or name in {"tools/run_pagerank_experiments.py", "tools/install_pagerank_application.py", "tools/ci/check_gpu_environment.py"}
               or name.startswith("docs/pagerank_delivery/"))
    if not allowed:
        raise ValueError(f"payload path is outside the application overlay: {name}")
    return Path(*path.parts)


def install(bundle, repo, *, verify_only=False):
    bundle, repo = Path(bundle).resolve(), Path(repo).expanduser().resolve()
    if not (repo / "src/flagsparse/__init__.py").is_file():
        raise ValueError(f"target is not an existing FlagSparse checkout: {repo}")
    manifest = json.loads((bundle / "MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError("invalid or empty delivery manifest")
    prepared, preserved = [], []
    # Validate all payload hashes and all resolved targets before any mutation.
    for name, expected in manifest["files"].items():
        relative = safe_relative(name)
        source, target = bundle / relative, repo / relative
        if source.is_symlink() or not source.resolve().is_relative_to(bundle) or not source.is_file():
            raise ValueError(f"missing or external payload: {name}")
        if digest(source) != expected:
            raise ValueError(f"payload SHA256 mismatch: {name}")
        if target.is_symlink() or not target.resolve().is_relative_to(repo):
            raise ValueError(f"destination escapes the checkout or is a symlink: {name}")
        if target.exists() and not target.is_file():
            raise ValueError(f"destination is not a regular file: {name}")
        # The parent package may contain other applications' initialization.
        if name == "applications/__init__.py" and target.exists():
            preserved.append(name)
            continue
        prepared.append((relative, source, target, expected))
    if verify_only:
        missing = [str(relative) for relative, _, target, expected in prepared
                   if not target.is_file() or digest(target) != expected]
        if missing:
            raise ValueError("installed files do not match delivery: " + ", ".join(missing))
        return {"status": "VERIFIED", "files": len(prepared), "preserved": preserved}
    changed = [(relative, source, target, expected) for relative, source, target, expected in prepared
               if not target.is_file() or digest(target) != expected]
    backup = repo / "pagerank_deployment_backups" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    if not backup.resolve().is_relative_to(repo):
        raise ValueError("backup destination escapes the checkout")
    if changed:
        backup.mkdir(parents=True, exist_ok=False)
    for relative, source, target, expected in changed:
        if target.exists():
            previous = backup / relative
            previous.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, previous)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + ".pagerank-" + uuid.uuid4().hex + ".tmp")
        shutil.copy2(source, temp)
        if digest(temp) != expected:
            raise RuntimeError(f"copied payload failed verification: {relative}")
        os.replace(temp, target)
    result = dict(status="INSTALLED", files=len(prepared), changed=len(changed), preserved=preserved,
                  backup=str(backup) if changed else None,
                  note="No kernels, dependencies or raw datasets were installed; old unrelated files were retained.")
    if changed:
        (backup / "installation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, help="existing FlagSparse checkout root")
    p.add_argument("--bundle", default=str(Path(__file__).resolve().parent), help="extracted directory containing MANIFEST.json")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args(argv)
    try:
        print(json.dumps(install(args.bundle, args.repo, verify_only=args.verify_only), indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
