"""Launch the repository's PageRank collector from any working directory.

Usage: python /path/to/FlagSparse-main/tools/run_pagerank_experiments.py
       --stage cpu --output /path/to/new-results

The entire applications/pagerank directory must be deployed with this launcher.
This entry point fixes source lookup; it does not install missing dependencies.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "applications/__init__.py", "applications/pagerank/__init__.py",
    "applications/pagerank/__main__.py", "applications/pagerank/collect_experiments.py",
    "applications/pagerank/benchmark.py", "applications/pagerank/config.py",
    "applications/pagerank/models.py", "applications/pagerank/pagerank.py",
    "applications/pagerank/precision_policy.py", "applications/pagerank/checkers.py",
    "applications/pagerank/adaptive.py",
    "applications/pagerank/source_snapshot.py",
    "applications/pagerank/interfaces.py", "applications/pagerank/columnwise_product.py",
    "applications/pagerank/inputs.py", "applications/pagerank/graph_loader.py",
    "applications/pagerank/reference.py", "applications/pagerank/results.py",
    "applications/pagerank/backends/__init__.py", "applications/pagerank/backends/torch_backend.py",
    "applications/pagerank/backends/flagsparse_backend.py",
    "tools/ci/flagtree_environment.py", "tools/ci/pytest_flagtree.py",
    "tools/ci/check_gpu_environment.py",
)


def main(argv=None):
    missing = [REPO_ROOT / relative for relative in REQUIRED_FILES if not (REPO_ROOT / relative).is_file()]
    if missing:
        print("ERROR: incomplete PageRank source deployment. Missing files:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        print("Synchronize the entire applications/pagerank directory and this tools launcher from the same version. "
              "Changing cwd or PYTHONPATH cannot repair missing source files.", file=sys.stderr)
        return 2
    # src first prevents unrelated flagsparse.py files from shadowing this checkout.
    paths = [str(REPO_ROOT / "src"), str(REPO_ROOT)]
    sys.path[:] = paths + [entry for entry in sys.path if entry not in paths]
    # subprocesses use the same interpreter but do not inherit sys.path changes.
    old_path = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + ([old_path] if old_path else []))
    try:
        collector = importlib.import_module("applications.pagerank.collect_experiments")
    except (ImportError, OSError) as exc:
        print(f"ERROR: unable to import PageRank source from {REPO_ROOT}: {exc}", file=sys.stderr)
        print("Verify the complete source deployment and the selected Python interpreter; this launcher does not install packages.", file=sys.stderr)
        return 2
    expected = (REPO_ROOT / "applications/pagerank/collect_experiments.py").resolve()
    if Path(collector.__file__).resolve() != expected:
        print(f"ERROR: another module shadows the collector: {collector.__file__}; expected {expected}", file=sys.stderr)
        return 2
    return collector.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
