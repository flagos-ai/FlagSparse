"""CPU-only paired audit. Emit one JSON record for each matrix and dtype."""

import argparse
import json
import sys
from pathlib import Path

import torch

from .accuracy import Reference
from .dataset import entries
from .input import count_underflow, load_input


def audit(entry):
    # Load the larger precision first. Retain only its CSR for the paired check.
    fp64 = None
    for dtype in (torch.float64, torch.float32):
        row = dict(dataset_id=entry.dataset_id, matrix_id=entry.matrix_id,
                   dtype=str(dtype).split(".")[-1], nnz_file=entry.nnz_file, shape=entry.shape)
        try:
            case = load_input(entry.path, dtype)
            entry.verify(case)
            row.update(case.metadata())
            if dtype == torch.float64:
                fp64 = case
            elif fp64 is not None:
                row["fp32_underflow_count"] = count_underflow(case, fp64)
                fp64 = None
            row.update(Reference(case).metadata(), status="PASS")
        except Exception as exc:
            row.update(status="ERROR", reason=str(exc))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--manifest-dir", type=Path, required=True)
    args = parser.parse_args()
    failed = False
    for directory in args.directories:
        for entry in entries(directory, args.manifest_dir).values():
            for row in audit(entry):
                print(json.dumps(row), flush=True)
                failed |= row["status"] != "PASS"
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
