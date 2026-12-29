"""Bind local files to the supplied manifest and expanded Matrix Market counts."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path


DATASETS = ("suitesparse_validation_100", "suitesparse_sample_100")


@dataclass(frozen=True)
class Entry:
    dataset_id: str
    matrix_id: str
    path: Path
    shape: tuple
    nnz_file: int
    nnz_stored: int

    def verify(self, case):
        if case.shape != self.shape or len(case.data) != self.nnz_stored:
            raise ValueError(f"{self.matrix_id}: expected {self.shape}, {self.nnz_stored} stored "
                             f"entries, got {case.shape}, {len(case.data)}")


def entries(directory, manifest_dir):
    directory, manifest_dir = Path(directory), Path(manifest_dir)
    dataset = directory.name
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset directory: {directory}")
    with (manifest_dir / f"{dataset}.json").open(encoding="utf-8-sig") as f:
        manifest = json.load(f)
    with (manifest_dir / "matrix_check.csv").open(encoding="utf-8-sig", newline="") as f:
        checks = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    records = {r["matrix_id"]: r for r in checks}
    ids = {r["matrix_id"] for r in manifest}
    if not (len(manifest) == len(ids) == len(records) == len(checks) == 100
            and ids == records.keys()):
        raise ValueError(f"{dataset}: missing, duplicate or inconsistent matrix IDs")
    result = {}
    for item in manifest:
        key = item["matrix_id"]
        check = records[key]
        name = item["name"] + ".mtx"
        path = directory / name
        shape = (int(item["rows"]), int(item["cols"]))
        stored = int(check["expanded_entries"])
        # Manifest nnz may exclude explicit zeros. Compare CSR against expanded entries.
        if (Path(name).name != name or path in result
                or key != f"{item['group']}/{item['name']}"
                or check["file"] != f"{dataset}/{name}"
                or shape != (int(check["rows"]), int(check["cols"]))
                or int(item["nnz"]) != int(check["manifest_nnz"])
                or stored != int(check["website_nnz"])):
            raise ValueError(f"inconsistent manifest record for {dataset}/{key}")
        result[path] = Entry(dataset, key, path, shape, int(check["mtx_entries"]), stored)
    return result
