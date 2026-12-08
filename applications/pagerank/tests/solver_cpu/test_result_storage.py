"""Dense reference export is optional; independent quality checks are not."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from applications.pagerank.benchmark import main

pytestmark = pytest.mark.solver_cpu


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def run(out, *flags):
    assert main(["run", "--synthetic", "tiny4", "--task", "ppr", "--operator", "spmm",
                 "--backend", "torch", "--device", "cpu", "--alg", "auto",
                 "--precisions", "fp64", "--batch-sizes", "3", "--personalization", "seed",
                 "--repeat", "1", "--warmup", "1", "--output", str(out), *flags]) == 0
    row, = [json.loads(line) for line in (out / "application.jsonl").read_text(encoding="utf-8").splitlines()]
    assert row["status"] == "PASS" and row["code_stable"]
    assert row["max_rho_l1"] <= (1 - row["alpha"]) * row["epsilon_l1"]
    assert row["l1_error_max"] <= row["epsilon_l1"]
    metadata_file, = (out / "references").glob("*.json")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert metadata["status"] == "PASS" and metadata["trace"]
    assert metadata["reference_id"] == metadata_file.stem
    assert metadata["scores_shape"] == [4, 3]
    assert metadata["scores_dtype"] == "float64" and metadata["scores_bytes"] == 4 * 3 * 8
    return row, metadata


@pytest.mark.parametrize("save_solutions", [False, True])
def test_default_reference_metadata_and_quality_checks_without_dense_export(tmp_path, save_solutions):
    out = tmp_path / "compact"
    row, metadata = run(out, *(["--save-scores"] if save_solutions else []))
    assert metadata["scores_file"] is None
    assert not list((out / "references").glob("*.npy"))
    assert (out / "solutions" / f"{row['case_id']}_0.npy").exists() == save_solutions
    assert (out / "checkpoints.jsonl").exists() and (out / "ppr_columns.jsonl").exists()


def test_explicit_reference_export_preserves_the_same_quality_results(tmp_path):
    compact, _ = run(tmp_path / "compact")
    out = tmp_path / "full_reference"
    exported, metadata = run(out, "--save-reference-scores")
    assert metadata["scores_file"] == f"{metadata['reference_id']}.npy"
    scores = np.load(out / "references" / metadata["scores_file"], allow_pickle=False)
    assert scores.shape == (4, 3) and scores.dtype == np.float64
    np.testing.assert_allclose(scores.sum(axis=0), np.ones(3), rtol=0, atol=1e-12)
    assert not (out / "solutions").exists()
    for key in ("query_hash", "iterations", "max_rho_l1", "l1_error_max", "mass_error_max",
                "original_rho_l1_by_column", "l1_error_by_column", "top100_overlap"):
        assert exported[key] == compact[key]


def test_explicit_reference_command_still_exports_dense_scores(tmp_path):
    out = tmp_path / "reference"
    assert main(["reference", "--synthetic", "tiny4", "--output", str(out)]) == 0
    score_file, = out.glob("*.npy")
    scores = np.load(score_file, allow_pickle=False)
    metadata = json.loads(score_file.with_suffix(".json").read_text(encoding="utf-8"))
    assert scores.shape == (4,) and scores.dtype == np.float64
    assert metadata["status"] == "PASS"
