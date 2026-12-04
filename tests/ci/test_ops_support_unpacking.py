# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static registry extraction must match Python's starred sequence semantics."""

from pathlib import Path

import ops_support


def test_algorithm_group_unpacking(tmp_path):
    source = tmp_path / "policy.py"
    source.write_text('GROUP = ("row_panel", "row_vector")\nALGS = ("auto", *GROUP)\nNESTED = (GROUP,)\n', encoding="utf-8")
    module = ops_support.SourceModule(source)
    assert module.get("ALGS") == ("auto", "row_panel", "row_vector")
    assert module.get("NESTED") == (("row_panel", "row_vector"),)


def test_support_rows_keep_scalar_algorithm_names():
    root = Path(__file__).resolve().parents[2]
    rows = ops_support.build_rows(root / "src/flagsparse/sparse_operations")
    assert rows and all(isinstance(row["route"], str) for row in rows)
