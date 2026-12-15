#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Run from the FlagSparse checkout root on an allocated HCU compute node.
set -euo pipefail
umask 022
test -f applications/pagerank/benchmark.py || { echo 'Run at FlagSparse root'; exit 2; }
if [[ ${HCU_TOOLCHAIN_LOADED:-0} != 1 && -f "$HOME/.hcu-flagtree.env" ]]; then source "$HOME/.hcu-flagtree.env"; fi
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FLAGSPARSE_BACKEND=rocm AMDGCN_USE_BUFFER_OPS=1 PYTHONUNBUFFERED=1
PY="$(python -c 'import sys; print(sys.executable)')"
OUT="$(mktemp -d "${HCU_RESULTS_DIR:-$PWD}/hcu_products.XXXXXXXX")"
chmod 755 "$OUT"
echo "Results: $OUT"
echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES-<unset>} ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES-<unset>}"
"$PY" tools/ci/check_gpu_environment.py --require-hcu --require-flagtree \
    --expected-triton-version 3.6 --require-hcu-tle --metadata "$OUT/environment.json" \
    >"$OUT/environment.log" 2>&1 || { tail -n 16 "$OUT/environment.log"; exit 1; }

# Shared tests for the prepared SpMV entry and non-transposed SpMM.
for mode in quick normal; do
    rc=0
    "$PY" -m pytest -q -ra --tb=short \
        tests/pytest/test_spmv_csr_accuracy.py::test_spmv_csr_hcu_prepared_submission \
        tests/pytest/test_spmm_csr_accuracy.py::test_spmm_csr_nonraw_multipanel \
        --mode="$mode" -m 'not tle_raw' \
        -k 'hcu_prepared_submission or (non-non and not regular-c64 and not regular-c128)' \
        --junitxml="$OUT/$mode.xml" >"$OUT/$mode.log" 2>&1 || rc=$?
    "$PY" - "$OUT/$mode.xml" "$rc" <<'PY'
from pathlib import Path
import sys, xml.etree.ElementTree as ET
p = Path(sys.argv[1])
cases = list(ET.parse(p).iter("testcase")) if p.exists() else []
bad = sum(any(c.find(t) is not None for t in ("failure", "error", "skipped")) for c in cases)
mv = sum("hcu_prepared_submission" in c.get("name", "") for c in cases)
mm = sum("nonraw_multipanel" in c.get("name", "") for c in cases)
print(p.stem, "exit", sys.argv[2], "SpMV", mv, "SpMM", mm, "failed/skipped", bad)
if int(sys.argv[2]) or bad or mv != 18 or mm != (12 if p.stem == "quick" else 144):
    raise SystemExit(f"STOP: see {p.with_suffix('.log')}")
PY
done

MV=csr_rowboundary_stream_reduce,csr_owner_state_stream_atomic,csr_owner_selective_tle_atomic
MM=csr_row_panel,csr_shared_multipanel
PREC=fp32,fp64,fp16_fp16,fp16_fp32,bf16_bf16,bf16_fp32
failed=0
check_product() {
    local name=$1 task=$2 op=$3 algorithms=$4 precisions=$5 rc=0
    local action=smoke
    [[ $name != solve_* ]] || action=run
    shift 5
    "$PY" -m applications.pagerank "$action" --backend flagsparse --device cuda:0 \
        --task "$task" --operator "$op" --alg "$algorithms" --precisions "$precisions" \
        --output "$OUT/$name" "$@" >"$OUT/$name.log" 2>&1 || rc=$?
    if (( rc )); then
        echo "$name launch exit=$rc, see $name.log"
        failed=1
    fi
    "$PY" - "$OUT/$name" "$algorithms" "$precisions" "$op" "$action" <<'PY' || failed=1
import itertools, json, sys
from collections import Counter
from pathlib import Path
folder, algorithms, precisions, op, action = sys.argv[1:]
base = Path(folder)
def read(name):
    return [json.loads(s) for s in (base / name).read_text(encoding="utf-8").splitlines() if s.strip()]
def check(value, message):
    if not value:
        raise SystemExit(f"{base.name} FAILED: {message}")
for name in ("application.jsonl", "backend.jsonl"):
    check((base / name).exists(), name + " missing, see log")
cases = read("application.jsonl")
print(base.name, dict(Counter(row["status"] for row in cases)))
reports = {r["case_id"]: r for r in read("backend.jsonl")}
wanted = set(itertools.product(algorithms.split(","), precisions.split(",")))
found = set()
for row in cases:
    key = row["algorithm"], row["precision"]
    check(row["status"] == "PASS" and row["evidence"] == "REAL_GPU"
          and row["operator"] == op and row["code_stable"], (key, row["status"], row.get("reason")))
    record = reports.get(row["case_id"])
    check(record, (key, "missing diagnostic record"))
    env = record["environment"]
    if action == "run":
        prod = record["products"][key[1]]
        check(row["iterations"] > 0 and row["precision_steps"].get(key[1]) == row["iterations"],
              (key, "missing fixed-precision iterations"))
        check(record["checker"] and record["checker"]["precision"] == "fp64", (key, "missing FP64 checker"))
    else:
        prod = record["product"]
    check((env.get("platform"), env.get("compiler_backend"), env.get("accelerator"))
          == ("rocm", "hcu", "dcu"), (key, "unexpected backend"))
    check(prod.get("capability_status") == ("preflight_executed" if action == "run" else "smoke_verified")
          and prod.get("alg_requested") == prod.get("alg_resolved") == key[0]
          and prod.get("precision") == key[1] and not prod.get("diagnostics_error")
          and not prod.get("metadata", {}).get("uses_tle_raw"),
          (key, prod.get("alg_resolved"), prod.get("diagnostics_error")))
    found.add(key)
check(found == wanted and len(cases) == len(wanted), ("coverage", wanted - found))
print(f"{base.name}: {len(found)}/{len(wanted)} PASS")
PY
}

# Exercise application bindings, including the two independent FP64 checker routes.
check_product checker pr spmv legacy_segbin fp64 --synthetic tiny4
for graph in tiny4 ranktoy; do
    check_product "${graph}_mv" pr spmv "$MV" "$PREC" --synthetic "$graph"
    check_product "${graph}_mm" ppr spmm "$MM" "$PREC" --synthetic "$graph" --batch-sizes 8
done
if [[ ${HCU_PR_SOLVE:-0} == 1 ]]; then
    # Retain the solver's original accuracy policy. Keep the two solves independent.
    solve=(--synthetic ranktoy --goal numerical --policy fixed --warmup 1 --repeat 1
           --online-check device --no-initial-check)
    check_product solve_pr pr spmv "$MV" "$PREC" "${solve[@]}" --checker-alg legacy_segbin
    check_product solve_ppr ppr spmm "$MM" "$PREC" "${solve[@]}" --checker-alg csr_row_panel --batch-sizes 8
fi
if [[ -n "${PR_MTX:-}" ]]; then
    [[ -f "$PR_MTX" ]] || { echo "Missing: $PR_MTX"; exit 2; }
    check_product graph_mv pr spmv "$MV" "$PREC" --matrix "$PR_MTX" --orientation row_to_col
    check_product graph_mm ppr spmm "$MM" "$PREC" --matrix "$PR_MTX" --orientation row_to_col --batch-sizes 8
fi
echo "Results: $OUT"
exit "$failed"
