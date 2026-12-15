#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Run from the checkout root. One process group per visible HCU.
set -euo pipefail
umask 022
if (( $# > 1 )) || [[ $# == 1 && $1 != --skip-mixed ]]; then
    echo 'Usage: bash tools/check_hcu_dual.sh [--skip-mixed]'; exit 2
fi
test -f src/flagsparse/__init__.py || { echo 'Run at FlagSparse root'; exit 2; }
if [[ -f "$HOME/.hcu-flagtree.env" ]]; then source "$HOME/.hcu-flagtree.env"; fi
export HCU_TOOLCHAIN_LOADED=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FLAGSPARSE_BACKEND=rocm AMDGCN_USE_BUFFER_OPS=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HCU_RESULTS_DIR
HCU_RESULTS_DIR="$(mktemp -d "$PWD/hcu_dual.XXXXXXXX")"
chmod 755 "$HCU_RESULTS_DIR"
out=$HCU_RESULTS_DIR
echo "Results: $out"

# Keep the scheduler's ROCR mask. Select two entries within any existing HIP mask.
mask=${HIP_VISIBLE_DEVICES-${CUDA_VISIBLE_DEVICES-0,1}}
IFS=, read -ra cards <<< "$mask"
if (( ${#cards[@]} < 2 )) || [[ -z ${cards[0]} || -z ${cards[1]} || ${cards[0]} == "${cards[1]}" ]]; then
    echo "Need two distinct visible devices, got '$mask'"; exit 2
fi
pin_card() {
    export HIP_VISIBLE_DEVICES="${cards[$1]}"
    if [[ -v CUDA_VISIBLE_DEVICES ]]; then export CUDA_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES"; fi
    echo "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES-}"
    python - <<'PY'
import torch
if not torch.version.hip or torch.cuda.device_count() != 1:
    raise SystemExit("Expected one HIP device after masking")
print(torch.cuda.get_device_properties(0))
PY
}

run_mixed() {
    mkdir "$out/mixed"
    python tools/ci/check_gpu_environment.py --require-hcu --require-flagtree \
        --expected-triton-version 3.6 --require-hcu-tle --metadata "$out/mixed/environment.json" \
        >"$out/mixed/environment.log" 2>&1
    local rc=0
    python tools/diagnose_hcu_spmv_mixed.py --device 0 --matrix-dir "${MATRIX_DIR:-/root/zyq/matrix}" \
        --output "$out/mixed" --repeats "${REPEATS:-8}" >"$out/mixed/run.log" 2>&1 || rc=$?
    python - "$out/mixed/cases.csv" "$rc" <<'PY'
import csv, sys
from collections import Counter
from tools.diagnose_hcu_spmv_mixed import CASES, ALGS
with open(sys.argv[1], encoding="utf-8") as f:
    cases = list(csv.DictReader(f))
expected = Counter((n, c, a) for c, names in CASES.items() for n in names.split() for a in ALGS)
actual = Counter((r["matrix"], r["combo"], r["alg"]) for r in cases)
print(f"Mixed collected {len(cases)}/{sum(expected.values())}, exit={sys.argv[2]}")
for alg in ALGS:
    rows = [r for r in cases if r["alg"] == alg]
    print(alg, "strict_failed_cases", sum(int(r["failed_rows"]) > 0 for r in rows),
          *(f"{k}={sum(int(r[k]) for r in rows)}" for k in
            ("failed_rows", "matched_rows", "varying_failed_rows", "integer_bad",
             "fp64_control_bad", "outside_bound")))
if int(sys.argv[2]) or actual != expected:
    raise SystemExit("Incomplete Mixed collection, see mixed/run.log")
if any(int(r[k]) for r in cases for k in ("integer_bad", "fp64_control_bad", "outside_bound")):
    raise SystemExit("Mixed diagnostic alerts, see mixed/rows.csv")
PY
}

echo "HCU ${cards[0]}: TLE Raw after optional Mixed diagnostics. HCU ${cards[1]}: PageRank + PPR."
if [[ ${1:-} == --skip-mixed ]]; then
    echo "Mixed diagnostics skipped by request" >"$out/mixed.log"
else
    (
        pin_card 0
        run_mixed
    ) >"$out/mixed.log" 2>&1 &
    mixed=$!
fi
(
    pin_card 1
    export HCU_PR_SOLVE=1
    bash tools/check_hcu_pagerank_products.sh
) >"$out/pagerank.log" 2>&1 &
pagerank=$!

mv_rc=0; raw_rc=0; pr_rc=0
mv_status=skipped
if [[ ${1:-} != --skip-mixed ]]; then
    wait "$mixed" || mv_rc=$?
    mv_status=$mv_rc
fi
echo "Mixed collection: $mv_status. Starting Raw."
(
    pin_card 0
    export HCU_RAW_FULL=1
    export HCU_RAW_CACHE_DIR
    HCU_RAW_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/${out##*/}_raw_cache.XXXXXXXX")"
    bash tools/check_hcu_spmv_raw.sh
) >"$out/raw.log" 2>&1 &
raw=$!
wait "$raw" || raw_rc=$?
wait "$pagerank" || pr_rc=$?
{
    echo "mixed_diagnostic_exit=$mv_status raw_exit=$raw_rc pagerank_exit=$pr_rc"
    for job in mixed raw pagerank; do
        echo "--- $job ---"
        tail -n 18 "$out/$job.log"
    done
    echo "Results: $out"
} | tee "$out/summary.txt"
exit "$((mv_rc != 0 || raw_rc != 0 || pr_rc != 0))"
