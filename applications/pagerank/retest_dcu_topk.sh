#!/usr/bin/env bash
# Same graphs, updates, fixed precision arms and offline gates. Only confirmation changes.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ -f "$HOME/.hcu-flagtree.env" ]]; then source "$HOME/.hcu-flagtree.env"; fi
PR_PY="$(python -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
ROOT="${PR_OUTPUT:-$PWD/results/pagerank/topk_$(date +%Y%m%d_%H%M%S)_$$}"
STAGE="${PR_STAGE:-pr}"
case "$STAGE" in pilot|pr|ppr) ;; *) echo "PR_STAGE must be pr, ppr or pilot (both)"; exit 1;; esac
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then echo 'Use --dry-run or no arguments'; exit 1; fi
echo "Python $PR_PY | $ROOT"
status=0
for rule in controlled topk; do
  rc=0
  "$PR_PY" -m applications.pagerank.collect_dcu \
    --stage "$STAGE" --output "$ROOT/$rule" --data-dir "${PR_DATA:-$PWD/tests/data}" \
    --matrix amazon0601.mtx --matrix auto.mtx --matrix cage12.mtx --matrix roadNet-TX.mtx \
    --spmv-alg csr_row_scalar_bound,csr_static_layout_reduce \
    --spmm-alg csr_row_panel,csr_shared_multipanel \
    --rank-runtime "$rule" --switch-pilot fixed --repeat "${PR_REPEAT:-5}" "$@" || rc=$?
  if [[ $rc == 2 && -f "$ROOT/$rule/status.json" ]] && grep -q QUALITY_MISS "$ROOT/$rule/status.json"; then
    echo "$rule QUALITY_MISS. Keeping failed cases and continuing the comparison."
    status=2
  elif [[ $rc != 0 ]]; then
    echo "Check $ROOT/$rule logs and failures.jsonl"
    exit "$rc"
  fi
done
if [[ $# == 0 ]]; then
  "$PR_PY" -m applications.pagerank.compare_stops "$ROOT"
fi
exit "$status"
