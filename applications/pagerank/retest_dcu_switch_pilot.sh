#!/usr/bin/env bash
# Two prepared operators, three graphs, five policies. Run under the selected HCU environment.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ -f "$HOME/.hcu-flagtree.env" ]]; then source "$HOME/.hcu-flagtree.env"; fi
PR_PY="$(python -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
ROOT="${PR_OUTPUT:-$PWD/results/pagerank/switch_pilot_$(date +%Y%m%d_%H%M%S)_$$}"
DATA="${PR_DATA:-$PWD/tests/data}"
STAGE="${PR_STAGE:-pilot}"
case "$STAGE" in pilot|pr|ppr) ;; *) echo "PR_STAGE must be pilot, pr or ppr"; exit 1;; esac
extra=()
case "${1:-}" in
  "") ;;
  --dry-run) extra+=(--dry-run) ;;
  *) echo "Use --dry-run or no arguments"; exit 1 ;;
esac
echo "Python $PR_PY | $ROOT"
rc=0
"$PR_PY" -m applications.pagerank.collect_dcu \
  --stage "$STAGE" --output "$ROOT" --data-dir "$DATA" \
  --matrix auto.mtx --matrix cage12.mtx --matrix roadNet-TX.mtx \
  --spmv-alg "${PR_MV:-csr_row_scalar_bound}" --spmm-alg "${PR_MM:-csr_row_panel}" \
  --switch-pilot "${PR_SWITCH:-10,15}" --fixed-rounds "${PR_ROUNDS:-45}" \
  --repeat "${PR_REPEAT:-5}" "${extra[@]}" || rc=$?
if [[ $rc == 2 && -f "$ROOT/status.json" ]] && grep -q QUALITY_MISS "$ROOT/status.json"; then
  echo "QUALITY_MISS: 部分排名未通过，保留全部计时，未通过项不计算合格加速比"
elif [[ $rc != 0 ]]; then
  echo "执行异常，请检查 $ROOT 下的 logs 和 failures.jsonl"
  exit "$rc"
fi
cat "$ROOT/status.json"
echo
for report in "$ROOT"/*/switch_means.csv; do
  if [[ -f "$report" ]]; then echo "$report"; cat "$report"; fi
done
exit "$rc"
