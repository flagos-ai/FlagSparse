#!/usr/bin/env bash
# Run from any working directory. The active environment determines Python and the visible DCU.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ -f "$HOME/.hcu-flagtree.env" ]]; then source "$HOME/.hcu-flagtree.env"; fi
PR_PY="$(python -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FLAGSPARSE_BACKEND=rocm AMDGCN_USE_BUFFER_OPS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ROOT="${PR_OUTPUT:-$PWD/results/pagerank/spmv_study_$(date +%Y%m%d_%H%M%S)_$$}"
[[ ! -e "$ROOT" ]] || { echo "结果目录已存在 $ROOT"; exit 1; }
echo "$PR_PY | $ROOT"
dry=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry=1 ;;
    --output|--output=*) echo "请用 PR_OUTPUT 指定新目录"; exit 1 ;;
  esac
done
if [[ $dry == 0 ]]; then
  "$PR_PY" -c 'import torch; assert torch.version.hip and torch.cuda.is_available(), "需要可见的 ROCm 设备"'
  "$PR_PY" -m pytest -q -c applications/pagerank/pytest.ini \
    applications/pagerank/tests/gpu/test_fused_update.py \
    --require-flagtree --expected-triton-version 3.6
fi
rc=0
"$PR_PY" -m applications.pagerank.collect_spmv_study \
  --legacy-dir "${PR_LEGACY:-$PWD/tests/data}" --data-dir "${PR_DATA:-$PWD/../matrix}" \
  --output "$ROOT" "$@" || rc=$?
if [[ $rc == 2 && -f "$ROOT/status.json" ]] && grep -q QUALITY_MISS "$ROOT/status.json"; then
  echo "有排名未达标，保留计时和诊断"
elif [[ $rc != 0 ]]; then
  echo "执行异常，请检查 $ROOT 下的 screen.json、check/pr/logs 或 formal/pr/logs"
  exit "$rc"
fi
cat "$ROOT/status.json"
echo
echo "实验目录 $ROOT"
exit "$rc"
