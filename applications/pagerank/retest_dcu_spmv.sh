#!/usr/bin/env bash
# Run from the directory containing applications/. Keep the current visible device.
set -e
extra=()
case "${1:-}" in
  "") ;;
  --dry-run) extra+=(--dry-run) ;;
  *) echo "Usage: bash applications/pagerank/retest_dcu_spmv.sh [--dry-run]" >&2; exit 1 ;;
esac
if [[ -f "$HOME/.hcu-flagtree.env" ]]; then source "$HOME/.hcu-flagtree.env"; fi
PR_PY="$(python -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
DATA="${PR_DATA:-$PWD/tests/data}"
ROOT="${PR_OUTPUT:-$PWD/results/pagerank/dcu_spmv_$(date +%Y%m%d_%H%M%S)_$$}"
[[ ! -e "$ROOT" ]] || { echo "结果目录已存在 $ROOT"; exit 1; }
MV="${PR_MV:-csr_row_scalar_bound,csr_static_layout_reduce}"
echo "$PR_PY | $ROOT"
"$PR_PY" -m applications.pagerank.collect_dcu --help | grep -q -- '--fixed-rounds' || {
  echo "请同步最新版 applications/pagerank 再运行"; exit 1
}
for g in amazon0601 auto cage12 roadNet-TX; do
  [[ -f "$DATA/$g.mtx" ]] || { echo "缺少 $DATA/$g.mtx"; exit 1; }
done

run_pr() {
  local out="$1" rc=0
  shift
  "$PR_PY" -m applications.pagerank.collect_dcu \
    --stage pr --data-dir "$DATA" --spmv-alg "$MV" \
    --rank-updates original --output "$out" "${extra[@]}" "$@" || rc=$?
  if [[ $rc -eq 2 && -f "$out/status.json" ]] && grep -q QUALITY_MISS "$out/status.json"; then
    echo "部分排名未达标，保留计时，继续采集"
  elif [[ $rc -ne 0 ]]; then
    echo "执行异常，请查看 $out/pr/logs 和 failures.jsonl"
    return "$rc"
  fi
}

run_pr "$ROOT/check" --matrix cage12.mtx --repeat 1 --fixed-rounds 10
run_pr "$ROOT/formal" --repeat 5 --fixed-rounds 10,20,30,45,60 \
  --matrix amazon0601.mtx --matrix auto.mtx \
  --matrix cage12.mtx --matrix roadNet-TX.mtx
cat "$ROOT/formal/status.json"
echo
if [[ ${#extra[@]} -eq 0 ]]; then
  wc -l "$ROOT/formal/pr/timings.csv" "$ROOT/formal/pr/best.csv"
  "$PR_PY" - "$ROOT/formal/pr" <<'PY'
import json
import sys
from pathlib import Path

# Normalized graph and query identities from the 2026-12-09 CUDA SpMV run.
expected = {
    "amazon0601": ("1e0a87bbec40ea51bbf0e147de38829e978e014f9c038f6f3a3c14b4a82a7ef9",
                   "d255422f5501f92b4e95820723a14f5756285f3d5dd11125c8381c0e0cbc471d"),
    "auto": ("3a0a20839be1ab2fede4941a9e9ef6c4a67cd4d239d4372e4e82f33de405beea",
             "9849a97a60a9d9cfb5cf134c04fca730aba8b3d0b225c8c2f0d6d770bffdde01"),
    "cage12": ("c9bb83f65aacb46de5e1e7ba66946d8ffdec696053c3d171ab11ceb829b61a85",
               "7909eb2a5776cf5146572045c407ff2f5859168da51802be769a1ea0a68b6360"),
    "roadNet-TX": ("72f03e1ba0861e066df57cea5a979c5afec1d696ae01459018508138dd4e77f3",
                   "6e141c1178c8583febeef454851e76438195e5abc03cf0354dffd97d3d4b3420"),
}
seen = set()
for path in (Path(sys.argv[1]) / "summaries").rglob("summary.json"):
    for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        graph = case["graph_id"]
        if expected.get(graph) != (case["graph_hash"], case["query_hash"]):
            raise SystemExit(f"{graph}: input differs from CUDA, do not pool these results")
        seen.add(graph)
if seen != set(expected):
    raise SystemExit(f"Missing graphs: {set(expected) - seen}")
print("CUDA input identities verified: 4/4")
PY
fi
echo "结果目录 $ROOT"
