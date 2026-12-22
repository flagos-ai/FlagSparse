#!/usr/bin/env bash
# Run on the Slurm login node. Pass "gate" for the CUDA preflight only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-all}
run_root=${FLAGSPARSE_RUN_ROOT:-/data/home/scwb320/run}
matrix=${MATRIX_DIR:-$run_root/matrix}
image=${FLAGSPARSE_IMAGE:-$run_root/images/flagtree.sif}
venv=${FLAGSPARSE_VENV:-$run_root/gcx/vpy}
read -ra widths <<< "${WIDTHS:-32}"
extra=()
case "$mode" in
    gate|all) ;;
    extended) extra=(--extended) ;;
    *) echo 'Usage: bash tools/submit_cuda_spmx.sh [gate|all|extended]' >&2; exit 2 ;;
esac
if [[ "$mode" != gate ]]; then
    [[ -d "$matrix" ]] || { echo "Missing matrix directory: $matrix" >&2; exit 2; }
    matrix=$(cd "$matrix" && pwd -P)
    for width in "${widths[@]}"; do
        [[ "$width" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid N: $width" >&2; exit 2; }
    done
fi
mkdir -p slurm_results
manifest=$(mktemp slurm_results/spmx-jobs.XXXXXXXX)
echo "Job list: $manifest"

submit() {
    local label=$1 limit=$2 parent=$3 job
    local -a dependency=()
    shift 3
    if [[ -n "$parent" ]]; then
        dependency=(--dependency="afterok:$parent" --kill-on-invalid-dep=yes)
    fi
    job=$(sbatch --parsable --job-name="$label" --time="$limit" --gres=gpu:1 "${dependency[@]}" \
        tools/run_cuda_tests.sbatch --repo "$PWD" --image "$image" --venv "$venv" \
        --entry tools/run_cuda_spmx.py -- "$@") || return 1
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $job" >&2; return 1; }
    printf '%s\t%s\t%s\n' "$job" "$label" "$parent" | tee -a "$manifest" >&2
    echo "$job"
}

gate=$(submit spmx_gate "${GATE_TIME:-02:00:00}" "" gate)
if [[ "$mode" != gate ]]; then
    for operator in spmv_csr spmv_coo spmv_csc spmm_csr spmm_coo spmm_csc; do
        accuracy=$(submit "acc_$operator" "${ACC_TIME:-12:00:00}" "$gate" accuracy "$operator")
        for op in non trans conj; do
            if [[ "$operator" == spmm_* ]]; then
                for width in "${widths[@]}"; do
                    submit "${operator}_${op}_n$width" "${BENCH_TIME:-12:00:00}" "$accuracy" \
                        bench "$operator" "$matrix" --op "$op" --dense-cols "$width" "${extra[@]}" >/dev/null
                done
            else
                submit "${operator}_$op" "${BENCH_TIME:-12:00:00}" "$accuracy" \
                    bench "$operator" "$matrix" --op "$op" >/dev/null
            fi
        done
    done
fi
echo "Gate log: slurm_results/$gate/test.log"
echo "Job list: $manifest"
