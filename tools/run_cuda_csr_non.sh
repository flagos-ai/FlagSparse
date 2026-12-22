#!/usr/bin/env bash
# Run one stage from the project root in an existing CUDA allocation.
set -eo pipefail
case "${1:-}" in
    check|regular|mixed|profile|dispatch) stage=$1 ;;
    *) echo "Usage: bash tools/run_cuda_csr_non.sh {check|regular|mixed|profile|dispatch}" >&2; exit 2 ;;
esac
export FLAGSPARSE_RUN_ROOT=${FLAGSPARSE_RUN_ROOT:-/data01/run01/scwb320/exp_tmp}
export MATRIX_DIR=${MATRIX_DIR:-$FLAGSPARSE_RUN_ROOT/matrix}
export FLAGSPARSE_IMAGE=${FLAGSPARSE_IMAGE:-$FLAGSPARSE_RUN_ROOT/images/flagtree.sif}
export FLAGSPARSE_VENV=${FLAGSPARSE_VENV:-$FLAGSPARSE_RUN_ROOT/gcx/vpy}
export FLAGSPARSE_LLVM_ENV=${FLAGSPARSE_LLVM_ENV:-$FLAGSPARSE_RUN_ROOT/soft/llvm/env.sh}
[[ -f tools/run_cuda_tests.sbatch && -f run_flagsparse_pytest.py ]] || {
    echo "Run this script in the FlagSparse project root." >&2; exit 2;
}
mkdir -p "$PWD/slurm_results"
out=$(mktemp -d "$PWD/slurm_results/csr-non-${SLURM_JOB_ID:-manual}-$stage.XXXXXXXX")
echo "Results: $out"
wrapper=(bash tools/run_cuda_tests.sbatch --repo "$PWD" --image "$FLAGSPARSE_IMAGE" --venv "$FLAGSPARSE_VENV")
case "$stage" in
    check)
        entry=tools/ci/check_cuda_csr_non.py
        args=()
        ;;
    regular|mixed)
        entry=tools/run_cuda_spmv_csr_raw.py
        args=("$MATRIX_DIR" --ops non --suite "$stage" --all-algorithms --cuda-csr-public)
        ;;
    dispatch)
        entry=tools/run_cuda_csr_dispatch.py
        args=(--matrix-dir "$MATRIX_DIR" "${@:2}")
        ;;
    profile)
        entry=tools/run_cuda_spmv_csr_profile.py
        matrices=()
        for stem in roadNet-TX filter3D neos3 mip1; do
            mapfile -d '' -t paths < <(find "$MATRIX_DIR" -name "$stem.mtx" -print0)
            if (( ${#paths[@]} != 1 )); then
                echo "Expected one $stem.mtx under $MATRIX_DIR" >&2; exit 2
            fi
            matrices+=("${paths[0]}")
        done
        args=(--matrix "${matrices[@]}" --suite both --profile nsys --profile-iters 5 --cuda-csr-public
              --alg csr_row_scalar_bound csr_subgroup_pair_mixed csr_nnz_tile_reduce
                    csr_cursor_stream_atomic csr_alpha_vector_raw csr_alpha_adaptive_raw)
        ;;
esac
"${wrapper[@]}" --entry "$entry" -- "${args[@]}" --output-dir "$out/data" 2>&1 | tee "$out/launch.log"
