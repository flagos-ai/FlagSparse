#!/usr/bin/env bash
# Run one stage from the project root in an existing CUDA allocation.
set -eo pipefail
case "${1:-}" in
    check|regular|mixed|profile|dispatch|full) stage=$1 ;;
    *) echo "Usage: bash tools/run_cuda_csr_non.sh {check|regular|mixed|profile|dispatch|full}" >&2; exit 2 ;;
esac
export FLAGSPARSE_RUN_ROOT=${FLAGSPARSE_RUN_ROOT:-/data01/run01/scwb320/exp_tmp}
export MATRIX_DIR=${MATRIX_DIR:-$FLAGSPARSE_RUN_ROOT/matrix}
export FLAGSPARSE_IMAGE=${FLAGSPARSE_IMAGE:-$FLAGSPARSE_RUN_ROOT/images/flagtree.sif}
export FLAGSPARSE_VENV=${FLAGSPARSE_VENV:-$FLAGSPARSE_RUN_ROOT/gcx/vpy}
export FLAGSPARSE_LLVM_ENV=${FLAGSPARSE_LLVM_ENV:-$FLAGSPARSE_RUN_ROOT/soft/llvm/env.sh}
export CLANG=${CLANG:-$(dirname "$FLAGSPARSE_LLVM_ENV")/bin/clang-20}
[[ -f tools/run_cuda_tests.sbatch && -f run_flagsparse_pytest.py ]] || {
    echo "Run this script in the FlagSparse project root." >&2; exit 2;
}
export FLAGSPARSE_CUDA_CSR_REPO="$(pwd -P)"
# A user who entered Singularity manually already has a container and vpy.
if [[ -n ${FLAGSPARSE_CUDA_SESSION_REPO:-} ]]; then
    [[ "$PWD" -ef "$FLAGSPARSE_CUDA_SESSION_REPO" && -n ${VIRTUAL_ENV:-} &&
       "$VIRTUAL_ENV" -ef "$FLAGSPARSE_VENV" && "$(dirname "$(command -v python)")" -ef "$FLAGSPARSE_VENV/bin" ]] || {
        echo "CUDA session project or Python changed. Check the active venv and working directory." >&2; exit 2;
    }
    export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
fi
mkdir -p "$PWD/slurm_results"
mode=${FLAGSPARSE_CUDA_CSR_LAUNCH:-jit}
tag=$stage
if [[ $stage != full && $mode != jit ]]; then tag="$stage-$mode"; fi
out=$(mktemp -d "${FLAGSPARSE_CUDA_CSR_BUNDLE:-$PWD/slurm_results}/csr-non-${SLURM_JOB_ID:-manual}-$tag.XXXXXXXX")
echo "Results: $out"
if [[ $stage == full ]]; then
    if command -v quota >/dev/null && command -v timeout >/dev/null; then
        timeout 5s quota -s 2>&1 | tee "$out/quota.log" || echo "Unable to query user quota." >&2
    fi
    # Each child has an independent output directory. Accuracy failures in a
    # sweep must not prevent collecting the remaining controls and traces.
    export FLAGSPARSE_CUDA_CSR_BUNDLE=$out
    if [[ -n ${FLAGSPARSE_CUDA_SESSION_REPO:-} ]]; then
        python tools/ci/check_gpu_environment.py --require-cuda --require-flagtree \
            --metadata "$out/gpu_environment.json" 2>&1 | tee "$out/environment.log"
    fi
    printf 'stage\tmode\texit_code\n' > "$out/status.tsv"
    failed=0
    function run_cuda_comparison_stage {
        local next=$1 kind=$2 rc=0
        shift 2
        FLAGSPARSE_CUDA_CSR_LAUNCH=$kind bash tools/run_cuda_csr_non.sh "$next" "$@" || rc=$?
        printf '%s\t%s\t%s\n' "$next" "$kind" "$rc" | tee -a "$out/status.tsv"
        # A failed environment preflight will affect every subsequent stage.
        if ((rc == 73)); then exit 73; fi
        if ((rc)); then failed=1; fi
    }
    run_cuda_comparison_stage check v2
    # Reverse method order for mixed. Within dispatch the workers rotate all
    # three methods on the same inputs and the same accelerator stream.
    for launch in jit v1 v2; do
        run_cuda_comparison_stage regular "$launch" --cuda-csr-rhs-seed 2026
    done
    for launch in v2 v1 jit; do
        run_cuda_comparison_stage mixed "$launch" --cuda-csr-rhs-seed 2026
    done
    run_cuda_comparison_stage dispatch jit --all-algorithms --compare-launches \
        --matrices ecology1 neos3 pkustk13 Stanford wiki-Talk mip1 filter3D wave cage12 net150 \
        --precisions f64 f32 f16 bf16 f16-f32 bf16-f32 f32-f64 --profile-iters 12 --timeout 3600
    echo "Results and status: $out"
    cat "$out/status.tsv"
    exit "$failed"
fi
wrapper=(bash tools/run_cuda_tests.sbatch --repo "$PWD" --image "$FLAGSPARSE_IMAGE" --venv "$FLAGSPARSE_VENV")
case "$stage" in
    check)
        entry=tools/ci/check_cuda_csr_non.py
        args=()
        if [[ $mode == v2 ]]; then args+=(--check-launches); fi
        ;;
    regular|mixed)
        entry=tools/run_cuda_spmv_csr_raw.py
        args=("$MATRIX_DIR" --ops non --suite "$stage" --all-algorithms --cuda-csr-public "${@:2}")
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
if [[ -n ${FLAGSPARSE_CUDA_SESSION_REPO:-} ]]; then
    python "$entry" "${args[@]}" --output-dir "$out/data" 2>&1 | tee "$out/launch.log"
else
    "${wrapper[@]}" --entry "$entry" -- "${args[@]}" --output-dir "$out/data" 2>&1 | tee "$out/launch.log"
fi
