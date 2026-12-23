#!/bin/bash -l
#SBATCH --job-name=flagsparse-cuda
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=flagsparse-%j.out
#SBATCH --error=flagsparse-%j.err

# Submit from the repository root, or provide --repo explicitly.
# Scheduler options belong BEFORE this filename; test options follow --.
set -euo pipefail

usage() {
    cat <<'HELP'
sbatch [Slurm options] tools/run_cuda_tests.sbatch [wrapper options] -- [test arguments]

Wrapper options:
  --repo PATH       Repository (default: FLAGSPARSE_REPO, current repo, submission directory)
  --image PATH      Image (default: $HOME/run/images/flagtree.sif)
  --venv PATH       Venv (default: FLAGSPARSE_VENV, then active VIRTUAL_ENV,
                    then /data/home/scwb320/run/gcx/vpy)
  --libcuda PATH    Triton libcuda directory (default: /usr/local/cuda/compat/lib.real)
  --entry PATH      Python entry relative to repo (default: run_flagsparse_pytest.py)
  --help           Show this help; no container or tests started

All arguments after -- are passed verbatim to the Python entry, without eval.
The runner gets a job-specific --results-dir unless one was supplied explicitly.
Use --entry tests/test_spmv_csr.py (etc.) to run a benchmark directly.
Optional FLAGSPARSE_RUN_ROOT: absolute host directory containing images/flagtree.sif,
gcx/vpy, matrix and soft/llvm/env.sh. It replaces the legacy defaults (including
the active host venv). Explicit options and FLAGSPARSE_* paths still win.
The container sees this directory at its physical path and both old run paths.
LLVM environment is sourced inside the container when present:
  FLAGSPARSE_LLVM_ENV (default: /data/home/scwb320/run/soft/llvm/env.sh)
An override must name a file visible inside the container.
An explicit CLANG environment variable is forwarded to the container for TLE Raw;
it takes precedence over the LLVM environment and is checked inside the container.
Without an explicit CLANG, compiler discovery uses the loaded environment.
No compiler is installed by this wrapper.
HELP
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
# Interactive allocations retain their original SLURM_SUBMIT_DIR even after cd.
# Prefer a repository in the current directory when no explicit override exists.
if [[ -n "${FLAGSPARSE_REPO:-}" ]]; then
    repo=$FLAGSPARSE_REPO
elif [[ -f "$PWD/run_flagsparse_pytest.py" ]]; then
    repo=$PWD
else
    repo=${SLURM_SUBMIT_DIR:-$PWD}
fi
run_root=${FLAGSPARSE_RUN_ROOT:-}
if [[ -n "$run_root" ]]; then
    image=${FLAGSPARSE_IMAGE:-$run_root/images/flagtree.sif}
    venv=${FLAGSPARSE_VENV:-$run_root/gcx/vpy}
else
    image=${FLAGSPARSE_IMAGE:-$HOME/run/images/flagtree.sif}
    venv=${FLAGSPARSE_VENV:-${VIRTUAL_ENV:-/data/home/scwb320/run/gcx/vpy}}
fi
libcuda=${FLAGSPARSE_LIBCUDA:-/usr/local/cuda/compat/lib.real}
entry=run_flagsparse_pytest.py
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --) shift; break ;;
        --repo|--image|--venv|--libcuda|--entry)
            (($# >= 2)) || die "Missing value for $1"
            case "$1" in
                --repo) repo=$2 ;;
                --image) image=$2 ;;
                --venv) venv=$2 ;;
                --libcuda) libcuda=$2 ;;
                --entry) entry=$2 ;;
            esac
            shift 2 ;;
        *) die "Unknown wrapper option $1; put Python test arguments after --" ;;
    esac
done

if [[ -n "$run_root" ]]; then
    [[ "$run_root" == /* && -d "$run_root" ]] || die "Invalid absolute FLAGSPARSE_RUN_ROOT: $run_root"
    run_root=$(cd "$run_root" && pwd -P)
    [[ "$run_root" != / ]] || die "FLAGSPARSE_RUN_ROOT cannot be /"
    llvm_env=${FLAGSPARSE_LLVM_ENV:-$run_root/soft/llvm/env.sh}
    matrix_dir=${MATRIX_DIR:-$run_root/matrix}
    if [[ -d "$matrix_dir" ]]; then
        matrix_dir=$(cd "$matrix_dir" && pwd -P)
    elif [[ -n ${MATRIX_DIR:-} ]]; then
        die "Matrix directory not found: $matrix_dir"
    else
        matrix_dir=  # Synthetic tests do not require a matrix collection.
    fi
else
    llvm_env=${FLAGSPARSE_LLVM_ENV:-/data/home/scwb320/run/soft/llvm/env.sh}
fi
[[ -n "$venv" ]] || die "--venv must name a virtual environment"
[[ -d "$repo" ]] || die "Repository does not exist: $repo"
repo=$(cd "$repo" && pwd -P)
[[ -f "$repo/run_flagsparse_pytest.py" ]] || die "Not a FlagSparse repository: $repo"
[[ -f "$image" ]] || die "Image not found: $image"
[[ -f "$venv/bin/activate" ]] || die "Venv not found: $venv"
# Resolve paths before the container changes its working directory.
image=$(cd "$(dirname "$image")" && printf '%s/%s' "$PWD" "$(basename "$image")")
venv=$(cd "$venv" && pwd -P)
[[ "$entry" != /* && "$entry" != *..* && "$entry" == *.py ]] || die "--entry must be a repo-relative Python file"
[[ -f "$repo/$entry" ]] || die "Entry not found: $repo/$entry"

type module >/dev/null 2>&1 || die "module is unavailable; initialize the cluster module environment before sbatch"
module load apptainer/1.2.4
if command -v apptainer >/dev/null 2>&1; then
    container=apptainer
elif command -v singularity >/dev/null 2>&1; then
    container=singularity
else
    die "module load apptainer did not provide apptainer or singularity"
fi

job_tag=${SLURM_JOB_ID:-manual-$(date +%Y%m%d-%H%M%S)-$$}
if [[ -z ${SLURM_JOB_ID:-} && ${FLAGSPARSE_CUDA_CSR_BUNDLE:-} == */csr-non-manual-full.* ]]; then
    # All children of one interactive full sweep reuse a single JIT cache.
    job_tag=$(basename "$FLAGSPARSE_CUDA_CSR_BUNDLE")
fi
job_dir="$repo/slurm_results/$job_tag"
mkdir -p "$job_dir"
args=("$@")
if [[ "$entry" == run_flagsparse_pytest.py ]]; then
    has_results=0
    for arg in "${args[@]}"; do
        case "$arg" in --results-dir|--results-dir=*) has_results=1 ;; esac
    done
    if ((has_results == 0)); then
        args+=(--results-dir "$job_dir/results")
    fi
fi

# --cleanenv must not discard Slurm's GPU selection. Do not hard-code GPU 0.
gpu_env=()
if [[ -n ${FLAGSPARSE_CUDA_CSR_REPO:-} && -n "$run_root" ]]; then
    gpu_env+=(--env "FLAGSPARSE_CUDA_CSR_REPO=$repo")
fi
if [[ -n ${FLAGSPARSE_CUDA_CSR_LAUNCH:-} ]]; then
    case "$FLAGSPARSE_CUDA_CSR_LAUNCH" in
        jit|v1|v2) gpu_env+=(--env "FLAGSPARSE_CUDA_CSR_LAUNCH=$FLAGSPARSE_CUDA_CSR_LAUNCH") ;;
        *) die "FLAGSPARSE_CUDA_CSR_LAUNCH must be jit, v1 or v2" ;;
    esac
fi
if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
    gpu_env+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi
if [[ -n ${CLANG:-} ]]; then
    # This can name a container-only path; do not test it on the host.
    gpu_env+=(--env "CLANG=$CLANG")
fi
# The external-matrix accuracy opt-in is independent of the benchmark input.
if [[ -n ${FLAGSPARSE_SPMV_CSR_MTX_DIR:-} ]]; then
    [[ -d "$FLAGSPARSE_SPMV_CSR_MTX_DIR" ]] || die "External CSR matrix directory does not exist"
    if [[ -n "$run_root" ]]; then
        FLAGSPARSE_SPMV_CSR_MTX_DIR=$(cd "$FLAGSPARSE_SPMV_CSR_MTX_DIR" && pwd -P)
    fi
    gpu_env+=(--env "FLAGSPARSE_SPMV_CSR_MTX_DIR=$FLAGSPARSE_SPMV_CSR_MTX_DIR")
fi
if [[ -n "$run_root" ]]; then
    # Copied activation scripts and LLVM settings can use either historical path.
    # Never mount the empty /data parent over these destinations.
    binds=(--pwd "$repo")
    # Bind each host tree once, including overrides outside the run tree.
    declare -A host_dirs=()
    for dir in "$run_root" "$repo" "$venv" "$matrix_dir" "${FLAGSPARSE_SPMV_CSR_MTX_DIR:-}"; do
        if [[ -n "$dir" ]]; then host_dirs["$dir"]=1; fi
    done
    for dir in "${!host_dirs[@]}"; do
        for parent in "${!host_dirs[@]}"; do
            [[ "$dir" == "$parent/"* ]] && continue 2
        done
        binds+=(--bind "$dir:$dir")
    done
    for alias_path in /data/home/scwb320/run /data/run01/scwb320; do
        if [[ "$alias_path" != "$run_root" ]]; then
            binds+=(--bind "$run_root:$alias_path")
        fi
    done
    gpu_env+=(--env "FLAGSPARSE_RUN_ROOT=$run_root" --env "FLAGSPARSE_LLVM_ENV=$llvm_env")
    if [[ -n "$matrix_dir" ]]; then
        gpu_env+=(--env "MATRIX_DIR=$matrix_dir")
    fi
    # Avoid an implicit bind of the caller's cwd. --pwd selects the repo inside.
    cd /tmp
else
    binds=(--bind /data:/data --bind "$repo:$repo" --bind "$venv:$venv")
fi
printf 'Job=%s Host=%s Repo=%s\nImage=%s Venv=%s Entry=%s\n' \
    "$job_tag" "$(hostname)" "$repo" "$image" "$venv" "$entry"

# Noninteractive exec replaces the interactive `singularity shell` workflow.
exec "$container" exec --nv --cleanenv \
    "${binds[@]}" \
    "${gpu_env[@]}" "$image" /bin/bash -s -- \
    "$repo" "$venv" "$libcuda" "$entry" "$job_dir" "$llvm_env" "${CLANG:-}" "${args[@]}" <<'CONTAINER'
set -eo pipefail
repo=$1 venv=$2 libcuda=$3 entry=$4 job_dir=$5 llvm_env=$6 requested_clang=$7
shift 7
function preflight_failed {
    if [[ -n ${FLAGSPARSE_CUDA_CSR_REPO:-} ]]; then exit 73; fi
    exit "$1"
}
if [[ -n ${FLAGSPARSE_CUDA_CSR_REPO:-} ]]; then
    [[ -r "$llvm_env" ]] || { echo "ERROR: Cannot read LLVM environment $llvm_env" >&2; exit 73; }
    export FLAGSPARSE_VENV="$venv"
fi
# Load after --cleanenv, before venv activation and nounset. This also loads
# LLVM's shared-library paths without replacing the selected Python environment.
llvm_env_status=not_found
if [[ -f "$llvm_env" ]]; then
    source "$llvm_env"
    llvm_env_status=loaded
else
    printf 'NOTE: LLVM environment not found: %s; using existing compiler settings.\n' "$llvm_env" >&2
fi
# Preserve a host override even when env.sh supplies its own CLANG.
if [[ -n "$requested_clang" ]]; then
    export CLANG="$requested_clang"
fi
source "$venv/bin/activate"
set -u
cd "$repo"
if [[ -n ${FLAGSPARSE_CUDA_CSR_REPO:-} ]]; then
    export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
    export TMPDIR=/tmp TMP=/tmp TEMP=/tmp
    export XDG_CACHE_HOME="$FLAGSPARSE_RUN_ROOT/zyq/.cache"
    export TRITON_HOME="$FLAGSPARSE_RUN_ROOT/zyq/.triton"
    export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" CUPY_CACHE_DIR="$XDG_CACHE_HOME/cupy"
    export PATH="$PATH:/usr/local/cuda/bin:/usr/local/bin"
fi
if [[ -n ${CLANG:-} ]]; then
    if [[ "$CLANG" == */* ]]; then
        [[ -f "$CLANG" && -x "$CLANG" ]] || {
            printf 'ERROR: CLANG is not an executable file inside the container: %s\n' "$CLANG" >&2
            preflight_failed 2
        }
    else
        command -v "$CLANG" >/dev/null 2>&1 || {
            printf 'ERROR: CLANG is not on the container PATH: %s\n' "$CLANG" >&2
            preflight_failed 2
        }
    fi
fi
[[ -d "$libcuda" ]] || { echo "ERROR: libcuda directory missing: $libcuda" >&2; exit 2; }
[[ -e "$libcuda/libcuda.so" || -e "$libcuda/libcuda.so.1" ]] || {
    echo "ERROR: libcuda.so/libcuda.so.1 not found in $libcuda" >&2; exit 2;
}
unset TRITON_LIBCUDA_PATH
export TRITON_LIBCUDA_PATH="$libcuda"
export PYTHONPATH="$repo/src:$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
# Scope runner GPU ids to the Slurm allocation, including UUID-based masks.
if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
    export FLAGSPARSE_SLURM_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
# Writable and isolated across jobs; compilation/warmup remain the runner's job.
export TRITON_CACHE_DIR="$job_dir/triton_cache"
mkdir -p "$TRITON_CACHE_DIR" || preflight_failed "$?"
python_command=$(command -v python)
# activate can retain the original /data/home/... spelling while the host
# resolved --venv through a symlink to /data/run01/.... Compare directories,
# not path strings or the Python executable (venvs can share its symlink target).
if [[ -z "${VIRTUAL_ENV:-}" || ! "$VIRTUAL_ENV" -ef "$venv" ||
      ! "$(dirname "$python_command")" -ef "$venv/bin" ]]; then
    printf 'ERROR: venv mismatch: requested=%s activated=%s Python=%s\n' \
        "$venv" "${VIRTUAL_ENV-<unset>}" "$python_command" >&2
    preflight_failed 2
fi
{
    printf 'Python=%s\nTRITON_LIBCUDA_PATH=%s\nCUDA_VISIBLE_DEVICES=%s\n' \
        "$python_command" "$TRITON_LIBCUDA_PATH" "${CUDA_VISIBLE_DEVICES-<unset>}"
    printf 'LLVM_ENV=%s (%s)\n' "$llvm_env" "$llvm_env_status"
    if [[ -n ${CLANG:-} ]]; then printf 'CLANG=%s\n' "$CLANG"; fi
    if [[ -n ${FLAGSPARSE_CUDA_CSR_REPO:-} ]]; then "$CLANG" --version || exit 73; fi
    "$python_command" --version
    printf 'Command:'; printf ' %q' "$python_command" "$entry" "$@"; printf '\n'
} | tee "$job_dir/launch.txt"
"$python_command" tools/ci/check_gpu_environment.py --require-cuda --require-flagtree \
    --metadata "$job_dir/gpu_environment.json" 2>&1 | tee "$job_dir/environment.log" || preflight_failed "$?"
# pipefail preserves the Python exit status while keeping a per-job log.
# Accuracy statuses must still be read from the runner's JSON/CSV reports.
"$python_command" "$entry" "$@" 2>&1 | tee "$job_dir/test.log"
CONTAINER
