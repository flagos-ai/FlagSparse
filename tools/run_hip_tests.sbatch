#!/usr/bin/env bash
#SBATCH --job-name=flagsparse-hip
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=flagsparse-hip-%j.out
#SBATCH --error=flagsparse-hip-%j.err

# Use the job's configured DTK/PyTorch/FlagTree environment.
set -euo pipefail
usage() {
    cat <<'HELP'
sbatch [Slurm options] tools/run_hip_tests.sbatch [options] -- [test arguments]
  --repo PATH      Repository (default: FLAGSPARSE_REPO, current repo, submit dir)
  --gpus IDS       Comma-separated visible logical IDs, e.g. 0 or 1,0 (default: 0)
  --python PATH    Configured Python/venv executable (also exported as PYTHON_BIN)
                   (default: FLAGSPARSE_PYTHON or python)
  --entry PATH     Repo-relative .py/.sh file, or pytest for python -m pytest
                   (default: tools/run_backend_tests.py)
  --dry-run        Print selection and command; no GPU probe or tests
  --help           Show help

Pass test arguments after --, without shell re-evaluation. GPU IDs index the
inherited allocation; children see the selected cards renumbered from zero.
The default runner distributes operators across those cards. Direct pytest
runs once; exposing multiple cards does not automatically distribute cases.
Load the target environment before submission or use --python. No container,
compiler installation, version upgrade, or TLE/Raw requirement is implicit.
HELP
}
die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
repo=${FLAGSPARSE_REPO:-$PWD}
[[ -f "$repo/run_flagsparse_pytest.py" ]] || repo=${FLAGSPARSE_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
gpus=0 python_bin=${FLAGSPARSE_PYTHON:-python} entry=tools/run_backend_tests.py dry_run=0
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --dry-run) dry_run=1; shift ;;
        --) shift; break ;;
        --repo|--gpus|--python|--entry)
            (($# >= 2)) || die "Missing value for $1"
            case "$1" in
                --repo) repo=$2 ;; --gpus) gpus=$2 ;;
                --python) python_bin=$2 ;; --entry) entry=$2 ;;
            esac
            shift 2 ;;
        *) die "Unknown wrapper option $1; put test arguments after --" ;;
    esac
done
[[ -f "$repo/run_flagsparse_pytest.py" ]] || die "Not a FlagSparse repository: $repo"
repo=$(cd "$repo" && pwd -P)
cd "$repo"
python_bin=$(command -v "$python_bin") || die "Python executable not found"
python_bin=$(cd "$(dirname "$python_bin")" && printf '%s/%s' "$PWD" "$(basename "$python_bin")")
export PYTHON_BIN="$python_bin"
if [[ "$entry" != pytest ]]; then
    [[ "$entry" != /* && "$entry" != *..* && -f "$entry" ]] || die "Entry must be a repo-relative file"
fi
export FLAGSPARSE_BACKEND=rocm PYTHONUNBUFFERED=1
export PYTHONPATH="$repo/src:$repo${PYTHONPATH:+:$PYTHONPATH}"
# Map every ID against the same original mask; leave ROCR's outer filter intact.
selection=$("$python_bin" - "$gpus" <<'PY'
import os
import sys
from run_flagsparse_pytest import parse_gpus, _hip_child_visible_device
ids = parse_gpus(sys.argv[1])
if any(i < 0 for i in ids) or len(set(ids)) != len(ids):
    raise SystemExit("--gpus requires distinct, nonnegative logical IDs")
try:
    mask = ",".join(_hip_child_visible_device(dict(os.environ), i) for i in ids)
except ValueError as exc:
    raise SystemExit(str(exc))
print(f"{mask}|{','.join(map(str, range(len(ids))))}|{len(ids)}")
PY
)
IFS='|' read -r mask local_ids device_count <<< "$selection"
export HIP_VISIBLE_DEVICES="$mask" CUDA_VISIBLE_DEVICES="$mask"
job_tag=${SLURM_JOB_ID:-manual-$(date +%Y%m%d-%H%M%S)}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}-$$
export FLAGSPARSE_JOB_DIR="$repo/slurm_results/hip-$job_tag"
export TRITON_CACHE_DIR="$FLAGSPARSE_JOB_DIR/triton_cache"
args=("$@")
has_arg() { local arg; for arg in "${args[@]}"; do
    [[ "$arg" == "$1" || "$arg" == "$1="* ]] && return 0
done; return 1; }
case "$entry" in
    pytest)
        command=("$python_bin" -m pytest)
        has_arg --junitxml || has_arg --junit-xml || args+=(--junitxml "$FLAGSPARSE_JOB_DIR/pytest.xml") ;;
    tools/run_backend_tests.py|run_flagsparse_pytest.py)
        has_arg --gpus && die "Set --gpus before --; the runner is renumbered automatically"
        has_arg --backend && die "This wrapper selects the HIP backend"
        command=("$python_bin" "$entry" --gpus "$local_ids")
        [[ "$entry" != tools/run_backend_tests.py ]] || command+=(--backend hip)
        has_arg --results-dir || args+=(--results-dir "$FLAGSPARSE_JOB_DIR/results") ;;
    *.py) command=("$python_bin" "$entry") ;;
    *.sh) command=(bash "$entry") ;;
    *) die "--entry must be pytest or a .py/.sh file" ;;
esac
print_launch() {
    printf 'Repo=%s\nPython=%s\nSelected logical IDs=%s\nHIP_VISIBLE_DEVICES=%s\nROCR_VISIBLE_DEVICES=%s\nResults=%s\n' \
        "$repo" "$python_bin" "$gpus" "$mask" "${ROCR_VISIBLE_DEVICES-<unset>}" "$FLAGSPARSE_JOB_DIR"
    printf 'Command:'; printf ' %q' "${command[@]}" "${args[@]}"; printf '\n'
}
if ((dry_run)); then print_launch; exit 0; fi
mkdir -p "$TRITON_CACHE_DIR"
for key in TMPDIR TMP TEMP; do
    [[ -d "${!key:-}" ]] || export "$key=/tmp"
done
print_launch | tee "$FLAGSPARSE_JOB_DIR/launch.txt"
"$python_bin" tools/ci/check_gpu_environment.py --require-hcu --require-flagtree \
    --min-device-count "$device_count" --metadata "$FLAGSPARSE_JOB_DIR/environment.json" \
    2>&1 | tee "$FLAGSPARSE_JOB_DIR/environment.log"
# pipefail preserves preflight/test failure even when tee succeeds.
"${command[@]}" "${args[@]}" 2>&1 | tee "$FLAGSPARSE_JOB_DIR/test.log"
