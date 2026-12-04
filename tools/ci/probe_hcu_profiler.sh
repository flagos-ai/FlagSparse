#!/usr/bin/env bash
# Standalone diagnostics; no FlagSparse imports or package installation.
# Logical device IDs refer to the inherited visibility mask.
set -u
umask 022
python_bin=$(command -v "${PYTHON_BIN:-python}") || exit 1
hipprof_bin=$(command -v "${HIPPROF_BIN:-hipprof}" 2>/dev/null || true)
if [[ -z "$hipprof_bin" && -x /opt/dtk/bin/hipprof ]]; then
    hipprof_bin=/opt/dtk/bin/hipprof
fi
out=$(mktemp -d /tmp/hcu_profiler_smoke.XXXXXX) || exit 1
chmod 0755 "$out" || exit 1
mkdir -p "$out/cache" "$out/trace" "$out/pmc" || exit 1
export TRITON_CACHE_DIR="$out/cache"
export PYTHONUNBUFFERED=1
read -r -a devices <<< "${HCU_TEST_DEVICES:-0}"
profile_device=${HCU_PROFILE_DEVICE:-0}
printf 'Report directory: %s\nLogical devices: %s\nProfile device: %s\n' \
    "$out" "${devices[*]}" "$profile_device"

probe() {
    local name=$1 limit=$2 rc=0
    shift 2
    {
        printf 'COMMAND: '
        printf '%q ' "$@"
        printf '\n'
        if command -v timeout >/dev/null 2>&1; then
            timeout -k 15s "${limit}s" "$@" || rc=$?
        else
            "$@" || rc=$?
        fi
        printf '\nEXIT_CODE=%s\n' "$rc"
    } >"$out/$name.log" 2>&1
    printf '%-24s exit=%s\n' "$name" "$rc" | tee -a "$out/status.txt"
    return "$rc"
}

# A real file is required so Triton can inspect the JIT function source.
cat >"$out/smoke.py" <<'PY'
import importlib
import importlib.metadata as md
import os
import subprocess
import sys

print("python:", sys.executable)
for name in ("torch", "flagtree", "triton", "hip-python"):
    try:
        print("distribution:", name, md.version(name))
    except md.PackageNotFoundError:
        print("distribution:", name, "not separately installed")
for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
             "HSA_OVERRIDE_GFX_VERSION", "TRITON_OVERRIDE_ARCH", "ROCM_PATH",
             "TRITON_HIP_CLANG_PATH", "TRITON_CACHE_DIR"):
    print("env:", name, os.environ.get(name, "<unset>"))

import torch
print("torch HIP:", torch.version.hip)
assert torch.version.hip and torch.cuda.is_available(), "HIP device unavailable"
import triton
import triton.language as tl
from triton.runtime import driver
print("triton module:", triton.__version__, triton.__file__)
compiler = importlib.import_module("triton._flagtree_backend").FLAGTREE_BACKEND
print("compiler:", compiler)
assert compiler == "hcu", "Expected the FlagTree HCU compiler"

device, phase = int(sys.argv[1]), sys.argv[2]
assert 0 <= device < torch.cuda.device_count(), "Invalid visible logical device"
torch.cuda.set_device(device)
props = torch.cuda.get_device_properties(device)
target = driver.active.get_current_target()
print("device:", device, props.name, getattr(props, "gcnArchName", "unknown"))
print("target:", target)
assert target.backend == "hip" and target.warp_size == 64, "Expected HIP wave64"
try:
    from triton.compiler.compiler import make_backend
    backend = make_backend(target)
    clang = backend.path_to_rocm_clang()
    print("selected clang:", clang)
    info = subprocess.run([str(clang), "--version"], capture_output=True,
                          text=True, timeout=15, check=False)
    print("clang version exit:", info.returncode, info.stdout, info.stderr)
except Exception as exc:
    print("clang diagnostic:", repr(exc))

@triton.jit
def hcu_profiler_smoke_kernel(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + offsets, values * 2.0 + 1.0, offsets < N)

sizes = {"smoke": [257], "normal": [1, 255, 256, 257, 1048593],
         "profile": [1048593]}[phase]
for n in sizes:
    # CPU reference keeps unrelated PyTorch GPU kernels out of the profile.
    host = (torch.arange(n, dtype=torch.int64) % 1024).to(torch.float32)
    reference = host * 2 + 1
    x = host.to(device=f"cuda:{device}")
    y = torch.empty_like(x)
    for _ in range(4 if phase == "profile" else 1):
        hcu_profiler_smoke_kernel[(triton.cdiv(n, 256),)](
            x, y, n, BLOCK=256, num_warps=4)
    torch.cuda.synchronize(device)
    assert torch.equal(y.cpu(), reference), f"Numerical mismatch: N={n}"
    print(f"CASE_PASS phase={phase} device={device} n={n}")
print(f"APPLICATION_PASS phase={phase} device={device}")
PY

failed=0
profile_ready=0
for device in "${devices[@]}"; do
    if [[ ! "$device" =~ ^[0-9]+$ ]]; then
        printf 'Invalid logical device: %s\n' "$device" >&2
        failed=1
        continue
    fi
    if probe "smoke_device$device" 600 "$python_bin" "$out/smoke.py" "$device" smoke; then
        if probe "normal_device$device" 600 "$python_bin" "$out/smoke.py" "$device" normal; then
            [[ "$device" == "$profile_device" ]] && profile_ready=1
        else
            failed=1
        fi
    else
        failed=1
        printf 'normal_device%s SKIP: smoke failed\n' "$device" | tee -a "$out/status.txt"
    fi
done

if [[ "$profile_ready" == 1 && -n "$hipprof_bin" ]]; then
    # Only flags present in the supplied DTK 25.04 hipprof help are used.
    # Do not filter kernel names until the actual exported names are known.
    probe trace 300 "$hipprof_bin" --hip-trace --output-type 0 \
        -d "$out/trace" -o "$out/trace/result.csv" \
        "$python_bin" "$out/smoke.py" "$profile_device" profile || failed=1
    probe pmc 300 "$hipprof_bin" --pmc --pmc-type 3 \
        -d "$out/pmc" -o "$out/pmc/result.csv" \
        "$python_bin" "$out/smoke.py" "$profile_device" profile || failed=1
    for phase in trace pmc; do
        if grep -Fxq "APPLICATION_PASS phase=profile device=$profile_device" "$out/$phase.log"; then
            printf '%s_application PASS\n' "$phase" | tee -a "$out/status.txt"
        else
            printf '%s_application FAIL: application success marker missing\n' "$phase" | tee -a "$out/status.txt"
            failed=1
        fi
    done
else
    printf 'trace/pmc SKIP: selected device not validated or hipprof missing\n' | tee -a "$out/status.txt"
    failed=1
fi

# Print useful evidence directly; no archive download is required.
for log in "$out"/*.log; do
    printf '\n[%s]\n' "${log##*/}"
    cat -- "$log"
done
"$python_bin" - "$out" <<'PY' | tee "$out/artifacts.txt"
import csv
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
missing_data = False
for phase in ("trace", "pmc"):
    files = sorted(p for p in (root / phase).rglob("*") if p.is_file())
    print(f"\n[{phase} artifacts] files={len(files)}")
    trace_candidates = 0
    csv_has_data = False
    for path in files:
        print("FILE", path.relative_to(root), "bytes=", path.stat().st_size)
        try:
            if path.suffix.lower() == ".csv":
                with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
                    for i, row in enumerate(csv.reader(stream)):
                        if i >= 6:
                            break
                        if i > 0 and any(cell.strip() for cell in row):
                            csv_has_data = True
                        print("CSV", i, repr(row)[:12000])
            elif path.suffix.lower() == ".json" and path.stat().st_size < 32 * 1024**2:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                events = data.get("traceEvents", []) if isinstance(data, dict) else data
                if isinstance(data, dict):
                    print("JSON_KEYS", list(data)[:20])
                hits = [e for e in events if isinstance(e, dict)
                        and "hcu_profiler_smoke_kernel" in json.dumps(e)] if isinstance(events, list) else []
                trace_candidates += len(hits)
                print("TRACE_TARGET_CANDIDATES", len(hits))
                for event in hits[:4]:
                    print("TRACE_EVENT", json.dumps(event, ensure_ascii=False)[:4000])
        except Exception as exc:
            print("ARTIFACT_READ_ERROR", repr(exc))
    if (phase == "trace" and not trace_candidates) or (phase == "pmc" and not csv_has_data):
        print("ARTIFACT_CHECK_FAIL: no target trace evidence or no PMC CSV data rows.")
        missing_data = True
print("\nDATA_REVIEW_REQUIRED: inspect GPU kernel events and actual PMC columns/rows.")
print("Profiler exit=0 or target-name matches alone do not prove valid counter collection.")
print("These diagnostic runs are NOT an operator benchmark or HBM bandwidth measurement.")
sys.exit(1 if missing_data else 0)
PY
summary_rc=${PIPESTATUS[0]}
[[ "$summary_rc" == 0 ]] || failed=1
printf '\n[status]\n'
cat "$out/status.txt"
printf '\nReport directory: %s\nReturn the console output, including artifact previews.\n' "$out"
exit "$failed"
