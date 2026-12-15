#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Independent of PageRank. Test the current FlagSparse HCU Raw CSR implementation.
set -euo pipefail
umask 022
test -s src/flagsparse/sparse_operations/_spmv_tle_hcu.hip || { echo 'Missing FlagSparse HIP source'; exit 2; }
if [[ ${HCU_TOOLCHAIN_LOADED:-0} != 1 && -f "$HOME/.hcu-flagtree.env" ]]; then source "$HOME/.hcu-flagtree.env"; fi
export FLAGSPARSE_BACKEND=rocm AMDGCN_USE_BUFFER_OPS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
OUT="$(mktemp -d "${HCU_RESULTS_DIR:-$PWD}/hcu_raw.XXXXXXXX")"
chmod 755 "$OUT"
echo "Results: $OUT"
export TRITON_CACHE_DIR="${HCU_RAW_CACHE_DIR:-$OUT/cache}"
python tools/ci/check_gpu_environment.py --require-hcu --require-flagtree \
    --expected-triton-version 3.6 --require-hcu-tle --metadata "$OUT/environment.json" \
    >"$OUT/environment.log" 2>&1 || { tail -n 16 "$OUT/environment.log"; exit 1; }

# Do not export full compiler banners, which may contain internal build URLs.
python - >"$OUT/raw-tools.log" 2>&1 <<'PY' || { cat "$OUT/raw-tools.log"; exit 1; }
import re, subprocess
from pathlib import Path
import flagsparse, triton
from triton.experimental.tle.raw.hcu import runtime as rt
from triton.backends.hcu.tle_supported import TLE_SUPPORTED_PRIMITIVES
if Path(flagsparse.__file__).resolve() != (Path.cwd() / "src/flagsparse/__init__.py").resolve():
    raise RuntimeError("FlagSparse imported from a different checkout")
if "raw.call" not in TLE_SUPPORTED_PRIMITIVES:
    raise RuntimeError("missing raw.call")
print("arch", rt._offload_arch(), "raw.call_smem", "raw.call_smem" in TLE_SUPPORTED_PRIMITIVES)
print("DTK", rt.HIPBackend.path_to_rocm(), "LLVM", rt.HIPBackend.path_to_rocm_llvm())
for name, resolve in [("clang", rt.HIPBackend.path_to_rocm_clang),
                      ("llvm-extract", lambda: rt._resolve_llvm_tool("llvm-extract")),
                      ("ld.lld", rt.HIPBackend.path_to_rocm_lld)]:
    # Keep the ld.lld symlink name: LLVM's multicall driver selects its mode from argv[0].
    path = Path(resolve())
    banner = subprocess.check_output([str(path), "--version"], text=True, stderr=subprocess.STDOUT)
    version = re.search(r"\b\d+\.\d+(?:\.\d+)?", banner)
    print(name, path, version.group() if version else "version unavailable")
PY
cat "$OUT/raw-tools.log"
run_cases() {
    local stage=$1 mode=$2 selector=$3 filter=$4 expected=$5 rc=0
    python -m pytest -q -ra --tb=long "tests/pytest/test_spmv_csr_accuracy.py::$selector" \
        --mode "$mode" -m tle_raw -k "$filter" -o junit_family=xunit1 \
        --junitxml="$OUT/$stage.xml" >"$OUT/$stage.log" 2>&1 || rc=$?
    python - "$OUT/$stage.xml" "$rc" "$expected" <<'PY'
import sys, xml.etree.ElementTree as ET
from pathlib import Path
path = Path(sys.argv[1])
cases = list(ET.parse(path).iter("testcase")) if path.exists() else []
bad = [c.get("name") for c in cases if any(c.find(t) is not None for t in ("skipped","failure","error"))]
print(path.stem, "exit", sys.argv[2], "cases", len(cases), "bad", len(bad), bad[:3])
if int(sys.argv[2]) or len(cases) != int(sys.argv[3]) or bad:
    raise SystemExit(f"STOP: see {path.with_suffix('.log')}")
PY
}
run_cases raw_smoke quick test_spmv_csr_alpha_csr_native 'csr_alpha_scalar_raw-non and regular-f32' 1
if [[ ${HCU_RAW_FULL:-0} == 1 ]]; then
    # Three Raw wave64 kernels, then all ten non-transpose Alpha Raw algorithms
    # and the dedicated transpose algorithm. Keep errors from both groups.
    failed=0
    run_cases raw_wave64 quick test_spmv_csr_alpha_hcu_wave64 'not regular-c128' 9 || failed=1
    run_cases raw_regular_mixed normal test_spmv_csr_alpha_csr_native \
        '(_raw-non or csr_owner_selective_raw_atomic-non or csr_alpha_transpose_raw-trans) and not regular-c64 and not regular-c128' 66 || failed=1
    exit "$failed"
fi
run_cases raw_regular_mixed normal test_spmv_csr_alpha_csr_native 'csr_alpha_scalar_raw-non and not regular-c64 and not regular-c128' 6
run_cases raw_wave64 quick test_spmv_csr_alpha_hcu_wave64 'csr_owner_selective_raw_atomic and not regular-c128' 3
echo "Raw smoke passed for the tested cases only. Results: $OUT"
