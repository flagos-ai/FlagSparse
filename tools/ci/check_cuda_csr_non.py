"""Strict CUDA CSR Non regression selection. Use with run_cuda_tests.sbatch."""
import argparse
import os
from pathlib import Path

import pytest


class RealNon:
    def __init__(self, check_launches=False):
        self.skipped = []
        self.check_launches = check_launches

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        from flagsparse.sparse_operations import _spmv_csr_config as policy
        from tools.run_cuda_spmv_csr_raw import MIXED, REGULAR, select

        if os.environ.get("FLAGSPARSE_CUDA_CSR_REPO"):
            from tools.ci.check_gpu_environment import cuda_csr_sources
            cuda_csr_sources()
        raw = set(select(policy, "non", raw_only=True))
        types = {(s, s) for s in REGULAR} | {(s.split(":")[0], s.split(":")[2]) for s in MIXED}
        expected = {(name, a, y) for name in raw for a, y in types}
        native = set()
        launches = set()
        keep, drop = [], []
        for item in items:
            params = item.callspec.params if hasattr(item, "callspec") else {}
            name = item.originalname or ""
            alg = params.get("alg")
            is_raw = item.get_closest_marker("tle_raw") is not None
            selected = (name in ("test_spmv_csr_non_real_reductions", "test_spmv_csr_fp32_fp64",
                                 "test_spmv_csr_cuda_launch")
                        or (is_raw and name.startswith(("test_spmv_csr_alpha_csr_", "test_spmv_csr_portfolio_"))))
            if (not selected or params.get("op", "non") != "non"
                    or alg == "csr_alpha_transpose_raw"
                    or any(getattr(params.get(k), "is_complex", False) for k in ("dtype", "output_dtype", "output"))):
                drop.append(item)
                continue
            keep.append(item)
            if name == "test_spmv_csr_cuda_launch":
                launches.add((alg, policy.dtype_name(params["dtype"]), policy.dtype_name(params["output_dtype"])))
            if is_raw and name in ("test_spmv_csr_alpha_csr_native", "test_spmv_csr_portfolio_native"):
                native.add((alg, policy.dtype_name(params["dtype"]), policy.dtype_name(params["output_dtype"])))
        if native != expected:
            raise pytest.UsageError(f"CUDA Raw coverage mismatch: missing={expected-native}, unexpected={native-expected}")
        if self.check_launches:
            routes = select(policy, "non", all_algorithms=True)
            required = {(name, a, y) for name in routes for a, y in types}
            if launches != required:
                raise pytest.UsageError(f"CUDA launch coverage mismatch: missing={required-launches}, unexpected={launches-required}")
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
        print(f"CSR Non: {len(keep)} real cases, {len(native)} distinct native Raw algorithm/type combinations")

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped.append(report.nodeid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--collect-only", action="store_true", help="Check coverage without hardware")
    parser.add_argument("--check-launches", action="store_true", help="Verify V1/V2 cache hits and outputs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gate = RealNon(args.check_launches)
    # Discover tests/pytest/conftest.py before parsing directory-specific options.
    # It already defaults to normal mode. A separate "normal" token can be
    # mistaken for a collection path during pytest's preliminary parse.
    files = ["tests/pytest/test_spmv_csr_accuracy.py", "tests/pytest/test_spmv_csr_fp32_fp64.py"]
    if args.check_launches:
        files.append("tests/pytest/test_spmv_csr_cuda_launch.py")
    code = pytest.main([*files,
                        "-o", "addopts=", "-q", "-ra",
                        "--collect-only" if args.collect_only else "--require-flagtree",
                        f"--junitxml={args.output_dir / 'accuracy.xml'}"],
                       plugins=[gate])
    if gate.skipped:
        print("Required CUDA cases skipped:", *gate.skipped, sep="\n")
    return int(code) or int(bool(gate.skipped))


if __name__ == "__main__":
    raise SystemExit(main())
