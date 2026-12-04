# Backend-owned test suites

Each backend owns one suite description in this directory.  The descriptions
select the runtime override, C API status, and the shared accuracy and benchmark
implementations.  Keeping the operator cases in `tests/pytest` and `tests/`
shared prevents six copies of the same oracle from diverging.

Run a backend suite from the repository root:

```bash
python tools/run_backend_tests.py --backend cuda --phase accuracy --mode quick
python tools/run_backend_tests.py --backend rocm --phase both --ops spmv_csr,spmm_csr
python tools/run_backend_tests.py --backend auto --phase accuracy --ops spmv_csr,spmm_csr
python tools/run_backend_tests.py --backend dcu --phase both --ops spmv_csr,spmm_csr --dry-run
```

The command sets `FLAGSPARSE_BACKEND` from the selected suite. `auto` is the
default and follows the runtime; `hip` and `dcu` alias `rocm`. CUDA and HIP runs
first check the actual PyTorch runtime, visible device and Triton target, failing
before pytest when unavailable. `--dry-run` only prints the resolved command.
The profile's C API buildability is independent of Python runtime availability.

See [DCU/HIP SpMV and SpMM](../../docs/DCU_HIP_SPMX.md) for accuracy, mixed
precision benchmarks, metric definitions and device-allocation rules.
