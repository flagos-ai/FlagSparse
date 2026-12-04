# Backend Triton Implementations

The shared operators live in `sparse_operations/`. These directories hold only
deliberate per-backend overrides, selected by `_dispatch.install_overrides()`:

| Runtime selector | Implementation directory |
| --- | --- |
| `cuda` | `cuda/` |
| `rocm` | `rocm/` |
| `metax` | `maca/` |
| `mthreads` | `musa/` |
| `ascend` | `ascend/` |
| `xpu` | `xpu/` |

Public imports remain stable. If `backends/<backend>/spmv_csr.py` exists it
shadows `flagsparse.sparse_operations.spmv_csr` at package import. Otherwise the
shared source is used. No full operator copy is needed for launch tuning.

Prefer capability-based constexpr variants, per-architecture profiles and shared
policy helpers before a whole-file override. DCU/HIP CSR SpMV and SpMM use the
shared policies with actual target wave width; their automatic selection and
validation commands are documented in [DCU/HIP SpMV and SpMM](../../../../docs/DCU_HIP_SPMX.md).
Architecture-specific measured profiles must not silently apply to other devices.
