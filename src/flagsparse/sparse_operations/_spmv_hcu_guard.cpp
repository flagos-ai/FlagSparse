// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Host-only metadata checks. No HIP calls, device reads or retained tensors.
#include <ATen/core/Tensor.h>
#include <torch/library.h>

namespace {
using at::Tensor;

// Empty means "use the original checked path". Only dense, contiguous,
// real vectors are eligible. In particular, do not specialize on a Python
// object id or version counter: set_ and recycled addresses must stay safe.
template <class Emit>
int inspect(const Tensor& a, const Tensor& i, const Tensor& p,
            const Tensor& x, const Tensor& y, at::TensorList originals,
            int64_t m, int64_t n, Emit emit) {
    const auto dt = a.scalar_type();
    if (m <= 0 || n < 0 || a.numel() != i.numel() || p.numel() - 1 != m ||
        x.numel() != n || y.numel() != m || originals.size() != 3 ||
        i.scalar_type() != at::kInt || p.scalar_type() != at::kInt ||
        (dt != at::kFloat && dt != at::kDouble && dt != at::kHalf && dt != at::kBFloat16) ||
        x.scalar_type() != dt || (y.scalar_type() != dt &&
        !((dt == at::kHalf || dt == at::kBFloat16) && y.scalar_type() == at::kFloat)))
        return 0;

    for (const Tensor* t : {&a, &i, &p, &x, &y}) {
        if (t->layout() != at::kStrided || t->device() != a.device() ||
            t->dim() != 1 || t->stride(0) != 1 || t->is_neg() || t->is_conj())
            return 0;
    }
    const auto& dst = y.storage();
    for (const auto& t : originals) {
        if (t.layout() != at::kStrided) return 0;
        if (dst.is_alias_of(t.storage()) || (t.numel() && dst.data() == t.storage().data()))
            return -1;
    }
    for (const Tensor* t : {&a, &i, &p, &x, &y}) {
        const auto& storage = t->storage();
        if (t != &y && (dst.is_alias_of(storage) ||
                        (t->numel() && dst.data() == storage.data())))
            return -1;
        emit(reinterpret_cast<int64_t>(t->data_ptr()),
             static_cast<int64_t>(storage.nbytes()), t->storage_offset());
    }
    return 1;
}

std::vector<int64_t> signature(const Tensor& a, const Tensor& i, const Tensor& p,
                               const Tensor& x, const Tensor& y, at::TensorList originals,
                               int64_t m, int64_t n) {
    std::vector<int64_t> keys;
    keys.reserve(10);
    const int status = inspect(a, i, p, x, y, originals, m, n,
        [&](int64_t address, int64_t bytes, int64_t) {
            keys.push_back(address);
            keys.push_back(bytes);
        });
    if (status < 0) return {-1};
    if (!status) return {};
    return keys;
}

// Slots are immutable CPU snapshots of metadata, never pointers to dereference.
// Return 1/2 for a match, 0 for a miss, -1 for alias, -2 for unsupported.
int64_t match(const Tensor& a, const Tensor& i, const Tensor& p,
              const Tensor& x, const Tensor& y, at::TensorList originals,
              int64_t m, int64_t n, const Tensor& slots) {
    constexpr int width = 16;  // nnz + 5 * (address, storage bytes, offset)
    TORCH_CHECK(slots.device().is_cpu() && slots.layout() == at::kStrided &&
                slots.scalar_type() == at::kLong && slots.is_contiguous() &&
                !slots.is_neg() && (slots.numel() == width || slots.numel() == 2 * width),
                "invalid HCU V5 binding snapshot");
    const auto* first = slots.data_ptr<int64_t>();
    const auto* second = slots.numel() == width ? first : first + width;
    bool left = first[0] == a.numel(), right = second[0] == a.numel();
    int k = 1;
    const int status = inspect(a, i, p, x, y, originals, m, n,
        [&](int64_t address, int64_t bytes, int64_t offset) {
            left &= first[k] == address && first[k+1] == bytes && first[k+2] == offset;
            right &= second[k] == address && second[k+1] == bytes && second[k+2] == offset;
            k += 3;
        });
    if (status < 0) return -1;
    if (!status) return -2;
    return left ? 1 : (right ? 2 : 0);
}
}  // namespace

TORCH_LIBRARY(flagsparse_hcu_v4, m) {
    m.def("signature(Tensor a, Tensor i, Tensor p, Tensor x, Tensor y, "
          "Tensor[] originals, int m, int n) -> int[]", &signature);
    m.def("match(Tensor a, Tensor i, Tensor p, Tensor x, Tensor y, "
          "Tensor[] originals, int m, int n, Tensor slots) -> int", &match);
}
