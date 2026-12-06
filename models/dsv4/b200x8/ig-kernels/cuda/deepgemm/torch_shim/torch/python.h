// S1 W-D: minimal torch shim -- torch::Tensor and the dtype vocabulary used
// by the DeepGEMM host launcher.
//
// The launcher treats a tensor as an opaque handle: a device pointer plus
// dtype/sizes/strides. There is no autograd, no dispatcher, no Storage, and
// no Python interpreter here. Everything is const-correct enough for the
// DeepGEMM headers that read tensor metadata only.
// English-only code (gate: scripts/check-code-english.sh).
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/core/IntArrayRef.h>
#include <c10/core/ScalarType.h>
#include <c10/util/accumulate.h>
#include <c10/util/strides.h>

namespace at {
using ScalarType = c10::ScalarType;
using c10::kBFloat16;
using c10::kByte;
using c10::kChar;
using c10::kFloat;
using c10::kFloat4_e2m1fn_x2;
using c10::kFloat8_e4m3fn;
using c10::kFloat8_e5m2;
using c10::kInt;
using c10::kInt8;
}  // namespace at

namespace torch {

using ScalarType = c10::ScalarType;
using IntArrayRef = c10::IntArrayRef;
using c10::kBFloat16;
using c10::kByte;
using c10::kChar;
using c10::kFloat;
using c10::kFloat4_e2m1fn_x2;
using c10::kFloat8_e4m3fn;
using c10::kFloat8_e5m2;
using c10::kInt;
using c10::kInt8;

// A device tensor handle: (pointer, dtype, row-major sizes/strides).
class Tensor {
    void* data_ = nullptr;
    ScalarType dtype_ = ScalarType::Float;
    std::vector<int64_t> sizes_ = {};
    std::vector<int64_t> strides_ = {};
    bool defined_ = false;

    int64_t normalize(const int64_t dim) const {
        return dim < 0 ? static_cast<int64_t>(sizes_.size()) + dim : dim;
    }

public:
    Tensor() = default;

    Tensor(void* data, const ScalarType dtype, std::vector<int64_t> sizes)
        : data_(data), dtype_(dtype), sizes_(std::move(sizes)), defined_(true) {
        strides_.assign(sizes_.size(), 1);
        for (std::size_t i = sizes_.size(); i-- > 1;)
            strides_[i - 1] = strides_[i] * sizes_[i];
    }

    // Explicit-stride form: the W-D ABI passes the exact packed-FP4 and
    // packed-SF strides DeepGEMM TMA descriptors require (not row-major).
    Tensor(void* data, const ScalarType dtype, std::vector<int64_t> sizes, std::vector<int64_t> strides)
        : data_(data), dtype_(dtype), sizes_(std::move(sizes)), strides_(std::move(strides)), defined_(true) {}

    bool defined() const { return defined_; }
    int64_t dim() const { return static_cast<int64_t>(sizes_.size()); }
    int64_t size(const int64_t d) const { return sizes_[normalize(d)]; }
    IntArrayRef sizes() const { return IntArrayRef(sizes_.data(), sizes_.size()); }
    int64_t stride(const int64_t d) const { return strides_[normalize(d)]; }
    IntArrayRef strides() const { return IntArrayRef(strides_.data(), strides_.size()); }
    ScalarType scalar_type() const { return dtype_; }
    std::size_t element_size() const { return c10::elementSize(dtype_); }

    void* data_ptr() const { return data_; }
    template <typename T>
    T* data_ptr() const { return reinterpret_cast<T*>(data_); }

    bool is_cuda() const { return true; }
    bool is_contiguous() const {
        std::vector<int64_t> expected(sizes_.size(), 1);
        for (std::size_t i = sizes_.size(); i-- > 1;)
            expected[i - 1] = expected[i] * sizes_[i];
        return expected == strides_;
    }
    int64_t numel() const {
        int64_t out = 1;
        for (const int64_t s : sizes_)
            out *= s;
        return out;
    }
};

// Defined in c10 so that an unqualified dtype(torch::kByte) inside DeepGEMM
// resolves through argument-dependent lookup exactly as it does under torch.
}  // namespace torch

namespace c10 {

struct TensorOptions {
    ScalarType scalar_type = ScalarType::Float;
    int device_index = 0;

    TensorOptions device(const int index) const {
        TensorOptions out = *this;
        out.device_index = index;
        return out;
    }
};

inline TensorOptions dtype(const ScalarType type) { return TensorOptions{type, 0}; }

}  // namespace c10

namespace torch {

using TensorOptions = c10::TensorOptions;
using c10::dtype;

// Only referenced by the cuBLASLt workspace fast path, which the W-D C ABI
// never selects (DG_USE_PYTORCH_CUBLASLT_HANDLE stays unset).
inline Tensor empty(std::initializer_list<int64_t>, const TensorOptions&) { return Tensor(); }

}  // namespace torch
