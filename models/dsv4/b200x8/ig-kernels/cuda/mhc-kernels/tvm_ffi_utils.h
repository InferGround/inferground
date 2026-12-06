/* ds shim for the vendored FlashInfer mhc TUs (K2-4, domain C).
 *
 * Upstream csrc/mhc/{mhc_pre_big_fuse.cu,mhc_post.cu} include their
 * csrc/tvm_ffi_utils.h, which drags in the whole tvm-ffi C++ runtime
 * (Tensor container, Any/function registry, error reflection) plus
 * flashinfer/layout.cuh — a closure far beyond what the two mhc TUs
 * consume. This header replaces it 1:1 for exactly the symbols they
 * reference (audited against both files):
 *
 *   TensorView {data_ptr, size, ndim, dtype, device, IsContiguous}
 *   dl_float32 / dl_bfloat16, CHECK_INPUT_AND_TYPE / CHECK_DEVICE /
 *   CHECK_DIM, TVM_FFI_ICHECK{,_EQ,_GT,_GE}, ffi::CUDADeviceGuard,
 *   get_stream, TVM_FFI_DLL_EXPORT_TYPED_FUNC
 *
 * The vendored .cu files stay verbatim: they live next to this file and
 * the "" include resolves to the shim before any search path is tried.
 *
 * Semantics deltas vs upstream (per symbol, deliberate):
 *   - TensorView is a dumb contiguous row-major view constructed by the
 *     ds glue (no strides/ctx/refcount); IsContiguous() is constant true
 *     because the ds ABI only ever hands contiguous buffers.
 *   - ICHECK failure prints + aborts (comp-kernels TLLM_THROW shim
 *     precedent). Unreachable in practice: mhc_glue.cu pre-validates
 *     every upstream constraint and refuses with 0 instead.
 *   - get_stream returns the per-thread default stream (nullptr under
 *     the build-wide --default-stream=per-thread) — the same launch
 *     convention every other ds kernel uses.
 *   - TVM_FFI_DLL_EXPORT_TYPED_FUNC registers the function with the
 *     TVM FFI runtime; the ds glue calls the C++ entries directly, so
 *     it compiles to nothing.
 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <iostream>

/* ---- DLPack subset (field/value layout per the DLPack standard) -------- */

constexpr int kDLCPU = 1;
constexpr int kDLCUDA = 2;
constexpr uint8_t kDLFloat = 0;
constexpr uint8_t kDLBfloat = 4;

struct DLDevice {
  int device_type = 0;
  int device_id = 0;
};

struct DLDataType {
  uint8_t code = 0;
  uint8_t bits = 0;
  uint16_t lanes = 0;
};

inline bool operator==(const DLDataType& a, const DLDataType& b) {
  return a.code == b.code && a.bits == b.bits && a.lanes == b.lanes;
}

constexpr DLDataType dl_float32 = DLDataType{kDLFloat, 32, 1};
constexpr DLDataType dl_bfloat16 = DLDataType{kDLBfloat, 16, 1};

/* ---- TensorView (contiguous row-major, glue-constructed) --------------- */

class TensorView {
 public:
  TensorView() = default;
  /* `const void*` + const_cast: the ds glue is the ONLY constructor
   * caller and hands device buffers it owns; the const-parameter form
   * matches its const-qualified input ABI (a `const void*` argument
   * cannot bind to a `void*` parameter). data_ptr() still returns
   * `void*` because the vendored TUs cast it to both const inputs and
   * mutable outputs. */
  TensorView(const void* data, std::initializer_list<int64_t> shape, DLDataType dtype,
             DLDevice device)
      : data_(const_cast<void*>(data)), dtype_(dtype), device_(device) {
    if (shape.size() > 8) { /* mhc tensors are <= 3-D; glue is the only caller */
      std::fprintf(stderr, "tvm_ffi_utils shim: TensorView ndim %zu > 8\n", shape.size());
      std::abort();
    }
    for (int64_t dim : shape) {
      shape_[ndim_++] = dim;
    }
  }

  void* data_ptr() const { return data_; }
  int ndim() const { return ndim_; }
  int64_t size(int i) const { return shape_[i]; }
  int64_t stride(int i) const { /* row-major contiguous */
    int64_t s = 1;
    for (int d = ndim_ - 1; d > i; --d) {
      s *= shape_[d];
    }
    return s;
  }
  bool IsContiguous() const { return true; }
  DLDataType dtype() const { return dtype_; }
  const DLDevice& device() const { return device_; }

 private:
  void* data_ = nullptr;
  int ndim_ = 0;
  int64_t shape_[8] = {};
  DLDataType dtype_{};
  DLDevice device_{};
};

/* ---- checks (print + abort; glue pre-validates -> unreachable) --------- */

namespace tvm_ffi_shim {

class ICheckFail {
 public:
  ICheckFail(const char* file, int line, const char* what) {
    std::cerr << "tvm_ffi_utils shim: ICHECK failed " << file << ":" << line << " `" << what
              << "` ";
  }
  ~ICheckFail() {
    std::cerr << std::endl;
    std::abort();
  }
  template <typename T>
  ICheckFail& operator<<(const T& value) {
    std::cerr << value;
    return *this;
  }
};

}  // namespace tvm_ffi_shim

#define TVM_FFI_ICHECK(cond) \
  if (static_cast<bool>(cond)) { \
  } else \
    ::tvm_ffi_shim::ICheckFail(__FILE__, __LINE__, #cond)

#define TVM_FFI_ICHECK_EQ(a, b) TVM_FFI_ICHECK((a) == (b))
#define TVM_FFI_ICHECK_NE(a, b) TVM_FFI_ICHECK((a) != (b))
#define TVM_FFI_ICHECK_GT(a, b) TVM_FFI_ICHECK((a) > (b))
#define TVM_FFI_ICHECK_GE(a, b) TVM_FFI_ICHECK((a) >= (b))

#define CHECK_CUDA(x) \
  TVM_FFI_ICHECK_EQ(x.device().device_type, kDLCUDA) << #x " must be a CUDA tensor"
#define CHECK_CONTIGUOUS(x) TVM_FFI_ICHECK(x.IsContiguous()) << #x " must be contiguous"
#define CHECK_INPUT_TYPE(x, st) \
  TVM_FFI_ICHECK_EQ(x.dtype(), st) << "Inconsistency of Tensor type: " #x
#define CHECK_INPUT_AND_TYPE(x, st) \
  CHECK_CUDA(x); \
  CHECK_CONTIGUOUS(x); \
  CHECK_INPUT_TYPE(x, st)
#define CHECK_DIM(d, x) TVM_FFI_ICHECK_EQ(x.ndim(), d) << #x " must be a " #d "D tensor"
#define CHECK_DEVICE(a, b) \
  TVM_FFI_ICHECK_EQ(a.device().device_type, b.device().device_type); \
  TVM_FFI_ICHECK_EQ(a.device().device_id, b.device().device_id)

/* ---- device guard / stream / registration ------------------------------- */

namespace ffi {

/* Sets the device for the scope and restores the previous one on exit
 * (upstream tvm/ffi/extra/cuda/device_guard.h). */
class CUDADeviceGuard {
 public:
  explicit CUDADeviceGuard(int device_id) : prev_(-1) {
    int current = -1;
    if (cudaGetDevice(&current) == cudaSuccess && current != device_id) {
      if (cudaSetDevice(device_id) == cudaSuccess) {
        prev_ = current;
      }
    }
  }
  ~CUDADeviceGuard() {
    if (prev_ >= 0) {
      cudaSetDevice(prev_);
    }
  }
  CUDADeviceGuard(const CUDADeviceGuard&) = delete;
  CUDADeviceGuard& operator=(const CUDADeviceGuard&) = delete;

 private:
  int prev_;
};

}  // namespace ffi

/* Per-thread default stream (build-wide --default-stream=per-thread):
 * <<<>>> launches from the calling thread are CUDA-graph capturable,
 * matching every other ds kernel launch convention. */
inline cudaStream_t get_stream(DLDevice device) {
  (void)device;
  return static_cast<cudaStream_t>(nullptr);
}

/* TVM FFI runtime registration hook — nothing to register when the ds
 * glue calls the C++ entries directly. */
#define TVM_FFI_DLL_EXPORT_TYPED_FUNC(name, func)
