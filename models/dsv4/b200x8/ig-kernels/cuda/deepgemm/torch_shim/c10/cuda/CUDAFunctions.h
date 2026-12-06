// S1 W-D: minimal torch shim -- c10 cuda stream/device helpers.
//
// DeepGEMM only asks for the current device and the current stream. The W-D
// C ABI always hands the launcher an explicit stream, so this default is a
// per-thread default stream (matching the ds kernels --default-stream flag).
// English-only code (gate: scripts/check-code-english.sh).
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace c10::cuda {

class CUDAStream {
    int device_ = 0;
    cudaStream_t stream_ = nullptr;

public:
    CUDAStream() = default;
    CUDAStream(int device, cudaStream_t stream) : device_(device), stream_(stream) {}
    int device() const { return device_; }
    cudaStream_t stream() const { return stream_; }

    bool operator==(const CUDAStream& other) const { return device_ == other.device_ and stream_ == other.stream_; }
    bool operator!=(const CUDAStream& other) const { return not(*this == other); }
};

inline int current_device() {
    int device = 0;
    cudaGetDevice(&device);
    return device;
}

}  // namespace c10::cuda

namespace std {
template <>
struct hash<c10::cuda::CUDAStream> {
    std::size_t operator()(const c10::cuda::CUDAStream& s) const { return std::hash<int>()(s.device()); }
};
}  // namespace std
