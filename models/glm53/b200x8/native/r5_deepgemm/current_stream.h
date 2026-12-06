#pragma once

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

template <typename Call>
int r5_with_c10_stream(int rank, cudaStream_t stream, const Call& call) {
    if (!stream || rank < 0 || rank >= 8) return -1004;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != rank) return -1004;
    try {
        const auto target = c10::cuda::getStreamFromExternal(stream, rank);
        struct Restore {
            c10::cuda::CUDAStream prior;
            ~Restore() { c10::cuda::setCurrentCUDAStream(prior); }
        } restore{c10::cuda::getCurrentCUDAStream(rank)};
        c10::cuda::setCurrentCUDAStream(target);
        return call();
    } catch (...) {
        return -1004;
    }
}
