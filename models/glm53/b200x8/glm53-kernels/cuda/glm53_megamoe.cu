// Mega MoE on the verify path: the shared expert's input scales.
//
// DeepGEMM's Mega MoE kernel reads the shared expert's activations from the same symmetric
// buffer rows that mega_moe_pre_dispatch fills for dispatch (`x`), but it reads their UE8M0
// scales from a separate region, paged by BLOCK_M and transposed 4x32 within every 128 rows
// for UTCCP. pre_dispatch writes only the token-major `x_sf`; this kernel copies those words
// into the shared region. It moves data only: no value is changed.
//
//   source       x_sf[token * words + word]
//   destination  shared_sf[word * sf_rows + rows_table[token]]
//
// The row table comes from the host (glm53_kernels::glm53::megamoe::shared_sf_rows), so the
// kernel and the host tests use one index function. One warp copies one token.
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr unsigned kWarpsPerBlock = 4;

__global__ __launch_bounds__(kWarpsPerBlock * 32) void shared_sf_kernel(
    const int32_t *__restrict__ x_sf, int32_t *__restrict__ shared_sf,
    const uint32_t *__restrict__ rows_table, unsigned tokens, unsigned words,
    unsigned sf_rows) {
    // Programmatic dependent launch: wait for pre_dispatch's writes, and let the Mega MoE
    // kernel start its prologue (it waits for this grid before reading the buffer).
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    const unsigned token = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
    if (token >= tokens) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = rows_table[token];
    const int32_t *source = x_sf + static_cast<size_t>(token) * words;
    for (unsigned word = lane; word < words; word += 32)
        shared_sf[static_cast<size_t>(word) * sf_rows + row] = source[word];
}

}  // namespace

extern "C" int glm53_megamoe_shared_sf(const void *x_sf, void *shared_sf, const void *rows_table,
                                       unsigned tokens, unsigned words, unsigned sf_rows,
                                       void *stream) {
    if (!x_sf || !shared_sf || !rows_table || !stream || tokens == 0 || words == 0 ||
        sf_rows < tokens)
        return cudaErrorInvalidValue;
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3((tokens + kWarpsPerBlock - 1) / kWarpsPerBlock);
    config.blockDim = dim3(kWarpsPerBlock * 32);
    config.dynamicSmemBytes = 0;
    config.stream = static_cast<cudaStream_t>(stream);
    config.attrs = &pdl;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, shared_sf_kernel, static_cast<const int32_t *>(x_sf),
                              static_cast<int32_t *>(shared_sf),
                              static_cast<const uint32_t *>(rows_table), tokens, words, sf_rows);
}
