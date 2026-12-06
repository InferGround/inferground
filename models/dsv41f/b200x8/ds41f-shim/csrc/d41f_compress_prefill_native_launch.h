#pragma once
#include <stdint.h>

/* Private validated launch data; no public descriptor or cache-layout change. */
struct d41f_native_compress_prefill_args {
    const int32_t *mapping;
    const int32_t *cu_c;
    const int32_t *cu_k;
    const int32_t *cu_q;
    uint16_t *out;
    const float *latent;
    const float *score;
    const int32_t *state_idx;
    float *state;
    int64_t latent_stride;
    int64_t score_stride;
    int64_t state_stride;
    int32_t cache_size;
    int32_t total_c;
    int32_t num_seqs;
    int32_t total_q;
    uint32_t pool_threads;
    uint32_t pool_smem;
    uint32_t state_threads;
    uint32_t state_smem;
    uint32_t state_grid_y;
    void *stream;
};

#ifdef __cplusplus
extern "C" {
#endif
/* Returns cudaError_t as an integer; descriptor validation belongs to the caller. */
int32_t d41f_native_compress_prefill_launch(const struct d41f_native_compress_prefill_args *args);
#ifdef __cplusplus
}
#endif
