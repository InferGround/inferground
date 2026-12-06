/* DeepSeek-V4-Pro W4A8/W4A4 cold weight layout conversion. */
#ifndef DS_NATIVE_MEGAMOE_WEIGHT_LAYOUT_H
#define DS_NATIVE_MEGAMOE_WEIGHT_LAYOUT_H

#include <stdint.h>

#ifdef __CUDACC__
#define DS_MM_WEIGHT_INLINE __host__ __device__ constexpr
#else
#define DS_MM_WEIGHT_INLINE constexpr
#endif

namespace ig_mm_weight {
constexpr int w4a8 = 0, w4a4 = 1;
constexpr int hidden = 7168, intermediate = 3072, local_experts = 48;
constexpr int gate_rows = 2 * intermediate, down_rows = hidden;
constexpr int gate_cols_fp4 = hidden / 2, down_cols_fp4 = intermediate / 2;
constexpr int gate_pack = hidden / 128, down_pack = intermediate / 128;
constexpr int shared_gate_source_pack = gate_pack / 4, shared_down_source_pack = down_pack / 4;
constexpr uint64_t gate_w_bytes = uint64_t{gate_rows} * gate_cols_fp4;
constexpr uint64_t down_w_bytes = uint64_t{down_rows} * down_cols_fp4;
constexpr uint64_t gate_sf_bytes = uint64_t{gate_rows} * gate_pack * sizeof(uint32_t);
constexpr uint64_t down_sf_bytes = uint64_t{down_rows} * down_pack * sizeof(uint32_t);
constexpr uint64_t scratch_bytes = gate_w_bytes + gate_sf_bytes + down_sf_bytes;
constexpr uint64_t shared_gate_w_bytes = uint64_t{intermediate} * hidden;
constexpr uint64_t shared_gate_sf_bytes = uint64_t{intermediate} * shared_gate_source_pack * sizeof(uint32_t);
constexpr uint64_t shared_down_sf_bytes = uint64_t{down_rows} * shared_down_source_pack * sizeof(uint32_t);

DS_MM_WEIGHT_INLINE int gate_up_source(int row, int half, int mode) {
    if (mode == w4a8) {
        const int lane = row % 16;
        return row / 16 * 8 + lane % 8 + (lane / 8) * half;
    }
    const int lane = row % 32;
    const int quarter = lane / 8;
    return row / 32 * 16 + 2 * (lane % 8) + quarter / 2 + (quarter % 2) * half;
}

DS_MM_WEIGHT_INLINE int utccp_source(int row) {
    const int lane = row % 128;
    return row - lane + (lane % 4) * 32 + lane / 4;
}

DS_MM_WEIGHT_INLINE bool has_nan_scale_code(uint32_t word) {
    return (word & 0xffu) == 0xffu || ((word >> 8) & 0xffu) == 0xffu ||
           ((word >> 16) & 0xffu) == 0xffu || (word >> 24) == 0xffu;
}

DS_MM_WEIGHT_INLINE uint32_t repeat_scale_code(uint32_t word, int byte_index) {
    return ((word >> (8 * byte_index)) & 0xffu) * 0x01010101u;
}

static_assert(scratch_bytes == 24084480);
static_assert((gate_w_bytes + gate_sf_bytes + down_w_bytes + down_sf_bytes)
              * local_experts == 1684537344);
}  // namespace ig_mm_weight

#undef DS_MM_WEIGHT_INLINE
#endif
