/* GLM-5.3 block-scaled w8a8 grouped GEMM (the `mma` arm, EP8 grouped form).
 *
 * The entry symbols are pinned and the SASS leg greps them, so both keep `extern "C"`:
 *
 *   host   extern "C" int mimo26f_w8a8_grouped_gemm(...)                 -> returns 1 = launched, 0 = refused
 *   device extern "C" __global__ void mimo26f_w8a8_grouped_gemm_kernel(...)
 *
 * Math (I-5/I-7):
 *
 *   out[r, o] = sum_kb ( sum_{c in block kb} e4m3(a[r, c]) * e4m3(b[o, c]) ) * (s_a[r, kb] * s_w[o>>7, kb])
 *
 * `b` is the checkpoint weight in its resident layout: row-major [out_dim, in_dim], e4m3.
 * The PTX instruction is `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, so the
 * weight is the `col` (K x N col-major) operand and no transpose is needed. K = 32 per
 * instruction, hence exactly four instructions per 128-K block; their f32 accumulator
 * (`part`) is scaled once at the block end and folded into `acc`. That is the only
 * dequantisation in the kernel: there is no per-element e4m3 decode and no f32 activation
 * anywhere on the main path (G-P6-1.5 (1) and (4)).
 *
 * Scale grid: `w_scale` is (ceil(out_dim/128), ceil(in_dim/128)) row-major; `a_scale` is
 * (rows, in_dim/128) row-major, one f32 per 1x128 activation group, `use_ue8m0=false`.
 * The weight scale slot of output `o` is `o >> 7`; an 8-wide output tile never straddles a
 * 128 boundary (128 is a multiple of 8), so one slot serves all four accumulators of a
 * thread. `kv_a`'s N = 576 keeps its last slot (4) for the 64-row tail: the tail is *not*
 * renumbered and *not* padded with a scale slot of its own (I-7); the B tile is
 * zero-padded in shared memory and the store masks both the row and the column.
 *
 * Layout / mapping (design of this translation unit, not part of the pinned entry contract):
 *   * one warp computes a 16 (rows) x 8 (outputs) tile; four warps share a 16-row A tile
 *     and 32 output rows of B, so the block is 128 threads;
 *   * per 128-K block the block stages A as [16][128] and B as [32][128] e4m3 bytes in
 *     shared memory (rows beyond `rows` and outputs beyond `out_dim` are zeros), then each
 *     warp issues four `mma.sync` from register fragments it loads from that staging;
 *   * a thread's 4-byte fragment loads are exactly the PTX fragment layout: A register q
 *     covers (row group, columns 4*t..4*t+3), (row group+8, same), then the same pair at
 *     +16 columns; B register pair covers (output group, columns 4*t..4*t+3) and +16.
 *     The output fragment is (row group, columns 2*t, 2*t+1) and (row group+8, same).
 *   * the fold uses explicit `__fadd_rn`/`__fmul_rn`, so `--use_fast_math` (build.rs)
 *     cannot contract it: `acc += part * (s_a * s_w)` is one multiply pair and one add.
 *
 * Correctness first: the tile is small on purpose (a 16-row tile is all `m16n8k32` can
 * consume) and no attempt is made at occupancy tuning. This unit makes no performance
 * claim; `G-P6-1.4` measures on a lease.
 *
 * `M` rows below 16 (decode, M = 1) are supported by the row mask: A is zero-padded and
 * only `rows` rows are stored. `N % 128 != 0` (kv_a, N = 576) is the normal path, not a
 * special case: B is zero-padded per tile and the store masks the column.
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr uint32_t kTileM = 16;    /* mma.sync m16 */
constexpr uint32_t kTileN = 8;     /* mma.sync n8 */
constexpr uint32_t kWarps = 4;     /* block = 128 threads, four 8-wide output tiles */
constexpr uint32_t kBlockN = kTileN * kWarps; /* 32 outputs staged per block */
constexpr uint32_t kBlockK = 128;  /* one scale block */
constexpr uint32_t kMmaK = 32;     /* mma.sync k32 => four per scale block */
constexpr uint32_t kMmasPerBlock = kBlockK / kMmaK;

/* One 4-byte pad per staged row keeps every 4-byte fragment load aligned and moves the
 * row stride off a 32-word multiple (fewer shared-memory bank repeats). */
constexpr uint32_t kAStride = kBlockK + 4;
constexpr uint32_t kBStride = kBlockK + 4;

/* D = A*B + D for one 16x8x32 e4m3 product, accumulating in f32. */
__device__ __forceinline__ void mimo26f_mma_m16n8k32_e4m3(float (&d)[4], const uint32_t (&a)[4],
                                                        const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/* Four consecutive e4m3 bytes starting at (row, col). `col` is a multiple of 4 and the
 * staging base is 16-byte aligned, so this is one aligned 32-bit shared-memory load. */
__device__ __forceinline__ uint32_t mimo26f_frag_u32(const uint8_t* base, uint32_t row, uint32_t col,
                                                   uint32_t stride) {
    return *reinterpret_cast<const uint32_t*>(base + row * stride + col);
}

}  // namespace

struct Mimo26fW8a8Group {
    const uint8_t* weight;
    const float* scale;
    uint32_t rows;
    uint32_t in_row_off;
    uint32_t out_row_off;
};
constexpr uint32_t kMaxGroups = 8u;
struct Mimo26fW8a8GroupArray {
    uint32_t n;
    Mimo26fW8a8Group g[kMaxGroups];
};

extern "C" __global__ void mimo26f_w8a8_grouped_gemm_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ a_scale,
    const Mimo26fW8a8GroupArray groups, float* __restrict__ out, uint32_t in_dim,
    uint32_t out_dim, uint32_t a_scale_cols, uint32_t b_scale_cols) {
    const Mimo26fW8a8Group g = groups.g[blockIdx.z];
    const uint8_t* __restrict__ b = g.weight;
    const float* __restrict__ b_scale = g.scale;
    const uint32_t rows = g.rows;
    const uint8_t* __restrict__ a_g = a + (size_t)g.in_row_off * in_dim;
    const float* __restrict__ a_scale_g = a_scale + (size_t)g.in_row_off * a_scale_cols;
    float* __restrict__ out_g = out + (size_t)g.out_row_off * out_dim;
    __shared__ __align__(16) uint8_t smem_a[kTileM * kAStride];
    __shared__ __align__(16) uint8_t smem_b[kBlockN * kBStride];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t group = lane >> 2;  /* 0..7: fragment row / B output group */
    const uint32_t quad = lane & 3u;   /* 0..3: fragment column group */

    const uint32_t row0 = blockIdx.y * kTileM;
    const uint32_t block_col0 = blockIdx.x * kBlockN;
    const uint32_t col0 = block_col0 + warp * kTileN; /* this warp's first output */
    const uint32_t blocks = in_dim / kBlockK;
    /* The warp's tiles and rows are masked, but the shared staging is block-wide, so the
     * whole block walks the same loop and meets at the same barriers. */
    const bool active = col0 < out_dim;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kb = 0; kb < blocks; ++kb) {
        const uint32_t k0 = kb * kBlockK;

        /* Stage the 128-K block of A: [16][128], zero below `rows`. */
        for (uint32_t i = threadIdx.x; i < kTileM * kBlockK; i += blockDim.x) {
            const uint32_t r = i >> 7;
            const uint32_t c = i & (kBlockK - 1u);
            uint8_t v = 0u;
            if (row0 + r < rows) {
                v = a_g[(size_t)(row0 + r) * in_dim + k0 + c];
            }
            smem_a[r * kAStride + c] = v;
        }
        /* Stage the 128-K block of B: [32][128] weight rows, zero past `out_dim`.
         * The zeros are the N-tail pad: a padded output row contributes nothing, and the
         * tail keeps the scale slot of `o >> 7` rather than a slot of its own (I-7). */
        for (uint32_t i = threadIdx.x; i < kBlockN * kBlockK; i += blockDim.x) {
            const uint32_t r = i >> 7;
            const uint32_t c = i & (kBlockK - 1u);
            uint8_t v = 0u;
            if (block_col0 + r < out_dim) {
                v = b[(size_t)(block_col0 + r) * in_dim + k0 + c];
            }
            smem_b[r * kBStride + c] = v;
        }
        __syncthreads();

        if (active) {
            /* `part` holds this 128-K block only; the block's scales are applied once,
             * after all four mma.sync, and then folded into `acc`. */
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t kk = 0; kk < kMmasPerBlock; ++kk) {
                const uint32_t ko = kk * kMmaK;
                uint32_t frag_a[4];
                frag_a[0] = mimo26f_frag_u32(smem_a, group, ko + quad * 4u, kAStride);
                frag_a[1] = mimo26f_frag_u32(smem_a, group + 8u, ko + quad * 4u, kAStride);
                frag_a[2] = mimo26f_frag_u32(smem_a, group, ko + 16u + quad * 4u, kAStride);
                frag_a[3] = mimo26f_frag_u32(smem_a, group + 8u, ko + 16u + quad * 4u, kAStride);
                uint32_t frag_b[2];
                frag_b[0] =
                    mimo26f_frag_u32(smem_b, warp * kTileN + group, ko + quad * 4u, kBStride);
                frag_b[1] =
                    mimo26f_frag_u32(smem_b, warp * kTileN + group, ko + 16u + quad * 4u, kBStride);
                mimo26f_mma_m16n8k32_e4m3(part, frag_a, frag_b);
            }

            /* The four accumulators are (row group, 2*quad), (row group, 2*quad+1),
             * (row group+8, 2*quad), (row group+8, 2*quad+1). The 8-wide tile never
             * straddles a 128-output scale slot. Rows and columns past the tensor are
             * clamped only for the scale read (their values are never stored). */
            const uint32_t r0 = row0 + group;
            const uint32_t r1 = row0 + group + 8u;
            const uint32_t n_safe = col0 < out_dim ? col0 : out_dim - 1u;
            const uint32_t nb = n_safe >> 7;
            const float s_a0 = a_scale_g[(size_t)(r0 < rows ? r0 : rows - 1u) * a_scale_cols + kb];
            const float s_a1 = a_scale_g[(size_t)(r1 < rows ? r1 : rows - 1u) * a_scale_cols + kb];
            const float s_w = b_scale[(size_t)nb * b_scale_cols + kb];
            acc[0] = __fadd_rn(acc[0], __fmul_rn(part[0], __fmul_rn(s_a0, s_w)));
            acc[1] = __fadd_rn(acc[1], __fmul_rn(part[1], __fmul_rn(s_a0, s_w)));
            acc[2] = __fadd_rn(acc[2], __fmul_rn(part[2], __fmul_rn(s_a1, s_w)));
            acc[3] = __fadd_rn(acc[3], __fmul_rn(part[3], __fmul_rn(s_a1, s_w)));
        }
        __syncthreads();
    }

    if (!active) {
        return;
    }
    const uint32_t c0 = col0 + quad * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t r0 = row0 + group;
    const uint32_t r1 = row0 + group + 8u;
    if (r0 < rows && c0 < out_dim) {
        out_g[(size_t)r0 * out_dim + c0] = acc[0];
    }
    if (r0 < rows && c1 < out_dim) {
        out_g[(size_t)r0 * out_dim + c1] = acc[1];
    }
    if (r1 < rows && c0 < out_dim) {
        out_g[(size_t)r1 * out_dim + c0] = acc[2];
    }
    if (r1 < rows && c1 < out_dim) {
        out_g[(size_t)r1 * out_dim + c1] = acc[3];
    }
}

extern "C" int mimo26f_w8a8_grouped_gemm(cudaStream_t stream, const uint8_t* a,
                                       const float* a_scale, const Mimo26fW8a8Group* groups,
                                       uint32_t n_groups, float* out, uint32_t in_dim,
                                       uint32_t out_dim, uint32_t a_scale_cols,
                                       uint32_t b_scale_cols) {
    if (a == nullptr || a_scale == nullptr || groups == nullptr || out == nullptr ||
        n_groups == 0u || n_groups > kMaxGroups || in_dim == 0u || out_dim == 0u) {
        return 0;
    }
    if (in_dim % kBlockK != 0u || a_scale_cols != in_dim / kBlockK ||
        b_scale_cols != in_dim / kBlockK) {
        return 0;
    }
    Mimo26fW8a8GroupArray arr{};
    arr.n = n_groups;
    uint32_t max_rows = 0u;
    for (uint32_t i = 0; i < n_groups; ++i) {
        if (groups[i].weight == nullptr || groups[i].scale == nullptr || groups[i].rows == 0u) {
            return 0;
        }
        arr.g[i] = groups[i];
        if (groups[i].rows > max_rows) max_rows = groups[i].rows;
    }
    const uint32_t grid_x = (out_dim + kBlockN - 1u) / kBlockN;
    const uint32_t grid_y = (max_rows + kTileM - 1u) / kTileM;
    const dim3 grid(grid_x, grid_y, n_groups);
    mimo26f_w8a8_grouped_gemm_kernel<<<grid, kWarps * 32u, 0, stream>>>(
        a, a_scale, arr, out, in_dim, out_dim, a_scale_cols, b_scale_cols);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
