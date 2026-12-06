/* S1 W-E (D-S1-WE-FP8-ACT): device activation quantisation for the DeepGEMM
 * FP8/FP4 1D1D masked path.
 *
 * Two entry points:
 *
 *   ig_fp8_quant_masked  -- optional gather + E4M3 + packed UE8M0 block scale.
 *     One 128x128 tile per (group, row tile, k tile); block scale uses the
 *     smallest power-of-two E8M0 exponent with scale >= amax/448, matching
 *     ig-engine's `quantize_fp8_act_block128` / `pack_ue8m0_mn_major` byte
 *     for byte (MN-major packed words, word p*tma_m + row holds the four
 *     K-run exponents 4p..4p+3).
 *   ig_fp8_scatter_rows  -- scatter the grouped D[G,m,N] valid rows back to
 *     the original recv-row order through the W-C ids_dst/bounds CSR.
 *
 * per_row (the A-double-prime granularity, IG_FP8_ACT_PER_ROW=1 in the engine)
 * replaces the 128x128 (row, K) tile exponent with one exponent per row while
 * keeping the K edge at 128. It changes only the reduction grouping inside
 * both quantisers; the A bytes, the packed SF words and the m_indices layout
 * are unchanged, so no buffer size and no launcher shape changes.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace {

constexpr float kE4m3Max = 448.0f;
constexpr int kBlock = 128;

__device__ __forceinline__ float fp8_load(const void *x, int dtype, size_t idx) {
    if (dtype == 0) return __bfloat162float(((const __nv_bfloat16 *)x)[idx]);
    return ((const float *)x)[idx];
}

/* Exact ceil(log2(target)) for target > 0; mirrors the host while-loop
 * correction in quantize_fp8_act_block128. */
__device__ __forceinline__ int fp8_ceil_log2(float target) {
    const uint32_t bits = __float_as_uint(target);
    const int exp = (int)((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0) {
        const int p = 31 - __clz(mant);
        return (mant == (1u << p)) ? (p - 149) : (p - 148);
    }
    return (mant == 0u) ? (exp - 127) : (exp - 126);
}

__device__ __forceinline__ float fp8_e8m0_to_f32(int byte) {
    if (byte == 0) return __uint_as_float(0x00400000u); /* 2^-127 subnormal */
    return __uint_as_float((uint32_t)byte << 23);
}

__device__ __forceinline__ uint8_t fp8_e4m3(float v) {
    return (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

/* Smallest power-of-two E8M0 byte with scale >= amax/448 (127 = scale 1.0).
 * The tile reduction and the per-row reduction (IG_FP8_ACT_PER_ROW=1) share
 * this one scale rule, so the two granularities can never drift apart. */
__device__ __forceinline__ int fp8_scale_byte(float amax) {
    if (!(amax > 0.0f)) return 127;
    const float target = __fdiv_rn(amax, kE4m3Max);
    int e = fp8_ceil_log2(target) + 127;
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return e;
}

/* One block per (row tile, k tile, group); blockDim.x = 256. */
__global__ void fp8_quant_masked_kernel(
        const void *__restrict__ x, int x_dtype, int cols,
        const int *__restrict__ ids_dst, const int *__restrict__ bounds,
        int m, int tma_m, int packed_sf_k,
        uint8_t *__restrict__ a, uint32_t *__restrict__ sfa, int per_row) {
    const int g = blockIdx.z;
    const int tr = blockIdx.x;
    const int tc = blockIdx.y;
    const int r0 = tr * kBlock;
    const int r1 = min(r0 + kBlock, m);
    const int c0 = tc * kBlock;
    const int c1 = min(c0 + kBlock, cols);
    const int n_rows = r1 - r0;
    const int n_cols = c1 - c0;
    const int cnt = bounds[g + 1] - bounds[g];
    const int row_base = bounds[g];

    /* A-double-prime (IG_FP8_ACT_PER_ROW=1): one E8M0 exponent per ROW
     * instead of one per 128x128 (row, K) tile. The reduction axis is the same
     * k tile, so the packed MN-major SF layout is unchanged: each row's byte
     * still lands at word p*tma_m + row, byte (tc & 3), and the four k tiles
     * of a word OR-combine exactly as in the tile path. Zero extra SF memory. */
    if (per_row) {
        __shared__ float redr[256];
        __shared__ uint8_t sbyter[kBlock];
        const int tpr = (int)blockDim.x / kBlock;
        const int li = (int)threadIdx.x / tpr;
        const int lane = (int)threadIdx.x - li * tpr;
        float am = 0.0f;
        if (li < n_rows) {
            for (int cc = lane; cc < n_cols; cc += tpr) {
                const int i = r0 + li;
                float v = 0.0f;
                if (i < cnt) {
                    const int sr = ids_dst ? ids_dst[row_base + i] : g * m + i;
                    v = fp8_load(x, x_dtype, (size_t)sr * cols + c0 + cc);
                }
                am = fmaxf(am, fabsf(v));
            }
        }
        /* Lane-major partial store: thread tid owns row li = tid / tpr and the
         * column residue lane = tid % tpr, so its partial amax belongs to
         * (row li, lane). Writing it at redr[lane * kBlock + li] makes the
         * strided reduction below (j = wl, wl + kBlock, ...) read exactly the
         * tpr partials of row wl and nothing else. The previous row-major store
         * (redr[threadIdx.x], i.e. redr[li * tpr + lane]) made the reducer for
         * row wl read rows wl / 2 and wl / 2 + 64 of one column parity, so a
         * row's scale came from other rows (scale too small -> E4M3 saturation).
         *
         * Invariant: blockDim.x == tpr * kBlock <= 256 (both launchers use 256
         * with kBlock = 128, i.e. tpr = 2). Under it the store index and the
         * reduction stride are the same axis, so sbyter[r] is the amax of row r
         * alone -- the scale the host reference quantize_fp8_act_gran(..., 1,
         * kBlock) computes, and the row-wise refinement of the 128x128 tile
         * scale (max over the tile's rows). */
        redr[lane * kBlock + li] = am;
        __syncthreads();
        if ((int)threadIdx.x < kBlock) {
            float m2 = 0.0f;
            for (int j = (int)threadIdx.x; j < (int)blockDim.x; j += kBlock)
                m2 = fmaxf(m2, redr[j]);
            sbyter[threadIdx.x] = (uint8_t)fp8_scale_byte(m2);
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_rows * kBlock; idx += blockDim.x) {
            const int wl = idx / kBlock;
            const int cc = idx - wl * kBlock;
            if (cc >= n_cols) continue;
            const int i = r0 + wl;
            uint8_t q = 0;
            if (i < cnt) {
                const int sr = ids_dst ? ids_dst[row_base + i] : g * m + i;
                q = fp8_e4m3(__fdiv_rn(
                        fp8_load(x, x_dtype, (size_t)sr * cols + c0 + cc),
                        fp8_e8m0_to_f32(sbyter[wl])));
            }
            a[((size_t)g * m + i) * cols + c0 + cc] = q;
        }
        if ((int)threadIdx.x == 0) {
            const int p = tc >> 2;
            const int sh = (tc & 3) * 8;
            for (int i = r0; i < r1; ++i)
                atomicOr(&sfa[(size_t)g * tma_m * packed_sf_k + (size_t)p * tma_m + i],
                         (uint32_t)sbyter[i - r0] << sh);
        }
        return;
    }

    float amax = 0.0f;
    for (int idx = threadIdx.x; idx < n_rows * kBlock; idx += blockDim.x) {
        const int li = idx / kBlock;
        const int cc = idx - li * kBlock;
        if (cc >= n_cols) continue;
        const int i = r0 + li;
        float v = 0.0f;
        if (i < cnt) {
            const int sr = ids_dst ? ids_dst[row_base + i] : g * m + i;
            v = fp8_load(x, x_dtype, (size_t)sr * cols + c0 + cc);
        }
        amax = fmaxf(amax, fabsf(v));
    }

    __shared__ float red[256];
    red[threadIdx.x] = amax;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off)
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + off]);
        __syncthreads();
    }

    int byte = 127;
    if (red[0] > 0.0f) {
        const float target = __fdiv_rn(red[0], kE4m3Max);
        int e = fp8_ceil_log2(target) + 127;
        if (e < 0) e = 0;
        if (e > 254) e = 254;
        byte = e;
    }
    const float scale = fp8_e8m0_to_f32(byte);

    for (int idx = threadIdx.x; idx < n_rows * kBlock; idx += blockDim.x) {
        const int li = idx / kBlock;
        const int cc = idx - li * kBlock;
        if (cc >= n_cols) continue;
        const int i = r0 + li;
        uint8_t q = 0;
        if (i < cnt) {
            const int sr = ids_dst ? ids_dst[row_base + i] : g * m + i;
            const float v = fp8_load(x, x_dtype, (size_t)sr * cols + c0 + cc);
            q = fp8_e4m3(__fdiv_rn(v, scale));
        }
        a[((size_t)g * m + i) * cols + c0 + cc] = q;
    }

    /* Packed SF: group base + p*tma_m + row, byte (tc & 3). The four k tiles
     * of one word collide, so OR atomically into the pre-zeroed buffer. */
    if (threadIdx.x == 0) {
        const int p = tc >> 2;
        const int sh = (tc & 3) * 8;
        for (int i = r0; i < r1; ++i)
            atomicOr(&sfa[(size_t)g * tma_m * packed_sf_k + (size_t)p * tma_m + i],
                     (uint32_t)byte << sh);
    }
}

/* Stage-2 W2 (IG_EXPERT_FUSE_PASS=1): real-row multi-chain masked quantiser.
 *
 * The DG masked entry lays a chain's A out as [G, T, K], but only the rows
 * i < masked_m[g] are ever read (the masked contract: padded rows may hold
 * anything, see the DG C ABI selftest). fp8_quant_masked_kernel writes all T
 * rows of every group, so a decode receive of `rows` real rows per expert costs
 * G * T rows of elementwise work. This kernel keeps the same gather, the same
 * 128x128 (row, K) tile scale, the same E4M3 rule and the same packed UE8M0
 * word layout, and bounds each (group, row tile) block by the chain's real
 * count: no padded row is read and no padded A byte is written.
 *
 * The chain axis exists so ONE launch can quantise every masked chain of a
 * layer: blockIdx.z = chain * num_groups + group, each chain with its own
 * gather table (bounds/ids) and its own [G, T, K] slice of the shared A/SF
 * buffers. The strides are pure host views, so every chain's bytes are
 * identical to what a single-chain launch of the same table would produce.
 */
__global__ void fp8_quant_masked_real_kernel(
        const void *__restrict__ x, int x_dtype, int cols,
        const int *__restrict__ bounds, int bounds_chain_ints,
        const int *__restrict__ ids_dst, int ids_chain_ints,
        int num_groups, int m, int tma_m, int packed_sf_k,
        uint8_t *__restrict__ a, size_t a_chain_bytes,
        uint32_t *__restrict__ sfa, size_t sfa_chain_words) {
    const int chain = blockIdx.z / num_groups;
    const int g = blockIdx.z - chain * num_groups;
    const int tr = blockIdx.x;
    const int tc = blockIdx.y;
    const int *cbnd = bounds + (size_t)chain * bounds_chain_ints;
    const int *cids = ids_dst ? ids_dst + (size_t)chain * ids_chain_ints : nullptr;
    const int cnt = cbnd[g + 1] - cbnd[g];
    const int row_base = cbnd[g];
    const int r0 = tr * kBlock;
    const int c0 = tc * kBlock;
    const int c1 = min(c0 + kBlock, cols);
    const int n_cols = c1 - c0;
    const int tend = min(r0 + kBlock, m);
    uint8_t *adst = a + (size_t)chain * a_chain_bytes;
    uint32_t *sdst = sfa + (size_t)chain * sfa_chain_words;

    /* A row tile past the chain's count holds no real row; its exponent is the
     * legacy kernel's amax <= 0 answer (127 = scale 1.0). */
    int byte = 127;
    if (r0 < cnt) {
        const int n_rows = min(cnt, r0 + kBlock) - r0;
        float amax = 0.0f;
        for (int idx = threadIdx.x; idx < n_rows * kBlock; idx += blockDim.x) {
            const int li = idx / kBlock;
            const int cc = idx - li * kBlock;
            if (cc >= n_cols) continue;
            const int sr = cids ? cids[row_base + r0 + li] : g * m + r0 + li;
            const float v = fp8_load(x, x_dtype, (size_t)sr * cols + c0 + cc);
            amax = fmaxf(amax, fabsf(v));
        }
        __shared__ float red[256];
        red[threadIdx.x] = amax;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if ((int)threadIdx.x < off)
                red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + off]);
            __syncthreads();
        }
        if (red[0] > 0.0f) {
            const float target = __fdiv_rn(red[0], kE4m3Max);
            int e = fp8_ceil_log2(target) + 127;
            if (e < 0) e = 0;
            if (e > 254) e = 254;
            byte = e;
        }
        const float scale = fp8_e8m0_to_f32(byte);
        for (int idx = threadIdx.x; idx < n_rows * kBlock; idx += blockDim.x) {
            const int li = idx / kBlock;
            const int cc = idx - li * kBlock;
            if (cc >= n_cols) continue;
            const int sr = cids ? cids[row_base + r0 + li] : g * m + r0 + li;
            const float v = fp8_load(x, x_dtype, (size_t)sr * cols + c0 + cc);
            adst[((size_t)g * m + r0 + li) * cols + c0 + cc] = fp8_e4m3(__fdiv_rn(v, scale));
        }
    }

    /* Packed SF: group base + p*tma_m + row, byte (tc & 3), OR-ed because the
     * four k tiles of one word are written by four blocks. The exponent still
     * goes into every row of the tile, padded rows included, exactly like the
     * padded kernel: those rows are never read, but keeping them identical is
     * what makes an A/B buffer comparison meaningful. */
    if (threadIdx.x == 0) {
        const int p = tc >> 2;
        const int sh = (tc & 3) * 8;
        for (int i = r0; i < tend; ++i)
            atomicOr(&sdst[(size_t)g * tma_m * packed_sf_k + (size_t)p * tma_m + i],
                     (uint32_t)byte << sh);
    }
}

__global__ void fp8_scatter_rows_kernel(
        float *__restrict__ out, const float *__restrict__ src,
        const int *__restrict__ ids_dst, const int *__restrict__ bounds,
        const float *__restrict__ scale, int m, int dim) {
    const int g = blockIdx.y;
    const int i = blockIdx.x;
    if (i >= bounds[g + 1] - bounds[g]) return;
    const int dst = ids_dst[bounds[g] + i];
    const float w = scale ? scale[dst] : 1.0f;
    const float *s = src + ((size_t)g * m + i) * dim;
    float *d = out + (size_t)dst * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) d[j] = s[j] * w;
}

/* Contiguous variant: the group's rows live at abounds[g] (the aligned base,
 * a multiple of the launcher BLOCK_M), not at g*m. The packed SF word for
 * global row r is p*m_total + r, matching DeepGEMM's compact [m_total,
 * packed_k] int32 layout (row stride 1, word stride m_total). Rows past the
 * group's valid count are padding: A is written as E4M3 0 and m_indices -1. */
__global__ void fp8_quant_contiguous_kernel(
        const void *__restrict__ x, int x_dtype, int cols,
        const int *__restrict__ ids_dst, const int *__restrict__ bounds,
        const int *__restrict__ abounds,
        int m_total, int packed_sf_k,
        uint8_t *__restrict__ a, uint32_t *__restrict__ sfa,
        int *__restrict__ m_indices, int per_row) {
    const int g = blockIdx.z;
    const int tr = blockIdx.x;
    const int tc = blockIdx.y;
    const int a0 = abounds[g];
    const int aligned = abounds[g + 1] - a0;
    const int r0 = tr * kBlock;
    if (r0 >= aligned) return;
    const int r1 = min(r0 + kBlock, aligned);
    const int cnt = bounds[g + 1] - bounds[g];
    const int row_base = bounds[g];
    const int c0 = tc * kBlock;
    const int c1 = min(c0 + kBlock, cols);
    const int n_rows = r1 - r0;
    const int n_cols = c1 - c0;

    /* A-double-prime (IG_FP8_ACT_PER_ROW=1): per-row E8M0 exponent, same
     * packed SF word layout (word p*m_total + (a0 + row), byte (tc & 3)). */
    if (per_row) {
        __shared__ float redr[256];
        __shared__ uint8_t sbyter[kBlock];
        const int tpr = (int)blockDim.x / kBlock;
        const int li = (int)threadIdx.x / tpr;
        const int lane = (int)threadIdx.x - li * tpr;
        float am = 0.0f;
        if (li < n_rows) {
            for (int cc = lane; cc < n_cols; cc += tpr) {
                const int i = r0 + li;
                float v = 0.0f;
                if (i < cnt)
                    v = fp8_load(x, x_dtype,
                                 (size_t)ids_dst[row_base + i] * cols + c0 + cc);
                am = fmaxf(am, fabsf(v));
            }
        }
        /* Lane-major partial store, same invariant as fp8_quant_masked_kernel:
         * blockDim.x == tpr * kBlock <= 256, so the strided reduction for row wl
         * reads row wl's own tpr partials and nothing else (the device per-row
         * reduction defect this replaces read other rows' partials). */
        redr[lane * kBlock + li] = am;
        __syncthreads();
        if ((int)threadIdx.x < kBlock) {
            float m2 = 0.0f;
            for (int j = (int)threadIdx.x; j < (int)blockDim.x; j += kBlock)
                m2 = fmaxf(m2, redr[j]);
            sbyter[threadIdx.x] = (uint8_t)fp8_scale_byte(m2);
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_rows * kBlock; idx += blockDim.x) {
            const int wl = idx / kBlock;
            const int cc = idx - wl * kBlock;
            if (cc >= n_cols) continue;
            const int i = r0 + wl;
            uint8_t q = 0;
            if (i < cnt) {
                const float v = fp8_load(x, x_dtype,
                                         (size_t)ids_dst[row_base + i] * cols + c0 + cc);
                q = fp8_e4m3(__fdiv_rn(v, fp8_e8m0_to_f32(sbyter[wl])));
            }
            a[((size_t)(a0 + i)) * cols + c0 + cc] = q;
        }
        if (tc == 0) {
            for (int i = r0 + (int)threadIdx.x; i < r1; i += blockDim.x)
                m_indices[a0 + i] = (i < cnt) ? g : -1;
        }
        if ((int)threadIdx.x == 0) {
            const int p = tc >> 2;
            const int sh = (tc & 3) * 8;
            for (int i = r0; i < r1; ++i)
                atomicOr(&sfa[(size_t)p * m_total + (a0 + i)],
                         (uint32_t)sbyter[i - r0] << sh);
        }
        return;
    }

    float amax = 0.0f;
    for (int idx = threadIdx.x; idx < n_rows * kBlock; idx += blockDim.x) {
        const int li = idx / kBlock;
        const int cc = idx - li * kBlock;
        if (cc >= n_cols) continue;
        const int i = r0 + li;
        float v = 0.0f;
        if (i < cnt)
            v = fp8_load(x, x_dtype, (size_t)ids_dst[row_base + i] * cols + c0 + cc);
        amax = fmaxf(amax, fabsf(v));
    }

    __shared__ float red[256];
    red[threadIdx.x] = amax;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off)
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + off]);
        __syncthreads();
    }

    int byte = 127;
    if (red[0] > 0.0f) {
        const float target = __fdiv_rn(red[0], kE4m3Max);
        int e = fp8_ceil_log2(target) + 127;
        if (e < 0) e = 0;
        if (e > 254) e = 254;
        byte = e;
    }
    const float scale = fp8_e8m0_to_f32(byte);

    for (int idx = threadIdx.x; idx < n_rows * kBlock; idx += blockDim.x) {
        const int li = idx / kBlock;
        const int cc = idx - li * kBlock;
        if (cc >= n_cols) continue;
        const int i = r0 + li;
        uint8_t q = 0;
        if (i < cnt) {
            const float v = fp8_load(x, x_dtype, (size_t)ids_dst[row_base + i] * cols + c0 + cc);
            q = fp8_e4m3(__fdiv_rn(v, scale));
        }
        a[((size_t)(a0 + i)) * cols + c0 + cc] = q;
    }

    /* One writer per row: tc == 0 owns the row metadata. */
    if (tc == 0) {
        for (int i = r0 + threadIdx.x; i < r1; i += blockDim.x)
            m_indices[a0 + i] = (i < cnt) ? g : -1;
    }

    if (threadIdx.x == 0) {
        const int p = tc >> 2;
        const int sh = (tc & 3) * 8;
        for (int i = r0; i < r1; ++i)
            atomicOr(&sfa[(size_t)p * m_total + (a0 + i)], (uint32_t)byte << sh);
    }
}

__global__ void fp8_scatter_rows_contig_kernel(
        float *__restrict__ out, const float *__restrict__ src,
        const int *__restrict__ ids_dst, const int *__restrict__ bounds,
        const int *__restrict__ abounds, const float *__restrict__ scale, int dim) {
    const int g = blockIdx.y;
    const int i = blockIdx.x;
    if (i >= bounds[g + 1] - bounds[g]) return;
    const int dst = ids_dst[bounds[g] + i];
    const float w = scale ? scale[dst] : 1.0f;
    const float *s = src + ((size_t)(abounds[g] + i)) * dim;
    float *d = out + (size_t)dst * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) d[j] = s[j] * w;
}

/* Alignment-B: device-side selection -> expert-of-row + CSR build for the
 * native FP8 dev-in lane. One block per routed slot; nothing is read back to
 * the host, so the whole per-layer table build is CUDA-graph capturable.
 *
 * Per slot (all device resident; the host passes only static shapes):
 *   tab        the DeepGEMM contiguous dispatch table, laid out exactly as
 *              the host builder used to write it:
 *                bounds[n_local+1] | ids[rows] | abounds[n_local+1] | dense[2]
 *              ids is padded to the host row bound so the three views keep
 *              host-known offsets.
 *   counts[e]  rows whose slot selection resolves to local expert e
 *   ids_pad[i] abounds[g] + (i - bounds[g]): the mid quantisation gathers the
 *              already contiguous mid rows into the same contiguous layout
 *   wslot[t]   the (row t, slot) router weight the scatter applies
 *
 * bounds is the exclusive scan of the per-expert counts; abounds is the
 * aligned row base of each group. The last non-empty group is stretched to
 * m_fixed so the layout total is a host constant; the caller guarantees
 * m_fixed >= the aligned sum via m_fixed = align * min(rows, n_local)
 * together with rows <= align. Padding rows hold A = 0 and m_indices = -1 in
 * the quantisers and only the ids' valid rows are ever scattered back. */
__global__ void fp8_dev_csr_kernel(
        const int *__restrict__ sel, const float *__restrict__ wt,
        const int *__restrict__ local_of_global,
        int n_expert, int rows, int k, int n_local, int m_fixed, int align,
        int *__restrict__ tab, int *__restrict__ counts,
        int *__restrict__ ids_pad, float *__restrict__ wslot,
        int *__restrict__ fan) {
    extern __shared__ int sh[];
    int *hist = sh;
    int *cur = sh + n_local;
    const int slot = blockIdx.x;
    const int nb = n_local + 1;
    const size_t tab_off = (size_t)slot * (2 * nb + rows + 2);
    int *bounds = tab + tab_off;
    int *ids = bounds + nb;
    int *abounds = ids + rows;
    for (int e = threadIdx.x; e < n_local; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    const int *s = sel + slot;
    for (int t = threadIdx.x; t < rows; t += blockDim.x) {
        const int gid = s[(size_t)t * k];
        int e = -1;
        if (gid >= 0 && gid < n_expert) e = local_of_global[gid];
        if (e >= 0 && e < n_local) atomicAdd(&hist[e], 1);
        wslot[(size_t)slot * rows + t] = wt[(size_t)t * k + slot];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < n_local; ++e) {
            bounds[e] = acc;
            counts[slot * n_local + e] = hist[e];
            cur[e] = acc;
            acc += hist[e];
        }
        bounds[n_local] = acc;
        /* EP overlap diagnosis (fan == nullptr on the default path): the
         * non-empty expert groups of this slot are the per-slot fan-out the
         * serial chain cost is proportional to. One atomicAdd per slot; the
         * counter is a per-layer accumulator the host reads after decode. */
        if (fan != nullptr) {
            int nonempty = 0;
            for (int e = 0; e < n_local; ++e)
                if (hist[e] > 0) ++nonempty;
            atomicAdd(&fan[slot], nonempty);
        }
        int base = 0, last = -1;
        for (int e = 0; e < n_local; ++e) {
            abounds[e] = base;
            if (hist[e] > 0) {
                last = e;
                base += (hist[e] + align - 1) / align * align;
            }
        }
        if (last >= 0) {
            for (int e = last + 1; e <= n_local; ++e) abounds[e] = m_fixed;
        } else {
            abounds[n_local] = 0;
        }
        /* dense[2] = {0, m_fixed}: the single-group bounds the mid quantiser
         * uses on the contiguous layout. */
        abounds[n_local + 1] = 0;
        abounds[n_local + 2] = m_fixed;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < rows; t += blockDim.x) {
        const int gid = s[(size_t)t * k];
        int e = -1;
        if (gid >= 0 && gid < n_expert) e = local_of_global[gid];
        if (e < 0 || e >= n_local) continue;
        const int pos = atomicAdd(&cur[e], 1);
        ids[pos] = t;
        ids_pad[(size_t)slot * rows + pos] = abounds[e] + (pos - bounds[e]);
    }
}

/* Stage-2 S1 (IG_EXPERT_CHAIN_MERGE=1): ONE merged masked dispatch table for a
 * GROUP of routed slots, so one merged chain (quant -> gate|up -> silu -> down
 * -> accumulate) replaces that group's per-slot chains.
 *
 * A merged set is the union of the slots in the group, i.e. at most
 * `g_slots * rows` (token, slot) pairs over the same n_local experts and the
 * same recv rows. The capacity that must hold is the per-expert merged count,
 * and that is bounded by `rows`, not by `g_slots * rows`: the k selected experts
 * of one recv row are distinct (the router clears every winner before it looks
 * for the next one), so one row names a given expert in at most one slot. The
 * caller therefore admits a chain only when `rows <= T`, the masked capacity of
 * one expert group; `g_slots` itself is free (S1b uses floor(T / rows), the SO-3
 * single-chain arm uses k). The layer path emits ceil(k/g_slots) chains, so a
 * receive wider than T/k still gets merged chains instead of the k serial
 * per-slot ones (S1b).
 *
 * One block builds one chain's table (blockIdx.x = chain, slot0 + c*g_slots is
 * its first global slot), one thread per block: `g_slots * rows` pairs, at most
 * `k * rows_cap`, so a block is a few thousand int operations and a single
 * writer keeps the table deterministic (identical bytes for identical input,
 * which is what a graph replay and the host reference in dsv4.rs rely on).
 *
 * ROUND-5 D0: this is now the SERIAL POC, not the default writer. Round-5
 * measured it at 175.8 us per layer (2.2x the pure GEMM chain it feeds) because
 * one thread walks the `n_local x slots x rows` histogram/append space, and D0
 * replaced it with the order-preserving parallel build below
 * (`fp8_dev_csr_merged_count_kernel` / `_prefix_kernel` / `_scatter_kernel`).
 * It stays here for three reasons: IG_CSR_SERIAL_POC=1 must be able to force it
 * for a same-binary A/B, the D0 selftest compares the parallel build against it
 * byte for byte, and a receive wider than the parallel path's shared-memory
 * bound falls back to it. Both writers produce the same bytes by construction;
 * the ordering argument is written down above the parallel kernels.
 *
 * Per-chain region, all sizes host-known (see `DgMergeTables::region_ints`):
 *   bounds[n_local+1]      per-expert start of its row block inside `ids`
 *   ids[k_total*rows_cap]  destination recv row of each valid pair, group-major
 *                          and, inside a group, slot-major
 *   slot_off[k_total*n_local]    per (local slot, expert) offset in the group
 *   slot_counts[k_total*n_local] per (local slot, expert) count
 *   counts[n_local]        merged per-expert count = the masked_m operand
 * and these two are SHARED by all chains, indexed by GLOBAL slot so the
 * accumulate can be handed a per-chain window of them:
 *   src_row[k_total*rows]  masked row g*T + i of the pair (global slot, row),
 *                          -1 when that slot's expert is not local
 *   wslot[k_total*rows]    the (row, global slot) router weight */
__global__ void fp8_dev_csr_merged_kernel(
        const int *__restrict__ sel, const float *__restrict__ wt,
        const int *__restrict__ local_of_global,
        int n_expert, int rows, int k_total, int slot0, int g_slots,
        int n_local, int rows_cap, int t_cap,
        int *__restrict__ mtab, int *__restrict__ src_row,
        float *__restrict__ wslot) {
    if (threadIdx.x != 0) return;
    const int s_first = slot0 + (int)blockIdx.x * g_slots;
    if (s_first >= k_total) return;
    const int ns = min(g_slots, k_total - s_first);
    const int nb = n_local + 1;
    const int ids_cap = k_total * rows_cap;
    const int slot_n = k_total * n_local;
    int *region = mtab + (size_t)blockIdx.x * (nb + ids_cap + 2 * slot_n + n_local);
    int *bounds = region;
    int *ids = bounds + nb;
    int *slot_off = ids + ids_cap;
    int *slot_counts = slot_off + slot_n;
    int *counts = slot_counts + slot_n;
    for (int s = 0; s < ns; ++s)
        for (int t = 0; t < rows; ++t) src_row[(size_t)(s_first + s) * rows + t] = -1;
    for (int i = 0; i < ns * n_local; ++i) slot_counts[i] = 0;
    for (int s = 0; s < ns; ++s) {
        const int gs = s_first + s;
        for (int t = 0; t < rows; ++t) {
            wslot[(size_t)gs * rows + t] = wt[(size_t)t * k_total + gs];
            const int gid = sel[(size_t)t * k_total + gs];
            int e = -1;
            if (gid >= 0 && gid < n_expert) e = local_of_global[gid];
            if (e >= 0 && e < n_local) slot_counts[s * n_local + e] += 1;
        }
    }
    int acc = 0;
    for (int e = 0; e < n_local; ++e) {
        bounds[e] = acc;
        int inner = 0;
        for (int s = 0; s < ns; ++s) {
            slot_off[s * n_local + e] = inner;
            inner += slot_counts[s * n_local + e];
        }
        counts[e] = inner;
        acc += inner;
    }
    bounds[n_local] = acc;
    int widx = 0;
    for (int e = 0; e < n_local; ++e) {
        const int group_base = widx;
        for (int s = 0; s < ns; ++s) {
            const int gs = s_first + s;
            for (int t = 0; t < rows; ++t) {
                const int gid = sel[(size_t)t * k_total + gs];
                int ge = -1;
                if (gid >= 0 && gid < n_expert) ge = local_of_global[gid];
                if (ge != e) continue;
                ids[widx] = t;
                src_row[(size_t)gs * rows + t] = e * t_cap + (widx - group_base);
                ++widx;
            }
        }
    }
}

/* ======================================================================
 * ROUND-5 D0: the SAME merged dispatch table, built in parallel.
 *
 * WHY. The serial POC above runs `if (threadIdx.x != 0) return;`, so one thread
 * per chain walks `n_local * ns * rows` slots x rows twice (a histogram pass and
 * an append pass) plus the per-expert prefixes, all latency-bound. The isolated
 * round-5 bench priced it at 175.8 us per layer (`real2/csr`, and `csr3` ==
 * `csr` because the 3 chains already run concurrently) against 27.8 us for the
 * pure GEMM chain it feeds: 88% of a chain's cost is this bookkeeping.
 *
 * WHAT. Three kernels partition the POC's write set exactly:
 *
 *   count    one block per (chain, local slot). Threads over tokens: write
 *            wslot[gs*rows+t] = wt[t*k_total+gs] and src_row[gs*rows+t] = -1 for
 *            every token, histogram the slot's per-expert counts in shared, then
 *            write slot_counts[s*n_local+e] for every e (zeros included, as the
 *            POC's clear pass did).
 *   prefix   one block per chain. Threads over experts: for expert e, walk the
 *            chain's slots in ascending s writing the exclusive prefix of
 *            slot_counts into slot_off[s*n_local+e] and the total into
 *            counts[e]; thread 0 then turns counts into the exclusive prefix
 *            bounds[0..n_local] (and bounds[n_local] = grand total).
 *   scatter  one block per (chain, local slot). Threads over tokens: stage the
 *            slot's expert-of-token map in shared, then each token computes
 *            `pos = bounds[e] + slot_off[s*n_local+e] + rank`, where `rank` is
 *            the number of EARLIER tokens of this slot resolving to the same
 *            expert, and writes ids[pos] = t plus
 *            src_row[gs*rows+t] = e*t_cap + (pos - bounds[e]).
 *
 * ORDER ARGUMENT (why the bytes cannot move, which the downstream fp32
 * accumulation order depends on). The POC's append loop is
 *
 *     for e in 0..n_local:                 // expert-major
 *       for s in 0..ns:                    // slot ascending
 *         for t in 0..rows:                // token ascending
 *           if expert(s,t) == e: append
 *
 * so the pair (s,t) of expert e lands at
 *
 *     bounds[e] + slot_off[s*n_local+e] + |{ t' < t : expert(s,t') == e }|
 *
 * where bounds and slot_off are the POC's own integer prefix sums (counts over
 * experts, slot_counts over slots) and the last term is the token-ascending rank
 * the scatter reconstructs by counting earlier tokens in the block. Hence per
 * expert the order is slots ascending, and inside a slot tokens ascending -
 * exactly the POC's order - and every written value is an integer (ids, src_row,
 * the three table vectors) or a verbatim float copy (wslot), so no FP arithmetic
 * is re-associated and not one bit can drift. All kernels write 32-bit words,
 * so a partial overlap would also be visible: the blocks of chains/slots outside
 * the grid (`s >= ns`, `s_first >= k_total`) write nothing, ids[acc..ids_cap) is
 * never written, and a rows < rows_cap window keeps its tail. The D0 selftest
 * proves both halves (values and write set) by pre-poisoning two identical
 * buffers and memcmp'ing every region.
 *
 * COST. count/scatter launch `n_chain * g_slots` blocks of <= 256 threads (one
 * per slot, i.e. one per (chain, slot) pair) and prefix launches `n_chain`
 * blocks; all three are a handful of microseconds together and each is a
 * separate node inside the captured decode graph.
 * ====================================================================== */

/* The parallel scatter keeps the slot's expert map in dynamic shared memory and
 * counts earlier tokens of the same expert per thread (<= rows comparisons).
 * Both are sized by `rows`, so a receive above this bound keeps the serial POC.
 *
 * 8192 = the widest receive the merged trtllm prefill cell can produce
 * (world 8 x bound_r 1024 = PREFILL_ROWS_CAP). The raise is REQUIRED by that
 * capacity, not an optimisation: at 1024 every 8192-row table build fell back to
 * the single-threaded POC above, which the round-5 bench priced at 175.8 us per
 * layer (43 layers per forward, ~60 ms per forward at the 8x factor) -- the same
 * order as the effect H1 measures, so leaving it would make the wide arm look
 * like a regression the merge caused.
 *
 * Cost of the raise, from the same two expressions: 8192 ints = 32 KiB of
 * dynamic shared memory, under the 48 KiB default dynamic-smem ceiling (no
 * cudaFuncSetAttribute opt-in needed; the count kernel's hist stays n_local
 * ints), and at most 8192 comparisons per thread in the scatter's rank loop,
 * i.e. ~10 us of block wall time, < 1 ms per forward over 43 layers. Both
 * builders write the SAME bytes (see the ordering argument above), so the write
 * set and the downstream fp32 accumulation order do not move. */
constexpr int kCsrParMaxRows = 8192;

/* The PRE-RAISE bound. It is no longer a limit; it survives only as the
 * threshold of the one-shot witness below, so the default lane stays silent. */
constexpr int kCsrParOldMaxRows = 1024;

__global__ void fp8_dev_csr_merged_count_kernel(
        const int *__restrict__ sel, const float *__restrict__ wt,
        const int *__restrict__ local_of_global,
        int n_expert, int rows, int k_total, int slot0, int g_slots,
        int n_local, int rows_cap,
        int *__restrict__ mtab, int *__restrict__ src_row,
        float *__restrict__ wslot) {
    extern __shared__ int hist[];
    const int chain = (int)(blockIdx.x / (unsigned)g_slots);
    const int s_first = slot0 + chain * g_slots;
    if (s_first >= k_total) return;
    const int s = (int)(blockIdx.x % (unsigned)g_slots);
    if (s >= min(g_slots, k_total - s_first)) return;
    const int gs = s_first + s;
    const int nb = n_local + 1;
    const int ids_cap = k_total * rows_cap;
    const int slot_n = k_total * n_local;
    int *region = mtab + (size_t)chain * (nb + ids_cap + 2 * slot_n + n_local);
    int *slot_counts = region + nb + ids_cap + slot_n;
    for (int e = (int)threadIdx.x; e < n_local; e += (int)blockDim.x) hist[e] = 0;
    __syncthreads();
    for (int t = (int)threadIdx.x; t < rows; t += (int)blockDim.x) {
        wslot[(size_t)gs * rows + t] = wt[(size_t)t * k_total + gs];
        src_row[(size_t)gs * rows + t] = -1;
        const int gid = sel[(size_t)t * k_total + gs];
        int e = -1;
        if (gid >= 0 && gid < n_expert) e = local_of_global[gid];
        if (e >= 0 && e < n_local) atomicAdd(&hist[e], 1);
    }
    __syncthreads();
    for (int e = (int)threadIdx.x; e < n_local; e += (int)blockDim.x)
        slot_counts[s * n_local + e] = hist[e];
}

__global__ void fp8_dev_csr_merged_prefix_kernel(
        int k_total, int slot0, int g_slots, int n_local, int rows_cap,
        int *__restrict__ mtab) {
    extern __shared__ int tot[];
    const int s_first = slot0 + (int)blockIdx.x * g_slots;
    if (s_first >= k_total) return;
    const int ns = min(g_slots, k_total - s_first);
    const int nb = n_local + 1;
    const int ids_cap = k_total * rows_cap;
    const int slot_n = k_total * n_local;
    int *region = mtab + (size_t)blockIdx.x * (nb + ids_cap + 2 * slot_n + n_local);
    int *bounds = region;
    int *slot_off = region + nb + ids_cap;
    int *slot_counts = slot_off + slot_n;
    int *counts = slot_counts + slot_n;
    for (int e = (int)threadIdx.x; e < n_local; e += (int)blockDim.x) {
        int inner = 0;
        for (int s = 0; s < ns; ++s) {
            slot_off[s * n_local + e] = inner;
            inner += slot_counts[s * n_local + e];
        }
        counts[e] = inner;
        tot[e] = inner;
    }
    __syncthreads();
    /* The bounds prefix stays one thread over experts: n_local integer adds, and
     * it is the literal POC expression, so there is nothing to gain and one more
     * order to argue about. */
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < n_local; ++e) {
            bounds[e] = acc;
            acc += tot[e];
        }
        bounds[n_local] = acc;
    }
}

__global__ void fp8_dev_csr_merged_scatter_kernel(
        const int *__restrict__ sel, const int *__restrict__ local_of_global,
        int n_expert, int rows, int k_total, int slot0, int g_slots,
        int n_local, int rows_cap, int t_cap,
        int *__restrict__ mtab, int *__restrict__ src_row) {
    extern __shared__ int se[];
    const int chain = (int)(blockIdx.x / (unsigned)g_slots);
    const int s_first = slot0 + chain * g_slots;
    if (s_first >= k_total) return;
    const int s = (int)(blockIdx.x % (unsigned)g_slots);
    if (s >= min(g_slots, k_total - s_first)) return;
    const int gs = s_first + s;
    const int nb = n_local + 1;
    const int ids_cap = k_total * rows_cap;
    const int slot_n = k_total * n_local;
    int *region = mtab + (size_t)chain * (nb + ids_cap + 2 * slot_n + n_local);
    int *bounds = region;
    int *ids = region + nb;
    int *slot_off = ids + ids_cap;
    for (int t = (int)threadIdx.x; t < rows; t += (int)blockDim.x) {
        const int gid = sel[(size_t)t * k_total + gs];
        int e = -1;
        if (gid >= 0 && gid < n_expert) e = local_of_global[gid];
        se[t] = (e >= 0 && e < n_local) ? e : -1;
    }
    __syncthreads();
    for (int t = (int)threadIdx.x; t < rows; t += (int)blockDim.x) {
        const int e = se[t];
        if (e < 0) continue;
        int rank = 0;
        for (int u = 0; u < t; ++u) rank += (se[u] == e) ? 1 : 0;
        const int pos = bounds[e] + slot_off[s * n_local + e] + rank;
        ids[pos] = t;
        src_row[(size_t)gs * rows + t] = e * t_cap + (pos - bounds[e]);
    }
}

/* IG_CSR_SERIAL_POC=1 forces the serial POC; anything else (including unset)
 * keeps the parallel build. The switch is read once: it is a process-level arm
 * chosen before the first decode, and caching it keeps getenv out of the CUDA
 * graph capture path. */
int csr_serial_poc() {
    static const int v = []() {
        const char *p = std::getenv("IG_CSR_SERIAL_POC");
        return (p != nullptr && p[0] == '1' && p[1] == '\0') ? 1 : 0;
    }();
    return v;
}

/* One line, once per process, naming WHICH merged-CSR builder ran.
 *
 * WHY. Until now the choice lived only in the `rows > kCsrParMaxRows` test
 * inside ig_fp8_dev_csr_merged, so a lease that slowed down after the capacity
 * raise could not tell "the merge saved nothing" from "the table build fell back
 * to the single-threaded POC". This is host-only instrumentation: it MIRRORS the
 * dispatch and never feeds it, and it fires only ABOVE THE OLD BOUND, so the
 * default lane (cap 1024, every receive <= 1024) writes no new byte and keeps
 * the log surface it shipped with. */
void note_csr_build_path(int rows, bool parallel) {
    if (rows <= kCsrParOldMaxRows) return;
    static bool printed = false;
    if (printed) return;
    printed = true;
    std::fprintf(stderr, "ds: FP8_DEV_CSR_BUILD rows=%d par_max_rows=%d path=%s\n", rows,
                 kCsrParMaxRows, parallel ? "parallel" : "serial");
}

/* Stage-2 S1 variant A: the slot-ordered weighted accumulate.
 *
 * The per-slot arm clears one partial (0.0f), lets the scatter write
 * partial[row] = w * down[row] for the slot's valid rows only, and then adds
 * that whole partial into the layer accumulator (moe_out[row] += partial[row])
 * for slot 0..k-1. This kernel reproduces that arithmetic EXACTLY, one
 * destination row at a time:
 *
 *   acc = moe_out[row]
 *   for s in 0..k:
 *       acc = fadd(acc, src_row[s][row] >= 0
 *                          ? fmul(src(src_row[s][row]), wslot[s][row])
 *                          : 0.0f)          // the cleared partial's own row
 *   moe_out[row] = acc
 *
 * The absent-slot addend is the literal +0.0f the cleared partial carried (not
 * 0.0f * wslot), so the sign of an exactly-zero addend cannot drift either.
 * __fmul_rn / __fadd_rn forbid the contraction into one FMA, i.e. the two
 * rounding points are the same two the two-kernel chain had. Reading f32 (or
 * exactly converted bf16, see src_dtype) and keeping the running sum in a
 * register cannot change a value: the per-slot chain read and rewrote the same
 * f32 word once per slot.
 * => identical f32 accumulation order, slot by slot, per destination row. */
__global__ void fp8_accum_rows_slots_kernel(
        float *__restrict__ out, const void *__restrict__ src, int src_dtype,
        const int *__restrict__ src_row, const float *__restrict__ scale,
        int rows, int k, int dim) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + (int)threadIdx.x;
    if (c >= dim) return;
    float acc = out[(size_t)r * dim + c];
    for (int s = 0; s < k; ++s) {
        const int sr = src_row[s * rows + r];
        float p = 0.0f;
        if (sr >= 0) {
            const size_t idx = (size_t)sr * dim + c;
            /* src_dtype: 0 = bf16, 1 = f32 (the codes fp8_load speaks). The C
             * ABI carries the code, not a Rust bool, so the wrapper maps its
             * src_bf16 flag instead of casting it (ig-kernels/src/lib.rs). */
            const float v = (src_dtype == 0)
                                    ? __bfloat162float(((const __nv_bfloat16 *)src)[idx])
                                    : ((const float *)src)[idx];
            p = __fmul_rn(v, scale[s * rows + r]);
        }
        acc = __fadd_rn(acc, p);
    }
    out[(size_t)r * dim + c] = acc;
}

}  // namespace

extern "C" int ig_fp8_dev_csr(
        const int *sel, const float *wt, const int *local_of_global,
        int n_expert, int rows, int k, int n_local, int m_fixed, int align,
        int *tab, int *counts, int *ids_pad, float *wslot, void *stream,
        int *fan) {
    if (sel == nullptr || wt == nullptr || local_of_global == nullptr ||
        tab == nullptr || counts == nullptr || ids_pad == nullptr ||
        wslot == nullptr)
        return 0;
    if (rows <= 0 || k <= 0 || n_local <= 0 || m_fixed <= 0 || align <= 0) return 0;
    if (n_local > 4096) return 0;
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    const int smem = 2 * n_local * (int)sizeof(int);
    fp8_dev_csr_kernel<<<k, 256, smem, s>>>(
            sel, wt, local_of_global, n_expert, rows, k, n_local, m_fixed, align,
            tab, counts, ids_pad, wslot, fan);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int ig_fp8_dev_csr_merged(
        const int *sel, const float *wt, const int *local_of_global,
        int n_expert, int rows, int k_total, int slot0, int g_slots,
        int n_local, int rows_cap, int t_cap,
        int *mtab, int *src_row, float *wslot, int n_chain, void *stream) {
    if (sel == nullptr || wt == nullptr || local_of_global == nullptr ||
        mtab == nullptr || src_row == nullptr || wslot == nullptr)
        return 0;
    if (rows <= 0 || k_total <= 0 || slot0 < 0 || g_slots <= 0 ||
        n_local <= 0 || rows_cap < rows || t_cap <= 0 || n_chain <= 0)
        return 0;
    // The per-expert merged count of a chain is bounded by `rows` (distinct
    // experts inside a recv row), so a receive wider than the masked capacity is
    // the layer path's admission error, never a silent overrun. `g_slots` is
    // free: the SO-3 single-chain arm passes k.
    if (n_local > 4096 || rows > t_cap) return 0;
    if (n_chain > (k_total + g_slots - 1 - slot0) / g_slots) return 0;
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    /* Host-only witness: the flag mirrors the branch below and is never read by
     * it (see note_csr_build_path for the threshold and the silence rule). */
    note_csr_build_path(rows, !(csr_serial_poc() || rows > kCsrParMaxRows));
    /* Round-5 D0: the parallel build is the default writer; the serial POC is
     * kept for the same-binary A/B (IG_CSR_SERIAL_POC=1) and as the fallback for
     * a receive wider than the parallel scatter's shared-memory bound. The two
     * write the same bytes (see the ordering argument above the parallel
     * kernels), so the return contract is unchanged either way. */
    if (csr_serial_poc() || rows > kCsrParMaxRows) {
        fp8_dev_csr_merged_kernel<<<n_chain, 1, 0, s>>>(
                sel, wt, local_of_global, n_expert, rows, k_total, slot0, g_slots,
                n_local, rows_cap, t_cap, mtab, src_row, wslot);
        return cudaGetLastError() == cudaSuccess ? 1 : 0;
    }
    /* One block per (chain, local slot): the slot's counts first, then (after the
     * prefix) its append. Blocks whose slot index is past the chain's ns return
     * without a single write, exactly like the serial block would. */
    const int slot_blocks = n_chain * g_slots;
    const int token_block = rows >= 256 ? 256 : ((rows + 31) / 32) * 32;
    const int smem_hist = n_local * (int)sizeof(int);
    const int smem_rows = rows * (int)sizeof(int);
    fp8_dev_csr_merged_count_kernel<<<slot_blocks, token_block, smem_hist, s>>>(
            sel, wt, local_of_global, n_expert, rows, k_total, slot0, g_slots,
            n_local, rows_cap, mtab, src_row, wslot);
    fp8_dev_csr_merged_prefix_kernel<<<n_chain, 256, smem_hist, s>>>(
            k_total, slot0, g_slots, n_local, rows_cap, mtab);
    fp8_dev_csr_merged_scatter_kernel<<<slot_blocks, token_block, smem_rows, s>>>(
            sel, local_of_global, n_expert, rows, k_total, slot0, g_slots,
            n_local, rows_cap, t_cap, mtab, src_row);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

/* Stage-2 round-6 step 0 (measurement only, default off): rewrite the DG masked
 * chain's per-group CSR `masked_m` row so that exactly `n_keep` groups are left
 * non-empty at 1 and every other group is 0.
 *
 * WHY. The masked GEMM is handed all `n_local` groups with empty groups carried
 * as `masked_m = 0`; whether it skips those groups decides whether C-1 (expert
 * group compaction) can buy anything. This kernel is the controlled variable:
 * one launch per CSR row (n_rows = 1 on the merged arm, k on the per-slot arm),
 * issued right after the CSR build that wrote the row, before both the geometry
 * probe's staging copy and the two masked GEMMs read it.
 *
 * SEMANTICS. Scan the row in expert-id order; the first `n_keep` entries whose
 * original count is > 0 become 1 (i.e. min(original, 1)), the rest become 0.
 * A row with fewer than `n_keep` non-empty groups keeps exactly those groups,
 * because the dispatch table (`bounds` / `ids` / `src_row`) is NOT touched: the
 * override must never make the GEMM read a row the gather did not write. That
 * also makes the transform idempotent, so a captured replay re-applying it to
 * the freshly rebuilt row cannot move a value.
 *
 * OFF PATH. This entry is only called when the engine's `IG_DG_TOUCH_OVERRIDE`
 * switch is armed; with the switch unset no kernel is launched and the CSR
 * bytes are the ones the CSR build wrote, byte for byte. `n_keep` is clamped to
 * [0, n_local], never allowed to walk past the row. */
__global__ void fp8_touch_override_kernel(
        int *__restrict__ counts, int n_local, int n_keep) {
    const int r = (int)blockIdx.x;
    int *row = counts + (size_t)r * n_local;
    int left = n_keep;
    for (int e = 0; e < n_local; ++e) {
        const int c = row[e];
        if (c > 0 && left > 0) {
            row[e] = 1;
            --left;
        } else {
            row[e] = 0;
        }
    }
}

extern "C" int ig_fp8_touch_override(
        int *counts, int n_rows, int n_local, int n_keep, void *stream) {
    if (counts == nullptr) return 0;
    if (n_rows <= 0 || n_local <= 0 || n_local > 4096) return 0;
    if (n_keep < 0) return 0;
    if (n_keep > n_local) n_keep = n_local;
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    fp8_touch_override_kernel<<<n_rows, 1, 0, s>>>(counts, n_local, n_keep);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int ig_fp8_accum_rows_slots(
        float *out, const void *src, int src_dtype, const int *src_row,
        const float *scale, int rows, int k, int dim, void *stream) {
    if (out == nullptr || src == nullptr || src_row == nullptr || scale == nullptr)
        return 0;
    if (rows <= 0 || k <= 0 || dim <= 0) return 0;
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    dim3 grid(rows, (dim + 255) / 256);
    fp8_accum_rows_slots_kernel<<<grid, 256, 0, s>>>(
            out, src, src_dtype, src_row, scale, rows, k, dim);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int ig_fp8_quant_masked(
        const void *x, int x_dtype, int cols,
        const int *ids_dst, const int *bounds, int num_groups, int m,
        uint8_t *a, uint32_t *sfa, int per_row, void *stream) {
    if (x == nullptr || bounds == nullptr || a == nullptr || sfa == nullptr)
        return 0;
    if (num_groups <= 0 || m <= 0 || cols <= 0 || cols % kBlock != 0) return 0;
    const int sf_k = cols / kBlock;
    const int packed_sf_k = (sf_k + 3) / 4;
    const int tma_m = (m + 3) / 4 * 4;
    const int tr_count = (m + kBlock - 1) / kBlock;
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    if (cudaMemsetAsync(sfa, 0, (size_t)num_groups * tma_m * packed_sf_k * 4, s) != cudaSuccess)
        return 0;
    dim3 grid(tr_count, sf_k, num_groups);
    fp8_quant_masked_kernel<<<grid, 256, 0, s>>>(
            x, x_dtype, cols, ids_dst, bounds, m, tma_m, packed_sf_k, a, sfa, per_row);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int ig_fp8_quant_masked_chains(
        const void *x, int x_dtype, int cols,
        const int *bounds, int bounds_chain_ints,
        const int *ids_dst, int ids_chain_ints,
        int num_groups, int m, int n_chain,
        uint8_t *a, size_t a_chain_bytes,
        uint32_t *sfa, size_t sfa_chain_bytes, void *stream) {
    if (x == nullptr || bounds == nullptr || a == nullptr || sfa == nullptr)
        return 0;
    if (num_groups <= 0 || m <= 0 || n_chain <= 0 || cols <= 0 || cols % kBlock != 0)
        return 0;
    if (bounds_chain_ints < num_groups + 1) return 0;
    if (ids_dst != nullptr && ids_chain_ints <= 0) return 0;
    const int sf_k = cols / kBlock;
    const int packed_sf_k = (sf_k + 3) / 4;
    const int tma_m = (m + 3) / 4 * 4;
    const int tr_count = (m + kBlock - 1) / kBlock;
    /* The slices must be exactly the padded per-chain tiles. Anything else is a
     * caller stride bug, so it is refused rather than clamped. */
    if (a_chain_bytes != (size_t)num_groups * m * cols) return 0;
    if (sfa_chain_bytes != (size_t)num_groups * tma_m * packed_sf_k * 4) return 0;
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    /* One clear for every chain's packed-SF slice (the OR writers below need a
     * zeroed word, exactly like the single-chain entry's memset). */
    if (cudaMemsetAsync(sfa, 0, (size_t)n_chain * sfa_chain_bytes, s) != cudaSuccess)
        return 0;
    dim3 grid(tr_count, sf_k, n_chain * num_groups);
    fp8_quant_masked_real_kernel<<<grid, 256, 0, s>>>(
            x, x_dtype, cols, bounds, bounds_chain_ints, ids_dst, ids_chain_ints,
            num_groups, m, tma_m, packed_sf_k, a, a_chain_bytes, sfa,
            sfa_chain_bytes / 4);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int ig_fp8_scatter_rows(
        float *out, const float *src, const int *ids_dst, const int *bounds,
        const float *scale, int num_groups, int m, int dim, void *stream) {
    if (out == nullptr || src == nullptr || ids_dst == nullptr || bounds == nullptr)
        return 0;
    if (num_groups <= 0 || m <= 0 || dim <= 0) return 0;
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    dim3 grid(m, num_groups);
    fp8_scatter_rows_kernel<<<grid, 256, 0, s>>>(
            out, src, ids_dst, bounds, scale, m, dim);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int ig_fp8_quant_contiguous(
        const void *x, int x_dtype, int cols,
        const int *ids_dst, const int *bounds, const int *abounds,
        int num_groups, int m_total, int max_tiles,
        uint8_t *a, uint32_t *sfa, int *m_indices, int per_row, void *stream) {
    if (x == nullptr || bounds == nullptr || abounds == nullptr || a == nullptr ||
        sfa == nullptr || m_indices == nullptr)
        return 0;
    if (num_groups <= 0 || m_total <= 0 || max_tiles <= 0 || cols <= 0 || cols % kBlock != 0)
        return 0;
    if (m_total % kBlock != 0) return 0;
    const int sf_k = cols / kBlock;
    const int packed_sf_k = (sf_k + 3) / 4;
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    if (cudaMemsetAsync(sfa, 0, (size_t)m_total * packed_sf_k * 4, s) != cudaSuccess)
        return 0;
    dim3 grid(max_tiles, sf_k, num_groups);
    fp8_quant_contiguous_kernel<<<grid, 256, 0, s>>>(
            x, x_dtype, cols, ids_dst, bounds, abounds, m_total, packed_sf_k, a, sfa, m_indices,
            per_row);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int ig_fp8_scatter_rows_contig(
        float *out, const float *src, const int *ids_dst, const int *bounds,
        const int *abounds, const float *scale, int num_groups, int max_count,
        int dim, void *stream) {
    if (out == nullptr || src == nullptr || ids_dst == nullptr || bounds == nullptr ||
        abounds == nullptr)
        return 0;
    if (num_groups <= 0 || max_count <= 0 || dim <= 0) return 0;
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    dim3 grid(max_count, num_groups);
    fp8_scatter_rows_contig_kernel<<<grid, 256, 0, s>>>(
            out, src, ids_dst, bounds, abounds, scale, dim);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

/* ======================================================================
 * ROUND-5 D0 selftest: the serial POC and the parallel build must agree on
 * every byte of every output region.
 *
 * Method. For each (geometry, router distribution) it builds the three device
 * inputs, then runs THREE writers on identical inputs into three buffers that
 * were pre-filled with the same poison words:
 *   serial    fp8_dev_csr_merged_kernel    (the POC, the reference)
 *   parallel  the three kernels above, called directly
 *   public    ig_fp8_dev_csr_merged        (the shipped dispatcher)
 * and memcmps every documented region of every chain (bounds, ids, slot_off,
 * slot_counts, counts) plus the two shared arrays (src_row, wslot), word for
 * word. The poison is what makes the comparison cover the WRITE SET and not only
 * the values: ids[acc..ids_cap), the tail of a rows < rows_cap src_row window,
 * the slots outside a partial last chain and the chains outside the grid are
 * written by neither writer, so any stray write shows up as a diff.
 *
 * Coverage. k = 6 and 8, n_local = 32 and 64, rows = 8 and 64 (one geometry with
 * rows_cap = 2*rows), slot0 = 0/1/2, g_slots = 2/3/4 (including a partial last
 * chain, i.e. blocks whose slot index is >= ns), and six router distributions:
 * uniform (some experts empty), one hot expert on every row, every pair invalid
 * (all experts empty), one slot entirely invalid (a slot with 0 rows), a
 * round-robin sweep that reaches every mapped expert (all experts non-empty,
 * with repeats so the token rank exceeds 1), and a mixture of out-of-range
 * global ids and out-of-range local indices (the two rejection paths).
 *
 * The test can fail. Three controls run on the first geometry:
 *   control=input-wt   one router weight changes -> ONLY wslot may differ
 *   control=input-sel  one valid pair stops being local -> ids/src_row/counts
 *                      must differ
 *   control=comparator one bit is flipped in a copied-back table -> the
 *                      comparator itself must report a diff
 * plus refusal parity on the public entry (null args, rows<=0, rows>t_cap, too
 * many chains), which must all return 0 exactly as the serial POC did.
 *
 * Entry: extern "C" int ig_fp8_dev_csr_selftest(int verbose) -> 0 on success,
 * the number of failed checks otherwise. Device-only (needs a CUDA context); the
 * w0-dg-masked-bench binary exposes it as --csr-selftest, and the log line names
 * which path the public-entry run took (IG_CSR_SERIAL_POC).
 * ====================================================================== */
namespace {

/* Deterministic LCG. The test must produce the same inputs on every run, so it
 * uses its own generator instead of <random> distributions. */
uint32_t csr_rand(uint64_t &s) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(s >> 33);
}

struct CsrGeom {
    const char *name;
    int n_expert;
    int rows;
    int rows_cap;
    int k_total;
    int slot0;
    int g_slots;
    int n_local;
    int t_cap;
};

/* The shapes the layer path can emit, plus the edges: rows_cap > rows (an
 * untouched src_row tail must stay poison), slot0 != 0 (slots before the chain
 * window must stay poison) and a partial last chain (g_slots % k_total != 0). */
const CsrGeom kCsrGeoms[] = {
    {"k6-r8-n32", 32, 8, 8, 6, 0, 2, 32, 64},
    {"k6-r64-n32", 64, 64, 64, 6, 0, 2, 32, 128},
    {"k8-r8-n64", 64, 8, 8, 8, 0, 4, 64, 64},
    {"k8-r64-n64", 64, 64, 128, 8, 0, 2, 64, 128},
    {"k6-s0-2-r8-n32", 32, 8, 8, 6, 2, 4, 32, 64},
    {"k8-s0-1-r64-n32", 64, 64, 64, 8, 1, 3, 32, 128},
};

constexpr int kCsrDistCount = 6;
const char *const kCsrDistName[kCsrDistCount] = {
    "uniform", "one-expert", "all-invalid", "slot-empty", "all-experts", "garbage-ids",
};

enum { kCmpTable = 1, kCmpSrc = 2, kCmpWslot = 4, kCmpAll = 7 };

enum CsrPath { kCsrSerial = 0, kCsrParallel = 1, kCsrPublic = 2 };

struct CsrBuffers {
    int *mtab = nullptr;
    int *src = nullptr;
    float *wslot = nullptr;
    std::vector<int> h_mtab;
    std::vector<int> h_src;
    std::vector<float> h_wslot;
};

bool csr_buffers_alloc(CsrBuffers &b, int mtab_n, int sr_n) {
    b.h_mtab.assign((size_t)mtab_n, 0);
    b.h_src.assign((size_t)sr_n, 0);
    b.h_wslot.assign((size_t)sr_n, 0.0f);
    if (cudaMalloc((void **)&b.mtab, (size_t)mtab_n * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc((void **)&b.src, (size_t)sr_n * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc((void **)&b.wslot, (size_t)sr_n * sizeof(float)) != cudaSuccess) return false;
    return true;
}

void csr_buffers_free(CsrBuffers &b) {
    if (b.mtab != nullptr) cudaFree(b.mtab);
    if (b.src != nullptr) cudaFree(b.src);
    if (b.wslot != nullptr) cudaFree(b.wslot);
    b.mtab = nullptr;
    b.src = nullptr;
    b.wslot = nullptr;
}

/* Whole-region memcmp: the verdict is byte equality, not a field-by-field
 * comparison, so a word that one writer forgot to write (and the poison left
 * behind) is a failure just like a wrong value. The scan below only runs to name
 * the first offending word in the failure message. */
int csr_cmp_words(const char *region, const int *a, const int *b, int n, bool verbose) {
    if (std::memcmp(a, b, (size_t)n * sizeof(int)) == 0) {
        if (verbose) std::printf("D0CSR ok region=%s words=%d\n", region, n);
        return 0;
    }
    for (int i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            std::printf("D0CSR MISMATCH region=%s i=%d ref=%d got=%d\n", region, i, a[i], b[i]);
            break;
        }
    }
    return 1;
}

int csr_cmp_bits(const char *region, const float *a, const float *b, int n, bool verbose) {
    if (std::memcmp(a, b, (size_t)n * sizeof(float)) == 0) {
        if (verbose) std::printf("D0CSR ok region=%s floats=%d\n", region, n);
        return 0;
    }
    for (int i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            uint32_t ra = 0, rb = 0;
            std::memcpy(&ra, &a[i], sizeof(ra));
            std::memcpy(&rb, &b[i], sizeof(rb));
            std::printf("D0CSR MISMATCH region=%s i=%d ref=%08x got=%08x\n", region, i, ra, rb);
            break;
        }
    }
    return 1;
}

/* Compare the selected regions of two full multi-chain runs; returns the number
 * of differing regions (each region contributes at most one, with the first
 * offending word printed). */
int csr_compare(const CsrGeom &g, int n_chain, const CsrBuffers &ref, const CsrBuffers &got,
                const char *who, unsigned mask, bool verbose) {
    const int nb = g.n_local + 1;
    const int ids_cap = g.k_total * g.rows_cap;
    const int slot_n = g.k_total * g.n_local;
    const int region = nb + ids_cap + 2 * slot_n + g.n_local;
    const int sr_n = g.k_total * g.rows;
    int bad = 0;
    if (mask & kCmpTable) {
        for (int c = 0; c < n_chain; ++c) {
            const int *ra = ref.h_mtab.data() + (size_t)c * region;
            const int *rb = got.h_mtab.data() + (size_t)c * region;
            char tag[96];
            std::snprintf(tag, sizeof(tag), "%s/c%d/bounds", who, c);
            bad += csr_cmp_words(tag, ra, rb, nb, verbose);
            std::snprintf(tag, sizeof(tag), "%s/c%d/ids", who, c);
            bad += csr_cmp_words(tag, ra + nb, rb + nb, ids_cap, verbose);
            std::snprintf(tag, sizeof(tag), "%s/c%d/slot_off", who, c);
            bad += csr_cmp_words(tag, ra + nb + ids_cap, rb + nb + ids_cap, slot_n, verbose);
            std::snprintf(tag, sizeof(tag), "%s/c%d/slot_counts", who, c);
            bad += csr_cmp_words(tag, ra + nb + ids_cap + slot_n, rb + nb + ids_cap + slot_n,
                                 slot_n, verbose);
            std::snprintf(tag, sizeof(tag), "%s/c%d/counts", who, c);
            bad += csr_cmp_words(tag, ra + nb + ids_cap + 2 * slot_n,
                                 rb + nb + ids_cap + 2 * slot_n, g.n_local, verbose);
        }
    }
    if (mask & kCmpSrc) bad += csr_cmp_words("src_row", ref.h_src.data(), got.h_src.data(), sr_n,
                                             verbose);
    if (mask & kCmpWslot) bad += csr_cmp_bits("wslot", ref.h_wslot.data(), got.h_wslot.data(),
                                              sr_n, verbose);
    return bad;
}

/* One writer, one buffer: prime the buffer with the shared poison, launch, copy
 * back. `path` selects serial POC / parallel kernels / public dispatcher. */
cudaError_t csr_execute(CsrPath path, const CsrGeom &g, int n_chain, const int *d_sel,
                        const float *d_wt, const int *d_l2g, const std::vector<int> &poison_mtab,
                        const std::vector<int> &poison_src, const std::vector<float> &poison_wslot,
                        CsrBuffers &b, cudaStream_t st) {
    cudaError_t e = cudaMemcpyAsync(b.mtab, poison_mtab.data(),
                                    poison_mtab.size() * sizeof(int),
                                    cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(b.src, poison_src.data(), poison_src.size() * sizeof(int),
                        cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(b.wslot, poison_wslot.data(), poison_wslot.size() * sizeof(float),
                        cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) return e;
    if (path == kCsrSerial) {
        fp8_dev_csr_merged_kernel<<<n_chain, 1, 0, st>>>(
                d_sel, d_wt, d_l2g, g.n_expert, g.rows, g.k_total, g.slot0, g.g_slots,
                g.n_local, g.rows_cap, g.t_cap, b.mtab, b.src, b.wslot);
    } else if (path == kCsrParallel) {
        const int slot_blocks = n_chain * g.g_slots;
        const int token_block = g.rows >= 256 ? 256 : ((g.rows + 31) / 32) * 32;
        const int smem_hist = g.n_local * (int)sizeof(int);
        const int smem_rows = g.rows * (int)sizeof(int);
        fp8_dev_csr_merged_count_kernel<<<slot_blocks, token_block, smem_hist, st>>>(
                d_sel, d_wt, d_l2g, g.n_expert, g.rows, g.k_total, g.slot0, g.g_slots,
                g.n_local, g.rows_cap, b.mtab, b.src, b.wslot);
        fp8_dev_csr_merged_prefix_kernel<<<n_chain, 256, smem_hist, st>>>(
                g.k_total, g.slot0, g.g_slots, g.n_local, g.rows_cap, b.mtab);
        fp8_dev_csr_merged_scatter_kernel<<<slot_blocks, token_block, smem_rows, st>>>(
                d_sel, d_l2g, g.n_expert, g.rows, g.k_total, g.slot0, g.g_slots, g.n_local,
                g.rows_cap, g.t_cap, b.mtab, b.src);
    } else {
        const int rc = ig_fp8_dev_csr_merged(
                d_sel, d_wt, d_l2g, g.n_expert, g.rows, g.k_total, g.slot0, g.g_slots,
                g.n_local, g.rows_cap, g.t_cap, b.mtab, b.src, b.wslot, n_chain, (void *)st);
        if (rc != 1) {
            std::printf("D0CSR MISMATCH public entry refused a legal call (rc=%d)\n", rc);
            return cudaErrorInvalidValue;
        }
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(b.h_mtab.data(), b.mtab, b.h_mtab.size() * sizeof(int),
                        cudaMemcpyDeviceToHost, st);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(b.h_src.data(), b.src, b.h_src.size() * sizeof(int),
                        cudaMemcpyDeviceToHost, st);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(b.h_wslot.data(), b.wslot, b.h_wslot.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, st);
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(st);
}

/* Refusal parity of the public entry against the serial POC's guards. */
int csr_refusals(const CsrGeom &g, int n_chain, const int *d_sel, const float *d_wt,
                 const int *d_l2g, CsrBuffers &b, cudaStream_t st, bool verbose) {
    int fails = 0;
    auto expect0 = [&](const char *name, int rc) {
        if (rc != 0) {
            std::printf("D0CSR MISMATCH refusal=%s expected rc=0 got rc=%d\n", name, rc);
            ++fails;
        } else if (verbose) {
            std::printf("D0CSR ok refusal=%s\n", name);
        }
    };
    expect0("null-sel", ig_fp8_dev_csr_merged(nullptr, d_wt, d_l2g, g.n_expert, g.rows,
                                              g.k_total, g.slot0, g.g_slots, g.n_local,
                                              g.rows_cap, g.t_cap, b.mtab, b.src, b.wslot,
                                              n_chain, (void *)st));
    expect0("null-mtab", ig_fp8_dev_csr_merged(d_sel, d_wt, d_l2g, g.n_expert, g.rows,
                                               g.k_total, g.slot0, g.g_slots, g.n_local,
                                               g.rows_cap, g.t_cap, nullptr, b.src, b.wslot,
                                               n_chain, (void *)st));
    expect0("null-src-row", ig_fp8_dev_csr_merged(d_sel, d_wt, d_l2g, g.n_expert, g.rows,
                                                  g.k_total, g.slot0, g.g_slots, g.n_local,
                                                  g.rows_cap, g.t_cap, b.mtab, nullptr, b.wslot,
                                                  n_chain, (void *)st));
    expect0("rows-0", ig_fp8_dev_csr_merged(d_sel, d_wt, d_l2g, g.n_expert, 0, g.k_total,
                                            g.slot0, g.g_slots, g.n_local, g.rows_cap,
                                            g.t_cap, b.mtab, b.src, b.wslot, n_chain,
                                            (void *)st));
    expect0("rows-gt-tcap", ig_fp8_dev_csr_merged(
                                    d_sel, d_wt, d_l2g, g.n_expert, g.t_cap + 1, g.k_total,
                                    g.slot0, g.g_slots, g.n_local, g.t_cap + 1, g.t_cap,
                                    b.mtab, b.src, b.wslot, n_chain, (void *)st));
    expect0("n-chain-over", ig_fp8_dev_csr_merged(d_sel, d_wt, d_l2g, g.n_expert, g.rows,
                                                   g.k_total, g.slot0, g.g_slots, g.n_local,
                                                   g.rows_cap, g.t_cap, b.mtab, b.src, b.wslot,
                                                   n_chain + 1, (void *)st));
    expect0("g-slots-0", ig_fp8_dev_csr_merged(d_sel, d_wt, d_l2g, g.n_expert, g.rows,
                                                g.k_total, g.slot0, 0, g.n_local, g.rows_cap,
                                                g.t_cap, b.mtab, b.src, b.wslot, n_chain,
                                                (void *)st));
    return fails;
}

/* One (geometry, distribution) case: three writers, every region compared, plus
 * the input/ comparator controls and the refusal parity when `controls`. */
int csr_case(const CsrGeom &g, int dist, bool controls, bool verbose) {
    const int nb = g.n_local + 1;
    const int ids_cap = g.k_total * g.rows_cap;
    const int slot_n = g.k_total * g.n_local;
    const int region = nb + ids_cap + 2 * slot_n + g.n_local;
    const int n_chain = (g.k_total - g.slot0 + g.g_slots - 1) / g.g_slots;
    const int mtab_n = n_chain * region;
    const int sr_n = g.k_total * g.rows;
    int fails = 0;

    /* ---- host inputs, deterministic per (geometry, distribution) ---- */
    uint64_t seed = 0x9E3779B97F4A7C15ull ^ ((uint64_t)dist << 40) ^
                    ((uint64_t)g.rows << 20) ^ (uint64_t)(g.n_local * 131 + g.k_total);
    const int stride = g.n_expert / g.n_local > 0 ? g.n_expert / g.n_local : 1;
    std::vector<int> l2g((size_t)g.n_expert, -1);
    for (int gid = 0; gid < g.n_expert; ++gid) {
        if (gid % stride != 0) continue;
        const int e = gid / stride;
        if (e < g.n_local) l2g[gid] = e;
    }
    /* Two deliberate garbage entries (a negative local index and one past
     * n_local) so the "not a local expert" rejection runs through the mapping
     * and not only through the global-id range. */
    if (g.n_expert > 3) {
        l2g[2] = -7;
        l2g[3] = g.n_local + 5;
    }
    std::vector<int> sel((size_t)g.rows * g.k_total, -1);
    std::vector<float> wt((size_t)g.rows * g.k_total, 0.0f);
    for (int t = 0; t < g.rows; ++t) {
        for (int gs = 0; gs < g.k_total; ++gs) {
            const size_t i = (size_t)t * g.k_total + gs;
            int gid;
            switch (dist) {
                case 0: gid = (int)(csr_rand(seed) % (uint32_t)(g.n_expert + 2)) - 1; break;
                case 1: gid = 0; break;
                case 2: gid = -1; break;
                case 3: gid = (gs % 3 == 1) ? -1 : (int)(csr_rand(seed) % (uint32_t)g.n_expert);
                    break;
                case 4: gid = (int)(((uint32_t)(t + gs) * (uint32_t)stride) %
                                    (uint32_t)g.n_expert);
                    break;
                default:
                    gid = (t % 2 == 0) ? (g.n_expert + 1) : ((t % 3 == 0) ? 2 : 3);
                    break;
            }
            sel[i] = gid;
            wt[i] = (float)((int)(csr_rand(seed) % 2001u) - 1000) / 64.0f;
        }
    }

    /* ---- poison: identical in all three buffers before every run ---- */
    uint64_t pseed = 0x0123456789ABCDEFull;
    std::vector<int> poison_mtab((size_t)mtab_n);
    std::vector<int> poison_src((size_t)sr_n);
    std::vector<int> poison_wbits((size_t)sr_n);
    for (int i = 0; i < mtab_n; ++i) poison_mtab[i] = (int)csr_rand(pseed);
    for (int i = 0; i < sr_n; ++i) poison_src[i] = (int)csr_rand(pseed);
    for (int i = 0; i < sr_n; ++i) poison_wbits[i] = (int)csr_rand(pseed);
    std::vector<float> poison_wslot((size_t)sr_n, 0.0f);
    std::memcpy(poison_wslot.data(), poison_wbits.data(), (size_t)sr_n * sizeof(float));

    /* ---- device: inputs + three output sets ---- */
    int *d_sel = nullptr;
    float *d_wt = nullptr;
    int *d_l2g = nullptr;
    cudaStream_t st = nullptr;
    CsrBuffers buf[3];
    bool ok = cudaStreamCreate(&st) == cudaSuccess;
    if (ok) ok = cudaMalloc((void **)&d_sel, sel.size() * sizeof(int)) == cudaSuccess;
    if (ok) ok = cudaMalloc((void **)&d_wt, wt.size() * sizeof(float)) == cudaSuccess;
    if (ok) ok = cudaMalloc((void **)&d_l2g, l2g.size() * sizeof(int)) == cudaSuccess;
    for (int i = 0; ok && i < 3; ++i) ok = csr_buffers_alloc(buf[i], mtab_n, sr_n);
    if (ok) {
        ok = cudaMemcpyAsync(d_sel, sel.data(), sel.size() * sizeof(int), cudaMemcpyHostToDevice,
                             st) == cudaSuccess &&
             cudaMemcpyAsync(d_wt, wt.data(), wt.size() * sizeof(float), cudaMemcpyHostToDevice,
                             st) == cudaSuccess &&
             cudaMemcpyAsync(d_l2g, l2g.data(), l2g.size() * sizeof(int), cudaMemcpyHostToDevice,
                             st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (!ok) {
        std::printf("D0CSR MISMATCH case=%s/%s allocation or upload failed (%s)\n", g.name,
                    kCsrDistName[dist], cudaGetErrorString(cudaGetLastError()));
        for (int i = 0; i < 3; ++i) csr_buffers_free(buf[i]);
        if (d_sel != nullptr) cudaFree(d_sel);
        if (d_wt != nullptr) cudaFree(d_wt);
        if (d_l2g != nullptr) cudaFree(d_l2g);
        if (st != nullptr) cudaStreamDestroy(st);
        return 1;
    }

    const CsrPath paths[3] = {kCsrSerial, kCsrParallel, kCsrPublic};
    const char *pnames[3] = {"serial", "parallel", "public"};
    for (int i = 0; i < 3; ++i) {
        const cudaError_t e = csr_execute(paths[i], g, n_chain, d_sel, d_wt, d_l2g, poison_mtab,
                                          poison_src, poison_wslot, buf[i], st);
        if (e != cudaSuccess) {
            std::printf("D0CSR MISMATCH case=%s/%s path=%s launch/readback failed: %s\n", g.name,
                        kCsrDistName[dist], pnames[i], cudaGetErrorString(e));
            ++fails;
        }
    }
    fails += csr_compare(g, n_chain, buf[0], buf[1], "serial-vs-parallel", kCmpAll, verbose);
    fails += csr_compare(g, n_chain, buf[0], buf[2], "serial-vs-public", kCmpAll, verbose);

    if (controls) {
        /* control 1: one router weight moves -> wslot must differ, the table must
         * not (wslot is the only place wt is copied to). */
        std::vector<float> wt2 = wt;
        wt2[0] += 1.0f;
        cudaError_t e = cudaMemcpyAsync(d_wt, wt2.data(), wt2.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, st);
        if (e == cudaSuccess) e = csr_execute(kCsrSerial, g, n_chain, d_sel, d_wt, d_l2g,
                                              poison_mtab, poison_src, poison_wslot, buf[2], st);
        if (e != cudaSuccess) {
            std::printf("D0CSR MISMATCH control=input-wt run failed: %s\n", cudaGetErrorString(e));
            ++fails;
        } else {
            const int wdiff = csr_compare(g, n_chain, buf[0], buf[2], "control-wt", kCmpWslot,
                                          verbose);
            const int odiff = csr_compare(g, n_chain, buf[0], buf[2], "control-wt", kCmpTable |
                                          kCmpSrc, verbose);
            if (wdiff == 0 || odiff != 0) {
                std::printf("D0CSR MISMATCH control=input-wt wslot_diff=%d other_diff=%d\n",
                            wdiff, odiff);
                ++fails;
            } else if (verbose) {
                std::printf("D0CSR ok control=input-wt (wslot moved, table identical)\n");
            }
        }
        /* control 2: one valid pair stops being local -> the table and src_row
         * must differ (this is the append order the accumulate depends on). */
        int t0 = -1, g0 = -1;
        for (int t = 0; t < g.rows && t0 < 0; ++t) {
            for (int gs = 0; gs < g.k_total; ++gs) {
                const int gid = sel[(size_t)t * g.k_total + gs];
                if (gid >= 0 && gid < g.n_expert && l2g[gid] >= 0 && l2g[gid] < g.n_local) {
                    t0 = t;
                    g0 = gs;
                    break;
                }
            }
        }
        std::vector<int> sel2 = sel;
        if (t0 >= 0) sel2[(size_t)t0 * g.k_total + g0] = 3; /* gid 3 maps to n_local+5 */
        e = cudaMemcpyAsync(d_sel, sel2.data(), sel2.size() * sizeof(int), cudaMemcpyHostToDevice,
                            st);
        if (t0 >= 0 && e == cudaSuccess)
            e = csr_execute(kCsrSerial, g, n_chain, d_sel, d_wt, d_l2g, poison_mtab, poison_src,
                            poison_wslot, buf[2], st);
        if (t0 >= 0) {
            if (e != cudaSuccess) {
                std::printf("D0CSR MISMATCH control=input-sel run failed: %s\n",
                            cudaGetErrorString(e));
                ++fails;
            } else {
                const int sdiff = csr_compare(g, n_chain, buf[0], buf[2], "control-sel",
                                              kCmpTable | kCmpSrc, verbose);
                if (sdiff == 0) {
                    std::printf("D0CSR MISMATCH control=input-sel did not change the table\n");
                    ++fails;
                } else if (verbose) {
                    std::printf("D0CSR ok control=input-sel (ids/src_row/counts moved)\n");
                }
            }
        }
        /* control 3: the comparator itself must catch a one-bit corruption of a
         * copied-back table. */
        buf[1].h_mtab[0] ^= 1;
        const int cdiff = csr_compare(g, n_chain, buf[0], buf[1], "control-cmp", kCmpTable,
                                      verbose);
        buf[1].h_mtab[0] ^= 1;
        if (cdiff == 0) {
            std::printf("D0CSR MISMATCH control=comparator did not see a one-bit flip\n");
            ++fails;
        } else if (verbose) {
            std::printf("D0CSR ok control=comparator (one-bit flip detected)\n");
        }
        fails += csr_refusals(g, n_chain, d_sel, d_wt, d_l2g, buf[0], st, verbose);
    }

    std::printf("D0CSR case=%-16s dist=%-12s k=%d n_local=%d rows=%d/%d chains=%d %s\n", g.name,
                kCsrDistName[dist], g.k_total, g.n_local, g.rows, g.rows_cap, n_chain,
                fails == 0 ? "PASS" : "FAIL");

    for (int i = 0; i < 3; ++i) csr_buffers_free(buf[i]);
    cudaFree(d_sel);
    cudaFree(d_wt);
    cudaFree(d_l2g);
    cudaStreamDestroy(st);
    return fails;
}

}  // namespace

extern "C" int ig_fp8_dev_csr_selftest(int verbose) {
    const int geoms = (int)(sizeof(kCsrGeoms) / sizeof(kCsrGeoms[0]));
    int fails = 0;
    std::printf("D0CSR selftest: geometries=%d dists=%d public_entry=%s\n", geoms, kCsrDistCount,
                csr_serial_poc() ? "serial(IG_CSR_SERIAL_POC=1)" : "parallel");
    for (int gi = 0; gi < geoms; ++gi) {
        for (int d = 0; d < kCsrDistCount; ++d)
            fails += csr_case(kCsrGeoms[gi], d, gi == 0 && d == 0, verbose != 0);
    }
    std::printf("D0CSR selftest: %s failures=%d\n", fails == 0 ? "OK" : "FAIL", fails);
    return fails;
}
