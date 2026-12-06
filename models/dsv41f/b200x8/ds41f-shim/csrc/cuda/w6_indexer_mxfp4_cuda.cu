/* w6_indexer_mxfp4_cuda.cu - device path for d41f_indexer_mxfp4_pack.
 *
 * What this file is
 * -----------------
 * The host oracle in csrc/w6_indexer_mxfp4_ops.cpp is the written definition of
 * this entry: RMSNorm (optional) -> interleaved RoPE on the trailing 64 columns
 * (optional) -> one UE8M0 exponent per 32 columns and an E2M1 cast -> two values
 * per byte, even column in the low nibble -> four scale bytes in one i32 word.
 * The oracle reuses the host `d41f_fused_transform_ref` for the norm and the
 * rope and adds only the e2m1 group and the packing. This kernel is the same
 * pipeline on the device, and it reproduces the fused_transform *oracle's*
 * expressions one by one, because that oracle -- not the exported TileLang variant -- is the
 * specification the bytes are compared against.
 *
 * Why not call the device `d41f_fused_transform`
 * ---------------------------------------------
 * Because it cannot serve this tuple. The compiled variant set
 * (csrc/cuda/w4c_fused2_cuda.cu:kTransformTuples) holds three tuples, all
 * 512-wide: the e4m3 cache store, the e4m3 norm+rope store, and
 * `norm_only_bf16_nocache` at head_dim 128 with `do_rope = 0`. The indexer pack
 * needs head_dim 128 *with* the trailing-64 interleaved rope and a bf16 output
 * at stage `transform`, and that shape has no compiled export. This is the same
 * situation `w5_kvnorm_cuda.cu:17-36` records for the kv rope, and the same
 * resolution: a kernel body that is the missing device shape of an existing
 * arithmetic, not a third definition of it.
 *
 * Every rounding point, and where it comes from
 * --------------------------------------------
 *   * RMSNorm: 8 lanes of 16 columns per 128-column row (`chunks_per_row =
 *     head_dim / 16`), even/odd ascending partial sums then `even + odd`, and a
 *     xor tree of masks 4, 2, 1 with snapshot semantics -- the oracle's
 *     `w4c_fused2_ops.cpp:1190-1222` expression for expression. `1.0f /
 *     sqrtf(ms + eps)` is correctly rounded on both sides (this file is built
 *     without fast math), which is why the result is bit-identical rather than
 *     merely close; the exported kernel's `rsqrtf` would not be;
 *   * the normalised value: `bf16(f32(x) * rstd * w)`, the two multiplies in f32
 *     and left to right, then one bf16 rounding;
 *   * RoPE: interleaved pairs (2j, 2j+1) inside [64, 128), `y0 = fma(x0, c,
 *     -(x1*s))` and `y1 = fma(x0, s, x1*c)` with `x1*s` / `x1*c` each rounded
 *     before the fma, then bf16 rounding -- the oracle's `:1244-1258`;
 *   * the amax floor: `max(amax, 6 * 2^-126)`; `exp = ceil(log2(clipped / 6))`
 *     by the oracle's own bit trick (`ue8m0_exp_scale`, `:104-109`); the bf16
 *     multiplier `((127 - exp) << 7)`, then `bf16(f32(x) * multiplier)` per
 *     column before the E2M1 conversion;
 *   * the E2M1 conversion with round-to-nearest-even, saturation at 6 and the
 *     sign of zero kept (the oracle's midpoint table and tie rule,
 *     `:123-145`);
 *   * packing: even column in the low nibble, one byte per two columns, four
 *     scale bytes little-endian in the word.
 *
 * What the launcher does not check, and who owns it
 * ------------------------------------------------
 * The shared gate `d41f_int_indexer_mxfp4_validate` is descriptor-only and runs
 * here unchanged. The *value* checks -- `positions` inside [0, seqlen_ro) and a
 * finite `x` -- stay with the oracle, exactly as csrc/d41f_abi_indexer_mxfp4.h
 * states ("a device entry's caller owns them -- the same split as
 * d41f_kv_norm_rope"). This file adds the one descriptor check the
 * fused_transform gate makes and the pack gate does not: the 16-byte alignment of `x`, which the
 * fused pipeline assumes (`csrc/cuda/w4c_fused2_cuda.cu:635-640`), so a tuple
 * the oracle accepts through the transform cannot be refused here and a tuple
 * it refuses cannot be served.
 *
 * How this file becomes the entry
 * -------------------------------
 * This TU is the ONLY definition of `d41f_indexer_mxfp4_pack` in a build that
 * compiles it; build.rs passes `-DD41F_INDEXER_MXFP4_DEVICE=1` to the C++
 * translation units when csrc/cuda/w6_indexer_mxfp4_cuda.cu is one of the
 * compiled sources, and csrc/w6_indexer_mxfp4_ops.cpp then defines the oracle
 * and the shared gate only. `d41f_indexer_mxfp4_pack_dispatch_kind` lets the
 * driver and the tests assert which body a build linked.
 *
 * Build: DS41F_WITH_CUDA_OPS=1 compiles every csrc/cuda/*.cu with nvcc and
 * `-gencode arch=compute_100a,code=sm_100a` (build.rs). This file includes no
 * TileLang export and no CUTLASS header.
 */

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_indexer.h"
#include "d41f_abi_indexer_mxfp4.h"
#include "d41f_internal.h"

namespace {

constexpr int kHeadDim = 128;
constexpr int kPackedDim = 64;
constexpr int kGroup = 32;
constexpr int kRopeDim = 64;
constexpr int kRopeHalf = kRopeDim / 2;
constexpr int kRopeOffset = kHeadDim - kRopeDim;
constexpr int kChunks = kHeadDim / 16; /* 8 norm lanes per row */
constexpr int kThreadsPerRow = kChunks;
constexpr int kThreads = 256;
constexpr int kRowsPerBlock = kThreads / kThreadsPerRow; /* 32 */
/* The layout this kernel and the oracle share, asserted rather than described:
 * two E2M1 values per byte, four 32-column groups per row, the rope on the
 * trailing 64 columns. */
static_assert(kPackedDim * 2 == kHeadDim, "two e2m1 values per packed byte");
static_assert(kChunks * 16 == kHeadDim, "eight 16-column norm lanes cover the row");
static_assert(kGroup * 4 == kHeadDim, "four 32-column scale groups cover the row");
static_assert(kRopeOffset + kRopeDim == kHeadDim, "the rope window is trailing");

/* `FP4_AMAX_MARGIN = 6 * 2^-126` = 1.5 * 2^-124 (csrc/d41f_abi_indexer_mxfp4.h:217). */
constexpr float kAmaxMargin = 0x1.8p-124f;
/* `1.0f / 6.0f`, the exact f32 the oracle's `clipped * (1.0f / E2M1_MAX)`
 * multiplies by (0x3E2AAAAB). Written as bits so a host and a device compile of
 * the constant cannot differ. */
constexpr uint32_t kInvE2m1MaxBits = 0x3E2AAAABu;

int32_t failf(int32_t code, const char *format, ...) {
    char message[320];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

int32_t launch_error(const char *entry, const char *variant) {
    const cudaError_t error = cudaGetLastError();
    if (error == cudaSuccess) {
        return D41F_OK;
    }
    return failf(D41F_ERR_BACKEND, "%s: %s launch failed: %s (%d)", entry, variant,
                 cudaGetErrorString(error), static_cast<int>(error));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

/* csrc/w6_indexer_mxfp4_ops.cpp:89-100: round to nearest even; infinities and
 * NaN keep their top half. */
__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t least_significant = (bits >> 16) & 1u;
    bits += 0x7FFFu + least_significant;
    return static_cast<uint16_t>(bits >> 16);
}

/* csrc/w6_indexer_mxfp4_ops.cpp:104-109, bit for bit: -ceil(log2(scale)). */
__device__ __forceinline__ int32_t ue8m0_exp_scale(float scale) {
    const uint32_t bits = __float_as_uint(scale);
    const uint32_t exponent = (((bits - 1u) >> 23) + 1u) - 127u;
    return -static_cast<int32_t>(exponent);
}

/* The oracle's midpoint table (`kE2m1Midpoint`, csrc/w6_indexer_mxfp4_ops.cpp:114),
 * one accessor per code. A plain array cannot live in an anonymous namespace and
 * be read from device code, and a switch keeps the exact f32 values. */
__device__ __forceinline__ float e2m1_midpoint(int code) {
    switch (code) {
        case 0:
            return 0.25f;
        case 1:
            return 0.75f;
        case 2:
            return 1.25f;
        case 3:
            return 1.75f;
        case 4:
            return 2.5f;
        case 5:
            return 3.5f;
        default:
            return 5.0f;
    }
}

/* csrc/w6_indexer_mxfp4_ops.cpp:123-145: `__nv_cvt_double_to_fp4(x, __NV_E2M1,
 * cudaRoundNearest)`, whose rule is "|x| <= 0.25 -> zero (the 0.25 midpoint is a
 * tie and code 0 is even), |x| > 6 -> saturate to 6, otherwise nearest with ties
 * to the even code, sign always kept". */
__device__ __forceinline__ uint8_t f32_to_e2m1(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint8_t sign = (bits >> 31) != 0u ? 0x8u : 0x0u;
    const float magnitude = fabsf(value);
    if (magnitude != magnitude) {
        /* Unreachable for a finite x (the oracle rejects non-finite input; a
         * finite bf16 times a power of two stays finite). Mirror the toolkit's
         * saturation rather than invent a different answer. */
        return static_cast<uint8_t>(0x7u);
    }
    if (magnitude <= e2m1_midpoint(0)) {
        return sign;
    }
    int code = 0;
    while (code < 7 && magnitude > e2m1_midpoint(code)) {
        ++code;
    }
    if (code < 7 && magnitude == e2m1_midpoint(code) && (code & 1) != 0) {
        ++code;
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(code));
}

/* One row = one (token, head) pair of 128 columns. Eight lanes own 16 columns
 * each; the norm tree and the per-group amax combine across those lanes inside
 * eight-lane segments. */
__global__ void indexer_mxfp4_pack_kernel(
    const uint16_t *__restrict__ x, int64_t x_stride0, int64_t x_stride1,
    const uint16_t *__restrict__ weight, const void *__restrict__ positions,
    bool positions_wide, const float *__restrict__ cos_sin_cache, int64_t cache_stride0,
    uint8_t *__restrict__ packed, int64_t packed_stride0, int64_t packed_stride1,
    int32_t *__restrict__ scale_words, int64_t sf_stride0, int64_t sf_stride1,
    int32_t num_heads, int32_t do_norm, int32_t do_rope, float norm_eps, int64_t rows) {
    const int lane = static_cast<int>(threadIdx.x) & (kThreadsPerRow - 1);
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock +
                        static_cast<int64_t>(threadIdx.x >> 3);
    /* The tail block has more lane segments than rows. Those segments must still
     * reach the shuffles below (a `__shfl_sync` whose mask names an exited lane is
     * undefined), so they process the last row again and skip the stores rather
     * than returning early. */
    const bool valid = row < rows;
    const int64_t work_row = valid ? row : rows - 1;
    const int64_t token = work_row / num_heads;
    const int64_t head = work_row - token * num_heads;
    const int64_t base = token * x_stride0 + head * x_stride1;
    const uint16_t *x_row = x + base;
    const int column0 = lane * 16;
    const uint32_t mask = 0xFFFFFFFFu;

    float value[16];
    uint16_t bits[16];
    for (int index = 0; index < 16; ++index) {
        bits[index] = x_row[column0 + index];
        value[index] = bf16_to_f32(bits[index]);
    }

    if (do_norm != 0) {
        /* The oracle's lane partial: even and odd squares accumulated ascending,
         * then even + odd. */
        float even = 0.0f;
        float odd = 0.0f;
        for (int index = 0; index < 16; ++index) {
            const float square = __fmul_rn(value[index], value[index]);
            if ((index & 1) == 0) {
                even = __fadd_rn(even, square);
            } else {
                odd = __fadd_rn(odd, square);
            }
        }
        float partial = __fadd_rn(even, odd);
        /* The oracle's warp xor tree, masks chunks_per_row/2 down to 1. Every lane
         * ends with the same bits, so the per-chunk rstd below is one value. */
        for (int step = kChunks / 2; step >= 1; step >>= 1) {
            const float other = __shfl_xor_sync(mask, partial, step, kChunks);
            partial = __fadd_rn(partial, other);
        }
        const float mean_square = __fdiv_rn(partial, static_cast<float>(kHeadDim));
        const float rstd =
            __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_square, norm_eps)));
        for (int index = 0; index < 16; ++index) {
            const float w = bf16_to_f32(weight[column0 + index]);
            const float normed = __fmul_rn(__fmul_rn(value[index], rstd), w);
            bits[index] = f32_to_bf16(normed);
            value[index] = bf16_to_f32(bits[index]);
        }
    }

    if (do_rope != 0 && column0 >= kRopeOffset) {
        const int64_t position = positions_wide
                                     ? static_cast<const int64_t *>(positions)[token]
                                     : static_cast<const int32_t *>(positions)[token];
        const float *cache_row = cos_sin_cache + position * cache_stride0;
        const int pair0 = (column0 - kRopeOffset) / 2; /* first pair of this chunk */
        for (int pair = 0; pair < 8; ++pair) {
            const int j = pair0 + pair;
            const float c = cache_row[j];
            const float s = cache_row[kRopeHalf + j];
            const float x0 = bf16_to_f32(bits[2 * pair]);
            const float x1 = bf16_to_f32(bits[2 * pair + 1]);
            const float y0 = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
            const float y1 = __fmaf_rn(x0, s, __fmul_rn(x1, c));
            bits[2 * pair] = f32_to_bf16(y0);
            bits[2 * pair + 1] = f32_to_bf16(y1);
            value[2 * pair] = bf16_to_f32(bits[2 * pair]);
            value[2 * pair + 1] = bf16_to_f32(bits[2 * pair + 1]);
        }
    }

    /* The group of 32 columns this lane half-owns (group = lane / 2). The amax of
     * a group is the maximum over its two lanes; the oracle's ascending max is
     * order independent for finite values, so an fmax across the pair is the same
     * number. */
    float amax = 0.0f;
    for (int index = 0; index < 16; ++index) {
        amax = fmaxf(amax, fabsf(value[index]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, kChunks));
    const float clipped = fmaxf(amax, kAmaxMargin);
    const float scaled_amax = __fmul_rn(clipped, __uint_as_float(kInvE2m1MaxBits));
    const int32_t exponent = -ue8m0_exp_scale(scaled_amax);
    const uint16_t multiplier_bits = static_cast<uint16_t>((127 - exponent) << 7);
    const float multiplier = bf16_to_f32(multiplier_bits);

    const int64_t packed_base = token * packed_stride0 + head * packed_stride1 + 8 * lane;
    uint8_t *packed_row = packed + packed_base;
    for (int pair = 0; pair < 8; ++pair) {
        const float low = bf16_to_f32(f32_to_bf16(__fmul_rn(value[2 * pair], multiplier)));
        const float high =
            bf16_to_f32(f32_to_bf16(__fmul_rn(value[2 * pair + 1], multiplier)));
        if (valid) {
            packed_row[pair] = static_cast<uint8_t>(
                f32_to_e2m1(low) | static_cast<uint8_t>(f32_to_e2m1(high) << 4));
        }
    }

    /* One i32 word holds the four groups' UE8M0 bytes, group g in byte g. Lanes
     * 0, 2, 4 and 6 hold groups 0..3 after the pair maximum; every lane takes part
     * in the gather and lane 0 writes the word. */
    int32_t group_exponent[4];
    for (int group = 0; group < 4; ++group) {
        group_exponent[group] = __shfl_sync(mask, exponent, 2 * group, kChunks);
    }
    if (lane == 0 && valid) {
        uint32_t word = 0u;
        for (int group = 0; group < 4; ++group) {
            word |= static_cast<uint32_t>(group_exponent[group] + 127)
                    << static_cast<uint32_t>(8 * group);
        }
        scale_words[token * sf_stride0 + head * sf_stride1] = static_cast<int32_t>(word);
    }
}

}  // namespace

/* Which body this build linked: 0 = host oracle, 1 = this launcher. */
extern "C" int32_t d41f_indexer_mxfp4_pack_dispatch_kind(void) { return 1; }

extern "C" int32_t d41f_indexer_mxfp4_pack(const d41f_indexer_mxfp4_args *args,
                                          void *stream) {
    constexpr const char *entry = "d41f_indexer_mxfp4_pack";
    d41f_indexer_mxfp4_geometry geometry{};
    int32_t rc = d41f_int_indexer_mxfp4_validate(args, &geometry);
    if (rc != D41F_OK) {
        return rc;
    }
    /* The fused_transform gate's alignment assumption, restated where this entry can
     * enforce it: the oracle's norm and rope run through that gate, so a caller
     * whose x is misaligned is refused on both sides. */
    if (reinterpret_cast<uintptr_t>(args->x->data) % 16u != 0u) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: x base pointer is not 16-byte aligned "
                     "(csrc/w4c_fused2_cuda.cu:635-640, the pipeline this entry reuses)",
                     entry);
    }
    if (geometry.n > INT32_MAX / (geometry.num_heads > 0 ? geometry.num_heads : 1)) {
        return failf(D41F_ERR_SHAPE, "%s: %lld tokens x %lld heads exceeds i32 rows", entry,
                     static_cast<long long>(geometry.n),
                     static_cast<long long>(geometry.num_heads));
    }
    /* The layout this kernel writes: one i32 word per 128-column row. The gate
     * derives it from the pinned head_dim, so this is a restatement, not a new
     * rule -- the sort of rank/shape assumption the port has paid for when it was
     * left to the caller. */
    if (geometry.scale_words != 1 || geometry.groups != 4) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: geometry has %lld scale words and %lld groups; "
                     "this launcher packs four UE8M0 bytes per 128-column row", entry,
                     static_cast<long long>(geometry.scale_words),
                     static_cast<long long>(geometry.groups));
    }
    const int64_t rows = geometry.n * geometry.num_heads;
    const bool positions_wide = args->do_rope != 0 && args->positions->dtype == D41F_DTYPE_U8;

    const auto *x = static_cast<const uint16_t *>(args->x->data);
    const auto *weight =
        args->do_norm != 0 ? static_cast<const uint16_t *>(args->weight->data) : nullptr;
    const void *positions = args->do_rope != 0 ? args->positions->data : nullptr;
    const auto *cache = args->do_rope != 0
                            ? static_cast<const float *>(args->cos_sin_cache->data)
                            : nullptr;
    const int64_t cache_stride0 = args->do_rope != 0 ? args->cos_sin_cache->stride[0] : 0;
    auto *packed = static_cast<uint8_t *>(args->out_packed->data);
    auto *scale_words = static_cast<int32_t *>(args->out_sf->data);

    (void)cudaGetLastError();
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const unsigned grid = static_cast<unsigned>((rows + kRowsPerBlock - 1) / kRowsPerBlock);
    indexer_mxfp4_pack_kernel<<<grid, kThreads, 0, cuda_stream>>>(
        x, args->x->stride[0], args->x->stride[1], weight, positions, positions_wide, cache,
        cache_stride0, packed, args->out_packed->stride[0], args->out_packed->stride[1],
        scale_words, args->out_sf->stride[0], args->out_sf->stride[1], args->num_heads,
        args->do_norm, args->do_rope, args->norm_eps, rows);
    return launch_error(entry, "pack");
}
