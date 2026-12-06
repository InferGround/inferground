/* R9 opt-in: DS41F_INDEXER_NATIVE_BF16=1 migrates the fixed DeepInfer
 * DeepGEMM sparse scorer's BF16 epilogue (sm100_sparse_mqa_logits.cuh:605-625,
 * SHA256 af05828b6808909115cfbf2c933752daa3c285b1469b3e9a01471fdb2889bed0).
 * Copyright (c) 2025 DeepSeek; MIT, vendor/DeepGEMM/LICENSE.
 * It uses raw BF16 weights, BF16 ReLU narrowing, two BF16x2 FMA chains and
 * the native two-step BF16 add. The existing FP64 dot is retained, then
 * explicitly narrowed to FP32: actual L24 dots were proven exact in FP32,
 * but arbitrary exponent ranges are not claimed identical to native MMA.
 * Unset/empty/0 keeps the legacy oracle arithmetic documented below. The
 * test-only FP64 totals entry also remains on that legacy instantiation.
 */

/* w6_indexer_cuda.cu - device path for d41f_indexer (the sparse indexer).
 *
 * What this file is
 * -----------------
 * The host oracle in csrc/w6_indexer_ops.cpp is the written definition of this
 * entry's arithmetic, and it stays. This translation unit is the second
 * implementation of that one arithmetic, on the device, and its acceptance is
 * bit equality with the oracle on the same operands -- not a tolerance. The
 * argument for why bit equality is achievable is in the comments below, one
 * rounding point at a time; `ds41f-cli/tests/indexer_parity.rs` measures it.
 *
 * The four pieces the port's own notes name, in the oracle's order
 * ----------------------------------------------------------------
 *   1. per (query row, key column): dot_h = sum_d dequant(q)*dequant(k) for the
 *      32 heads, accumulated in double over d ascending;
 *   2. the rectified weighted sum: relu(dot_h) * scaled_weight_h, accumulated in
 *      double over h ascending, then rounded once to f32 and once to bf16;
 *   3. top-k over the row's bf16 scores, ties broken by the lower column;
 *   4. output sorted ascending with the tail padded by -1.
 *
 * Why the double accumulation is not a performance mistake
 * -------------------------------------------------------
 * The oracle accumulates in double (`w6_indexer_ops.cpp:296-311`), so the exact
 * result is defined by a sequence of IEEE-754 double roundings, and any f32 or
 * tensor-core body would disagree in the last bits by construction. Correctness
 * here is the whole point of the item (a captured graph whose selection differs
 * from the reference's is worse than an uncaptured one), so the kernel reproduces
 * the oracle's sequence instead of approximating it.
 *
 * The cost of that choice is 32 * 128 double FMAs per (row, column) and 8
 * indexer layers per token, and how the work is mapped decides whether that cost
 * is microseconds or milliseconds: one thread per column put the whole 4096-deep
 * chain on 3 SMs and measured 221.7 us per launch, while the warp-per-column
 * mapping described above the score kernel runs the same arithmetic with the
 * chain cut to 128 links and 66 blocks in flight.
 *
 * The row reads were the next cost. Each lane read its own q row and the
 * column's k row one byte at a time, and a byte-granular request from thirty-two
 * lanes whose rows are 64 bytes apart touches one 32-byte sector per lane for one
 * byte used, so the kernel spent its slots on a memory pipeline that moved 32
 * times the bytes it consumed. Both rows are now read as 16-byte uint4 loads (see
 * the note beside the dot loop). That is a change of width only: the packed
 * layout, the nibble order, the two reduction orders, the masks and the 'totals'
 * write are untouched.
 *
 * Every rounding point, and how it is kept identical
 * -------------------------------------------------
 *   * dequantised operands: e2m1 table value * 2^(byte-127) in f32. Both factors
 *     are exact (the table is {0, .5, 1, 1.5, 2, 3, 4, 6}, the scale a power of
 *     two), so the product is the same f32 bit pattern on both sides, including
 *     the overflow-to-inf case for a 2^127 scale;
 *   * the dot: `__fma_rn(q, k, dot)`, in the oracle's d-ascending order. The
 *     fusion is bit-identical to the oracle's `dot += q * k`: both factors are
 *     f32, so the product needs at most 48 of a double's 53 significand bits and
 *     is exact, and the fused form rounds the same single addition the two-step
 *     form rounds. It costs one FP64 instruction instead of two, which halves the
 *     loop's FP64 count;
 *   * the weighted sum: `__dadd_rn(total, __dmul_rn(positive, weight))`, two
 *     roundings, h-ascending. It must stay unfused, because `positive` is a full
 *     double: its product with the weight is inexact, and an FMA would round once
 *     where the oracle rounds twice;
 *   * the folded weight: `(w * softmax_scale) * head_scale` in f32, each step
 *     rounded, then rounded to bf16 and widened back -- the oracle re-rounds to
 *     bf16 because the bf16 weight is DeepGEMM's operand, and the kernel keeps
 *     that round trip;
 *   * the per-head term: relu is `dot > 0 ? dot : 0` on the double before the
 *     multiply (the oracle's order);
 *   * the score: one `cvt.rn.f32.f64` of the double total, then the oracle's
 *     integer bf16 rounding formula (`float_to_bf16_bits`, :138-147), which
 *     truncates infinities and NaNs instead of rounding them;
 *   * ranking: over the bf16 values, ties to the lower column (the oracle's
 *     stable sort with an explicit index tie-break), then ascending output. Any
 *     exact k-smallest selection produces the same set, so a radix select on the
 *     16-bit sortable key is faithful; the ascending emission is a compaction
 *     over the columns, which is why no sort appears on this side.
 *
 * What the launcher does not check, and who owns it
 * ------------------------------------------------
 * The shared gate `d41f_int_indexer_validate` is descriptor-only and runs here
 * unchanged, so the production tuple (top_k 512, the pinned scale pair, ranks,
 * dtypes, extents, strides) is enforced before the first launch. The gate's
 * *value* checks -- `0 <= start <= end <= s_kv`, finite weights, a UE8M0 0xFF
 * scale -- cannot run on a device entry: it cannot read device memory on the
 * host (the SIGSEGV recorded at csrc/w5_kvnorm_ops.cpp:15-19). They stay in the
 * oracle, and the caller owns them, exactly the oracle/caller split the pack
 * header states. A bad range is additionally clamped inside the kernel so that a
 * caller's mistake cannot read past a buffer; the oracle still names it.
 *
 * How this file becomes the entry
 * -------------------------------
 * This TU is the ONLY definition of `d41f_indexer` in a build that compiles it.
 * build.rs passes `-DD41F_INDEXER_DEVICE=1` to the C++ translation units when
 * csrc/cuda/w6_indexer_cuda.cu is one of the compiled sources, and
 * csrc/w6_indexer_ops.cpp then defines the oracle and the shared gate only.
 * Without that split the archive would hold a weak host body and this launcher,
 * and GNU ld resolves a symbol by the first archive member that defines it --
 * the defect that put the Engram oracle in a device build and killed the
 * process with SIGSEGV (csrc/cuda/w6_engram_cuda.cu:36-48).
 * `d41f_indexer_dispatch_kind` lets the driver and the tests assert which body
 * a build actually linked, because a host oracle used on device buffers fails
 * as a crash, not as a return code.
 *
 * Build: DS41F_WITH_CUDA_OPS=1 compiles every csrc/cuda/*.cu with nvcc and
 * `-gencode arch=compute_100a,code=sm_100a` (build.rs). This file includes no
 * TileLang export and no CUTLASS header.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "d41f_abi.h"
#include "d41f_abi_indexer.h"
#include "d41f_internal.h"

namespace {

/* --- geometry the header pins ------------------------------------------- */

constexpr int kHeads = D41F_INDEXER_NUM_HEADS;      /* 32 */
constexpr int kHeadDim = D41F_INDEXER_HEAD_DIM;     /* 128 */
constexpr int kPackedDim = D41F_INDEXER_PACKED_DIM; /* 64 */
constexpr int kSfBlocks = D41F_INDEXER_SF_BLOCKS;   /* 4 */
constexpr uint16_t kNegInfBits = 0xFF80u;
constexpr int kThreads = 256;
/* One warp per column: a 256-thread block carries eight columns, so the score
 * grid is ceil(s_kv / 8) blocks wide instead of ceil(s_kv / 256). */
constexpr int kColumnsPerBlock = 8;
/* The shuffle mask of a fully active warp. Both reductions in the score kernel
 * are indexed gathers from lane h, so every lane must execute every shuffle. */
constexpr unsigned kWarpMask = 0xFFFFFFFFu;
constexpr int kBins = 256;
/* The row geometry the score kernel walks, asserted rather than described. */
static_assert(kPackedDim * 2 == kHeadDim, "two e2m1 values per packed byte");
static_assert(kSfBlocks * 32 == kHeadDim, "one UE8M0 scale per 32 columns");
static_assert(kColumnsPerBlock * 32 == kThreads, "one lane per head, one warp per column");
static_assert(kHeads == 32, "a warp covers the head dimension exactly");
/* The vector row loads: 16 packed bytes is one UE8M0 block and one uint4, so a
 * 64-byte lane row is four of them and the loads cannot straddle a block. */
static_assert(kSfBlocks * 16 == kPackedDim, "one uint4 covers one block's packed bytes");
static_assert(kPackedDim % 16 == 0, "a lane's row is a whole number of uint4 loads");

/* --- error channel, same shape as the other launchers ------------------- */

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

/* --- the oracle's scalar definitions, in device code -------------------- */

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

/* csrc/w6_indexer_ops.cpp:138-147, expression for expression: round to nearest
 * even, and truncate infinities/NaN instead of rounding them (the bias would
 * carry a NaN into an infinity). */
__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t least_significant = (bits >> 16) & 1u;
    bits += 0x7FFFu + least_significant;
    return static_cast<uint16_t>(bits >> 16);
}

/* The eight E2M1 magnitudes as half-steps: {0, .5, 1, 1.5, 2, 3, 4, 6} / 0.5 =
 * {0, 1, 2, 3, 4, 6, 8, 12}, one nibble per code. Exact by construction, and it
 * avoids a local-memory table lookup. */
__device__ __forceinline__ float e2m1_value(uint8_t code) {
    const uint64_t packed_half_steps = 0xC8643210ull;
    const uint32_t half_steps =
        static_cast<uint32_t>((packed_half_steps >> (4 * (code & 0x7u))) & 0xFull);
    const float magnitude = static_cast<float>(half_steps) * 0.5f;
    return (code & 0x8u) != 0u ? -magnitude : magnitude;
}

/* 2^(byte - 127), exact for the whole range the entry accepts. Byte 0 is the
 * subnormal 2^-127 (bits 0x00400000); every other byte is a normal power of two
 * whose exponent field is the byte itself. Byte 255 is UE8M0 NaN and is a value
 * rejection the oracle owns; it decodes to a finite 2^128 here rather than to a
 * trap, so a caller's mistake cannot corrupt the launch. */
__device__ __forceinline__ float ue8m0_value(uint8_t byte) {
    return __uint_as_float(byte == 0u ? 0x00400000u : (static_cast<uint32_t>(byte) << 23));
}

/* Ascending order on this key is **descending** order on the score, which is the
 * order the selection ranks in (best first). The IEEE-order map on bf16 bits is
 * `ascending = flip the sign bit for positives, invert everything for negatives`;
 * the selection needs the opposite end, so the key is its complement. Getting the
 * direction wrong is silent whenever a row's candidate count equals `top_k`, which
 * is why the parity harness carries a case that crosses the cutoff.
 *
 * Both zeros map to one key, because the oracle ranks with `!=` on floats, where
 * -0.0 == +0.0 and the tie rule (lower column) applies. Reaching a score of -0.0
 * needs the accumulator to start at -0.0, which IEEE addition prevents, so this
 * is a canonicalisation rather than a live case - but a key that ranked -0.0
 * apart from +0.0 would silently pick a different column. */
__device__ __forceinline__ uint32_t sortable_key(uint16_t bits) {
    if ((bits & 0x7FFFu) == 0u) {
        return 0x7FFFu;
    }
    const uint32_t ascending = (bits & 0x8000u) != 0u
                                   ? static_cast<uint32_t>(static_cast<uint16_t>(~bits))
                                   : static_cast<uint32_t>(bits | 0x8000u);
    return 0xFFFFu - ascending;
}

/* --- what the vector row loads require ---------------------------------- */

/* The score kernel reads both packed rows as uint4, so every address it forms
 * must be 16-byte aligned. A lane's q row starts at
 * `q + row * q_stride0 + lane * 64` and the column's k row at
 * `k + column * k_stride0`; the head and column offsets are 64-byte
 * multiples, so the base pointers and the two row strides are the only degrees of
 * freedom left. The shared gate is descriptor-only and states a lower bound on
 * each row stride, not its alignment, and a misaligned 16-byte load is a fault
 * rather than a rounding difference, so it is refused here -- the one descriptor
 * check this file adds, in the shape the pack entry makes for its 16-byte input
 * (csrc/cuda/w6_indexer_mxfp4_cuda.cu:348-352). The pinned layouts cannot
 * produce it (q_stride0 2048, k_stride0 64) and every buffer in the walk is a
 * pool block or a cudaMalloc allocation, so the check is here to answer a caller
 * who breaks either assumption with a message instead of a device fault. */
int32_t require_packed_row_alignment(const char *entry, const d41f_indexer_args *args) {
    const bool aligned = reinterpret_cast<uintptr_t>(args->q->data) % 16u == 0u &&
                         reinterpret_cast<uintptr_t>(args->k->data) % 16u == 0u &&
                         static_cast<uint64_t>(args->q->stride[0]) % 16u == 0u &&
                         static_cast<uint64_t>(args->k->stride[0]) % 16u == 0u;
    if (!aligned) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: the q and k base pointers and row strides must all be 16-byte "
                     "aligned: the packed rows are read as uint4", entry);
    }
    return D41F_OK;
}

/* --- 1 + 2: the score matrix ------------------------------------------- */

/* One warp per (row, column), lane h owning head h. The arithmetic is the
 * one-thread-per-column kernel's, expression for expression; only the mapping of
 * threads to work changed, and that mapping is what was costing the launch.
 *
 * Why the mapping moved
 * ---------------------
 * The one-thread-per-column form ran all 32 heads x 128 dims = 4096 chained FP64
 * operations in a single thread, and ceil(528 / 256) = 3 blocks carried a row on
 * 3 of 148 SMs. Halving its FP64 instruction count (the committed __fma_rn form)
 * moved the kernel by 5%, which is what a latency-bound kernel does: the chain
 * and the occupancy were the limits, not the issue rate. Giving the head
 * dimension to the lanes cuts the chain to one head's 128 links and runs the 32
 * heads of a column at once, and eight columns per block put 66 blocks on 66 SMs
 * where 3 used to sit.
 *
 * The two reductions keep their orders
 * ------------------------------------
 *   * the dot is ONE ascending-d chain from +0.0 on the lane that owns the head,
 *     one rounding per term, in the committed fused form (see the note in the
 *     loop: both factors are f32, so the product is exact and __fma_rn rounds
 *     the same single addition the oracle's two-step form rounds);
 *   * the weighted sum is ONE ascending-h chain from +0.0 on lane 0, the multiply
 *     and the add kept separate, relu applied to the gathered double before the
 *     multiply. The gather is __shfl_sync(kWarpMask, x, h) and nothing else: a
 *     chain that reads lane h is by construction not a butterfly, so no
 *     __shfl_down_sync and no __shfl_xor_sync appears in either reduction;
 *   * column and the [start, end) predicate are uniform across a warp (they
 *     depend on blockIdx, the warp id and the row), so a warp either returns
 *     before its first shuffle or executes every shuffle with all 32 lanes
 *     active: no lane ever waits on a partner that has already exited. For the
 *     same reason the accumulation is a select on lane 0 rather than a branch
 *     around the FP64 pair, because a branch on a loop-invariant condition is a
 *     candidate for loop unswitching, and unswitched code would put the
 *     __shfl_sync under a divergent predicate.
 *
 * 'totals' is the test-only accumulator observation: when it is not null the
 * pre-rounding double is stored beside the score, which is what
 * 'd41f_indexer_score_totals' (bottom of this file) hands the parity test. Every
 * production launch passes null, so the production instantiation differs from
 * the probe by one never-taken branch, not by an operation. A column outside
 * [start, end) writes kNegInfBits to the score and nothing at all to 'totals'. */
// Exact SM100 conversion from DeepGEMM ptx/utils.cuh, with its MIT notice above.
__device__ nv_bfloat162 native_relu_bf16_pair(float x, float y) {
    uint32_t packed;
    asm volatile("cvt.rn.relu.bf16x2.f32 %0, %1, %2;\n"
                 : "=r"(packed) : "f"(y), "f"(x));
    return *reinterpret_cast<const nv_bfloat162 *>(&packed);
}

template <bool NativeBf16>
__global__ void indexer_scores_kernel(const uint8_t *__restrict__ q,
                                      const int32_t *__restrict__ q_sf,
                                      const uint8_t *__restrict__ k,
                                      const int32_t *__restrict__ k_sf,
                                      const uint16_t *__restrict__ weights,
                                      const int32_t *__restrict__ starts,
                                      const int32_t *__restrict__ ends,
                                      uint16_t *__restrict__ scores,
                                      double *__restrict__ totals, int32_t s_kv,
                                      int64_t q_stride0, int64_t q_sf_stride0,
                                      int64_t k_stride0, int64_t k_sf_stride0,
                                      int64_t weights_stride0, int64_t scores_stride0,
                                      float softmax_scale, float head_scale) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int64_t row = blockIdx.y;
    const int64_t column = static_cast<int64_t>(blockIdx.x) * kColumnsPerBlock + warp;
    if (column >= s_kv) {
        /* A whole warp leaves together: the column is uniform across the lane,
         * and this is the last point at which leaving is free of a shuffle. */
        return;
    }
    int32_t start = starts[row];
    int32_t end = ends[row];
    if (start < 0) {
        start = 0;
    }
    if (end > s_kv) {
        end = s_kv;
    }
    const bool live = column >= start && column < end;
    uint16_t bits = kNegInfBits;
    double total = 0.0;
    if (live) {
        const uint32_t k_scale_word = static_cast<uint32_t>(k_sf[column * k_sf_stride0]);
        const uint32_t q_scale_word = static_cast<uint32_t>(q_sf[row * q_sf_stride0 + lane]);
        const int64_t k_base = column * k_stride0;
        /* The column's k row is 64 packed bytes that every head shares, so all 32
         * lanes read the same bytes; the q row is this lane's own head. */
        const uint8_t *const k_row = k + k_base;
        const uint8_t *const q_row =
            q + row * q_stride0 + static_cast<int64_t>(lane) * kPackedDim;
        /* The bf16 weight the DeepGEMM kernel reads: fold the two published
         * scales in f32, then round back to bf16 and widen. */
        const float raw = bf16_to_f32(weights[row * weights_stride0 + lane]);
        const float step_one = __fmul_rn(raw, softmax_scale);
        const float scaled = __fmul_rn(step_one, head_scale);
        const float weight = NativeBf16 ? raw : bf16_to_f32(f32_to_bf16(scaled));

        /* Both rows are read 16 bytes at a time. One uint4 covers exactly one
         * 32-dim block's packed bytes -- the same 16 bytes one UE8M0 scale byte
         * scales -- so the block loop still walks d ascending and the nibble order
         * is untouched: word m of a block holds bytes 16b + 4m .. 16b + 4m + 3
         * little-endian, and inside a byte dim 2i is the low nibble and dim 2i + 1
         * the high nibble, exactly as before. Only how the bytes reach the register
         * changed, never which nibble belongs to which dimension.
         *
         * The q row is this lane's own head (64 bytes, four uint4 across the four
         * blocks) and the k row is the column's, identical in all 32 lanes. Every
         * lane consumes all 64 bytes of the k row -- the dot runs over all 128 dims,
         * not over a per-head slice -- so the k row is loaded by every lane rather
         * than loaded once and shuffled: a uint4 read of one address across a warp
         * is a single broadcast transaction on the read-only path, which is 4
         * instructions where distributing the same 16 words with __shfl_sync would
         * be 16, with no shuffle latency and no lane waiting on a partner. */
        const uint4 *const q_row4 = reinterpret_cast<const uint4 *>(q_row);
        const uint4 *const k_row4 = reinterpret_cast<const uint4 *>(k_row);
        double dot = 0.0;
#pragma unroll 1
        for (int block = 0; block < kSfBlocks; ++block) {
            const uint8_t q_byte = static_cast<uint8_t>((q_scale_word >> (8 * block)) & 0xFFu);
            const uint8_t k_byte = static_cast<uint8_t>((k_scale_word >> (8 * block)) & 0xFFu);
            const float q_scale = ue8m0_value(q_byte);
            const float k_scale = ue8m0_value(k_byte);
            /* Two 16-byte requests per block, both in flight before the first
             * nibble is decoded. */
            const uint4 q_pack = q_row4[block];
            const uint4 k_pack = k_row4[block];
            const uint32_t q_words[4] = {q_pack.x, q_pack.y, q_pack.z, q_pack.w};
            const uint32_t k_words[4] = {k_pack.x, k_pack.y, k_pack.z, k_pack.w};
            /* 16 packed bytes, 32 dims, low nibble then high nibble, d ascending:
             * the same 32 terms in the same order the byte-at-a-time walk made. */
#pragma unroll
            for (int word = 0; word < 4; ++word) {
#pragma unroll
                for (int byte = 0; byte < 4; ++byte) {
                    const uint8_t q_packed =
                        static_cast<uint8_t>((q_words[word] >> (8 * byte)) & 0xFFu);
                    const uint8_t k_packed =
                        static_cast<uint8_t>((k_words[word] >> (8 * byte)) & 0xFFu);
                    const float q_low =
                        __fmul_rn(e2m1_value(static_cast<uint8_t>(q_packed & 0x0Fu)), q_scale);
                    const float k_low =
                        __fmul_rn(e2m1_value(static_cast<uint8_t>(k_packed & 0x0Fu)), k_scale);
                    /* Fused, and bit-identical to the oracle's two-step form for
                     * every input: both factors are f32 with 24-bit significands, so
                     * their product needs at most 48 bits of a double's 53 and is
                     * EXACT. __fma_rn(a, b, dot) rounds the single addition
                     * dot + a * b, which is the value __dadd_rn(dot, __dmul_rn(a, b))
                     * rounds, because the inner product rounds nothing. The weighted
                     * sum below stays unfused: 'positive' is a full double, so its
                     * product with the weight is inexact and fusing it would round
                     * once where the oracle rounds twice. */
                    dot = __fma_rn(static_cast<double>(q_low), static_cast<double>(k_low), dot);
                    const float q_high =
                        __fmul_rn(e2m1_value(static_cast<uint8_t>(q_packed >> 4)), q_scale);
                    const float k_high =
                        __fmul_rn(e2m1_value(static_cast<uint8_t>(k_packed >> 4)), k_scale);
                    dot = __fma_rn(static_cast<double>(q_high), static_cast<double>(k_high), dot);
                }
            }
        }
        if constexpr (NativeBf16) {
            // Keep every lane active for each gather; only lane zero stores.
            // Heads 0/1 and 2/3 advance distinct pairs, exactly as upstream.
            auto sum_0 = __floats2bfloat162_rn(0.0f, 0.0f);
            auto sum_1 = __floats2bfloat162_rn(0.0f, 0.0f);
            const float native_dot = __double2float_rn(dot);
#pragma unroll
            for (int head = 0; head < kHeads; head += 4) {
                const float d0 = __shfl_sync(kWarpMask, native_dot, head);
                const float d1 = __shfl_sync(kWarpMask, native_dot, head + 1);
                const float d2 = __shfl_sync(kWarpMask, native_dot, head + 2);
                const float d3 = __shfl_sync(kWarpMask, native_dot, head + 3);
                const auto w0 = __floats2bfloat162_rn(
                    __shfl_sync(kWarpMask, weight, head),
                    __shfl_sync(kWarpMask, weight, head + 1));
                const auto w1 = __floats2bfloat162_rn(
                    __shfl_sync(kWarpMask, weight, head + 2),
                    __shfl_sync(kWarpMask, weight, head + 3));
                sum_0 = __hfma2(native_relu_bf16_pair(d0, d1), w0, sum_0);
                sum_1 = __hfma2(native_relu_bf16_pair(d2, d3), w1, sum_1);
            }
            const auto sum = __hadd2_rn(sum_0, sum_1);
            bits = __bfloat16_as_ushort(__hadd_rn(sum.x, sum.y));
        } else {
            /* h ascending from +0.0, one multiply and one add per term, the pair
             * explicitly rounded so it cannot contract into an FMA. Every lane runs
             * the shuffles (the mask may name only threads that execute them); the
             * chain is kept on lane 0 alone. */
            for (int head = 0; head < kHeads; ++head) {
                const double gathered_dot = __shfl_sync(kWarpMask, dot, head);
                const float gathered_weight = __shfl_sync(kWarpMask, weight, head);
                const double positive = gathered_dot > 0.0 ? gathered_dot : 0.0;
                const double term = __dadd_rn(
                    total, __dmul_rn(positive, static_cast<double>(gathered_weight)));
                total = lane == 0 ? term : total;
            }
            bits = f32_to_bf16(static_cast<float>(total));
        }
    }
    if (lane == 0) {
        scores[row * scores_stride0 + column] = bits;
        /* The probe records a live column only, which is what lets the range gate
         * assert that a masked column was never accumulated. */
        if (totals != nullptr && live) {
            totals[row * scores_stride0 + column] = total;
        }
    }
}

/* --- 3 + 4: selection and the ascending, -1-padded output -------------- */

/* One block per query row. Two optional histogram passes over the row's
 * candidates, then one ascending walk that emits the selected columns in order
 * and pads the tail.
 *
 * The cut is a 17-bit value: `cut = (high << 8) | low`, and a candidate is
 * selected when `key < cut`, or when `key == cut` and fewer than `extra` ties
 * have been emitted. `cut = (high + 1) << 8` (with `extra = 0`) means "take the
 * whole high bucket", which is how the two boundary cases are expressed without
 * a second rule. */
__global__ void indexer_select_kernel(const uint16_t *__restrict__ scores,
                                      const int32_t *__restrict__ starts,
                                      const int32_t *__restrict__ ends,
                                      int32_t *__restrict__ topk, int32_t s_kv,
                                      int64_t scores_stride0, int64_t topk_stride0,
                                      int32_t top_k) {
    const int64_t row = blockIdx.x;
    const uint16_t *row_scores = scores + row * scores_stride0;
    int32_t *out = topk + row * topk_stride0;

    __shared__ uint32_t bins[kBins];
    __shared__ int32_t shared_start;
    __shared__ int32_t shared_end;
    __shared__ int32_t shared_keep;
    __shared__ uint32_t shared_cut;
    __shared__ int32_t shared_extra;
    __shared__ int32_t shared_high;
    __shared__ int32_t shared_need;

    if (threadIdx.x == 0) {
        int32_t start = starts[row];
        int32_t end = ends[row];
        if (start < 0) {
            start = 0;
        }
        if (end > s_kv) {
            end = s_kv;
        }
        if (end < start) {
            end = start;
        }
        const int32_t candidates = end - start;
        shared_start = start;
        shared_end = end;
        shared_keep = candidates < top_k ? candidates : top_k;
    }
    __syncthreads();

    if (shared_keep <= 0) {
        if (threadIdx.x == 0) {
            for (int32_t slot = 0; slot < top_k; ++slot) {
                out[slot] = -1;
            }
        }
        return;
    }

    /* Pass 1: histogram the high byte of the key over the valid range. */
    for (int32_t index = threadIdx.x; index < kBins; index += blockDim.x) {
        bins[index] = 0u;
    }
    __syncthreads();
    for (int32_t column = shared_start + static_cast<int32_t>(threadIdx.x);
         column < shared_end; column += static_cast<int32_t>(blockDim.x)) {
        atomicAdd(&bins[sortable_key(row_scores[column]) >> 8], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t cumulative = 0;
        /* `kBins` means "the walk never crossed keep", which cannot happen while the
         * histogram covers every candidate: it would select everything below. */
        int32_t high = kBins - 1;
        int32_t need = 0;
        for (int32_t bucket = 0; bucket < kBins; ++bucket) {
            const int32_t count = static_cast<int32_t>(bins[bucket]);
            if (cumulative + count >= shared_keep) {
                high = bucket;
                need = shared_keep - cumulative;
                break;
            }
            cumulative += count;
        }
        shared_high = high;
        shared_need = need;
        if (need == static_cast<int32_t>(bins[high])) {
            /* The whole high bucket fits: the cut moves past it. */
            shared_cut = static_cast<uint32_t>(high + 1) << 8;
            shared_extra = 0;
        } else {
            shared_cut = 0u;
            shared_extra = -1;
        }
    }
    __syncthreads();

    if (shared_extra < 0) {
        /* Pass 2: the low byte inside the boundary high bucket. */
        for (int32_t index = threadIdx.x; index < kBins; index += blockDim.x) {
            bins[index] = 0u;
        }
        __syncthreads();
        for (int32_t column = shared_start + static_cast<int32_t>(threadIdx.x);
             column < shared_end; column += static_cast<int32_t>(blockDim.x)) {
            const uint32_t key = sortable_key(row_scores[column]);
            if (static_cast<int32_t>(key >> 8) == shared_high) {
                atomicAdd(&bins[key & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int32_t need = shared_need;
            int32_t cumulative = 0;
            int32_t low = kBins - 1;
            int32_t remaining = need;
            for (int32_t bucket = 0; bucket < kBins; ++bucket) {
                const int32_t count = static_cast<int32_t>(bins[bucket]);
                if (cumulative + count >= need) {
                    low = bucket;
                    remaining = need - cumulative;
                    break;
                }
                cumulative += count;
            }
            const uint32_t base =
                (static_cast<uint32_t>(shared_high) << 8) | static_cast<uint32_t>(low);
            if (remaining == static_cast<int32_t>(bins[low])) {
                /* Every tie at this exact key is taken: move the cut past them. */
                shared_cut = base + 1u;
                shared_extra = 0;
            } else {
                shared_cut = base;
                shared_extra = remaining;
            }
        }
        __syncthreads();
    }

    /* Emit ascending. Walking the columns in ascending order and taking the ties
     * at the cut in that order is exactly the oracle's "ties to the lower
     * column" rule, and it also produces the ascending output, so no sort runs
     * here. */
    if (threadIdx.x == 0) {
        const uint32_t cut = shared_cut;
        int32_t extra = shared_extra;
        int32_t slot = 0;
        for (int32_t column = shared_start; column < shared_end && slot < top_k; ++column) {
            const uint32_t key = sortable_key(row_scores[column]);
            if (key < cut) {
                out[slot++] = column;
            } else if (key == cut && extra > 0) {
                out[slot++] = column;
                --extra;
            }
        }
        while (slot < top_k) {
            out[slot++] = -1;
        }
    }
}

}  // namespace

/* Which body this build linked: 0 = host oracle, 1 = this launcher. A device
 * build must answer 1; the host-only build answers 0. */
extern "C" int32_t d41f_indexer_dispatch_kind(void) { return 1; }

extern "C" int32_t d41f_indexer(const d41f_indexer_args *args, void *stream) {
    constexpr const char *entry = "d41f_indexer";
    d41f_indexer_geometry geometry{};
    /* The shared gate: descriptor-only, and identical to the oracle's, so the
     * production tuple (top_k 512, the pinned scales, ranks, extents, strides)
     * is enforced before anything is written. */
    int32_t rc = d41f_int_indexer_validate(args, 0, &geometry);
    if (rc != D41F_OK) {
        return rc;
    }
    if (geometry.s_q > 65535) {
        return failf(D41F_ERR_SHAPE, "%s: s_q is %lld, this launcher's grid maps rows to "
                     "blockIdx.y and is limited to 65535", entry,
                     static_cast<long long>(geometry.s_q));
    }
    if (geometry.s_kv > INT32_MAX) {
        return failf(D41F_ERR_SHAPE, "%s: s_kv is %lld, this launcher counts columns in i32",
                     entry, static_cast<long long>(geometry.s_kv));
    }
    rc = require_packed_row_alignment(entry, args);
    if (rc != D41F_OK) {
        return rc;
    }

    // Validate the experimental switch before allocating or writing outputs.
    const char *const mode = std::getenv("DS41F_INDEXER_NATIVE_BF16");
    const bool native_bf16 = mode != nullptr && std::strcmp(mode, "1") == 0;
    if (mode != nullptr && mode[0] != '\0' && std::strcmp(mode, "0") != 0 && !native_bf16) {
        return failf(D41F_ERR_INVALID, "%s: DS41F_INDEXER_NATIVE_BF16 must be 0 or 1", entry);
    }

    const auto *q = static_cast<const uint8_t *>(args->q->data);
    const auto *q_sf = static_cast<const int32_t *>(args->q_sf->data);
    const auto *k = static_cast<const uint8_t *>(args->k->data);
    const auto *k_sf = static_cast<const int32_t *>(args->k_sf->data);
    const auto *weights = static_cast<const uint16_t *>(args->weights->data);
    const auto *starts = static_cast<const int32_t *>(args->cu_seq_len_k_start->data);
    const auto *ends = static_cast<const int32_t *>(args->cu_seq_len_k_end->data);
    const int64_t s_q = geometry.s_q;
    const int64_t s_kv = geometry.s_kv;

    /* The scores are the ranking key, so they are always materialised: in the
     * caller's buffer when it asked for one, in a scratch block otherwise. */
    uint16_t *scores = nullptr;
    int64_t scores_stride0 = s_kv;
    bool scratch = false;
    if (args->scores != nullptr) {
        scores = static_cast<uint16_t *>(args->scores->data);
        scores_stride0 = args->scores->stride[0];
    } else {
        const size_t bytes = static_cast<size_t>(s_q * s_kv) * sizeof(uint16_t);
        void *allocation = nullptr;
        const cudaError_t error = cudaMalloc(&allocation, bytes);
        if (error != cudaSuccess) {
            return failf(D41F_ERR_BACKEND, "%s: cannot allocate the %zu byte score scratch: %s",
                         entry, bytes, cudaGetErrorString(error));
        }
        scores = static_cast<uint16_t *>(allocation);
        scratch = true;
    }

    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    (void)cudaGetLastError();

    const dim3 score_grid(
        static_cast<unsigned>((s_kv + kColumnsPerBlock - 1) / kColumnsPerBlock),
        static_cast<unsigned>(s_q), 1);
    if (native_bf16) {
    indexer_scores_kernel<true><<<score_grid, kThreads, 0, cuda_stream>>>(
        q, q_sf, k, k_sf, weights, starts, ends, scores, nullptr, static_cast<int32_t>(s_kv),
        args->q->stride[0], args->q_sf->stride[0], args->k->stride[0],
        args->k_sf->stride[0], args->weights->stride[0], scores_stride0,
        args->softmax_scale, args->head_scale);
    } else {
    indexer_scores_kernel<false><<<score_grid, kThreads, 0, cuda_stream>>>(
        q, q_sf, k, k_sf, weights, starts, ends, scores, nullptr, static_cast<int32_t>(s_kv),
        args->q->stride[0], args->q_sf->stride[0], args->k->stride[0],
        args->k_sf->stride[0], args->weights->stride[0], scores_stride0,
        args->softmax_scale, args->head_scale);
    }
    rc = launch_error(entry, "scores");
    if (rc != D41F_OK) {
        if (scratch) {
            (void)cudaFree(scores);
        }
        return rc;
    }
    indexer_select_kernel<<<static_cast<unsigned>(s_q), kThreads, 0, cuda_stream>>>(
        scores, starts, ends, static_cast<int32_t *>(args->topk_indices->data),
        static_cast<int32_t>(s_kv), scores_stride0, args->topk_indices->stride[0],
        static_cast<int32_t>(geometry.top_k));
    rc = launch_error(entry, "select");
    if (scratch) {
        /* The launch is asynchronous; the free is ordered behind it on the same
         * stream by the runtime. */
        (void)cudaFree(scores);
    }
    return rc;
}

/* --- test-only: the accumulator, before the two roundings ----------------
 *
 * The acceptance comparison in ds41f-cli/tests/indexer_parity.rs runs on the bf16
 * score matrix, and that matrix sits two roundings behind the accumulator: one
 * f64 -> f32, then one f32 -> bf16. The f32 step alone quantises at 2^-24
 * relative, while a re-associated dot loop or weighted sum -- a reversed walk, a
 * paired or vectorised tree -- moves the double by a few ulps, about 2^-52. The
 * score matrix therefore cannot observe a changed reduction order except inside
 * the 2^-28 window where the exact total lands within one double ulp of an f32
 * rounding boundary: an exact bf16 tie is not enough, because a tie is
 * representable in f32 and both sides of it round back to the same f32 value.
 * That is the detection probability the score-level parity test inherits, and it
 * is why the reduction order needs its own probe.
 *
 * This entry exposes the accumulator, so the test compares 53 bits instead of 8.
 * It is not in the ABI header and the driver never calls it. It takes the same
 * descriptor tuple as d41f_indexer and runs the same shared gate (so the
 * production tuple is enforced here too), writes the score matrix exactly as
 * d41f_indexer does, and additionally writes one double per (row, column): the
 * accumulator for a column inside [start, end), and nothing at all for a column
 * outside it, which lets the test assert that a masked column was never computed.
 * It does not run the selection kernel. */
extern "C" int32_t d41f_indexer_score_totals(const d41f_indexer_args *args, double *totals,
                                             void *stream) {
    constexpr const char *entry = "d41f_indexer_score_totals";
    if (args == nullptr || args->scores == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: args and args->scores must both be present", entry);
    }
    if (totals == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: totals is null", entry);
    }
    d41f_indexer_geometry geometry{};
    const int32_t rc = d41f_int_indexer_validate(args, 0, &geometry);
    if (rc != D41F_OK) {
        return rc;
    }
    if (geometry.s_q > 65535 || geometry.s_kv > INT32_MAX) {
        return failf(D41F_ERR_SHAPE, "%s: s_q %lld / s_kv %lld exceed this launcher's grid",
                     entry, static_cast<long long>(geometry.s_q),
                     static_cast<long long>(geometry.s_kv));
    }
    const int32_t alignment = require_packed_row_alignment(entry, args);
    if (alignment != D41F_OK) {
        return alignment;
    }

    const auto *q = static_cast<const uint8_t *>(args->q->data);
    const auto *q_sf = static_cast<const int32_t *>(args->q_sf->data);
    const auto *k = static_cast<const uint8_t *>(args->k->data);
    const auto *k_sf = static_cast<const int32_t *>(args->k_sf->data);
    const auto *weights = static_cast<const uint16_t *>(args->weights->data);
    const auto *starts = static_cast<const int32_t *>(args->cu_seq_len_k_start->data);
    const auto *ends = static_cast<const int32_t *>(args->cu_seq_len_k_end->data);
    auto *scores = static_cast<uint16_t *>(args->scores->data);
    const int64_t s_q = geometry.s_q;
    const int64_t s_kv = geometry.s_kv;

    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    (void)cudaGetLastError();
    const dim3 score_grid(
        static_cast<unsigned>((s_kv + kColumnsPerBlock - 1) / kColumnsPerBlock),
        static_cast<unsigned>(s_q), 1);
    indexer_scores_kernel<false><<<score_grid, kThreads, 0, cuda_stream>>>(
        q, q_sf, k, k_sf, weights, starts, ends, scores, totals, static_cast<int32_t>(s_kv),
        args->q->stride[0], args->q_sf->stride[0], args->k->stride[0],
        args->k_sf->stride[0], args->weights->stride[0], args->scores->stride[0],
        args->softmax_scale, args->head_scale);
    return launch_error(entry, "scores");
}
