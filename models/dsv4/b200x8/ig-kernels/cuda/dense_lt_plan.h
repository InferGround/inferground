/* dense_lt_plan.h - pure layout/quantization core of the SO-4 cuBLASLt fp8
 * dense path (default off, IG_DENSE_LT=1).
 *
 * This header carries the two pieces the bench (bench/so4-dense-fp8-bench.cu)
 * proved on the device and that a host test can replay without a GPU:
 *
 *   1. plan_for(): the ONE descriptor derivation. cuBLASLt addresses every
 *      operand through a stored matrix plus an op:
 *        offset(stored (i, j)) = ORDER_ROW ? i*ld + j : j*ld + i
 *      op(A) is M x K, op(B) is K x N, D is M x N. The default order is
 *      column-major, so every row-major operand must set CUBLASLT_ORDER_ROW
 *      explicitly (a COL descriptor with ld=N stores far past the M*N buffer;
 *      that wiring bug poisoned a CUDA context on 2026-10-20). Our variant is
 *      the bench's v1 (aR_bR_dR), extended with an explicit A row stride
 *      (`lda`) and D row stride (`ldd`) so the eight banked o_a projections
 *      are served by one GEMM per bank instead of a gather.
 *
 *   2. The e4m3 (per-output-channel scale) and q8_0 decode reference used by
 *      the weight quantizer and by its numeric gate. The encoding is the CUDA
 *      `__nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3)` conversion
 *      itself (host-callable), so the host test exercises the exact codec the
 *      device kernel uses -- there is no second implementation to drift.
 *
 *   3. The post-scale epilogue reference (SO-4 v2): one dequantization factor
 *      per output row, applied to the bf16 GEMM output in the same stream.
 *      The bf16 encoder is reproduced bit-exactly on the host (round-nearest-
 *      even, cross-checked against __float2bfloat16 by the selftest), so the
 *      layout test and the numeric gate share the device kernel's arithmetic.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef DSV4_DENSE_LT_PLAN_H
#define DSV4_DENSE_LT_PLAN_H

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>

#if defined(__has_include)
#  if __has_include(<cuda_fp8.h>)
#    include <cuda_fp8.h>
#    define DS_LT_HAVE_FP8_HEADER 1
#  endif
#endif
#ifndef DS_LT_HAVE_FP8_HEADER
#  define DS_LT_HAVE_FP8_HEADER 0
#endif

#if defined(__CUDACC__)
#  define DS_LT_HD __host__ __device__
#else
#  define DS_LT_HD
#endif

namespace ig_lt {

// The measured/batch-lane contract. M=8 is the R=8 lease width the bench timed;
// the engine warms every m in [1, kMaxM] so a prefill block or a narrower batch
// never falls into an unwarmed plan, and refuses (legacy path) above kMaxM.
constexpr uint32_t kM = 8;
constexpr uint32_t kMaxM = 16;
// cuBLASLt fp8 needs K aligned to the tensor-core K granularity; the bench's
// shapes are all 4096/2048/1024. Anything else is refused, not padded.
constexpr uint32_t kKAlign = 32;
constexpr float kE4M3Max = 448.0f;
// Fixed per-tensor ACTIVATION encoding multiplier. The batch lane's activation
// rows are RMS-normalised (RMS ~= 1) or O(1) GEMM outputs, and e4m3's relative
// precision is scale-invariant while its absolute floor is not: encoding by 8
// puts the subnormal floor at 2.4e-4 and the saturation clip at 56, i.e. ~56
// sigma of headroom on a unit-RMS row. The drift gate is the guard for a model
// whose activations leave that envelope. Weights get a per-output-channel scale
// from the row's own amax instead (see weight_row_encode).
constexpr float kActEncode = 8.0f;
constexpr float kActDequant = 1.0f / kActEncode;
// The bench's numeric gate: rel-RMS against the host fp64 reference must be
// under 2e-2 (measured 1.7e-3 for the bf16-output fp8 arm).
constexpr double kNumericGateRelRms = 2.0e-2;
// Weight-quantization floor the host reference test pins (e4m3 relative
// precision is 2^-4 per element; the dot-product accumulation averages it
// down, but the per-element weight error itself lands near 3.6%/sqrt(3)). A
// per-output-channel scale cannot go below this floor: e4m3's relative
// precision does not depend on the scale, so the per-channel gain only shows
// up on rows whose single-scale quantization hit the subnormal range.
constexpr double kWeightQuantCeilingRelRms = 4.0e-2;  // single-scale payload
// The same ceiling for the per-channel path (no range coupling across rows).
constexpr double kWeightRowQuantCeilingRelRms = 4.0e-2;

// ---------------------------------------------------------------------------
// Layout / descriptor derivation
// ---------------------------------------------------------------------------
//
// op: 0 = CUBLAS_OP_N, 1 = CUBLAS_OP_T (kept as an int so this header has no
// cuBLAS dependency and a plain host compiler can replay it).
struct Layout {
    uint64_t rows = 0;        // stored rows
    uint64_t cols = 0;        // stored cols
    int64_t ld = 0;           // elements between columns (COL) or rows (ROW)
    bool row_major = false;   // true => CUBLASLT_ORDER_ROW
    int op = 0;               // 0 = N, 1 = T

    // Elements the descriptor may address. For a row-major operand with a tight
    // leading dimension this is exactly rows*cols; with lda > cols it is the
    // strided footprint (rows*ld), which is what the caller's buffer holds.
    int64_t span() const {
        return row_major ? (int64_t)rows * ld : (int64_t)cols * ld;
    }
};

// The only addressing rule this path relies on, in one place.
inline int64_t offset_of(const Layout& L, uint64_t i, uint64_t j) {
    return L.row_major ? (int64_t)(i * (uint64_t)L.ld + j)
                       : (int64_t)(j * (uint64_t)L.ld + i);
}

inline void stored_index(const Layout& L, uint64_t i, uint64_t j, uint64_t* si,
                         uint64_t* sj) {
    if (L.op == 1) {
        *si = j;
        *sj = i;
    } else {
        *si = i;
        *sj = j;
    }
}

// Offset of logical element (i, j) of the op()-view of the stored matrix.
inline int64_t logical_offset(const Layout& L, uint64_t i, uint64_t j) {
    uint64_t si = 0;
    uint64_t sj = 0;
    stored_index(L, i, j, &si, &sj);
    return offset_of(L, si, sj);
}

struct Plan {
    Layout a;
    Layout b;
    Layout c;
    Layout d;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
};

// Single source of truth for the descriptors. Pure: no cuBLASLt call, so the
// host selftest can replay it.
inline Plan plan_for(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                     uint32_t ldd) {
    Plan p;
    p.m = m;
    p.n = n;
    p.k = k;
    // A: activation, stored [m][k] row-major with row stride lda.
    p.a = Layout{(uint64_t)m, (uint64_t)k, (int64_t)lda, true, 0};
    // B: weight, stored [n][k] row-major (the engine's output-major q8_0
    // layout), op T so the logical view is K x N.
    p.b = Layout{(uint64_t)n, (uint64_t)k, (int64_t)k, true, 1};
    // D/C: row-major [m][n] with row stride ldd (ldd == n for a tight output).
    p.d = Layout{(uint64_t)m, (uint64_t)n, (int64_t)ldd, true, 0};
    p.c = p.d;  // beta = 0: C is never read, but it must be a valid layout
    return p;
}

// A descriptor may only address the buffer it was given. `a_elems`/`d_elems`
// are the caller's buffer sizes in elements (m*lda and m*ldd for the strided
// bank views, m*k and m*n otherwise); B is always tight (n*k).
inline bool plan_fits(const Plan& p, uint64_t a_elems, uint64_t b_elems,
                      uint64_t d_elems, const char** what = nullptr) {
    const int64_t a_touch = (int64_t)(p.m - 1) * p.a.ld + (int64_t)p.k;
    if (p.a.span() > (int64_t)a_elems || a_touch > (int64_t)a_elems) {
        if (what) *what = "a";
        return false;
    }
    if (p.b.span() != (int64_t)b_elems) {
        if (what) *what = "b";
        return false;
    }
    const int64_t d_touch = (int64_t)(p.m - 1) * p.d.ld + (int64_t)p.n;
    if (p.d.span() > (int64_t)d_elems || d_touch > (int64_t)d_elems) {
        if (what) *what = "d";
        return false;
    }
    if (p.c.span() > (int64_t)d_elems) {
        if (what) *what = "c";
        return false;
    }
    return true;
}

// Tightness pin (lda == k, ldd == n): every operand spans exactly its buffer.
inline bool plan_tight(const Plan& p, uint64_t a_elems, uint64_t b_elems,
                       uint64_t d_elems) {
    return p.a.span() == (int64_t)a_elems && p.b.span() == (int64_t)b_elems &&
           p.d.span() == (int64_t)d_elems && p.c.span() == (int64_t)d_elems;
}

// "R8x512 ld=512 op=N" style summary for the logs (the leading letter reports
// the order, which is the field the 2026-10-20 bug had wrong).
inline void layout_summary(const Layout& L, char* buf, size_t cap) {
    std::snprintf(buf, cap, "%s%llux%llu ld=%lld op=%s",
                  L.row_major ? "R" : "C", (unsigned long long)L.rows,
                  (unsigned long long)L.cols, (long long)L.ld,
                  L.op == 1 ? "T" : "N");
}

// Refusal predicate shared by the engine's load-time planning and the ABI.
// Returns nullptr when the shape is servable, otherwise a static reason.
inline const char* shape_refusal(uint32_t m, uint32_t n, uint32_t k,
                                 uint32_t lda, uint32_t ldd) {
    if (m == 0 || m > kMaxM) return "m outside [1,16]";
    if (n == 0) return "n == 0";
    if (k == 0 || (k % kKAlign) != 0) return "k not a multiple of 32";
    if (lda < k) return "a row stride below k";
    if (ldd < n) return "d row stride below n";
    // cuBLASLt/ldap take int64 leading dimensions; 2^31 elements is already
    // beyond any buffer the engine allocates, so refuse rather than truncate.
    if ((uint64_t)lda > (uint64_t)0x7fffffff) return "a row stride over 2^31";
    if ((uint64_t)ldd > (uint64_t)0x7fffffff) return "d row stride over 2^31";
    if ((uint64_t)n * (uint64_t)k > (uint64_t)0x7fffffff) return "b footprint over 2^31";
    return nullptr;
}

// ---------------------------------------------------------------------------
// q8_0 weights (the engine's dense weight container) and e4m3 conversion
// ---------------------------------------------------------------------------
//
// q8_0 row layout: blocks of 32 values, each block = one f16 scale + 32 int8
// codes (34 bytes), row-major [n][k]. The reference decode below is what the
// device quantizer runs, so the host test measures the same numbers the load
// path will report.
constexpr uint32_t kQ8Block = 32;
constexpr uint32_t kQ8BlockBytes = 34;

inline uint64_t q8_row_bytes(uint64_t k) { return (k / kQ8Block) * kQ8BlockBytes; }

inline float q8_block_scale(const void* row, uint64_t block) {
    uint16_t u = 0;
    std::memcpy(&u, (const uint8_t*)row + block * kQ8BlockBytes, sizeof(u));
#if DS_LT_HAVE_FP8_HEADER
    return __half2float(__ushort_as_half(u));
#else
    // IEEE 754 half -> float (the header is only absent on toolkits that also
    // cannot run this path; the conversion is kept so the reference builds).
    const uint32_t sign = (uint32_t)(u >> 15) << 31;
    uint32_t exp = (u >> 10) & 0x1f;
    uint32_t man = u & 0x3ff;
    float out;
    if (exp == 0) {
        out = (float)man * 5.9604644775390625e-8f;
    } else if (exp == 31) {
        out = man ? NAN : INFINITY;
    } else {
        uint32_t bits = sign | ((exp + 112) << 23) | (man << 13);
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }
    return sign ? -out : out;
#endif
}

inline float q8_value(const void* row, uint64_t block, uint64_t lane) {
    int8_t q = 0;
    std::memcpy(&q, (const uint8_t*)row + block * kQ8BlockBytes + 2 + lane, 1);
    return q8_block_scale(row, block) * (float)q;
}

// e4m3 encode/decode. The encode is the CUDA conversion itself on a CUDA
// toolchain; without the header the path is unavailable and these return 0.
inline uint8_t e4m3_byte(float x) {
#if DS_LT_HAVE_FP8_HEADER
    return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#else
    (void)x;
    return 0;
#endif
}

inline float e4m3_value(uint8_t b) {
#if DS_LT_HAVE_FP8_HEADER
    __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__ushort_as_half(h.x));
#else
    (void)b;
    return 0.0f;
#endif
}

// Per-tensor WEIGHT scaling, in the two directions the path needs:
//   encode = 448 / amax  (the quantizer multiplier; stretches amax to 448)
//   dequant = amax / 448 (folded into the GEMM alpha)
// All-zero / non-finite amax is framed at 1.0 (every code is zero either way;
// a 0 scale would make alpha 0). The device amax kernel flags non-finite
// weights separately and the ABI refuses them.
inline float weight_encode_from_amax(float amax) {
    if (!(amax > 0.0f) || !std::isfinite(amax)) return 1.0f;
    // A hair inside the e4m3 max (448*(1-1e-4)) so the float rounding of
    // amax*enc can never round the largest weight up into a saturated code.
    return (kE4M3Max * (1.0f - 1.0e-4f)) / amax;
}

// Exact reciprocal of the encoder: the dequantization factor folded into the
// GEMM alpha. Using 1/enc (not amax/448) keeps the pair exactly inverse, so the
// 1e-4 saturation margin is a pure range choice and never a gain error.
inline float weight_dequant_from_amax(float amax) {
    return 1.0f / weight_encode_from_amax(amax);
}

// Quantize one f32 buffer to e4m3 with a fixed per-tensor encoding multiplier
// (the reference the device quantizer mirrors: code byte = e4m3(x * enc),
// saturation at +-448, decode = e4m3_value(byte) / enc).
inline void quant_ref(const float* src, uint8_t* dst, uint64_t n, float enc) {
    for (uint64_t i = 0; i < n; i++) dst[i] = e4m3_byte(src[i] * enc);
}

// Rel-RMS of a quantize/dequantize round trip against the f32 source, in the
// exact form the load path reports (sum of squared errors over sum of squares,
// sqrt of the ratio, doubles).
struct QuantStats {
    double sum_sq = 0.0;   // sum src^2
    double sum_err = 0.0;  // sum (dequant(src) - src)^2
    uint64_t n = 0;
    uint64_t saturated = 0;  // |src * scale| > 448 before saturation
};

inline QuantStats quant_stats_ref(const float* src, uint64_t n, float enc) {
    QuantStats st;
    st.n = n;
    for (uint64_t i = 0; i < n; i++) {
        const float x = src[i];
        const float scaled = x * enc;
        if (std::fabs(scaled) > kE4M3Max) st.saturated++;
        const float back = e4m3_value(e4m3_byte(scaled)) / enc;
        const double d = (double)back - (double)x;
        st.sum_sq += (double)x * (double)x;
        st.sum_err += d * d;
    }
    return st;
}

inline double rel_rms(const QuantStats& st) {
    return st.sum_sq > 0.0 ? std::sqrt(st.sum_err / st.sum_sq) : 0.0;
}

// ---------------------------------------------------------------------------
// SO-4 v2: per-output-channel weight scales + post-scale epilogue
// ---------------------------------------------------------------------------
//
// v1 folded ONE per-tensor weight scale into the GEMM alpha. A single scale
// spends the whole tensor's e4m3 range on the row with the largest amax, so
// every row whose amax sits far below it is quantized against the subnormal
// floor (absolute spacing 2^-9/enc) instead of its own mantissa. v2 computes
// amax per output row (over all k) and keeps one dequantization factor per
// row; the GEMM alpha carries only the activation dequantization and the row
// factor is applied by `ig_dense_lt_post_scale` right after the matmul, still
// in the same stream and before any consumer reads the bf16 output.
//
// kWeightScalePow2 = true snaps each row's encoding multiplier DOWN to a power
// of two. e4m3's relative precision is scale-invariant, so the snap costs no
// precision, and a power-of-two dequantization factor makes the epilogue
// multiply exact (x * 2^e is representable, so the kernel adds no rounding of
// its own). The price is up to one binade of unused range, i.e. a subnormal
// floor up to 2x higher, which shows up on heavy-tailed rows. The host test
// measures both policies; the shipped default keeps the exact ratio (best
// per-row fidelity) and accepts the epilogue's second bf16 rounding.
constexpr bool kWeightScalePow2 = false;

// Per-output-row encoding multiplier: 448*(1-1e-4)/amax, i.e. the row's amax
// maps just under the e4m3 ceiling. All-zero / non-finite amax is framed at
// 1.0 (every code is zero either way; a 0 scale would make alpha 0). The
// 1e-4 margin keeps the float rounding of amax*enc from saturating the largest
// row element.
inline float weight_row_encode(float amax, bool pow2 = kWeightScalePow2) {
    if (!(amax > 0.0f) || !std::isfinite(amax)) return 1.0f;
    const float enc = (kE4M3Max * (1.0f - 1.0e-4f)) / amax;
    if (!pow2) return enc;
    int e = 0;
    // floor(log2(enc)) without libm surprises: frexp gives enc = m * 2^e with
    // m in [0.5, 1), so floor(log2(enc)) is e-1 when m < 1 (always here).
    (void)std::frexp(enc, &e);
    return std::ldexp(1.0f, e - 1);
}

// Exact reciprocal of the encoder: the per-row dequantization factor the
// epilogue applies. Keeping it 1/enc (not amax/448) makes the pair exactly
// inverse, so the 1e-4 saturation margin is a pure range choice and never a
// gain error.
inline float weight_row_dequant(float amax, bool pow2 = kWeightScalePow2) {
    return 1.0f / weight_row_encode(amax, pow2);
}

// Per-row quantization statistics: the same sums the load path reports, plus
// the worst single row (a row that fell into the subnormal range shows up here
// long before it moves the whole-tensor number).
struct RowQuantStats {
    double sum_sq = 0.0;
    double sum_err = 0.0;
    double worst_row_rel = 0.0;  // max over rows of sqrt(row_err/row_sq)
    uint64_t rows = 0;
    uint64_t saturated = 0;
};

// Reference per-output-channel quantization: row r is encoded with enc[r]
// (weight_row_encode of its own amax), decoded by 1/enc[r]. Mirrors the device
// kernel lt_w_row_quant_kernel element for element.
inline RowQuantStats quant_rows_ref(const float* src, uint64_t rows, uint64_t k,
                                    const float* enc, uint8_t* dst) {
    RowQuantStats st;
    st.rows = rows;
    for (uint64_t r = 0; r < rows; r++) {
        const float e = enc[r];
        const float* row = src + r * k;
        uint8_t* out = dst + r * k;
        double rsq = 0.0;
        double rerr = 0.0;
        for (uint64_t i = 0; i < k; i++) {
            const float x = row[i];
            const float scaled = x * e;
            if (std::fabs(scaled) > kE4M3Max) st.saturated++;
            const uint8_t code = e4m3_byte(scaled);
            out[i] = code;
            const float back = e4m3_value(code) / e;
            const double d = (double)back - (double)x;
            rsq += (double)x * (double)x;
            rerr += d * d;
        }
        st.sum_sq += rsq;
        st.sum_err += rerr;
        if (rsq > 0.0) {
            const double rel = std::sqrt(rerr / rsq);
            if (rel > st.worst_row_rel) st.worst_row_rel = rel;
        }
    }
    return st;
}

// bf16 round-to-nearest-even, bit-exact with __float2bfloat16 (the selftest
// cross-checks it against the CUDA conversion over the whole encoding). NaN
// payloads may collapse to infinity; the gate only feeds finite values.
inline uint16_t bf16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

// Exact widening of a bf16 pattern to f32 (bf16 is the top 16 bits of f32).
inline float bf16_value(uint16_t bits) {
    const uint32_t u = (uint32_t)bits << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline float bf16_round(float x) { return bf16_value(bf16_bits(x)); }

// The epilogue kernel's arithmetic, one element: read the bf16 GEMM output,
// multiply by the row's dequantization factor in f32, round once to bf16.
inline float post_scale_elem(float d_bf16, float w_scale_row) {
    return bf16_round(d_bf16 * w_scale_row);
}

// The epilogue's addressing rule, in one place: it writes (row, col) of a
// row-major [rows][ld] bf16 buffer and never touches the padding columns in
// [cols, ld). Pinned by selftest_post_scale_layout().
inline uint64_t post_scale_offset(uint64_t row, uint64_t col, uint64_t ld) {
    return row * ld + col;
}

// Host replay of the epilogue over a row-major [rows][ld] bf16 buffer (bf16
// bit patterns, so the test can compare bit for bit against the kernel's
// output). Writes post_scale_elem(d, scale[j]) for j < cols, leaves the padding
// alone, and returns the number of elements written.
inline uint64_t post_scale_ref(uint16_t* d, uint64_t rows, uint64_t cols, uint64_t ld,
                               const float* scale) {
    uint64_t written = 0;
    for (uint64_t i = 0; i < rows; i++) {
        for (uint64_t j = 0; j < cols; j++) {
            const uint64_t off = post_scale_offset(i, j, ld);
            d[off] = bf16_bits(post_scale_elem(bf16_value(d[off]), scale[j]));
            written++;
        }
    }
    return written;
}

// ---------------------------------------------------------------------------
// W0 (IG_DENSE_INT8=1, default off): int8 (s8 x s8 -> s32) GEMM for the three
// legacy q8_0 projections of the R=8 batch lane
// ---------------------------------------------------------------------------
//
// The bench (bench/so4pp-mmq-bench.cu, arm `lt8`) measured a plain cuBLASLt
// int8 GEMM at M=8 as ~12.8 us for KV_A [512,4096] and IDX_KV/IDX_SC [256,4096]
// against 37.1 us for the shipped tiled DP4A kernel and 23.6/26.6 us for the
// frozen MMQ. Those three shapes are the only ones the engine serves.
//
// Format: the q8_0 source (32-value blocks, one f16 scale per block) is
// re-quantized to a plain int8 SIGNED code with ONE dequantization factor per
// output channel (per-row by default; see kI8WeightMode) -- the per-32 block
// scales are what a single int8 GEMM cannot express, so this path is LOSSY
// relative to q8_0 and is gated by the drift gate rather than by bit equality.
// The activation is quantized per call with ONE per-tensor factor derived from
// that call's own amax ON THE DEVICE (no host round trip, so a captured graph
// replays the same reduction). The GEMM's alpha is the integer 1; the
// dequantization product `a_scale * w_scale[j]` is applied by the epilogue that
// converts the s32 accumulator to f32 (see i8_epilogue_elem).
// The signed int8 code ceiling. The encoder maps an amax just under it (see
// i8_encode_from_amax), so the largest weight lands on code 127 and the whole
// int8 range is used; no extra code of headroom is reserved.
constexpr float kI8Max = 127.0f;
constexpr int kI8WeightModePerTensor = 0;  // one factor for the whole tensor
constexpr int kI8WeightModePerRow = 1;     // one factor per output channel
// Shipped weight policy. Per-row is free here (the epilogue already reads a
// per-row array, the int8 GEMM itself is scale-free) and it is strictly better
// on the real tensors: a single tensor scale spends its range on the loudest
// output channel, so quiet channels quantize against a step derived from
// another channel's amax. The host reference test measures both policies on the
// same payload (`selftest_i8`), and the load path prints both.
constexpr int kI8WeightMode = kI8WeightModePerRow;
// Activation-quantization partial maxima: the amax reduction is a two-launch,
// allocation-free, deterministic sequence (block partials -> every block
// re-reduces the partials, derives the factor, publishes it and quantizes). 256
// partials is the whole grid for every served shape (m*k <= 16*4096), so the
// re-reduction costs one 1 KiB read per block.
constexpr uint32_t kI8ActPartMax = 256;
// Launch geometry of the activation quantizer: 256 threads per block, and one
// partial maximum per block. Both launches (and the host replay in selftest_i8)
// take the grid from i8_act_partial_count(), so a pass-2 `npart` that disagreed
// with pass 1's grid -- and would therefore re-reduce stale partials -- cannot be
// spelled.
constexpr uint32_t kI8ActThreads = 256;
// The int8 numeric gate: the GEMM's integer dot is exact, so the ONLY error left
// is the quantization of the two operands. Against the host fp64 reference built
// from the bytes the device consumed the rel-RMS must be float-rounding sized
// (measured ~1e-7); against the un-quantized f32 payload it is the format floor
// (~1.3e-2), which is the number the drift gate has to accept.
constexpr double kI8WireGateRelRms = 1.0e-5;
constexpr double kI8FormatGateRelRms = 3.0e-2;
// Weight-quantization ceiling for the int8 re-quantization. A uniform int8 step
// gives (amax/127)/sqrt(12) per element, i.e. ~0.9% on a Gaussian row of 4096
// weights (measured 0.86-0.87% on the three served shapes). The ceiling is the
// band the host reference test pins and the number the drift-gate risk
// assessment quotes.
constexpr double kI8WeightQuantCeilingRelRms = 2.0e-2;
// The same ceiling for ONE tensor factor. It is deliberately looser (the measured
// band on the three served shapes is 2.0-2.1% versus 0.86-0.87% per row): the
// point of the second number is that a single factor costs ~2.4x, which is the
// quantitative reason the shipped policy is per-output-channel.
constexpr double kI8WeightTensorQuantCeilingRelRms = 2.5e-2;
// Minimal compute capability with int8 tensor cores (Turing IMMA). This path is
// refused below it; the cuBLASLt fingerprint of the fp8 path (sm_89) is NOT the
// int8 requirement.
constexpr int kI8MinArch = 75;

// Weight/activation int8 encode: 127*(1-1e-4)/amax, i.e. the amax maps onto
// code 127 without ever saturating (rint(126.9873) == 127). A non-positive or
// non-finite amax is framed at 1.0 (every code is zero either way; a 0 factor
// would make the dequantization blow up). The dequantization factor is the exact
// reciprocal of the encoder, so the 1e-4 range margin is never a gain error.
// fabsf-based finiteness so the helper is callable from device code (std::isfinite
// is a host-only overload set); NaN and +-Inf both fail the comparison.
DS_LT_HD inline bool i8_finite(float x) { return fabsf(x) <= 3.402823466e38f; }

DS_LT_HD inline float i8_encode_from_amax(float amax) {
    if (!(amax > 0.0f) || !i8_finite(amax)) return 1.0f;
    return (kI8Max * (1.0f - 1.0e-4f)) / amax;
}

DS_LT_HD inline float i8_dequant_from_amax(float amax) {
    return 1.0f / i8_encode_from_amax(amax);
}

// The value the activation quantizer publishes in `scale_dev[0]` and the epilogue
// consumes as `a_scale[0]`: the DEQUANTIZATION factor, i.e. the exact reciprocal
// of the encoder the codes were produced with. The direction of this slot is the
// whole contract, and it is the 2026-10-21 lease failure: the q8_0 weight side
// wrote its dequant factors and passed every check, while the activation kernel
// published its ENCODER, so every dequantized activation came out enc^2 (~1e3)
// too large. The s32 wire check could not see it because that check multiplies by
// whatever the slot holds. One spelling for the kernel, the host reference, the
// device gate and selftest_i8; i8_act_scale_from_amax(amax) is always the value to
// publish, never i8_encode_from_amax(amax).
DS_LT_HD inline float i8_act_scale_from_amax(float amax) {
    return i8_dequant_from_amax(amax);
}

// One int8 code: round-to-nearest-EVEN then saturate to +-127. `rintf` is
// CUDA's cvt.rni.f32.f32 (nearest-even) on the device and the C99 nearest-even
// rint on the host, so the kernel and this reference are the same arithmetic;
// `selftest_i8` pins the tie cases that distinguish it from
// round-half-away-from-zero (0.5 -> 0, 1.5 -> 2, 2.5 -> 2).
DS_LT_HD inline int8_t i8_code(float scaled) {
    if (!i8_finite(scaled)) return (int8_t)(scaled > 0.0f ? 127 : -127);
    float r = rintf(scaled);  // cvt.rni: round to nearest EVEN in both compilers
    if (r > kI8Max) r = kI8Max;
    if (r < -kI8Max) r = -kI8Max;
    return (int8_t)r;
}

inline float i8_code_value(int8_t code, float dequant) { return (float)code * dequant; }

// ---------------------------------------------------------------------------
// int8 descriptor derivation
// ---------------------------------------------------------------------------
//
// The bench's measured wiring (bench/so4pp-mmq-bench.cu lt8_init), extended
// with an explicit A row stride so the caller's activation tile needs no copy:
//   A: stored COL-major k x m, ld = lda, op T  == row-major [m][k] ld=lda
//   B: stored COL-major k x n, ld = k,   op N  == row-major [n][k] ld=k
//   C/D: stored ROW-major m x n, ld = n        == row-major [m][n] tight
// The stored-vs-logical addressing is the header's single offset rule, so the
// replay below is the same code the fp8 path uses (no second derivation).
inline Plan i8_plan_for(uint32_t m, uint32_t n, uint32_t k, uint32_t lda) {
    Plan p;
    p.m = m;
    p.n = n;
    p.k = k;
    p.a = Layout{(uint64_t)k, (uint64_t)m, (int64_t)lda, false, 1};
    p.b = Layout{(uint64_t)k, (uint64_t)n, (int64_t)k, false, 0};
    p.d = Layout{(uint64_t)m, (uint64_t)n, (int64_t)n, true, 0};
    p.c = p.d;  // beta = 0: C is never read, but it must be a valid layout
    return p;
}

// The s32 staging buffer the epilogue reads is tight (m*n); the caller's f32
// destination may be strided. Refusals shared with the fp8 path plus the int8
// extent the scratch and the epilogue rely on.
inline const char* i8_shape_refusal(uint32_t m, uint32_t n, uint32_t k,
                                    uint32_t lda, uint32_t ldd) {
    const char* why = shape_refusal(m, n, k, lda, ldd);
    if (why) return why;
    // The epilogue addresses (m-1)*ldd + n f32 elements and the GEMM (m-1)*lda + k
    // int8 elements; both are covered by shape_refusal's 2^31 guards.
    if ((uint64_t)m * (uint64_t)n > (uint64_t)0x7fffffff) return "s32 staging over 2^31";
    return nullptr;
}

// Per-row (or per-tensor) int8 weight quantization reference. Mirrors the device
// pack kernel element for element: code = i8_code(x * enc[row]) and the reported
// error is against the dequantized code (code / enc[row]), doubles.
struct I8QuantStats {
    double sum_sq = 0.0;
    double sum_err = 0.0;
    double worst_row_rel = 0.0;
    uint64_t rows = 0;
    uint64_t saturated = 0;  // elements whose |x * enc| exceeded 127 silently
};

inline I8QuantStats i8_quant_rows_ref(const float* src, uint64_t rows, uint64_t k,
                                      const float* enc, int8_t* dst) {
    I8QuantStats st;
    st.rows = rows;
    for (uint64_t r = 0; r < rows; r++) {
        const float e = enc[r];
        const float deq = 1.0f / e;
        const float* row = src + r * k;
        int8_t* out = dst + r * k;
        double rsq = 0.0;
        double rerr = 0.0;
        for (uint64_t i = 0; i < k; i++) {
            const float x = row[i];
            const float scaled = x * e;
            if (std::fabs(scaled) > kI8Max) st.saturated++;
            const int8_t code = i8_code(scaled);
            out[i] = code;
            const double d = (double)i8_code_value(code, deq) - (double)x;
            rsq += (double)x * (double)x;
            rerr += d * d;
        }
        st.sum_sq += rsq;
        st.sum_err += rerr;
        if (rsq > 0.0) {
            const double rel = std::sqrt(rerr / rsq);
            if (rel > st.worst_row_rel) st.worst_row_rel = rel;
        }
    }
    return st;
}

// One-scale (per-tensor) variant: enc is a single factor, so every row is
// encoded against the loudest row's range. This is the policy the bench's lt8
// arm timed; it is kept for the report and for the ABI's mode switch. The
// per-row sums are accumulated as well, because the worst output channel is
// exactly what a single scale destroys first (the whole-tensor number barely
// moves: the loud rows dominate both sums).
inline I8QuantStats i8_quant_tensor_ref(const float* src, uint64_t rows, uint64_t k,
                                        float enc, int8_t* dst) {
    I8QuantStats st;
    st.rows = rows;
    const float deq = 1.0f / enc;
    for (uint64_t r = 0; r < rows; r++) {
        const float* row = src + r * k;
        int8_t* out = dst + r * k;
        double rsq = 0.0;
        double rerr = 0.0;
        for (uint64_t i = 0; i < k; i++) {
            const float x = row[i];
            const float scaled = x * enc;
            if (std::fabs(scaled) > kI8Max) st.saturated++;
            const int8_t code = i8_code(scaled);
            out[i] = code;
            const double d = (double)i8_code_value(code, deq) - (double)x;
            rsq += (double)x * (double)x;
            rerr += d * d;
        }
        st.sum_sq += rsq;
        st.sum_err += rerr;
        if (rsq > 0.0) {
            const double rel = std::sqrt(rerr / rsq);
            if (rel > st.worst_row_rel) st.worst_row_rel = rel;
        }
    }
    return st;
}

// Activation tile -> (amax, encode multiplier, the DEQUANT factor the device
// publishes in `scale_dev[0]`). Kept here so the host gate and selftest_i8 derive
// the exact same numbers the device reduction does; `deq` goes through
// i8_act_scale_from_amax so no caller can accidentally publish the encoder.
inline void i8_act_amax_ref(const float* src, uint64_t n, float* amax, float* enc,
                            float* deq) {
    float m = 0.0f;
    for (uint64_t i = 0; i < n; i++) m = std::fmax(m, std::fabs(src[i]));
    *amax = m;
    *enc = i8_encode_from_amax(m);
    *deq = i8_act_scale_from_amax(m);
}

// Pass 2's re-reduction of the partial maxima. A max is order-independent, but
// the kernel and the host replay use this one spelling so they cannot disagree.
DS_LT_HD inline float i8_partials_max(const float* part, unsigned int npart) {
    float mx = 0.0f;
    for (unsigned int i = 0; i < npart; i++) mx = fmaxf(mx, part[i]);
    return mx;
}

// The three numbers pass 2 derives from the tile amax, in one struct: the amax
// itself (the gate prints it), the ENCODER the codes are produced with, and the
// DEQUANT factor the slot publishes. The kernel, the host replay in selftest_i8
// and the device gate's expectation all call this function, so the direction of
// the slot is expressed exactly once (the 2026-10-21 failure was a second
// spelling at the launch site: the kernel wrote `enc` where the epilogue reads a
// dequant factor).
struct I8ActFactors {
    float amax = 0.0f;
    float enc = 1.0f;   // multiply an element by this to get its code
    float slot = 1.0f;  // publish this in scale_dev[0]; the epilogue multiplies by it
};

DS_LT_HD inline I8ActFactors i8_act_factors_from_amax(float amax) {
    I8ActFactors f;
    f.amax = amax;
    f.enc = i8_encode_from_amax(amax);
    f.slot = i8_act_scale_from_amax(amax);
    return f;
}

DS_LT_HD inline I8ActFactors i8_act_factors(const float* part, unsigned int npart) {
    return i8_act_factors_from_amax(i8_partials_max(part, npart));
}

// The activation quantizer's two-launch parameter tuple. Pass 1 (partial maxima)
// and pass 2 (re-reduce, publish the factor, encode) read the SAME values, so the
// ABI builds this tuple ONCE per call and both launches take their fields from it:
// a pass-2 `npart` that disagreed with the pass-1 grid, or a pass-2 input that was
// not pass 1's output buffer, is unrepresentable instead of a race to debug.
struct I8ActArgs {
    const float* src = nullptr;    // f32 tile, row-major [rows][k], n = rows*k
    unsigned long long n = 0;      // elements
    float* part = nullptr;         // kI8ActPartMax partial maxima; pass 1 writes
    unsigned int npart = 0;        // == pass-1 grid; pass 2 re-reduces [0, npart)
    signed char* out = nullptr;    // n int8 codes
    float* scale = nullptr;        // one f32: the DEQUANT factor the epilogue reads
};

// The grid both launches use: one block per kI8ActThreads elements, capped at
// kI8ActPartMax blocks (each block then walks its slice grid-stride).
inline unsigned int i8_act_partial_count(unsigned long long n) {
    if (n == 0) return 0;
    unsigned long long blocks =
        (n + (unsigned long long)kI8ActThreads - 1) / (unsigned long long)kI8ActThreads;
    if (blocks > (unsigned long long)kI8ActPartMax) blocks = kI8ActPartMax;
    if (blocks == 0) blocks = 1;
    return (unsigned int)blocks;
}

// Build the tuple the ABI launches from. `part`, `out` and `scale` are device
// pointers in production and host storage in selftest_i8; the shape is the same.
inline I8ActArgs i8_act_args(const float* src, unsigned long long n, float* part,
                             signed char* out, float* scale) {
    I8ActArgs a;
    a.src = src;
    a.n = n;
    a.part = part;
    a.npart = i8_act_partial_count(n);
    a.out = out;
    a.scale = scale;
    return a;
}

// Host replay of the two-launch sequence, in stream order, over the ABI's own
// argument tuple: pass 1 fills one partial maximum per block from that block's
// grid-stride slice, then pass 2 re-reduces EVERY partial (a short `npart` would
// drop the tile's loudest block), publishes the dequant factor and encodes. The
// device kernels are the same arithmetic in the same order; the replay is what
// lets a CPU-only gate pin the launch order, the partial coverage and the
// published-slot direction, none of which a host reference that bypasses the
// kernels can see (a __global__ cannot be executed without a device).
inline void i8_act_quant_replay(const I8ActArgs& args) {
    if (args.npart == 0 || args.npart > kI8ActPartMax) return;
    // Pass 1: one partial maximum per block, reduced over that block's threads.
    // Each thread walks its own grid-stride slice exactly like the kernel's
    // `blockIdx.x*blockDim.x + threadIdx.x` start, so every element is visited
    // once and a max outside the first sweep is still seen.
    for (unsigned int b = 0; b < args.npart; b++) {
        float mx = 0.0f;
        for (unsigned int t = 0; t < kI8ActThreads; t++) {
            for (unsigned long long i = (unsigned long long)b * kI8ActThreads + t;
                 i < args.n; i += (unsigned long long)args.npart * kI8ActThreads)
                mx = std::fmax(mx, std::fabs(args.src[i]));
        }
        args.part[b] = mx;
    }
    const float mx = i8_partials_max(args.part, args.npart);
    const I8ActFactors f = i8_act_factors_from_amax(mx);
    args.scale[0] = f.slot;
    for (unsigned long long i = 0; i < args.n; i++)
        args.out[i] = (signed char)i8_code(args.src[i] * f.enc);
}

// Exact integer reference for one int8 GEMM: the s32 accumulator is the plain
// int64 sum of code products (CUDA_R_32I wraps only above 2^31, which no served
// shape reaches: 4096 * 127 * 127 = 6.6e7). A: row-major [m][k] ld=lda.
inline void i8_gemm_ref(const int8_t* a, const int8_t* b, uint32_t m, uint32_t n,
                        uint32_t k, uint32_t lda, int64_t* d) {
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            int64_t acc = 0;
            const int8_t* ar = a + (size_t)i * lda;
            const int8_t* br = b + (size_t)j * k;
            for (uint32_t t = 0; t < k; t++) acc += (int64_t)ar[t] * (int64_t)br[t];
            d[(size_t)i * n + j] = acc;
        }
    }
}

// The epilogue's arithmetic, one element, in the exact order the kernel uses:
// one f32 multiply for the scale product, one for the accumulator conversion.
// The s32 -> f32 conversion rounds once (relative 2^-24), five orders of
// magnitude below the int8 quantization it carries, so it can never be the
// numeric cause of a drift-gate failure.
DS_LT_HD inline float i8_epilogue_elem(int32_t acc, float a_scale, float w_scale) {
    const float s = a_scale * w_scale;
    return (float)acc * s;
}

// The epilogue's addressing rule: reads the tight s32 [m][n] staging buffer,
// writes the caller's f32 [m][ldd] view, never touching columns [n, ldd).
inline uint64_t i8_epilogue_offset(uint64_t row, uint64_t col, uint64_t ldd) {
    return row * ldd + col;
}

// The s32 staging buffer narrows the exact int64 dot to int32 (no served shape
// reaches 2^31: 4096 * 127 * 127 = 6.6e7), so the reference takes the int64 dot
// and applies the same narrowing the GEMM's CUDA_R_32I output performs.
inline uint64_t i8_epilogue_ref(const int64_t* c, float* d, uint64_t rows, uint64_t cols,
                                uint64_t ldd, const float* a_scale,
                                const float* w_scale) {
    uint64_t written = 0;
    for (uint64_t i = 0; i < rows; i++) {
        for (uint64_t j = 0; j < cols; j++) {
            d[i8_epilogue_offset(i, j, ldd)] = i8_epilogue_elem(
                (int32_t)c[i * cols + j], a_scale[0], w_scale[j]);
            written++;
        }
    }
    return written;
}

// Device-gate staging contract of the int8 path (same discipline as the fp8
// GateStagingBytes: one struct the allocation, the copies and the descriptor
// spans all read, so they cannot drift apart).
struct I8StagingBytes {
    uint64_t a_f32 = 0;      // f32 activation payload: m*lda elements, 4 B each
    uint64_t a_i8 = 0;       // int8 activation codes: m*lda bytes
    uint64_t b_i8 = 0;       // int8 weight codes: n*k bytes
    uint64_t c_i32 = 0;      // s32 GEMM output: m*n*4 B
    uint64_t d_f32 = 0;      // f32 epilogue output: m*ldd*4 B
    uint64_t a_scale = 0;    // 4 B (one per-tensor factor)
    uint64_t w_scale = 0;    // n*4 B (per-row; per-tensor mode writes n copies)
};

inline I8StagingBytes i8_staging_bytes(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                                       uint32_t ldd) {
    I8StagingBytes b;
    b.a_f32 = (uint64_t)m * (uint64_t)lda * sizeof(float);
    b.a_i8 = (uint64_t)m * (uint64_t)lda;
    b.b_i8 = (uint64_t)n * (uint64_t)k;
    b.c_i32 = (uint64_t)m * (uint64_t)n * sizeof(int32_t);
    b.d_f32 = (uint64_t)m * (uint64_t)ldd * sizeof(float);
    b.a_scale = sizeof(float);
    b.w_scale = (uint64_t)n * sizeof(float);
    return b;
}

// ---------------------------------------------------------------------------
// S-Fr3 (IG_DENSE_BF16=1, default off): bf16 x bf16 -> f32 cuBLASLt GEMM for
// the four legacy q8_0 projections of the R=8 batch lane
// ---------------------------------------------------------------------------
//
// The four sites -- kv_a [512,4096], idx_kv [256,4096], idx_sc [256,4096] and
// idx_proj [64,4096] -- ship the 16-token tiled DP4A kernel
// (`matmul_q8_0_preqn`, ~37 us per launch at M=8, nsys per S-Fr3) while vLLM's
// dense default is bf16 weights + cuBLASLt. This section is that route: the
// q8_0 container is dequantized ONCE AT LOAD into bf16 (2 B/param), the
// activation tile is cast to bf16 per call, and the GEMM is ONE cuBLASLt
// launch with CUBLAS_COMPUTE_32F writing f32 -- the destination type every
// consumer of those four sites already reads, so there is no epilogue, no s32
// staging and no scratch buffer (unlike the int8/fp8 entries).
//
// Numerics. The conversion is lossy by exactly ONE bf16 round: q8_0's own f32
// decode (int8 code * f16 block scale) is the reference, so the weight error
// reported here is measured against that container, never against the original
// f32 weights. bf16 keeps 7 explicit mantissa bits (8 significant), i.e. a
// relative step of 2^-7 per binade; round-to-nearest-even then gives an RMS
// error of 2^-8/sqrt(3) = 2.26e-3 at worst (a value just above a power of two)
// and 1.6e-3 on a Gaussian payload, which is what `selftest_bf16` and the load
// path measure. The activation cast has the same floor, so a correct run lands
// at ~sqrt(2)*1.6e-3 = 2.3e-3 end to end -- 5.4x below the int8 arm's 8.67e-3
// weight error and 5x below its 1.2e-2 end-to-end, and 15x below the e4m3
// arm's per-element floor. This path is therefore still NOT bitwise against the
// q8_0 kernel: the drift gate (top-1 >= 0.95, distinct tokens >= 80%,
// max|dlogit| <= 2.4736) is the acceptance criterion.
//
// One more property is load-bearing for the report: idx_proj's resident weight
// in THIS engine is f32 (`Dsv4IdxW::proj`, `upload_f16_as_f32`), not a q8_0
// container, so its cache is built by the f32 -> bf16 cast entry and its error
// is measured against that f32 tensor. Both conversions share one device pack
// kernel shape and one stat accumulator, so the report numbers are comparable.
constexpr int kBF16MinArch = 80;  // bf16 tensor cores on Ampere and newer
// The conversion floor above: ceiling the host reference and the load path
// enforce on a real tensor. 2.6e-3 sits 1.15x above the WORST-case binade
// (2.26e-3) and 1.55x above the measured Gaussian payload, i.e. it accepts any
// correctly rounded bf16 pass; a truncating conversion (always round down)
// lands at ~2x the RMS -- 3.2e-3 measured, biased low -- and is refused.
constexpr double kBF16WeightQuantCeilingRelRms = 2.6e-3;
constexpr double kBF16ActQuantCeilingRelRms = 2.6e-3;
// Device numeric gate, per served shape. The WIRE check compares the device
// output against an fp64 GEMM of the SAME bf16 operands (read back from the
// device), so the only difference left is f32 accumulation: for K=4096 with
// random-sign products the relative error is float-epsilon sized (~1e-7), and
// the ceiling is 1e-4 so a descriptor/stride/type wiring bug cannot hide under
// it. The FORMAT check compares the same output against an fp64 GEMM of the f32
// operands the conversion consumed, i.e. it IS the bf16 conversion error:
// sqrt(2)*1.6e-3 = 2.3e-3 measured, 5e-3 ceiling (1.6x above the worst-case
// binade, and below the 4.5e-3 a truncating pass would produce).
constexpr double kBF16WireGateRelRms = 1.0e-4;
constexpr double kBF16FormatGateRelRms = 5.0e-3;

// The bf16 descriptor derivation IS the fp8 path's: same operand roles, same
// layouts (A row-major [m][k] ld=lda op N, B row-major [n][k] ld=k op T,
// C/D row-major [m][n] ld=ldd), only the element types change (bf16 in, f32
// out). One derivation, no second spelling -- the host test replays this one.
// (The gate's shape table lives in the .cu: it carries one extra column, the
// weight SOURCE -- q8_0 container vs resident f32 -- which is a device-gate
// concern, not part of the derivation.)
inline Plan bf16_plan_for(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                          uint32_t ldd) {
    return plan_for(m, n, k, lda, ldd);
}

// Per-row conversion reference: f32 source row -> bf16 code (round-nearest-
// even, bit-exact with __float2bfloat16 via bf16_bits) with the error measured
// against the f32 value it came from. Mirrors the device pack kernel element
// for element, so the load path's report and this reference cannot drift.
struct Bf16QuantStats {
    double sum_sq = 0.0;
    double sum_err = 0.0;
    float max_abs_err = 0.0f;
    double worst_row_rel = 0.0;
    uint64_t rows = 0;
    uint64_t worst_row = 0;
    uint64_t nonfinite = 0;
};

inline Bf16QuantStats bf16_quant_ref(const float* src, uint64_t rows, uint64_t k,
                                     uint16_t* dst) {
    Bf16QuantStats st;
    st.rows = rows;
    for (uint64_t r = 0; r < rows; r++) {
        const float* row = src + r * k;
        uint16_t* out = dst + r * k;
        double rsq = 0.0;
        double rerr = 0.0;
        for (uint64_t i = 0; i < k; i++) {
            const float x = row[i];
            const uint16_t bits = bf16_bits(x);
            out[i] = bits;
            const double d = (double)bf16_value(bits) - (double)x;
            rsq += (double)x * (double)x;
            rerr += d * d;
            if (!(std::fabs(x) <= 3.402823466e38f)) st.nonfinite++;
            const float ae = (float)std::fabs(d);
            if (ae > st.max_abs_err) st.max_abs_err = ae;
        }
        st.sum_sq += rsq;
        st.sum_err += rerr;
        if (rsq > 0.0) {
            const double rel = std::sqrt(rerr / rsq);
            if (rel > st.worst_row_rel) {
                st.worst_row_rel = rel;
                st.worst_row = r;
            }
        }
    }
    return st;
}

inline double bf16_rel_rms(const Bf16QuantStats& st) {
    return st.sum_sq > 0.0 ? std::sqrt(st.sum_err / st.sum_sq) : 0.0;
}

// Exact fp64 GEMM over bf16 bit patterns: the reference the device's f32
// accumulator is checked against, and the reason a bf16 wire check can be
// tight (the operand VALUES are exact; only the accumulation order differs).
// A: row-major [m][k] row stride lda; B: row-major [n][k] ld = k; D: row-major
// [m][n] row stride ldd -- the plan's addressing rule, so the strided views
// the engine passes are exercised rather than a tight special case.
inline void bf16_gemm_ref(const uint16_t* a, const uint16_t* b, uint32_t m,
                          uint32_t n, uint32_t k, uint32_t lda, uint32_t ldd,
                          double* d) {
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            double acc = 0.0;
            const uint16_t* ar = a + (size_t)i * lda;
            const uint16_t* br = b + (size_t)j * k;
            for (uint32_t t = 0; t < k; t++)
                acc += (double)bf16_value(ar[t]) * (double)bf16_value(br[t]);
            d[(size_t)i * ldd + j] = acc;
        }
    }
}

// rel-RMS of a device f32 [m][ldd] output against that fp64 reference, over the
// real columns only (the padding [n, ldd) is never written by the GEMM, so
// including it would measure uninitialized memory). Shared by the CPU selftest
// and the device gate so both report one number.
inline double bf16_gemm_rel_rms(const double* ref, const float* got, uint32_t m,
                                uint32_t n, uint32_t ldd) {
    double num = 0.0;
    double den = 0.0;
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < n; j++) {
            const double r = ref[(size_t)i * ldd + j];
            const double g = (double)got[(size_t)i * ldd + j];
            num += (g - r) * (g - r);
            den += r * r;
        }
    }
    return den > 0.0 ? std::sqrt(num / den) : -1.0;
}

// Device-gate staging contract of the bf16 path (same discipline as the other
// two: one struct the allocation, the copy and the descriptor spans read).
struct Bf16StagingBytes {
    uint64_t a_f32 = 0;   // f32 activation payload: m*lda elements, 4 B each
    uint64_t a_bf16 = 0;  // bf16 activation tile: m*lda elements, 2 B each
    uint64_t b_bf16 = 0;  // bf16 weights: n*k elements, 2 B each
    // f32 weight source: n*k elements, 4 B each. Only the gate's f32-source
    // shape (idx_proj) stages it -- that shape converts a resident f32 tensor,
    // so the ABI's cast_w must read n*k floats, NOT the m*k activation tile
    // (staging the activation buffer there would be an out-of-bounds read of a
    // smaller buffer, which is exactly the class of mistake this struct exists
    // to make unspellable).
    uint64_t b_f32 = 0;
    uint64_t d_f32 = 0;   // f32 GEMM output: m*ldd elements, 4 B each
};

inline Bf16StagingBytes bf16_staging_bytes(uint32_t m, uint32_t n, uint32_t k,
                                           uint32_t lda, uint32_t ldd) {
    Bf16StagingBytes b;
    b.a_f32 = (uint64_t)m * (uint64_t)lda * sizeof(float);
    b.a_bf16 = (uint64_t)m * (uint64_t)lda * sizeof(uint16_t);
    b.b_bf16 = (uint64_t)n * (uint64_t)k * sizeof(uint16_t);
    b.b_f32 = (uint64_t)n * (uint64_t)k * sizeof(float);
    b.d_f32 = (uint64_t)m * (uint64_t)ldd * sizeof(float);
    return b;
}

// Device-gate staging contract. The numeric gate feeds the ABI through five
// device buffers; their byte counts live here so the allocation, the
// host->device copy and the descriptor spans cannot drift apart. The
// 2026-10-21 lease failure was exactly that drift: the f32 activation staging
// buffer was allocated a_elems*2 bytes (a 2-byte-per-element spelling) while
// the copy moved a_elems*sizeof(float)=4*a_elems bytes, so every gate shape
// stopped at the staging copy with the ABI's DS_LT_ERR_CUDA=7 before
// cublasLtMatmul was ever reached. Pinned by selftest_gate_buffers().
struct GateStagingBytes {
    uint64_t a_f32 = 0;     // f32 activation payload: m*lda elements, 4 B each
    uint64_t b_fp8 = 0;     // e4m3 weight payload: n*banks*k bytes
    uint64_t d_bf16 = 0;    // bf16 output: m*ldd elements, 2 B each
    uint64_t aq_fp8 = 0;    // e4m3 activation: m*lda bytes
    uint64_t scale_f32 = 0; // per-output-channel dequant factors: n*banks*4 B
};

inline GateStagingBytes gate_staging_bytes(uint32_t m, uint32_t n, uint32_t k,
                                           uint32_t lda, uint32_t ldd,
                                           uint32_t banks = 1) {
    GateStagingBytes b;
    b.a_f32 = (uint64_t)m * (uint64_t)lda * sizeof(float);
    b.b_fp8 = (uint64_t)n * (uint64_t)banks * (uint64_t)k;
    b.d_bf16 = (uint64_t)m * (uint64_t)ldd * sizeof(uint16_t);
    b.aq_fp8 = (uint64_t)m * (uint64_t)lda;
    b.scale_f32 = (uint64_t)n * (uint64_t)banks * sizeof(float);
    return b;
}

}  // namespace ig_lt

#endif /* DSV4_DENSE_LT_PLAN_H */
