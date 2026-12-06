/*
 * R2 D (MTP): NextN input combine.
 *
 * x[row, lane, :] = bf16(e[row, :] + h[row, lane, :]) for the four mHC lanes,
 * computed in place over h. Each element is summed in F32 and rounded to
 * nearest-even, which matches a BF16 tensor add (SGLang deepseek_v4_nextn:
 * `e.unsqueeze(-2) + h`).
 */
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

static __global__ void pro_hc4_broadcast_add(
        __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ embed) {
    constexpr uint32_t width = 7168;
    const uint32_t row = blockIdx.x;
    const uint32_t column = blockIdx.y * blockDim.x + threadIdx.x;
    const float value = __bfloat162float(embed[row * width + column]);
    __nv_bfloat16* row_hidden = hidden + row * (4 * width) + column;
    #pragma unroll
    for (uint32_t lane = 0; lane < 4; ++lane) {
        const float sum = value + __bfloat162float(row_hidden[lane * width]);
        row_hidden[lane * width] = __float2bfloat16_rn(sum);
    }
}

extern "C" int ig_pro_hc4_broadcast_add(void* hidden, const void* embed, uint32_t rows) {
    // `hidden` points at the first of `rows` [4, 7168] rows to update.
    constexpr uint32_t width = 7168;
    constexpr uint32_t threads = 256;
    static_assert(width % threads == 0);
    if (!hidden || !embed || rows == 0 || rows > 8192) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    pro_hc4_broadcast_add<<<dim3(rows, width / threads), threads, 0, cudaStreamPerThread>>>(
        static_cast<__nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(embed));
    return static_cast<int>(cudaGetLastError());
}

/* R2 D-3d: the same combine on an explicit stream (graph capture). */
extern "C" int ig_pro_hc4_broadcast_add_on(void* hidden, const void* embed, uint32_t rows, void* stream) {
    constexpr uint32_t width = 7168;
    constexpr uint32_t threads = 256;
    if (!hidden || !embed || rows == 0 || rows > 8192 || !stream) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    pro_hc4_broadcast_add<<<dim3(rows, width / threads), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(embed));
    return static_cast<int>(cudaGetLastError());
}

/*
 * R2 D-3d: device-side EAGLE 1-1-2 acceptance after a verify replay.
 *
 * Lane A row i is span i's bonus row; lane B row j the draft row of the j-th
 * verify span, with b_of_a[i] = j or -1; counts = [rows_a, rows_b] is staged
 * per step so one captured graph serves every cohort. pairs_* are the in-graph argmax
 * pairs (f32 score, u32 token). For i < rows_a:
 *   accept[i]     = b >= 0 && tok_a[i] == drafts[b]
 *   next_bonus[i] = accept ? tok_b[b] : tok_a[i]
 *   select[i]     = accept ? 32 + b : i      (NextN row whose output drafts next)
 * tokens_a / tokens_b are the NextN lanes' input tokens (tok_a, tok_b), zero
 * on padding rows. A token outside the vocabulary sets status and reads as 0.
 */
static __device__ __forceinline__ int32_t pair_token(const uint2* pairs, uint32_t row, uint32_t* bad) {
    const uint32_t token = pairs[row].y;
    if (token >= 129280u) {
        atomicOr(bad, 1u);
        return 0;
    }
    return static_cast<int32_t>(token);
}

static __global__ void pro_mtp_accept(
        const uint2* __restrict__ pairs_a, const uint2* __restrict__ pairs_b,
        const int32_t* __restrict__ drafts, const int32_t* __restrict__ b_of_a,
        const int32_t* __restrict__ counts,
        int32_t* __restrict__ accept, int32_t* __restrict__ next_bonus, int32_t* __restrict__ select,
        int32_t* __restrict__ tokens_a, int32_t* __restrict__ tokens_b, uint32_t* __restrict__ status) {
    const uint32_t i = threadIdx.x;
    __shared__ uint32_t bad;
    const int32_t staged_a = counts[0], staged_b = counts[1];
    const uint32_t rows_a = staged_a < 0 ? 0u : min(static_cast<uint32_t>(staged_a), 32u);
    const uint32_t rows_b = staged_b < 0 ? 0u : min(static_cast<uint32_t>(staged_b), rows_a);
    if (i == 0) bad = (staged_a < 0 || staged_a > 32 || staged_b < 0 || staged_b > staged_a) ? 4u : 0u;
    __syncthreads();
    int32_t accepted = 0, bonus = 0, chosen = static_cast<int32_t>(i), token_a = 0, token_b = 0;
    if (i < rows_a) {
        token_a = pair_token(pairs_a, i, &bad);
        const int32_t b = b_of_a[i];
        if (b >= 0 && static_cast<uint32_t>(b) < rows_b) {
            const int32_t draft_next = pair_token(pairs_b, static_cast<uint32_t>(b), &bad);
            accepted = token_a == drafts[b];
            bonus = accepted ? draft_next : token_a;
            chosen = accepted ? 32 + b : static_cast<int32_t>(i);
        } else {
            if (b >= 0) atomicOr(&bad, 2u);
            bonus = token_a;
        }
    }
    if (i < rows_b) token_b = pair_token(pairs_b, i, &bad);
    accept[i] = accepted;
    next_bonus[i] = bonus;
    select[i] = chosen;
    tokens_a[i] = token_a;
    tokens_b[i] = token_b;
    __syncthreads();
    if (i == 0) *status = bad;
}

extern "C" int ig_pro_mtp_accept_on(
        const void* pairs_a, const void* pairs_b, const void* drafts, const void* b_of_a,
        const void* counts, void* accept, void* next_bonus, void* select,
        void* tokens_a, void* tokens_b, void* status, void* stream) {
    if (!pairs_a || !pairs_b || !drafts || !b_of_a || !counts || !accept || !next_bonus || !select
        || !tokens_a || !tokens_b || !status || !stream) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    pro_mtp_accept<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint2*>(pairs_a), static_cast<const uint2*>(pairs_b),
        static_cast<const int32_t*>(drafts), static_cast<const int32_t*>(b_of_a),
        static_cast<const int32_t*>(counts),
        static_cast<int32_t*>(accept), static_cast<int32_t*>(next_bonus), static_cast<int32_t*>(select),
        static_cast<int32_t*>(tokens_a), static_cast<int32_t*>(tokens_b), static_cast<uint32_t*>(status));
    return static_cast<int>(cudaGetLastError());
}

/*
 * R3 9.38: the accept over up to four 32-row verify lanes. Span i's rows are
 * lane 0 row i and, for lane k >= 1, row lane_of[(k - 1) * 32 + i] (or -1: the
 * span has no row there; lanes nest, so a missing row ends the span). Row k's
 * argmax verifies the staged draft of row k + 1: the span accepts drafts until
 * the first mismatch. accept[i] is the number of accepted drafts, next_bonus[i]
 * the argmax of the last accepted row (the bonus row when none), select[i] that
 * row in the lane-major [lanes * 32] NextN output. tokens[k] are lane k's NextN
 * input tokens (its rows' argmax), zero on padding rows. With two lanes the
 * results equal pro_mtp_accept's.
 */
struct MtpLanes {
    const uint2* pairs[4];
    const int32_t* drafts[3];
    int32_t* tokens[4];
};

static __global__ void pro_mtp_accept_lanes(
        MtpLanes lanes, uint32_t count, const int32_t* __restrict__ lane_of,
        const int32_t* __restrict__ counts,
        int32_t* __restrict__ accept, int32_t* __restrict__ next_bonus, int32_t* __restrict__ select,
        uint32_t* __restrict__ status) {
    const uint32_t i = threadIdx.x;
    __shared__ uint32_t bad;
    uint32_t rows[4] = {0u, 0u, 0u, 0u};
    uint32_t invalid = 0u;
    for (uint32_t k = 0; k < count; ++k) {
        const int32_t staged = counts[k];
        const uint32_t limit = k == 0 ? 32u : rows[k - 1];
        if (staged < 0 || static_cast<uint32_t>(staged) > limit) invalid = 4u;
        rows[k] = staged < 0 ? 0u : min(static_cast<uint32_t>(staged), limit);
    }
    if (i == 0) bad = invalid;
    __syncthreads();
    int32_t accepted = 0, bonus = 0, chosen = static_cast<int32_t>(i);
    if (i < rows[0]) {
        bonus = pair_token(lanes.pairs[0], i, &bad);
        for (uint32_t k = 1; k < count; ++k) {
            const int32_t b = lane_of[(k - 1) * 32u + i];
            if (b < 0) break;
            if (static_cast<uint32_t>(b) >= rows[k]) {
                atomicOr(&bad, 2u);
                break;
            }
            if (bonus != lanes.drafts[k - 1][b]) break;
            accepted = static_cast<int32_t>(k);
            bonus = pair_token(lanes.pairs[k], static_cast<uint32_t>(b), &bad);
            chosen = static_cast<int32_t>(k * 32u) + b;
        }
    }
    accept[i] = accepted;
    next_bonus[i] = bonus;
    select[i] = chosen;
    for (uint32_t k = 0; k < count; ++k) {
        lanes.tokens[k][i] = i < rows[k] ? pair_token(lanes.pairs[k], i, &bad) : 0;
    }
    __syncthreads();
    if (i == 0) *status = bad;
}

extern "C" int ig_pro_mtp_accept_lanes_on(
        const void* const* pairs, const void* const* drafts, void* const* tokens, uint32_t lanes,
        const void* lane_of, const void* counts, void* accept, void* next_bonus, void* select,
        void* status, void* stream) {
    if (!pairs || !drafts || !tokens || lanes < 2 || lanes > 4 || !lane_of || !counts || !accept
        || !next_bonus || !select || !status || !stream) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    MtpLanes bound{};
    for (uint32_t k = 0; k < lanes; ++k) {
        if (!pairs[k] || !tokens[k] || (k > 0 && !drafts[k - 1])) return static_cast<int>(cudaErrorInvalidValue);
        bound.pairs[k] = static_cast<const uint2*>(pairs[k]);
        bound.tokens[k] = static_cast<int32_t*>(tokens[k]);
        if (k > 0) bound.drafts[k - 1] = static_cast<const int32_t*>(drafts[k - 1]);
    }
    pro_mtp_accept_lanes<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        bound, lanes, static_cast<const int32_t*>(lane_of), static_cast<const int32_t*>(counts),
        static_cast<int32_t*>(accept), static_cast<int32_t*>(next_bonus), static_cast<int32_t*>(select),
        static_cast<uint32_t*>(status));
    return static_cast<int>(cudaGetLastError());
}

/* R2 D-3d: out[i] = in[select[i]] for 32 rows of `row_bytes` (a multiple of 16). */
static __global__ void pro_select_rows(
        const uint4* __restrict__ input, uint4* __restrict__ output, const int32_t* __restrict__ select,
        uint32_t row_words, uint32_t input_rows) {
    const uint32_t row = blockIdx.x;
    const int32_t source = select[row];
    if (source < 0 || static_cast<uint32_t>(source) >= input_rows) return;
    const uint4* from = input + static_cast<size_t>(source) * row_words;
    uint4* to = output + static_cast<size_t>(row) * row_words;
    for (uint32_t word = blockIdx.y * blockDim.x + threadIdx.x; word < row_words; word += gridDim.y * blockDim.x) {
        to[word] = from[word];
    }
}

extern "C" int ig_pro_select_rows_on(
        const void* input, void* output, const void* select, uint32_t rows, uint32_t input_rows,
        uint64_t row_bytes, void* stream) {
    if (!input || !output || !select || !stream || rows == 0 || rows > 32 || row_bytes == 0
        || row_bytes % 16 != 0 || row_bytes / 16 > 0xffffffffull) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    pro_select_rows<<<dim3(rows, 8), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(input), static_cast<uint4*>(output), static_cast<const int32_t*>(select),
        static_cast<uint32_t>(row_bytes / 16), input_rows);
    return static_cast<int>(cudaGetLastError());
}
