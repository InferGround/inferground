/* candidate_chain_cuda.cu - the device body of d41f_candidate_chain_decode.
 *
 * Contract: csrc/d41f_abi_candidate_chain.h. This file is the ONLY definition of
 * `d41f_candidate_chain_decode` and `d41f_candidate_chain_dispatch_kind` in a
 * build that compiles it; build.rs passes `-DD41F_CANDIDATECHAIN_DEVICE=1` to the
 * C++ translation units when it does, and csrc/candidate_chain_ops.cpp then
 * defines neither.
 *
 * One block, one thread: the chain is a few hundred blocks and 64 selected
 * tokens, and the point of the entry is that the score row never leaves the
 * device -- not that the reduction is parallel. Every stage is the host chain's
 * arithmetic, stage for stage:
 *   * block score = max over the visible columns (strict `>`, -inf start), then
 *     capped at the largest finite bf16 and rounded to bf16 (the host stores the
 *     block row as bf16 before the selection widens it again);
 *   * the last valid block is +inf;
 *   * block top-k = min(valid_blocks, topk_blocks) by the strict-`>` scan, then
 *     ascending by index, `-1` pads;
 *   * compact length = the sum of the selected blocks' visible columns;
 *   * the compact row is the selected blocks' columns at their slot offsets;
 *   * the token top-k reads the compact prefix, and the restore maps a compact
 *     index to `block * block_size + column` (`-1` when the slot is a pad).
 */

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_candidate_chain.h"
#include "d41f_internal.h"

namespace {

/* Block count cap: a row's blocks are ceil(valid / block_size); the prompt
 * forward's rows are at most 512 compressed tokens wide, so 512 blocks cover
 * every shape this port runs. The cap bounds the kernel's static shared arrays
 * (s_block, s_used, s_picked). */
constexpr int kMaxBlocks = 512;
constexpr int kMaxCompact = 1024;

__device__ __forceinline__ float widen(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

/* f32 -> bf16 round-to-nearest-even, then back to f32: the host's bf16 block row. */
__device__ __forceinline__ float round_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    bits &= 0xffff0000u;
    return __uint_as_float(bits);
}

__global__ void candidate_chain_kernel(const uint16_t *scores, const int32_t *valid_lens,
                                       int32_t s_kv, int32_t block_size, int32_t topk_blocks,
                                       int32_t top_k, int32_t *blocks, int32_t *valid_blocks,
                                       int32_t *indices, int32_t *selected, int32_t *extra_len,
                                       int32_t mode, int32_t compact_width, float *ws_compact,
                                       uint8_t *ws_used) {
    constexpr int kMaxThreads = 256;
    __shared__ float s_block[kMaxBlocks];
    __shared__ float s_compact[kMaxCompact];
    __shared__ char s_used[kMaxBlocks];
    __shared__ char s_used_compact[kMaxCompact];
    __shared__ int32_t s_compact_idx[kMaxCompact];
    // Thread 0's working arrays live in shared memory: a local array is per
    // thread, so `picked[kMaxBlocks]` would reserve 16 KB for each of the 256
    // threads of every block (gigabytes across a batched launch).
    __shared__ int32_t s_picked[kMaxBlocks];
    __shared__ int32_t s_restored[kMaxCompact];
    __shared__ float s_best_value[kMaxThreads];
    __shared__ int32_t s_best_index[kMaxThreads];
    __shared__ int32_t s_compact_len;
    __shared__ int32_t s_take;
    __shared__ int32_t s_stop;
    __shared__ int32_t s_stage_stop;
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);
    if (tid == 0) {
        s_stage_stop = 0;
    }
    // One block per query row: the batch's row stride is the valid width.
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (mode == 100) {
        // Debug stage 0: publish zeros and return without touching shared memory
        // or the workspace, so a fault here is the buffer's life, not the fill.
        if (tid == 0) {
            for (int32_t t = 0; t < top_k; ++t) {
                indices[t] = 0;
            }
            selected[0] = 0;
            extra_len[0] = 0;
        }
        return;
    }
    const int32_t row_valid = valid_lens[row];
    const int32_t row_blocks = (row_valid + block_size - 1) / block_size;
    scores += row * s_kv;
    blocks += row * topk_blocks;
    valid_blocks += row;
    indices += row * top_k;
    selected += row;
    extra_len += row;
    // Above the shared cap the caller supplies a workspace: one compact row and
    // one used set per block, in global memory.
    // The workspace decides the path, not the width: a caller that supplies one
    // (the prompt forward) wants it, and a caller that does not (the decode's
    // 512-wide shape) gets the shared arrays.
    const bool large = ws_compact != nullptr && ws_used != nullptr;
    float *compact_row = large ? ws_compact + row * static_cast<int64_t>(compact_width) : s_compact;
    uint8_t *used_row = large ? ws_used + row * static_cast<int64_t>(compact_width) : reinterpret_cast<uint8_t *>(s_used_compact);
    if (mode == 115) {
        // Debug: what the kernel actually received (block 0, thread 0).
        if (row == 0 && tid == 0) {
            printf("CHAIN-PTRS compact_width=%d ws_comp=%p ws_used=%p used_row=%p large=%d\n",
                   compact_width, static_cast<void *>(ws_compact), static_cast<void *>(ws_used),
                   static_cast<void *>(used_row), static_cast<int>(large));
        }
        return;
    }
    // Shared memory is not zeroed by the launch: the used sets are this kernel's
    // only state that must start empty, and a stale byte here is a silently
    // skipped candidate.
    for (int32_t i = tid; i < kMaxBlocks; i += nt) {
        s_used[i] = 0;
    }
    if (mode == 112) {
        // Debug stage 12: only the shared used set was zeroed.
        if (tid == 0) {
            for (int32_t t = 0; t < top_k; ++t) {
                indices[t] = 0;
            }
            selected[0] = 0;
        }
        return;
    }
    if (mode == 114) {
        // Debug stage 14: one byte of this row's used region, to test the base
        // pointer without the loop's bound.
        if (tid == 0) {
            used_row[0] = 0;
            for (int32_t t = 0; t < top_k; ++t) {
                indices[t] = 0;
            }
            selected[0] = 0;
        }
        return;
    }
    for (int32_t i = tid; i < compact_width; i += nt) {
        used_row[i] = 0;
    }
    __syncthreads();
    if (mode == 113) {
        // Debug stage 13: the workspace used sets were zeroed, the compact row not.
        if (tid == 0) {
            for (int32_t t = 0; t < top_k; ++t) {
                indices[t] = 0;
            }
            selected[0] = 0;
        }
        return;
    }
    if (tid == 0) {
        const float kf32_max = widen(0x7f7fu);   // the largest finite bf16
        const float plus_inf = widen(0x7f80u);
        const float minus_inf = widen(0xff80u);
        if (mode == 0) {
            // 1. Block scores, rounded to bf16 exactly as the host's block row is.
            for (int32_t b = 0; b < row_blocks && b < kMaxBlocks; ++b) {
                const int64_t start = static_cast<int64_t>(b) * block_size;
                int64_t stop = start + block_size;
                if (stop > row_valid) {
                    stop = row_valid;
                }
                float best = minus_inf;
                for (int64_t col = start; col < stop; ++col) {
                    const float value = widen(scores[col]);
                    if (value > best) {
                        best = value;
                    }
                }
                if (best > kf32_max) {
                    best = kf32_max;
                }
                if (row_valid > 0 && b == row_blocks - 1) {
                    best = plus_inf;
                }
                s_block[b] = round_bf16(best);
            }
            // 2. The block top-k, strict `>` with the lower index on a tie.
            const int32_t keep = row_blocks < topk_blocks ? row_blocks : topk_blocks;
            int32_t *picked = s_picked;
            for (int32_t b = 0; b < keep; ++b) {
                int32_t best = -1;
                for (int32_t i = 0; i < row_blocks && i < kMaxBlocks; ++i) {
                    if (s_used[i]) {
                        continue;
                    }
                    if (best < 0 || s_block[i] > s_block[best]) {
                        best = i;
                    }
                }
                if (best < 0) {
                    break;
                }
                s_used[best] = 1;
                picked[b] = best;
            }
            // Ascending by index, which is the reference's sorted_index layout.
            for (int32_t a = 1; a < keep; ++a) {
                const int32_t key = picked[a];
                int32_t b = a - 1;
                while (b >= 0 && picked[b] > key) {
                    picked[b + 1] = picked[b];
                    --b;
                }
                picked[b + 1] = key;
            }
            for (int32_t b = 0; b < topk_blocks; ++b) {
                blocks[b] = b < keep ? picked[b] : -1;
            }
            valid_blocks[0] = row_blocks;
        }
        // 3. The compact length: the selected blocks' visible columns.
        int32_t compact_len = 0;
        for (int32_t slot = 0; slot < topk_blocks; ++slot) {
            const int32_t block = blocks[slot];
            if (block < 0) {
                continue;
            }
            int32_t remaining = row_valid - block * block_size;
            if (remaining < 0) {
                remaining = 0;
            } else if (remaining > block_size) {
                remaining = block_size;
            }
            compact_len += remaining;
        }
        // 4. The compact row at the slot offsets, -inf outside the visible columns.
        const int32_t compact_width = topk_blocks * block_size;
        for (int32_t c = 0; c < compact_width; ++c) {
            compact_row[c] = widen(0xff80u);
        }
        if (mode == 111) {
            // Debug stage 11: the used set and the compact row are zeroed; stop
            // before the block loop, so a fault here is the zeroing.
            for (int32_t t = 0; t < top_k; ++t) {
                indices[t] = 0;
            }
            selected[0] = 0;
            s_stage_stop = 1;
        }
        for (int32_t slot = 0; slot < topk_blocks && s_stage_stop == 0; ++slot) {
            const int32_t block = blocks[slot];
            if (block < 0) {
                continue;
            }
            const int64_t start = static_cast<int64_t>(block) * block_size;
            if (start >= row_valid) {
                continue;
            }
            int64_t visible = row_valid - start;
            if (visible > block_size) {
                visible = block_size;
            }
            for (int64_t j = 0; j < visible; ++j) {
                const int32_t at = slot * block_size + static_cast<int32_t>(j);
                if (at < compact_width) {
                    compact_row[at] = widen(scores[start + j]);
                }
            }
        }
        s_compact_len = compact_len;
        s_take = compact_len < top_k ? compact_len : top_k;
        s_stop = 0;
        if (mode == 101) {
            // Debug stage 1: the compact fill ran; publish zeros and stop, so a
            // fault in the top-k or the restore can be told apart from the fill.
            for (int32_t t = 0; t < top_k; ++t) {
                indices[t] = 0;
            }
            selected[0] = 0;
            s_stage_stop = 1;
        }
    }
    __syncthreads();
    if (s_stage_stop != 0) {
        return;
    }
    const int32_t compact_len = s_compact_len;
    const int32_t take = s_take;
    // The reference's own shortcut, one level down: a top-k of `compact_len`
    // entries out of `compact_len` is the identity, and the restore then maps
    // every compact position to its token. The 512-token decode is exactly this
    // case (compact_len <= top_k), so the fold is skipped rather than run as
    // 512 scans.
    if (take == compact_len) {
        if (tid == 0) {
            for (int32_t t = 0; t < take; ++t) {
                s_compact_idx[t] = t;
            }
        }
    } else
    // 5. The token top-k over the compact prefix: k strict-`>` scans, each one
    // parallel across the block (the row is up to a few thousand entries).
    for (int32_t t = 0; t < take; ++t) {
        float best = widen(0xff80u);
        int32_t best_index = -1;
        for (int32_t i = tid; i < compact_len; i += nt) {
            if (used_row[i]) {
                continue;
            }
            if (best_index < 0 || compact_row[i] > best) {
                best = compact_row[i];
                best_index = i;
            }
        }
        s_best_value[tid] = best;
        s_best_index[tid] = best_index;
        __syncthreads();
        for (int32_t stride = nt / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const int32_t a = s_best_index[tid];
                const int32_t b = s_best_index[tid + stride];
                const bool take_b =
                    b >= 0 && (a < 0 || s_best_value[tid + stride] > s_best_value[tid] ||
                               (s_best_value[tid + stride] == s_best_value[tid] && b < a));
                if (take_b) {
                    s_best_value[tid] = s_best_value[tid + stride];
                    s_best_index[tid] = b;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t winner = s_best_index[0];
            if (winner < 0) {
                s_compact_idx[t] = -1;
                s_stop = 1;
            } else {
                used_row[winner] = 1;
                s_compact_idx[t] = winner;
            }
        }
        __syncthreads();
        if (s_stop != 0) {
            break;
        }
    }
    // The compact indices are complete for every thread: thread 0 wrote the
    // identity fill above, and the top-k wrote one entry per scan behind its own
    // barrier. The restore below reads all of them, so the identity path needs
    // the barrier the top-k path already has.
    __syncthreads();
    // 6. Restore: compact position -> block * block_size + column. Every entry is
    // a pure function of its own compact index and the block row, so the block's
    // threads fill the row cooperatively; the decode's 512 entries were thread
    // 0's alone.
    int32_t *restored = s_restored;
    for (int32_t t = tid; t < take; t += nt) {
        int32_t value = -1;
        const int32_t compact_idx = s_compact_idx[t];
        if (compact_idx >= 0 && compact_idx < topk_blocks * block_size) {
            const int32_t slot = compact_idx / block_size;
            const int32_t block = blocks[slot];
            if (block >= 0) {
                value = block * block_size + (compact_idx % block_size);
            }
        }
        restored[t] = value;
    }
    __syncthreads();
    if (tid == 0) {
        // Ascending among the selected, then the `-1` pads: the layout the decode
        // attention masks against (the host chain's final sort). One thread runs
        // the compare-and-shift so the order is the recorded one; the other
        // threads only read the sorted row.
        for (int32_t a = 1; a < take; ++a) {
            const int32_t key = restored[a];
            int32_t b = a - 1;
            while (b >= 0 && restored[b] > key) {
                restored[b + 1] = restored[b];
                --b;
            }
            restored[b + 1] = key;
        }
        selected[0] = take;
        extra_len[0] = take;
    }
    __syncthreads();
    // 7. Publish: every slot is `restored[t]` below `take` and `-1` above it, so
    // the whole block writes `indices` instead of thread 0 walking `top_k`.
    for (int32_t t = tid; t < top_k; t += nt) {
        indices[t] = t < take ? restored[t] : -1;
    }
}

int set_cuda_error(const char *where, cudaError_t code) {
    char message[256];
    std::snprintf(message, sizeof(message), "candidate chain: %s failed: %s (%d)", where,
                  cudaGetErrorString(code), static_cast<int>(code));
    d41f_internal_set_error(message);
    return D41F_ERR_BACKEND;
}

}  // namespace

extern "C" int32_t d41f_candidate_chain_dispatch_kind(void) { return 1; }

extern "C" int32_t d41f_candidate_chain_decode(const d41f_tensor *scores,
                                               const d41f_tensor *valid_lens, d41f_tensor *blocks,
                                               d41f_tensor *valid_blocks, d41f_tensor *indices,
                                               d41f_tensor *selected, d41f_tensor *extra_len,
                                               int32_t mode, int32_t block_size,
                                               int32_t topk_blocks, int32_t top_k,
                                               void *workspace, int64_t workspace_bytes,
                                               void *stream) {
    int64_t valid = 0;
    const int32_t status = d41f_int_candidate_chain_validate(scores, valid_lens, blocks,
                                                             valid_blocks, indices, selected,
                                                             block_size, topk_blocks, top_k,
                                                             &valid);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t s_kv = valid;
    const int64_t num_blocks = (s_kv + block_size - 1) / block_size;
    if (num_blocks > kMaxBlocks) {
        char message[192];
        std::snprintf(message, sizeof(message),
                      "candidate chain: %lld blocks exceed the kernel's %d bound",
                      static_cast<long long>(num_blocks), kMaxBlocks);
        d41f_internal_set_error(message);
        return D41F_ERR_UNSUPPORTED;
    }
    auto stream_handle = reinterpret_cast<cudaStream_t>(stream);
    // 101/102 are the debugging stages (fill only / fill + top-k) that the
    // device body accepts on top of the two production modes.
    if (mode != 0 && mode != 1 && mode != 100 && mode != 101 && mode != 102 && mode != 111 &&
        mode != 112 && mode != 113 && mode != 114 && mode != 115) {
        char message[96];
        std::snprintf(message, sizeof(message), "candidate chain: mode %d is not 0 or 1",
                      static_cast<int>(mode));
        d41f_internal_set_error(message);
        return D41F_ERR_INVALID;
    }
    // One block per row, 256 threads each: the block stages run on thread 0
    // (tens of blocks per row) and the token top-k is parallel across the block.
    const int64_t rows = scores->shape[0];
    if (rows < 1) {
        d41f_internal_set_error("candidate chain: no rows");
        return D41F_ERR_SHAPE;
    }
    const int32_t compact_width = topk_blocks * block_size;
    float *ws_compact = nullptr;
    uint8_t *ws_used = nullptr;
    if (compact_width > kMaxCompact) {
        const int64_t compact_bytes = rows * compact_width * 4;
        const int64_t used_bytes = rows * compact_width;
        if (workspace == nullptr ||
            workspace_bytes < compact_bytes + used_bytes) {
            char message[192];
            std::snprintf(message, sizeof(message),
                          "candidate chain: compact width %d needs %lld bytes of workspace, %lld "
                          "given",
                          static_cast<int>(compact_width),
                          static_cast<long long>(compact_bytes + used_bytes),
                          static_cast<long long>(workspace_bytes));
            d41f_internal_set_error(message);
            return D41F_ERR_INVALID;
        }
        // What the workspace really is: a host pointer the kernel cannot write
        // is exactly the fault the stage bisect reports.
        cudaPointerAttributes attr{};
        const cudaError_t queried = cudaPointerGetAttributes(&attr, workspace);
        if (queried == cudaSuccess) {
            std::printf("CHAIN-WS type=%d device=%p host=%p size=%lld\n", static_cast<int>(attr.type),
                        attr.devicePointer, attr.hostPointer, static_cast<long long>(workspace_bytes));
            std::fflush(stdout);
        } else {
            std::printf("CHAIN-WS query failed: %s\n", cudaGetErrorString(queried));
            std::fflush(stdout);
            cudaGetLastError();
        }
        ws_compact = static_cast<float *>(workspace);
        ws_used = reinterpret_cast<uint8_t *>(static_cast<uint8_t *>(workspace) + compact_bytes);
    }
    candidate_chain_kernel<<<static_cast<unsigned>(rows), 256, 0, stream_handle>>>(
        static_cast<const uint16_t *>(scores->data),
        static_cast<const int32_t *>(valid_lens->data), static_cast<int32_t>(s_kv), block_size,
        topk_blocks, top_k, static_cast<int32_t *>(blocks->data),
        static_cast<int32_t *>(valid_blocks->data), static_cast<int32_t *>(indices->data),
        static_cast<int32_t *>(selected->data),
        extra_len != nullptr ? static_cast<int32_t *>(extra_len->data) : static_cast<int32_t *>(selected->data),
        mode, compact_width, ws_compact, ws_used);
    const cudaError_t launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        return set_cuda_error("launch", launched);
    }
    d41f_internal_set_error("");
    return D41F_OK;
}
