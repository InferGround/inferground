/* candidate_chain_ops.cpp - the candidate chain's shared gate and its host body,
 * composed from the reference entries the Rust chain already calls.
 *
 * Contract: csrc/d41f_abi_candidate_chain.h. The device body is
 * csrc/cuda/candidate_chain_cuda.cu; build.rs defines `D41F_CANDIDATECHAIN_DEVICE`
 * when that translation unit is compiled, and this file then defines neither the
 * dispatcher nor its dispatch-kind probe.
 *
 * Why composition: the port's host chain is exactly these `_ref` entries, so
 * building the host body out of them makes "the device body matches the host"
 * a statement about one implementation, not two transcriptions.
 */

#include <cstdarg>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>

#include "d41f_abi.h"
#include "d41f_abi_candidate_chain.h"
#include "d41f_abi_w4a_meta.h"
#include "d41f_internal.h"

namespace {

constexpr int32_t kDtypeF32 = 0;
constexpr int32_t kDtypeBf16 = 1;
constexpr int32_t kDtypeI32 = 5;

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

float widen(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

int64_t align_up(int64_t value, int64_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

d41f_tensor* as_tensor(d41f_tensor *t) { return t; }

}  // namespace

extern "C" int32_t d41f_int_candidate_chain_validate(const d41f_tensor *scores,
                                                     const d41f_tensor *valid_lens,
                                                     const d41f_tensor *blocks,
                                                     const d41f_tensor *valid_blocks,
                                                     const d41f_tensor *indices,
                                                     const d41f_tensor *selected,
                                                     int32_t block_size, int32_t topk_blocks,
                                                     int32_t top_k, int64_t *s_kv) {
    if (scores == nullptr || blocks == nullptr || valid_blocks == nullptr || indices == nullptr ||
        selected == nullptr) {
        return failf(D41F_ERR_INVALID, "candidate chain: a descriptor is null");
    }
    if (d41f_check_tensor(scores) != D41F_OK || d41f_check_tensor(blocks) != D41F_OK ||
        d41f_check_tensor(valid_blocks) != D41F_OK || d41f_check_tensor(indices) != D41F_OK ||
        d41f_check_tensor(selected) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (scores->dtype != kDtypeBf16 || scores->ndim != 2 || scores->shape[0] < 1) {
        return failf(D41F_ERR_SHAPE, "candidate chain: scores must be bf16 [rows, valid]");
    }
    const int64_t rows = scores->shape[0];
    if (block_size != 8 && block_size != 16) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "candidate chain: block_size %d, the chain is defined for 8 or 16",
                     static_cast<int>(block_size));
    }
    if (topk_blocks < 4 || topk_blocks % 4 != 0) {
        return failf(D41F_ERR_SHAPE, "candidate chain: topk_blocks %d is not a positive multiple of 4",
                     static_cast<int>(topk_blocks));
    }
    if (top_k < 1 || indices->ndim != 2 || indices->shape[0] != rows || indices->shape[1] != top_k) {
        return failf(D41F_ERR_SHAPE, "candidate chain: indices must be i32 [rows, %d]",
                     static_cast<int>(top_k));
    }
    if (blocks->ndim != 2 || blocks->shape[0] != rows || blocks->shape[1] != topk_blocks) {
        return failf(D41F_ERR_SHAPE, "candidate chain: blocks must be i32 [rows, %d]",
                     static_cast<int>(topk_blocks));
    }
    if (valid_blocks->ndim != 1 || valid_blocks->shape[0] < rows) {
        return failf(D41F_ERR_SHAPE, "candidate chain: valid_blocks must be i32 [rows]");
    }
    if (selected->ndim != 1 || selected->shape[0] < rows) {
        return failf(D41F_ERR_SHAPE, "candidate chain: selected must be i32 [rows]");
    }

    if (blocks->dtype != kDtypeI32 || valid_blocks->dtype != kDtypeI32 ||
        indices->dtype != kDtypeI32 || selected->dtype != kDtypeI32) {
        return failf(D41F_ERR_UNSUPPORTED, "candidate chain: every output must be i32");
    }
    if (valid_lens == nullptr || valid_lens->ndim != 1 || valid_lens->shape[0] != rows ||
        valid_lens->dtype != kDtypeI32) {
        return failf(D41F_ERR_SHAPE, "candidate chain: valid_lens must be i32 [rows]");
    }
    if (s_kv != nullptr) {
        *s_kv = scores->shape[1];
    }
    return D41F_OK;
}

#if !defined(D41F_CANDIDATECHAIN_DEVICE)
extern "C" int32_t d41f_candidate_chain_dispatch_kind(void) { return 0; }

static int32_t chain_one(const d41f_tensor *scores, d41f_tensor *blocks,
                         d41f_tensor *valid_blocks, d41f_tensor *indices, d41f_tensor *selected,
                         d41f_tensor *extra_len, int32_t mode, int32_t block_size,
                         int32_t topk_blocks, int32_t top_k, void *stream) {
    // The wrapper validated the batch; a row's descriptor carries its own valid
    // width in shape[1].
    const int64_t valid = scores->shape[1];
    int32_t rc = D41F_OK;
    if (mode != 0 && mode != 1) {
        return failf(D41F_ERR_INVALID, "candidate chain: mode %d is not 0 or 1", static_cast<int>(mode));
    }
    const int64_t num_blocks = align_up(valid, block_size) / block_size;
    const int64_t score_stride = align_up(num_blocks, 512);
    int32_t valid_block_count = 0;
    std::vector<int32_t> lens(1, static_cast<int32_t>(valid));
    d41f_tensor lens_t{};
    lens_t.data = lens.data();
    lens_t.shape[0] = 1;
    lens_t.stride[0] = 1;
    lens_t.ndim = 1;
    lens_t.dtype = kDtypeI32;
    int32_t *out_blocks = static_cast<int32_t *>(blocks->data);
    if (mode == 1) {
        // A consumer: the source's published set is the input.
        valid_block_count = static_cast<int32_t *>(valid_blocks->data)[0];
    } else {
    // 1. Block max, through the reference entry.
    std::vector<uint16_t> block_scores(static_cast<size_t>(score_stride), 0);
    std::vector<int32_t> vb(4, 0);
    std::vector<int32_t> task_ids(1, 0);
    std::vector<int32_t> num_tasks(1, 0);
    d41f_tensor scores_t{};
    scores_t.data = scores->data;
    scores_t.shape[0] = 1;
    scores_t.shape[1] = valid;
    scores_t.stride[0] = valid;
    scores_t.stride[1] = 1;
    scores_t.ndim = 2;
    scores_t.dtype = kDtypeBf16;
    d41f_tensor bs_t{};
    bs_t.data = block_scores.data();
    bs_t.shape[0] = 1;
    bs_t.shape[1] = num_blocks;
    bs_t.stride[0] = score_stride;
    bs_t.stride[1] = 1;
    bs_t.ndim = 2;
    bs_t.dtype = kDtypeBf16;
    d41f_tensor vb_t{};
    vb_t.data = vb.data();
    vb_t.shape[0] = 4;
    vb_t.stride[0] = 1;
    vb_t.ndim = 1;
    vb_t.dtype = kDtypeI32;
    d41f_tensor tid_t{};
    tid_t.data = task_ids.data();
    tid_t.shape[0] = 1;
    tid_t.stride[0] = 1;
    tid_t.ndim = 1;
    tid_t.dtype = kDtypeI32;
    d41f_tensor nt_t{};
    nt_t.data = num_tasks.data();
    nt_t.shape[0] = 1;
    nt_t.stride[0] = 1;
    nt_t.ndim = 1;
    nt_t.dtype = kDtypeI32;
    rc = d41f_candidate_block_max_ref(&scores_t, &lens_t, &bs_t, &vb_t, &tid_t, &nt_t,
                                      static_cast<int32_t>(valid), block_size, stream);
    if (rc != D41F_OK) {
        return rc;
    }
    valid_block_count = vb[0];
    // 2. Block top-k over the block scores (f32), the port's lower-index tie rule.
    const int32_t keep = valid_block_count < topk_blocks ? valid_block_count : topk_blocks;
    std::vector<float> block_f32(static_cast<size_t>(num_blocks > 0 ? num_blocks : 1), 0.0f);
    for (int64_t b = 0; b < num_blocks; ++b) {
        block_f32[static_cast<size_t>(b)] = widen(block_scores[static_cast<size_t>(b)]);
    }
    std::vector<int32_t> picked(static_cast<size_t>(keep > 0 ? keep : 1), -1);
    std::vector<float> picked_values(static_cast<size_t>(keep > 0 ? keep : 1), 0.0f);
    if (keep > 0) {
        d41f_tensor f32_t{};
        f32_t.data = block_f32.data();
        f32_t.shape[0] = num_blocks;
        f32_t.stride[0] = 1;
        f32_t.ndim = 1;
        f32_t.dtype = kDtypeF32;
        d41f_tensor pv_t{};
        pv_t.data = picked_values.data();
        pv_t.shape[0] = keep;
        pv_t.stride[0] = 1;
        pv_t.ndim = 1;
        pv_t.dtype = kDtypeF32;
        d41f_tensor pi_t{};
        pi_t.data = picked.data();
        pi_t.shape[0] = keep;
        pi_t.stride[0] = 1;
        pi_t.ndim = 1;
        pi_t.dtype = kDtypeI32;
        rc = d41f_topk_f32(&f32_t, &pv_t, &pi_t, keep, stream);
        if (rc != D41F_OK) {
            return rc;
        }
        // Ascending by index, which is the reference's `sorted_index` layout.
        for (int32_t a = 1; a < keep; ++a) {
            const int32_t key = picked[static_cast<size_t>(a)];
            int32_t b = a - 1;
            while (b >= 0 && picked[static_cast<size_t>(b)] > key) {
                picked[static_cast<size_t>(b + 1)] = picked[static_cast<size_t>(b)];
                --b;
            }
            picked[static_cast<size_t>(b + 1)] = key;
        }
    }
    for (int32_t b = 0; b < topk_blocks; ++b) {
        out_blocks[b] = b < keep ? picked[static_cast<size_t>(b)] : -1;
    }
    int32_t *out_vb = static_cast<int32_t *>(valid_blocks->data);
    out_vb[0] = valid_block_count;
    for (int32_t b = 1; b < 4 && b < valid_blocks->shape[0]; ++b) {
        out_vb[b] = 0;
    }
    }  // mode 0
    // 3. The compact length, through the reference entry.
    const int64_t cand_stride = align_up(topk_blocks, 8);
    std::vector<int32_t> cand_row(static_cast<size_t>(cand_stride), 0);
    for (int32_t b = 0; b < topk_blocks; ++b) {
        cand_row[static_cast<size_t>(b)] = out_blocks[b];
    }
    std::vector<int32_t> compact_lens(1, 0);
    d41f_tensor cand_t{};
    cand_t.data = cand_row.data();
    cand_t.shape[0] = 1;
    cand_t.shape[1] = topk_blocks;
    cand_t.stride[0] = cand_stride;
    cand_t.stride[1] = 1;
    cand_t.ndim = 2;
    cand_t.dtype = kDtypeI32;
    d41f_tensor cl_t{};
    cl_t.data = compact_lens.data();
    cl_t.shape[0] = 1;
    cl_t.stride[0] = 1;
    cl_t.ndim = 1;
    cl_t.dtype = kDtypeI32;
    rc = d41f_candidate_compact_lens_ref(&cand_t, &lens_t, &cl_t, topk_blocks, block_size, stream);
    if (rc != D41F_OK) {
        return rc;
    }
    const int32_t compact_len = compact_lens[0] > 0 ? compact_lens[0] : 0;
    // 4. The compact row: the selected blocks' visible columns, -inf elsewhere.
    const int32_t compact_width = topk_blocks * block_size;
    std::vector<float> compact(static_cast<size_t>(compact_width), -INFINITY);
    for (int32_t slot = 0; slot < topk_blocks; ++slot) {
        const int32_t block = out_blocks[slot];
        if (block < 0) {
            continue;
        }
        const int64_t start = static_cast<int64_t>(block) * block_size;
        if (start >= valid) {
            continue;
        }
        const int64_t visible = valid - start < block_size ? valid - start : block_size;
        for (int64_t j = 0; j < visible; ++j) {
            const uint16_t bits = reinterpret_cast<const uint16_t *>(scores->data)[start + j];
            compact[static_cast<size_t>(slot) * block_size + j] = widen(bits);
        }
    }
    const int32_t take = compact_len < top_k ? compact_len : top_k;
    std::vector<int32_t> compact_idx(static_cast<size_t>(take > 0 ? take : 1), -1);
    std::vector<float> compact_vals(static_cast<size_t>(take > 0 ? take : 1), 0.0f);
    if (take > 0) {
        d41f_tensor row_t{};
        row_t.data = compact.data();
        row_t.shape[0] = compact_len;
        row_t.stride[0] = 1;
        row_t.ndim = 1;
        row_t.dtype = kDtypeF32;
        d41f_tensor val_t{};
        val_t.data = compact_vals.data();
        val_t.shape[0] = take;
        val_t.stride[0] = 1;
        val_t.ndim = 1;
        val_t.dtype = kDtypeF32;
        d41f_tensor idx_t{};
        idx_t.data = compact_idx.data();
        idx_t.shape[0] = take;
        idx_t.stride[0] = 1;
        idx_t.ndim = 1;
        idx_t.dtype = kDtypeI32;
        rc = d41f_topk_f32(&row_t, &val_t, &idx_t, take, stream);
        if (rc != D41F_OK) {
            return rc;
        }
        // 5. Restore the compact indices to global token positions.
        const int64_t padded = align_up(take, 8);
        std::vector<int32_t> idx_row(static_cast<size_t>(padded), -1);
        for (int32_t t = 0; t < take; ++t) {
            idx_row[static_cast<size_t>(t)] = compact_idx[static_cast<size_t>(t)];
        }
        std::vector<int32_t> offset(1, 0);
        d41f_tensor idx_row_t{};
        idx_row_t.data = idx_row.data();
        idx_row_t.shape[0] = 1;
        idx_row_t.shape[1] = take;
        idx_row_t.stride[0] = padded;
        idx_row_t.stride[1] = 1;
        idx_row_t.ndim = 2;
        idx_row_t.dtype = kDtypeI32;
        d41f_tensor off_t{};
        off_t.data = offset.data();
        off_t.shape[0] = 1;
        off_t.stride[0] = 1;
        off_t.ndim = 1;
        off_t.dtype = kDtypeI32;
        rc = d41f_candidate_restore_indices_ref(&idx_row_t, &cand_t, &off_t, take, topk_blocks,
                                                block_size, 0, stream);
        if (rc != D41F_OK) {
            return rc;
        }
        for (int32_t t = 0; t < take; ++t) {
            compact_idx[static_cast<size_t>(t)] = idx_row[static_cast<size_t>(t)];
        }
    }
    int32_t *out_idx = static_cast<int32_t *>(indices->data);
    // Ascending among the selected, then the `-1` pads: the host chain's final
    // sort, which is the layout the decode attention masks against.
    for (int32_t t = 0; t < take; ++t) {
        out_idx[t] = compact_idx[static_cast<size_t>(t)];
    }
    for (int32_t a = 1; a < take; ++a) {
        const int32_t key = out_idx[a];
        int32_t b = a - 1;
        while (b >= 0 && out_idx[b] > key) {
            out_idx[b + 1] = out_idx[b];
            --b;
        }
        out_idx[b + 1] = key;
    }
    for (int32_t t = take; t < top_k; ++t) {
        out_idx[t] = -1;
    }
    int32_t *out_selected = static_cast<int32_t *>(selected->data);
    out_selected[0] = take;
    if (extra_len != nullptr) {
        static_cast<int32_t *>(extra_len->data)[0] = take;
    }
    d41f_internal_set_error("");
    return D41F_OK;
}

extern "C" int32_t d41f_candidate_chain_decode(const d41f_tensor *scores,
                                               const d41f_tensor *valid_lens, d41f_tensor *blocks,
                                               d41f_tensor *valid_blocks, d41f_tensor *indices,
                                               d41f_tensor *selected, d41f_tensor *extra_len,
                                               int32_t mode, int32_t block_size,
                                               int32_t topk_blocks, int32_t top_k,
                                               void *workspace, int64_t workspace_bytes,
                                               void *stream) {
    (void)workspace;
    (void)workspace_bytes;
    int64_t s_kv = 0;
    const int32_t status = d41f_int_candidate_chain_validate(scores, valid_lens, blocks,
                                                             valid_blocks, indices, selected,
                                                             block_size, topk_blocks, top_k, &s_kv);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t rows = scores->shape[0];
    const int32_t *lens = static_cast<const int32_t *>(valid_lens->data);
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t valid = lens[row];
        if (valid < 0 || valid > s_kv) {
            return failf(D41F_ERR_SHAPE, "candidate chain: valid_lens[%lld] = %lld outside [0, %lld]",
                         static_cast<long long>(row), static_cast<long long>(valid),
                         static_cast<long long>(s_kv));
        }
        // One row's descriptors: the same bytes, re-based by the row strides.
        d41f_tensor s = *scores;
        s.data = static_cast<uint8_t *>(scores->data) + row * s_kv * 2;
        s.shape[0] = 1;
        s.shape[1] = valid;
        s.stride[0] = s_kv;
        d41f_tensor b = *blocks;
        b.data = static_cast<uint8_t *>(blocks->data) + row * topk_blocks * 4;
        b.shape[0] = 1;
        b.stride[0] = topk_blocks;
        d41f_tensor vb = *valid_blocks;
        vb.data = static_cast<uint8_t *>(valid_blocks->data) + row * 4;
        vb.shape[0] = 1;
        d41f_tensor idx = *indices;
        idx.data = static_cast<uint8_t *>(indices->data) + row * top_k * 4;
        idx.shape[0] = 1;
        idx.stride[0] = top_k;
        d41f_tensor sel = *selected;
        sel.data = static_cast<uint8_t *>(selected->data) + row * 4;
        sel.shape[0] = 1;
        d41f_tensor extra{};
        d41f_tensor *extra_ptr = nullptr;
        if (extra_len != nullptr) {
            extra = *extra_len;
            extra.data = static_cast<uint8_t *>(extra_len->data) + row * 4;
            extra.shape[0] = 1;
            extra_ptr = &extra;
        }
        const int32_t rc = chain_one(&s, &b, &vb, &idx, &sel, extra_ptr, mode, block_size,
                                     topk_blocks, top_k, stream);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    d41f_internal_set_error("");
    return D41F_OK;
}
#endif
