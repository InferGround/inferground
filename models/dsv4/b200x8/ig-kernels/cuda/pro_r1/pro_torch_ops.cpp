// SPDX-License-Identifier: Apache-2.0
// R2 D-5: the small elementwise steps SGLang's spec v2 path runs as torch ops
// (speculative/eagle_utils.py: `accept_lens = num_correct_drafts + 1`), run
// through torch's own CUDA kernels on the caller's stream. Enqueue-only and
// capturable: the views wrap caller memory and nothing is allocated.
// R2 D-5 O-2 adds the dtype cast SGLang's verify metadata applies to its int32
// positions (`positions_casual.to(torch.int64)`) and the SWA write slot of each
// row (`full_to_swa[out_cache_loc]`, the newest window slot), disabled on the
// padding request rows. O-3a adds each row's cache location
// (`req_to_token[req_pool, position]`, SGLang's verify `out_cache_loc`) and the
// compressor's compressed write slot, disabled off a compression boundary.
// O-4 adds the C4 indexer's per-row metadata: the sparse top-k length
// (SGLang `init_flashmla_related`: clamp(c4_topk_lengths_clamp1, max=topk)) and
// the live part of each row's page table (pages holding a compressed row).
// O-5a adds the per-slot step state of SGLang's FutureMap (overlap_utils.py):
// after a verify step each span's new length, bonus and NextN draft are
// written to its slot (`index_copy_`); the next step's per-row tokens and causal
// lengths are read back by slot (`index_select`).
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <exception>

namespace {

thread_local char error_text[512];

int fail(const char* what) {
    std::snprintf(error_text, sizeof(error_text), "%s", what);
    return 1;
}

}  // namespace

extern "C" const char* ds_pro_torch_last_error(void) { return error_text; }

// output[i] = input[i] + value over `count` int32 elements on `stream`.
extern "C" int ds_pro_torch_add_scalar_i32(const void* input, void* output, int64_t count, int32_t value,
                                           int device, void* stream) {
    if (!input || !output || count <= 0 || device < 0 || !stream) return fail("invalid torch add arguments");
    try {
        const auto index = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index);
        c10::cuda::CUDAStreamGuard stream_guard(
            c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), index));
        const auto options = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, index);
        const auto source = at::from_blob(const_cast<void*>(input), {count}, options);
        auto target = at::from_blob(output, {count}, options);
        at::add_out(target, source, value);
        return 0;
    } catch (const std::exception& error) {
        return fail(error.what());
    }
}

namespace {

c10::cuda::CUDAStream external_stream(void* stream, c10::DeviceIndex index) {
    return c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), index);
}

}  // namespace

// output[i] = int64(input[i]) over `count` int32 elements on `stream`.
extern "C" int ds_pro_torch_cast_i32_i64(const void* input, void* output, int64_t count, int device, void* stream) {
    if (!input || !output || count <= 0 || device < 0 || !stream) return fail("invalid torch cast arguments");
    try {
        const auto index = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index);
        c10::cuda::CUDAStreamGuard stream_guard(external_stream(stream, index));
        const auto source = at::from_blob(const_cast<void*>(input), {count},
                                          at::TensorOptions().dtype(at::kInt).device(at::kCUDA, index));
        auto target = at::from_blob(output, {count}, at::TensorOptions().dtype(at::kLong).device(at::kCUDA, index));
        target.copy_(source);
        return 0;
    } catch (const std::exception& error) {
        return fail(error.what());
    }
}

// output[i] = keys[i] == key ? fill : input[i * row_stride] over `rows` rows:
// int32 input and output, int64 keys, `mask` a caller-held bool[rows] scratch.
extern "C" int ds_pro_torch_masked_column_i32(const void* input, int64_t row_stride, const void* keys, int64_t key,
                                              int32_t fill, void* mask, void* output, int64_t rows, int device,
                                              void* stream) {
    if (!input || !keys || !mask || !output || rows <= 0 || row_stride <= 0 || device < 0 || !stream) {
        return fail("invalid torch masked column arguments");
    }
    try {
        const auto index = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index);
        c10::cuda::CUDAStreamGuard stream_guard(external_stream(stream, index));
        const auto device_of = [&](at::ScalarType type) { return at::TensorOptions().dtype(type).device(at::kCUDA, index); };
        const auto column = at::from_blob(const_cast<void*>(input), {rows}, {row_stride}, device_of(at::kInt));
        const auto key_values = at::from_blob(const_cast<void*>(keys), {rows}, device_of(at::kLong));
        auto disabled = at::from_blob(mask, {rows}, device_of(at::kBool));
        auto target = at::from_blob(output, {rows}, device_of(at::kInt));
        at::eq_out(disabled, key_values, key);
        target.copy_(column);
        target.masked_fill_(disabled, fill);
        return 0;
    } catch (const std::exception& error) {
        return fail(error.what());
    }
}

// out[i] = int64(table[rows[i] * row_stride + cols[i]]) over `count` rows:
// int32 table of `table_elems`, int64 rows and cols, caller-held int64 index
// and int32 gathered scratch of `count` each.
extern "C" int ds_pro_torch_gather_i32_i64(const void* table, int64_t table_elems, int64_t row_stride,
                                           const void* rows, const void* cols, void* index, void* gathered,
                                           void* output, int64_t count, int device, void* stream) {
    if (!table || !rows || !cols || !index || !gathered || !output || table_elems <= 0 || row_stride <= 0 ||
        count <= 0 || device < 0 || !stream) {
        return fail("invalid torch gather arguments");
    }
    try {
        const auto index_device = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index_device);
        c10::cuda::CUDAStreamGuard stream_guard(external_stream(stream, index_device));
        const auto device_of = [&](at::ScalarType type) {
            return at::TensorOptions().dtype(type).device(at::kCUDA, index_device);
        };
        const auto source = at::from_blob(const_cast<void*>(table), {table_elems}, device_of(at::kInt));
        const auto row_ids = at::from_blob(const_cast<void*>(rows), {count}, device_of(at::kLong));
        const auto col_ids = at::from_blob(const_cast<void*>(cols), {count}, device_of(at::kLong));
        auto flat = at::from_blob(index, {count}, device_of(at::kLong));
        auto picked = at::from_blob(gathered, {count}, device_of(at::kInt));
        auto target = at::from_blob(output, {count}, device_of(at::kLong));
        at::mul_out(flat, row_ids, row_stride);
        flat.add_(col_ids);
        at::take_out(picked, source, flat);
        target.copy_(picked);
        return 0;
    } catch (const std::exception& error) {
        return fail(error.what());
    }
}

// out[l, r] = keys[l * rows + r] % divisor == 0 ? values[l * rows + r] : fill
// for `lanes` x `rows`: int64 values (contiguous), int32 keys, int64 out with a
// row stride of 1 and a lane stride of `out_lane_stride` elements; caller-held
// int32 remainder and bool mask scratch of lanes * rows each.
extern "C" int ds_pro_torch_select_by_remainder_i64(const void* values, const void* keys, int64_t divisor,
                                                    int64_t fill, void* remainder, void* mask, void* output,
                                                    int64_t out_lane_stride, int64_t lanes, int64_t rows,
                                                    int device, void* stream) {
    if (!values || !keys || !remainder || !mask || !output || divisor <= 0 || lanes <= 0 || rows <= 0 ||
        out_lane_stride < rows || device < 0 || !stream) {
        return fail("invalid torch remainder select arguments");
    }
    try {
        const auto index = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index);
        c10::cuda::CUDAStreamGuard stream_guard(external_stream(stream, index));
        const auto device_of = [&](at::ScalarType type) { return at::TensorOptions().dtype(type).device(at::kCUDA, index); };
        const auto source = at::from_blob(const_cast<void*>(values), {lanes, rows}, device_of(at::kLong));
        const auto key_values = at::from_blob(const_cast<void*>(keys), {lanes, rows}, device_of(at::kInt));
        auto rest = at::from_blob(remainder, {lanes, rows}, device_of(at::kInt));
        auto off_boundary = at::from_blob(mask, {lanes, rows}, device_of(at::kBool));
        auto target = at::from_blob(output, {lanes, rows}, {out_lane_stride, 1}, device_of(at::kLong));
        at::remainder_out(rest, key_values, divisor);
        at::ne_out(off_boundary, rest, 0);
        target.copy_(source);
        target.masked_fill_(off_boundary, fill);
        return 0;
    } catch (const std::exception& error) {
        return fail(error.what());
    }
}

// lengths[i] = min(clamp1[i], topk); table[i, p] = p < ceil(live[i] / page) ?
// pages[i, p] : -1 for p < table_width, over `rows` rows. int32 everywhere;
// `pages` has `page_stride` columns; `columns` holds 0..table_width-1 and
// `used` / `mask` are caller-held scratch ([rows], [rows, table_width] bool).
extern "C" int ds_pro_torch_c4_index_metadata(const void* clamp1, const void* live, const void* pages,
                                              int64_t page_stride, const void* columns, int64_t topk,
                                              int64_t page, void* used, void* mask, void* lengths, void* table,
                                              int64_t rows, int64_t table_width, int device, void* stream) {
    if (!clamp1 || !live || !pages || !columns || !used || !mask || !lengths || !table || rows <= 0 ||
        table_width <= 0 || page_stride < table_width || topk <= 0 || page <= 0 || device < 0 || !stream) {
        return fail("invalid torch C4 index metadata arguments");
    }
    try {
        const auto index = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index);
        c10::cuda::CUDAStreamGuard stream_guard(external_stream(stream, index));
        const auto int_options = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, index);
        const auto clamped = at::from_blob(const_cast<void*>(clamp1), {rows}, int_options);
        const auto live_rows = at::from_blob(const_cast<void*>(live), {rows}, int_options);
        const auto page_table = at::from_blob(const_cast<void*>(pages), {rows, table_width}, {page_stride, 1}, int_options);
        const auto column = at::from_blob(const_cast<void*>(columns), {1, table_width}, int_options);
        auto present = at::from_blob(used, {rows, 1}, int_options);
        auto beyond = at::from_blob(mask, {rows, table_width},
                                    at::TensorOptions().dtype(at::kBool).device(at::kCUDA, index));
        auto sparse = at::from_blob(lengths, {rows}, int_options);
        auto live_table = at::from_blob(table, {rows, table_width}, int_options);
        at::clamp_max_out(sparse, clamped, topk);
        // ceil(live / page) = (live + page - 1) / page for non-negative live.
        at::add_out(present, live_rows.view({rows, 1}), page - 1);
        present.floor_divide_(page);
        at::ge_out(beyond, column, present);
        live_table.copy_(page_table);
        live_table.masked_fill_(beyond, -1);
        return 0;
    } catch (const std::exception& error) {
        return fail(error.what());
    }
}

// Store span i's new length, bonus and draft at slot slots[i] over `spans`
// spans: int64 lengths and slots, int32 bonus, drafts the int32 token word of
// `draft_pairs` (8-byte pairs, token at byte 4); `draft_scratch` int32[spans].
// The slot tables hold `table_rows` entries (int64 lengths, int32 tokens).
extern "C" int ds_pro_torch_store_slot_state(const void* new_lengths, const void* bonus, const void* draft_pairs,
                                             const void* slots, int64_t spans, void* draft_scratch,
                                             void* slot_lengths, void* slot_bonus, void* slot_draft,
                                             int64_t table_rows, int device, void* stream) {
    if (!new_lengths || !bonus || !draft_pairs || !slots || !draft_scratch || !slot_lengths || !slot_bonus ||
        !slot_draft || spans <= 0 || table_rows <= 0 || device < 0 || !stream) {
        return fail("invalid torch slot state store arguments");
    }
    try {
        const auto index = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index);
        c10::cuda::CUDAStreamGuard stream_guard(external_stream(stream, index));
        const auto device_of = [&](at::ScalarType type) { return at::TensorOptions().dtype(type).device(at::kCUDA, index); };
        const auto lengths = at::from_blob(const_cast<void*>(new_lengths), {spans}, device_of(at::kLong));
        const auto bonuses = at::from_blob(const_cast<void*>(bonus), {spans}, device_of(at::kInt));
        const auto pair_words = at::from_blob(const_cast<void*>(draft_pairs), {spans, 2}, device_of(at::kInt));
        const auto slot_ids = at::from_blob(const_cast<void*>(slots), {spans}, device_of(at::kLong));
        auto drafts = at::from_blob(draft_scratch, {spans}, device_of(at::kInt));
        auto table_lengths = at::from_blob(slot_lengths, {table_rows}, device_of(at::kLong));
        auto table_bonus = at::from_blob(slot_bonus, {table_rows}, device_of(at::kInt));
        auto table_draft = at::from_blob(slot_draft, {table_rows}, device_of(at::kInt));
        drafts.copy_(pair_words.select(1, 1));
        table_lengths.index_copy_(0, slot_ids, lengths);
        table_bonus.index_copy_(0, slot_ids, bonuses);
        table_draft.index_copy_(0, slot_ids, drafts);
        return 0;
    } catch (const std::exception& error) {
        return fail(error.what());
    }
}

// The next step's rows from the slot tables over lanes x rows (lane-major):
// lengths[l, r] = slot_lengths[slots[l, r]] + 1 + l (1 on padding rows,
// `padding` bool[lanes * rows]); tokens[0, r] = slot_bonus[slots[0, r]],
// tokens[1, r] = slot_draft[slots[1, r]]. int64 slots and slot lengths, int32
// tokens and lengths; `gathered` int64[lanes * rows] scratch. lanes is 2.
extern "C" int ds_pro_torch_load_slot_rows(const void* slot_lengths, const void* slot_bonus, const void* slot_draft,
                                           int64_t table_rows, const void* slots, const void* padding,
                                           void* gathered, void* lengths, void* tokens, int64_t rows, int device,
                                           void* stream) {
    if (!slot_lengths || !slot_bonus || !slot_draft || !slots || !padding || !gathered || !lengths || !tokens ||
        table_rows <= 0 || rows <= 0 || device < 0 || !stream) {
        return fail("invalid torch slot row load arguments");
    }
    try {
        const auto index = static_cast<c10::DeviceIndex>(device);
        c10::cuda::CUDAGuard guard(index);
        c10::cuda::CUDAStreamGuard stream_guard(external_stream(stream, index));
        const auto device_of = [&](at::ScalarType type) { return at::TensorOptions().dtype(type).device(at::kCUDA, index); };
        const auto table_lengths = at::from_blob(const_cast<void*>(slot_lengths), {table_rows}, device_of(at::kLong));
        const auto table_bonus = at::from_blob(const_cast<void*>(slot_bonus), {table_rows}, device_of(at::kInt));
        const auto table_draft = at::from_blob(const_cast<void*>(slot_draft), {table_rows}, device_of(at::kInt));
        const auto slot_ids = at::from_blob(const_cast<void*>(slots), {2, rows}, device_of(at::kLong));
        const auto pad = at::from_blob(const_cast<void*>(padding), {2, rows}, device_of(at::kBool));
        auto picked = at::from_blob(gathered, {2, rows}, device_of(at::kLong));
        auto out_lengths = at::from_blob(lengths, {2, rows}, device_of(at::kInt));
        auto out_tokens = at::from_blob(tokens, {2, rows}, device_of(at::kInt));
        for (int64_t lane = 0; lane < 2; ++lane) {
            auto lane_picked = picked.select(0, lane);
            at::index_select_out(lane_picked, table_lengths, 0, slot_ids.select(0, lane));
            lane_picked.add_(1 + lane);
            auto lane_tokens = out_tokens.select(0, lane);
            at::index_select_out(lane_tokens, lane == 0 ? table_bonus : table_draft, 0, slot_ids.select(0, lane));
        }
        out_lengths.copy_(picked);
        out_lengths.masked_fill_(pad, 1);
        return 0;
    } catch (const std::exception& error) {
        return fail(error.what());
    }
}
