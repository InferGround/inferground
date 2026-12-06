// SPDX-License-Identifier: Apache-2.0
#include "pro_decode_metadata.h"

#include <cuda_runtime.h>
#include <type_traits>

namespace {
constexpr int swa_page_tokens = 256;
constexpr int swa_width = 128;
constexpr int c128_ratio = 128;
constexpr int c128_page_tokens = 2;
constexpr int c128_alignment = 64;
constexpr int max_c128_pages = 2048;
constexpr int threads = 128;

static_assert(sizeof(DsProDecodeMetaInput) == 16);
static_assert(sizeof(DsProDecodeMetaOutput) == 64);
static_assert(sizeof(DsProDecodeMetaShape) == 16);
static_assert(std::is_trivially_copyable_v<DsProDecodeMetaOutput>);

__device__ bool page_ok(int page, uint32_t cap) {
    return page >= 0 && static_cast<uint32_t>(page) < cap;
}

__global__ void make_metadata(DsProDecodeMetaInput input, DsProDecodeMetaOutput output,
                              DsProDecodeMetaShape shape, int table_width, int extra_width) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const auto* swa = input.swa_rows + row * 4;
    const auto* c128 = input.c128_page_table + row * table_width;
    const int position = swa[0];
    const bool active = position >= 0 && static_cast<uint32_t>(position) < shape.max_context;
    // An inactive row may read slot zero of the dedicated last SWA page.
    // Positional and write metadata remain inactive for the entire row.
    const bool padding = position == -1 && swa[1] >= 0
                      && static_cast<uint32_t>(swa[1]) + 1 == shape.swa_pages;
    const int seq_len = active ? position + 1 : 0;
    const int main_length = min(seq_len, swa_width);
    const int extra_length = shape.c128_pages == 0 ? 0 : seq_len / c128_ratio;
    const int main_first = (seq_len - main_length) / swa_page_tokens;
    const int main_last = active ? position / swa_page_tokens : 0;
    const int extra_pages = (extra_length + c128_page_tokens - 1) / c128_page_tokens;
    __shared__ unsigned int flags;
    __shared__ unsigned int extra_seen[max_c128_pages / 32];
    if (lane < max_c128_pages / 32) extra_seen[lane] = 0;
    if (lane == 0) {
        flags = active || position == -1 ? 0 : DS_PRO_DECODE_META_BAD_POSITION;
        if (position == -1 && swa[1] != -1 && !padding) flags |= DS_PRO_DECODE_META_BAD_SWA_PAGE;
        if (active && (swa[1] != main_first || !page_ok(swa[2], shape.swa_pages) ||
                       (main_first == main_last && swa[3] != -1) ||
                       (main_first != main_last &&
                        (!page_ok(swa[3], shape.swa_pages) || swa[3] == swa[2])))) {
            flags = DS_PRO_DECODE_META_BAD_SWA_PAGE;
        }
    }
    __syncthreads();
    if (lane < extra_pages) {
        const int page = c128[lane];
        if (!page_ok(page, shape.c128_pages)) {
            atomicOr(&flags, DS_PRO_DECODE_META_BAD_C128_PAGE);
        } else {
            const unsigned int bit = 1u << (page & 31);
            if (atomicOr(&extra_seen[page >> 5], bit) & bit)
                atomicOr(&flags, DS_PRO_DECODE_META_BAD_C128_PAGE);
        }
    }
    __syncthreads();

    const bool valid = active && flags == 0;
    int main_index = -1, extra_index = -1;
    if (valid && lane < main_length) {
        const int logical = position - lane;
        const int page = swa[2 + logical / swa_page_tokens - main_first];
        main_index = page * swa_page_tokens + logical % swa_page_tokens;
    }
    if (valid && lane < extra_length) {
        // Pinned SGLang metadata_kernel.py: physical page * page size + lane.
        extra_index = c128[lane / c128_page_tokens] * c128_page_tokens + lane % c128_page_tokens;
    }
    output.swa_indices[row * swa_width + lane] =
        padding && lane == 0 ? swa[1] * swa_page_tokens : main_index;
    if (lane < extra_width) output.c128_indices[row * extra_width + lane] = extra_index;
    if (lane == 0) {
        output.positions[row] = valid ? position : 0;
        output.swa_write_slots[row] = main_index;
        output.swa_lengths[row] = valid ? main_length : 1;
        output.c128_lengths[row] = valid ? max(extra_length, 1) : 1;
        output.c128_write_slots[row] = -1;
        if (valid && extra_length > 0 && seq_len % c128_ratio == 0) {
            const int logical = extra_length - 1;
            output.c128_write_slots[row] =
                c128[logical / c128_page_tokens] * c128_page_tokens + logical % c128_page_tokens;
        }
        output.status[row] = flags;
    }
}
} // namespace

extern "C" int ig_pro_decode_metadata_on_stream(const DsProDecodeMetaInput* input,
                                                  const DsProDecodeMetaOutput* output,
                                                  const DsProDecodeMetaShape* shape,
                                                  void* raw_stream) {
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!input || !output || !shape || !stream || stream == cudaStreamLegacy ||
        stream == cudaStreamPerThread || !input->swa_rows || !input->c128_page_table ||
        !output->positions || !output->swa_write_slots || !output->swa_indices || !output->swa_lengths ||
        !output->c128_write_slots || !output->c128_indices || !output->c128_lengths || !output->status ||
        shape->rows == 0 || shape->rows > 128 || shape->max_context < 128 ||
        shape->max_context > 16384 || shape->max_context % 128 != 0 ||
        shape->swa_pages == 0 || shape->swa_pages > 160 ||
        shape->c128_pages > max_c128_pages) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int table_width = (shape->max_context + swa_page_tokens - 1) / swa_page_tokens;
    const int tokens = shape->max_context / c128_ratio;
    const int extra_width = (tokens + c128_alignment - 1) / c128_alignment * c128_alignment;
    make_metadata<<<shape->rows, threads, 0, stream>>>(*input, *output, *shape, table_width, extra_width);
    return static_cast<int>(cudaGetLastError());
}
