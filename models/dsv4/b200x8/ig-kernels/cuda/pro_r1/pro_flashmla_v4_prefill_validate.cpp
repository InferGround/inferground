
#include "pro_flashmla_v4_prefill_bridge.h"
#include "pro_flashmla_v4_long.h"

#include <array>
#include <cstdio>
#include <limits>

namespace {

constexpr uint32_t kMaxTiledQueries = 128;
constexpr uint32_t kWideChunkQueries = 1024;
constexpr uint32_t kFullChunkQueries = 8192;
constexpr uint32_t kMaxRequests = 32;
#ifdef IG_PRO_FLASHMLA_V4_LONG
// Long geometry: the step's gathered rows, bounded by what the long arena can hold; the
// exact extents below bind them to the step's buffers.
constexpr uint32_t kMaxWorkspaceRows = ig_pro_flashmla_v4_long::kWorkspaceRows;
#else
// Each request can have a 16K C4 history. The SWA union adds at
// most 127 history rows per request plus the actual flat query rows.
constexpr uint32_t kMaxWorkspaceRows = kMaxRequests * (16384 / 4 + 127) + 1024;
#endif
constexpr double kSoftmaxScale = 0.04419417382415922;

int invalid(char *error, size_t bytes, const char *message) {
    if (error && bytes) {
        std::snprintf(error, bytes, "%s", message);
    }
    return DS_PRO_FLASHMLA_V4_INVALID;
}

struct Requirement {
    DsProFlashMlaV4DeviceSpan span;
    uint64_t bytes;
    uintptr_t alignment;
};

bool span_ok(const Requirement &r) {
    if (r.bytes == 0) {
        return !r.span.ptr && r.span.bytes == 0;
    }
    const auto base = reinterpret_cast<uintptr_t>(r.span.ptr);
    return base != 0 && r.span.bytes == r.bytes && base % r.alignment == 0 &&
           r.bytes <= std::numeric_limits<uintptr_t>::max() - base;
}

}  // namespace

extern "C" int ds_pro_flashmla_v4_prefill_validate(
    const DsProFlashMlaV4PrefillLayout *layout,
    const DsProFlashMlaV4PrefillBuffers *buffers, char *error, size_t error_bytes) {
    if (!layout || !buffers) {
        return invalid(error, error_bytes, "Missing V4 sparse prefill descriptor or buffers");
    }
    const auto &l = *layout;
    const auto &b = *buffers;
#ifdef IG_PRO_FLASHMLA_V4_LONG
    // Long geometry: SWA128, C4 top1024 plus SWA, and C128 plus SWA at any request length
    // (the step's C128 rows plus 128, padded to 128, up to 1M positions).
    const bool width = l.index_width >= 128 && l.index_width % 128 == 0 &&
                       l.index_width <= ig_pro_flashmla_v4_long::kPrefillWidth;
#else
    // SWA128, C128 plus SWA padded to 256, C4 top1024 plus SWA.
    const bool width = l.index_width == 128 || l.index_width == 256 || l.index_width == 1152;
#endif
#ifdef IG_PRO_FLASHMLA_V4_LONG
    // Long geometry: a launch may also cover a whole varlen block, any row count up to its
    // query capacity, instead of 128-row tiles.
    const bool query_extent = (l.query_rows > 0 && l.query_rows <= kMaxTiledQueries) ||
                              l.query_rows == kWideChunkQueries || l.query_rows == kFullChunkQueries ||
                              (l.query_rows > 0 && l.query_rows <= ig_pro_flashmla_v4_long::kPrefillBlockRows);
#else
    const bool query_extent = (l.query_rows > 0 && l.query_rows <= kMaxTiledQueries) ||
                              l.query_rows == kWideChunkQueries || l.query_rows == kFullChunkQueries;
#endif
    if (l.abi_version != 1 || l.struct_bytes != sizeof(l) ||
        !query_extent ||
        l.kv_rows == 0 || l.kv_rows > kMaxWorkspaceRows ||
        l.query_heads != 128 || l.kv_heads != 1 || l.qk_dim != 512 ||
        !width || l.softmax_scale != kSoftmaxScale) {
        return invalid(error, error_bytes, "V4 sparse prefill tensor geometry differs");
    }
    const uint64_t q_bytes = uint64_t{l.query_rows} * 128 * 512 * 2;
    const uint64_t stats_bytes = uint64_t{l.query_rows} * 128 * 4;
    const bool stats = b.max_logits_f32.ptr || b.lse_f32.ptr;
    const std::array<Requirement, 8> spans{{
        {b.q_bf16, q_bytes, 16},
        {b.kv_bf16, uint64_t{l.kv_rows} * 512 * 2, 16},
        {b.indices_i32, uint64_t{l.query_rows} * l.index_width * 4, 4},
        {b.lengths_i32, uint64_t{l.query_rows} * 4, 4},
        {b.attn_sink_f32, 128 * 4, 4},
        {b.output_bf16, q_bytes, 16},
        {b.max_logits_f32, stats ? stats_bytes : 0, 4},
        {b.lse_f32, stats ? stats_bytes : 0, 4},
    }};
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto &a = spans[i];
        if (!span_ok(a)) {
            return invalid(error, error_bytes, "V4 sparse prefill span extent, alignment or nullability differs");
        }
        if (!a.bytes) {
            continue;
        }
        const auto a0 = reinterpret_cast<uintptr_t>(a.span.ptr);
        for (size_t j = 0; j < i; ++j) {
            const auto &other = spans[j];
            const auto b0 = reinterpret_cast<uintptr_t>(other.span.ptr);
            if (other.bytes && a0 < b0 + other.bytes && b0 < a0 + a.bytes) {
                return invalid(error, error_bytes, "V4 sparse prefill device spans overlap");
            }
        }
    }
    if (error && error_bytes) {
        error[0] = '\0';
    }
    return DS_PRO_FLASHMLA_V4_OK;
}

#ifdef IG_PRO_FLASHMLA_V4_LONG
extern "C" int ds_pro_flashmla_v4_long_prefill_block_rows(uint32_t *rows) {
    if (!rows) {
        return DS_PRO_FLASHMLA_V4_INVALID;
    }
    *rows = ig_pro_flashmla_v4_long::kPrefillBlockRows;
    return DS_PRO_FLASHMLA_V4_OK;
}
#endif
