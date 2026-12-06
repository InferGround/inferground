#include "pro_flashmla_v4_bridge.h"
#include "pro_flashmla_v4_long.h"

#include <array>
#include <cstdio>
#include <limits>

namespace {

constexpr uint32_t kTokenBytes = 584;
constexpr uint32_t kDataBytes = 576;
constexpr uint32_t kScaleBytes = 8;
constexpr double kSoftmaxScale = 0.04419417382415922;

int invalid(char *error, size_t bytes, const char *message) {
    if (error && bytes) {
        std::snprintf(error, bytes, "%s", message);
    }
    return DS_PRO_FLASHMLA_V4_INVALID;
}

bool pool_ok(const DsProFlashMlaV4PoolLayout &pool, uint32_t tokens) {
    const uint32_t stride = ((tokens * kTokenBytes + kDataBytes - 1) / kDataBytes) * kDataBytes;
    return pool.pages > 0 && pool.page_tokens == tokens &&
           pool.page_stride_bytes == stride && pool.view_token_bytes == kTokenBytes &&
           pool.data_stride_bytes == kDataBytes && pool.scale_base_bytes == tokens * kDataBytes &&
           pool.scale_stride_bytes == kScaleBytes && pool.reserved == 0;
}

bool empty_pool(const DsProFlashMlaV4PoolLayout &pool) {
    return pool.pages == 0 && pool.page_tokens == 0 && pool.page_stride_bytes == 0 &&
           pool.view_token_bytes == 0 && pool.data_stride_bytes == 0 &&
           pool.scale_base_bytes == 0 && pool.scale_stride_bytes == 0 && pool.reserved == 0;
}

uint64_t pool_bytes(const DsProFlashMlaV4PoolLayout &pool) {
    return uint64_t{pool.pages} * pool.page_stride_bytes;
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

extern "C" int ds_pro_flashmla_v4_validate(
    const DsProFlashMlaV4DecodeLayout *layout, const DsProFlashMlaV4Buffers *buffers,
    uint32_t profile, char *error, size_t error_bytes) {
    if (!layout || !buffers) {
        return invalid(error, error_bytes, "Missing V4 decode descriptor or buffers");
    }
    const auto &l = *layout;
    const auto &b = *buffers;
    const bool native = profile == DS_PRO_FLASHMLA_V4_NATIVE;
    const bool fixture = profile == DS_PRO_FLASHMLA_V4_STAGE2_FIXTURE;
    const bool wide = profile == DS_PRO_FLASHMLA_V4_PAGED_WIDE;
    const bool paged = profile == DS_PRO_FLASHMLA_V4_PAGED_NATIVE || wide;
    // PagedKv Config allows 32 slots and context/prefill through 16384.
    // Its SWA budget is bounded by 3*slots + ceil(prefill_tokens/256).
    constexpr uint32_t kWideBatchCap = 32;
    constexpr uint32_t kSwaPageCap = 3 * kWideBatchCap + 16384 / 256;
#ifdef IG_PRO_FLASHMLA_V4_LONG
    // Long geometry: the C4 / C128 arena holds the short region and the long region.
    // The SWA pool does not grow with context.
    constexpr uint32_t kExtraPageCap = ig_pro_flashmla_v4_long::kExtraPageCap;
#else
    constexpr uint32_t kExtraPageCap = kWideBatchCap * (16384 / 256);
#endif
    // R2 D-4a-3: an MTP verify decode attends two rows (bonus, draft) per
    // slot, so a wide decode has up to 64 rows over the same 32 slots.
    // R3 9.38: four rows per slot (bonus and three drafts), up to 128 rows.
    constexpr uint32_t kWideRowCap = 4 * kWideBatchCap;
    const uint32_t wide_slots = l.batch > 2 * kWideBatchCap ? (l.batch + 3) / 4
                              : l.batch > kWideBatchCap ? (l.batch + 1) / 2 : l.batch;
    const bool native_swa = native && l.batch >= 1 && l.batch <= 2 && l.swa_width == 128 &&
                            pool_ok(l.swa, 256) && l.swa.pages >= l.batch && l.swa.pages <= 2;
    const bool paged_swa = paged && l.batch >= 1 && l.batch <= (wide ? kWideRowCap : 2) &&
                           l.swa_width == 128 && pool_ok(l.swa, 256) &&
                           l.swa.pages <= kSwaPageCap && (!wide || l.swa.pages >= wide_slots);
    const bool fixture_swa = fixture && l.batch == 4 && l.swa_width == 64 &&
                             pool_ok(l.swa, 128) && l.swa.pages == 4;
    if (l.abi_version != 1 || l.struct_bytes != sizeof(l) || l.reserved != 0 ||
        l.query_tokens != 1 || l.query_heads != 128 || l.kv_heads != 1 ||
        l.qk_dim != 512 || l.value_dim != 512 || l.softmax_scale != kSoftmaxScale ||
        (!native_swa && !fixture_swa && !paged_swa)) {
        return invalid(error, error_bytes, "V4 decode or SWA geometry differs");
    }

    switch (l.extra_ratio) {
    case 0:
        if (l.extra_width != 0 || !empty_pool(l.extra)) {
            return invalid(error, error_bytes, "C0 requires absent extra geometry");
        }
        break;
    case 4:
    case 128: {
        if (!pool_ok(l.extra, 256 / l.extra_ratio) ||
            (native && (l.extra.pages % l.swa.pages != 0 || l.extra.pages / l.swa.pages > 64)) ||
            (fixture && l.extra.pages != 4) ||
            (paged && l.extra.pages > kExtraPageCap)) {
            return invalid(error, error_bytes, "V4 extra pages do not match slot arena geometry");
        }
        const uint32_t extra_rows = l.extra.pages / l.swa.pages * l.extra.page_tokens;
        const uint32_t width = fixture ? 64 :
            (l.extra_ratio == 4 ? 1024 : ((extra_rows + 63) / 64) * 64);
        // A shared pool has no per-request quotient. Rust derives C128
        // width from its configured context and binds the exact arena layout.
#ifdef IG_PRO_FLASHMLA_V4_LONG
        // Long geometry: any C128 width of a request's rows, in 64-row index blocks.
        const bool width_ok = paged && l.extra_ratio == 128
                                  ? (l.extra_width >= 64 && l.extra_width % 64 == 0 &&
                                     l.extra_width <= ig_pro_flashmla_v4_long::kC128Width)
                                  : l.extra_width == width;
#else
        const bool width_ok = paged && l.extra_ratio == 128
                                  ? (l.extra_width == 64 || l.extra_width == 128)
                                  : l.extra_width == width;
#endif
        if (!width_ok) {
            return invalid(error, error_bytes, "V4 extra index width differs");
        }
        break;
    }
    default:
        return invalid(error, error_bytes, "V4 compression ratio differs");
    }

    const uint64_t q_bytes = uint64_t{l.batch} * 128 * 512 * 2;
    const uint64_t lse_bytes = uint64_t{l.batch} * 128 * 4;
    const uint64_t lengths_bytes = uint64_t{l.batch} * 4;
    const std::array<Requirement, 10> spans{{
        {b.q_bf16, q_bytes, 16},
        {b.swa_u8, pool_bytes(l.swa), 16},
        {b.swa_indices_i32, uint64_t{l.batch} * l.swa_width * 4, 4},
        {b.swa_lengths_i32, lengths_bytes, 4},
        {b.attn_sink_f32, 128 * 4, 4},
        {b.extra_u8, pool_bytes(l.extra), 16},
        {b.extra_indices_i32, uint64_t{l.batch} * l.extra_width * 4, 4},
        {b.extra_lengths_i32, l.extra_ratio ? lengths_bytes : 0, 4},
        {b.output_bf16, q_bytes, 16},
        {b.output_lse_f32, b.output_lse_f32.ptr ? lse_bytes : 0, 4},
    }};
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto &a = spans[i];
        if (!span_ok(a)) {
            return invalid(error, error_bytes, "V4 device span size, nullability or alignment differs");
        }
        if (!a.bytes) {
            continue;
        }
        const auto a0 = reinterpret_cast<uintptr_t>(a.span.ptr);
        for (size_t j = 0; j < i; ++j) {
            const auto &other = spans[j];
            const auto b0 = reinterpret_cast<uintptr_t>(other.span.ptr);
            if (other.bytes && a0 < b0 + other.bytes && b0 < a0 + a.bytes) {
                return invalid(error, error_bytes, "V4 device spans overlap");
            }
        }
    }
    if (error && error_bytes) {
        error[0] = '\0';
    }
    return DS_PRO_FLASHMLA_V4_OK;
}

#ifdef IG_PRO_FLASHMLA_V4_LONG
extern "C" int ds_pro_flashmla_v4_long_limits(uint32_t *extra_pages, uint32_t *c128_width,
                                              uint32_t *prefill_width, uint32_t *workspace_rows) {
    if (!extra_pages || !c128_width || !prefill_width || !workspace_rows) {
        return DS_PRO_FLASHMLA_V4_INVALID;
    }
    *extra_pages = ig_pro_flashmla_v4_long::kExtraPageCap;
    *c128_width = ig_pro_flashmla_v4_long::kC128Width;
    *prefill_width = ig_pro_flashmla_v4_long::kPrefillWidth;
    *workspace_rows = ig_pro_flashmla_v4_long::kWorkspaceRows;
    return DS_PRO_FLASHMLA_V4_OK;
}
#endif
