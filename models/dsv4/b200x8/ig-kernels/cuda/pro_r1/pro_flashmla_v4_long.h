/* Bounds of the long-geometry FlashMLA V4 bridge (DeepSeek-V4-Pro to 1,048,576 positions). */
/* SPDX-License-Identifier: Apache-2.0 */
#ifndef INFERGROUND_PRO_FLASHMLA_V4_LONG_H
#define INFERGROUND_PRO_FLASHMLA_V4_LONG_H

/* The bridge sources build two libraries. Without IG_PRO_FLASHMLA_V4_LONG they build the short
 * (release) bridge: every bound below stays out of the build and the sources compile to the same
 * tokens as before. With it they build the long bridge, whose validators accept the long arena
 * and index widths; the FlashMLA legacy operators it calls are the same. Only the bounds the
 * bridge checks change: the pinned kernels read their extents from the tensors (SGLang runs
 * DeepSeek-V4 to 1M with them). The engine's ig-engine pro_packed_attention.rs derives the same
 * numbers from pro_geometry.rs and checks them against ds_pro_flashmla_v4_long_limits at load. */
#ifdef IG_PRO_FLASHMLA_V4_LONG

#include <stdint.h>

#ifdef __cplusplus
namespace ig_pro_flashmla_v4_long {

/* C4 / C128 arena pages: the 32 slots' short region (1,184 pages) and the long region the
 * serving layer sizes at startup (IG_PRO_LONG_POOL_PAGES), at most 65,536 pages in all. */
constexpr uint32_t kExtraPageCap = 65536;
/* C128 decode index width: a request's C128 rows (1,048,576 / 128) rounded to 64. */
constexpr uint32_t kC128Width = 8192;
/* Sparse prefill index width: C128 rows plus the 128-row SWA window, rounded to 128. */
constexpr uint32_t kPrefillWidth = 8320;
/* Gathered BF16 rows of one sparse prefill step: every compressed row an arena of
 * kExtraPageCap C4 pages holds (64 rows a page), each of 32 slots' 127 SWA history rows and an
 * 8,192-row query block. The step's actual rows must still match its buffers exactly. */
constexpr uint32_t kWorkspaceRows = kExtraPageCap * 64 + 32 * 127 + 8192;
/* Query rows of one sparse prefill launch that covers a whole varlen prefill block (any count up
 * to the long instance's 8192-row workspace of the long prefill blocks; 2048-row blocks too)
 * instead of 128-row tiles. The pinned kernel gives each query row its own CTA cluster and does
 * not split the KV rows, so a row's result should not depend on how the rows are split into
 * launches. The 128-row tiles and the 1,024 / 8,192-row extents stay valid. */
constexpr uint32_t kPrefillBlockRows = 8192;

}  // namespace ig_pro_flashmla_v4_long
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Present only in the long bridge: its bounds, for the loader to compare with its own. */
int ds_pro_flashmla_v4_long_limits(uint32_t *extra_pages, uint32_t *c128_width,
                                   uint32_t *prefill_width, uint32_t *workspace_rows);

/* Present only in the long bridge: kPrefillBlockRows, for the loader to compare with its own.
 * The engine launches whole blocks only after this check. */
int ds_pro_flashmla_v4_long_prefill_block_rows(uint32_t *rows);

#ifdef __cplusplus
}
#endif

#endif /* IG_PRO_FLASHMLA_V4_LONG */
#endif /* INFERGROUND_PRO_FLASHMLA_V4_LONG_H */
