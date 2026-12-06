//! DSV41F pool components for the shared cache framework (oss-cache).
//!
//! V4.1-Flash's prefix-cache state (block KV pages and the producer layers' SWA
//! ring at the snapshot point; see `geometry::cache_hit_cap`), mapped onto oss-cache as
//! `[Full, State]` (agreed 2026-11-18):
//! - `Full`: 128-token pages. Each page is a set of block-KV pools that move
//!   together as whole pages (`full_page_pools`: the compressed main KV of the
//!   KV source layers and the indexer keys of the index source layers).
//! - `State { slot_bytes: swa_snapshot_bytes() }`: the SWA ring of the YOCO
//!   producer layers at a node's end. A hit stops at the deepest node with a
//!   snapshot; the backend copies that snapshot into the request's own ring
//!   before the forward reads it.
//!
//! The live ring is per-request working memory in the engine's fixed request
//! slots and is not in the tree (admission counts slots in the backend). It is
//! never rebuilt by re-prefilling a tail window (an approximation in SGLang
//! and DeepInfer), so a hit is the same computation as a chunked prefill with
//! a chunk boundary at the hit. The snapshot is taken during prefill, at
//! `geometry::snapshot_point` (a page boundary at most L - 144), not at the
//! end of the request, whose ring holds the last generated tokens; it is
//! handed to `cache_finished` as `StateSnapshot { tokens: point, slot }`.
//!
//! The framework trait (`ModelCacheSpec`) is owned by oss-cache; integration
//! maps this description onto it and fills the device pool pointers.

use crate::geometry::{self, PAGE_TOKENS, PRODUCER_LAYERS, SWA_RING, SWA_ROW_BYTES, YOCO_KEEP};

/// One block-KV pool of a `Full` page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagePool {
    pub name: &'static str,
    /// Source layers whose pool this is.
    pub layers: &'static [u32],
}

/// KV source layers (`kv_source_layer_ids`); ratio 2 for 2/8/14, ratio 1 for 20.
pub const KV_SOURCE_LAYERS: [u32; 4] = [2, 8, 14, 20];
/// Layers with a local indexer (`index_source_layer_ids`).
pub const INDEX_SOURCE_LAYERS: [u32; 8] = [2, 8, 14, 20, 24, 28, 32, 36];

/// Storage format tag: model, KV dtype, layout version.
pub const STORAGE_FORMAT_TAG: &str = "dsv41f-fp4kv-fp8idx-swa528-v1";

/// The pools of one `Full` page, in transfer order.
pub fn full_page_pools() -> Vec<PagePool> {
    vec![
        PagePool { name: "main_kv", layers: &KV_SOURCE_LAYERS },
        PagePool { name: "index_k", layers: &INDEX_SOURCE_LAYERS },
    ]
}

/// Bytes of one `State` slot: the producer layers' SWA ring.
pub const fn swa_snapshot_bytes() -> u64 {
    PRODUCER_LAYERS as u64 * SWA_RING as u64 * SWA_ROW_BYTES as u64
}

/// Tokens a hit may cover for a prompt of `len` tokens: a page multiple that
/// leaves the full tail dispatch (at least 144 rows) uncached.
pub fn match_limit(len: u32) -> u32 {
    geometry::cache_hit_cap(len, YOCO_KEEP)
}

/// How many prompt tokens to pass to `match_prefix` so the match cannot pass
/// `match_limit` (the framework keeps the last key token uncached); `None`
/// when no hit is possible and the lookup can be skipped.
pub fn match_key_len(len: u32) -> Option<u32> {
    Some(match_limit(len)).filter(|&limit| limit > 0).map(|limit| limit + 1)
}

/// Tokens recomputed after a hit beyond the uncached suffix: none, because the
/// ring comes from the snapshot instead of a re-prefilled window.
pub const REPREFILL_TAIL_TOKENS: u32 = 0;

/// Page size of the `Full` component.
pub const fn page_tokens() -> u32 {
    PAGE_TOKENS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_matches_deepinfer_state_size() {
        assert_eq!(swa_snapshot_bytes(), 1_415_040);
        assert_eq!(swa_snapshot_bytes(), geometry::SWA_SNAPSHOT_BYTES);
    }

    #[test]
    fn match_limit_keeps_the_tail_dispatch_uncached() {
        assert_eq!(match_limit(8192), 7936);
        assert_eq!(match_limit(144), 0);
        for len in 1..20_000 {
            let limit = match_limit(len);
            assert!(limit.is_multiple_of(page_tokens()));
            assert!(limit == 0 || len - limit >= geometry::tail_rows(YOCO_KEEP));
        }
    }

    #[test]
    fn match_key_stays_inside_the_prompt_and_the_limit() {
        assert_eq!(match_key_len(144), None);
        assert_eq!(match_key_len(8192), Some(7937));
        for len in 1..20_000 {
            if let Some(key) = match_key_len(len) {
                assert!(key <= len);
                assert_eq!(key - 1, match_limit(len));
            }
        }
    }

    #[test]
    fn snapshots_are_taken_where_later_hits_can_stop() {
        // A request inserted with prompt L snapshots at its own limit, so a
        // later prompt sharing that prefix finds a snapshot it may stop at.
        for len in 1..20_000 {
            assert_eq!(geometry::snapshot_point(len, YOCO_KEEP).unwrap_or(0), match_limit(len));
        }
    }
}
