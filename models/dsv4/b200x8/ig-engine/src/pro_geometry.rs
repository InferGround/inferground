//! Context geometry of the native Pro engine.
//!
//! The short geometry is the one every prebuilt piece of the official path is built for: the B32
//! decode and verify graphs, the M8192 full prefill, the paged C4 index kernels (`TABLE = 37`),
//! the C128 decode metadata and the 9,472-row frequency tables. It stays exactly as it is.
//!
//! A step whose spans reach past [`SHORT_MAX_CONTEXT`] uses the long geometry, up to the
//! checkpoint's 1,048,576 positions: the geometry follows the positions a request has reached,
//! not its `max_tokens`. A request's first 37 compressed book pages (the C4 / C128 page book)
//! are its slot's share of the short region; the pages past them come from the long region of
//! the owner's pool, page ids from [`SHORT_BOOK_PAGES`] on, as its positions reach them. The
//! short region and everything that reads it are unchanged. The planner admits a request by
//! its prompt and lets its pages grow with its output; when an owner's long region runs short
//! it retracts requests and prefills them again later (`crate::pro_schedule`).

/// Positions per full page: one C4 / C128 book page and one SWA page cover 256 positions.
pub const FULL_PAGE_TOKENS: usize = 256;

/// Slots per owner of the short geometry.
pub const SHORT_SLOTS: usize = 32;

/// The short geometry's context: what the official path's graphs, kernels and tables are built for.
pub const SHORT_MAX_CONTEXT: usize = 9472;

/// C4 / C128 book pages per slot in the short geometry (37).
pub const SHORT_TABLE_PAGES: usize = SHORT_MAX_CONTEXT / FULL_PAGE_TOKENS;

/// Book pages of an owner's short region: page ids `0..SHORT_BOOK_PAGES` (1,184).
pub const SHORT_BOOK_PAGES: usize = SHORT_SLOTS * SHORT_TABLE_PAGES;

/// The long geometry's context: the checkpoint's `max_position_embeddings`.
pub const LONG_MAX_CONTEXT: usize = 1 << 20;

/// C4 / C128 book pages per long request at the full long context (4,096).
pub const LONG_TABLE_PAGES: usize = LONG_MAX_CONTEXT / FULL_PAGE_TOKENS;

/// C4 entries of a request at the full long context (262,144): the indexer TopK's input length.
pub const LONG_C4_ENTRIES: usize = LONG_MAX_CONTEXT / 4;

/// C128 entries of a request at the full long context (8,192).
pub const LONG_C128_ENTRIES: usize = LONG_MAX_CONTEXT / 128;

/// Environment variable with the long region's book pages per owner; unset or 0 admits no long
/// request (the serving layer derives it from the free device memory).
pub const LONG_POOL_PAGES_ENV: &str = "IG_PRO_LONG_POOL_PAGES";

/// Whether positions up to `prompt` plus `max_output` pass the short context (into the long geometry).
pub const fn is_long(prompt: usize, max_output: usize) -> bool {
    prompt.saturating_add(max_output) > SHORT_MAX_CONTEXT
}

/// Book pages a request whose positions reach `positions` holds (one per 256 positions started).
pub const fn book_pages(positions: usize) -> usize {
    positions.div_ceil(FULL_PAGE_TOKENS)
}

/// Device bytes per GPU of one C4 / C128 book page (256 positions): C4 KV 37,440 and C4 index
/// 8,448 bytes on each of the 30 C4 layers, C128 1,728 bytes on each of the 31 C128 layers
/// (`pro_host_tier::cache_spec`).
pub const LONG_POOL_PAGE_BYTES: usize = 30 * (37_440 + 8_448) + 31 * 1_728;

/// Long-region book pages a request holds once its positions reach `reach` (capped at the long
/// context): its book pages past the short region's share.
pub fn long_pages_at(reach: usize) -> usize {
    book_pages(reach.min(LONG_MAX_CONTEXT)).saturating_sub(SHORT_TABLE_PAGES)
}

/// Positions past a decoding request's committed position that the planner counts as held:
/// more than the rows of the steps still in flight (a verify step adds at most
/// `MTP_VERIFY_LANES` rows, a few steps run ahead of the commits), so the planner's count of an
/// owner's long pages never falls below what its workers' page books hold.
pub const LONG_LEDGER_MARGIN: usize = 128;

/// The smallest long region (book pages per owner) in which a request of `max_model_len`
/// positions in all (plus the verify rows) runs alone: the planner refuses at submit any request
/// that could not, and retracts others for a request that grows.
pub fn long_pool_min_pages(max_model_len: usize) -> usize {
    if !is_long(max_model_len, 0) {
        return 0;
    }
    long_pages_at(max_model_len.saturating_add(crate::pro_schedule::MTP_VERIFY_LANES))
}

/// The long region's book pages per owner from [`LONG_POOL_PAGES_ENV`] (the serving process's
/// installed switch value, else the environment; 0 when unset or empty).
pub fn long_pool_pages() -> Result<usize, String> {
    match crate::pro_host::settings::var(LONG_POOL_PAGES_ENV) {
        None => Ok(0),
        Some(value) if value.trim().is_empty() => Ok(0),
        Some(value) => value.trim().parse::<usize>().map_err(|_| format!("{LONG_POOL_PAGES_ENV}={value}: expected a page count")),
    }
}

/// Whether this process serves long requests (a long region configured; read once).
pub fn long_region_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| long_pool_pages().is_ok_and(|pages| pages > 0))
}

/// The furthest position a span may reach in an engine built for `context`: the long context
/// when that is the short geometry and a long region is configured, else `context` itself.
/// Only position bounds use it; the short geometry's own checks keep comparing `context`.
pub fn span_limit(context: usize) -> usize {
    if context == SHORT_MAX_CONTEXT && long_region_enabled() { LONG_MAX_CONTEXT } else { context }
}

/// A position bound `cap` of the short engine, raised to the long context when a long region is
/// configured (for checks that only bound positions; capacities keep `cap`).
pub fn position_cap(cap: usize) -> usize {
    if long_region_enabled() { cap.max(LONG_MAX_CONTEXT) } else { cap }
}

/// The long prefix cache's switch (`[scheduler] long_prefix_cache`, off unless `1`): with the
/// prefix cache and a long region, the prefix-cache tree keeps long requests' long-region pages
/// too (their whole prompt and output), evicted on demand when the long region runs short, and a
/// request the planner retracts is matched again before it prefills anew. Off, the tree keeps the
/// short region's share of a request only, as before.
pub const LONG_PREFIX_CACHE_SWITCH: &str = "IG_PRO_LONG_PREFIX_CACHE";

/// Whether [`LONG_PREFIX_CACHE_SWITCH`] is on (it acts only with the prefix cache and a long region).
pub fn long_prefix_cache() -> bool {
    crate::pro_host::settings::on(LONG_PREFIX_CACHE_SWITCH)
}

/// Positions a resident may advance between two eager steps of its worker (where the prefix
/// cache evicts for room): a live graph or verify episode stays within the workers' C4 journal
/// window, the live replay limit (the short context past the full 8192-row prompt).
pub const LONG_EPISODE_ROWS: usize = SHORT_MAX_CONTEXT - crate::pro_schedule::FULL_PREFILL_PROMPT;

/// Rows of a long prefill block: with [`LONG_BLOCK_SWITCH`] on, a 2048-row varlen deployment with
/// a long region gives an owner step that prefills a long request past the short context up to
/// this many rows (SGLang's 8,192-token extend chunk), so the step's fixed cost is paid once per
/// 8,192 rows instead of once per 2,048. Every other step keeps its rows.
pub const LONG_BLOCK_ROWS: usize = 8192;

/// The switch of the long prefill blocks ([`LONG_BLOCK_ROWS`]): on unless `0`. The planner and the
/// workers read it from the same table (the serving process's installed switches, else the
/// environment the workers inherit), so both agree on a block's capacity; `0` plans and runs
/// every long step at 2048 rows as before.
pub const LONG_BLOCK_SWITCH: &str = "IG_PRO_LONG_PREFILL_8192";

/// Whether [`LONG_BLOCK_SWITCH`] is on (it acts only with a long region and 2048 variable rows).
pub fn long_blocks() -> bool {
    long_blocks_from(crate::pro_host::settings::var(LONG_BLOCK_SWITCH).as_deref())
}

fn long_blocks_from(value: Option<&str>) -> bool {
    value != Some("0")
}

/// Whether an owner step of these spans binds the long instances: one of them ends past the
/// short context (the workers' rule, `ProModel::launch_slot_step`). A long prefill block is such a
/// step; the official M8192 prompt (one span `0..8192`) never is.
pub fn long_geometry_step(spans: &[crate::pro_schedule::SequenceSpan]) -> bool {
    spans.iter().any(|span| span.positions.end > SHORT_MAX_CONTEXT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_short_geometry_is_the_official_one() {
        assert_eq!(SHORT_TABLE_PAGES, 37);
        assert_eq!(SHORT_BOOK_PAGES, 1184);
        assert_eq!(FULL_PAGE_TOKENS, crate::pro_flashmla_v4::FULL_PAGE_TOKENS);
        assert_eq!((LONG_TABLE_PAGES, LONG_C4_ENTRIES, LONG_C128_ENTRIES), (4096, 262_144, 8192));
    }

    #[test]
    fn long_requests_pass_the_short_context() {
        assert!(!is_long(8192, 1024));
        assert!(!is_long(9471, 1));
        assert!(is_long(9472, 1));
        assert!(is_long(1, 9472));
        assert_eq!((book_pages(0), book_pages(1), book_pages(256), book_pages(257)), (0, 1, 1, 2));
    }

    #[test]
    fn the_long_region_sizes_follow_the_pages_a_request_reaches() {
        assert_eq!(LONG_POOL_PAGE_BYTES, 1_430_208);
        let lanes = crate::pro_schedule::MTP_VERIFY_LANES;
        assert_eq!(long_pool_min_pages(SHORT_MAX_CONTEXT), 0);
        assert_eq!(long_pool_min_pages(SHORT_MAX_CONTEXT + 1), book_pages(SHORT_MAX_CONTEXT + 1 + lanes) - 37);
        assert_eq!(long_pool_min_pages(LONG_MAX_CONTEXT), LONG_TABLE_PAGES - 37, "capped at the long context");
        assert_eq!(long_pages_at(20_010 + lanes), book_pages(20_010 + lanes) - 37);
        assert_eq!((long_pages_at(0), long_pages_at(SHORT_MAX_CONTEXT), long_pages_at(SHORT_MAX_CONTEXT + 1)), (0, 0, 1));
        assert_eq!(long_pages_at(usize::MAX), LONG_TABLE_PAGES - 37);
        assert!(LONG_LEDGER_MARGIN >= 8 * lanes && LONG_LEDGER_MARGIN < FULL_PAGE_TOKENS);
    }

    /// The prefix cache's long-region reserve covers one live episode of a resident: the workers'
    /// journal window, the live replay limit.
    #[test]
    fn a_live_episode_advances_a_resident_at_most_the_journal_window() {
        assert_eq!(LONG_EPISODE_ROWS, 1280);
        #[cfg(target_os = "linux")]
        assert_eq!(LONG_EPISODE_ROWS, crate::B32_LIVE_MAX_REPLAYS);
    }

    /// The long block switch is on unless it is `0`.
    #[test]
    fn the_long_block_switch_is_on_unless_zero() {
        assert!(long_blocks_from(None) && long_blocks_from(Some("1")) && long_blocks_from(Some("")));
        assert!(!long_blocks_from(Some("0")));
        assert_eq!(LONG_BLOCK_ROWS, 4 * crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS);
    }

    /// A step is long when one span ends past the short context; the official prompt never is.
    #[test]
    fn long_geometry_steps_end_past_the_short_context() {
        use crate::pro_schedule::{RequestId, SequenceSpan, SlotId};
        let span = |positions: std::ops::Range<usize>| SequenceSpan {
            request: RequestId { epoch: 1, ordinal: 1 },
            slot: SlotId { owner: 0, index: 0, generation: 1 },
            tokens: 0..positions.len(),
            positions,
            sample: false,
        };
        assert!(!long_geometry_step(&[span(0..8192)]));
        assert!(!long_geometry_step(&[span(7000..SHORT_MAX_CONTEXT)]));
        assert!(long_geometry_step(&[span(0..10), span(2048..10_240)]));
        assert!(long_geometry_step(&[span(SHORT_MAX_CONTEXT..SHORT_MAX_CONTEXT + 1)]));
        assert!(!long_geometry_step(&[]));
    }
}
