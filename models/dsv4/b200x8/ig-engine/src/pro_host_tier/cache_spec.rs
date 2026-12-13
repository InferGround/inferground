//! DeepSeek-V4-Pro `ModelCacheSpec` for `inferground-cache`.
//!
//! The framework owns the radix tree, matching, eviction and transfers; this
//! module only declares Pro's pools, following SGLang `_DeepSeekV4Strategy`
//! (`hybrid_pool_assembler.py`):
//! - primary `Full`: the logical full-page id space (SGLang `PoolName.KV`, a
//!   `LogicalHostPool` without bytes of its own). Pro has no uncompressed
//!   KV; its C4 and C128 caches share one book of full pages, one page per
//!   256 positions (`pro_paged_kv.rs`), so those pages are the `Full` ids;
//! - primary `Swa`: the 128-token window in 256-token SWA pages; a hit needs
//!   the whole window, eviction inside it leaves a tombstone;
//! - sidecars on `Full`, `AllPages`: C4 KV, C4 indexer keys (scales in the
//!   same row), C128 KV;
//! - sidecars on `Swa`, `TrailingPages`: the C4 compressor state and the C4
//!   indexer compressor state, plus the NextN layer's SWA pages. At a
//!   256-aligned boundary `L` the overlap compressor still needs rows
//!   `[L - (L % 4 + 4), L)` = `[L - 4, L)`. The live B32 decode already stores
//!   this state per physical SWA page, 16 rows each (`pro_paged_kv.rs`
//!   `B32_C4_RING`; row `swa_page * 16 + position % 16`, SGLang's
//!   `translate_from_swa_loc_to_state_loc` with the MTP ring of 16), so the
//!   state pages follow the SWA pages and a hit restores the state instead of
//!   recomputing it;
//! - C128 state is not cached: `256 % 128 == 0` leaves nothing pending at a
//!   page boundary (SGLang: "C128 state pool is intentionally not
//!   registered").
//!
//! Device side (integration): decode writes the state pages in place
//! (`pro_packed_compress_b32.rs` `C4RawState`: one buffer per role, rows of
//! kv and score together). Packed prefill keeps its own per-slot ring of three
//! 128-row pages (`pro_compressor.rs`) and already hands its last four C4
//! rows to the decode ring at the prefill end; a prefill chunk that ends on a
//! 256-aligned boundary does the same hand-off for that page, and a hit that
//! continues with prefill copies the page's rows back into the prefill ring.
//! `ProSwaPages` replaces `PagedKv::release_aligned_swa`: a request frees
//! only its own pages behind the window, the tree frees the pages it owns.
use inferground_cache::{
    Anchor, DevicePoolView, KeyKind, ModelCacheSpec, PoolDecl, PoolHitPolicy, PoolLayout, PoolName, PoolRole,
    SidecarSpec, TreeComponent,
};
use std::ops::Range;

pub const PAGE_TOKENS: u32 = 256;
pub const SWA_WINDOW: u32 = 128;
/// Compressor state rows per SWA page (`B32_C4_RING`, SGLang's MTP ring).
pub const STATE_ROWS_PER_SWA_PAGE: u32 = 16;
/// Bump whenever any cached byte layout changes; it is part of the L3 tag.
pub const LAYOUT_VERSION: u32 = 1;

/// Device page geometry of the live service pools. The FlashMLA V4 page
/// (`pro_flashmla_v4.rs` `PoolLayout::new`) stores `tokens x 576` data bytes
/// followed by `tokens x 8` scale bytes, padded to a multiple of 576, so a
/// token's data and scale are not adjacent: transfers move whole pages. Each
/// pool is therefore declared with one physical row per tree page whose
/// width is the page stride. Pages above the 32 KiB TMA stage (SWA, C4) go
/// through `dsv4pro-kvio-cuda::transfer_items`, one warp per item, as
/// SGLang's `DeepSeekV4PagedHostPool` does (`can_use_jit = False`); item sizes
/// must be multiples of 8 bytes, and every stride here is a multiple of 16.
/// The state pools move one 16-row page per item (kv and score share each
/// row). `device_pools()` re-derives the strides from
/// the resident buffers at integration and must agree.
pub mod measured {
    const DATA_BYTES: u32 = 576;
    const PACKED_BYTES: u32 = 576 + 8;

    /// `PoolLayout::new(_, tokens).page_stride_bytes`.
    pub const fn flashmla_page_bytes(tokens: u32) -> u32 {
        (tokens * PACKED_BYTES).div_ceil(DATA_BYTES) * DATA_BYTES
    }

    /// SWA (and the NextN layer's SWA): one 256-token page.
    pub const SWA_PAGE_BYTES: u32 = flashmla_page_bytes(256);
    /// C4 KV: 64 compressed rows per 256-token page.
    pub const C4_PAGE_BYTES: u32 = flashmla_page_bytes(64);
    /// C128 KV: 2 compressed rows per 256-token page.
    pub const C128_PAGE_BYTES: u32 = flashmla_page_bytes(2);
    /// C4 indexer keys and scales of one 64-row page
    /// (`pro_packed_c4_index.rs` `PAGE_BYTES`).
    pub const C4_INDEX_PAGE_BYTES: u32 = 8_448;
    /// C4 attention compressor state row (`C4RawState`, `4 * head` f32 with
    /// head 512: kv and score of the two overlapping windows in one row).
    pub const C4_STATE_ROW_BYTES: u32 = 4 * 512 * 4;
    /// C4 indexer compressor state row (`4 * head` f32 with head 128).
    pub const C4_INDEX_STATE_ROW_BYTES: u32 = 4 * 128 * 4;
}

/// Sidecar ids (`PoolName::Sidecar(id)`), stable across releases.
pub mod sidecar {
    pub const C4_KV: u16 = 0;
    pub const C4_INDEXER: u16 = 1;
    pub const C128_KV: u16 = 2;
    pub const C4_STATE: u16 = 3;
    pub const C4_INDEXER_STATE: u16 = 4;
    pub const NEXTN_SWA: u16 = 5;
}

/// Layer roles read from `config.json` `compress_ratios` (61 main layers plus
/// one NextN entry; every layer also has the 128-token SWA).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerRoles {
    pub c4: Vec<u32>,
    pub c128: Vec<u32>,
    pub swa_only: Vec<u32>,
    pub main_layers: u32,
}

impl LayerRoles {
    pub fn from_ratios(ratios: &[u32], main_layers: u32) -> Result<Self, String> {
        if ratios.len() < main_layers as usize {
            return Err(format!("compress_ratios lists {} of {main_layers} layers", ratios.len()));
        }
        let mut roles = Self { c4: Vec::new(), c128: Vec::new(), swa_only: Vec::new(), main_layers };
        for (layer, &ratio) in ratios.iter().enumerate() {
            let layer = layer as u32;
            match ratio {
                4 => roles.c4.push(layer),
                128 => roles.c128.push(layer),
                0 => roles.swa_only.push(layer),
                other => return Err(format!("layer {layer} has compress ratio {other}")),
            }
        }
        Ok(roles)
    }

    pub fn from_config(config: &serde_json::Value) -> Result<Self, String> {
        let ratios: Vec<u32> = config["compress_ratios"].as_array().ok_or("config lacks compress_ratios")?
            .iter().map(|v| v.as_u64().map(|r| r as u32).ok_or("compress ratio is not an integer"))
            .collect::<Result<_, _>>()?;
        let layers = config["num_hidden_layers"].as_u64().ok_or("config lacks num_hidden_layers")? as u32;
        Self::from_ratios(&ratios, layers)
    }

    /// NextN layers (past the main layers).
    pub fn nextn_layers(&self) -> u32 {
        self.swa_only.iter().filter(|&&layer| layer >= self.main_layers).count() as u32
    }
}

#[derive(Clone, Debug)]
pub struct ProCacheSpec {
    roles: LayerRoles,
    nextn: bool,
    tag: String,
    /// Per rank, in `pools()` order; filled by the engine at integration.
    device: Vec<Vec<DevicePoolView>>,
}

impl ProCacheSpec {
    pub fn new(roles: LayerRoles, nextn: bool) -> Self {
        Self { roles, nextn, tag: format!("dsv4pro-fp8e4m3-l{LAYOUT_VERSION}"), device: Vec::new() }
    }

    pub fn with_device_pools(mut self, per_rank: Vec<Vec<DevicePoolView>>) -> Self {
        self.device = per_rank;
        self
    }

    fn sidecar(id: u16, label: &'static str, anchor: Anchor, hit: PoolHitPolicy, layout: PoolLayout) -> PoolDecl {
        PoolDecl { name: PoolName::Sidecar(id), label, role: PoolRole::Sidecar(SidecarSpec { anchor, hit }), layout }
    }

    /// Bytes one cached 256-token page costs on every `Full`-anchored pool.
    pub fn full_bytes_per_page(&self) -> u64 {
        self.pools().iter().filter(|p| matches!(p.role, PoolRole::Primary(TreeComponent::Full))
            || matches!(p.role, PoolRole::Sidecar(SidecarSpec { anchor: Anchor::Full, .. })))
            .map(|p| p.layout.bytes_per_page()).sum()
    }

    /// Bytes one boundary keeps on the `Swa`-anchored pools (one SWA page).
    pub fn swa_bytes_per_page(&self) -> u64 {
        self.pools().iter().filter(|p| matches!(p.role, PoolRole::Primary(TreeComponent::Swa { .. }))
            || matches!(p.role, PoolRole::Sidecar(SidecarSpec { anchor: Anchor::Swa, .. })))
            .map(|p| p.layout.bytes_per_page()).sum()
    }
}

impl ModelCacheSpec for ProCacheSpec {
    fn page_tokens(&self) -> u32 {
        PAGE_TOKENS
    }

    fn pools(&self) -> Vec<PoolDecl> {
        use measured::*;
        let main = self.roles.main_layers;
        let c4 = self.roles.c4.len() as u32;
        let c128 = self.roles.c128.len() as u32;
        let layout = |layers, rows_per_page, row_bytes| PoolLayout { layers, rows_per_page, row_bytes, split_kv: false };
        let state = |layers, row_bytes| PoolLayout { layers, rows_per_page: STATE_ROWS_PER_SWA_PAGE, row_bytes, split_kv: false };
        let (full, swa, trailing) = (Anchor::Full, Anchor::Swa, PoolHitPolicy::TrailingPages);
        let mut pools = vec![
            PoolDecl { name: PoolName::Kv, label: "full", role: PoolRole::Primary(TreeComponent::Full), layout: layout(0, PAGE_TOKENS, 0) },
            PoolDecl {
                name: PoolName::Swa,
                label: "swa",
                role: PoolRole::Primary(TreeComponent::Swa { window_tokens: SWA_WINDOW, request_ring: false }),
                layout: layout(main, 1, SWA_PAGE_BYTES),
            },
            Self::sidecar(sidecar::C4_KV, "c4", full, PoolHitPolicy::AllPages, layout(c4, 1, C4_PAGE_BYTES)),
            Self::sidecar(sidecar::C4_INDEXER, "c4_indexer", full, PoolHitPolicy::AllPages, layout(c4, 1, C4_INDEX_PAGE_BYTES)),
            Self::sidecar(sidecar::C128_KV, "c128", full, PoolHitPolicy::AllPages, layout(c128, 1, C128_PAGE_BYTES)),
            Self::sidecar(sidecar::C4_STATE, "c4_state", swa, trailing, state(c4, C4_STATE_ROW_BYTES)),
            Self::sidecar(sidecar::C4_INDEXER_STATE, "c4_indexer_state", swa, trailing, state(c4, C4_INDEX_STATE_ROW_BYTES)),
        ];
        if self.nextn && self.roles.nextn_layers() > 0 {
            pools.push(Self::sidecar(sidecar::NEXTN_SWA, "nextn_swa", swa, trailing,
                                     layout(self.roles.nextn_layers(), 1, SWA_PAGE_BYTES)));
        }
        pools
    }

    /// Bigram keys with NextN on (SGLang EAGLE keys).
    fn key_kind(&self) -> KeyKind {
        if self.nextn { KeyKind::Bigram } else { KeyKind::Token }
    }

    /// Pro rebuilds nothing after a hit: SWA and the C4 state are cached.
    fn reprefill_tail_tokens(&self) -> u32 {
        0
    }

    fn device_pools(&self, rank: u16) -> Vec<DevicePoolView> {
        self.device.get(rank as usize).cloned().unwrap_or_default()
    }

    /// Model, KV dtype and layout version.
    fn storage_format_tag(&self) -> &str {
        &self.tag
    }
}

/// Full pages per guaranteed SWA host page: one window per 8192 cached
/// tokens (the official prompt length).
pub const FULL_PAGES_PER_SWA_HOST_PAGE: u64 = 32;

/// Full pages per guaranteed SWA host page when the tree also holds long-region pages: a
/// window per 32768 cached tokens. A host prefix needs a window only at its end, and the long
/// prompts the long tree serves are far longer than 8192, so the official ratio would spend the
/// host budget on windows (one SWA page is ten Full pages).
pub const FULL_PAGES_PER_SWA_HOST_PAGE_LONG: u64 = 128;

/// Host-tier page counts of the two tree components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostPages {
    pub full: u64,
    pub swa: u64,
}

impl ProCacheSpec {
    /// Split `host_bytes` (one rank's share of `--kv-host-cache-size`)
    /// between the `Full` and `Swa` groups.
    ///
    /// SGLang V4 (`_deepseek_v4_num_host_pages`) scales both device page
    /// counts by one `hicache_ratio`; here the ratio comes from the byte
    /// budget: `r = host_bytes / (full_dev * full_bytes + swa_dev * swa_bytes)`.
    /// Pro's device SWA pool is small (two pages per slot plus transients), so
    /// the same ratio can leave host prefixes without a window to restore; the
    /// SWA share is therefore raised to at least one page per
    /// `FULL_PAGES_PER_SWA_HOST_PAGE` full pages, shrinking the full share so
    /// the total stays within the budget.
    pub fn host_pages(&self, host_bytes: u64, device_full_pages: u64, device_swa_pages: u64) -> HostPages {
        let (bf, bs) = (self.full_bytes_per_page().max(1), self.swa_bytes_per_page().max(1));
        let device_bytes = (device_full_pages * bf + device_swa_pages * bs).max(1) as u128;
        let scale = |pages: u64| (pages as u128 * host_bytes as u128 / device_bytes) as u64;
        let (full, swa) = (scale(device_full_pages), scale(device_swa_pages));
        if swa * FULL_PAGES_PER_SWA_HOST_PAGE >= full {
            return HostPages { full, swa };
        }
        self.host_pages_fixed(host_bytes, FULL_PAGES_PER_SWA_HOST_PAGE)
    }

    /// The split for a tree that also holds long-region pages: one SWA page per
    /// [`FULL_PAGES_PER_SWA_HOST_PAGE_LONG`] Full pages, whatever the device
    /// ratio. The device SWA pool is sized for live slots, not for cached
    /// prefixes, so the ratio rule would give the windows several times the
    /// share the long prefixes need.
    pub fn host_pages_long(&self, host_bytes: u64) -> HostPages {
        self.host_pages_fixed(host_bytes, FULL_PAGES_PER_SWA_HOST_PAGE_LONG)
    }

    /// `full_per_swa` Full pages per SWA page, as many groups as `host_bytes` holds.
    fn host_pages_fixed(&self, host_bytes: u64, full_per_swa: u64) -> HostPages {
        let (bf, bs) = (self.full_bytes_per_page().max(1), self.swa_bytes_per_page().max(1));
        let swa = host_bytes / (bf * full_per_swa + bs);
        HostPages { full: swa * full_per_swa, swa }
    }
}

/// Bytes of one `transfer_items` item for `pool`: one tree page of one side
/// (`row_bytes` covers both sides when `split_kv`, as the spec defines).
pub fn transfer_item_bytes(pool: &PoolDecl) -> u32 {
    let sides = if pool.layout.split_kv { 2 } else { 1 };
    pool.layout.row_bytes * pool.layout.rows_per_page / sides
}

/// The hit length is page aligned and leaves the last prompt token to be
/// recomputed (the NextN draft needs its hidden state).
pub fn hit_limit(input_len: u32, matched: u32) -> u32 {
    let cap = matched.min(input_len.saturating_sub(1));
    cap / PAGE_TOKENS * PAGE_TOKENS
}

/// SWA pages that hold the window `[boundary - 128, boundary)`.
pub fn trailing_swa_pages(boundary: u32) -> Range<u32> {
    let start = boundary.saturating_sub(SWA_WINDOW) / PAGE_TOKENS;
    start..boundary.div_ceil(PAGE_TOKENS)
}

/// Overlap-C4 state rows still live at `boundary` (SGLang
/// `c4_state_transfer_indices`: `seq_len % 4 + 4` rows).
pub fn c4_state_rows(boundary: u32) -> Range<u32> {
    let live = boundary % 4 + 4;
    boundary.saturating_sub(live)..boundary
}

/// Positions of the state rows the trailing SWA page of `boundary` holds
/// (row `position % 16` of that page).
pub fn trailing_state_rows(boundary: u32) -> Range<u32> {
    boundary.saturating_sub(STATE_ROWS_PER_SWA_PAGE)..boundary
}

/// A C128 block is pending only between multiples of 128.
pub fn c128_state_pending(boundary: u32) -> bool {
    !boundary.is_multiple_of(128)
}

const NO_PAGE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwaPageError {
    /// A token slot names a page outside the pool.
    OutOfRange(u32),
    /// The Full page has no SWA page mapped.
    Unmapped(u32),
    /// Freeing an SWA page nobody owns (double free or foreign page).
    NotInUse(u32),
    /// Freeing a Full page that is not allocated.
    FullNotInUse(u32),
}

/// Full pages, SWA pages and the Full-to-SWA page map of one rank, with the
/// semantics of SGLang's `SWATokenToKVPoolAllocator` (the cache's `SwaKvOps`)
/// at Pro's page granularity: like upstream it holds both allocators (Full
/// and SWA), Full and SWA pages are both 256 tokens, and a token slot maps as
/// `swa_page * 256 + full_slot % 256`. The Full pages are the shared page pool
/// the C4 / C128 / state sidecars follow (X5).
///
/// Ownership follows upstream: every SWA page has exactly one owner, a
/// running request or the cache tree, and freeing a page nobody owns is an
/// error. A request releases the pages that left its window only above the
/// prefix the tree owns (`swa_out_of_window`); the tree frees its own pages
/// when it evicts or tombstones a node. This replaces
/// `PagedKv::release_aligned_swa`, which frees every page behind the window.
#[derive(Debug)]
pub struct ProSwaPages {
    full_to_swa: Vec<u32>,
    swa_to_full: Vec<u32>,
    in_use: Vec<bool>,
    free: std::collections::VecDeque<u32>,
    full_in_use: Vec<bool>,
    full_free: std::collections::VecDeque<u32>,
}

/// Distinct pages of page-aligned token slots, in first-seen order.
fn pages_of(slots: &[u32]) -> Vec<u32> {
    let mut pages: Vec<u32> = Vec::new();
    for &slot in slots {
        let page = slot / PAGE_TOKENS;
        if pages.last() != Some(&page) && !pages.contains(&page) {
            pages.push(page);
        }
    }
    pages
}

impl ProSwaPages {
    pub fn new(full_pages: u32, swa_pages: u32) -> Self {
        Self {
            full_to_swa: vec![NO_PAGE; full_pages as usize],
            swa_to_full: vec![NO_PAGE; swa_pages as usize],
            in_use: vec![false; swa_pages as usize],
            free: (0..swa_pages).collect(),
            full_in_use: vec![false; full_pages as usize],
            full_free: (0..full_pages).collect(),
        }
    }

    /// Free Full capacity in tokens.
    pub fn full_available_tokens(&self) -> usize {
        self.full_free.len() * PAGE_TOKENS as usize
    }

    /// `alloc_full_only` (upstream `full_attn_allocator.alloc`): Full pages
    /// with no SWA side, for load-back destinations whose SWA side, when the
    /// window covers them, is loaded separately and mapped after. Going
    /// through the composite [`Self::alloc`] instead would map an SWA page
    /// that the later `set_mapping` overwrites, and that page would leak.
    pub fn alloc_full_only(&mut self, pages: usize) -> Option<Vec<u32>> {
        if self.full_free.len() < pages {
            return None;
        }
        let taken: Vec<u32> = self.full_free.drain(..pages).collect();
        for &page in &taken {
            // A Full page freed by free_full_only may still name its old SWA
            // peer (upstream leaves the mapping for the free_swa that follows);
            // a reused page starts unmapped.
            let stale = std::mem::replace(&mut self.full_to_swa[page as usize], NO_PAGE);
            if stale != NO_PAGE && self.swa_to_full[stale as usize] == page {
                self.swa_to_full[stale as usize] = NO_PAGE;
            }
            self.full_in_use[page as usize] = true;
        }
        Some(taken)
    }

    /// Upstream `alloc`: Full and SWA pages together, mapped position by
    /// position. Nothing is taken unless both sides fit.
    pub fn alloc(&mut self, pages: usize) -> Option<(Vec<u32>, Vec<u32>)> {
        if self.full_free.len() < pages || self.free.len() < pages {
            return None;
        }
        let full = self.alloc_full_only(pages)?;
        let swa = self.alloc_swa(pages)?;
        for (&f, &k) in full.iter().zip(&swa) {
            self.full_to_swa[f as usize] = k;
            self.swa_to_full[k as usize] = f;
        }
        Some((full, swa))
    }

    /// Every Full page of `full` must be allocated; checked before any change.
    fn check_full_in_use(&self, full: &[u32]) -> Result<Vec<u32>, SwaPageError> {
        let pages = pages_of(full);
        for &page in &pages {
            self.full_page(page * PAGE_TOKENS)?;
            if !self.full_in_use[page as usize] {
                return Err(SwaPageError::FullNotInUse(page));
            }
        }
        Ok(pages)
    }

    fn release_full(&mut self, pages: &[u32]) {
        for &page in pages {
            self.full_in_use[page as usize] = false;
            self.full_free.push_back(page);
        }
    }

    /// Free SWA capacity in tokens (`swa_available_size`).
    pub fn swa_available_tokens(&self) -> usize {
        self.free.len() * PAGE_TOKENS as usize
    }

    pub fn alloc_swa(&mut self, pages: usize) -> Option<Vec<u32>> {
        if self.free.len() < pages {
            return None;
        }
        let taken: Vec<u32> = self.free.drain(..pages).collect();
        for &page in &taken {
            self.in_use[page as usize] = true;
        }
        Some(taken)
    }

    fn full_page(&self, slot: u32) -> Result<usize, SwaPageError> {
        let page = (slot / PAGE_TOKENS) as usize;
        if page < self.full_to_swa.len() { Ok(page) } else { Err(SwaPageError::OutOfRange(slot)) }
    }

    /// `translate_full_to_swa`, element for element.
    pub fn translate(&self, full: &[u32]) -> Result<Vec<u32>, SwaPageError> {
        full.iter().map(|&slot| {
            let swa = self.full_to_swa[self.full_page(slot)?];
            if swa == NO_PAGE { Err(SwaPageError::Unmapped(slot)) } else { Ok(swa * PAGE_TOKENS + slot % PAGE_TOKENS) }
        }).collect()
    }

    /// `set_full_to_swa_mapping`: map each Full page to the SWA page of the
    /// same position in `swa`. Only the mapping changes.
    pub fn set_mapping(&mut self, full: &[u32], swa: &[u32]) -> Result<(), SwaPageError> {
        for (&f, &k) in full.iter().zip(swa) {
            let page = self.full_page(f)?;
            let swa_page = k / PAGE_TOKENS;
            if swa_page as usize >= self.swa_to_full.len() {
                return Err(SwaPageError::OutOfRange(k));
            }
            self.full_to_swa[page] = swa_page;
            self.swa_to_full[swa_page as usize] = page as u32;
        }
        Ok(())
    }

    /// `clear_full_to_swa_mapping`: unmap without freeing either side.
    pub fn clear_mapping(&mut self, full: &[u32]) -> Result<(), SwaPageError> {
        for page in pages_of(full) {
            let index = self.full_page(page * PAGE_TOKENS)?;
            let swa = std::mem::replace(&mut self.full_to_swa[index], NO_PAGE);
            if swa != NO_PAGE && self.swa_to_full[swa as usize] == index as u32 {
                self.swa_to_full[swa as usize] = NO_PAGE;
            }
        }
        Ok(())
    }

    /// `free_swa`: free the SWA pages of `swa` and drop the mappings that
    /// point to them. Checks every page before changing any.
    pub fn free_swa(&mut self, swa: &[u32]) -> Result<(), SwaPageError> {
        let pages = pages_of(swa);
        if let Some(&bad) = pages.iter().find(|&&page| self.in_use.get(page as usize) != Some(&true)) {
            return Err(SwaPageError::NotInUse(bad));
        }
        for page in pages {
            self.in_use[page as usize] = false;
            self.free.push_back(page);
            let full = std::mem::replace(&mut self.swa_to_full[page as usize], NO_PAGE);
            if full != NO_PAGE && self.full_to_swa[full as usize] == page {
                self.full_to_swa[full as usize] = NO_PAGE;
            }
        }
        Ok(())
    }

    /// Upstream `SWATokenToKVPoolAllocator.free_swa` (`allocator/swa.py`):
    /// release the SWA peers of the Full slots `full` and clear their
    /// mapping. Pages with no SWA peer (tombstones) are skipped.
    pub fn free_swa_of_full(&mut self, full: &[u32]) -> Result<(), SwaPageError> {
        let mut swa = Vec::new();
        for page in pages_of(full) {
            let index = self.full_page(page * PAGE_TOKENS)?;
            let mapped = self.full_to_swa[index];
            if mapped != NO_PAGE {
                swa.push(mapped * PAGE_TOKENS);
            }
        }
        self.free_swa(&swa)
    }

    /// `free_full_only` (upstream `full_attn_allocator.free` /
    /// `free_full_segment`): free the Full pages of `full` only. The SWA side
    /// stays allocated and the full -> swa mapping stays, because the tree
    /// frees a node's Full side first and then calls `free_swa` with the same
    /// Full slots, which reads the mapping (inferground-cache `full.rs`, upstream
    /// `SWATokenToKVPoolAllocator`). A tombstoned node has no mapping left.
    pub fn free_full_only(&mut self, full: &[u32]) -> Result<(), SwaPageError> {
        let pages = self.check_full_in_use(full)?;
        self.release_full(&pages);
        Ok(())
    }

    /// `DeviceKvAllocator::free` (upstream `free_segment`): free the Full pages
    /// of `full` and the SWA pages mapped to them. Checks both sides first.
    pub fn free_with_full(&mut self, full: &[u32]) -> Result<(), SwaPageError> {
        let pages = self.check_full_in_use(full)?;
        let mut swa = Vec::new();
        for &page in &pages {
            let mapped = self.full_to_swa[page as usize];
            if mapped != NO_PAGE {
                swa.push(mapped * PAGE_TOKENS);
            }
        }
        if let Some(&bad) = pages_of(&swa).iter().find(|&&p| self.in_use.get(p as usize) != Some(&true)) {
            return Err(SwaPageError::NotInUse(bad));
        }
        self.free_swa(&swa)?;
        self.release_full(&pages);
        Ok(())
    }
}

/// One out-of-window release step of a running request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwaRelease {
    /// The request's new `swa_evicted_seqlen` (store it in `RequestCacheState`).
    pub evicted_seqlen: u32,
    /// Token positions whose SWA pages the request frees now (page aligned;
    /// empty when nothing is freed).
    pub free: Range<u32>,
}

/// Port of SGLang v0.5.22 `free_swa_out_of_window_slots`
/// (`mem_cache/common.py`, SWA component, prefix sharing on,
/// `eviction_interval` 1, no `retain_floor`) with `swa_dead_lo`
/// (`schedule_batch.py`; `swa_evict_floor` 0 for Pro, so the low bound is
/// `cache_protected_len`). `pre_len` is the committed position while
/// decoding (`forward_key_len - 1` after a branch insert).
///
/// The request never frees the tree-owned prefix below `cache_protected_len`
/// and keeps `max(window, page)` = 256 tokens behind `pre_len`, so the leaf
/// at the insert boundary `page_floor(seq_len)` never becomes all-tombstone.
pub fn swa_out_of_window(pre_len: u32, evicted_seqlen: u32, cache_protected_len: u32) -> SwaRelease {
    debug_assert_eq!(cache_protected_len % PAGE_TOKENS, 0, "cache_protected_len must be page aligned");
    let unchanged = SwaRelease { evicted_seqlen, free: evicted_seqlen..evicted_seqlen };
    if (pre_len as i64) - (SWA_WINDOW as i64) < evicted_seqlen as i64 + 1 {
        return unchanged;
    }
    let evicted = evicted_seqlen.max(cache_protected_len);
    let threshold = pre_len.saturating_sub(SWA_WINDOW.max(PAGE_TOKENS));
    let target = evicted.max(threshold) / PAGE_TOKENS * PAGE_TOKENS;
    if target > evicted {
        SwaRelease { evicted_seqlen: target, free: evicted..target }
    } else {
        SwaRelease { evicted_seqlen: evicted, free: evicted..evicted }
    }
}

/// The first SWA page a request at `cursor` still reads (the live-window rule
/// of `release_aligned_swa`).
pub fn first_live_swa_page(cursor: u32) -> u32 {
    cursor.saturating_sub(SWA_WINDOW) / PAGE_TOKENS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pro_ratios() -> Vec<u32> {
        let mut ratios = vec![128, 128];
        for layer in 2..61 {
            ratios.push(if layer % 2 == 0 { 4 } else { 128 });
        }
        ratios.push(0);
        ratios
    }

    fn spec(nextn: bool) -> ProCacheSpec {
        ProCacheSpec::new(LayerRoles::from_ratios(&pro_ratios(), 61).unwrap(), nextn)
    }

    #[test]
    fn roles_match_the_checkpoint() {
        let roles = LayerRoles::from_ratios(&pro_ratios(), 61).unwrap();
        assert_eq!((roles.c4.len(), roles.c128.len(), roles.swa_only.clone()), (30, 31, vec![61]));
        assert_eq!(roles.nextn_layers(), 1);
        assert!(LayerRoles::from_ratios(&[4, 8], 2).is_err());
    }

    #[test]
    fn pools_follow_the_dsv4_strategy() {
        let s = spec(true);
        assert_eq!(s.tree_components(), vec![
            TreeComponent::Full, TreeComponent::Swa { window_tokens: 128, request_ring: false },
        ]);
        let trailing: Vec<&str> = s.pools().iter()
            .filter(|p| matches!(p.role, PoolRole::Sidecar(SidecarSpec { hit: PoolHitPolicy::TrailingPages, .. })))
            .map(|p| p.label).collect();
        assert_eq!(trailing, ["c4_state", "c4_indexer_state", "nextn_swa"]);
        for (_, sidecar) in s.sidecars() {
            assert_eq!(sidecar.hit == PoolHitPolicy::TrailingPages, sidecar.anchor == Anchor::Swa);
        }
        assert_eq!(s.key_kind(), KeyKind::Bigram);
        assert_eq!(spec(false).key_kind(), KeyKind::Token);
        assert_eq!(spec(false).pools().len(), 7);
        assert_eq!(s.storage_format_tag(), "dsv4pro-fp8e4m3-l1");
        assert!(s.storage_format_tag().bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b)));
        assert!(s.pools().iter().all(|p| p.label.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')));
    }

    #[test]
    fn cached_bytes_match_the_device_pool_strides() {
        let s = spec(true);
        let by_label = |label| s.pools().into_iter().find(|p| p.label == label).unwrap().layout;
        assert_eq!(by_label("swa").bytes_per_page() / 61, 149_760);
        assert_eq!(by_label("c4").bytes_per_page() / 30, 37_440);
        assert_eq!(by_label("c4_indexer").bytes_per_page() / 30, 8_448);
        assert_eq!(by_label("c128").bytes_per_page() / 31, 1_728);
        // Whole-page rows; transfer_items needs item sizes that are multiples of 8 bytes.
        for pool in s.pools() {
            assert_eq!(pool.layout.row_bytes % 16, 0, "{}", pool.label);
        }
        assert_eq!((measured::SWA_PAGE_BYTES, measured::C4_PAGE_BYTES, measured::C128_PAGE_BYTES), (149_760, 37_440, 1_728));
        // Plan 2: about 5.5 KB per token on the full-anchored pools.
        let per_token = s.full_bytes_per_page() / PAGE_TOKENS as u64;
        assert!((5_000..6_000).contains(&per_token), "{per_token}");
        // One boundary: SWA page of 62 layers plus 16 state rows (about 14.2 MB).
        assert_eq!(s.swa_bytes_per_page(), 62 * 149_760 + 30 * 16 * (8192 + 2048));
    }

    #[test]
    fn host_pages_follow_the_sglang_ratio_and_keep_a_window_per_8k() {
        let s = spec(true);
        let (bf, bs) = (s.full_bytes_per_page(), s.swa_bytes_per_page());
        // Ratio rule holds when the device SWA share is large enough.
        let pages = s.host_pages(10 * (100 * bf + 10 * bs), 100, 10);
        assert_eq!(pages, HostPages { full: 1000, swa: 100 });
        // Official 9472 geometry, 64 GB per rank: 1184 full and 128 SWA device pages.
        let budget = 64_000_000_000;
        let pages = s.host_pages(budget, 1184, 128);
        assert!(pages.full * bf + pages.swa * bs <= budget);
        assert!(pages.swa * FULL_PAGES_PER_SWA_HOST_PAGE >= pages.full);
        // A shared 20 GB device pool at long context: the floor applies.
        let pages = s.host_pages(budget, 20_000_000_000 / bf, 128);
        assert_eq!(pages.full, pages.swa * FULL_PAGES_PER_SWA_HOST_PAGE);
        assert!(pages.full * bf + pages.swa * bs <= budget);
        assert_eq!(s.host_pages(0, 1184, 128), HostPages { full: 0, swa: 0 });
    }

    #[test]
    fn the_long_tree_split_keeps_one_window_per_128_pages_within_the_budget() {
        let s = spec(true);
        let (bf, bs) = (s.full_bytes_per_page(), s.swa_bytes_per_page());
        for (gib, want) in [(64u64, HostPages { full: 44_544, swa: 348 }), (96, HostPages { full: 66_816, swa: 522 })] {
            let budget = gib << 30;
            let pages = s.host_pages_long(budget);
            assert_eq!(pages, want, "{gib} GiB");
            assert_eq!(pages.full, pages.swa * FULL_PAGES_PER_SWA_HOST_PAGE_LONG);
            assert!(pages.full * bf + pages.swa * bs <= budget, "{gib} GiB");
            assert!((pages.swa + 1) * (FULL_PAGES_PER_SWA_HOST_PAGE_LONG * bf + bs) > budget, "{gib} GiB: one more group would not fit");
            // The short-region rule at the same budget leaves far fewer Full pages.
            assert!(s.host_pages(budget, 1184, 128).full < pages.full * 3 / 4, "{gib} GiB");
        }
        assert_eq!(s.host_pages_long(0), HostPages { full: 0, swa: 0 });
    }

    #[test]
    fn transfer_items_move_one_page_per_side() {
        let s = spec(true);
        let item = |label| transfer_item_bytes(&s.pools().into_iter().find(|p| p.label == label).unwrap());
        assert_eq!(
            [item("swa"), item("nextn_swa"), item("c4"), item("c4_indexer"), item("c128"), item("c4_state"), item("c4_indexer_state")],
            [149_760, 149_760, 37_440, 8_448, 1_728, 131_072, 32_768]
        );
        for pool in s.pools().iter().filter(|p| p.layout.layers > 0) {
            assert_eq!(transfer_item_bytes(pool) % 8, 0, "{}", pool.label);
        }
    }

    #[test]
    fn hit_is_page_aligned_and_recomputes_the_last_token() {
        assert_eq!(hit_limit(100, 100), 0);
        assert_eq!(hit_limit(256, 256), 0);
        assert_eq!(hit_limit(257, 257), 256);
        assert_eq!(hit_limit(1000, 600), 512);
        assert_eq!(hit_limit(513, 4096), 512);
    }

    #[test]
    fn a_boundary_at_a_multiple_of_256_is_restored_from_what_the_node_keeps() {
        for k in 1..40u32 {
            let boundary = k * PAGE_TOKENS;
            assert_eq!(trailing_swa_pages(boundary), k - 1..k, "swa at {boundary}");
            assert_eq!(first_live_swa_page(boundary), k - 1);
            // The extend from `boundary` reads the window and the live state rows only.
            let live = c4_state_rows(boundary);
            assert_eq!(live, boundary - 4..boundary);
            let kept = trailing_state_rows(boundary);
            assert!(kept.start <= live.start && live.end == kept.end);
            assert!(!c128_state_pending(boundary));
        }
        assert!(trailing_swa_pages(0).is_empty());
        assert!(trailing_state_rows(0).is_empty());
    }

    fn slots(pages: &[u32]) -> Vec<u32> {
        pages.iter().flat_map(|&p| (0..PAGE_TOKENS).map(move |t| p * PAGE_TOKENS + t)).collect()
    }

    #[test]
    fn swa_pages_follow_the_upstream_allocator_semantics() {
        let mut pages = ProSwaPages::new(8, 4);
        // Load-back destination: Full only, then its SWA side mapped after.
        let full_pages = pages.alloc_full_only(2).unwrap();
        let full = slots(&full_pages);
        assert_eq!(pages.translate(&full[..1]), Err(SwaPageError::Unmapped(full[0])));
        let swa = pages.alloc_swa(2).unwrap();
        let swa_slots = slots(&swa);
        pages.set_mapping(&full, &swa_slots).unwrap();
        // Token slots keep their in-page offset.
        assert_eq!(pages.translate(&[full[7]]).unwrap(), vec![swa[0] * PAGE_TOKENS + 7]);
        assert_eq!(pages.swa_available_tokens(), 2 * PAGE_TOKENS as usize);
        assert_eq!(pages.full_available_tokens(), 6 * PAGE_TOKENS as usize);
        // free_swa drops the mapping that points at the freed page.
        pages.free_swa(&swa_slots[..PAGE_TOKENS as usize]).unwrap();
        assert!(pages.translate(&full[..1]).is_err());
        assert_eq!(pages.free_swa(&swa_slots[..1]), Err(SwaPageError::NotInUse(swa[0])));
        // free_full_only frees the Full page and keeps the SWA page allocated.
        pages.free_full_only(&full[PAGE_TOKENS as usize..]).unwrap();
        assert_eq!(pages.full_available_tokens(), 7 * PAGE_TOKENS as usize);
        assert_eq!(pages.swa_available_tokens(), 3 * PAGE_TOKENS as usize);
        assert_eq!(pages.free_full_only(&full[PAGE_TOKENS as usize..]), Err(SwaPageError::FullNotInUse(full_pages[1])));
        pages.free_swa(&swa_slots[PAGE_TOKENS as usize..]).unwrap();
        // Composite alloc maps both sides; free_with_full frees both.
        let (f, k) = pages.alloc(3).unwrap();
        assert_eq!(pages.translate(&slots(&f)).unwrap(), slots(&k));
        assert!(pages.alloc(2).is_none(), "SWA side has one page left, nothing is taken");
        assert_eq!(pages.full_available_tokens(), 4 * PAGE_TOKENS as usize);
        pages.free_with_full(&slots(&f)).unwrap();
        pages.free_full_only(&full[..PAGE_TOKENS as usize]).unwrap();
        assert_eq!(pages.swa_available_tokens(), 4 * PAGE_TOKENS as usize);
        assert_eq!(pages.full_available_tokens(), 8 * PAGE_TOKENS as usize);
    }

    #[test]
    fn load_back_through_alloc_full_only_leaks_no_swa_page() {
        // The leak the composite alloc would cause: map, then remap over it.
        let mut leaky = ProSwaPages::new(4, 4);
        let (full, _first_swa) = leaky.alloc(1).unwrap();
        let loaded = leaky.alloc_swa(1).unwrap();
        leaky.set_mapping(&slots(&full), &slots(&loaded)).unwrap();
        leaky.free_with_full(&slots(&full)).unwrap();
        assert_eq!(leaky.swa_available_tokens(), 3 * PAGE_TOKENS as usize, "one SWA page leaked");
        // The upstream path: Full only, then the loaded SWA side.
        let mut pages = ProSwaPages::new(4, 4);
        let full = pages.alloc_full_only(1).unwrap();
        let loaded = pages.alloc_swa(1).unwrap();
        pages.set_mapping(&slots(&full), &slots(&loaded)).unwrap();
        pages.free_with_full(&slots(&full)).unwrap();
        assert_eq!(pages.swa_available_tokens(), 4 * PAGE_TOKENS as usize);
        assert_eq!(pages.full_available_tokens(), 4 * PAGE_TOKENS as usize);
    }

    #[test]
    fn out_of_window_release_matches_the_upstream_formula() {
        let release = |pre, evicted, protected| swa_out_of_window(pre, evicted, protected);
        // Upstream keeps max(window, page) behind pre_len: at 400 page 0 stays.
        assert_eq!(release(400, 0, 0), SwaRelease { evicted_seqlen: 0, free: 0..0 });
        // At 512 the threshold reaches 256: page 0 goes.
        assert_eq!(release(512, 0, 0), SwaRelease { evicted_seqlen: 256, free: 0..256 });
        // Throttle: pre_len - window must reach evicted + 1.
        assert_eq!(release(384, 256, 0), SwaRelease { evicted_seqlen: 256, free: 256..256 });
        // The tree-owned prefix is never freed, and evicted_seqlen rises to it
        // even when nothing is freed.
        assert_eq!(release(700, 0, 512), SwaRelease { evicted_seqlen: 512, free: 512..512 });
        assert_eq!(release(1024, 0, 512), SwaRelease { evicted_seqlen: 768, free: 512..768 });
        // Released ranges are page aligned and continue where the last stopped.
        let first = release(2000, 0, 0);
        assert_eq!(first.free, 0..1536);
        assert_eq!(release(2047, first.evicted_seqlen, 0).free, 1536..1536);
        assert_eq!(release(2100, first.evicted_seqlen, 0).free, 1536..1792);
    }
}
