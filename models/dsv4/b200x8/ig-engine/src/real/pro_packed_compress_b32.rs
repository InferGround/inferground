//! Resident B32 inputs for the pinned SGLang C4/C128 decode kernels.
use super::*;
use crate::pro_flashmla_v4::FULL_PAGE_TOKENS;

const BATCH: usize = 32;
const C4_RING: usize = crate::pro_paged_kv::B32_C4_RING;
const C128_RING: usize = crate::pro_paged_kv::B32_C128_RING;
const C128_RAW_ROWS: usize = BATCH * C128_RING;
/// The aligned M8192 prompt hands its last four C4 positions (8188..8191)
/// to the decode ring; they are the previous window of the first rollover.
const M8192_C4_TAIL_ROW: usize = (8192 - 4) % C4_RING;
const _: () = assert!(M8192_C4_TAIL_ROW + 4 <= C4_RING);

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DecodePlanRow {
    seq_len: u32,
    write_loc: i32,
    read_page_0: i32,
    read_page_1: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompressionStep {
    c4_plan: [DecodePlanRow; BATCH],
    c128_plan: [DecodePlanRow; BATCH],
    c4_out: [i64; BATCH],
    c128_out: [i64; BATCH],
}

pub(super) struct C4RawState {
    main: DeviceBuf,
    index: DeviceBuf,
    pages: usize,
    padding_rows: usize,
}

fn c4_raw_tail_range(head: usize, physical_swa_page: usize, pages: usize) -> Result<(usize, usize)> {
    if !matches!(head, 128 | 512) || physical_swa_page >= pages {
        return Err("Pro C4 graph raw state requires an owned SWA page and official head".into());
    }
    let projection_row_bytes = 4 * head * 4;
    let offset = (physical_swa_page * C4_RING + M8192_C4_TAIL_ROW) * projection_row_bytes;
    Ok((offset, 4 * projection_row_bytes))
}

/// The SWA pages a fixed B32 layer can own, as the frozen FlashMLA bridges
/// admit them (their decode `kSwaPageCap` and gather bound): the official pool
/// holds 129 with the padding sentinel, and form B's prefix cache keeps that
/// size.
const MAX_B32_SWA_PAGES: usize = 160;

impl C4RawState {
    /// Host tier: the main and indexer raw rings as host-tier views,
    /// `(base, row stride, rows)`: `C4_RING` rows per physical SWA page,
    /// page after page (the padding rows past them are never cached).
    pub(super) fn host_tier_buffers(&self) -> [(u64, u64, u64); 2] {
        let rows = (self.pages * C4_RING) as u64;
        [
            (self.main.ptr() as u64, (4 * 512 * 4) as u64, rows),
            (self.index.ptr() as u64, (4 * 128 * 4) as u64, rows),
        ]
    }

    fn allocate(owner: &ProOperatorOwner, pages: usize, padding_rows: usize) -> Result<Self> {
        if pages == 0 || pages > MAX_B32_SWA_PAGES {
            return Err(format!("Pro C4 graph raw state has invalid SWA capacity: {pages} pages (1..={MAX_B32_SWA_PAGES})").into());
        }
        let span = |head| (pages * C4_RING + padding_rows) * 4 * head * 4;
        owner.budget((span(512) + span(128)) as u64)?;
        let mut state = Self {
            main: DeviceBuf::alloc(span(512))?,
            index: DeviceBuf::alloc(span(128))?,
            pages,
            padding_rows,
        };
        let clear = (|| -> Result<()> {
            ig_kernels::zero_async(&mut state.main, span(512))?;
            ig_kernels::zero_async(&mut state.index, span(128))?;
            Ok(())
        })();
        drain_chunk_copies();
        clear?;
        Ok(state)
    }

    fn stage_m8192_tail(
        &mut self,
        swas: &[i32],
        main_joined: &DeviceBuf,
        index_joined: &DeviceBuf,
    ) -> Result<()> {
        const PROMPT: usize = 8192;
        let base = PROMPT - 4;
        let tail = swas.get(base..PROMPT).ok_or("Pro C4 raw state needs the last four packed rows")?;
        let tail_base = usize::try_from(tail[0])?;
        if tail_base % FULL_PAGE_TOKENS != base % FULL_PAGE_TOKENS
            || tail.iter().copied().ne((tail_base as i32)..(tail_base as i32 + 4))
        {
            return Err("Pro C4 raw state tail no longer belongs to a single SWA page".into());
        }
        let page = tail_base / FULL_PAGE_TOKENS;
        let queued = (|| -> Result<()> {
            for (dst, src, head) in [
                (&mut self.main, main_joined, 512),
                (&mut self.index, index_joined, 128),
            ] {
                let (offset, bytes) = c4_raw_tail_range(head, page, self.pages)?;
                if src.bytes() != (PROMPT / 4) * bytes {
                    return Err("Pro C4 graph raw projection does not cover the full prompt".into());
                }
                ig_kernels::copy_d2d_async(dst, offset, src, src.bytes() - bytes, bytes)?;
            }
            Ok(())
        })();
        if crate::real::pro_ops::prefill_no_drain() {
            // R3 9.33: the joined projections outlive this layer's attention and then return
            // to the stream-ordered pool, so the two tail copies need no drain of their own.
            if let Err(error) = ig_kernels::sync_unless_relaxed() {
                eprintln!("Pro C4 raw tail copy could not drain: {error}");
                std::process::exit(1);
            }
        } else {
            drain_chunk_copies();
        }
        queued
    }
}

impl ProPackedAttentionLayer {
    /// Must be enabled before any slot starts. Legacy eager state remains the
    /// authority until the graph and eager transition updates are connected.
    #[allow(dead_code)]
    pub(in crate::real) fn enable_c4_b32_raw_capture(&mut self, pages: &PagedKv) -> Result<()> {
        self.owner.check()?;
        if self.poisoned || self.last_step.is_some() || self.graph_c4_raw.is_some()
            || self.compression != Compression::C4 || self.swa.layout != pages.layout(CachePool::Swa)
            || pages.config().slots != BATCH || pages.config().max_context != 9472
        {
            return Err("Pro C4 graph raw state must bind a fresh fixed B32 layer".into());
        }
        self.graph_c4_raw = Some(C4RawState::allocate(
            &self.owner, self.swa.layout.pages as usize, padding_rows(pages),
        )?);
        Ok(())
    }

    /// The fixed M8192 handoff has no partial C128 window. Decode appends all
    /// 128 vectors before the pinned offline reducer visits the ring.
    pub(in crate::real) fn enable_c128_b32_raw_capture(&mut self, pages: &PagedKv) -> Result<()> {
        self.owner.check()?;
        if self.poisoned || self.last_step.is_some() || self.graph_c128_raw.is_some()
            || self.compression != Compression::C128 || self.swa.layout != pages.layout(CachePool::Swa)
            || self.extra.as_ref().map(|pool| pool.layout) != Some(pages.layout(CachePool::C128))
            || pages.config().slots != BATCH || pages.config().max_context != 9472
        {
            return Err("Pro C128 graph raw state must bind a fresh fixed B32 layer".into());
        }
        let bytes = (C128_RAW_ROWS + padding_rows(pages)) * 2 * HEAD_DIM * size_of::<f32>();
        self.owner.budget(bytes as u64)?;
        let mut state = DeviceBuf::alloc(bytes)?;
        let clear = ig_kernels::zero_async(&mut state, bytes);
        drain_chunk_copies();
        clear?;
        self.graph_c128_raw = Some(state);
        Ok(())
    }

    /// # Safety
    /// This layer and the joined projection must keep the same allocations
    /// until graph destruction. No eager decode may advance this diagnostic
    /// cohort. Initialize with aligned M8192 and stage its decode plan first.
    ///
    /// `geometry`: a long graph writes the whole arena with the long compressed rotary table.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn enqueue_c128_b32_compression(
        &mut self,
        rank: &ProPackedAttentionRank,
        loaded: &ProB32CompressRuntime,
        metadata: &ProB32CompressMetadata,
        step: &mut ProB32CompressStep,
        compressor: &crate::real::pro_compressor::ProCompressor,
        joined: &DeviceBuf,
        stream: *mut c_void,
        geometry: AttentionGeometry,
    ) -> Result<()> {
        let context = format!("layers.{}.attn.compressor", self.layer);
        let (ape, norm, epsilon) = compressor.b32_raw_compress_weights(
            &self.source, &context, 128, HEAD_DIM,
        )?;
        let state = self.graph_c128_raw.as_mut().ok_or("Pro C128 B32 ring is unbound")?;
        let (layout, cache) = self.extra.as_mut().ok_or("Pro C128 B32 extra cache is unbound")?.region_mut(geometry)?;
        self.owner.check()?;
        if self.owner.device != rank.owner.device || self.compression != Compression::C128 {
            return Err("Pro C128 B32 packed extra owner or role differs".into());
        }
        let state_rows = state.bytes() / (2 * HEAD_DIM * size_of::<f32>());
        let (rope, _) = rank.rope_for(Compression::C128, geometry)?;
        unsafe {
            step.enqueue(loaded, rank, metadata, CompressionLayerInput {
                role: Compression::C128,
                head: HEAD_DIM,
                input: joined,
                state,
                state_rows,
                weights: B32CompressionWeights { ape, norm, epsilon },
                cache,
                cache_pages: layout.pages as usize,
                rope,
            }, stream)
        }
    }

    /// # Safety
    /// This C4 layer must be seeded by aligned M8192 and use the same
    /// physical SWA and C4 arenas through replay. No eager decode may
    /// advance the ring while this path owns it.
    ///
    /// `geometry`: a long graph writes the whole arenas (C4 KV and C4 index) with the long
    /// compressed rotary table.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn enqueue_c4_b32_compression(
        &mut self,
        rank: &ProPackedAttentionRank,
        loaded: &ProB32CompressRuntime,
        metadata: &ProB32CompressMetadata,
        step: &mut ProB32CompressStep,
        compressor: &crate::real::pro_compressor::ProCompressor,
        joined: &DeviceBuf,
        role: crate::ProCompressRole,
        stream: *mut c_void,
        geometry: AttentionGeometry,
    ) -> Result<()> {
        self.owner.check()?;
        if self.owner.device != rank.owner.device || self.compression != Compression::C4 {
            return Err("Pro C4 B32 packed attention cache owner differs".into());
        }
        let state = self.graph_c4_raw.as_mut().ok_or("Pro C4 B32 raw rings are unbound")?;
        let (layout, pool_bytes) = self.extra.as_mut().ok_or("Pro C4 B32 extra cache is unbound")?.region_mut(geometry)?;
        let cache_pages = layout.pages as usize;
        let (head, role_name, raw_state, cache) = match role {
            crate::ProCompressRole::Attention => (HEAD_DIM, "compressor", &mut state.main, pool_bytes),
            crate::ProCompressRole::Indexer => {
                let index = self.c4_index.as_mut().ok_or("Pro C4 B32 index cache is unbound")?;
                let arena = match geometry {
                    AttentionGeometry::Short => index.full_prefill_arena(cache_pages)?,
                    AttentionGeometry::Long => index.whole_arena(cache_pages)?,
                };
                (128, "indexer.compressor", &mut state.index, arena)
            }
        };
        let (rope, _) = rank.rope_for(Compression::C4, geometry)?;
        let state_rows = C4_RING * state.pages + state.padding_rows;
        let context = format!("layers.{}.attn.{role_name}", self.layer);
        let (ape, norm, epsilon) = compressor.b32_raw_compress_weights(
            &self.source, &context, 4, head,
        )?;
        unsafe {
            step.enqueue(loaded, rank, metadata, CompressionLayerInput {
                role: Compression::C4,
                head,
                input: joined,
                state: raw_state,
                state_rows,
                weights: B32CompressionWeights { ape, norm, epsilon },
                cache,
                cache_pages,
                rope,
            }, stream)
        }
    }

    fn validate_b32_raw_owner(
        &self, source: &Arc<ProCheckpoint>, layer: usize, compression: Compression,
    ) -> Result<()> {
        self.owner.check()?;
        if self.poisoned || self.layer != layer || self.compression != compression
            || !Arc::ptr_eq(source, &self.source)
        {
            return Err("Pro B32 raw handoff belongs to another layer or source".into());
        }
        Ok(())
    }

    /// A drained eager producer populates the raw graph layout before replay.
    pub(in crate::real) fn b32_raw_state_mut(
        &mut self, source: &Arc<ProCheckpoint>, layer: usize, compression: Compression,
        role: crate::ProCompressRole,
    ) -> Result<&mut DeviceBuf> {
        self.validate_b32_raw_owner(source, layer, compression)?;
        let raw = match (compression, role) {
            (Compression::C4, crate::ProCompressRole::Attention) =>
                self.graph_c4_raw.as_mut().map(|state| &mut state.main),
            (Compression::C4, crate::ProCompressRole::Indexer) =>
                self.graph_c4_raw.as_mut().map(|state| &mut state.index),
            (Compression::C128, crate::ProCompressRole::Attention) => self.graph_c128_raw.as_mut(),
            _ => None,
        };
        raw.ok_or("Pro B32 raw handoff state is unbound".into())
    }

    /// Graph raw data is borrowed only after its producer streams have drained.
    #[allow(dead_code)] // The mixed handoff owner binds this after graph drain.
    pub(in crate::real) fn b32_raw_state(
        &self, source: &Arc<ProCheckpoint>, layer: usize, compression: Compression,
        role: crate::ProCompressRole,
    ) -> Result<&DeviceBuf> {
        self.validate_b32_raw_owner(source, layer, compression)?;
        let raw = match (compression, role) {
            (Compression::C4, crate::ProCompressRole::Attention) =>
                self.graph_c4_raw.as_ref().map(|state| &state.main),
            (Compression::C4, crate::ProCompressRole::Indexer) =>
                self.graph_c4_raw.as_ref().map(|state| &state.index),
            (Compression::C128, crate::ProCompressRole::Attention) => self.graph_c128_raw.as_ref(),
            _ => None,
        };
        raw.ok_or("Pro B32 raw handoff state is unbound".into())
    }

    /// Paged compressor state: share the pinned prefill reducers with this layer.
    pub(in crate::real) fn bind_compress_prefill(&mut self, runtime: &std::rc::Rc<ProCompressPrefillRuntime>) -> Result<()> {
        self.owner.check()?;
        self.compress_prefill = Some(std::rc::Rc::clone(runtime));
        Ok(())
    }

    pub(in crate::real) fn has_compress_prefill(&self) -> bool {
        self.compress_prefill.is_some()
    }

    /// Paged compressor state: the paged raw state binding of one compressor's append of
    /// `positions` (the span `mapped` views): this layer's raw state for the
    /// role, the span's slot, and the physical SWA page of every logical page
    /// from the oldest row a compression reads (8 rows back) to the span end.
    pub(in crate::real) fn paged_compression_binding(
        &mut self, source: &Arc<ProCheckpoint>, layer: usize, compression: Compression,
        role: crate::ProCompressRole, mapped: &crate::pro_paged_kv::SpanPages<'_>,
        positions: std::ops::Range<usize>,
    ) -> Result<crate::real::pro_compressor::PagedCompression> {
        let launch = self.compress_prefill.as_ref().map(|runtime| runtime.launch).ok_or(
            "Pro paged compressor state needs the pinned prefill reducers (ds_pro_compress_prefill); \
             they load with the B32 graph assets",
        )?;
        let device = self.owner.device;
        let raw = self.b32_raw_state_mut(source, layer, compression, role)?;
        let (raw_ptr, raw_bytes) = (raw.ptr_mut(), raw.bytes());
        if positions.is_empty() {
            return Err("Pro paged compressor binding needs a non-empty span".into());
        }
        let first = positions.start.saturating_sub(8);
        let first_page = first / FULL_PAGE_TOKENS;
        let last_page = (positions.end - 1) / FULL_PAGE_TOKENS;
        let swa_pages = (first_page..=last_page).map(|page| {
            // Any row of the page the view maps names the page.
            let row = (page * FULL_PAGE_TOKENS).max(first);
            mapped.row_id(CachePool::Swa, row).ok()
                .and_then(|row| u32::try_from(row as usize / FULL_PAGE_TOKENS).ok())
        }).collect();
        Ok(crate::real::pro_compressor::PagedCompression {
            launch, raw: raw_ptr, raw_bytes, device, slot: mapped.slot_index(), positions, first_page, swa_pages,
        })
    }

    pub(in crate::real) fn publish_b32_eager_step(&mut self, step: StepId) -> Result<()> {
        self.owner.check()?;
        // R2 D-3e: no step yet means this rank's layer has not run in this
        // epoch (every step so far left it idle, e.g. a lone warmup request on
        // other owners); the episode's last step is then its first.
        if self.poisoned || self.last_step.is_some_and(|last| {
            last.epoch != step.epoch || last.ordinal >= step.ordinal
        }) {
            return Err("Pro B32 eager handoff step differs from its packed layer".into());
        }
        self.last_step = Some(step);
        Ok(())
    }

    pub(super) fn seed_c4_b32_raw_tail(&mut self, swas: &[i32], a: &DeviceBuf, b: &DeviceBuf) -> Result<()> {
        self.owner.check()?;
        if let Some(raw) = &mut self.graph_c4_raw {
            raw.stage_m8192_tail(swas, a, b)?;
        }
        Ok(())
    }
}

fn ring_row(slot_base: usize, position: usize, ring: usize) -> usize {
    slot_base * ring + position % ring
}

fn decode_row(start: usize, ratio: usize, ring: usize, current: usize, preceding: usize) -> DecodePlanRow {
    let next = ring_row(current, start, ring);
    let previous = ring_row(preceding, start.saturating_sub(ratio), ring);
    DecodePlanRow {
        seq_len: (start + 1) as u32,
        write_loc: next as i32,
        read_page_0: (previous / ratio) as i32,
        read_page_1: (next / ratio) as i32,
    }
}

fn output_row(pages: &crate::pro_paged_kv::SpanPages<'_>, pool: CachePool) -> Result<i64> {
    match pages.writes(pool).next() {
        Some(logical) => Ok(i64::from(pages.row_id(pool, logical)?)),
        None => Ok(-1),
    }
}

fn padding_rows(pages: &PagedKv) -> usize {
    if pages.b32_padding_swa_page().is_some() { BATCH } else { 0 }
}

impl CompressionStep {
    /// GPU inputs mirror c_plan.cuh's non-unified Blackwell mapping.
    /// C4's raw state uses physical SWA page IDs. Offline C128 uses the
    /// request slot. Compressed output pages use separate physical pools.
    fn gather(pages: &PagedKv, step: StepId) -> Result<Self> {
        let rows = pages.b32_decode_rows(step)?;
        let mut output = Self::with_padding(pages, rows.len())?;
        for (row, (span, map)) in rows.enumerate() {
            let start = span.positions.start;
            let page_rows = FULL_PAGE_TOKENS as i32;
            let page = (map.row_id(CachePool::Swa, start)? / page_rows) as usize;
            let preceding = (map.row_id(CachePool::Swa, start.saturating_sub(4))? / page_rows) as usize;
            output.c4_plan[row] = decode_row(start, 4, C4_RING, page, preceding);
            let slot = span.slot.index;
            output.c128_plan[row] = decode_row(start, 128, C128_RING, slot, slot);
            output.c4_out[row] = output_row(&map, CachePool::C4)?;
            output.c128_out[row] = output_row(&map, CachePool::C128)?;
        }
        Ok(output)
    }
    fn with_padding(pages: &PagedKv, real_rows: usize) -> Result<Self> {
        let mut output = Self {
            c4_plan: [DecodePlanRow::default(); BATCH],
            c128_plan: [DecodePlanRow::default(); BATCH],
            c4_out: [-1; BATCH],
            c128_out: [-1; BATCH],
        };
        if padding_rows(pages) != 0 {
            let c4_base = pages.layout(CachePool::Swa).pages as usize * C4_RING;
            for row in real_rows..BATCH {
                // Neither pinned reducer predicates its raw append. Give each
                // padded lane a disjoint row beyond every live slot/page.
                // seq_len=1 skips all packed stores, and C128 also tests the
                // physical raw row modulo 128 to guard its pooled output.
                output.c4_plan[row] = DecodePlanRow {
                    seq_len: 1, write_loc: i32::try_from(c4_base + row)?,
                    ..DecodePlanRow::default()
                };
                output.c128_plan[row] = DecodePlanRow {
                    seq_len: 1, write_loc: i32::try_from(C128_RAW_ROWS + row)?,
                    ..DecodePlanRow::default()
                };
            }
        }
        Ok(output)
    }

}

// A warmup or eager control can touch one SWA row and one raw ring row per
// token. It writes an extra cache row only at a complete compression window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WarmBuffer {
    Swa,
    Extra,
    Index,
    RawMain,
    RawIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WarmWrite {
    buffer: WarmBuffer,
    offset: usize,
    bytes: usize,
}

impl WarmWrite {
    fn row(buffer: WarmBuffer, offset: usize, bytes: usize) -> Self {
        Self { buffer, offset, bytes }
    }

    fn packed(buffer: WarmBuffer, layout: PoolLayout, id: i32) -> Result<[Self; 2]> {
        let offsets = layout.offsets(id)?;
        Ok([
            Self::row(buffer, offsets.data, layout.data_stride_bytes as usize),
            Self::row(buffer, offsets.scale, layout.scale_stride_bytes as usize),
        ])
    }
}

fn warm_writes(pages: &PagedKv, step: StepId, role: Compression) -> Result<Vec<WarmWrite>> {
    let phase = pages.dispatched_phase(step)?;
    if phase != Some(Phase::Decode) && !(phase.is_none() && padding_rows(pages) != 0) {
        return Err("Pro B32 warmup requires a dispatched decode reservation".into());
    }
    let plans = CompressionStep::gather(pages, step)?;
    let swa = pages.layout(CachePool::Swa);
    let mut writes = Vec::new();
    for (row, (span, map)) in pages.b32_decode_rows(step)?.enumerate() {
        let id = map.row_id(CachePool::Swa, span.positions.start)?;
        writes.extend(WarmWrite::packed(WarmBuffer::Swa, swa, id)?);
        let (pool, raw, output) = match role {
            Compression::None => continue,
            Compression::C4 => (CachePool::C4, plans.c4_plan[row], plans.c4_out[row]),
            Compression::C128 => (CachePool::C128, plans.c128_plan[row], plans.c128_out[row]),
        };
        let main_bytes = HEAD_DIM * if role == Compression::C4 { 16 } else { 8 };
        let raw_index = usize::try_from(raw.write_loc)?;
        writes.push(WarmWrite::row(WarmBuffer::RawMain, raw_index * main_bytes, main_bytes));
        if role == Compression::C4 {
            let index_bytes = 128 * 16;
            writes.push(WarmWrite::row(WarmBuffer::RawIndex, raw_index * index_bytes, index_bytes));
        }

        if output >= 0 {
            let layout = pages.layout(pool);
            writes.extend(WarmWrite::packed(WarmBuffer::Extra, layout, i32::try_from(output)?)?);
            if role == Compression::C4 {
                let page = usize::try_from(output)? / layout.page_tokens as usize;
                let bytes = c4_index::PAGE_BYTES;
                writes.push(WarmWrite::row(WarmBuffer::Index, page * bytes, bytes));
            }
        }
    }
    Ok(writes)
}

pub(in crate::real) struct B32WarmCache {
    writes: Vec<WarmWrite>,
    saved: Option<DeviceBuf>,
    layer: usize,
    step: StepId,
}

impl ProPackedAttentionLayer {
    fn warm_buffer(&mut self, kind: WarmBuffer) -> Result<&mut DeviceBuf> {
        let buffer = match kind {
            WarmBuffer::Swa => Some(&mut self.swa.bytes),
            WarmBuffer::Extra => self.extra.as_mut().map(|pool| &mut pool.bytes),
            WarmBuffer::Index => {
                let pages = self.extra.as_ref().ok_or("Pro B32 extra pool is absent")?.layout.pages;
                let index = self.c4_index.as_mut().ok_or("Pro B32 index cache is absent")?;
                return index.full_prefill_arena(pages as usize);
            }
            WarmBuffer::RawMain if self.compression == Compression::C4 => {
                self.graph_c4_raw.as_mut().map(|state| &mut state.main)
            }
            WarmBuffer::RawMain => self.graph_c128_raw.as_mut(),
            WarmBuffer::RawIndex => self.graph_c4_raw.as_mut().map(|state| &mut state.index),
        };
        buffer.ok_or_else(|| "Pro B32 warmup cache is unbound".into())
    }

    /// Save the physical writes of the current step after all its previous
    /// users have drained.
    ///
    /// # Safety
    /// Hold exclusive access to all listed bytes until this copy drains.
    /// Retain the page reservation through warmup and the matched restore.
    pub(in crate::real) unsafe fn save_b32_warm_cache(
        &mut self, pages: &PagedKv, step: StepId,
    ) -> Result<B32WarmCache> {
        self.owner.check()?;
        if self.poisoned || self.swa.layout != pages.layout(CachePool::Swa)
            || self.last_step.is_some_and(|last| {
                (step.epoch, step.ordinal) <= (last.epoch, last.ordinal)
            })
        {
            return Err("Pro B32 warmup layer or page reservation differs".into());
        }
        if let Some(pool) = extra_pool(self.compression) {
            if self.extra.as_ref().map(|extra| extra.layout) != Some(pages.layout(pool)) {
                return Err("Pro B32 warmup compressed page geometry differs".into());
            }
        }
        let writes = warm_writes(pages, step, self.compression)?;
        let bytes = writes.iter().map(|write| write.bytes).sum::<usize>();
        if writes.is_empty() {
            return Ok(B32WarmCache { writes, saved: None, layer: self.layer, step });
        }
        self.owner.budget(bytes as u64)?;
        let mut saved = DeviceBuf::alloc(bytes)?;
        let queued = (|| -> Result<()> {
            let mut cursor = 0;
            for write in &writes {
                let source = self.warm_buffer(write.buffer)?;
                if write.offset + write.bytes > source.bytes() {
                    return Err("Pro B32 warmup copy exceeds the cache extent".into());
                }
                ig_kernels::copy_d2d_async(&mut saved, cursor, source, write.offset, write.bytes)?;
                cursor += write.bytes;
            }
            Ok(())
        })();
        drain_chunk_copies();
        queued?;
        Ok(B32WarmCache { writes, saved: Some(saved), layer: self.layer, step })
    }

    /// # Safety
    /// All warmup streams are drained. Use the snapshot from this exact
    /// layer instance and step while the original reservation is still live.
    pub(in crate::real) unsafe fn restore_b32_warm_cache(
        &mut self, snapshot: &B32WarmCache, step: StepId,
    ) -> Result<()> {
        self.owner.check()?;
        if (snapshot.layer, snapshot.step) != (self.layer, step) {
            return Err("Pro B32 warmup snapshot belongs to another layer or step".into());
        }
        let Some(saved) = &snapshot.saved else { return Ok(()) };
        let queued = (|| -> Result<()> {
            let mut cursor = 0;
            for write in &snapshot.writes {
                let destination = self.warm_buffer(write.buffer)?;
                if write.offset + write.bytes > destination.bytes() {
                    return Err("Pro B32 warmup restore exceeds the cache extent".into());
                }
                ig_kernels::copy_d2d_async(destination, write.offset, saved, cursor, write.bytes)?;
                cursor += write.bytes;
            }
            Ok(())
        })();
        drain_chunk_copies();
        queued
    }
}

#[repr(C)]
struct CompressBuffers {
    joined: *const c_void,
    raw_state: *mut c_void,
    pooled: *mut c_void,
    ape: *const c_void,
    plan: *const c_void,
    norm: *const c_void,
    rope: *const c_void,
    out_loc: *const c_void,
    pages: *mut c_void,
}

type EnqueueRows = unsafe extern "C" fn(u32, u32, u32, f32, *const CompressBuffers, *mut c_void) -> c_int;
type Enqueue = unsafe extern "C" fn(u32, u32, f32, *const CompressBuffers, *mut c_void) -> c_int;

#[allow(dead_code)]
pub(in crate::real) struct ProB32CompressRuntime {
    enqueue: Enqueue,
    enqueue_rows: Option<EnqueueRows>,
    rows: usize,
    _library: Library,
}

#[allow(dead_code)]
impl ProB32CompressRuntime {
    pub(in crate::real) fn load(artifact: ProPackedArtifact<'_>) -> Result<Self> {
        Self::load_rows(artifact, BATCH)
    }

    pub(in crate::real) fn load_rows(artifact: ProPackedArtifact<'_>, rows: usize) -> Result<Self> {
        if !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) {
            return Err("Pro compression reducer needs a physical decode bucket".into());
        }
        artifact.verify()?;
        let library = Library::open(artifact.path)?;
        let symbol = library.symbol(c"ds_pro_compress_b32_decode")?;
        let enqueue = unsafe { std::mem::transmute::<*mut c_void, Enqueue>(symbol.as_ptr()) };
        let enqueue_rows = if rows == BATCH {
            None
        } else {
            let symbol = library.symbol(c"ds_pro_compress_decode_bucket")?;
            Some(unsafe { std::mem::transmute::<*mut c_void, EnqueueRows>(symbol.as_ptr()) })
        };
        Ok(Self { enqueue, enqueue_rows, rows, _library: library })
    }
}

/// Paged compressor state: `ds_pro_compress_prefill` of the pinned compressor library
/// (the same file and `compressor_reduce` key as the decode reducers; the
/// frozen library lacks the symbol, and the switch then refuses to start).
pub(in crate::real) struct ProCompressPrefillRuntime {
    launch: crate::real::pro_compressor::CompressPrefillFn,
    _library: Library,
}

impl ProCompressPrefillRuntime {
    pub(in crate::real) fn load(artifact: ProPackedArtifact<'_>) -> Result<Self> {
        artifact.verify()?;
        let library = Library::open(artifact.path)?;
        let symbol = library.symbol(c"ds_pro_compress_prefill").map_err(|error| format!(
            "{}: paged_compressor_state needs symbol ds_pro_compress_prefill ({error})", artifact.path.display()
        ))?;
        let launch = unsafe {
            std::mem::transmute::<*mut c_void, crate::real::pro_compressor::CompressPrefillFn>(symbol.as_ptr())
        };
        Ok(Self { launch, _library: library })
    }
}

// The upload uses the complete record as bytes. These extents rule out
// padding both within the record and within the kernel's PlanD row.
const _: () = {
    use std::mem::offset_of;

    assert!(size_of::<DecodePlanRow>() == 16);
    assert!(offset_of!(DecodePlanRow, seq_len) == 0);
    assert!(offset_of!(DecodePlanRow, write_loc) == 4);
    assert!(offset_of!(DecodePlanRow, read_page_0) == 8);
    assert!(offset_of!(DecodePlanRow, read_page_1) == 12);
    assert!(offset_of!(CompressionStep, c4_plan) == 0);
    assert!(offset_of!(CompressionStep, c128_plan) == 512);
    assert!(offset_of!(CompressionStep, c4_out) == 1024);
    assert!(offset_of!(CompressionStep, c128_out) == 1280);
    assert!(size_of::<CompressionStep>() == 1536);
};

/// Shared read-only compressor operands for one dispatched rank-local decode.
/// Layers use the same physical page book and each owns its writable cache.
pub(in crate::real) struct ProB32CompressMetadata {
    owner: ProOperatorOwner,
    device: DeviceBuf,
    pinned: DeviceBuf,
    /// R2 D-5 O-3a: `device` views the verify graph's in-graph SGLang plans;
    /// the host stages nothing.
    external: bool,
}

/// R2 D-5 O-3a: the byte layout SGLang's decode plans are written into:
/// `[c4 PlanD x 32 | c128 PlanD x 32 | c4 out x 32 | c128 out x 32]`.
pub(in crate::real) const COMPRESS_STEP_BYTES: usize = size_of::<CompressionStep>();
pub(in crate::real) const COMPRESS_C4_PLAN: usize = std::mem::offset_of!(CompressionStep, c4_plan);
pub(in crate::real) const COMPRESS_C128_PLAN: usize = std::mem::offset_of!(CompressionStep, c128_plan);
pub(in crate::real) const COMPRESS_C4_OUT: usize = std::mem::offset_of!(CompressionStep, c4_out);
pub(in crate::real) const COMPRESS_C128_OUT: usize = std::mem::offset_of!(CompressionStep, c128_out);

impl ProB32CompressMetadata {
    /// The staged step, `[COMPRESS_STEP_BYTES]`.
    pub(in crate::real) fn device(&self) -> &DeviceBuf {
        &self.device
    }

    /// R2 D-5 O-3a: read `step`, the verify graph's in-graph plans of this
    /// lane, instead of host-staged ones.
    ///
    /// # Safety
    /// Before any capture reads the plans; `step` outlives every graph.
    pub(in crate::real) unsafe fn adopt_device(&mut self, step: &DeviceBuf, offset: usize) -> Result<()> {
        self.owner.check()?;
        if self.external || step.device() != self.owner.device
            || offset.checked_add(COMPRESS_STEP_BYTES).is_none_or(|end| end > step.bytes())
        {
            return Err("Pro verify compressor plan view lies outside its step buffer".into());
        }
        self.device = DeviceBuf::from_dev_ptr(step.ptr_at(offset).cast_mut(), COMPRESS_STEP_BYTES);
        self.external = true;
        Ok(())
    }

    pub(in crate::real) fn allocate(owner: &ProOperatorOwner) -> Result<Self> {
        let bytes = size_of::<CompressionStep>();
        owner.budget(bytes as u64)?;
        Ok(Self {
            owner: owner.child(),
            device: DeviceBuf::alloc(bytes)?,
            pinned: DeviceBuf::alloc_pinned(bytes)?,
            external: false,
        })
    }

    /// # Safety
    /// Stage on the capture origin after the preceding replay's readers have
    /// drained. Keep both allocations alive and the pinned bytes exclusive
    /// until the copy drains.
    pub(in crate::real) unsafe fn stage(
        &mut self, pages: &PagedKv, step: StepId, stream: &ig_kernels::SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        stream.require_outside_capture()?;
        if self.external {
            return Ok(());
        }
        let inputs = CompressionStep::gather(pages, step)?;
        unsafe { self.stage_inputs(inputs, stream) }
    }

    /// # Safety
    /// Startup only. Raw writes go to dedicated scratch and every packed
    /// compressed store is disabled.
    pub(in crate::real) unsafe fn stage_empty(
        &mut self, pages: &PagedKv, stream: &ig_kernels::SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        stream.require_outside_capture()?;
        if padding_rows(pages) != BATCH {
            return Err("Pro B32 dummy compressor needs dedicated padding scratch".into());
        }
        let inputs = CompressionStep::with_padding(pages, 0)?;
        unsafe { self.stage_inputs(inputs, stream) }
    }

    unsafe fn stage_inputs(&mut self, inputs: CompressionStep, stream: &ig_kernels::SideStream) -> Result<()> {
        if self.external {
            return Ok(());
        }
        let bytes = ig_kernels::as_bytes(std::slice::from_ref(&inputs));
        unsafe { ig_kernels::h2d_async_on(&mut self.device, 0, bytes, &self.pinned, 0, stream)? };
        Ok(())
    }

    fn operands(&self, role: Compression) -> (*const c_void, *const c_void) {
        use std::mem::offset_of;

        let (plan, out) = match role {
            Compression::C4 => (
                offset_of!(CompressionStep, c4_plan),
                offset_of!(CompressionStep, c4_out),
            ),
            Compression::C128 => (
                offset_of!(CompressionStep, c128_plan),
                offset_of!(CompressionStep, c128_out),
            ),
            Compression::None => unreachable!("B32 metadata requires a compressed role"),
        };
        (self.device.ptr_at(plan), self.device.ptr_at(out))
    }
}

/// Per-layer values written by the two compressor streams.
pub(in crate::real) struct ProB32CompressStep {
    owner: ProOperatorOwner,
    pooled: DeviceBuf,
    index_pooled: DeviceBuf,
    rows: usize,
}

impl ProB32CompressStep {
    /// Only rows with a C4 output slot in the drained step contain new values.
    pub(in crate::real) fn index_pooled(&self) -> &DeviceBuf {
        &self.index_pooled
    }

    pub(in crate::real) fn allocate(owner: &ProOperatorOwner) -> Result<Self> {
        Self::allocate_rows(owner, BATCH)
    }

    pub(in crate::real) fn allocate_rows(owner: &ProOperatorOwner, rows: usize) -> Result<Self> {
        if !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) {
            return Err("Pro compressor workspace needs a physical decode bucket".into());
        }
        let bytes = rows * (HEAD_DIM + 128) * size_of::<f32>();
        owner.budget(bytes as u64)?;
        Ok(Self {
            owner: owner.child(),
            pooled: DeviceBuf::alloc(rows * HEAD_DIM * size_of::<f32>())?,
            index_pooled: DeviceBuf::alloc(rows * 128 * size_of::<f32>())?,
            rows,
        })
    }
}

#[allow(dead_code)]
pub(super) struct B32CompressionWeights<'a> {
    pub(super) ape: &'a DeviceBuf,
    pub(super) norm: &'a DeviceBuf,
    pub(super) epsilon: f32,
}

#[allow(dead_code)]
struct CompressionLayerInput<'a> {
    role: Compression,
    head: usize,
    input: &'a DeviceBuf,
    state: &'a mut DeviceBuf,
    state_rows: usize,
    weights: B32CompressionWeights<'a>,
    cache: &'a mut DeviceBuf,
    cache_pages: usize,
    /// The compressed rotary table of the graph's instance.
    rope: &'a DeviceBuf,
}

#[allow(dead_code)]
impl ProB32CompressStep {
    /// # Safety
    /// The graph owner retains all disjoint spans through complete graph
    /// destruction. The raw state must be seeded for exactly this page book.
    /// Stage one verified step on the capture stream before each replay.
    unsafe fn enqueue(
        &mut self, loaded: &ProB32CompressRuntime, rank: &ProPackedAttentionRank,
        metadata: &ProB32CompressMetadata, input: CompressionLayerInput<'_>, stream: *mut c_void,
    ) -> Result<()> {
        self.owner.check()?;
        rank.owner.check()?;
        metadata.owner.check()?;
        let (ratio, page_bytes, pooled) = match (input.role, input.head) {
            (Compression::C4, 128) => (4, 8448, &mut self.index_pooled),
            (Compression::C4, 512) => (4, 37440, &mut self.pooled),
            (Compression::C128, 512) => (128, 1728, &mut self.pooled),
            _ => return Err("Pro graph compressor role is outside the fixed SGLang shapes".into()),
        };
        if stream.is_null() || rank.owner.device != self.owner.device ||
            metadata.owner.device != self.owner.device || self.rows != loaded.rows ||
            !input.weights.epsilon.is_finite() || input.weights.epsilon <= 0.0
        {
            return Err("Pro graph compressor stream, owner or epsilon differs".into());
        }
        let inner = input.head * if ratio == 4 { 4 } else { 2 };
        // APE rows are window rows (C4 overlap 8, C128 ratio 128), not ring rows.
        let ape_rows = if ratio == 4 { 8 } else { 128 };
        for (buf, extent) in [
            (input.input, self.rows * inner * 4),
            (&*input.state, input.state_rows * inner * 4),
            (&*pooled, self.rows * input.head * 4),
            (input.weights.ape, input.head * ape_rows * size_of::<f32>()),
            (input.weights.norm, input.head * 4),
            (&*input.cache, input.cache_pages * page_bytes),
        ] {
            device_span(&self.owner, buf, extent)?;
        }
        let (plan, out) = metadata.operands(input.role);
        let args = CompressBuffers {
            joined: input.input.ptr(),
            raw_state: input.state.ptr_mut(),
            pooled: pooled.ptr_mut(),
            ape: input.weights.ape.ptr(),
            plan,
            norm: input.weights.norm.ptr(),
            rope: input.rope.ptr(),
            out_loc: out,
            pages: input.cache.ptr_mut(),
        };
        let status = unsafe {
            if let Some(launch) = loaded.enqueue_rows {
                launch(self.rows as u32, ratio, input.head as u32, input.weights.epsilon, &args, stream)
            } else {
                (loaded.enqueue)(ratio, input.head as u32, input.weights.epsilon, &args, stream)
            }
        };
        if status != 0 {
            return Err(format!("Pinned Pro B32 compression/store CUDA status {status}").into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::first_decode_rows;

    #[test]
    fn the_b32_swa_bound_admits_the_official_and_the_prefix_cache_pool() {
        let config = crate::pro_paged_kv::Config { owner: 0, epoch: 1, slots: BATCH, max_context: 9472, prefill_tokens_per_owner: 8192 };
        let official = PagedKv::new(config).unwrap().with_b32_padding().unwrap();
        let cached = PagedKv::new(config).unwrap().with_prefix_cache().unwrap().with_b32_padding().unwrap();
        let pages = |pool: &PagedKv| pool.layout(CachePool::Swa).pages as usize;
        assert_eq!((pages(&official), pages(&cached)), (129, 129), "form B keeps the official SWA pool");
        assert!(pages(&cached) <= MAX_B32_SWA_PAGES);
    }

    #[test]
    fn padded_b32_scratch_cannot_alias_slots_pages_or_rollover_stores() {
        use crate::pro_paged_kv::Config;
        use crate::pro_schedule::{DP_OWNERS, Phase, ProScheduler, RankCompletion, RankLocalStepPlan, SequenceCompletion};

        let mut planner = ProScheduler::new_full_prefill_8192(9, BATCH).unwrap();
        let new_page_book = |owner| PagedKv::new(Config {
            owner, epoch: 9, slots: BATCH, max_context: 9472, prefill_tokens_per_owner: 8192,
        }).unwrap();
        let mut padded = new_page_book(0).with_b32_padding().unwrap();
        let mut idle = new_page_book(1).with_b32_padding().unwrap();
        let mut strict = new_page_book(0);
        let startup = CompressionStep::with_padding(&idle, 0).unwrap();
        let sentinel = padded.b32_padding_swa_page().unwrap();
        assert_eq!(sentinel, strict.layout(CachePool::Swa).pages);
        assert_eq!(padded.available(), strict.available());
        let tail = padded.layout(CachePool::Swa).offsets((sentinel * 256) as i32).unwrap();
        assert!(tail.data >= strict.layout(CachePool::Swa).allocation_bytes());

        for slot in 0..BATCH {
            planner.submit(0, vec![42; 8192], if slot == 0 { 2 } else { 128 }).unwrap();
        }
        let finish = |planner: &mut ProScheduler, plan: &RankLocalStepPlan,
                      padded: &mut PagedKv, strict: &mut PagedKv| {
            let done: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
                step: plan.id, owner, sequences: plan.ranks[owner].sequences.iter().map(|span| {
                    SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                        request: span.request, slot: span.slot, positions: span.positions.clone(),
                        sampled_token: span.sample.then_some(7),
                    }
                }).collect(),
            });
            planner.mark_dispatched(plan.id).unwrap();
            let events = planner.complete_step(plan.id, &done).unwrap();
            padded.commit_drained(&done[0]).unwrap();
            strict.commit_drained(&done[0]).unwrap();
            for event in events {
                if let Some(slot) = event.slot.filter(|_| event.finish.is_some()) {
                    padded.retire(event.request, slot).unwrap();
                    strict.retire(event.request, slot).unwrap();
                }
            }
        };
        for _ in 0..BATCH {
            let plan = planner.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            for book in [&mut padded, &mut strict] {
                book.prepare(&plan).unwrap();
                book.mark_dispatched(plan.id).unwrap();
                let rows = book.dispatched_rows(plan.id).unwrap();
                for (span, map) in rows {
                    for position in span.positions.clone() {
                        assert!(map.row_id(CachePool::Swa, position).unwrap() < (sentinel * 256) as i32);
                    }
                }
            }
            finish(&mut planner, &plan, &mut padded, &mut strict);
        }
        let full = planner.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
        assert_eq!(full.rank_modes[1], None);
        assert_eq!(full.ranks[0].tokens.len(), BATCH);
        for book in [&mut padded, &mut strict] {
            book.prepare(&full).unwrap();
            book.mark_dispatched(full.id).unwrap();
        }
        assert_eq!(CompressionStep::gather(&padded, full.id).unwrap(),
                   CompressionStep::gather(&strict, full.id).unwrap());
        finish(&mut planner, &full, &mut padded, &mut strict);

        let skewed = planner.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
        assert!(skewed.padded_decode_b32(9472));
        assert!(!skewed.full_decode_b32(9472));
        assert_eq!(skewed.rank_modes, [Some(Phase::Decode), None, None, None, None, None, None, None]);
        assert_eq!(skewed.ranks[0].tokens.len(), 31);
        assert_eq!(skewed.ranks[0].sequences[0].slot.index, 1);
        for book in [&mut padded, &mut idle, &mut strict] {
            book.prepare(&skewed).unwrap();
            book.mark_dispatched(skewed.id).unwrap();
        }
        assert!(CompressionStep::gather(&strict, skewed.id).is_err());
        let real = CompressionStep::gather(&padded, skewed.id).unwrap();
        let empty = CompressionStep::gather(&idle, skewed.id).unwrap();
        assert_eq!(startup, empty);
        // Slot 1 at position 8193: one request ring past slot 0.
        assert_eq!(real.c128_plan[0].write_loc as usize, C128_RING + 8193 % C128_RING);
        assert!(real.c128_plan[..31].iter().all(|plan| plan.write_loc < C128_RAW_ROWS as i32));
        let swa_raw_rows = padded.layout(CachePool::Swa).pages as usize * C4_RING;
        for (lane, ((c4, c128), (out4, out128))) in empty.c4_plan.iter()
            .zip(&empty.c128_plan).zip(empty.c4_out.iter().zip(&empty.c128_out)).enumerate()
        {
            assert_eq!((c4.seq_len, c128.seq_len, out4, out128), (1, 1, &-1, &-1));
            assert_eq!(c4.write_loc as usize, swa_raw_rows + lane);
            assert_eq!(c128.write_loc as usize, C128_RAW_ROWS + lane);
            // The pinned C128 reducer pools when the raw row is 127 mod 128.
            assert_ne!(c128.write_loc % 128, 127);
        }
        assert_eq!(real.c4_plan[31], empty.c4_plan[31]);
        assert_eq!(real.c128_plan[31], empty.c128_plan[31]);
        assert!(warm_writes(&idle, skewed.id, Compression::C4).unwrap().is_empty());
        assert!(warm_writes(&idle, skewed.id, Compression::C128).unwrap().is_empty());
    }

    #[test]
    fn c4_b32_raw_tail_matches_the_first_rollover_reads() {
        for head in [128, 512] {
            let (offset, size) = c4_raw_tail_range(head, 23, 64).unwrap();
            let row_bytes = head * 16;
            assert_eq!(size, 4 * row_bytes);
            assert_eq!(offset, (23 * C4_RING + 8188 % C4_RING) * row_bytes);
            assert_eq!(decode_row(8195, 4, C4_RING, 24, 23).read_page_0 as usize * size, offset);
        }
        assert!(c4_raw_tail_range(512, 64, 64).is_err());
    }

    #[test]
    fn b32_warm_cache_saves_the_exact_packed_and_raw_rollover_destinations() {
        let prompts = std::array::from_fn::<_, BATCH, _>(|row| [8192, 8195, 8319, 8320][row % 4]);
        let (pages, plan) = first_decode_rows(&prompts, 9472, 256);
        for (role, pool, main_bytes, index_bytes) in [
            (Compression::C4, CachePool::C4, 8192, 2048),
            (Compression::C128, CachePool::C128, 4096, 0),
        ] {
            let writes = warm_writes(&pages, plan.id, role).unwrap();
            let mut offset = 0;
            for (row, (span, map)) in pages.b32_decode_rows(plan.id).unwrap().enumerate() {
                let pos = span.positions.start;
                let swa = map.row_id(CachePool::Swa, pos).unwrap();
                let layout = pages.layout(CachePool::Swa);
                let base = layout.offsets(swa).unwrap();
                assert_eq!(writes[offset], WarmWrite::row(WarmBuffer::Swa, base.data, 576));
                assert_eq!(writes[offset + 1], WarmWrite::row(WarmBuffer::Swa, base.scale, 8));
                let raw = if role == Compression::C4 {
                    (swa as usize / FULL_PAGE_TOKENS) * C4_RING + pos % C4_RING
                } else {
                    row * C128_RING + pos % C128_RING
                };
                assert_eq!(writes[offset + 2], WarmWrite::row(WarmBuffer::RawMain, raw * main_bytes, main_bytes));
                offset += 3;
                if index_bytes != 0 {
                    assert_eq!(writes[offset], WarmWrite::row(WarmBuffer::RawIndex, raw * index_bytes, index_bytes));
                    offset += 1;
                }
                if let Some(logical) = map.writes(pool).next() {
                    let id = map.row_id(pool, logical).unwrap();
                    let layout = pages.layout(pool);
                    let dest = layout.offsets(id).unwrap();
                    assert_eq!(writes[offset], WarmWrite::row(WarmBuffer::Extra, dest.data, 576));
                    assert_eq!(writes[offset + 1], WarmWrite::row(WarmBuffer::Extra, dest.scale, 8));
                    offset += 2;
                    if role == Compression::C4 {
                        let page = id as usize / 64;
                        assert_eq!(writes[offset], WarmWrite::row(WarmBuffer::Index, page * 8448, 8448));
                        offset += 1;
                    }
                }
            }
            assert_eq!(offset, writes.len());
        }
    }

    #[test]
    fn b32_shared_compressor_upload_matches_the_four_legacy_inputs() {
        let prompts = std::array::from_fn::<_, BATCH, _>(|row| [8192, 8195, 8319, 8320][row % 4]);
        let (pages, plan) = first_decode_rows(&prompts, 9472, 128);
        let inputs = CompressionStep::gather(&pages, plan.id).unwrap();
        let uploaded = ig_kernels::as_bytes(std::slice::from_ref(&inputs));
        let mut expected = Vec::new();
        for row in inputs.c4_plan.iter().chain(&inputs.c128_plan) {
            expected.extend(row.seq_len.to_le_bytes());
            expected.extend(row.write_loc.to_le_bytes());
            expected.extend(row.read_page_0.to_le_bytes());
            expected.extend(row.read_page_1.to_le_bytes());
        }
        expected.extend(ig_kernels::as_bytes(&inputs.c4_out));
        expected.extend(ig_kernels::as_bytes(&inputs.c128_out));
        assert_eq!(uploaded, expected);
    }

    #[test]
    fn b32_compress_metadata_uses_actual_swa_ring_and_compressed_pages() {
        let prompts = std::array::from_fn::<_, BATCH, _>(|row| {
            [8192, 8195, 8319, 8320][row % 4]
        });
        let (pages, plan) = first_decode_rows(&prompts, 9472, 128);
        let result = CompressionStep::gather(&pages, plan.id).unwrap();
        assert_eq!(size_of::<DecodePlanRow>(), 16);
        assert_eq!(std::mem::align_of::<DecodePlanRow>(), 16);
        for (row, ((span, map), position)) in pages.dispatched_rows(plan.id).unwrap().zip(prompts).enumerate() {
            assert_eq!(span.positions.start, position);
            let as_page = |i| map.row_id(CachePool::Swa, i).unwrap() as usize / FULL_PAGE_TOKENS;
            let c4 = result.c4_plan[row];
            assert_eq!(c4.seq_len as usize, position + 1);
            assert_eq!(c4.write_loc as usize, as_page(position) * C4_RING + position % C4_RING);
            assert_eq!(c4.read_page_0 as usize,
                       as_page(position - 4) * (C4_RING / 4) + ((position - 4) % C4_RING) / 4);
            let c128 = result.c128_plan[row];
            assert_eq!(c128.write_loc as usize, row * C128_RING + position % C128_RING);
            // c_plan.cuh's request ring: read pages are ring rows / 128.
            let page = |p: usize| ((row * C128_RING + p % C128_RING) / 128) as i32;
            assert_eq!((c128.read_page_0, c128.read_page_1), (page(position - 128), page(position)));
            for (ratio, pool, index) in [(4, CachePool::C4, result.c4_out[row]),
                                        (128, CachePool::C128, result.c128_out[row])] {
                if (position + 1) % ratio == 0 {
                    assert_eq!(index, i64::from(map.row_id(pool, position / ratio).unwrap()));
                } else {
                    assert_eq!(index, -1);
                }
            }
        }
        assert_ne!(result.c4_plan[0].read_page_0 / 2, result.c4_plan[0].read_page_1 / 2);
    }
}
