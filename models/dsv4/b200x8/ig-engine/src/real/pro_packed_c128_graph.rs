//! Resident SWA and C128 attention graphs. Scheduling and projection stay outside capture.
use super::*;
use crate::{
    pro_flashmla_v4::FULL_PAGE_TOKENS,
    pro_schedule::{Phase, RankLocalStepPlan},
};
use ig_kernels::{
    pro_decode_metadata::{
        launch_on_stream, ProDecodeMetaInputs, ProDecodeMetaOutputs, ProDecodeMetaShape,
    },
    SideStream,
};

/// R2 D-3e: decode step inputs gathered once per staging pass. They depend
/// only on the page book, the dispatched spans, the row count and the ratio,
/// so every layer of a ratio shares them within one verify lane.
#[derive(Default)]
pub(in crate::real) struct DecodeStageMemo {
    inputs: Vec<(Compression, usize, StepInputs)>,
    /// The layers' H2D copies, issued together by [`DecodeStageMemo::submit`].
    copies: ig_kernels::CopyBatch,
}

impl DecodeStageMemo {
    /// # Safety
    /// As [`ig_kernels::CopyBatch::submit`]; `stream` is the staging stream.
    pub(in crate::real) unsafe fn submit(&mut self, stream: &SideStream) -> Result<()> {
        unsafe { self.copies.submit(stream)? };
        Ok(())
    }
}

#[derive(PartialEq, Eq)]
pub(super) struct StepInputs {
    pub(super) swa_rows: Vec<i32>,
    pub(super) c128_table: Vec<i32>,
    pub(super) extra_write_slots: Vec<i32>,
}

#[cfg(test)]
pub(super) fn gather_step_inputs(
    pages: &PagedKv,
    plan: &RankLocalStepPlan,
    owner: usize,
    batch: usize,
    table_width: usize,
) -> Result<StepInputs> {
    gather_decode_inputs(pages, plan, owner, batch, table_width, Compression::C128)
}

pub(super) fn gather_decode_inputs(
    pages: &PagedKv,
    plan: &RankLocalStepPlan,
    owner: usize,
    batch: usize,
    table_width: usize,
    compression: Compression,
) -> Result<StepInputs> {
    let phase = *plan.rank_modes.get(owner).ok_or("Resident C128 graph owner is absent")?;
    let spans = &plan.ranks[owner].sequences;
    gather_reserved_decode_inputs(pages, (plan.id, phase, spans), owner, batch, table_width, compression)
}

fn gather_reserved_decode_inputs(
    pages: &PagedKv,
    (step, phase, spans): (crate::pro_schedule::StepId, Option<Phase>, &[crate::pro_schedule::SequenceSpan]),
    owner: usize,
    batch: usize,
    table_width: usize,
    compression: Compression,
) -> Result<StepInputs> {
    let config = pages.config();
    let padding_page = pages.b32_padding_swa_page();
    if owner != config.owner
        || pages.dispatched_phase(step)? != phase
        || (phase != Some(Phase::Decode) && !(padding_page.is_some() && phase.is_none()))
        || table_width != config.max_context.div_ceil(FULL_PAGE_TOKENS)
    {
        return Err("Resident C128 graph requires a matching local decode plan".into());
    }
    let reserved = pages.dispatched_rows(step)?;
    if spans.len() != reserved.len() || spans.len() > batch
        || (padding_page.is_none() && spans.len() != batch)
    {
        return Err("Resident C128 graph requires the full fixed decode bucket".into());
    }

    let mut result = padded_step_inputs(batch, table_width, padding_page, spans.len())?;
    for (row, (span, (expected, mapped))) in spans.iter().zip(reserved).enumerate() {
        if span != expected
            || span.tokens != (row..row + 1)
            || span.positions.len() != 1
            || !span.sample
        {
            return Err("Resident C128 graph row differs from the dispatched page plan".into());
        }
        let swa = if compression == Compression::C128 {
            let mut swa = [-1; 4];
            let table = row * table_width;
            mapped.copy_decode_graph_metadata(
                &mut swa,
                &mut result.c128_table[table..table + table_width],
            )?;
            if let Some(logical) = mapped.writes(CachePool::C128).next() {
                result.extra_write_slots.push(mapped.row_id(CachePool::C128, logical)?);
            }
            swa
        } else {
            mapped.swa_decode_graph_row()?
        };
        result.swa_rows[row * 4..row * 4 + 4].copy_from_slice(&swa);
    }
    Ok(result)
}

fn padded_step_inputs(
    batch: usize, table_width: usize, padding_page: Option<u32>, real_rows: usize,
) -> Result<StepInputs> {
    let mut result = StepInputs {
        swa_rows: vec![-1; batch * 4],
        c128_table: vec![-1; batch * table_width],
        extra_write_slots: Vec::new(),
    };
    if let Some(page) = padding_page {
        for row in result.swa_rows.chunks_exact_mut(4).skip(real_rows) {
            row[1] = i32::try_from(page)?;
        }
    }
    Ok(result)
}

/// A fixed metadata and SWA-write leaf for the enclosing model capture.
#[allow(dead_code)]
pub(in crate::real) struct ProB32PackedMetadata {
    owner: ProOperatorOwner,
    layout: DecodeLayout,
    rank: ProRank,
    shape: ProDecodeMetaShape,
    compression: Compression,
    swa_rows: DeviceBuf,
    c128_table: DeviceBuf,
    positions: DeviceBuf,
    swa_write_slots: DeviceBuf,
    swa_indices: DeviceBuf,
    swa_lengths: DeviceBuf,
    c128_write_slots: DeviceBuf,
    c128_indices: DeviceBuf,
    c128_lengths: DeviceBuf,
    status: DeviceBuf,
    host_swa_rows: DeviceBuf,
    host_c128_table: DeviceBuf,
    /// R2 D-5 O-2c: the outputs are views of the verify graph's in-graph
    /// SGLang core metadata; this leaf neither stages nor launches.
    external: bool,
    /// The instance this leaf binds: the long one reads the whole arena, the long rotary
    /// tables and full-length C128 rows, and takes its metadata from the core metadata only.
    geometry: AttentionGeometry,
}

#[allow(dead_code)]
impl ProB32PackedMetadata {
    pub(in crate::real) fn allocate(
        runtime: &ProPackedAttentionRank, pages: &PagedKv, compression: Compression,
    ) -> Result<Self> {
        Self::allocate_rows(runtime, pages, compression, 32)
    }

    pub(in crate::real) fn allocate_rows(
        runtime: &ProPackedAttentionRank, pages: &PagedKv, compression: Compression, rows: usize,
    ) -> Result<Self> {
        let config = pages.config();
        if !(crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) || rows == crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS)
            || config.slots != 32 || config.owner != runtime.rank.rank() || config.max_context != 9472
            || config.max_context != runtime.max_context
        {
            return Err("Pro B32 packed decode metadata requires an owning fixed 9472 page book".into());
        }
        let layout = decode_layout(pages, rows, compression, config.max_context);
        let shape = ProDecodeMetaShape {
            rows: layout.batch,
            max_context: runtime.max_context as u32,
            swa_pages: layout.swa.pages,
            c128_pages: if compression == Compression::C128 { layout.extra.pages } else { 0 },
        };
        let [main, table, position, scalar, swa, extra] = shape.bytes()?;
        runtime.owner.budget((main + table + position + scalar * 5 + swa + extra) as u64)?;
        Ok(Self {
            owner: runtime.owner.child(),
            layout,
            rank: runtime.rank,
            shape,
            compression,
            swa_rows: DeviceBuf::alloc(main)?,
            c128_table: DeviceBuf::alloc(table)?,
            positions: DeviceBuf::alloc(position)?,
            swa_write_slots: DeviceBuf::alloc(scalar)?,
            swa_indices: DeviceBuf::alloc(swa)?,
            swa_lengths: DeviceBuf::alloc(scalar)?,
            c128_write_slots: DeviceBuf::alloc(scalar)?,
            c128_indices: DeviceBuf::alloc(extra)?,
            c128_lengths: DeviceBuf::alloc(scalar)?,
            status: DeviceBuf::alloc(scalar)?,
            host_swa_rows: DeviceBuf::alloc_pinned(main)?,
            host_c128_table: DeviceBuf::alloc_pinned(table)?,
            external: false,
            geometry: AttentionGeometry::Short,
        })
    }

    /// The long-geometry leaf of a long graph: full-length C128 rows (8,192) over the whole
    /// arena and the long rotary tables. The resident metadata kernel (`pro_decode_metadata.cu`:
    /// one 128-lane block per row, 2,048 C128 pages) cannot build these rows, so this leaf only
    /// serves through [`Self::adopt_core`]: SGLang's core metadata kernels, which the verify
    /// graph runs with runtime widths, fill its outputs.
    pub(in crate::real) fn allocate_long_rows(
        runtime: &ProPackedAttentionRank, pages: &PagedKv, compression: Compression, rows: usize,
    ) -> Result<Self> {
        let config = pages.config();
        if !(crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) || rows == crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS)
            || config.owner != runtime.rank.rank() || config.max_context != runtime.max_context
            || !runtime.long_geometry_loaded()
        {
            return Err("Pro long packed decode metadata needs an owning page book and the long instance".into());
        }
        let geometry = AttentionGeometry::Long;
        let extra = extra_pool(compression)
            .map(|pool| super::long_geometry::region_layout(pages.layout(pool), super::long_geometry::arena_layout(pages, pool), geometry))
            .transpose()?
            .unwrap_or_default();
        let layout = decode_layout_for(pages, rows, compression, config.max_context, PlanInstance { geometry, extra });
        let shape = ProDecodeMetaShape {
            rows: layout.batch,
            max_context: u32::try_from(geometry.rope_rows(config.max_context))?,
            swa_pages: layout.swa.pages,
            c128_pages: if compression == Compression::C128 { layout.extra.pages } else { 0 },
        };
        // Every layer's C128 output has the core metadata's width, as the short leaf's does.
        let [position, scalar, swa, extra_bytes] = long_metadata_bytes(rows, geometry.c128_decode_width(config.max_context));
        runtime.owner.budget((position + scalar * 5 + swa + extra_bytes) as u64)?;
        Ok(Self {
            owner: runtime.owner.child(),
            layout,
            rank: runtime.rank,
            shape,
            compression,
            // Never staged: the core metadata builds the rows on the device.
            swa_rows: DeviceBuf::alloc(4)?,
            c128_table: DeviceBuf::alloc(4)?,
            positions: DeviceBuf::alloc(position)?,
            swa_write_slots: DeviceBuf::alloc(scalar)?,
            swa_indices: DeviceBuf::alloc(swa)?,
            swa_lengths: DeviceBuf::alloc(scalar)?,
            c128_write_slots: DeviceBuf::alloc(scalar)?,
            c128_indices: DeviceBuf::alloc(extra_bytes)?,
            c128_lengths: DeviceBuf::alloc(scalar)?,
            status: DeviceBuf::alloc(scalar)?,
            host_swa_rows: DeviceBuf::alloc_pinned(4)?,
            host_c128_table: DeviceBuf::alloc_pinned(4)?,
            external: false,
            geometry,
        })
    }

    pub(in crate::real) fn geometry(&self) -> AttentionGeometry {
        self.geometry
    }

    /// R2 D-5 O-2c: read the verify graph's shared core metadata outputs
    /// (positions, SWA write slots, SWA indices and lengths, C128 indices
    /// and lengths, as [`Self::core_outputs`]) instead of building them.
    ///
    /// # Safety
    /// Before any decode binding or capture reads these outputs; `outputs`
    /// outlive this metadata and every graph that reads it.
    pub(in crate::real) unsafe fn adopt_core(&mut self, outputs: [&DeviceBuf; 6]) -> Result<()> {
        self.owner.check()?;
        let mine = self.core_outputs()?.map(DeviceBuf::bytes);
        if self.external || outputs.iter().zip(mine).any(|(output, bytes)| output.bytes() != bytes
            || output.device() != self.owner.device)
        {
            return Err("Pro verify core metadata outputs differ from the 64-row metadata".into());
        }
        let view = |buffer: &DeviceBuf| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes());
        let [positions, swa_write_slots, swa_indices, swa_lengths, c128_indices, c128_lengths] = outputs;
        self.positions = view(positions);
        self.swa_write_slots = view(swa_write_slots);
        self.swa_indices = view(swa_indices);
        self.swa_lengths = view(swa_lengths);
        self.c128_indices = view(c128_indices);
        self.c128_lengths = view(c128_lengths);
        let bytes = self.status.bytes();
        ig_kernels::zero_async(&mut self.status, bytes)?;
        ig_kernels::sync_per_thread()?;
        self.external = true;
        Ok(())
    }

    /// # Safety
    /// Run on the origin stream before warmup or replay. Its previous
    /// upload must be drained before overwriting the pinned staging rows.
    pub(in crate::real) unsafe fn stage(
        &mut self, pages: &PagedKv, plan: &RankLocalStepPlan, stream: &SideStream,
    ) -> Result<()> {
        let owner = self.rank.rank();
        let reserved = (plan.id, plan.rank_modes[owner], plan.ranks[owner].sequences.as_slice());
        unsafe { self.stage_reserved(pages, reserved, stream) }
    }

    /// # Safety
    /// The caller has dispatched these exact sequence spans and drained the
    /// preceding pinned upload. Token values stay independent of page metadata.
    pub(in crate::real) unsafe fn stage_reserved(
        &mut self, pages: &PagedKv,
        reserved: (crate::pro_schedule::StepId, Option<Phase>, &[crate::pro_schedule::SequenceSpan]),
        stream: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        if self.external || self.geometry == AttentionGeometry::Long {
            return Ok(());
        }
        stream.require_outside_capture()?;
        let config = pages.config();
        if config.owner != self.rank.rank()
            || decode_layout(pages, self.shape.rows as usize, self.compression, config.max_context) != self.layout
        {
            return Err("Pro B32 packed metadata page geometry changed".into());
        }
        let rows = gather_reserved_decode_inputs(
            pages, reserved, config.owner, self.shape.rows as usize, config.max_context.div_ceil(FULL_PAGE_TOKENS),
            self.compression,
        )?;
        unsafe { self.stage_inputs(&rows, stream) }
    }

    /// [`Self::stage_reserved`] through `memo`, which must not outlive the
    /// page book state (one verify lane of one step).
    ///
    /// # Safety
    /// As [`Self::stage_reserved`].
    pub(in crate::real) unsafe fn stage_reserved_memo(
        &mut self, pages: &PagedKv,
        reserved: (crate::pro_schedule::StepId, Option<Phase>, &[crate::pro_schedule::SequenceSpan]),
        stream: &SideStream, memo: &mut DecodeStageMemo,
    ) -> Result<()> {
        self.owner.check()?;
        if self.external || self.geometry == AttentionGeometry::Long {
            return Ok(());
        }
        stream.require_outside_capture()?;
        let config = pages.config();
        let rows = self.shape.rows as usize;
        if config.owner != self.rank.rank()
            || decode_layout(pages, rows, self.compression, config.max_context) != self.layout
        {
            return Err("Pro B32 packed metadata page geometry changed".into());
        }
        let DecodeStageMemo { inputs, copies } = memo;
        let at = match inputs.iter().position(|(ratio, count, _)| *ratio == self.compression && *count == rows) {
            Some(at) => at,
            None => {
                let gathered = gather_reserved_decode_inputs(
                    pages, reserved, config.owner, rows, config.max_context.div_ceil(FULL_PAGE_TOKENS), self.compression,
                )?;
                inputs.push((self.compression, rows, gathered));
                inputs.len() - 1
            }
        };
        let staged = &inputs[at].2;
        self.host_swa_rows.write(0, ig_kernels::as_bytes(&staged.swa_rows))?;
        self.host_c128_table.write(0, ig_kernels::as_bytes(&staged.c128_table))?;
        copies.push_pinned(&mut self.swa_rows, &self.host_swa_rows)?;
        copies.push_pinned(&mut self.c128_table, &self.host_c128_table)?;
        Ok(())
    }

    /// R2 D-4a-3: stage one verify lane of a 64-row single-pass metadata.
    /// Lane `half` fills rows `[32 * half, 32 * half + 32)` from its own
    /// 32-row subpass (selected on `pages` by the caller); the second lane
    /// queues the upload of the whole table through `memo`.
    ///
    /// # Safety
    /// As [`Self::stage_reserved_memo`]; stage lane 0 before lane 1 of one step.
    pub(in crate::real) unsafe fn stage_reserved_memo_half(
        &mut self, pages: &PagedKv,
        reserved: (crate::pro_schedule::StepId, Option<Phase>, &[crate::pro_schedule::SequenceSpan]),
        stream: &SideStream, memo: &mut DecodeStageMemo, half: usize,
    ) -> Result<()> {
        const LANE: usize = 32;
        self.owner.check()?;
        if self.external || self.geometry == AttentionGeometry::Long {
            return Ok(());
        }
        stream.require_outside_capture()?;
        let config = pages.config();
        let rows = self.shape.rows as usize;
        if rows != crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS || half >= rows / LANE || config.owner != self.rank.rank()
            || decode_layout(pages, rows, self.compression, config.max_context) != self.layout
        {
            return Err("Pro verify metadata half staging needs the 64-row geometry".into());
        }
        let DecodeStageMemo { inputs, copies } = memo;
        let at = match inputs.iter().position(|(ratio, count, _)| *ratio == self.compression && *count == LANE) {
            Some(at) => at,
            None => {
                let gathered = gather_reserved_decode_inputs(
                    pages, reserved, config.owner, LANE, config.max_context.div_ceil(FULL_PAGE_TOKENS), self.compression,
                )?;
                inputs.push((self.compression, LANE, gathered));
                inputs.len() - 1
            }
        };
        let staged = &inputs[at].2;
        let swa = ig_kernels::as_bytes(&staged.swa_rows);
        let table = ig_kernels::as_bytes(&staged.c128_table);
        let halves = rows / LANE;
        if halves * swa.len() != self.host_swa_rows.bytes() || halves * table.len() != self.host_c128_table.bytes() {
            return Err("Pro verify metadata lane rows differ from their share of the table".into());
        }
        self.host_swa_rows.write(half * swa.len(), swa)?;
        self.host_c128_table.write(half * table.len(), table)?;
        // The last lane queues the upload of the whole table.
        if half + 1 == halves {
            copies.push_pinned(&mut self.swa_rows, &self.host_swa_rows)?;
            copies.push_pinned(&mut self.c128_table, &self.host_c128_table)?;
        }
        Ok(())
    }

    /// R2 D-4a-3: stage an idle verify lane of a 64-row single-pass metadata
    /// as the read-only padding rows of [`Self::stage_empty`]; the second lane
    /// queues the upload of the whole table through `memo`.
    ///
    /// # Safety
    /// As [`Self::stage_reserved_memo_half`].
    pub(in crate::real) unsafe fn stage_empty_half(
        &mut self, pages: &PagedKv, stream: &SideStream, memo: &mut DecodeStageMemo, half: usize,
    ) -> Result<()> {
        const LANE: usize = 32;
        self.owner.check()?;
        if self.external || self.geometry == AttentionGeometry::Long {
            return Ok(());
        }
        stream.require_outside_capture()?;
        let config = pages.config();
        let page = pages.b32_padding_swa_page().ok_or("Pro B32 dummy SWA page is absent")?;
        let rows = self.shape.rows as usize;
        if rows != crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS || half >= rows / LANE || config.owner != self.rank.rank()
            || decode_layout(pages, rows, self.compression, config.max_context) != self.layout
        {
            return Err("Pro verify metadata idle half needs the 64-row geometry".into());
        }
        let staged = padded_step_inputs(LANE, config.max_context.div_ceil(FULL_PAGE_TOKENS), Some(page), 0)?;
        let swa = ig_kernels::as_bytes(&staged.swa_rows);
        let table = ig_kernels::as_bytes(&staged.c128_table);
        let halves = rows / LANE;
        if halves * swa.len() != self.host_swa_rows.bytes() || halves * table.len() != self.host_c128_table.bytes() {
            return Err("Pro verify metadata idle lane rows differ from their share of the table".into());
        }
        self.host_swa_rows.write(half * swa.len(), swa)?;
        self.host_c128_table.write(half * table.len(), table)?;
        if half + 1 == halves {
            memo.copies.push_pinned(&mut self.swa_rows, &self.host_swa_rows)?;
            memo.copies.push_pinned(&mut self.c128_table, &self.host_c128_table)?;
        }
        Ok(())
    }

    /// # Safety
    /// Startup only. The padded SWA page is the initialized, read-only
    /// sentinel; every write slot stays disabled.
    pub(in crate::real) unsafe fn stage_empty(
        &mut self, pages: &PagedKv, stream: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        if self.external || self.geometry == AttentionGeometry::Long {
            return Ok(());
        }
        stream.require_outside_capture()?;
        let config = pages.config();
        let page = pages.b32_padding_swa_page().ok_or("Pro B32 dummy SWA page is absent")?;
        if config.owner != self.rank.rank()
            || decode_layout(pages, self.shape.rows as usize, self.compression, config.max_context) != self.layout
        {
            return Err("Pro B32 dummy cache geometry differs".into());
        }
        let rows = padded_step_inputs(self.shape.rows as usize, config.max_context.div_ceil(FULL_PAGE_TOKENS), Some(page), 0)?;
        unsafe { self.stage_inputs(&rows, stream) }
    }

    unsafe fn stage_inputs(&mut self, rows: &StepInputs, stream: &SideStream) -> Result<()> {
        self.host_swa_rows.write(0, ig_kernels::as_bytes(&rows.swa_rows))?;
        self.host_c128_table.write(0, ig_kernels::as_bytes(&rows.c128_table))?;
        unsafe { stream.stage_from_pinned(&mut self.swa_rows, &self.host_swa_rows) }?;
        if let Err(error) = unsafe {
            stream.stage_from_pinned(&mut self.c128_table, &self.host_c128_table)
        } {
            if let Err(drain) = stream.synchronize() {
                eprintln!("Pro B32 packed metadata staging did not drain: {drain}");
                std::process::abort();
            }
            return Err(error.into());
        }
        Ok(())
    }

    /// # Safety
    /// Stage this step first. Keep all device allocations valid through
    /// replay and graph destruction and keep dependent launches on this stream.
    pub(in crate::real) unsafe fn enqueue(&mut self, stream: *mut c_void) -> Result<()> {
        self.owner.check()?;
        if self.external {
            return Ok(());
        }
        if self.geometry == AttentionGeometry::Long {
            return Err("Pro long packed decode metadata comes from the core metadata only".into());
        }
        unsafe {
            launch_on_stream(
                ProDecodeMetaInputs {
                    swa_rows: &self.swa_rows,
                    c128_page_table: &self.c128_table,
                },
                ProDecodeMetaOutputs {
                    positions: &mut self.positions,
                    swa_write_slots: &mut self.swa_write_slots,
                    swa_indices: &mut self.swa_indices,
                    swa_lengths: &mut self.swa_lengths,
                    c128_write_slots: &mut self.c128_write_slots,
                    c128_indices: &mut self.c128_indices,
                    c128_lengths: &mut self.c128_lengths,
                    status: &mut self.status,
                },
                self.shape,
                stream,
            )
        }
        .map_err(Into::into)
    }

    pub(in crate::real) fn positions(&self) -> &DeviceBuf {
        &self.positions
    }

    pub(in crate::real) fn compression(&self) -> Compression {
        self.compression
    }

    /// R2 D-5 O-2b: the outputs SGLang's verify core metadata replaces, of a
    /// 64-row metadata: positions, SWA write slots, SWA indices and lengths,
    /// C128 indices and lengths.
    pub(in crate::real) fn core_outputs(&self) -> Result<[&DeviceBuf; 6]> {
        if self.shape.rows as usize != crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS {
            return Err("Pro verify core metadata compares a 64-row metadata".into());
        }
        Ok([&self.positions, &self.swa_write_slots, &self.swa_indices, &self.swa_lengths, &self.c128_indices,
            &self.c128_lengths])
    }

    pub(in crate::real) fn verify_status(
        &self, read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let mut bytes = [0; crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS * size_of::<i32>()];
        let bytes = bytes.get_mut(..self.shape.rows as usize * size_of::<i32>())
            .ok_or("Pro B32 packed metadata status exceeds 64 rows")?;
        read(&self.status, 0, bytes)?;
        if bytes.iter().any(|&byte| byte != 0) {
            let codes = bytes.as_chunks::<4>().0.iter().map(|code| i32::from_ne_bytes(*code))
                .collect::<Vec<_>>();
            return Err(format!("Pro B32 packed metadata rejected rows: {codes:?}").into());
        }
        Ok(())
    }

    fn check_layer(&self, runtime: &ProPackedAttentionRank, layer: &ProPackedAttentionLayer) -> Result<()> {
        self.owner.check()?;
        layer.owner.check()?;
        runtime.owner.check()?;
        if self.owner.device != layer.owner.device || self.owner.device != runtime.owner.device
            || self.rank != runtime.rank || layer.compression != self.compression || self.layout.swa != layer.swa.layout
            || layer.extra.as_ref().map(|pool| pool.region(self.geometry).map(|(region, _)| region)).transpose()?
                != extra_pool(self.compression).map(|_| self.layout.extra)
        {
            return Err("Pro B32 packed metadata and layer cache owners differ".into());
        }
        Ok(())
    }

    /// # Safety
    /// The caller must own the buffers and layer through capture teardown.
    /// If C4 is enabled, use (ids, lengths) from its bound index scorer.
    pub(in crate::real) unsafe fn model_decode_binding(
        &self, runtime: &ProPackedAttentionRank, layer: &ProPackedAttentionLayer,
        query: &DeviceBuf, sink: &DeviceBuf, output: &mut DeviceBuf,
        c4: Option<(&DeviceBuf, &DeviceBuf)>,
    ) -> Result<(DecodeLayout, crate::real::pro_flashmla_v4_bridge::RawBuffers)> {
        self.check_layer(runtime, layer)?;
        let region = layer.extra.as_ref().map(|pool| pool.region(self.geometry)).transpose()?;
        let extra = match (region, self.compression, c4) {
            (None, Compression::None, None) => None,
            (Some((_, cache)), Compression::C128, None) => Some(ExtraKv {
                cache, indices: &self.c128_indices, lengths: &self.c128_lengths,
            }),
            (Some((_, cache)), Compression::C4, Some((indices, lengths))) => Some(ExtraKv {
                cache, indices, lengths,
            }),
            _ => return Err("Pro B32 FlashMLA binding is missing its compression metadata".into()),
        };
        let buffers = BorrowedDecode {
            q_bf16: query,
            swa_u8: &layer.swa.bytes,
            swa_indices_i32: &self.swa_indices,
            swa_lengths_i32: &self.swa_lengths,
            attn_sink_f32: sink,
            extra,
            output_bf16: output,
            output_lse_f32: None,
        };
        Ok((self.layout, buffers.raw()))
    }

    /// # Safety
    /// Enqueue after metadata and fused QKV on the caller's graph stream.
    /// Keep the fixed QKV allocation, layer and metadata alive through teardown.
    pub(in crate::real) unsafe fn enqueue_swa(
        &self, runtime: &ProPackedAttentionRank, layer: &mut ProPackedAttentionLayer,
        projection: (&DeviceBuf, usize, usize), stream: *mut c_void,
    ) -> Result<()> {
        self.check_layer(runtime, layer)?;
        let (qkv, byte_offset, stride) = projection;
        if (byte_offset, stride) != (1536 * 2, 2048) {
            return Err("Pro B32 packed SWA must consume the official fused QKV tail".into());
        }
        device_span(&self.owner, qkv, self.shape.rows as usize * stride * 2)?;
        let (rope, rotary_rows) = runtime.rope_for(self.compression, self.geometry)?;
        let writer = &runtime.writers.swa;
        let swa = SwaWrite {
            projection: Buffer {
                ptr: unsafe { qkv.ptr().cast::<u8>().add(byte_offset) }.cast_mut().cast(),
                bytes: (qkv.bytes() - byte_offset) as u64,
            },
            norm_weight: Buffer::read(&layer.norm_bf16),
            rotary: Buffer::read(rope),
            positions: Buffer::read(&self.positions),
            slots: Buffer::read(&self.swa_write_slots),
            pages: Buffer::write(&mut layer.swa.bytes),
            rows: i64::from(self.shape.rows),
            projection_row_stride: stride as i64,
            rotary_rows: rotary_rows as i64,
            page_count: i64::from(self.layout.swa.pages),
        };
        let code = unsafe {
            (writer.launch)(writer.handle.as_ptr(), &swa, self.owner.device, stream, layer.epsilon)
        };
        writer_status(code, runtime.writers.last_error)
    }
}

/// Bytes of a long leaf's outputs: I64 positions, any I32 scalar row output, SWA indices
/// (`[rows, 128]`) and C128 indices (`[rows, width]`).
fn long_metadata_bytes(rows: usize, c128_width: usize) -> [usize; 4] {
    let scalar = rows * size_of::<i32>();
    [rows * size_of::<i64>(), scalar, scalar * SWA_WINDOW, scalar * c128_width]
}

struct Workspace {
    query: DeviceBuf,
    projection: DeviceBuf,
    sink: DeviceBuf,
    output: DeviceBuf,
    swa_rows: DeviceBuf,
    c128_table: DeviceBuf,
    positions: DeviceBuf,
    swa_write_slots: DeviceBuf,
    swa_indices: DeviceBuf,
    swa_lengths: DeviceBuf,
    c128_write_slots: DeviceBuf,
    c128_indices: DeviceBuf,
    c128_lengths: DeviceBuf,
    status: DeviceBuf,
    compact_extra_slots: DeviceBuf,
    host_swa_rows: DeviceBuf,
    host_c128_table: DeviceBuf,
    host_extra_slots: DeviceBuf,
    input_ready: Option<ig_kernels::XEvent>,
}

impl Workspace {
    fn allocate(owner: &ProOperatorOwner, shape: ProDecodeMetaShape) -> Result<Self> {
        let [main, table, position, scalar, swa, extra] = shape.bytes()?;
        let q_bytes = shape.rows as usize * Q_HEADS * HEAD_DIM * 2;
        let projection_bytes = shape.rows as usize * HEAD_DIM * 2;
        let sink_bytes = Q_HEADS * 4;
        owner.budget(
            (q_bytes * 2
                + projection_bytes
                + sink_bytes
                + main
                + table
                + position
                + scalar * 6
                + swa
                + extra) as u64,
        )?;
        let mut workspace = Self {
            query: DeviceBuf::alloc(q_bytes)?,
            projection: DeviceBuf::alloc(projection_bytes)?,
            sink: DeviceBuf::alloc(sink_bytes)?,
            output: DeviceBuf::alloc(q_bytes)?,
            swa_rows: DeviceBuf::alloc(main)?,
            c128_table: DeviceBuf::alloc(table)?,
            positions: DeviceBuf::alloc(position)?,
            swa_write_slots: DeviceBuf::alloc(scalar)?,
            swa_indices: DeviceBuf::alloc(swa)?,
            swa_lengths: DeviceBuf::alloc(scalar)?,
            c128_write_slots: DeviceBuf::alloc(scalar)?,
            c128_indices: DeviceBuf::alloc(extra)?,
            c128_lengths: DeviceBuf::alloc(scalar)?,
            status: DeviceBuf::alloc(scalar)?,
            compact_extra_slots: DeviceBuf::alloc(scalar)?,
            host_swa_rows: DeviceBuf::alloc_pinned(main)?,
            host_c128_table: DeviceBuf::alloc_pinned(table)?,
            host_extra_slots: DeviceBuf::alloc_pinned(scalar)?,
            input_ready: Some(ig_kernels::XEvent::new()?),
        };
        // Warmup uses idle metadata. The pinned SWA writer skips negative slots.
        workspace.query.write(0, &vec![0; q_bytes])?;
        workspace.projection.write(0, &vec![0; projection_bytes])?;
        workspace.sink.write(0, &vec![0; sink_bytes])?;
        workspace.swa_rows.write(0, &vec![0xff; main])?;
        workspace.c128_table.write(0, &vec![0xff; table])?;
        Ok(workspace)
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        if let Some(event) = self.input_ready.take() {
            let _ = event.destroy();
        }
    }
}

/// Owns fixed-address buffers and exclusively borrows the real C128 layer
/// and its cache arenas until the captured graph is drained and destroyed.
pub struct ProPackedResidentDecodeGraph<'a> {
    graph: FlashMlaV4Graph<'a>,
    workspace: Workspace,
    layer: &'a mut ProPackedAttentionLayer,
    runtime: &'a ProPackedAttentionRank,
    stream: &'a SideStream,
    layout: DecodeLayout,
}

pub type ProPackedC128Graph<'a> = ProPackedResidentDecodeGraph<'a>;

impl ProPackedAttentionLayer {
    /// Read packed C128 cache bytes for a small correctness fixture.
    pub fn read_c128_cache_witness(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        self.owner.check()?;
        if self.poisoned || self.compression != Compression::C128 {
            return Err("A drained C128 layer is required for a cache witness".into());
        }
        let extra = self.extra.as_ref().ok_or("C128 cache pool is absent")?;
        let mut swa_bytes = vec![0; self.swa.bytes.bytes()];
        let mut extra_bytes = vec![0; extra.bytes.bytes()];
        self.swa.bytes.read(0, &mut swa_bytes)?;
        extra.bytes.read(0, &mut extra_bytes)?;
        Ok((swa_bytes, extra_bytes))
    }

    /// Capture the packed attention stage with a fixed number of active decode
    /// rows. Use the same layer and cache arena used for the eager prefill.
    pub fn capture_c128_attention<'a>(
        &'a mut self,
        runtime: &'a ProPackedAttentionRank,
        pages: &PagedKv,
        batch: usize,
        stream: &'a SideStream,
    ) -> Result<ProPackedC128Graph<'a>> {
        self.capture_resident_decode(runtime, pages, batch, stream, Compression::C128)
    }

    /// Capture the fixed 32-row SWA-only packed decode leaf. As with the C128
    /// witness, caller-owned projections must already be resident.
    pub fn capture_swa_b32_attention<'a>(
        &'a mut self,
        runtime: &'a ProPackedAttentionRank,
        pages: &PagedKv,
        stream: &'a SideStream,
    ) -> Result<ProPackedResidentDecodeGraph<'a>> {
        self.capture_resident_decode(runtime, pages, 32, stream, Compression::None)
    }

    fn capture_resident_decode<'a>(
        &'a mut self,
        runtime: &'a ProPackedAttentionRank,
        pages: &PagedKv,
        batch: usize,
        stream: &'a SideStream,
        compression: Compression,
    ) -> Result<ProPackedResidentDecodeGraph<'a>> {
        self.owner.check()?;
        runtime.owner.check()?;
        let config = pages.config();
        let extra = self.extra.as_ref();
        let expected_extra = match compression {
            Compression::C128 => Some(pages.layout(CachePool::C128)),
            Compression::None => None,
            _ => return Err("Resident graph supports SWA-only or C128".into()),
        };
        if self.poisoned
            || self.compression != compression
            || self.owner.device != runtime.owner.device
            || config.owner != runtime.rank.rank()
            || config.max_context != runtime.max_context
            || self.swa.layout != pages.layout(CachePool::Swa)
            || extra.map(|pool| pool.layout) != expected_extra
            || !(1..=config.slots).contains(&batch)
        {
            return Err("Resident C128 graph cache owner or geometry differs".into());
        }
        let layout = decode_layout(pages, batch, compression, runtime.max_context);
        let shape = ProDecodeMetaShape {
            rows: layout.batch,
            max_context: runtime.max_context as u32,
            swa_pages: layout.swa.pages,
            c128_pages: layout.extra.pages,
        };
        let mut workspace = Workspace::allocate(&self.owner, shape)?;
        let flash_buffers = BorrowedDecode {
            q_bf16: &workspace.query,
            swa_u8: &self.swa.bytes,
            swa_indices_i32: &workspace.swa_indices,
            swa_lengths_i32: &workspace.swa_lengths,
            attn_sink_f32: &workspace.sink,
            extra: extra.map(|pool| ExtraKv {
                cache: &pool.bytes,
                indices: &workspace.c128_indices,
                lengths: &workspace.c128_lengths,
            }),
            output_bf16: &mut workspace.output,
            output_lse_f32: None,
        }
        .raw();
        let swa = SwaWrite {
            projection: Buffer::read(&workspace.projection),
            norm_weight: Buffer::read(&self.norm_bf16),
            rotary: Buffer::read(if compression == Compression::C128 {
                &runtime.compressed_rope
            } else {
                &runtime.main_rope
            }),
            positions: Buffer::read(&workspace.positions),
            slots: Buffer::read(&workspace.swa_write_slots),
            pages: Buffer::write(&mut self.swa.bytes),
            rows: batch as i64,
            projection_row_stride: HEAD_DIM as i64,
            rotary_rows: runtime.max_context as i64,
            page_count: i64::from(layout.swa.pages),
        };
        let device = self.owner.device;
        let epsilon = self.epsilon;
        let writer = &runtime.writers.swa;
        let graph = unsafe {
            runtime.flash.capture_graph_with_prelude(
                &layout,
                flash_buffers,
                device,
                stream.raw(),
                |stream| {
                    launch_on_stream(
                        ProDecodeMetaInputs {
                            swa_rows: &workspace.swa_rows,
                            c128_page_table: &workspace.c128_table,
                        },
                        ProDecodeMetaOutputs {
                            positions: &mut workspace.positions,
                            swa_write_slots: &mut workspace.swa_write_slots,
                            swa_indices: &mut workspace.swa_indices,
                            swa_lengths: &mut workspace.swa_lengths,
                            c128_write_slots: &mut workspace.c128_write_slots,
                            c128_indices: &mut workspace.c128_indices,
                            c128_lengths: &mut workspace.c128_lengths,
                            status: &mut workspace.status,
                        },
                        shape,
                        stream,
                    )?;
                    writer_status(
                        (writer.launch)(writer.handle.as_ptr(), &swa, device, stream, epsilon),
                        runtime.writers.last_error,
                    )
                },
            )?
        };
        Ok(ProPackedResidentDecodeGraph {
            graph,
            workspace,
            layer: self,
            runtime,
            stream,
            layout,
        })
    }
}

impl ProPackedResidentDecodeGraph<'_> {
    /// Read both C128 cache arenas after execute has drained the graph.
    pub fn read_cache_witness(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        self.layer.read_c128_cache_witness()
    }

    /// Enqueue the optional compact C128 rollover write and replay the resident
    /// attention graph. The producer inputs can be reused once this returns.
    /// The page book must remain uncommitted if any layer or rank reports failure.
    pub fn execute<'a>(
        &'a mut self,
        pages: &PagedKv,
        plan: &RankLocalStepPlan,
        input: ProPackedLayerInputs<'_>,
    ) -> Result<&'a DeviceBuf> {
        let layer = &mut *self.layer;
        layer.owner.check()?;
        let config = pages.config();
        let step = plan.id;
        if layer.poisoned
            || config.max_context != self.runtime.max_context
            || pages.layout(CachePool::Swa) != self.layout.swa
            || (layer.compression == Compression::C128
                && pages.layout(CachePool::C128) != self.layout.extra)
            || layer
                .last_step
                .is_some_and(|last| (step.epoch, step.ordinal) <= (last.epoch, last.ordinal))
        {
            return Err("Resident decode graph cache owner, geometry, or step differs".into());
        }
        let rows = self.layout.batch as usize;
        let staged = gather_decode_inputs(
            pages,
            plan,
            self.runtime.rank.rank(),
            rows,
            config.max_context.div_ceil(FULL_PAGE_TOKENS),
            layer.compression,
        )?;
        let w = &mut self.workspace;
        device_span(&layer.owner, input.query_bf16, w.query.bytes())?;
        device_span(
            &layer.owner,
            input.swa_projection_bf16,
            w.projection.bytes(),
        )?;
        device_span(&layer.owner, input.attention_sink_f32, w.sink.bytes())?;
        let extra_rows = staged.extra_write_slots.len();
        match (extra_rows, input.compressed_bf16) {
            (0, None) => (),
            (0, Some(_)) | (_, None) => {
                return Err("Resident C128 rollover values do not match completed windows".into());
            }
            (_, Some(values)) => device_span(&layer.owner, values, extra_rows * HEAD_DIM * 2)?,
        }

        self.stream.require_outside_capture()?;
        // Q/KV/sink and compact rollover values are prepared on PTDS. Join
        // that producer without draining it, then keep staging and replay on
        // the same graph stream. The pinned bytes live through the drain.
        let ready = w
            .input_ready
            .as_ref()
            .ok_or("Resident decode input event is missing")?;
        ready.record()?;
        ready.wait_on(self.stream)?;
        layer.poisoned = true;
        let replay = (|| -> Result<()> {
            w.host_swa_rows.write(0, ig_kernels::as_bytes(&staged.swa_rows))?;
            w.host_c128_table.write(0, ig_kernels::as_bytes(&staged.c128_table))?;
            // The event orders the PTDS producer. The drain below protects all
            // borrowed inputs and staging buffers even if an enqueue fails.
            unsafe {
                self.stream.stage_from_pinned(&mut w.swa_rows, &w.host_swa_rows)?;
                self.stream.stage_from_pinned(&mut w.c128_table, &w.host_c128_table)?;
                for (dst, src) in [
                    (&mut w.query, input.query_bf16),
                    (&mut w.projection, input.swa_projection_bf16),
                    (&mut w.sink, input.attention_sink_f32),
                ] {
                    self.stream.stage_from_device(dst, src)?;
                }
            }
            if let Some(values) = input.compressed_bf16 {
                w.host_extra_slots.write(0, ig_kernels::as_bytes(&staged.extra_write_slots))?;
                // This separate pinned buffer remains live through the same drain.
                unsafe {
                    self.stream.stage_from_pinned(&mut w.compact_extra_slots, &w.host_extra_slots)?;
                }
                let pool = layer
                    .extra
                    .as_mut()
                    .ok_or("Resident C128 layer has no extra pool")?;
                let writer = self
                    .runtime
                    .writers
                    .c128
                    .as_ref()
                    .ok_or("Resident C128 writer is absent")?;
                let write = ExtraWrite {
                    values: Buffer::read(values),
                    slots: Buffer::read(&w.compact_extra_slots),
                    pages: Buffer::write(&mut pool.bytes),
                    rows: extra_rows as i64,
                    page_count: i64::from(self.layout.extra.pages),
                };
                let status = unsafe {
                    (writer.launch)(writer.handle.as_ptr(), &write, layer.owner.device, self.stream.raw())
                };
                writer_status(status, self.runtime.writers.last_error)?;
            }
            unsafe { self.graph.replay() }
        })();
        // Preserve the original diagnostic's synchronous return contract. In
        // particular drain even after a partial enqueue failure.
        if let Err(error) = self.stream.synchronize() {
            eprintln!("Resident decode graph stream did not drain: {error}");
            std::process::abort();
        }
        replay?;
        let status = w.status.read_i32(rows)?;
        if status.iter().any(|&code| code != 0) {
            return Err(format!("Resident decode graph metadata rejected rows: {status:?}").into());
        }
        layer.last_step = Some(step);
        layer.poisoned = false;
        Ok(&w.output)
    }
}

#[cfg(test)]
mod dummy_capture_tests {
    use super::*;

    #[test]
    fn b32_startup_metadata_uses_only_read_only_sentinel_rows() {
        let inputs = padded_step_inputs(32, 37, Some(128), 0).unwrap();
        assert!(inputs.swa_rows.chunks_exact(4).all(|row| row == [-1, 128, -1, -1]));
        assert_eq!(inputs.c128_table, vec![-1; 32 * 37]);
        assert!(inputs.extra_write_slots.is_empty());
    }
}
