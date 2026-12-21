//! Width-specific decode inputs. Stage each proposal before launching the model.

use super::*;

pub(super) struct BatchMetadata {
    // The graph is destroyed before this owner. Its Drop waits before freeing any input page.
    graph_inputs: Option<GraphMetadataInputs>,
    pub(super) residual: Buffer,
    pub(super) positions: Vec<i32>,
    pub(super) positions_device: Buffer,
    pub(super) state_ids: Buffer,
    pub(super) context_lengths: Buffer,
    pub(super) swa_slots: Vec<i32>,
    pub(super) swa_slots_device: Buffer,
    pub(super) swa_index: NativeSwaDecodeIndex,
    pub(super) ratios: BTreeMap<usize, RatioMetadata>,
    row_slots: Vec<usize>,
    pages_per_slot: usize,
    shared_table: Option<Buffer>,
    shared_query_index: Option<Buffer>,
    placeholder: bool,
    gate_force_random: Option<Buffer>,
    valid_token_mask: Option<Buffer>,
    /// The context geometry of the index tables (width, pages per row, kernel instances).
    geometry: layer0::Geometry,
}

/// Pages of a slot one index-table row of `geometry` lists: every page of the slot on the
/// long geometry, the short tier's length on the short one (the slot's first pages; the page
/// ids keep the slot's full stride, so both geometries read the same KV pages).
pub(super) fn row_pages(geometry: layer0::Geometry, pages_per_slot: usize) -> usize {
    match geometry {
        layer0::Geometry::Long => pages_per_slot,
        layer0::Geometry::Short => pages_per_slot
            .min(geometry.tier().max_model_len.div_ceil(layer0::KV_ALLOCATION_PAGE)),
    }
}

pub(super) struct RatioMetadata {
    pub(super) paged: NativePagedIndex,
    pub(super) positions: Buffer,
    pub(super) slots: Buffer,
    pub(super) valid_lengths: Buffer,
    pub(super) attention_lengths: Buffer,
}


pub(super) fn original_graph_metadata_enabled() -> Result<bool, String> {
    match std::env::var("DS41F_R10_ORIGINAL_GRAPH_METADATA").ok().as_deref() {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err("DS41F_R10_ORIGINAL_GRAPH_METADATA must be 0 or 1".into()),
    }
}

struct MetadataUpload {
    destination: usize,
    len: usize,
    source: UploadSource,
}

/// What one input page receives at a refill.
enum UploadSource {
    /// These bytes, copied whole.
    Copy(Vec<u8>),
    /// The block table of these row slots (one row per slot, `width` pages: the slot's first
    /// `listed` page ids from `slot * pages_per_slot`, then -1), as `block_table` builds it.
    /// A refill rewrites only the rows whose slot differs from the one the page already holds,
    /// so a step over the same rows writes nothing: a long-geometry row is 8,192 entries, and
    /// a verify step has one row per verified token.
    BlockTable { slots: Vec<usize>, pages_per_slot: usize, listed: usize, width: usize },
}

impl MetadataUpload {
    fn copy(destination: usize, bytes: Vec<u8>) -> Self {
        Self { destination, len: bytes.len(), source: UploadSource::Copy(bytes) }
    }

    /// Checks a block-table upload against its own length before any page is written: the rows
    /// fill `len` exactly and every page id fits an i32.
    fn validate(&self) -> Result<(), String> {
        let UploadSource::BlockTable { slots, pages_per_slot, listed, width } = &self.source else {
            return Ok(());
        };
        let fits = slots.len().checked_mul(*width).and_then(|n| n.checked_mul(size_of::<i32>())) == Some(self.len)
            && listed <= width
            && slots.iter().all(|&slot| {
                *listed == 0 || slot.checked_mul(*pages_per_slot).and_then(|first| first.checked_add(listed - 1))
                    .is_some_and(|last| last <= i32::MAX as usize)
            });
        if fits { Ok(()) } else { Err("Original graph metadata block table does not fit its page".into()) }
    }
}

/// A block-table page's record: the shape it was written with (pages per slot, listed pages,
/// table width) and the slot each row holds (`None` until the row is written).
type HeldTable = ((usize, usize, usize), Vec<Option<usize>>);

/// The original graph metadata's shared block table: stages the table of `rows` into the buffer.
type SharedTableSink<'a> = &'a mut dyn FnMut(&mut Buffer, &[BatchPosition]) -> Result<(), String>;

struct MetadataPage {
    host: std::ptr::NonNull<core::ffi::c_void>,
    destination: usize,
    bytes: usize,
    /// For a block-table page: its [`HeldTable`].
    table: Option<HeldTable>,
}

impl MetadataPage {
    /// Writes the rows of `slots` whose slot this page does not already hold.
    fn write_table(&mut self, slots: &[usize], pages_per_slot: usize, listed: usize, width: usize) {
        let shape = (pages_per_slot, listed, width);
        let held = match &mut self.table {
            Some((written, held)) if *written == shape && held.len() == slots.len() => held,
            table => &mut table.insert((shape, vec![None; slots.len()])).1,
        };
        // SAFETY: the page is this owner's pinned allocation of `bytes` bytes, which
        // `MetadataUpload::validate` checked equal `slots.len() * width` i32 values; host_alloc
        // returns page-aligned memory, and no GPU copy reads it (the refill's barrier check).
        let host = unsafe {
            std::slice::from_raw_parts_mut(self.host.as_ptr().cast::<i32>(), slots.len() * width)
        };
        for ((&slot, held), values) in slots.iter().zip(held.iter_mut()).zip(host.chunks_exact_mut(width)) {
            if *held == Some(slot) {
                continue;
            }
            let first = slot * pages_per_slot;
            for (offset, item) in values[..listed].iter_mut().enumerate() {
                *item = ((first + offset) as i32).to_le();
            }
            values[listed..].fill((-1_i32).to_le());
            *held = Some(slot);
        }
    }
}

impl Drop for MetadataPage {
    fn drop(&mut self) {
        let _ = crate::cudamem::host_free(self.host.as_ptr());
    }
}

/// The reference's CPU input_metadata_source: stable page-locked tensors,
/// copied individually by recursive_copy_ inside the model graph.
struct GraphMetadataInputs {
    pages: Vec<MetadataPage>,
    stream: *mut core::ffi::c_void,
    pending: bool,
    warm_copies: usize,
    capture_copies: usize,
}

impl GraphMetadataInputs {
    fn new(uploads: &[MetadataUpload]) -> Result<Self, String> {
        if !crate::cudamem::device_mode() || crate::cudamem::capture_active()
            || uploads.is_empty()
        {
            return Err("Original graph metadata requires device destinations prepared before capture".into());
        }
        let mut pages = Vec::with_capacity(uploads.len());
        let mut destinations = BTreeSet::new();
        for upload in uploads {
            if upload.destination == 0 || upload.len == 0
                || !destinations.insert(upload.destination)
            {
                return Err("Original graph metadata has empty or aliased destinations".into());
            }
            let host = std::ptr::NonNull::new(crate::cudamem::host_alloc(upload.len)?)
                .ok_or("Original graph metadata requires a pinned source tensor")?;
            pages.push(MetadataPage { host, destination: upload.destination, bytes: upload.len, table: None });
        }
        Ok(Self {
            pages, stream: crate::cudamem::copy_stream(), pending: false,
            warm_copies: 0, capture_copies: 0,
        })
    }

    fn refill(&mut self, uploads: &[MetadataUpload]) -> Result<(), String> {
        if self.pending || self.stream != crate::cudamem::copy_stream()
            || crate::cudamem::capture_active()
            || self.pages.len() != uploads.len()
            || self.pages.iter().zip(uploads).any(|(page, upload)|
                page.destination != upload.destination || page.bytes != upload.len)
        {
            return Err("Original graph metadata changed or its previous step has not reached the output barrier".into());
        }
        // Validate every input before writing any page, so a rejected batch
        // cannot partially overwrite a future replay's source tensors.
        for upload in uploads {
            upload.validate()?;
        }
        for (page, upload) in self.pages.iter_mut().zip(uploads) {
            match &upload.source {
                UploadSource::Copy(bytes) => {
                    // SAFETY: these pinned allocations are exclusive to this metadata
                    // owner, have exact sizes, and have no outstanding GPU readers.
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), page.host.as_ptr().cast(), page.bytes);
                    }
                    page.table = None;
                }
                &UploadSource::BlockTable { ref slots, pages_per_slot, listed, width } => {
                    page.write_table(slots, pages_per_slot, listed, width);
                }
            }
        }
        Ok(())
    }

    fn copy_inputs(&mut self) -> Result<(), String> {
        if self.stream != crate::cudamem::copy_stream()
            || (crate::cudamem::capture_active() && !crate::cudamem::torch_model_capture_active())
        {
            return Err("Original metadata H2D requires its bound model stream".into());
        }
        if !crate::cudamem::capture_active() {
            if self.pending {
                return Err("Original metadata warm copy precedes the output barrier".into());
            }
            self.pending = true;
        }
        for page in &self.pages {
            ds41f_shim::stream::note_op("original input_metadata recursive H2D", self.stream)?;
            crate::cudamem::h2d_async(
                page.destination as *mut _, page.host.as_ptr(), page.bytes, self.stream,
            )?;
        }
        if crate::cudamem::capture_active() {
            self.capture_copies += self.pages.len();
        } else {
            self.warm_copies += self.pages.len();
        }
        Ok(())
    }

    fn binding(&self) -> Vec<(usize, usize, usize)> {
        self.pages.iter().map(|page| (page.host.as_ptr().addr(), page.destination, page.bytes)).collect()
    }
}

impl Drop for GraphMetadataInputs {
    fn drop(&mut self) {
        if self.pending && crate::cudamem::stream_synchronize(self.stream).is_err() {
            // On a failed context, do not release a host page still referenced
            // by an uncertain DMA. The owning rank has already failed.
            std::mem::forget(std::mem::take(&mut self.pages));
        }
    }
}

impl BatchMetadata {
    pub(super) fn new(
        geo: &Geo,
        swa_geo: &SwaGeometry,
        rows: &[BatchPosition],
        pages_per_slot: usize,
        ratios: BTreeSet<usize>,
        swa_index: NativeSwaDecodeIndex,
        geometry: layer0::Geometry,
    ) -> Result<Self, String> {
        let n = rows.len();
        let physical_pages = swa_geo.num_state_slots * pages_per_slot;
        let row_slots: Vec<_> = rows.iter().map(|row| row.slot).collect();
        let listed = row_pages(geometry, pages_per_slot);
        let tables: Vec<_> = row_slots
            .iter()
            .map(|&slot| {
                let first = slot * pages_per_slot;
                (first..first + listed)
                    .map(|page| page as i32)
                    .collect::<Vec<_>>()
            })
            .collect();
        let table_rows: Vec<_> = tables.iter().map(Vec::as_slice).collect();
        let shared = original_graph_metadata_enabled()?;
        let shared_table = shared.then(|| super::super::native_index_block_table(
            &table_rows, physical_pages, geometry.table_width(),
        )).transpose()?;
        let shared_query_index = shared.then(|| Buffer::from_bytes(
            &[n], dtype::I32, i32_bytes(&(0..n as i32).collect::<Vec<_>>()),
        ));
        let ratios = ratios
            .into_iter()
            .map(|ratio| {
                Ok((
                    ratio,
                    match (&shared_table, &shared_query_index) {
                        (Some(table), Some(query)) => RatioMetadata::with_shared_inputs(table, query, ratio, geometry)?,
                        _ => RatioMetadata::new(&table_rows, physical_pages, ratio, geometry)?,
                    },
                ))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            graph_inputs: None,
            residual: Buffer::zeros(&[n, geo.hidden], dtype::BF16),
            positions: vec![0; n],
            positions_device: i32_zeros(n),
            state_ids: i32_zeros(n),
            context_lengths: i32_zeros(n),
            swa_slots: vec![0; n],
            swa_slots_device: i32_zeros(n),
            swa_index,
            ratios,
            row_slots,
            pages_per_slot,
            shared_table,
            shared_query_index,
            placeholder: false,
            gate_force_random: layer0::original_moe_sym_handoff_requested()
                .then(|| Buffer::zeros(&[n, 1], dtype::U8)),
            valid_token_mask: layer0::original_moe_sym_handoff_requested()
                .then(|| Buffer::zeros(&[n, 1], dtype::U8)),
            geometry,
        })
    }

    pub(super) fn geometry(&self) -> layer0::Geometry {
        self.geometry
    }

    pub(super) fn original_gate_inputs(&self) -> Result<(Buffer, Buffer), String> {
        let force = self.gate_force_random.as_ref().ok_or("Missing original gate-force-random input")?;
        let valid = self.valid_token_mask.as_ref().ok_or("Missing original valid-token-mask input")?;
        let n = self.row_slots.len();
        Ok((Buffer::reinterpreted_at(force, 0, &[n, 1], &[1, 1]),
            Buffer::reinterpreted_at(valid, 0, &[n, 1], &[1, 1])))
    }

    pub(super) fn uses_shared_inputs(&self) -> bool {
        self.shared_query_index.is_some()
    }

    pub(super) fn set_placeholder(&mut self, placeholder: bool) -> Result<(), String> {
        if (placeholder && self.row_slots.len() != 1)
            || (self.graph_inputs.is_some() && self.placeholder != placeholder)
        {
            return Err("Original metadata placeholder role changed or has multiple rows".into());
        }
        self.placeholder = placeholder;
        Ok(())
    }

    pub(super) fn prepare_graph_inputs(
        &mut self, rows: &[BatchPosition], swa_geo: &SwaGeometry,
    ) -> Result<(), String> {
        if !original_graph_metadata_enabled()?
            || super::super::resident_graph::historical_swa_lanes(swa_geo)
        {
            return Err("Original graph input preparation is unavailable for historical metadata".into());
        }
        if self.graph_inputs.as_ref().is_some_and(|inputs| inputs.pending) {
            return Err("Original graph input refill precedes the output barrier".into());
        }
        let uploads = std::cell::RefCell::new(Vec::new());
        let (pages_per_slot, geometry) = (self.pages_per_slot, self.geometry);
        self.stage_with(rows, swa_geo, None, true, &mut |buffer, bytes| {
            if buffer.bytes_len() != bytes.len() || !buffer.is_device() {
                return Err("Original graph metadata destination size or memory class changed".into());
            }
            uploads.borrow_mut().push(MetadataUpload::copy(buffer.address(), bytes.to_vec()));
            Ok(())
        }, Some(&mut |buffer: &mut Buffer, rows: &[BatchPosition]| {
            let width = geometry.table_width();
            if buffer.shape != [rows.len(), width] || buffer.bytes_len() != rows.len() * width * size_of::<i32>()
                || !buffer.is_device()
            {
                return Err("Original graph metadata destination size or memory class changed".into());
            }
            uploads.borrow_mut().push(MetadataUpload {
                destination: buffer.address(),
                len: buffer.bytes_len(),
                source: UploadSource::BlockTable {
                    slots: rows.iter().map(|row| row.slot).collect(),
                    pages_per_slot,
                    listed: row_pages(geometry, pages_per_slot),
                    width,
                },
            });
            Ok(())
        }))?;
        let uploads = uploads.into_inner();
        if self.graph_inputs.is_none() {
            self.graph_inputs = Some(GraphMetadataInputs::new(&uploads)?);
        }
        self.graph_inputs.as_mut().unwrap().refill(&uploads)
    }

    pub(super) fn copy_graph_inputs(&mut self) -> Result<(), String> {
        self.graph_inputs.as_mut().ok_or("Original graph metadata was not prepared")?.copy_inputs()
    }

    pub(super) fn graph_input_binding(&self) -> Option<Vec<(usize, usize, usize)>> {
        self.graph_inputs.as_ref().map(GraphMetadataInputs::binding)
    }

    pub(super) fn graph_inputs_submitted(&mut self) -> Result<(), String> {
        let inputs = self.graph_inputs.as_mut().ok_or("Original graph metadata was not prepared")?;
        if inputs.pending {
            return Err("Original graph metadata was submitted twice without an output barrier".into());
        }
        inputs.pending = true;
        Ok(())
    }

    /// A discarded warm walk's copies do not count toward the one warm/capture.
    pub(super) fn reset_graph_warm(&mut self) {
        if let Some(inputs) = &mut self.graph_inputs {
            inputs.warm_copies = 0;
        }
    }

    pub(super) fn graph_inputs_completed(&mut self) {
        if let Some(inputs) = &mut self.graph_inputs {
            inputs.pending = false;
        }
    }

    pub(super) fn graph_input_receipt(&self) -> Option<Value> {
        self.graph_inputs.as_ref().map(|inputs| json!({
            "bindings": inputs.binding(),
            "warm_h2d_enqueues": inputs.warm_copies,
            "capture_h2d_enqueues": inputs.capture_copies,
            "tensor_count": inputs.pages.len(),
            "bytes_per_forward": inputs.pages.iter().map(|page| page.bytes).sum::<usize>(),
            "pending": inputs.pending,
        }))
    }

    pub(super) fn stage(
        &mut self,
        rows: &[BatchPosition],
        swa_geo: &SwaGeometry,
        residual: Option<&[u8]>,
    ) -> Result<(), String> {
        self.stage_with(rows, swa_geo, residual, false, &mut |buffer, bytes| buffer.upload(bytes), None)
    }

    /// `shared_table`, when given, receives the shared block table's buffer and the rows in place
    /// of the built table's bytes (the graph inputs' incremental table page).
    fn stage_with(
        &mut self,
        rows: &[BatchPosition],
        swa_geo: &SwaGeometry,
        residual: Option<&[u8]>,
        graph_inputs: bool,
        upload: &mut dyn FnMut(&mut Buffer, &[u8]) -> Result<(), String>,
        shared_table: Option<SharedTableSink<'_>>,
    ) -> Result<(), String> {
        if rows.len() != self.row_slots.len()
            || residual.is_some_and(|bytes| bytes.len() != self.residual.bytes_len())
        {
            return Err("Batched decode inputs do not match the metadata width".into());
        }
        let mut offsets = Vec::with_capacity(rows.len());
        let mut state_ids = Vec::with_capacity(rows.len());
        let mut context_lengths = Vec::with_capacity(rows.len());
        let mut reordered = false;
        for (i, row) in rows.iter().enumerate() {
            if row.position >= self.geometry.limit() {
                return Err(
                    "Batched decode metadata references an invalid slot or position".into(),
                );
            }
            let swa_state_slot = super::super::resident_graph::swa_seed_state_slot(swa_geo, row.slot)?;
            self.positions[i] = row.position as i32;
            self.swa_slots[i] = (swa_state_slot * swa_geo.ring + row.position % swa_geo.ring) as i32;
            reordered |= self.row_slots[i] != row.slot;
            offsets.push((swa_state_slot, row.position));
            state_ids.push(row.slot as i32);
            context_lengths.push((row.position + 1) as i32);
        }
        if let Some(bytes) = residual {
            upload(&mut self.residual, bytes)?;
        }
        if let Some(force) = &mut self.gate_force_random {
            upload(force, &vec![0; rows.len()])?;
        }
        if let Some(valid) = &mut self.valid_token_mask {
            upload(valid, &vec![u8::from(!self.placeholder); rows.len()])?;
        }
        upload(&mut self.positions_device, &i32_bytes(&self.positions))?;
        upload(&mut self.state_ids, &i32_bytes(&state_ids))?;
        upload(&mut self.context_lengths, &i32_bytes(&context_lengths))?;
        upload(&mut self.swa_slots_device, &i32_bytes(&self.swa_slots))?;
        if super::super::resident_graph::historical_swa_lanes(swa_geo) {
            let indices: Vec<_> = offsets.iter().flat_map(|&(state, position)| {
                StepGeometry { seqlen_k: position + 1, seqlen_q: 1 }
                    .index_row(state, swa_geo.ring, swa_geo.window, 0)
            }).collect();
            upload(&mut self.swa_index.indices, &i32_bytes(&indices))?;
        } else {
            upload(&mut self.swa_index.offset_lengths, &i32_bytes(&NativeSwaDecodeIndex::offset_rows(&offsets, swa_geo)?))?;
        }
        let shared = self.shared_table.is_some();
        let mut table = None;
        if let (Some(buffer), Some(sink)) = (self.shared_table.as_mut(), shared_table) {
            sink(buffer, rows)?;
        } else {
            table = (reordered || graph_inputs).then(|| block_table(rows, self.pages_per_slot, self.geometry));
            if let (Some(buffer), Some(table)) = (self.shared_table.as_mut(), &table) {
                upload(buffer, &i32_bytes(table))?;
            }
        }
        if graph_inputs || self.placeholder {
            if let Some(query_index) = &mut self.shared_query_index {
                upload(query_index, &i32_bytes(&prepared_query_rows(rows.len(), self.placeholder)?))?;
            }
        }
        for (&ratio, metadata) in &mut self.ratios {
            metadata.stage_with(rows, self.pages_per_slot, ratio,
                if shared { None } else { table.as_deref() },
                graph_inputs && !shared, upload)?;
        }
        for (slot, row) in self.row_slots.iter_mut().zip(rows) {
            *slot = row.slot;
        }
        Ok(())
    }
}

impl RatioMetadata {
    fn with_shared_inputs(table: &Buffer, query: &Buffer, ratio: usize, geometry: layer0::Geometry)
        -> Result<Self, String> {
        let n = query.shape[0];
        let width = geometry.table_width();
        if table.shape != [n, width] || query.shape != [n] {
            return Err("Original shared decode metadata shape changed".into());
        }
        Ok(Self {
            paged: NativePagedIndex::with_views(
                Buffer::reinterpreted_at(table, 0, &table.shape, &[width as i64, 1]),
                Buffer::reinterpreted_at(query, 0, &[n], &[1]),
                (!super::super::original_decode_candidates_requested())
                    .then(|| Buffer::from_bytes(&[n, 2048], dtype::I32, vec![0xff; n * 2048 * 4])),
                8,
                model40::native_index_k_page_rows(ratio)?,
                true,
                geometry,
                ratio,
            ),
            positions: i32_zeros(n),
            slots: i32_zeros(n),
            valid_lengths: i32_zeros(n),
            attention_lengths: i32_zeros(n),
        })
    }

    fn new(tables: &[&[i32]], physical_pages: usize, ratio: usize, geometry: layer0::Geometry)
        -> Result<Self, String> {
        let n = tables.len();
        Ok(Self {
            paged: NativePagedIndex::new(tables, physical_pages, ratio, 8,
                (!super::super::original_decode_candidates_requested()).then_some(2048), true, geometry)?,
            positions: i32_zeros(n),
            slots: i32_zeros(n),
            valid_lengths: i32_zeros(n),
            attention_lengths: i32_zeros(n),
        })
    }

    fn stage_with(
        &mut self,
        rows: &[BatchPosition],
        pages_per_slot: usize,
        ratio: usize,
        block_table: Option<&[i32]>,
        graph_inputs: bool,
        upload: &mut dyn FnMut(&mut Buffer, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        let page_rows = layer0::KV_ALLOCATION_PAGE / ratio;
        let mut valid = Vec::with_capacity(rows.len());
        let mut lengths = Vec::with_capacity(rows.len());
        let mut lens = Vec::with_capacity(rows.len());
        let mut positions = Vec::with_capacity(rows.len());
        let mut slots = Vec::with_capacity(rows.len());
        for row in rows {
            let step = super::super::resident_graph::RatioDecodeRow::new(row.position, ratio);
            valid.push(step.completed);
            lengths.push(step.completed as i32);
            lens.push(step.completed.min(512) as i32);
            if step.closing {
                let logical = step.row;
                let physical_page = row.slot * pages_per_slot + logical / page_rows;
                positions.push((logical * ratio) as i32);
                slots.push((physical_page * page_rows + logical % page_rows) as i32);
            } else {
                positions.push(0);
                slots.push(-1);
            }
        }
        if let Some(table) = block_table {
            upload(&mut self.paged.block_table, &i32_bytes(table))?;
        }
        if graph_inputs {
            let query_rows = (0..rows.len() as i32).collect::<Vec<_>>();
            upload(&mut self.paged.query_index, &i32_bytes(&query_rows))?;
        }
        if !super::super::original_decode_candidates_requested() {
            if let Some(candidates) = &mut self.paged.candidates {
                let blocks = NativePagedIndex::candidate_rows(&valid, candidates.shape[1], self.paged.candidate_block_size)?;
                upload(candidates, &i32_bytes(&blocks))?;
            }
        }
        upload(&mut self.positions, &i32_bytes(&positions))?;
        upload(&mut self.slots, &i32_bytes(&slots))?;
        upload(&mut self.valid_lengths, &i32_bytes(&lengths))?;
        upload(&mut self.attention_lengths, &i32_bytes(&lens))
    }
}

fn prepared_query_rows(width: usize, placeholder: bool) -> Result<Vec<i32>, String> {
    if !(matches!(width, 1 | 8 | 32 | 192) || super::decode_batch_graph::verify_bucket(width))
        || (placeholder && width != 1)
    {
        return Err("Original query metadata has an unsupported real or placeholder width".into());
    }
    // Fixed prepare_tensor_input_base.cpp::fill_decode_query_indices.
    Ok(if placeholder { vec![PLACEHOLDER_QUERY_INDEX] } else { (0..width as i32).collect() })
}

fn i32_zeros(n: usize) -> Buffer {
    Buffer::zeros(&[n], dtype::I32)
}

fn block_table(rows: &[BatchPosition], pages_per_slot: usize, geometry: layer0::Geometry) -> Vec<i32> {
    let width = geometry.table_width();
    let listed = row_pages(geometry, pages_per_slot);
    let mut table = vec![-1; rows.len() * width];
    for (row, values) in rows.iter().zip(table.chunks_exact_mut(width)) {
        let first = row.slot * pages_per_slot;
        for (offset, item) in values[..listed].iter_mut().enumerate() {
            *item = (first + offset) as i32;
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_metadata_uses_the_reference_placeholder_query_sentinel() {
        for width in [1, 8, 32] {
            assert_eq!(prepared_query_rows(width, false).unwrap(), (0..width as i32).collect::<Vec<_>>());
        }
        assert_eq!(prepared_query_rows(1, true).unwrap(), vec![998_244_353]);
        assert!(prepared_query_rows(8, true).is_err());
        assert!(prepared_query_rows(0, false).is_err());
    }

    #[test]
    fn original_metadata_pages_refill_only_after_completed_copy_and_reject_partial_changes() {
        let _guard = crate::cudamem::fake::enter_device();
        let _stream = ds41f_shim::stream::install(0x7711 as *mut _).unwrap();
        let device_a = Buffer::zeros(&[8], dtype::I32);
        let device_b = Buffer::zeros(&[16], dtype::I32);
        let uploads = vec![
            MetadataUpload::copy(device_a.address(), vec![0x37; 32]),
            MetadataUpload::copy(device_b.address(), vec![0x53; 64]),
        ];
        let before = crate::cudamem::fake::counters();
        let mut inputs = GraphMetadataInputs::new(&uploads).unwrap();
        inputs.refill(&uploads).unwrap();
        let signature = inputs.binding();
        assert_eq!(crate::cudamem::fake::counters().h2d_bytes, before.h2d_bytes);
        inputs.copy_inputs().unwrap();
        assert!(inputs.pending);
        assert_eq!(inputs.warm_copies, 2);
        assert!(inputs.refill(&uploads).is_err());
        let mut output = vec![0; 32];
        crate::cudamem::download_raw(&mut output, device_a.tensor.data).unwrap();
        assert_eq!(output, copied(&uploads[0]));
        inputs.pending = false;
        let changed = vec![
            MetadataUpload::copy(device_a.address(), vec![0x99; 32]),
            MetadataUpload::copy(device_b.address(), vec![0x88; 63]),
        ];
        assert!(inputs.refill(&changed).is_err());
        // A malformed later tensor must leave the first source tensor intact.
        inputs.copy_inputs().unwrap();
        crate::cudamem::download_raw(&mut output, device_a.tensor.data).unwrap();
        assert_eq!(output, copied(&uploads[0]));
        inputs.pending = false;
        let changed = vec![
            MetadataUpload::copy(device_a.address(), vec![0x99; 32]),
            MetadataUpload::copy(device_b.address(), vec![0x88; 64]),
        ];
        inputs.refill(&changed).unwrap();
        assert_eq!(inputs.binding(), signature);
        inputs.copy_inputs().unwrap();
        crate::cudamem::download_raw(&mut output, device_a.tensor.data).unwrap();
        assert_eq!(output, copied(&changed[0]));
        inputs.pending = false;
        drop(inputs);
        drop(device_b);
        drop(device_a);
        crate::cudamem::fake::leave_device_mode();
    }

    fn copied(upload: &MetadataUpload) -> Vec<u8> {
        match &upload.source {
            UploadSource::Copy(bytes) => bytes.clone(),
            UploadSource::BlockTable { .. } => panic!("not a copied upload"),
        }
    }

    fn page_bytes(inputs: &GraphMetadataInputs, index: usize) -> Vec<u8> {
        let page = &inputs.pages[index];
        // SAFETY: a test reads its own pinned page of `bytes` bytes with no copy in flight.
        unsafe { std::slice::from_raw_parts(page.host.as_ptr().cast::<u8>(), page.bytes).to_vec() }
    }

    #[test]
    fn original_metadata_block_table_page_rewrites_changed_rows_to_the_full_table() {
        let _guard = crate::cudamem::fake::enter_device();
        let _stream = ds41f_shim::stream::install(0x7712 as *mut _).unwrap();
        let pages_per_slot = 40;
        for geometry in [layer0::Geometry::Long, layer0::Geometry::Short] {
            let width = geometry.table_width();
            let listed = row_pages(geometry, pages_per_slot);
            let n = 6;
            let small = Buffer::zeros(&[4], dtype::I32);
            let table = Buffer::zeros(&[n, width], dtype::I32);
            let uploads_for = |slots: &[usize], small_bytes: u8| vec![
                MetadataUpload::copy(small.address(), vec![small_bytes; 16]),
                MetadataUpload {
                    destination: table.address(),
                    len: table.bytes_len(),
                    source: UploadSource::BlockTable { slots: slots.to_vec(), pages_per_slot, listed, width },
                },
            ];
            let mut inputs = GraphMetadataInputs::new(&uploads_for(&[0; 6], 0)).unwrap();
            // The same rows, a permutation, padding copies of row 0, new slots, a partial change.
            for (step, slots) in [
                [3, 3, 3, 7, 7, 7], [3, 3, 3, 7, 7, 7], [7, 7, 7, 3, 3, 3], [9, 9, 9, 9, 9, 9],
                [1, 2, 3, 4, 5, 6], [1, 2, 8, 4, 5, 0],
            ].iter().enumerate() {
                inputs.refill(&uploads_for(slots, step as u8)).unwrap();
                let rows: Vec<_> = slots.iter().map(|&slot| BatchPosition { slot, position: 5 }).collect();
                assert_eq!(page_bytes(&inputs, 1), i32_bytes(&block_table(&rows, pages_per_slot, geometry)),
                    "{geometry:?} step {step}");
                assert_eq!(page_bytes(&inputs, 0), vec![step as u8; 16]);
            }
            // A table that does not fit its page is refused before any page changes.
            let before = page_bytes(&inputs, 0);
            let mut bad = uploads_for(&[1; 6], 0x77);
            if let UploadSource::BlockTable { listed, .. } = &mut bad[1].source {
                *listed = width + 1;
            }
            assert!(inputs.refill(&bad).is_err());
            assert_eq!(page_bytes(&inputs, 0), before);
            let mut huge = uploads_for(&[1; 6], 0x77);
            if let UploadSource::BlockTable { slots, .. } = &mut huge[1].source {
                slots[2] = i32::MAX as usize;
            }
            assert!(inputs.refill(&huge).is_err());
            assert_eq!(page_bytes(&inputs, 0), before);
            drop(inputs);
        }
        crate::cudamem::fake::leave_device_mode();
    }

    #[test]
    fn original_metadata_ratios_share_block_table_and_query_storage_at_all_decode_widths() {
        for width in [1, 8, 32] {
            let mut table = Buffer::zeros(&[width, model40::native_index_table_width()], dtype::I32);
            let query = Buffer::zeros(&[width], dtype::I32);
            let a = RatioMetadata::with_shared_inputs(&table, &query, 1, layer0::Geometry::Long).unwrap();
            let b = RatioMetadata::with_shared_inputs(&table, &query, 2, layer0::Geometry::Long).unwrap();
            assert_eq!(a.paged.block_table.address(), table.address());
            assert_eq!(b.paged.block_table.address(), table.address());
            assert_eq!(a.paged.query_index.address(), query.address());
            assert_eq!(b.paged.query_index.address(), query.address());
            assert_eq!((a.paged.page_rows, b.paged.page_rows), (128, 64));
            let bytes = vec![0x5a; table.bytes_len()];
            table.upload(&bytes).unwrap();
            assert_eq!(a.paged.block_table.download().unwrap(), bytes);
            assert_eq!(b.paged.block_table.download().unwrap(), bytes);
        }
    }

    fn read_i32(buffer: &Buffer) -> Vec<i32> {
        buffer
            .download()
            .unwrap()
            .chunks_exact(size_of::<i32>())
            .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
            .collect()
    }

    fn addresses(metadata: &BatchMetadata) -> Vec<usize> {
        let mut addresses = [
            &metadata.residual,
            &metadata.positions_device,
            &metadata.state_ids,
            &metadata.context_lengths,
            &metadata.swa_slots_device,
            &metadata.swa_index.offset_lengths,
            &metadata.swa_index.indices,
        ]
        .into_iter()
        .map(Buffer::address)
        .collect::<Vec<_>>();
        for ratio in metadata.ratios.values() {
            addresses.extend(
                [
                    &ratio.paged.block_table,
                    &ratio.paged.query_index,
                    ratio.paged.candidates.as_ref().unwrap(),
                    &ratio.positions,
                    &ratio.slots,
                    &ratio.valid_lengths,
                    &ratio.attention_lengths,
                ]
                .into_iter()
                .map(Buffer::address),
            );
        }
        addresses
    }

    #[test]
    fn historical_width32_stages_actual_two_ring_swa_slots() {
        use super::super::super::resident_graph::copy_swa_seed_lane;

        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let original = SwaGeometry::derive(&geo, 1, 0, None, false, 0);
        let mut wide = SwaGeometry::derive(&geo, 32, 0, None, false, 0);
        assert!(!super::super::super::resident_graph::historical_swa_lanes(&wide));
        wide.num_state_slots = 64;
        let mut cache = SwaCache::host(wide.clone());
        assert_eq!(cache.kv_tensor().shape, [64, 129, 1, 528]);
        let mut request = SwaCache::host(original.clone());
        let mut bytes = vec![0x43; original.block_stride];
        bytes.extend(vec![0x37; original.block_stride]);
        request.upload(&bytes).unwrap();
        copy_swa_seed_lane(&mut cache, &request, 31, 0).unwrap();
        let lane_bytes = 2 * original.block_stride;
        assert_eq!(cache.bytes.download_at(31 * lane_bytes, lane_bytes).unwrap(), bytes);
        assert_eq!(cache.bytes.download_at(31 * lane_bytes - 1, 1).unwrap(), [0]);
        assert!(copy_swa_seed_lane(&mut cache, &request, 32, 0).is_err());

        let rows: Vec<_> = (0..32).map(|slot| BatchPosition { slot, position: 526 }).collect();
        let mut meta = BatchMetadata::new(
            &geo, &wide, &rows, 5, BTreeSet::new(),
            NativeSwaDecodeIndex {
                offset_lengths: Buffer::zeros(&[32, 2], dtype::I32),
                indices: Buffer::zeros(&[32, wide.window], dtype::I32),
            },
            layer0::Geometry::Long,
        ).unwrap();
        let before = meta.swa_index.indices.address();
        meta.stage(&rows, &wide, None).unwrap();
        assert_eq!(meta.swa_index.indices.address(), before);
        let slots = read_i32(&meta.swa_slots_device);
        let expected: Vec<_> = (0..32).map(|lane| (lane * 2 * wide.ring + 526 % wide.ring) as i32).collect();
        assert_eq!(slots, expected);
        for (lane, index) in read_i32(&meta.swa_index.indices).chunks_exact(wide.window).enumerate() {
            let start = (lane * 2 * wide.ring) as i32;
            assert!(index.iter().all(|&i| i >= start && i < start + wide.ring as i32));
        }
    }

    #[test]
    fn historical_width_eight_binds_old_swa_spans_and_stages_their_active_rings() {
        use super::super::super::resident_graph::copy_swa_seed_lane;

        let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
        let geo = Geo::from_json(config).unwrap();
        let old_geo = SwaGeometry::derive(&geo, 1, 0, None, false, 0);
        let mut wide_geo = SwaGeometry::derive(&geo, 8, 0, None, false, 0);
        wide_geo.num_state_slots = 16;
        let stride = old_geo.block_stride;
        assert_eq!(stride, 68_640);
        let mut layers: Vec<_> = (0..40).map(|_| SwaCache::host(wide_geo.clone())).collect();
        for lane in (0..8).rev() {
            for (layer, target) in layers.iter_mut().enumerate() {
                let mut source = SwaCache::host(old_geo.clone());
                let mut bytes = vec![lane as u8 + 1; stride * 2];
                bytes[old_geo.ring_bytes()..stride].fill(layer as u8 + 17);
                // Distinct spare-ring bytes prove that the transfer preserves
                // the whole allocation, independently of the current use.
                bytes[stride..].fill(layer as u8 + 129);
                source.upload(&bytes).unwrap();
                let address = target.bytes.address();
                copy_swa_seed_lane(target, &source, lane, 0).unwrap();
                let offset = lane * bytes.len();
                assert_eq!(target.bytes.download_at(offset, bytes.len()).unwrap(), bytes);
                assert_eq!(target.bytes.address(), address);
                let descriptor = target.kv_tensor();
                assert_eq!(descriptor.shape, [16, 129, 1, 528]);
                assert_eq!(descriptor.stride, [68_640, 528, 528, 1]);
                if lane != 0 {
                    assert_eq!(target.bytes.download_at(offset - 1, 1).unwrap(), [0]);
                }
                if lane < 7 {
                    assert_eq!(target.bytes.download_at(offset + bytes.len(), 1).unwrap(),
                        [lane as u8 + 2]);
                }
            }
        }
        let source = SwaCache::host(old_geo);
        assert!(copy_swa_seed_lane(&mut layers[0], &source, 8, 0).is_err());
        assert!(copy_swa_seed_lane(&mut layers[0], &source, 0, 1).is_err());

        let rows: Vec<_> = (0..8).rev().map(|slot| BatchPosition { slot, position: 16 + slot }).collect();
        let mut metadata = BatchMetadata::new(
            &geo, &wide_geo, &rows, 1, BTreeSet::from([1, 2]),
            NativeSwaDecodeIndex {
                offset_lengths: Buffer::zeros(&[8, 2], dtype::I32),
                indices: Buffer::zeros(&[8, wide_geo.window], dtype::I32),
            },
            layer0::Geometry::Long,
        ).unwrap();
        let pointers = addresses(&metadata);
        metadata.stage(&rows, &wide_geo, None).unwrap();
        let reordered: Vec<_> = (0..8).map(|slot| BatchPosition {
            slot,
            position: [128, 129, 130, 127, 16, 17, 30, 31][slot],
        }).collect();
        metadata.stage(&reordered, &wide_geo, None).unwrap();
        assert_eq!(addresses(&metadata), pointers);
        let slots = read_i32(&metadata.swa_slots_device);
        let indices = read_i32(&metadata.swa_index.indices);
        assert_eq!(read_i32(&metadata.state_ids), [0, 1, 2, 3, 4, 5, 6, 7]);
        for (row, selected) in reordered.iter().zip(indices.chunks_exact(wide_geo.window)) {
            let block = row.slot * 2 * wide_geo.ring;
            let len = (row.position + 1).min(wide_geo.window);
            let first = (row.position + 1 - len) % wide_geo.ring;
            assert_eq!(slots[row.slot], (block + row.position % wide_geo.ring) as i32);
            assert!(selected[..len].iter().enumerate().all(|(i, &slot)| {
                slot == (block + (first + i) % wide_geo.ring) as i32
            }));
            assert!(selected[len..].iter().all(|&slot| slot == -1));
            let tensor_offset = (slots[row.slot] as usize / wide_geo.ring) * stride
                + row.position % wide_geo.ring * wide_geo.token_bytes;
            assert_eq!(layers[0].bytes.download_at(tensor_offset, 1).unwrap(), [row.slot as u8 + 1]);
        }
        for ratio in metadata.ratios.values() {
            let table = read_i32(&ratio.paged.block_table);
            let width = model40::native_index_table_width();
            for (slot, row) in table.chunks_exact(width).enumerate() {
                assert_eq!(row[0], slot as i32);
            }
        }
    }

    #[test]
    fn restage_reorders_pages_and_updates_windows_in_the_same_storage() {
        let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
        let geo = Geo::from_json(config).unwrap();
        let swa = SwaGeometry::derive(&geo, 2, 0, None, false, 0);
        let first = [
            BatchPosition {
                slot: 0,
                position: 128,
            },
            BatchPosition {
                slot: 1,
                position: 127,
            },
        ];
        let make_metadata = || {
            BatchMetadata::new(
                &geo,
                &swa,
                &first,
                2,
                BTreeSet::from([1, 2]),
                NativeSwaDecodeIndex {
                    offset_lengths: Buffer::zeros(&[2, 2], dtype::I32),
                    indices: Buffer::zeros(&[2, swa.window], dtype::I32),
                },
                layer0::Geometry::Long,
            )
            .unwrap()
        };
        let mut metadata = make_metadata();
        let peer = make_metadata();
        let pointers = addresses(&metadata);
        let unique: BTreeSet<_> = pointers.iter().copied().collect();
        assert_eq!(pointers.len(), unique.len());
        assert!(
            addresses(&peer)
                .iter()
                .all(|pointer| !unique.contains(pointer))
        );
        let mut residual = vec![0x11; metadata.residual.bytes_len()];
        metadata.stage(&first, &swa, Some(&residual)).unwrap();
        assert_eq!(read_i32(&metadata.ratios[&2].slots), [-1, 191]);
        assert_eq!(read_i32(&metadata.ratios[&2].positions), [0, 126]);

        let next = [
            BatchPosition {
                slot: 1,
                position: 128,
            },
            BatchPosition {
                slot: 0,
                position: 129,
            },
        ];
        residual.fill(0x22);
        metadata.stage(&next, &swa, Some(&residual)).unwrap();
        assert_eq!(addresses(&metadata), pointers);
        assert_eq!(metadata.residual.download().unwrap(), residual);
        assert_eq!(read_i32(&metadata.positions_device), [128, 129]);
        assert_eq!(read_i32(&metadata.state_ids), [1, 0]);
        assert_eq!(read_i32(&metadata.context_lengths), [129, 130]);
        assert_eq!(read_i32(&metadata.swa_slots_device), [257, 0]);
        assert_eq!(
            read_i32(&metadata.swa_index.offset_lengths),
            [130, 128, 2, 128]
        );

        for ratio in metadata.ratios.values() {
            let table = read_i32(&ratio.paged.block_table);
            let width = model40::native_index_table_width();
            assert_eq!(&table[..2], &[2, 3]);
            assert_eq!(&table[width..width + 2], &[0, 1]);
            assert_eq!(read_i32(&ratio.paged.query_index), [0, 1]);
        }
        let ratio1 = &metadata.ratios[&1];
        assert_eq!(read_i32(&ratio1.slots), [384, 129]);
        assert_eq!(read_i32(&ratio1.valid_lengths), [129, 130]);
        let ratio2 = &metadata.ratios[&2];
        assert_eq!(read_i32(&ratio2.slots), [-1, 64]);
        assert_eq!(read_i32(&ratio2.positions), [0, 128]);
        assert_eq!(read_i32(&ratio2.attention_lengths), [64, 65]);
        let candidates = read_i32(ratio2.paged.candidates.as_ref().unwrap());
        assert_eq!(&candidates[7..9], &[7, -1]);
        assert_eq!(&candidates[2048 + 8..2048 + 10], &[8, -1]);
    }
}
