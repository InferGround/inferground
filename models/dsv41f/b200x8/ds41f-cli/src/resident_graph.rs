//! Retain one native decode graph and replace only its request state in place.

use super::{i32_bytes, Buffer, DecodeCaches, Scratch, SourceState, SwaCache, SwaGeometry};
use crate::{copystage::CaptureBind, graphprobe::ReplayGraph};
use crate::layer0::{Geo, COMPRESS_DIM_FOR_DECODE, KV_ALLOCATION_PAGE, KV_HEAD_DIM, PACKED_KV_BYTES_PER_TOKEN};
use crate::model40::PrefillCapture;
use ds41f_sys::abi::dtype;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(super) struct RetainedGraph {
    // Destroy the graph before its external scratch and seed owners.
    pub graph: ReplayGraph,
    pub scratch: Scratch,
    pub caches: DecodeCaches,
    pub steps_ok: Vec<String>,
    pub binds: Vec<CaptureBind>,
    pub binding_pages: usize,
    pub signature: Signature,
    pub requests: usize,
}

#[derive(PartialEq, Eq)]
enum Slots {
    Growths(u64),
    Workspace(Vec<(usize, usize)>),
}

#[derive(PartialEq, Eq)]
pub(super) struct Signature {
    stream: usize,
    decode_roles: String,
    kv_norm_metadata: String,
    slots: Slots,
    pages: String,
}

impl Signature {
    pub(super) fn read(
        binds: &[CaptureBind],
        weights: &super::Weights,
        historical_two_owner: bool,
    ) -> Result<Self, String> {
        let stream = ds41f_shim::stream::current() as usize;
        if stream == 0 || binds.is_empty() {
            return Err("Resident graph has no installed stream or capture pages".into());
        }
        let slots = if historical_two_owner {
            if crate::allocpool::graph_workspace() != 0 {
                return Err("Historical real graph must use its own legacy workspace".into());
            }
            Slots::Workspace(crate::allocpool::graph_slot_identity())
        } else {
            Slots::Growths(crate::allocpool::slot_stats().grew)
        };
        Ok(Self {
            stream,
            decode_roles: crate::decbuf::graph_role_identity(),
            slots,
            pages: crate::copystage::capture_page_identity(binds)?,
            kv_norm_metadata: weights.kv_norm_graph_metadata_identity()?,
        })
    }

    pub(super) fn check(&self, binds: &[CaptureBind], weights: &super::Weights) -> Result<(), String> {
        let now = Self::read(binds, weights, matches!(self.slots, Slots::Workspace(_)))?;
        if &now != self {
            return Err(format!(
                "Resident graph dependency moved: stream={} decode role addresses stable={} allocation slots stable={} pin pages stable={} KV metadata stable={}",
                now.stream == self.stream, now.decode_roles == self.decode_roles, now.slots == self.slots,
                now.pages == self.pages, now.kv_norm_metadata == self.kv_norm_metadata
            ));
        }
        Ok(())
    }

    pub(super) fn evidence(&self) -> Value {
        let mut report = json!({
            "same_forward_stream": true,
            "pin_page_sha256": self.pages,
            "decode_role_sha256": self.decode_roles,
            "kv_norm_metadata_sha256": self.kv_norm_metadata,
            "isolated_prefill_roles": true,
        });
        match &self.slots {
            Slots::Growths(growths) => report["allocation_slot_growths"] = json!(growths),
            Slots::Workspace(slots) => report["legacy_workspace_slots"] = json!(slots.len()),
        }
        report
    }
}

impl RetainedGraph {
    pub(super) fn historical_placeholder_owner(&self, weights: &super::Weights) -> Result<u64, String> {
        if !matches!(self.signature.slots, Slots::Workspace(_))
            || crate::cudamem::copy_stream() as usize != self.signature.stream
            || crate::cudamem::capture_active()
            || crate::copystage::restage_active()
        {
            return Err("Historical placeholder requires the live real graph's installed model stream".into());
        }
        self.signature.check(&self.binds, weights)?;
        self.graph.torch_model_owner_id().ok_or_else(|| {
            "Historical placeholder requires an instantiated real Torch graph".into()
        })
    }
}

/// Map one original request allocation into its lane in a role-local slab.
fn seed_lane_range(
    base: usize, lane_bytes: usize, width: usize, lane: usize,
) -> Option<std::ops::Range<usize>> {
    if base == 0 || lane_bytes == 0 || !matches!(width, 1 | 8 | 32 | 192) || lane >= width {
        return None;
    }
    base.checked_add(lane_bytes.checked_mul(width)?)?;
    let start = base.checked_add(lane_bytes.checked_mul(lane)?)?;
    Some(start..start.checked_add(lane_bytes)?)
}

/// Each historical lane embeds both original SWA state records.
pub(super) fn historical_swa_lanes(geo: &SwaGeometry) -> bool {
    matches!((geo.max_num_seqs, geo.num_state_slots), (8, 16) | (32, 64))
}

/// The first physical ring in a request's allocation. Cache-write slots and
/// SWA read-window offsets must use this same state block.
pub(super) fn swa_seed_state_slot(geo: &SwaGeometry, lane: usize) -> Result<usize, String> {
    if !historical_swa_lanes(geo) {
        return (lane < geo.num_state_slots).then_some(lane)
            .ok_or_else(|| "SWA seed slot is outside the cache".into());
    }
    if lane >= geo.max_num_seqs || geo.window != 128 || geo.ring != 129
        || geo.token_bytes != 528 || geo.block_stride != 68_640
    {
        return Err("Historical SWA seed requires a valid lane and the two-ring layout".into());
    }
    Ok(lane * 2)
}

/// Install the compact live ring or the entire historical request allocation.
/// The historical branch compares every byte, including the spare ring and
/// block padding, against the original post-publication seed.
pub(super) fn copy_swa_seed_lane(
    target: &mut SwaCache, source: &SwaCache, lane: usize, source_slot: usize,
) -> Result<(), String> {
    let dst_slot = swa_seed_state_slot(&target.geo, lane)?;
    let stride = target.geo.block_stride;
    if !historical_swa_lanes(&target.geo) {
        return target.bytes.copy_from(&source.bytes, source_slot * stride, dst_slot * stride, stride);
    }

    let offset = historical_swa_lane_offset(target, source, lane, source_slot)?;
    transfer_bytes(&mut target.bytes, &source.bytes, offset, source.bytes.bytes_len()).map(|_| ())
}

fn historical_swa_lane_offset(
    target: &SwaCache, source: &SwaCache, lane: usize, source_slot: usize,
) -> Result<usize, String> {
    swa_seed_state_slot(&target.geo, lane)?;
    let stride = target.geo.block_stride;
    let bytes = stride * 2;
    if !historical_swa_lanes(&target.geo) || source_slot != 0 || source.geo.max_num_seqs != 1 || source.geo.num_state_slots != 2
        || source.geo.block_stride != stride || source.geo.ring != target.geo.ring
        || source.geo.token_bytes != target.geo.token_bytes || source.geo.window != target.geo.window
        || source.bytes.bytes_len() != bytes
        || target.bytes.bytes_len() != target.geo.record_bytes()
    {
        return Err("Historical SWA source does not match a two-ring allocation".into());
    }
    seed_lane_offset(&target.bytes, &source.bytes, target.geo.max_num_seqs, lane)
}

fn seed_lane_offset(
    target: &Buffer, source: &Buffer, width: usize, lane: usize,
) -> Result<usize, String> {
    let bytes = source.bytes_len();
    let dst = seed_lane_range(target.address(), bytes, width, lane)
        .ok_or("Historical seed destination range overflows")?;
    let src = seed_lane_range(source.address(), bytes, 1, 0)
        .ok_or("Historical seed source range overflows")?;
    let target_range = seed_lane_range(target.address(), target.bytes_len(), 1, 0)
        .ok_or("Historical seed target range overflows")?;
    if source.is_device() != target.is_device()
        || bytes.checked_mul(width) != Some(target.bytes_len())
        || !(target_range.end <= src.start || src.end <= target_range.start)
    {
        return Err("Historical seed must use distinct, equally sized lanes in the same memory mode".into());
    }
    Ok(dst.start - target.address())
}

fn validate_buffer(target: &Buffer, source: &Buffer) -> Result<(), String> {
    let (t, s) = (&target.tensor, &source.tensor);
    let (a, b, n) = (target.address(), source.address(), target.bytes_len());
    let separate = seed_lane_range(a, n, 1, 0).zip(seed_lane_range(b, source.bytes_len(), 1, 0))
        .is_some_and(|(dst, src)| dst.end <= src.start || src.end <= dst.start);
    if !target.is_device() || !source.is_device() || source.bytes_len() != n || !separate
        || t.dtype != s.dtype || t.ndim != s.ndim || t.shape != s.shape || t.stride != s.stride
    {
        return Err(format!("Resident graph seed has aliased or incompatible spans: dst {a:#x}/{n}, src {b:#x}/{}", source.bytes_len()));
    }
    Ok(())
}

fn transfer(target: &mut Buffer, source: &Buffer) -> Result<usize, String> {
    let address=target.address();
    let bytes=target.bytes_len();
    target.copy_from(source,0,0,bytes)?;
    if target.address()!=address || target.read()?!=source.read()? {
        return Err("Resident graph reset failed byte comparison or changed a destination".into());
    }
    Ok(bytes)
}

fn transfer_bytes(
    target: &mut Buffer, source: &Buffer, offset: usize, bytes: usize,
) -> Result<usize, String> {
    let address = target.address();
    target.copy_from(source, 0, offset, bytes)?;
    if target.address() != address || target.download_at(offset, bytes)? != source.read()? {
        return Err("Resident graph reset failed byte comparison or changed a destination".into());
    }
    Ok(bytes)
}

fn transfer_device(pairs: &mut [(&mut Buffer, &Buffer)]) -> Result<usize, String> {
    use ds41f_shim::{device_bytes_equal, DeviceByteSpan};

    let stream = crate::cudamem::copy_stream();
    if stream.is_null() {
        return Err("Resident graph device comparison requires the installed copy stream".into());
    }
    let mut spans = Vec::with_capacity(pairs.len());
    let mut total = 0;
    let result = (|| {
        for (target, source) in pairs {
            let address = target.address();
            let bytes = target.bytes_len();
            let length = i64::try_from(bytes).map_err(|e| e.to_string())?;
            target.copy_from(source, 0, 0, bytes)?;
            if target.address() != address {
                return Err("Resident graph reset changed a destination".into());
            }
            spans.push(DeviceByteSpan {
                source: source.address() as *const _,
                target: address as *const _,
                bytes: length,
            });
            total += bytes;
        }
        // The validated allocations remain borrowed. The copies and all reads
        // are on the same stream, and the final flag read waits for both.
        if !unsafe { device_bytes_equal(&spans, stream) }? {
            return Err("Resident graph reset failed device byte comparison".into());
        }
        Ok(total)
    })();
    if let Err(error) = result {
        // An earlier copy or comparison may still be in flight.
        return match crate::cudamem::stream_synchronize(stream) {
            Ok(()) => Err(error),
            Err(drain) => Err(format!("{error}; could not drain copy stream: {drain}")),
        };
    }
    result
}

fn layout(s: &SourceState) -> [usize;7] {
    [s.ratio,s.page.ratio,s.page.page,s.page.num_blocks,s.page.block_stride,s.compress.ratio,s.compress.mask_row]
}

/// The original source allocations, in physical reset order.
fn source_seed_buffers(source: &SourceState) -> [(&'static str, &Buffer); 5] {
    [
        ("page", &source.page.bytes),
        ("pre_rope", &source.pre_rope_device),
        ("ring", &source.compress.cache),
        ("out_row", &source.compress.out_row_offset),
        ("store_slot", &source.compress.store_slot),
    ]
}

/// The base seed spans used by both address validation and the physical reset.
/// Native index mirrors have separate layout rules below.
fn source_seed_pairs<'a>(
    target: &'a mut SourceState, source: &'a SourceState,
) -> ([(&'static str, &'a mut Buffer, &'a Buffer); 5], Option<&'a mut super::NativeDecodeIndexK>) {
    ([
        ("page", &mut target.page.bytes, &source.page.bytes),
        ("pre_rope", &mut target.pre_rope_device, &source.pre_rope_device),
        ("ring", &mut target.compress.cache, &source.compress.cache),
        ("out_row", &mut target.compress.out_row_offset, &source.compress.out_row_offset),
        ("store_slot", &mut target.compress.store_slot, &source.compress.store_slot),
    ], target.native_index_k.as_mut())
}

const HISTORICAL_N512_SOURCES: [usize; 4] = [2, 8, 14, 20];
const HISTORICAL_LOOKAHEAD: usize = 16;
const HISTORICAL_N512_SEED_BYTES: usize = 16_552_480;

const HISTORICAL_SOURCE_DTYPES: [i32; 5] = [dtype::U8, dtype::BF16, dtype::F32, dtype::I32, dtype::I32];

struct HistoricalSourceLayout {
    ratio: usize,
    context: usize,
    prompt_rows: usize,
    page_rows: usize,
    lane_blocks: usize,
    block_bytes: usize,
    ring_rows: usize,
}

impl HistoricalSourceLayout {
    fn new(prompt: usize, ratio: usize) -> Self {
        let page_rows = KV_ALLOCATION_PAGE / ratio;
        let prompt_rows = prompt / ratio;
        Self {
            ratio,
            context: prompt + HISTORICAL_LOOKAHEAD,
            prompt_rows,
            page_rows,
            lane_blocks: (prompt_rows + HISTORICAL_LOOKAHEAD).div_ceil(page_rows),
            block_bytes: page_rows * PACKED_KV_BYTES_PER_TOKEN,
            ring_rows: prompt + 1 + ratio,
        }
    }

    fn pitch(&self) -> usize {
        self.lane_blocks * self.page_rows
    }

    fn seed_layout(&self) -> [usize; 7] {
        [self.ratio, self.ratio, self.page_rows, self.lane_blocks,
            self.block_bytes, self.ratio, self.context]
    }

    fn seed_shapes(&self) -> [Vec<usize>; 5] {
        [
            vec![self.lane_blocks * self.block_bytes],
            vec![self.context + 1, KV_HEAD_DIM],
            vec![KV_HEAD_DIM / COMPRESS_DIM_FOR_DECODE, self.ring_rows, 2, COMPRESS_DIM_FOR_DECODE],
            vec![1],
            vec![1],
        ]
    }

    fn retained_shapes(&self, lanes: usize) -> [Vec<usize>; 5] {
        let [mut page, mut pre_rope, mut ring, _, _] = self.seed_shapes();
        page[0] *= lanes;
        pre_rope.insert(0, lanes);
        ring[0] *= lanes;
        [page, pre_rope, ring, vec![lanes], vec![lanes]]
    }
}

/// Check a finished request's own capture, including when two prompts used
/// one forward. Compression coordinates are relative to the request.
pub(super) fn verify_historical_n512_capture(geo: &Geo, capture: &PrefillCapture) -> Result<(), String> {
    const N: usize = 512;
    if (geo.layers, geo.hidden, geo.head_dim, geo.vocab) != (40, 5120, KV_HEAD_DIM, 129_280)
        || capture.n != N || capture.position != N - 1 || capture.last_logits_only
        || capture.logits.as_ref().map(Vec::len) != Some(N * geo.vocab * size_of::<f32>())
        || capture.swa_seed_first_row.is_some() || capture.device_swa_geometry.is_some()
        || capture.seed_and_fingerprint_only || capture.native_index_capacity.is_some()
    {
        return Err("Historical N512 requires the finished prompt's full FP32 logits and original SWA inputs".into());
    }
    let swa_bytes = N * geo.head_dim * size_of::<f32>();
    if capture.kv_swa.len() != geo.layers
        || (0..geo.layers).any(|layer| capture.kv_swa.get(&layer).map(Vec::len) != Some(swa_bytes))
    {
        return Err("Historical N512 requires the full prefill SWA projection for every layer".into());
    }
    if !capture.sources.keys().copied().eq(HISTORICAL_N512_SOURCES)
        || !capture.attn_normed.keys().copied().eq(HISTORICAL_N512_SOURCES)
    {
        return Err("Historical N512 requires the four original prefill compression sources".into());
    }
    for (&layer, source) in &capture.sources {
        let ratio = if layer == 20 { 1 } else { 2 };
        let rows = N / ratio;
        let bf16_bytes = rows * geo.head_dim * size_of::<u16>();
        if geo.ratio(layer) != ratio || source.ratio != ratio
            || capture.attn_normed[&layer].len() != N * geo.hidden * size_of::<u16>()
            || source.store.len() != rows * PACKED_KV_BYTES_PER_TOKEN
            || source.dense.len() != bf16_bytes || source.pre_rope.len() != bf16_bytes
            || !source.positions.iter().copied().eq((0..N as i32).step_by(ratio))
        {
            return Err(format!("Historical N512 prefill compression source {layer} has inconsistent rows or positions"));
        }
    }
    Ok(())
}

/// Validate the 60 actual source allocations used by the historical reset.
/// The reset still copies and byte-compares them against retained destinations.
pub(super) fn verify_historical_n512_seed(geo: &Geo, seed: &DecodeCaches) -> Result<(), String> {
    const N: usize = 512;
    const CONTEXT: usize = N + HISTORICAL_LOOKAHEAD;

    if (seed.prompt_tokens, seed.position, seed.state_id, seed.cos_rows_capacity)
        != (N, N, 0, CONTEXT)
    {
        return Err(format!(
            "Historical N512 seed needs prompt/position/state/context {N}/{N}/0/{CONTEXT}, got {}/{}/{}/{}",
            seed.prompt_tokens, seed.position, seed.state_id, seed.cos_rows_capacity,
        ));
    }
    let swa = &seed.swa_geo;
    // When extra-state storage is disabled, its configured size does not
    // participate in either the ring or the allocation stride.
    let expected_swa = SwaGeometry::derive(geo, 1, 0, None, false, swa.store_extra_size);
    if swa != &expected_swa || (swa.window, swa.ring, swa.token_bytes, swa.block_stride) != (128, 129, 528, 68_640) {
        return Err(format!("Historical N512 needs the original two-ring SWA allocation, got {swa:?}"));
    }
    if seed.native_index_rope.is_some() || seed.native_swa_index.is_some()
        || seed.extra_len.is_some() || seed.extra_len_from_chain
        || seed.chain_take.is_some() || !seed.chain_take_sources.is_empty()
    {
        return Err("Historical N512 fresh seed cannot own native index or candidate state".into());
    }
    if !seed.swa.keys().copied().eq(0..40) || !seed.sources.keys().copied().eq(HISTORICAL_N512_SOURCES) {
        return Err(format!("Historical N512 seed has {} SWA layers and compression sources {:?}",
            seed.swa.len(), seed.sources.keys().collect::<Vec<_>>()));
    }
    let descriptor = |buffer: &Buffer, shape: &[usize], kind: i32, bytes: usize| {
        buffer.shape == shape && buffer.dtype == kind && buffer.is_contiguous()
            && buffer.bytes_len() == bytes
    };
    let mut total = 0;
    for (&layer, cache) in &seed.swa {
        let bytes = swa.record_bytes();
        if &cache.geo != swa || !descriptor(&cache.bytes, &[bytes], dtype::U8, bytes) {
            return Err(format!("Historical N512 SWA layer {layer} must retain both original rings"));
        }
        total += cache.bytes.bytes_len();
    }
    for (&layer, state) in &seed.sources {
        let ratio = if layer == 20 { 1 } else { 2 };
        let source_layout = HistoricalSourceLayout::new(N, ratio);
        let rows = source_layout.prompt_rows;
        let expected_layout = source_layout.seed_layout();
        if layout(state) != expected_layout {
            return Err(format!("Historical N512 compression source {layer} layout {:?}, expected {expected_layout:?}", layout(state)));
        }
        if state.rows != rows || state.compress.produced != rows || state.native_index_k.is_some()
            || !state.positions.iter().copied().eq((0..N as i32).step_by(ratio))
        {
            return Err(format!("Historical N512 compression source {layer} rows/produced/positions {}/{}/{}, expected {rows} local rows and no native K",
                state.rows, state.compress.produced, state.positions.len()));
        }
        let spans = source_seed_buffers(state).into_iter().zip(source_layout.seed_shapes());
        for (((role, buffer), shape), (kind, item_bytes)) in spans
            .zip(HISTORICAL_SOURCE_DTYPES.into_iter().zip([1, 2, 4, 4, 4]))
        {
            let bytes = shape.iter().product::<usize>() * item_bytes;
            if !descriptor(buffer, &shape, kind, bytes) {
                return Err(format!(
                    "Historical N512 layer {layer} {role} has {:?}/dtype {}/{} bytes, expected contiguous {shape:?}/dtype {kind}/{bytes} bytes",
                    buffer.shape, buffer.dtype, buffer.bytes_len(),
                ));
            }
            total += buffer.bytes_len();
        }
    }
    if total != HISTORICAL_N512_SEED_BYTES {
        return Err(format!("Historical N512 reset covered {total} bytes, expected {HISTORICAL_N512_SEED_BYTES}"));
    }
    Ok(())
}

/// Compare the actual original-format seed before it is bound to a graph.
/// A numerical difference is evidence, while an invalid span is an error.
pub(super) fn compare_historical_n512_seeds(
    geo: &Geo, legacy: &DecodeCaches, packed: &DecodeCaches,
) -> Result<Value, String> {
    verify_historical_n512_seed(geo, legacy)?;
    verify_historical_n512_seed(geo, packed)?;
    let mut spans = 0;
    let mut bytes = 0;
    let mut differences = Vec::new();
    let mut compare = |layer: usize, role: &str, old: &Buffer, new: &Buffer| -> Result<(), String> {
        validate_buffer(old, new)?;
        let old = old.read()?;
        let new = new.read()?;
        spans += 1;
        bytes += old.len();
        if old != new {
            let (different, first) = super::bit_diff(&old, &new);
            differences.push(json!({
                "layer": layer, "role": role, "bytes": old.len(),
                "different_bytes": different, "first_byte_offset": first,
                "legacy_sha256": crate::tapio::sha256_hex(&old),
                "packed_sha256": crate::tapio::sha256_hex(&new),
            }));
        }
        Ok(())
    };
    for (&layer, old) in &legacy.swa {
        compare(layer, "swa", &old.bytes, &packed.swa[&layer].bytes)?;
    }
    for (&layer, old) in &legacy.sources {
        for ((role, a), (_, b)) in source_seed_buffers(old).into_iter()
            .zip(source_seed_buffers(&packed.sources[&layer]))
        {
            compare(layer, role, a, b)?;
        }
    }
    Ok(json!({
        "spans_compared": spans, "bytes_compared": bytes,
        "comparison_d2h_bytes": 2 * bytes, "all_equal": differences.is_empty(), "differences": differences,
    }))
}

pub(super) fn reset(old: &mut DecodeCaches, mut new: DecodeCaches) -> Result<Value, String> {
    if new.position!=new.prompt_tokens || old.prompt_tokens!=new.prompt_tokens || old.boundary!=new.boundary ||
        old.swa_geo!=new.swa_geo || old.state_id!=new.state_id || old.cos_rows_capacity!=new.cos_rows_capacity ||
        old.native_swa_index.is_some()!=new.native_swa_index.is_some() ||
        !old.swa.keys().eq(new.swa.keys()) || !old.sources.keys().eq(new.sources.keys()) || old.swa.len()!=40 ||
        new.extra_len.is_some() || old.chain_take.is_some() || new.chain_take.is_some() ||
        !old.chain_take_sources.is_empty() || !new.chain_take_sources.is_empty() {
        return Err("Resident graph refuses changed geometry or unsupported candidate alias".into());
    }
    for (layer,d) in &old.swa {
        let s=&new.swa[layer];
        if d.geo!=s.geo {return Err(format!("Resident graph SWA geometry changed at layer {layer}"));}
        validate_buffer(&d.bytes,&s.bytes).map_err(|e|format!("Resident graph SWA layer {layer}: {e}"))?;
    }
    match (&old.native_index_rope, &new.native_index_rope) {
        (Some(dst), Some(src)) => validate_buffer(dst, src)?,
        (None, None) => {}
        _ => return Err("Resident graph native index K mode changed".into()),
    }
    for (layer,d) in &old.sources {
        let s=&new.sources[layer];
        if layout(d)!=layout(s) {return Err(format!("Resident graph compression geometry changed at layer {layer}"));}
        match (&d.native_index_k, &s.native_index_k) {
            (Some(dst), Some(src)) => {
                validate_buffer(&dst.pages, &src.pages)?;
                validate_buffer(&dst.metadata, &src.metadata)?;
                match (&dst.dense, &src.dense, &dst.paged, &src.paged) {
                    (Some((dk, ds)), Some((sk, ss)), None, None) => {
                        validate_buffer(dk, sk)?;
                        validate_buffer(ds, ss)?;
                    }
                    (None, None, Some(d), Some(s)) => {
                        if d.convert_slots != s.convert_slots {
                            return Err(format!("Resident graph index slot conversion changed at layer {layer}"));
                        }
                        validate_buffer(&d.block_table, &s.block_table)?;
                        validate_buffer(&d.query_index, &s.query_index)?;
                        match (&d.candidates, &s.candidates) {
                            (Some(dst), Some(src)) => validate_buffer(dst, src)?,
                            (None, None) => {}
                            _ => return Err(format!("Resident graph candidate table changed at layer {layer}")),
                        }
                    }
                    _ => return Err(format!("Resident graph index scoring mode changed at layer {layer}")),
                }
            }
            (None, None) => {}
            _ => return Err(format!("Resident graph native index K source changed at layer {layer}")),
        }
    }
    let device_compare = match std::env::var("DS41F_R10_RESET_DEVICE_COMPARE").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => false,
        Ok("1") => true,
        _ => return Err("DS41F_R10_RESET_DEVICE_COMPARE must be 0 or 1".into()),
    };
    let swa_spans = old.swa.len();
    let mut pairs = Vec::with_capacity(swa_spans + old.sources.len() * 9);
    if let (Some(dst), Some(src)) = (&mut old.native_index_rope, &new.native_index_rope) {
        pairs.push((dst, src));
    }
    for (layer, target) in &mut old.swa {
        pairs.push((&mut target.bytes, &new.swa[layer].bytes));
    }
    for (layer, target) in &mut old.sources {
        let source = &new.sources[layer];
        let (base, native_index) = source_seed_pairs(target, source);
        for (role, dst, src) in base {
            validate_buffer(dst, src).map_err(|error| format!("Resident graph {role} layer {layer}: {error}"))?;
            pairs.push((dst, src));
        }
        if let (Some(dst), Some(src)) = (native_index, &source.native_index_k) {
            pairs.extend([(&mut dst.pages, &src.pages), (&mut dst.metadata, &src.metadata)]);
            if let (Some((dk, ds)), Some((sk, ss))) = (&mut dst.dense, &src.dense) {
                pairs.extend([(dk, sk), (ds, ss)]);
            }
            if let (Some(d), Some(s)) = (&mut dst.paged, &src.paged) {
                pairs.extend([(&mut d.block_table, &s.block_table), (&mut d.query_index, &s.query_index)]);
                if let (Some(dst), Some(src)) = (&mut d.candidates, &s.candidates) {
                    pairs.push((dst, src));
                }
            }
        }
    }
    let source_spans = pairs.len() - swa_spans;
    let total = if device_compare {
        transfer_device(&mut pairs)?
    } else {
        let mut total = 0;
        for (target, source) in pairs {
            total += transfer(target, source)?;
        }
        total
    };
    for (layer,d) in &mut old.sources {
        let s=new.sources.get_mut(layer).ok_or("Missing reviewed compression state")?;
        d.rows=s.rows;
        d.positions=std::mem::take(&mut s.positions);
        d.pre_rope=std::mem::take(&mut s.pre_rope);
        d.ref_store=std::mem::take(&mut s.ref_store);
        d.ref_dense=std::mem::take(&mut s.ref_dense);
        d.ref_pre_rope=std::mem::take(&mut s.ref_pre_rope);
        d.compress.produced=s.compress.produced;
        d.compress.extra_topk=s.compress.extra_topk;
    }
    if let Some((value, buffer))=&mut old.extra_len {
        buffer.upload(&i32_bytes(&[0]))?;
        *value=i32::MIN;
    }
    old.extra_len_from_chain=false;
    old.position=new.position;
    old.shares=new.shares;
    crate::cudamem::device_sync()?;
    Ok(json!({"all_seed_bytes_exact":true,"all_seed_addresses_retained":true,
        "device_compare": device_compare, "comparison_d2h_bytes": if device_compare { 1 } else { total * 2 },
        "source_spans":source_spans,"swa_spans":old.swa.len(),"bytes":total,"position":old.position}))
}

/// The compressed row updated and published by one decode input.
pub(super) struct RatioDecodeRow {
    pub(super) completed: usize,
    pub(super) row: usize,
    pub(super) closing: bool,
}

impl RatioDecodeRow {
    pub(super) fn new(position: usize, ratio: usize) -> Self {
        let consumed = position + 1;
        Self {
            completed: consumed / ratio,
            row: position / ratio,
            closing: consumed.is_multiple_of(ratio),
        }
    }
}

/// Original per-request source backing. All destinations outlive the graph.
pub(super) struct HistoricalSource<const PROMPT: usize> {
    lanes: usize,
    layout: HistoricalSourceLayout,
    pub(super) page: crate::layer0::PackedCache,
    pub(super) pre_rope: Buffer,
    pub(super) ring: Buffer,
    pub(super) out_row: Buffer,
    pub(super) store_slot: Buffer,
}

pub(super) type HistoricalN16Source = HistoricalSource<16>;
pub(super) type HistoricalN16Replay = HistoricalReplay<16>;
#[allow(dead_code)] // Bound by the opt-in N512 real graph owner.
pub(super) type HistoricalN512Source = HistoricalSource<512>;
#[allow(dead_code)] // Bound by the opt-in N512 real graph owner.
pub(super) type HistoricalN512Replay = HistoricalReplay<512>;

/// The stable operands of the original compressor, SWA and dense index walk.
pub(super) struct HistoricalReplay<const PROMPT: usize> {
    ratio: usize,
    pub(super) compress_blocks: [Buffer; 4],
    pub(super) context_lengths: Buffer,
    pub(super) rope_position: Buffer,
    pub(super) dense_start: Buffer,
    pub(super) dense_end: Buffer,
    pub(super) attention_lengths: Buffer,
    pub(super) key_positions: Buffer,
}

impl<const PROMPT: usize> HistoricalReplay<PROMPT> {
    pub(super) fn new(source: &HistoricalSource<PROMPT>) -> Self {
        let lanes = source.lanes();
        let layout = &source.layout;
        let compress_blocks = std::array::from_fn(|slice| {
            let block_ids = (0..lanes).map(|lane| (lane * 4 + slice) as i32).collect::<Vec<_>>();
            Buffer::from_bytes(&[lanes], dtype::I32, i32_bytes(&block_ids))
        });
        let dense_start = (0..lanes).map(|lane| (lane * layout.pitch()) as i32).collect::<Vec<_>>();
        let key_positions: Vec<_> = (0..layout.context).map(|row| {
            // The K pack runs at fixed capacity. Pad positions cannot enter
            // the row-specific valid score bounds.
            let position = row * layout.ratio;
            if position < layout.context { position as i32 } else { 0 }
        }).collect();
        Self {
            ratio: layout.ratio,
            compress_blocks,
            context_lengths: Buffer::zeros(&[lanes], dtype::I32),
            rope_position: Buffer::zeros(&[1], dtype::I32),
            dense_start: Buffer::from_bytes(&[lanes], dtype::I32, i32_bytes(&dense_start)),
            dense_end: Buffer::zeros(&[lanes], dtype::I32),
            attention_lengths: Buffer::zeros(&[lanes], dtype::I32),
            key_positions: Buffer::from_bytes(&[layout.context], dtype::I32, i32_bytes(&key_positions)),
        }
    }

    pub(super) fn stage(
        &mut self,
        source: &mut HistoricalSource<PROMPT>,
        mut rows: impl ExactSizeIterator<Item = (usize, usize)>,
    ) -> Result<(), String> {
        let lanes = source.lanes();
        let layout = &source.layout;
        // The prefill publishes the first output token. The other 15 outputs
        // consume positions PROMPT through PROMPT+14.
        let order_error = || format!("Historical N{PROMPT} replay requires {lanes} synchronized slots in lane order");
        let Some((0, position)) = rows.next() else {
            return Err(order_error());
        };
        if !(PROMPT..(layout.context - 1)).contains(&position) || rows.len() != lanes - 1
            || !rows.enumerate().all(|(i, row)| row == (i + 1, position))
        {
            return Err(order_error());
        }
        if layout.ratio != self.ratio || !source.page_matches() {
            return Err(format!("Historical N{PROMPT} replay operands do not match the bound source"));
        }

        let row = RatioDecodeRow::new(position, layout.ratio);
        let mut end = [0; 32];
        for (lane, bound) in end[..lanes].iter_mut().enumerate() {
            *bound = (lane * layout.pitch() + row.completed) as i32;
        }
        let store_slot = if row.closing { row.row as i32 } else { -1 };
        let out_row = if row.closing { row.row } else { layout.context } as i32;
        let selected = row.completed.min(512) as i32;
        source.store_slot.upload(&i32_bytes(&[store_slot; 32][..lanes]))?;
        source.out_row.upload(&i32_bytes(&[out_row; 32][..lanes]))?;
        self.context_lengths.upload(&i32_bytes(&[(position + 1) as i32; 32][..lanes]))?;
        self.rope_position.upload(&((row.row * layout.ratio) as i32).to_le_bytes())?;
        self.dense_end.upload(&i32_bytes(&end[..lanes]))?;
        self.attention_lengths.upload(&i32_bytes(&[selected; 32][..lanes]))
    }
}

impl<const PROMPT: usize> HistoricalSource<PROMPT> {
    pub(super) const LANES: usize = 8;
    pub(super) const PROMPT: usize = PROMPT;
    pub(super) const READ_ROWS: usize = PROMPT + HISTORICAL_LOOKAHEAD;

    pub(super) fn with_lanes(geo: &Geo, layer: usize, lanes: usize) -> Result<Self, String> {
        let ratio = geo.ratio(layer);
        if !matches!((PROMPT, lanes), (16, 8) | (512, 8 | 32))
            || !matches!((layer, ratio), (2 | 8 | 14, 2) | (20, 1)) || geo.head_dim != KV_HEAD_DIM
        {
            return Err("Historical compression requires the original sources and pinned prompt/width".into());
        }
        let layout = HistoricalSourceLayout::new(PROMPT, ratio);
        let [_, pre_rope, ring, out_row, store_slot] = layout.retained_shapes(lanes);
        Ok(Self {
            lanes,
            page: crate::layer0::PackedCache::for_rows(geo, ratio, lanes * layout.pitch())?,
            pre_rope: Buffer::zeros(&pre_rope, dtype::BF16),
            ring: Buffer::zeros(&ring, dtype::F32),
            out_row: Buffer::zeros(&out_row, dtype::I32),
            store_slot: Buffer::zeros(&store_slot, dtype::I32),
            layout,
        })
    }

    pub(super) fn lanes(&self) -> usize {
        self.lanes
    }

    fn page_matches(&self) -> bool {
        let layout = &self.layout;
        let bytes = self.lanes * layout.lane_blocks * layout.block_bytes;
        self.page.ratio == layout.ratio && self.page.num_blocks == self.lanes * layout.lane_blocks
            && self.page.page == layout.page_rows && self.page.block_stride == layout.block_bytes
            && self.page.bytes.shape == [bytes] && self.page.bytes.bytes_len() == bytes
            && self.page.bytes.dtype == dtype::U8 && self.page.bytes.is_contiguous()
    }

    /// The existing page-store ABI interprets its device scalar relative to
    /// this entire lane, including the fifth block after an N512 prompt.
    #[allow(dead_code)] // Consumed by the N512 original page store.
    pub(super) fn lane_page(&self, lane: usize) -> Result<crate::layer0::PackedCache, String> {
        let layout = &self.layout;
        if lane >= self.lanes || !self.page_matches() {
            return Err("Historical FP4 lane page is out of range".into());
        }
        let bytes = layout.lane_blocks * layout.block_bytes;
        Ok(crate::layer0::PackedCache {
            bytes: Buffer::reinterpreted_at(&self.page.bytes, lane * bytes, &[bytes], &[1]),
            num_blocks: layout.lane_blocks, block_stride: layout.block_bytes,
            page: layout.page_rows, ratio: layout.ratio,
        })
    }

    /// The K GEMM/pack can read the fixed mirror extent, but its copy must
    /// stay within one lane's physical pitch (320 rows at N512 ratio 2).
    #[allow(dead_code)] // Consumed by the N512 dense score plane builder.
    pub(super) fn dense_key_rows(&self) -> usize {
        Self::READ_ROWS.min(self.layout.pitch())
    }

    pub(super) fn addresses(&self) -> [usize; 5] {
        [&self.page.bytes, &self.pre_rope, &self.ring, &self.out_row, &self.store_slot].map(Buffer::address)
    }

    fn buffers(&self) -> [&Buffer; 5] {
        [&self.page.bytes, &self.pre_rope, &self.ring, &self.out_row, &self.store_slot]
    }

    fn buffers_mut(&mut self) -> [&mut Buffer; 5] {
        [&mut self.page.bytes, &mut self.pre_rope, &mut self.ring, &mut self.out_row, &mut self.store_slot]
    }

    fn bind_offsets(&self, lane: usize, source: &SourceState) -> Result<[usize; 5], String> {
        let geometry = &self.layout;
        if !self.page_matches() || layout(source) != geometry.seed_layout()
            || source.rows != geometry.prompt_rows || source.compress.produced != source.rows
            || source.native_index_k.is_some()
        {
            return Err(format!("Historical N{PROMPT} compression seed does not match the original source layout"));
        }
        let mut offsets = [0; 5];
        let spans = source_seed_buffers(source).into_iter().zip(self.buffers());
        let shapes = geometry.seed_shapes().into_iter().zip(geometry.retained_shapes(self.lanes));
        for (i, ((((role, src), dst), (from, to)), kind))
            in spans.zip(shapes).zip(HISTORICAL_SOURCE_DTYPES).enumerate()
        {
            if src.shape != from || dst.shape != to || src.dtype != kind || dst.dtype != kind
                || !src.is_contiguous() || !dst.is_contiguous()
            {
                return Err(format!("Historical N{PROMPT} {role} seed has an incompatible tensor descriptor"));
            }
            offsets[i] = seed_lane_offset(dst, src, self.lanes, lane)
                .map_err(|error| format!("Historical N{PROMPT} {role}: {error}"))?;
        }
        Ok(offsets)
    }

    fn transfer_seed(
        &mut self, source: &SourceState, offsets: [usize; 5],
    ) -> Result<usize, String> {
        let mut total = 0;
        for (((role, src), dst), offset) in source_seed_buffers(source)
            .into_iter().zip(self.buffers_mut()).zip(offsets)
        {
            total += transfer_bytes(dst, src, offset, src.bytes_len())
                .map_err(|error| format!("Historical N{PROMPT} {role}: {error}"))?;
        }
        Ok(total)
    }

    pub(super) fn bind(&mut self, lane: usize, source: &SourceState) -> Result<usize, String> {
        let offsets = self.bind_offsets(lane, source)?;
        self.transfer_seed(source, offsets)
    }
}

/// Bind the actual N512 prompt's 60 historical spans into its retained lane.
/// Validate the complete set before any copy. The owner must discard its
/// graph after an I/O failure because a validated transfer may have begun.
#[allow(dead_code)] // Called by the opt-in N512 real graph owner.
pub(super) fn install_historical_n512_seed(
    geo: &Geo,
    swa: &mut [SwaCache],
    sources: &mut BTreeMap<usize, (HistoricalN512Source, HistoricalN512Replay)>,
    lane: usize,
    seed: &DecodeCaches,
) -> Result<usize, String> {
    verify_historical_n512_seed(geo, seed)?;
    if swa.len() != seed.swa.len() || !sources.keys().copied().eq(HISTORICAL_N512_SOURCES) {
        return Err("Historical N512 retained owner lacks its SWA and compression sources".into());
    }
    let lanes = sources.values().next().ok_or("Missing historical N512 source")?.0.lanes();
    if lane >= lanes || sources.values().any(|(source, replay)| source.lanes() != lanes
        || replay.context_lengths.shape != [lanes])
    {
        return Err("Historical N512 seed lane differs from its retained owner width".into());
    }
    let mut expected_swa = SwaGeometry::derive(geo, lanes, 0, None, false, 0);
    expected_swa.num_state_slots = 2 * lanes;
    let swa_offsets = swa.iter().enumerate().map(|(layer, target)| {
        let source = &seed.swa[&layer];
        // The inactive extra-state size may differ from the seed's recorded value.
        expected_swa.store_extra_size = target.geo.store_extra_size;
        if target.geo != expected_swa || target.bytes.dtype != dtype::U8
            || !target.bytes.is_contiguous() || target.bytes.shape != [target.geo.record_bytes()]
        {
            return Err(format!("Historical N512 SWA layer {layer} has an incompatible destination"));
        }
        historical_swa_lane_offset(target, source, lane, seed.state_id)
    }).collect::<Result<Vec<_>, _>>()?;
    let source_offsets = sources.iter().map(|(&layer, (target, replay))| {
        let source = &seed.sources[&layer];
        if replay.ratio != source.ratio {
            return Err(format!("Historical N512 replay layer {layer} has the wrong ratio"));
        }
        target.bind_offsets(lane, source)
    }).collect::<Result<Vec<_>, _>>()?;

    let mut total = 0;
    for ((_, source), (target, offset)) in seed.swa.iter().zip(swa.iter_mut().zip(swa_offsets)) {
        total += transfer_bytes(&mut target.bytes, &source.bytes, offset, source.bytes.bytes_len())?;
    }
    for ((layer, (target, _)), offsets) in sources.iter_mut().zip(source_offsets) {
        total += target.transfer_seed(&seed.sources[layer], offsets)?;
    }
    Ok(total)
}

#[cfg(test)]
mod seed_layout_tests {
    use super::*;
    use crate::layer0::{CompressState, Geo, PackedCache, SwaCache, SwaGeometry};
    use ds41f_sys::abi::dtype;

    fn historical_source(geo: &Geo, layer: usize) -> SourceState {
        let ratio = geo.ratio(layer);
        let positions = (0..16).step_by(ratio).collect::<Vec<i32>>();
        let mut compress = CompressState::new(geo, layer, 17).unwrap();
        compress.set_mask_row(32).unwrap();
        SourceState {
            ratio, rows: positions.len(), positions, compress,
            page: PackedCache::for_rows(geo, ratio, 16 / ratio + 16).unwrap(),
            pre_rope: Vec::new(),
            pre_rope_device: Buffer::host(&[33, geo.head_dim], dtype::BF16),
            native_index_k: None,
            ref_store: Vec::new(), ref_dense: Vec::new(), ref_pre_rope: Vec::new(),
        }
    }

    #[test]
    fn historical_n512_capture_requires_all_completed_local_rows() {
        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let mut capture = PrefillCapture::new(512, 511);
        capture.logits = Some(vec![0; 512 * geo.vocab * size_of::<f32>()]);
        for layer in 0..geo.layers {
            capture.kv_swa.insert(layer, vec![0; 512 * geo.head_dim * size_of::<f32>()]);
        }
        for layer in HISTORICAL_N512_SOURCES {
            let ratio = geo.ratio(layer);
            let rows = 512 / ratio;
            capture.attn_normed.insert(layer, vec![0; 512 * geo.hidden * size_of::<u16>()]);
            capture.sources.insert(layer, crate::model40::SourceRows {
                ratio,
                positions: (0..512).step_by(ratio).collect(),
                store: vec![0; rows * PACKED_KV_BYTES_PER_TOKEN],
                dense: vec![0; rows * geo.head_dim * size_of::<u16>()],
                pre_rope: vec![0; rows * geo.head_dim * size_of::<u16>()],
            });
        }

        verify_historical_n512_capture(&geo, &capture).unwrap();
        let swa = capture.kv_swa.remove(&39).unwrap();
        assert!(verify_historical_n512_capture(&geo, &capture).is_err());
        capture.kv_swa.insert(39, swa);
        capture.sources.get_mut(&2).unwrap().pre_rope.pop();
        assert!(verify_historical_n512_capture(&geo, &capture).is_err());
        capture.sources.get_mut(&2).unwrap().pre_rope.push(0);
        // The second request must name its own positions, even with row base 512
        // in the joint forward's scratch.
        capture.sources.get_mut(&2).unwrap().positions[0] = 512;
        assert!(verify_historical_n512_capture(&geo, &capture).is_err());
        capture.sources.get_mut(&2).unwrap().positions[0] = 0;
        capture.logits.as_mut().unwrap().pop();
        assert!(verify_historical_n512_capture(&geo, &capture).is_err());
    }

    fn historical_n512_seed(geo: &Geo) -> DecodeCaches {
        let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
        let topo = crate::model40::Topology::from_json(config).unwrap();
        // SwaGeometry::from_env defaults to size 128 even when the extra state is off.
        let swa_geo = SwaGeometry::derive(geo, 1, 0, None, false, 128);
        let swa = (0..geo.layers).map(|layer| (layer, SwaCache::host(swa_geo.clone()))).collect();
        let mut sources = std::collections::BTreeMap::new();
        for layer in HISTORICAL_N512_SOURCES {
            let ratio = geo.ratio(layer);
            let mut source = historical_source(geo, layer);
            source.rows = 512 / ratio;
            source.positions = (0..512).step_by(ratio).collect();
            source.page = PackedCache::for_rows(geo, ratio, source.rows + 16).unwrap();
            assert_eq!(source.page.num_blocks, 5);
            source.pre_rope_device = Buffer::host(&[529, geo.head_dim], dtype::BF16);
            source.compress = CompressState::new(geo, layer, 513).unwrap();
            source.compress.set_mask_row(528).unwrap();
            source.compress.produced = source.rows;
            sources.insert(layer, source);
        }
        DecodeCaches {
            prompt_tokens: 512, position: 512, state_id: 0, boundary: geo.n_prefill_layer().unwrap(),
            cos_rows_capacity: 528, swa_geo, swa, sources,
            shares: crate::kvshare::ShareCache::new(topo.kv_sources, topo.index_sources),
            extra_len: None, extra_len_from_chain: false, chain_take: None, chain_take_sources: Default::default(),
            native_index_rope: None, native_swa_index: None,
        }
    }

    #[test]
    fn historical_n512_seed_requires_all_sixty_spans_and_local_layouts() {
        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let mut seed = historical_n512_seed(&geo);

        verify_historical_n512_seed(&geo, &seed).unwrap();
        seed.swa_geo.store_extra_state = true;
        assert!(verify_historical_n512_seed(&geo, &seed).unwrap_err().contains("two-ring SWA"));
        seed.swa_geo.store_extra_state = false;
        seed.swa_geo.ring += 1;
        assert!(verify_historical_n512_seed(&geo, &seed).unwrap_err().contains("two-ring SWA"));
        seed.swa_geo.ring -= 1;
        let spans = seed.swa.values().map(|cache| cache.bytes.bytes_len())
            .chain(seed.sources.values().flat_map(|source| {
                source_seed_buffers(source).map(|(_, buffer)| buffer.bytes_len())
            })).collect::<Vec<_>>();
        assert_eq!(spans.len(), 60);
        assert!(spans[..40].iter().all(|&bytes| bytes == 137_280));
        for source in spans[40..55].chunks_exact(5) {
            assert_eq!(source, [92_160, 541_696, 2_109_440, 4, 4]);
        }
        assert_eq!(&spans[55..], [184_320, 541_696, 2_105_344, 4, 4]);
        assert_eq!(spans.iter().sum::<usize>(), 16_552_480);
        for bytes in spans {
            let first = seed_lane_range(0x1000, bytes, 8, 0).unwrap();
            let second = seed_lane_range(0x1000, bytes, 8, 1).unwrap();
            assert_eq!(first.end, second.start);
            assert_eq!(first.len(), second.len());
        }
        seed.position += 1;
        assert!(verify_historical_n512_seed(&geo, &seed).is_err());
        seed.position -= 1;
        seed.sources.get_mut(&2).unwrap().compress.mask_row = 527;
        assert!(verify_historical_n512_seed(&geo, &seed).is_err());
        seed.sources.get_mut(&2).unwrap().compress.mask_row = 528;
        seed.sources.get_mut(&20).unwrap().compress.store_slot = Buffer::host(&[1], dtype::F32);
        assert!(verify_historical_n512_seed(&geo, &seed).is_err());
    }

    #[test]
    fn historical_n512_retained_seed_installs_all_sixty_spans_without_lane_spill() {
        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let mut seed = historical_n512_seed(&geo);
        let mut wide_swa = SwaGeometry::derive(&geo, 8, 0, None, false, 0);
        wide_swa.num_state_slots = 16;
        let mut swa: Vec<_> = (0..geo.layers).map(|_| SwaCache::host(wide_swa.clone())).collect();
        let mut sources: BTreeMap<_, _> = HISTORICAL_N512_SOURCES.into_iter().map(|layer| {
            let source = HistoricalN512Source::with_lanes(&geo, layer, 8).unwrap();
            let replay = HistoricalN512Replay::new(&source);
            (layer, (source, replay))
        }).collect();
        let addresses = |swa: &[SwaCache], sources: &BTreeMap<_, (HistoricalN512Source, _)>| {
            swa.iter().map(|cache| cache.bytes.address())
                .chain(sources.values().flat_map(|(source, _)| source.addresses()))
                .collect::<Vec<_>>()
        };
        let before = addresses(&swa, &sources);
        assert_eq!(before.len(), 60);

        let fill_seed = |seed: &mut DecodeCaches, marker: u8| {
            for (&layer, cache) in &mut seed.swa {
                cache.bytes.upload(&vec![marker ^ layer as u8; cache.bytes.bytes_len()]).unwrap();
            }
            for state in seed.sources.values_mut() {
                let [page, pre_rope, ring, out, slot] = [
                    &mut state.page.bytes, &mut state.pre_rope_device, &mut state.compress.cache,
                    &mut state.compress.out_row_offset, &mut state.compress.store_slot,
                ];
                for (role, span) in [page, pre_rope, ring, out, slot].into_iter().enumerate() {
                    span.upload(&vec![marker ^ role as u8; span.bytes_len()]).unwrap();
                }
            }
        };
        fill_seed(&mut seed, 0x81);

        // Reject a corrupt last source before writing an earlier SWA layer.
        sources.get_mut(&20).unwrap().0.store_slot.reshape(&[8, 1]);
        assert!(install_historical_n512_seed(&geo, &mut swa, &mut sources, 0, &seed)
            .unwrap_err().contains("store_slot"));
        sources.get_mut(&20).unwrap().0.store_slot.reshape(&[8]);
        assert!(swa[0].bytes.download_at(0, 137_280).unwrap().iter().all(|&value| value == 0));
        assert!(install_historical_n512_seed(&geo, &mut swa, &mut sources, 8, &seed).is_err());

        // First and last allocations also cover both end-of-slab boundaries.
        assert_eq!(install_historical_n512_seed(&geo, &mut swa, &mut sources, 0, &seed).unwrap(),
            HISTORICAL_N512_SEED_BYTES);
        fill_seed(&mut seed, 0xc0);
        assert_eq!(install_historical_n512_seed(&geo, &mut swa, &mut sources, 7, &seed).unwrap(),
            HISTORICAL_N512_SEED_BYTES);
        fill_seed(&mut seed, 0x4d);
        assert_eq!(install_historical_n512_seed(&geo, &mut swa, &mut sources, 0, &seed).unwrap(),
            HISTORICAL_N512_SEED_BYTES);
        assert_eq!(addresses(&swa, &sources), before);
        for (layer, cache) in swa.iter().enumerate() {
            let bytes = cache.bytes.read().unwrap();
            assert_eq!(swa_seed_state_slot(&cache.geo, 7).unwrap(), 14);
            for (lane, span) in bytes.chunks_exact(137_280).enumerate() {
                let expected = match lane { 0 => 0x4d ^ layer as u8, 7 => 0xc0 ^ layer as u8, _ => 0 };
                assert!(span.iter().all(|&value| value == expected));
            }
        }
        for (&layer, (source, _)) in &sources {
            let ratio = geo.ratio(layer);
            let pitch = 640 / ratio;
            assert_eq!(source.page.kv_tensor().shape, [40, (128 / ratio) as i64, 1, 288]);
            assert_eq!(source.dense_key_rows(), 528.min(pitch));
            assert_eq!(source.pre_rope.shape, [8, 529, 512]);
            assert_eq!(source.ring.shape, [32, 513 + ratio, 2, 128]);
            for lane in 0..8 {
                let page = source.lane_page(lane).unwrap();
                assert_eq!(page.num_blocks, 5);
                assert_eq!(page.bytes.address(), source.page.bytes.address() + lane * pitch * 288);
                assert_eq!(page.record(512 / ratio).start, 4 * page.block_stride);
                assert_eq!(page.bytes.bytes_len(), 5 * page.block_stride);
            }
            assert!(source.lane_page(8).is_err());
            for (role, ((_, original), target)) in source_seed_buffers(&seed.sources[&layer])
                .into_iter().zip(source.buffers()).enumerate()
            {
                let bytes = target.read().unwrap();
                for (lane, span) in bytes.chunks_exact(original.bytes_len()).enumerate() {
                    let expected = match lane { 0 => 0x4d ^ role as u8, 7 => 0xc0 ^ role as u8, _ => 0 };
                    assert!(span.iter().all(|&value| value == expected));
                }
            }
        }
    }

    #[test]
    fn historical_n512_width32_binds_last_lane_and_stages_old_index_bounds() {
        let read = |buffer: &Buffer| buffer.read().unwrap().chunks_exact(4)
            .map(|word| i32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>();
        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let mut seed = historical_n512_seed(&geo);
        for (layer, ratio) in [(2, 2), (20, 1)] {
            let mut source = HistoricalN512Source::with_lanes(&geo, layer, 32).unwrap();
            let mut replay = HistoricalN512Replay::new(&source);
            let legacy = seed.sources.get_mut(&layer).unwrap();
            let span_bytes = legacy.page.bytes.bytes_len();
            legacy.page.bytes.upload(&vec![0xa5; span_bytes]).unwrap();
            let mut expected = [0; 5];
            for (index, (_, buffer)) in source_seed_buffers(legacy).iter().enumerate() {
                expected[index] = buffer.bytes_len();
            }
            assert_eq!(source.bind(31, legacy).unwrap(), expected.iter().sum::<usize>());
            assert!(source.bind(32, legacy).is_err());
            assert_eq!(source.page.num_blocks, 160);
            let page = source.lane_page(31).unwrap();
            assert_eq!(page.num_blocks, 5);
            assert_eq!(page.bytes.address(), source.page.bytes.address() + 31 * span_bytes);
            assert_eq!(source.page.bytes.download_at(31 * span_bytes, 1).unwrap(), [0xa5]);
            assert_eq!(source.page.bytes.download_at(31 * span_bytes - 1, 1).unwrap(), [0]);
            assert!(source.lane_page(32).is_err());
            assert_eq!(read(&replay.compress_blocks[3])[31], 127);

            let pitch = 640 / ratio;
            replay.stage(&mut source, (0..32).map(|lane| (lane, 526))).unwrap();
            assert_eq!(read(&replay.context_lengths), [527; 32]);
            let starts = read(&replay.dense_start);
            let ends = read(&replay.dense_end);
            assert_eq!(starts.len(), 32);
            for (lane, (&start, &end)) in starts.iter().zip(&ends).enumerate() {
                assert_eq!(start as usize, lane * pitch);
                assert_eq!(end as usize, lane * pitch + 527 / ratio);
                assert!(end as usize <= lane * pitch + source.dense_key_rows());
            }
            assert_eq!(read(&replay.attention_lengths), [(527 / ratio).min(512) as i32; 32]);
            assert!(replay.stage(&mut source, (0..31).map(|lane| (lane, 526))).is_err());
            assert!(replay.stage(&mut source, (0..32).map(|lane| (lane, 527))).is_err());
            assert!(replay.stage(&mut source, (0..32).rev().map(|lane| (lane, 526))).is_err());
            assert_eq!(read(&replay.dense_end), ends);
        }
        assert!(HistoricalN16Source::with_lanes(&geo, 2, 32).is_err());
        assert!(HistoricalN512Source::with_lanes(&geo, 2, 16).is_err());
    }

    #[test]
    fn historical_n512_replay_keeps_full_dense_bounds_and_caps_selected_lengths() {
        use crate::layer0::stage_compress_tail_rows;
        use ds41f_shim::w6_indexer::{
            indexer_ref, IndexerArgs, HEAD_SCALE, ONE_BYTE, ONE_SF, SOFTMAX_SCALE,
        };
        let ints = |buffer: &Buffer| buffer.read().unwrap().chunks_exact(4)
            .map(|word| i32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>();
        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let width = HistoricalN512Source::LANES;
        for (layer, ratio) in [(2, 2), (20, 1)] {
            let mut source = HistoricalN512Source::with_lanes(&geo, layer, 8).unwrap();
            let mut replay = HistoricalN512Replay::new(&source);
            let mut original = CompressState::new(&geo, layer, 513).unwrap();
            original.set_mask_row(528).unwrap();
            let pitch = 640 / ratio;
            let absolute_starts = ints(&replay.dense_start);
            let offsets = (0..width).map(|lane| (lane * pitch) as i32).collect::<Vec<_>>();
            assert_eq!(absolute_starts, offsets);
            assert_eq!(source.dense_key_rows(), if ratio == 2 { 320 } else { 528 });
            assert_eq!(ints(&replay.key_positions)[527], if ratio == 2 { 0 } else { 527 });

            for position in 512..=526 {
                replay.stage(&mut source, (0..width).map(|lane| (lane, position))).unwrap();
                let rows_before = position / ratio;
                let complete = (position + 1) / ratio;
                stage_compress_tail_rows(&mut original, rows_before, complete - rows_before).unwrap();
                assert_eq!(ints(&source.store_slot), [ints(&original.store_slot)[0]; 8]);
                assert_eq!(ints(&source.out_row), [ints(&original.out_row_offset)[0]; 8]);
                assert_eq!(ints(&replay.context_lengths), [(position + 1) as i32; 8]);
                assert_eq!(ints(&replay.rope_position), [((position / ratio) * ratio) as i32]);
                assert_eq!(ints(&replay.attention_lengths), [complete.min(512) as i32; 8]);
                for (start, end) in absolute_starts.iter().zip(ints(&replay.dense_end)) {
                    assert_eq!(end - start, complete as i32);
                    assert!(end <= start + source.dense_key_rows() as i32);
                }
            }

            let absolute_ends = ints(&replay.dense_end);
            assert!(replay.stage(&mut source, (0..width).map(|lane| (lane, 527))).is_err());
            assert!(replay.stage(&mut source, (0..width).rev().map(|lane| (lane, 512))).is_err());
            assert_eq!(ints(&replay.dense_end), absolute_ends);

            // Equal finite scores above the r1 threshold pick the lower 512
            // absolute columns; r2 emits the entire live range and pads -1.
            let rows = width * pitch;
            let q = Buffer::from_bytes(&[width, 32, 64], dtype::U8, vec![ONE_BYTE; width * 32 * 64]);
            let q_sf = Buffer::from_bytes(&[width, 32], dtype::I32, i32_bytes(&vec![ONE_SF; width * 32]));
            let k = Buffer::from_bytes(&[rows, 64], dtype::U8, vec![ONE_BYTE; rows * 64]);
            let k_sf = Buffer::from_bytes(&[rows], dtype::I32, i32_bytes(&vec![ONE_SF; rows]));
            let weights = Buffer::zeros(&[width, 32], dtype::BF16);
            let selected = Buffer::zeros(&[width, 512], dtype::I32);
            indexer_ref(&IndexerArgs {
                q: q.ptr(), q_sf: q_sf.ptr(), k: k.ptr(), k_sf: k_sf.ptr(),
                weights: weights.ptr(), cu_seq_len_k_start: replay.dense_start.ptr(),
                cu_seq_len_k_end: replay.dense_end.ptr(), scores: std::ptr::null_mut(),
                topk_indices: selected.out_ptr(), top_k: 512,
                softmax_scale: SOFTMAX_SCALE, head_scale: HEAD_SCALE,
            }).unwrap();
            for ((start, end), indices) in absolute_starts.iter().zip(absolute_ends)
                .zip(ints(&selected).chunks_exact(512))
            {
                let used = (end - start).min(512) as usize;
                assert_eq!(indices[..used], (*start..(*start + used as i32)).collect::<Vec<_>>());
                assert!(indices[used..].iter().all(|&slot| slot == -1));
            }
        }
    }

    #[test]
    fn historical_seed_lanes_preserve_exact_n16_spans_without_aliasing() {
        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let geometry = SwaGeometry::derive(&geo, 1, 0, None, false, 0);
        assert_eq!((geometry.num_state_slots, geometry.ring, geometry.block_stride), (2, 129, 68_640));
        let swa = SwaCache::host(geometry.clone());
        let mut spans = vec![swa.bytes.bytes_len(); geo.layers];
        for layer in [2, 8, 14, 20] {
            let mut target = historical_source(&geo, layer);
            let source = historical_source(&geo, layer);
            let ratio = source.ratio;
            assert!(matches!(ratio, 1 | 2));
            let (pairs, native_index) = source_seed_pairs(&mut target, &source);
            assert!(native_index.is_none());
            assert_eq!(pairs.each_ref().map(|pair| pair.0), ["page", "pre_rope", "ring", "out_row", "store_slot"]);
            let expected: [usize; 5] = [128 / ratio * 288, 33 * 512 * 2, (17 + ratio) * 2 * 512 * 4, 4, 4];
            for ((_, dst, src), bytes) in pairs.into_iter().zip(expected) {
                assert_eq!(dst.bytes_len(), bytes);
                assert_eq!(dst.bytes_len(), src.bytes_len());
                assert_eq!(dst.tensor.shape, src.tensor.shape);
                assert_eq!(dst.tensor.stride, src.tensor.stride);
                assert_eq!(dst.dtype, src.dtype);
                spans.push(bytes);
            }
        }
        assert_eq!(spans.len(), 60);
        assert_eq!(spans.iter().sum::<usize>(), 6_025_760);
        for width in [1, 8, 32] {
            for &bytes in &spans {
                let base = 0x1000;
                let ranges: Vec<_> = (0..width).map(|lane| seed_lane_range(base, bytes, width, lane).unwrap()).collect();
                assert_eq!(ranges.first().unwrap().start, base);
                assert_eq!(ranges.last().unwrap().end - base, width * bytes);
                assert!(ranges.iter().all(|range| range.len() == bytes));
                assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
                assert!(seed_lane_range(base, bytes, width, width).is_none());
            }
            // The original live SWA state is the first of two physical rings.
            for lane in 0..width {
                let span = seed_lane_range(0x1000, swa.bytes.bytes_len(), width, lane).unwrap();
                assert_eq!((span.start - 0x1000) / geometry.block_stride, 2 * lane);
            }
        }
        assert!(seed_lane_range(0, 1, 1, 0).is_none());
        assert!(seed_lane_range(1, 0, 1, 0).is_none());
        assert!(seed_lane_range(1, 1, 64, 0).is_none());
        assert!(seed_lane_range(usize::MAX - 3, 4, 1, 0).is_none());
        assert!(seed_lane_range(1, usize::MAX / 8 + 1, 8, 0).is_none());
    }

    #[test]
    fn historical_n16_compressed_seed_binds_twenty_spans_at_width_eight() {
        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let mut all_bytes = 0;
        assert!(HistoricalN16Source::with_lanes(&geo, 0, 8).is_err());
        for layer in [2, 8, 14, 20] {
            let mut target = HistoricalN16Source::with_lanes(&geo, layer, 8).unwrap();
            let base = target.buffers_mut().map(|buffer| buffer.address());
            let ratio = geo.ratio(layer);
            assert_eq!(target.page.kv_tensor().shape, [8, (128 / ratio) as i64, 1, 288]);
            assert_eq!(target.ring.shape, [32, 17 + ratio, 2, 128]);
            assert_eq!(target.pre_rope.shape, [8, 33, 512]);
            let mut request = historical_source(&geo, layer);
            request.compress.produced = request.rows;
            for pass in 0..2 {
                for lane in [4, 0, 7, 1, 6, 2, 5, 3] {
                    let pattern = |role: usize, buffer: &mut Buffer| {
                        let bytes = (0..buffer.bytes_len())
                            .map(|i| (i ^ (lane * 11) ^ (role * 17) ^ (pass * 71) ^ layer) as u8)
                            .collect::<Vec<_>>();
                        buffer.upload(&bytes).unwrap();
                    };
                    pattern(0, &mut request.page.bytes);
                    pattern(1, &mut request.pre_rope_device);
                    pattern(2, &mut request.compress.cache);
                    pattern(3, &mut request.compress.out_row_offset);
                    pattern(4, &mut request.compress.store_slot);
                    let spans = source_seed_buffers(&request);
                    let sizes = spans.map(|(_, buffer)| buffer.bytes_len());
                    let expected = sizes.iter().sum::<usize>();
                    let before = target.buffers_mut().map(|buffer| buffer.read().unwrap());
                    assert_eq!(target.bind(lane, &request).unwrap(), expected);
                    if pass == 0 {
                        all_bytes += expected;
                    }
                    let destinations = target.buffers_mut();
                    for (((_, src), dst), (bytes, original)) in spans.into_iter()
                        .zip(destinations).zip(sizes.into_iter().zip(before))
                    {
                        let offset = lane * bytes;
                        let updated = dst.read().unwrap();
                        assert_eq!(updated[..offset], original[..offset]);
                        assert_eq!(updated[offset..offset + bytes], src.read().unwrap());
                        assert_eq!(updated[offset + bytes..], original[offset + bytes..]);
                    }
                }
            }
            let snapshot = target.buffers_mut().map(|buffer| buffer.read().unwrap());
            assert!(target.bind(8, &request).is_err());
            request.compress.mask_row = 31;
            assert!(target.bind(0, &request).is_err());
            request.compress.mask_row = 32;
            request.compress.store_slot.reshape(&[1, 1]);
            assert!(target.bind(0, &request).is_err());
            assert_eq!(target.buffers_mut().map(|buffer| buffer.read().unwrap()), snapshot);
            assert_eq!(target.buffers_mut().map(|buffer| buffer.address()), base);
        }
        let swa_bytes_per_lane = 40 * 2 * 68_640;
        assert_eq!(all_bytes / 8 + swa_bytes_per_lane, 6_025_760);
        assert_eq!(all_bytes + 8 * swa_bytes_per_lane, 48_206_080);
    }

    #[test]
    fn historical_n16_replay_restages_original_tail_and_dense_index_operands() {
        use crate::layer0::stage_compress_tail_rows;
        use ds41f_shim::w6_indexer::{
            indexer_ref, IndexerArgs, HEAD_SCALE, ONE_BYTE, ONE_SF, SOFTMAX_SCALE,
        };

        fn ints(buffer: &Buffer) -> Vec<i32> {
            buffer.read().unwrap().chunks_exact(4)
                .map(|word| i32::from_le_bytes(word.try_into().unwrap())).collect()
        }

        fn snapshots(source: &HistoricalN16Source, replay: &HistoricalN16Replay) -> Vec<(usize, Vec<i32>)> {
            replay.compress_blocks.iter().chain([
                &source.out_row, &source.store_slot, &replay.context_lengths, &replay.rope_position,
                &replay.dense_start, &replay.dense_end, &replay.attention_lengths,
            ]).map(|buffer| (buffer.address(), ints(buffer))).collect()
        }

        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let width = HistoricalN16Source::LANES;
        for (layer, ratio) in [(20, 1), (2, 2)] {
            let mut source = HistoricalN16Source::with_lanes(&geo, layer, 8).unwrap();
            let mut replay = HistoricalN16Replay::new(&source);
            let pointers = snapshots(&source, &replay).into_iter().map(|(ptr, _)| ptr).collect::<Vec<_>>();
            let mut original = historical_source(&geo, layer);
            let page = source.page.page;
            let starts = (0..width).map(|lane| (lane * page) as i32).collect::<Vec<_>>();
            assert_eq!(ints(&replay.dense_start), starts);
            for (slice, blocks) in replay.compress_blocks.iter().enumerate() {
                assert_eq!(ints(blocks), (0..width).map(|lane| (lane * 4 + slice) as i32).collect::<Vec<_>>());
            }

            for position in 16..=30 {
                replay.stage(&mut source, (0..width).map(|lane| (lane, position))).unwrap();

                let rows_before = position / ratio;
                let complete = (position + 1) / ratio;
                stage_compress_tail_rows(&mut original.compress, rows_before, complete - rows_before).unwrap();
                assert_eq!(ints(&source.store_slot), [ints(&original.compress.store_slot)[0]; 8]);
                assert_eq!(ints(&source.out_row), [ints(&original.compress.out_row_offset)[0]; 8]);
                assert_eq!(ints(&replay.rope_position), [((position / ratio) * ratio) as i32]);
                assert_eq!(ints(&replay.context_lengths), [(position + 1) as i32; 8]);
                assert_eq!(ints(&replay.attention_lengths), [complete as i32; 8]);

                let absolute_ends = ints(&replay.dense_end);
                for (lane, (&start, &end)) in starts.iter().zip(&absolute_ends).enumerate() {
                    assert_eq!(end - start, complete as i32);
                    assert!((end as usize) < lane * page + HistoricalN16Source::READ_ROWS);
                }
                assert_eq!(snapshots(&source, &replay).into_iter().map(|(ptr, _)| ptr).collect::<Vec<_>>(), pointers);
                if !matches!(position, 16 | 30) {
                    continue;
                }

                // Equal finite scores make the original oracle select the
                // full causal range, in absolute physical columns, then -1.
                let kv_rows = width * page;
                let q = Buffer::from_bytes(&[width, 32, 64], dtype::U8, vec![ONE_BYTE; width * 32 * 64]);
                let q_sf = Buffer::from_bytes(&[width, 32], dtype::I32, i32_bytes(&vec![ONE_SF; width * 32]));
                let k = Buffer::from_bytes(&[kv_rows, 64], dtype::U8, vec![ONE_BYTE; kv_rows * 64]);
                let k_sf = Buffer::from_bytes(&[kv_rows], dtype::I32, i32_bytes(&vec![ONE_SF; kv_rows]));
                let weights = Buffer::zeros(&[width, 32], dtype::BF16);
                let indices = Buffer::zeros(&[width, 512], dtype::I32);
                indexer_ref(&IndexerArgs {
                    q: q.ptr(), q_sf: q_sf.ptr(), k: k.ptr(), k_sf: k_sf.ptr(),
                    weights: weights.ptr(), cu_seq_len_k_start: replay.dense_start.ptr(),
                    cu_seq_len_k_end: replay.dense_end.ptr(), scores: std::ptr::null_mut(),
                    topk_indices: indices.out_ptr(), top_k: 512,
                    softmax_scale: SOFTMAX_SCALE, head_scale: HEAD_SCALE,
                }).unwrap();
                for ((start, end), selected) in starts.iter().zip(absolute_ends).zip(ints(&indices).chunks_exact(512)) {
                    assert_eq!(selected[..complete], (*start..end).collect::<Vec<_>>());
                    assert!(selected[complete..].iter().all(|&slot| slot == -1));
                }
            }

            let before = snapshots(&source, &replay);
            assert!(replay.stage(&mut source, (0..7).map(|lane| (lane, 16))).is_err());
            assert!(replay.stage(&mut source, (0..8).rev().map(|lane| (lane, 16))).is_err());
            assert!(replay.stage(&mut source, (0..8).map(|lane| (lane, 16 + lane))).is_err());
            for position in [15, 31, usize::MAX] {
                assert!(replay.stage(&mut source, (0..8).map(|lane| (lane, position))).is_err());
            }
            assert_eq!(snapshots(&source, &replay), before);
            // A refill restages the first position into the same graph bindings.
            replay.stage(&mut source, (0..width).map(|lane| (lane, 16))).unwrap();
            assert_eq!(ints(&replay.context_lengths), [17; 8]);
            assert_eq!(ints(&replay.dense_end),
                starts.iter().map(|start| start + (17 / ratio) as i32).collect::<Vec<_>>());
        }
    }

    #[test]
    fn historical_seed_lane_copy_stays_within_the_selected_request() {
        let lanes = 8;
        let bytes = 68_640 * 2;
        let source = Buffer::from_bytes(&[bytes], dtype::U8, vec![0x9e; bytes]);
        let mut slab = Buffer::host(&[lanes * bytes], dtype::U8);
        let base = slab.address();
        let lane = seed_lane_range(base, bytes, lanes, 3).unwrap();
        slab.copy_from(&source, 0, lane.start - base, lane.len()).unwrap();
        for slot in 0..lanes {
            let span = seed_lane_range(base, bytes, lanes, slot).unwrap();
            let data = slab.download_at(span.start - base, span.len()).unwrap();
            assert!(data.iter().all(|&value| value == if slot == 3 { 0x9e } else { 0 }));
        }
        assert_eq!(slab.address(), base);
    }
}

#[cfg(all(test, feature = "cuda-mem"))]
mod tests {
    use super::*;
    use crate::cudamem;
    use ds41f_shim::{device_bytes_equal, DeviceByteSpan};
    use ds41f_sys::abi::dtype;

    #[test]
    #[ignore = "requires the vendor backend and one CUDA device"]
    fn device_reset_compare_detects_a_corrupt_byte_and_rejects_aliases() {
        cudamem::install_default();
        let _stream = cudamem::install_forward_stream(0).expect("install CUDA stream");
        cudamem::set_thread_mode(Some(cudamem::Mode::Device));
        let source = Buffer::from_bytes(&[64], dtype::I32, [0x7b; 256]);
        let mut target = Buffer::zeros(&[64], dtype::I32);
        let other = Buffer::from_bytes(&[1], dtype::I32, [0xf3; 4]);
        assert!(validate_buffer(&source, &source).is_err());
        assert!(validate_buffer(&target, &other).is_err());
        validate_buffer(&target, &source).expect("distinct buffers of identical geometry");

        let address = target.address();
        let mut other_target = Buffer::zeros(&[1], dtype::I32);
        assert_eq!(
            transfer_device(&mut [(&mut target, &source), (&mut other_target, &other)])
                .expect("compare copied spans"),
            260
        );
        assert_eq!(target.address(), address);
        let mut corrupted = [0x7b; 256];
        corrupted[255] ^= 1;
        target.upload(&corrupted).expect("change one byte");
        let spans = [
            DeviceByteSpan {
                source: other.address() as *const _,
                target: other_target.address() as *const _,
                bytes: 4,
            },
            DeviceByteSpan {
                source: source.address() as *const _,
                target: target.address() as *const _,
                bytes: 256,
            },
        ];
        // The allocations outlive the call, which waits for the comparison.
        assert!(!unsafe { device_bytes_equal(&spans, cudamem::copy_stream()) }
            .expect("compare changed span"));
    }
}
