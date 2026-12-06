//! Fixed B32 attention producers for the Torch-owned full decode graph.
#![allow(dead_code)]

use super::super::{
    pro_block_attention::b32_projection::{
        half_view, B32ProjectionDevicePlan, PreparedArtifacts, ProAttentionB32Projection, Workspace,
    },
    pro_flashmla_v4_bridge::{BlockDecodeCapture, RawBuffers},
    pro_packed_attention::{
        AttentionGeometry, C4StageMemo, DecodeStageMemo, ProB32CompressMetadata, ProB32CompressRuntime,
        ProB32CompressStep, ProB32PackedMetadata, ProPackedAttentionLayer, ProPackedAttentionRank, ProPackedFullQuery,
    },
    ProB32CompressorProjection, ProCompressRole, ProPackedArtifact,
};
use super::*;
use crate::pro_flashmla_v4::{Compression, DecodeLayout};
use crate::pro_paged_kv::PagedKv;
use crate::pro_schedule::{Phase, RankLocalStepPlan, SequenceSpan, StepId};
use ig_kernels::{SideStream, XEvent};
use std::ffi::c_void;

/// R2 D-3e: page-derived staging inputs shared by the layers of one pass.
#[derive(Default)]
pub(super) struct StageMemo {
    decode: DecodeStageMemo,
    c4: C4StageMemo,
}

impl StageMemo {
    /// Issue the pass's queued metadata copies on `stream`.
    ///
    /// # Safety
    /// Submit on the staging stream before the replay; keep every layer alive.
    pub(super) unsafe fn submit(&mut self, stream: &SideStream) -> Result<()> {
        unsafe {
            self.decode.submit(stream)?;
            self.c4.submit(stream)
        }
    }
}

const QUERY_ROW_BYTES: usize = 128 * 512 * 2;

struct Event(Option<XEvent>);

impl Event {
    fn new() -> Result<Self> {
        Ok(Self(Some(XEvent::new()?)))
    }
    fn record(&self, stream: &SideStream) -> Result<()> {
        self.0
            .as_ref()
            .expect("owned CUDA event")
            .record_on(stream)?;
        Ok(())
    }
    fn wait(&self, stream: &SideStream) -> Result<()> {
        self.0.as_ref().expect("owned CUDA event").wait_on(stream)?;
        Ok(())
    }
    fn join(&self, producer: &SideStream, consumer: &SideStream) -> Result<()> {
        self.record(producer)?;
        self.wait(consumer)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Some(event) = self.0.take() {
            let _ = event.destroy();
        }
    }
}

/// The pinned model creates five alternate streams per rank. Each layer
/// rejoins the origin before passing these same streams to the next layer.
pub(super) struct AttentionStreams {
    swa: SideStream,
    compressor: SideStream,
    index: SideStream,
    index_query: SideStream,
    index_weights: SideStream,
    /// R2 E-15 (`IG_PRO_INDEX_LANES_PARALLEL=1`): the draft lane's C4 TopK chain
    /// (paged MQA metadata, logits, TopK) runs on its own stream beside the bonus lane's.
    index_b: Option<SideStream>,
    main_projection: ProB32CompressorProjection,
    index_projection: ProB32CompressorProjection,
    weights_projection: ProB32CompressorProjection,
    reduce: ProB32CompressRuntime,
}

impl AttentionStreams {
    /// `projection_rows` is `rows`, or both lanes' rows for the single-pass
    /// projections of the MTP verify graph (R2 E-10).
    pub(super) fn allocate(
        owner: &ProOperatorOwner,
        projection: ProPackedArtifact<'_>,
        reduce: ProPackedArtifact<'_>,
        rows: usize,
        projection_rows: usize,
    ) -> Result<Self> {
        let compressor = SideStream::new()?;
        // R2 E-7e (`IG_PRO_INDEX_STREAM_PRIORITY=1`): the C4 index chain is the
        // critical path of a C4 layer, so its streams get SMs first.
        let index_stream = || if index_stream_priority() { SideStream::new_high_priority() } else { SideStream::new() };
        let index = index_stream()?;
        let index_weights = index_stream()?;
        Ok(Self {
            swa: SideStream::new()?,
            index_query: index_stream()?,
            main_projection: ProB32CompressorProjection::load_rows(owner, projection, &compressor, projection_rows)?,
            index_projection: ProB32CompressorProjection::load_rows(owner, projection, &index, projection_rows)?,
            weights_projection: ProB32CompressorProjection::load_rows(
                owner,
                projection,
                &index_weights,
                projection_rows,
            )?,
            reduce: ProB32CompressRuntime::load_rows(reduce, rows)?,
            compressor,
            index,
            index_weights,
            index_b: index_lanes_parallel().then(index_stream).transpose()?,
        })
    }

    /// The TopK (score) stream bound to verify lane `half`'s C4 graph score.
    fn lane_score(&self, half: usize) -> &SideStream {
        match (half, &self.index_b) {
            // The draft lanes' scores share the second TopK stream.
            (1.., Some(stream)) => stream,
            _ => &self.index,
        }
    }
}

/// R2 E-16 (`IG_PRO_DECODE_BORROWED_OUTPUT=1`): the captured verify / decode graph's
/// inverse RoPE and WoA read the FlashMLA op's own output (SGLang uses it directly)
/// instead of an 8 MiB D2D copy per layer. Eager launches keep the copy.
fn decode_borrowed_output() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_DECODE_BORROWED_OUTPUT").as_deref() == Ok("1"))
}

/// R2 E-15: see [`AttentionStreams::lane_score`].
fn index_lanes_parallel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_INDEX_LANES_PARALLEL").as_deref() == Ok("1"))
}

const C4_TOPK: usize = 1024;

struct IndexWorkspace {
    joined: DeviceBuf,
    weights: DeviceBuf,
    /// R2 D-4a-3: the 64-row verify attention's FlashMLA (ids, lengths),
    /// whose halves the two 32-row tag scores write.
    topk: Option<(DeviceBuf, DeviceBuf)>,
    cache_ready: Event,
    weights_ready: Event,
    query_ready: Event,
    complete: Event,
    /// R2 E-15: fork the draft lane's TopK chain after both compressions and the
    /// query, and join it back before `complete`.
    lane_fork: Event,
    lane_done: Event,
}

impl IndexWorkspace {
    fn allocate(owner: &ProOperatorOwner, rows: usize) -> Result<Self> {
        let halves = crate::pro_schedule::graph_attention_halves(rows);
        Ok(Self {
            joined: allocate(owner, rows * 512 * 4)?,
            weights: allocate(owner, rows * 64 * 2)?,
            topk: if halves > 1 {
                Some((allocate(owner, rows * C4_TOPK * 4)?, allocate(owner, rows * 4)?))
            } else {
                None
            },
            cache_ready: Event::new()?,
            weights_ready: Event::new()?,
            query_ready: Event::new()?,
            complete: Event::new()?,
            lane_fork: Event::new()?,
            lane_done: Event::new()?,
        })
    }
}

/// R2 D-5 O-4: the verify graph's shared in-graph C4 indexer metadata of 64
/// rows: positions (i64), live rows, sparse lengths and the page table (i32).
#[derive(Clone, Copy)]
pub(super) struct SharedC4<'a> {
    pub positions: &'a DeviceBuf,
    pub live: &'a DeviceBuf,
    pub lengths: &'a DeviceBuf,
    pub table: &'a DeviceBuf,
}

struct CompressionWorkspace {
    /// One per 32-row half; the 64-row verify attention compresses its bonus
    /// half, then its draft half (which reads the bonus ring writes).
    scratch: Vec<ProB32CompressStep>,
    main: DeviceBuf,
    index: Option<IndexWorkspace>,
    complete: Event,
}

/// C4/C128 B32 uses the pinned SGLang split across the origin stream and
/// the SWA, core compressor, and C4 indexer branches.
pub(super) struct B32Attention<'a> {
    owner: ProOperatorOwner,
    attention: &'a ProAttentionRuntime,
    plan: ProAttentionB32Projection<'a>,
    projection: Workspace,
    metadata: ProB32PackedMetadata,
    attended: DeviceBuf,
    /// R2 E-16: during capture only, a view of the FlashMLA op's own output (retained
    /// by the graph) that replaces `attended` for this layer's output enqueue.
    borrowed_attended: Option<DeviceBuf>,
    origin: &'a SideStream,
    streams: &'a AttentionStreams,
    block_ready: Event,
    qkv_ready: Event,
    q_lora_ready: Event,
    swa_complete: Event,
    /// R2 E: per-layer decode metadata runs on the SWA stream beside QKV.
    metadata_ready: Event,
    compressed: Option<CompressionWorkspace>,
    /// R2 D-5 O-4: views of the shared C4 metadata (positions, live, table)
    /// the scores bind instead of staging their own.
    shared_c4: Option<[DeviceBuf; 3]>,
    role: Compression,
    /// R2 D-3: C4 graph-score tag of this attention subpass (0 for B32).
    /// A 64-row verify attention scores its halves under tags 0 and 1.
    c4_tag: u8,
    /// R2 D-4a-3: 2 for the 64-row verify attention, else 1.
    halves: usize,
    marks: Option<AttentionMarks>,
}

/// Profiling only (`IG_PRO_B32_PROFILE=attention`): per-layer timing events
/// recorded as external graph nodes. Origin marks follow `ORIGIN_SEGMENTS`
/// (index 0 is the layer start); side streams end at `INDEX_END`,
/// `COMPRESSOR_END` and `SWA_END`.
pub(super) struct AttentionMarks([ig_kernels::XTimeEvent; MARKS]);

const MARKS: usize = 22;
const MARK_META: usize = 1;
const MARK_QKV: usize = 2;
const MARK_Q_LORA: usize = 3;
const MARK_QUERY: usize = 4;
const MARK_JOIN: usize = 5;
const MARK_FLASH: usize = 6;
/// Output stages 0..=4 (inverse RoPE, WoA, WoB quantization, WoB, mHC).
const MARK_OUTPUT: usize = 7;
const MARK_MHC: usize = 11;
const INDEX_END: usize = 12;
const COMPRESSOR_END: usize = 13;
const SWA_END: usize = 14;
/// R2 E-7c: points along the C4 index chain (all measured from the layer start).
const INDEX_COMPRESS_END: usize = 15;
const INDEX_WEIGHTS_END: usize = 16;
const INDEX_QUERY_START: usize = 17;
const INDEX_QUERY_GEMM_END: usize = 18;
const INDEX_FUSED_QUERY_END: usize = 19;
/// R2 E-7e: after each Q-LoRA RMSNorm plan (the second repeats the first when
/// one plan covers all rows), from the layer start.
const Q_LORA_NORM0_END: usize = 20;
const Q_LORA_NORM1_END: usize = 21;
pub(super) const SEGMENTS: usize = 21;
/// Segment names: eleven origin deltas, then the side-stream points from start.
pub(super) const SEGMENT_NAMES: [&str; SEGMENTS] = [
    "metadata", "qkv", "q_lora", "query", "join_wait", "flashmla", "inverse_rope", "woa",
    "wob_quant", "wob", "mhc", "index_end", "compressor_end", "swa_end",
    "index_compress_end", "index_weights_end", "index_query_start", "index_query_gemm_end",
    "index_fused_query_end", "q_lora_norm0_end", "q_lora_norm1_end",
];

impl AttentionMarks {
    fn requested() -> bool {
        std::env::var("IG_PRO_B32_PROFILE").as_deref() == Ok("attention")
    }

    fn new() -> Result<Self> {
        let events = (0..MARKS).map(|_| ig_kernels::XTimeEvent::new()).collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self(events.try_into().map_err(|_| "Pro B32 attention marks differ")?))
    }

    fn record(&self, index: usize, stream: &SideStream) -> Result<()> {
        Ok(self.0[index].record_external_on(stream)?)
    }

    /// Microseconds per `SEGMENT_NAMES`.
    pub(super) fn segments(&self, has_index: bool, has_compressor: bool) -> Result<[f64; SEGMENTS]> {
        let at = |index: usize| self.0[index].elapsed(&self.0[0]);
        let mut out = [0.0; SEGMENTS];
        let mut previous = 0.0;
        for (slot, index) in (MARK_META..=MARK_MHC).enumerate() {
            let now = at(index)?;
            out[slot] = now - previous;
            previous = now;
        }
        out[11] = if has_index { at(INDEX_END)? } else { 0.0 };
        out[12] = if has_compressor { at(COMPRESSOR_END)? } else { 0.0 };
        out[13] = at(SWA_END)?;
        if has_index {
            for (slot, index) in (INDEX_COMPRESS_END..=INDEX_FUSED_QUERY_END).enumerate() {
                out[14 + slot] = at(index)?;
            }
        }
        out[19] = at(Q_LORA_NORM0_END)?;
        out[20] = at(Q_LORA_NORM1_END)?;
        Ok(out)
    }
}

/// Captured allocations and plans, without any model-side reference.
pub(super) struct B32AttentionCapture {
    owner: ProOperatorOwner,
    plan: B32ProjectionDevicePlan,
    _projection: Workspace,
    metadata: ProB32PackedMetadata,
    _attended: DeviceBuf,
    _events: [Event; 5],
    compressed: Option<CompressionWorkspace>,
    c4_tag: u8,
    halves: usize,
    pub(super) marks: Option<AttentionMarks>,
}

impl B32AttentionCapture {
    /// Profiling segments of the last drained replay, if marked.
    pub(super) fn profile(&self) -> Result<Option<(bool, [f64; SEGMENTS])>> {
        let Some(marks) = &self.marks else { return Ok(None) };
        let c4 = self.has_c4();
        Ok(Some((c4, marks.segments(c4, self.compressed.is_some())?)))
    }

    pub(super) unsafe fn stage(
        &mut self,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
        plan: &RankLocalStepPlan,
        origin: &SideStream,
    ) -> Result<()> {
        unsafe { self.metadata.stage(pages, plan, origin)? };
        if self.has_c4() {
            unsafe { self.stage_c4(packed, layer, pages, plan.id, origin, self.c4_tag, true, None)? };
        }
        Ok(())
    }

    /// One C4 graph score's staging: the short score through its host metadata (or `memo`),
    /// a long graph's score through the long tables; `rows` false stages an idle lane.
    #[allow(clippy::too_many_arguments)]
    unsafe fn stage_c4(
        &self, packed: &ProPackedAttentionRank, layer: &mut ProPackedAttentionLayer, pages: &PagedKv,
        step: StepId, origin: &SideStream, tag: u8, rows: bool, memo: Option<&mut C4StageMemo>,
    ) -> Result<()> {
        unsafe {
            match (self.metadata.geometry(), rows, memo) {
                (AttentionGeometry::Long, rows, memo) => layer.stage_c4_graph_metadata_long(packed, pages, step, origin, tag, rows, memo),
                (AttentionGeometry::Short, false, _) => layer.stage_idle_c4_graph_metadata(packed, pages, step, origin, tag),
                (AttentionGeometry::Short, true, Some(memo)) => {
                    layer.stage_c4_graph_metadata_memo(packed, pages, step, origin, tag, memo)
                }
                (AttentionGeometry::Short, true, None) => layer.stage_c4_graph_metadata(packed, pages, step, origin, tag),
            }
        }
    }

    pub(super) unsafe fn stage_reserved(
        &mut self,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
        reservation: (StepId, Option<Phase>, &[SequenceSpan]),
        origin: &SideStream,
    ) -> Result<()> {
        unsafe { self.metadata.stage_reserved(pages, reservation, origin)? };
        if self.has_c4() {
            unsafe { self.stage_c4(packed, layer, pages, reservation.0, origin, self.c4_tag, true, None)? };
        }
        Ok(())
    }

    /// R2 D-3e: [`Self::stage_reserved`] sharing the page-derived metadata
    /// of one staging pass (one verify lane of one step) through `memo`.
    ///
    /// # Safety
    /// As [`Self::stage_reserved`]; `memo` must not cross a page book change.
    pub(super) unsafe fn stage_reserved_memo(
        &mut self,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
        reservation: (StepId, Option<Phase>, &[SequenceSpan]),
        origin: &SideStream,
        memo: &mut StageMemo,
    ) -> Result<()> {
        unsafe { self.metadata.stage_reserved_memo(pages, reservation, origin, &mut memo.decode)? };
        if self.has_c4() {
            unsafe { self.stage_c4(packed, layer, pages, reservation.0, origin, self.c4_tag, true, Some(&mut memo.c4))? };
        }
        Ok(())
    }

    /// R2 D-4a-3: stage verify lane `half` of a 64-row single-pass
    /// attention from the 32-row subpass selected on `pages`, through the
    /// lane's `memo` (lane 0 before lane 1 of one step).
    ///
    /// # Safety
    /// As [`Self::stage_reserved_memo`].
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn stage_reserved_memo_half(
        &mut self,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
        reservation: (StepId, Option<Phase>, &[SequenceSpan]),
        origin: &SideStream,
        memo: &mut StageMemo,
        half: usize,
    ) -> Result<()> {
        if self.halves < 2 || half >= self.halves {
            return Err("Pro verify attention half staging needs a verify-row attention".into());
        }
        unsafe { self.metadata.stage_reserved_memo_half(pages, reservation, origin, &mut memo.decode, half)? };
        if self.has_c4() {
            unsafe { self.stage_c4(packed, layer, pages, reservation.0, origin, self.tag(half), true, Some(&mut memo.c4))? };
        }
        Ok(())
    }

    /// R2 D-4a-3: stage verify lane `half` of a 64-row single-pass attention
    /// that has no rows this step.
    ///
    /// # Safety
    /// As [`Self::stage_reserved_memo_half`].
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn stage_idle_half(
        &mut self,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
        step: StepId,
        origin: &SideStream,
        memo: &mut StageMemo,
        half: usize,
    ) -> Result<()> {
        if self.halves < 2 || half >= self.halves {
            return Err("Pro verify attention idle half needs a verify-row attention".into());
        }
        unsafe { self.metadata.stage_empty_half(pages, origin, &mut memo.decode, half)? };
        if self.has_c4() {
            unsafe { self.stage_c4(packed, layer, pages, step, origin, self.tag(half), false, None)? };
        }
        Ok(())
    }

    fn tag(&self, half: usize) -> u8 {
        self.c4_tag + half as u8
    }

    pub(super) fn halves(&self) -> usize {
        self.halves
    }

    /// The C4 graph-score tags this attention owns.
    pub(super) fn c4_tags(&self) -> impl Iterator<Item = u8> + '_ {
        (0..self.halves).map(|half| self.tag(half))
    }

    /// R2 D-4a-3: the pooled C4 index rows of 32-row half `half`.
    pub(super) fn pooled_c4_index_half(&self, half: usize) -> Option<&DeviceBuf> {
        self.compressed.as_ref()
            .filter(|value| value.index.is_some())
            .and_then(|value| value.scratch.get(half))
            .map(ProB32CompressStep::index_pooled)
    }

    /// R2 D-3: stage an MTP verify lane that has no rows this step.
    ///
    /// # Safety
    /// As [`Self::stage`].
    pub(super) unsafe fn stage_idle(
        &mut self,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
        step: StepId,
        origin: &SideStream,
    ) -> Result<()> {
        unsafe { self.metadata.stage_empty(pages, origin)? };
        if self.has_c4() {
            unsafe { self.stage_c4(packed, layer, pages, step, origin, self.c4_tag, false, None)? };
        }
        Ok(())
    }

    pub(super) fn has_c4(&self) -> bool {
        self.compressed.as_ref().is_some_and(|value| value.index.is_some())
    }

    pub(super) fn pooled_c4_index(&self) -> Option<&DeviceBuf> {
        self.pooled_c4_index_half(0)
    }

    pub(super) fn snapshot_c4_index(&self) -> Result<Option<DeviceBuf>> {
        let Some(pooled) = self.pooled_c4_index() else { return Ok(None) };
        let bytes = pooled.bytes();
        let mut copy = allocate(&self.owner, bytes)?;
        ig_kernels::copy_d2d(&mut copy, 0, pooled, 0, bytes)?;
        Ok(Some(copy))
    }

    pub(super) fn verify_status(
        &self,
        read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.metadata.verify_status(read)?;
        self.plan.verify_quantized(read)
    }

    pub(super) fn packed_metadata(&self) -> &ProB32PackedMetadata {
        &self.metadata
    }

    /// The instance this attention binds.
    pub(super) fn geometry(&self) -> AttentionGeometry {
        self.metadata.geometry()
    }

    /// # Safety
    /// The executable has been destroyed and its streams drained.
    pub(super) unsafe fn release_index(
        &self,
        layer: &mut ProPackedAttentionLayer,
        origin: &SideStream,
        streams: &AttentionStreams,
    ) -> Result<()> {
        if self.has_c4() {
            for tag in self.c4_tags() {
                let score = streams.lane_score(usize::from(tag - self.c4_tag));
                unsafe { layer.release_c4_graph_score_split(origin, &streams.index_query, score, tag)? };
            }
        }
        Ok(())
    }
}

impl AttentionStreams {
    pub(super) fn drain(&self, origin: &SideStream) {
        for stream in [origin, &self.swa, &self.compressor, &self.index, &self.index_query, &self.index_weights] {
            if let Err(error) = stream.synchronize() {
                eprintln!("Pro B32 graph stream could not drain: {error}");
                std::process::abort();
            }
        }
    }
}

impl<'a> B32Attention<'a> {
    pub(super) fn into_capture(self) -> B32AttentionCapture {
        B32AttentionCapture {
            owner: self.owner,
            plan: self.plan.into_device_plan(),
            _projection: self.projection,
            metadata: self.metadata,
            _attended: self.attended,
            _events: [
                self.block_ready, self.qkv_ready, self.q_lora_ready, self.swa_complete, self.metadata_ready,
            ],
            compressed: self.compressed,
            c4_tag: self.c4_tag,
            halves: self.halves,
            marks: self.marks,
        }
    }

    /// Profiling only: FlashMLA has been enqueued on the origin.
    pub(super) fn mark_flash(&self) -> Result<()> {
        match &self.marks {
            Some(marks) => marks.record(MARK_FLASH, self.origin),
            None => Ok(()),
        }
    }

    /// R2 D-3: mark this instance as the given MTP verify subpass.
    pub(super) fn with_c4_tag(mut self, tag: u8) -> Self {
        self.c4_tag = tag;
        self
    }

    /// # Safety
    /// Retain this instance, the layer, origin and fixed input residual until
    /// all captured registrations have been drained and destroyed.
    pub(super) unsafe fn bind(
        owner: &ProOperatorOwner,
        attention: &'a ProAttentionRuntime,
        packed: &ProPackedAttentionRank,
        pages: &PagedKv,
        role: Compression,
        query: &'a ProPackedFullQuery,
        artifacts: &PreparedArtifacts,
        streams: &'a AttentionStreams,
        residual: &ProBf16Activation,
        origin: &'a SideStream,
        geometry: AttentionGeometry,
    ) -> Result<Self> {
        owner.check()?;
        origin.require_outside_capture()?;
        let rows = residual.rows;
        let halves = crate::pro_schedule::graph_attention_halves(rows);
        let projection = Workspace::allocate_rows(owner, role == Compression::C4, rows)?;
        let plan = unsafe {
            ProAttentionB32Projection::bind(
                attention.b32_prefix(role as usize)?,
                query,
                artifacts,
                residual,
                &projection,
                origin.raw(),
            )?
        }.with_query_geometry(geometry);
        let compressed = if role == Compression::None {
            None
        } else {
            let columns = if role == Compression::C4 { 2048 } else { 1024 };
            Some(CompressionWorkspace {
                scratch: (0..halves)
                    .map(|_| ProB32CompressStep::allocate_rows(owner, rows / halves))
                    .collect::<Result<_>>()?,
                main: allocate(owner, rows * columns * 4)?,
                index: (role == Compression::C4)
                    .then(|| IndexWorkspace::allocate(owner, rows))
                    .transpose()?,
                complete: Event::new()?,
            })
        };
        Ok(Self {
            owner: owner.child(),
            attention,
            plan,
            projection,
            metadata: match geometry {
                AttentionGeometry::Short => ProB32PackedMetadata::allocate_rows(packed, pages, role, rows)?,
                AttentionGeometry::Long => ProB32PackedMetadata::allocate_long_rows(packed, pages, role, rows)?,
            },
            attended: allocate(owner, rows * QUERY_ROW_BYTES)?,
            borrowed_attended: None,
            origin,
            streams,
            block_ready: Event::new()?,
            qkv_ready: Event::new()?,
            q_lora_ready: Event::new()?,
            swa_complete: Event::new()?,
            metadata_ready: Event::new()?,
            compressed,
            shared_c4: None,
            role,
            c4_tag: 0,
            halves,
            marks: AttentionMarks::requested().then(AttentionMarks::new).transpose()?,
        })
    }

    /// # Safety
    /// Call after the fixed M8192 cohort owns its pages. The binding must
    /// outlive the graph, and the graph must be destroyed before release.
    pub(super) unsafe fn bind_index(
        &mut self,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
    ) -> Result<()> {
        let Some(index) = self
            .compressed
            .as_ref()
            .and_then(|value| value.index.as_ref())
        else {
            return Ok(());
        };
        let query = self
            .projection
            .index_query
            .as_ref()
            .ok_or("B32 C4 index query is absent")?;
        let long = self.metadata.geometry() == AttentionGeometry::Long;
        let Some((ids, lengths)) = &index.topk else {
            if long {
                return Err("Pro long C4 graph scores need the single-pass verify attention".into());
            }
            return unsafe {
                layer.bind_c4_graph_score_split(
                    packed,
                    query,
                    &index.weights,
                    self.origin,
                    &self.streams.index_query,
                    &self.streams.index,
                    self.c4_tag,
                )
            };
        };
        // R2 D-4a-3: one 32-row score per half, writing its half of the
        // 64-row FlashMLA (ids, lengths).
        let halves = self.halves;
        for half in 0..halves {
            let view = |buffer: &DeviceBuf| half_view(buffer, half, halves);
            let shared = self.shared_c4.as_ref().map(|buffers| buffers.each_ref().map(view));
            let inputs = shared.as_ref().map(|[positions, live, table]| {
                super::super::pro_packed_attention::C4GraphInputs { positions, live, table }
            });
            let bound = unsafe {
                if long {
                    layer.bind_c4_graph_score_into_long(
                        packed,
                        pages,
                        &view(query),
                        &view(&index.weights),
                        self.origin,
                        &self.streams.index_query,
                        self.streams.lane_score(half),
                        self.c4_tag + half as u8,
                        (&view(ids), &view(lengths)),
                        inputs,
                    )
                } else {
                    layer.bind_c4_graph_score_into(
                        packed,
                        &view(query),
                        &view(&index.weights),
                        self.origin,
                        &self.streams.index_query,
                        self.streams.lane_score(half),
                        self.c4_tag + half as u8,
                        (&view(ids), &view(lengths)),
                        inputs,
                    )
                }
            };
            if let Err(error) = bound {
                for earlier in 0..half {
                    unsafe {
                        layer.release_c4_graph_score_split(self.origin, &self.streams.index_query,
                            self.streams.lane_score(earlier), self.c4_tag + earlier as u8)?;
                    }
                }
                return Err(error);
            }
        }
        Ok(())
    }

    /// # Safety
    /// Call after the preceding replay is drained. Retain both the pinned
    /// staging and cache owners until these writes and the graph finish.
    pub(super) unsafe fn stage(
        &mut self,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
        plan: &RankLocalStepPlan,
    ) -> Result<()> {
        unsafe {
            self.metadata.stage(pages, plan, self.origin)?;
            if self.has_c4() {
                if self.metadata.geometry() == AttentionGeometry::Long {
                    layer.stage_c4_graph_metadata_long(packed, pages, plan.id, self.origin, self.c4_tag, true, None)?;
                } else {
                    layer.stage_c4_graph_metadata(packed, pages, plan.id, self.origin, self.c4_tag)?;
                }
            }
        }
        Ok(())
    }

    pub(super) unsafe fn stage_empty(
        &mut self, packed: &ProPackedAttentionRank, layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv, step: StepId,
    ) -> Result<()> {
        unsafe { self.metadata.stage_empty(pages, self.origin)? };
        if self.has_c4() {
            for half in 0..self.halves {
                let tag = self.c4_tag + half as u8;
                if self.metadata.geometry() == AttentionGeometry::Long {
                    unsafe { layer.stage_c4_graph_metadata_long(packed, pages, step, self.origin, tag, false, None)? };
                } else {
                    unsafe { layer.stage_empty_c4_graph_metadata(packed, pages, step, self.origin, tag)? };
                }
            }
        }
        Ok(())
    }

    /// # Safety
    /// The caller retains every registered view and drains all streams on
    /// failure. For C4 bind its score on this workspace before registration.
    pub(super) unsafe fn decode_binding(
        &mut self,
        packed: &ProPackedAttentionRank,
        layer: &ProPackedAttentionLayer,
    ) -> Result<(DecodeLayout, RawBuffers)> {
        let topk = self.compressed.as_ref()
            .and_then(|value| value.index.as_ref())
            .and_then(|index| index.topk.as_ref());
        let c4 = match (self.role == Compression::C4, topk) {
            (false, _) => None,
            (true, Some((ids, lengths))) => Some((ids, lengths)),
            (true, None) => Some(layer.c4_graph_physical_metadata(self.c4_tag)?),
        };
        unsafe {
            self.metadata.model_decode_binding(
                packed,
                layer,
                &self.projection.query,
                self.attention.b32_sink(),
                &mut self.attended,
                c4,
            )
        }
    }

    /// # Safety
    /// Warm or replay only with an origin-ordered step and valid cache
    /// ownership. Keep every device allocation and side stream until graph
    /// teardown, including after a partially failed enqueue.
    pub(super) unsafe fn enqueue_prepare(
        &mut self,
        context: &ProDeepGemmContext,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        compression: &ProB32CompressMetadata,
        stream: *mut c_void,
        leading_mhc: bool,
    ) -> Result<()> {
        unsafe { self.enqueue_prepare_lanes(context, packed, layer, &[compression], stream, leading_mhc) }
    }

    /// [`Self::enqueue_prepare`] with one compressor metadata per 32-row
    /// half (R2 D-4a-3: the 64-row verify attention's bonus and draft lanes).
    /// The 32-row bridges run once per half, the draft half's compression
    /// after the bonus half's on the same stream, as two verify lanes do.
    ///
    /// # Safety
    /// As [`Self::enqueue_prepare`].
    pub(super) unsafe fn enqueue_prepare_lanes(
        &mut self,
        context: &ProDeepGemmContext,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        compression: &[&ProB32CompressMetadata],
        stream: *mut c_void,
        leading_mhc: bool,
    ) -> Result<()> {
        self.owner.check()?;
        if stream != self.origin.raw() {
            return Err("B32 attention callback changed the origin stream".into());
        }
        let halves = self.halves;
        if compression.len() != halves {
            return Err("B32 attention needs one compressor metadata per half".into());
        }
        let mark = |index: usize, stream: &SideStream| -> Result<()> {
            match &self.marks {
                Some(marks) => marks.record(index, stream),
                None => Ok(()),
            }
        };
        // The rows of lanes `lanes`: one half, or 0..halves for both (R2 E-10).
        let view = |buffer: &DeviceBuf, lanes: std::ops::Range<usize>| {
            let bytes = buffer.bytes() / halves;
            DeviceBuf::from_dev_ptr(buffer.ptr_at(lanes.start * bytes).cast_mut(), lanes.len() * bytes)
        };
        mark(0, self.origin)?;
        unsafe {
            // The metadata reads only rows staged before replay; its first
            // origin consumer is the query RoPE, so the SWA stream builds it
            // while the origin runs QKV.
            self.block_ready.record(self.origin)?;
            self.block_ready.wait(&self.streams.swa)?;
            self.metadata.enqueue(self.streams.swa.raw())?;
            self.metadata_ready.record(&self.streams.swa)?;
            if leading_mhc {
                self.plan.enqueue_leading_mhc(&self.projection)?;
                // The leading mHC writes the hidden state the side streams read.
                self.block_ready.record(self.origin)?;
                self.block_ready.wait(&self.streams.swa)?;
            }
            mark(MARK_META, self.origin)?;
            if let Some(compressed) = &self.compressed {
                self.block_ready.wait(&self.streams.compressor)?;
                if compressed.index.is_some() {
                    self.block_ready.wait(&self.streams.index)?;
                }
            }
            self.plan.enqueue_qkv(context, &mut self.projection)?;
            mark(MARK_QKV, self.origin)?;
            self.qkv_ready.join(self.origin, &self.streams.swa)?;
            {
                let (marks, origin) = (self.marks.as_ref(), self.origin);
                let mut recorded = 0;
                self.plan.enqueue_q_lora_marked(&mut self.projection, &mut |half| {
                    if let Some(marks) = marks {
                        marks.record(Q_LORA_NORM0_END + half.min(1), origin)?;
                    }
                    recorded = half + 1;
                    Ok(())
                })?;
                if let (Some(marks), 1) = (marks, recorded) {
                    marks.record(Q_LORA_NORM1_END, origin)?;
                }
            }
            mark(MARK_Q_LORA, self.origin)?;

            if let Some(compressed) = &mut self.compressed {
                if let Some(index) = &mut compressed.index {
                    let index_stream = &self.streams.index;
                    index.cache_ready.record(index_stream)?;
                    index.cache_ready.wait(&self.streams.index_query)?;
                    index.cache_ready.wait(&self.streams.index_weights)?;
                    self.q_lora_ready
                        .join(self.origin, &self.streams.index_query)?;
                    let compressor = self.attention.b32_compressor(ProCompressRole::Indexer)?;
                    // R2 E-10: one projection over both lanes, then the per-lane compressions.
                    let single = halves > 1 && self.streams.index_projection.rows() == self.projection.hidden_all().rows;
                    if single {
                        compressor.enqueue_joined_b32(
                            &self.streams.index_projection,
                            &self.projection.hidden_all(),
                            &mut view(&index.joined, 0..halves),
                            index_stream,
                        )?;
                    }
                    for (half, (scratch, metadata)) in compressed.scratch.iter_mut().zip(compression).enumerate() {
                        let mut joined = view(&index.joined, half..half + 1);
                        if !single {
                            compressor.enqueue_joined_b32(
                                &self.streams.index_projection,
                                &self.projection.hidden_half(half),
                                &mut joined,
                                index_stream,
                            )?;
                        }
                        layer.enqueue_c4_b32_compression(
                            packed,
                            &self.streams.reduce,
                            metadata,
                            scratch,
                            compressor,
                            &joined,
                            ProCompressRole::Indexer,
                            index_stream.raw(),
                            self.metadata.geometry(),
                        )?;
                    }
                    if let Some(marks) = &self.marks {
                        marks.record(INDEX_COMPRESS_END, index_stream)?;
                    }
                    if halves > 1 && self.streams.weights_projection.rows() == self.projection.hidden_all().rows {
                        self.attention.enqueue_b32_index_weights(
                            &self.streams.weights_projection,
                            &self.projection.hidden_all(),
                            &mut view(&index.weights, 0..halves),
                            &self.streams.index_weights,
                        )?;
                    } else {
                        for half in 0..halves {
                            self.attention.enqueue_b32_index_weights(
                                &self.streams.weights_projection,
                                &self.projection.hidden_half(half),
                                &mut view(&index.weights, half..half + 1),
                                &self.streams.index_weights,
                            )?;
                        }
                    }
                    if let Some(marks) = &self.marks {
                        marks.record(INDEX_WEIGHTS_END, &self.streams.index_weights)?;
                    }
                    index
                        .weights_ready
                        .join(&self.streams.index_weights, &self.streams.index_query)?;
                    if let Some(marks) = &self.marks {
                        marks.record(INDEX_QUERY_START, &self.streams.index_query)?;
                    }
                    self.plan.enqueue_index_query(
                        context,
                        &mut self.projection,
                        self.streams.index_query.raw(),
                    )?;
                    if let Some(marks) = &self.marks {
                        marks.record(INDEX_QUERY_GEMM_END, &self.streams.index_query)?;
                    }
                    // The fused index query follows its GEMM and BF16 weights.
                    for half in 0..halves {
                        layer.enqueue_c4_graph_query(self.streams.index_query.raw(), self.c4_tag + half as u8)?;
                    }
                    if let Some(marks) = &self.marks {
                        marks.record(INDEX_FUSED_QUERY_END, &self.streams.index_query)?;
                    }
                    index
                        .query_ready
                        .join(&self.streams.index_query, index_stream)?;
                    // R2 E-15: both compressions and the query precede this point on the
                    // index stream; the draft lane's TopK chain forks to its own stream.
                    let parallel = halves > 1 && self.streams.index_b.is_some();
                    if parallel {
                        index.lane_fork.join(index_stream, self.streams.lane_score(1))?;
                    }
                    for half in 0..halves {
                        layer.enqueue_c4_graph_topk(self.streams.lane_score(half).raw(), self.c4_tag + half as u8)?;
                    }
                    if parallel {
                        index.lane_done.join(self.streams.lane_score(1), index_stream)?;
                    }
                    // Marks precede the join event so the origin joins them.
                    if let Some(marks) = &self.marks {
                        marks.record(INDEX_END, index_stream)?;
                    }
                    index.complete.record(index_stream)?;
                }
            }
            self.metadata.enqueue_swa(
                packed,
                layer,
                self.projection.swa_tail(),
                self.streams.swa.raw(),
            )?;
            mark(SWA_END, &self.streams.swa)?;
            self.swa_complete.record(&self.streams.swa)?;
            if let Some(compressed) = &mut self.compressed {
                let compressor = self.attention.b32_compressor(ProCompressRole::Attention)?;
                if halves > 1 && self.streams.main_projection.rows() == self.projection.hidden_all().rows {
                    compressor.enqueue_joined_b32(
                        &self.streams.main_projection,
                        &self.projection.hidden_all(),
                        &mut view(&compressed.main, 0..halves),
                        &self.streams.compressor,
                    )?;
                } else {
                    for half in 0..halves {
                        compressor.enqueue_joined_b32(
                            &self.streams.main_projection,
                            &self.projection.hidden_half(half),
                            &mut view(&compressed.main, half..half + 1),
                            &self.streams.compressor,
                        )?;
                    }
                }
                for (half, (scratch, metadata)) in compressed.scratch.iter_mut().zip(compression).enumerate() {
                    let main = view(&compressed.main, half..half + 1);
                    match self.role {
                        Compression::C4 => layer.enqueue_c4_b32_compression(
                            packed,
                            &self.streams.reduce,
                            metadata,
                            scratch,
                            compressor,
                            &main,
                            ProCompressRole::Attention,
                            self.streams.compressor.raw(),
                            self.metadata.geometry(),
                        )?,
                        Compression::C128 => layer.enqueue_c128_b32_compression(
                            packed,
                            &self.streams.reduce,
                            metadata,
                            scratch,
                            compressor,
                            &main,
                            self.streams.compressor.raw(),
                            self.metadata.geometry(),
                        )?,
                        Compression::None => unreachable!("compressors require a compressed role"),
                    }
                }
                if let Some(marks) = &self.marks {
                    marks.record(COMPRESSOR_END, &self.streams.compressor)?;
                }
                compressed.complete.record(&self.streams.compressor)?;
            }
            self.metadata_ready.wait(self.origin)?;
            self.plan.enqueue_query(
                context,
                packed,
                self.metadata.positions(),
                &mut self.projection,
            )?;
            mark(MARK_QUERY, self.origin)?;
            self.swa_complete.wait(self.origin)?;
            if let Some(compressed) = &self.compressed {
                compressed.complete.wait(self.origin)?;
                if let Some(index) = &compressed.index {
                    index.complete.wait(self.origin)?;
                }
            }
        }
        mark(MARK_JOIN, self.origin)?;
        Ok(())
    }

    /// # Safety
    /// These are the fixed leading mHC buffers for this capture. The
    /// original packed residual and projection must outlive the graph.
    pub(super) unsafe fn bind_mhc_gates(
        &self,
        residual: &ProBf16Activation,
    ) -> Result<super::super::pro_mhc_post_pre_b32::PostInputs<'a>> {
        unsafe { self.plan.resident_mhc_gates(residual, &self.projection) }
    }

    pub(super) fn fused_mhc_destinations<'step>(
        &'step mut self,
        residual: &'step mut ProBf16Activation,
    ) -> Result<super::super::pro_mhc_post_pre_b32::Destinations<'step>> {
        self.projection.fused_mhc_destinations(residual)
    }

    /// R2 D-4a-3: the leading-mHC gates of one 32-row lane of this 64-row
    /// verify attention's bound input residual.
    ///
    /// # Safety
    /// As [`Self::bind_mhc_gates`].
    pub(super) unsafe fn bind_mhc_gates_lane(
        &self,
        residual: &ProBf16Activation,
        lane: usize,
    ) -> Result<super::super::pro_mhc_post_pre_b32::PostInputs<'a>> {
        unsafe { self.plan.resident_mhc_gates_lane(residual, &self.projection, lane) }
    }

    /// R2 D-4a-3: the two lanes' previous-layer post/pre destinations.
    pub(super) fn fused_mhc_destinations_lanes<'step>(
        &'step mut self,
        residuals: [&'step mut ProBf16Activation; 2],
    ) -> Result<[super::super::pro_mhc_post_pre_b32::Destinations<'step>; 2]> {
        self.projection.fused_mhc_destinations_lanes(residuals)
    }

    /// R2 D-4a-3: [`Self::enqueue_output`] of the 64-row verify attention:
    /// one output projection into `branch`, then both lanes' post/pre.
    ///
    /// # Safety
    /// As [`Self::enqueue_output`]; the lanes' branches are the halves of `branch`.
    pub(super) unsafe fn enqueue_output_lanes(
        &mut self,
        context: &ProDeepGemmContext,
        packed: &ProPackedAttentionRank,
        output: &mut crate::real::ProB32AttentionOutput,
        branch: &mut DeviceBuf,
        lanes: [&mut super::super::pro_mhc_post_pre_b32::ProMhcPostPreB32<'_>; 2],
    ) -> Result<()> {
        use crate::real::ProB32AttentionOutputInputs;
        // R2 E-16: a borrowed FlashMLA output serves only the enqueue right after it.
        let mut borrowed = self.borrowed_attended.take();
        let inputs = ProB32AttentionOutputInputs {
            context,
            packed,
            rope: self.plan.rope(),
            attended: match borrowed.as_mut() {
                Some(borrowed) => borrowed,
                None => &mut self.attended,
            },
            positions: self.metadata.positions(),
        };
        let (marks, origin) = (&self.marks, self.origin);
        let mark = |stage: usize| -> Result<()> {
            match marks {
                Some(marks) => marks.record(MARK_OUTPUT + stage, origin),
                None => Ok(()),
            }
        };
        unsafe { output.enqueue_with_mhc_lanes(self.attention, inputs, branch, lanes, self.origin, &mark) }
    }

    /// # Safety
    /// The preceding FlashMLA enqueue wrote this layer's registered
    /// output on the origin stream. Retain output, mHC and FFN owners.
    pub(super) unsafe fn enqueue_output<'step>(
        &mut self,
        context: &ProDeepGemmContext,
        packed: &ProPackedAttentionRank,
        output: &mut crate::real::ProB32AttentionOutput,
        mhc: &'step mut super::super::pro_mhc_post_pre_b32::ProMhcPostPreB32<'_>,
    ) -> Result<super::super::pro_mhc_post_pre_b32::FfnInputs<'step>> {
        use crate::real::ProB32AttentionOutputInputs;
        // R2 E-16: a borrowed FlashMLA output serves only the enqueue right after it.
        let mut borrowed = self.borrowed_attended.take();
        let inputs = ProB32AttentionOutputInputs {
            context,
            packed,
            rope: self.plan.rope(),
            attended: match borrowed.as_mut() {
                Some(borrowed) => borrowed,
                None => &mut self.attended,
            },
            positions: self.metadata.positions(),
        };
        let (marks, origin) = (&self.marks, self.origin);
        let mark = |stage: usize| -> Result<()> {
            match marks {
                Some(marks) => marks.record(MARK_OUTPUT + stage, origin),
                None => Ok(()),
            }
        };
        unsafe { output.enqueue_with_mhc(self.attention, inputs, mhc, self.origin, &mark) }
    }

    pub(super) fn compression(&self) -> Compression {
        self.role
    }

    pub(super) fn has_c4(&self) -> bool {
        self.role == Compression::C4
    }

    pub(super) fn attended(&self) -> &DeviceBuf {
        &self.attended
    }

    /// # Safety
    /// Drain this step and destroy any capturing graph before release.
    pub(super) unsafe fn release_index(&self, layer: &mut ProPackedAttentionLayer) -> Result<()> {
        if self
            .compressed
            .as_ref()
            .is_some_and(|value| value.index.is_some())
        {
            for half in 0..self.halves {
                unsafe {
                    layer.release_c4_graph_score_split(
                        self.origin,
                        &self.streams.index_query,
                        self.streams.lane_score(half),
                        self.c4_tag + half as u8,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn halves(&self) -> usize {
        self.halves
    }

    /// # Safety
    /// The bound views must reference this owner and layer. Use the exact
    /// same operators, and keep the step reservation live during restore.
    pub(super) unsafe fn warm_decode(
        &mut self,
        context: &ProDeepGemmContext,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        compression: &ProB32CompressMetadata,
        binding: &(DecodeLayout, RawBuffers),
        pages: &PagedKv,
        step: crate::pro_schedule::StepId,
    ) -> Result<()> {
        self.origin.require_outside_capture()?;
        self.drain();
        let snapshot = unsafe { layer.save_b32_warm_cache(pages, step)? };
        let launch = (|| -> Result<()> {
            let stream = self.origin.raw();
            unsafe {
                self.enqueue_prepare(context, packed, layer, compression, stream, true)?;
                packed.flash_for(self.metadata.geometry())?.decode_prebound_on_stream(
                    &binding.0,
                    &binding.1,
                    self.owner.device,
                    stream,
                )
            }
        })();
        self.drain();
        unsafe { layer.restore_b32_warm_cache(&snapshot, step)? };
        launch?;
        self.verify_status(&mut |buffer, offset, bytes| Ok(buffer.read(offset, bytes)?))
    }

    /// # Safety
    /// Do not replay until the step was staged. The caller destroys the graph
    /// before freeing every cache, view and stream passed during capture.
    pub(super) unsafe fn enqueue_capture(
        &mut self,
        context: &ProDeepGemmContext,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        compression: &ProB32CompressMetadata,
        capture: &mut BlockDecodeCapture<'_>,
        graph_layer: usize,
        leading_mhc: bool,
    ) -> Result<()> {
        unsafe { self.enqueue_capture_lanes(context, packed, layer, &[compression], capture, graph_layer, leading_mhc) }
    }

    /// [`Self::enqueue_capture`] with one compressor metadata per half.
    ///
    /// # Safety
    /// As [`Self::enqueue_capture`].
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn enqueue_capture_lanes(
        &mut self,
        context: &ProDeepGemmContext,
        packed: &ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        compression: &[&ProB32CompressMetadata],
        capture: &mut BlockDecodeCapture<'_>,
        graph_layer: usize,
        leading_mhc: bool,
    ) -> Result<()> {
        unsafe { self.enqueue_prepare_lanes(context, packed, layer, compression, capture.stream(), leading_mhc)? };
        if decode_borrowed_output() {
            let output = capture.enqueue_decode_borrowed(graph_layer)?;
            self.borrowed_attended = Some(DeviceBuf::from_dev_ptr(output.cast_mut(), self.attended.bytes()));
            return Ok(());
        }
        capture.enqueue_decode(graph_layer)
    }

    /// Drain every origin and producer stream before accepting or dropping
    /// this step, including a partly enqueued eager preparation.
    pub(super) fn drain(&self) {
        let mut streams = vec![self.origin, &self.streams.swa];
        if let Some(compressed) = &self.compressed {
            streams.push(&self.streams.compressor);
            if compressed.index.is_some() {
                streams.extend([
                    &self.streams.index,
                    &self.streams.index_query,
                    &self.streams.index_weights,
                ]);
                streams.extend(self.streams.index_b.as_ref());
            }
        }
        for stream in streams {
            if let Err(error) = stream.synchronize() {
                eprintln!("B32 attention graph stream could not drain: {error}");
                std::process::abort();
            }
        }
    }

    pub(super) fn pooled_c4_index(&self) -> Option<&DeviceBuf> {
        self.compressed.as_ref()
            .filter(|value| value.index.is_some())
            .and_then(|value| value.scratch.first())
            .map(ProB32CompressStep::index_pooled)
    }

    pub(super) fn snapshot_c4_index(&self) -> Result<Option<DeviceBuf>> {
        let Some(pooled) = self.pooled_c4_index() else { return Ok(None) };
        let bytes = pooled.bytes();
        let mut copy = allocate(&self.owner, bytes)?;
        ig_kernels::copy_d2d(&mut copy, 0, pooled, 0, bytes)?;
        Ok(Some(copy))
    }

    pub(super) fn verify_status(
        &self, read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.metadata.verify_status(read)?;
        self.plan.verify_quantized(read)
    }

    pub(super) fn packed_metadata(&self) -> &ProB32PackedMetadata {
        &self.metadata
    }

    /// R2 D-5 O-4: bind this 64-row C4 attention's scores to `shared`
    /// instead of host-staged metadata; its FlashMLA C4 lengths become the
    /// shared sparse lengths. Call after [`Self::bind`], before
    /// [`Self::bind_index`] and any decode binding.
    pub(super) fn use_shared_c4(&mut self, shared: SharedC4<'_>) -> Result<()> {
        let rows = 2 * 32;
        let table_words = self.c4_table_words();
        let view = |buffer: &DeviceBuf| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes());
        let topk = self.compressed.as_mut().and_then(|value| value.index.as_mut()).and_then(|index| index.topk.as_mut());
        let Some((_, lengths)) = topk else {
            return Err("Pro verify shared C4 metadata needs a 64-row C4 attention".into());
        };
        if self.halves != 2 || self.shared_c4.is_some() || shared.positions.bytes() != rows * 8
            || shared.live.bytes() != rows * 4 || shared.lengths.bytes() != rows * 4
            || shared.table.bytes() != rows * table_words * 4
            || lengths.bytes() != shared.lengths.bytes()
        {
            return Err("Pro verify shared C4 metadata geometry differs".into());
        }
        *lengths = view(shared.lengths);
        self.shared_c4 = Some([view(shared.positions), view(shared.live), view(shared.table)]);
        Ok(())
    }

    /// The C4 page table width of this attention's instance (37 short, 4,096 long).
    fn c4_table_words(&self) -> usize {
        match self.metadata.geometry() {
            AttentionGeometry::Short => super::super::pro_packed_attention::C4_TABLE,
            AttentionGeometry::Long => crate::pro_geometry::LONG_TABLE_PAGES,
        }
    }

    /// R2 D-5 O-4b: this 64-row C4 attention's FlashMLA C4 lengths.
    pub(super) fn c4_lengths(&self) -> Option<&DeviceBuf> {
        self.compressed.as_ref().and_then(|value| value.index.as_ref()).and_then(|index| index.topk.as_ref())
            .map(|(_, lengths)| lengths)
    }

    /// R2 D-5 O-2c: read the verify graph's shared core metadata.
    ///
    /// # Safety
    /// As [`ProB32PackedMetadata::adopt_core`].
    pub(super) unsafe fn adopt_core_metadata(&mut self, outputs: [&DeviceBuf; 6]) -> Result<()> {
        unsafe { self.metadata.adopt_core(outputs) }
    }
}

/// R2 E-7e: see `AttentionStreams::allocate`.
fn index_stream_priority() -> bool {
    static PRIORITY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| std::env::var("IG_PRO_INDEX_STREAM_PRIORITY").as_deref() == Ok("1"))
}
