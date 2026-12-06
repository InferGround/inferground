//! One parent capture for the fixed 32-row Pro decode cohort.
#![allow(dead_code)]

use super::{
    b32_attention_graph::{self, AttentionStreams, B32Attention, B32AttentionCapture},
    b32_input::{B32FutureTokens, B32Input},
    b32_overlap_device::B32OverlapReadback,
    tp_head::sampling::{B32TailSampler, RESULT_BYTES},
    tp_head::terminal::{B32Terminal, B32TerminalDevicePlan},
    *,
};
use crate::real::{
    pro_block_attention::b32_projection::PreparedArtifacts,
    pro_block_ffn::{BorrowedFfnTail, CaptureFork, ProMhcB32TailWorkspace},
    pro_flashmla_v4_bridge::{RawBuffers, ResidentFlashMlaV4Graph},
    pro_mhc_post_pre_b32::{Artifacts, B32PostPrePlan, ProMhcPostPreB32},
    pro_packed_attention::{AttentionGeometry, ProB32CompressMetadata, ProPackedFullQuery},
    pro_routing::ProB32ScoreModule,
    ProB32AttentionOutput, ProPackedArtifact, ProPackedAttentionLayer, ProPackedAttentionRank,
};
use crate::{
    pro_flashmla_v4::{Compression, DecodeLayout},
    pro_overlap::DecodeFuture,
    pro_paged_kv::PagedKv,
    pro_schedule::{Phase, RankLocalStepPlan, StepId, DECODE_GRAPH_BUCKETS, DP_OWNERS},
};
use ig_kernels::{CopySeg, SideStream, XEvent, XTimeEvent};

#[path = "pro_model_b32_verify_graph.rs"]
mod verify_graph;
pub(super) use verify_graph::{
    host_accept, GRAPH_LAUNCH_NS, verify_graph_enabled, verify_plan_eligible, B32VerifyBucket, DeviceStateReplay, NextnReplay,
};

pub use crate::real::pro_block_attention::b32_projection::Artifacts as B32GraphProjectionAssets;
pub use crate::real::pro_mhc_post_pre_b32::Artifacts as B32GraphMhcAssets;

pub struct B32LowerGraphAssets<'a> {
    pub post_pre_tile2: ProPackedArtifact<'a>,
    pub score_m1: ProPackedArtifact<'a>,
    pub score_m16_aligned: ProPackedArtifact<'a>,
    pub score_unaligned: ProPackedArtifact<'a>,
}

pub struct B32GraphAssets<'a> {
    pub projection: B32GraphProjectionAssets<'a>,
    pub compressor_projection: ProPackedArtifact<'a>,
    pub compressor_reduce: ProPackedArtifact<'a>,
    pub mhc: B32GraphMhcAssets<'a>,
    pub score_bridge: ProPackedArtifact<'a>,
    pub score_cubin: ProPackedArtifact<'a>,
    pub terminal_bridge: ProPackedArtifact<'a>,
    pub terminal_mhc: ProPackedArtifact<'a>,
    pub terminal_rms: ProPackedArtifact<'a>,
    pub lower: Option<B32LowerGraphAssets<'a>>,
}

impl B32GraphAssets<'_> {
    fn identity(&self) -> Vec<(std::path::PathBuf, String)> {
        let p = &self.projection;
        let m = &self.mhc;
        [
            p.mhc_bridge, p.mhc_norm, p.mhc_cubin, p.tvm_runtime, p.tvm_ffi,
            self.compressor_projection, self.compressor_reduce,
            m.bridge, m.tvm_runtime, m.post_pre, m.learned_norm,
            self.score_bridge, self.score_cubin,
            self.terminal_bridge, self.terminal_mhc, self.terminal_rms, p.q_lora_cubin,
        ]
        .into_iter()
        .chain(self.lower.iter().flat_map(|low| [
            low.post_pre_tile2, low.score_m1, low.score_m16_aligned, low.score_unaligned,
        ]))
        .map(|asset| (asset.path.to_owned(), asset.sha256.to_owned()))
        .collect()
    }
}

/// Paged compressor state (`paged_compressor_state`): the eager appends launch the
/// prefill reducers of the same pinned library the graphs' decode reducers
/// come from; bind them once, at the first graph capture.
pub(super) fn bind_compress_prefill(layers: &mut [ProPackedAttentionLayer], assets: &B32GraphAssets<'_>) -> Result<()> {
    if crate::real::pro_compressor::paged_compressor_state() && layers.iter().any(|layer| !layer.has_compress_prefill()) {
        let runtime = Rc::new(crate::real::pro_packed_attention::ProCompressPrefillRuntime::load(assets.compressor_reduce)?);
        for layer in layers {
            layer.bind_compress_prefill(&runtime)?;
        }
    }
    Ok(())
}

pub(super) fn full_b32_layer_roles(ratios: &[u32]) -> Result<Vec<Compression>> {
    if ratios.len() != crate::PRO_LAYERS {
        return Err("Pro B32 graph requires the 61 main layer roles".into());
    }
    ratios.iter().map(|ratio| match ratio {
        4 => Ok(Compression::C4),
        128 => Ok(Compression::C128),
        _ => Err("Pro B32 graph requires a C4 or C128 main layer".into()),
    }).collect()
}

/// Whether the startup capture adds the long verify graph: the long region is open on this
/// page book (its arena extends past the short region).
fn long_graph_requested(pages: &PagedKv) -> Result<bool> {
    use crate::pro_paged_kv::CachePool;
    Ok(pages.arena_layout(CachePool::C4).pages > pages.layout(CachePool::C4).pages)
}

#[derive(Clone, Copy)]
enum B32CaptureInput<'a> {
    Dispatched(&'a RankLocalStepPlan),
    Startup(StepId),
}

impl B32CaptureInput<'_> {
    fn step(self) -> StepId {
        match self {
            Self::Dispatched(plan) => plan.id,
            Self::Startup(step) => step,
        }
    }
}

/// The geometry of a step plan: long when any owner's span ends past the short context. Every
/// worker sees the same plan, so all eight owners decide alike.
pub(in crate::real) fn plan_geometry(plan: &RankLocalStepPlan) -> AttentionGeometry {
    let long = plan.ranks.iter().flat_map(|batch| &batch.sequences)
        .any(|span| span.positions.end > crate::pro_geometry::SHORT_MAX_CONTEXT);
    if long { AttentionGeometry::Long } else { AttentionGeometry::Short }
}

/// The vote's geometry fields of a plan of `geometry`: the context and the compressed page
/// table words its graph is built for (the short ones are today's).
pub(in crate::real) fn vote_geometry(geometry: AttentionGeometry) -> (usize, usize) {
    match geometry {
        AttentionGeometry::Short => (crate::pro_geometry::SHORT_MAX_CONTEXT, crate::pro_geometry::SHORT_TABLE_PAGES),
        AttentionGeometry::Long => (crate::pro_geometry::LONG_MAX_CONTEXT, crate::pro_geometry::LONG_TABLE_PAGES),
    }
}

impl ProModel {
    /// The context of a plan's geometry: the configured (short) context, or the long one.
    pub(super) fn geometry_context(&self, geometry: AttentionGeometry) -> usize {
        match geometry {
            AttentionGeometry::Short => self.max_context,
            AttentionGeometry::Long => crate::pro_geometry::LONG_MAX_CONTEXT,
        }
    }

    /// The resident verify graph of `geometry`.
    pub(super) fn verify_bucket(&self, geometry: AttentionGeometry) -> Option<&B32VerifyBucket> {
        match geometry {
            AttentionGeometry::Short => self.b32_verify_bucket.as_ref(),
            AttentionGeometry::Long => self.b32_verify_bucket_long.as_ref(),
        }
    }

    pub(super) fn verify_bucket_slot(&mut self, geometry: AttentionGeometry) -> &mut Option<B32VerifyBucket> {
        match geometry {
            AttentionGeometry::Short => &mut self.b32_verify_bucket,
            AttentionGeometry::Long => &mut self.b32_verify_bucket_long,
        }
    }

    pub(super) fn live_decode_bucket(&self, plan: &RankLocalStepPlan) -> Option<usize> {
        if self.b32_verify_bucket.is_some() {
            // A long plan decodes through the long verify graph only.
            let geometry = plan_geometry(plan);
            return (self.verify_bucket(geometry).is_some()
                && verify_graph::verify_plan_eligible(plan, self.geometry_context(geometry))).then_some(32);
        }
        // Device sampling: the plain decode graphs draw no sampled span (the
        // coordinator's `padded_decode_bucket` runs such a step eager).
        if plan.ranks.iter().any(crate::pro_schedule::RankBatch::has_sampling) {
            return None;
        }
        let rows = plan.decode_graph_bucket(self.max_context)?;
        (rows == 32 || self.b32_live_buckets.iter().any(|bucket| bucket.physical_rows() == rows))
            .then_some(rows)
    }

    /// Run a bounded aligned B32 witness under the live packed worker.
    /// The caller owns the scheduler transaction and gives every peer the
    /// same dispatched step. This entry does not provide mixed/eager fallback.
    pub(super) fn with_b32_graph_witness<T>(
        &mut self,
        pages: &mut PagedKv,
        plan: &RankLocalStepPlan,
        assets: B32GraphAssets<'_>,
        live: bool,
        use_graph: impl FnOnce(&mut B32Graph<'_>, &mut PagedKv) -> Result<T>,
    ) -> Result<T> {
        self.owner.check()?;
        let padded = live && pages.b32_padding_swa_page().is_some();
        let rows = if padded {
            self.live_decode_bucket(plan)
        } else {
            plan.full_decode_b32(self.max_context).then_some(32)
        }.ok_or("Pro FULL witness requires its reserved physical decode bucket")?;
        if self.max_context != 9472
            || (!live && plan.ranks.iter().flat_map(|batch| &batch.sequences)
                .any(|span| span.positions.start != crate::pro_schedule::FULL_PREFILL_PROMPT))
        {
            return Err("Pro B32 witness requires the aligned first decode on all owners".into());
        }
        if self.b32_live_buckets.iter().any(|bucket| !bucket.episode.parked) {
            return Err("Pro FULL graph switch requires all shared owners drained and parked".into());
        }
        let bucket = if padded {
            self.b32_live_buckets.iter().position(|bucket| bucket.physical_rows() == rows)
                .map(|index| self.b32_live_buckets.swap_remove(index))
        } else {
            None
        };
        let resumed = bucket.is_some();
        let mut bucket = match bucket {
            Some(bucket) => bucket,
            None => self.capture_b32_bucket(pages, B32CaptureInput::Dispatched(plan), &assets, live, padded, rows)?,
        };
        let result = (|| {
            let backend = self.packed_backend.as_mut()
                .ok_or("Pro B32 graph needs the packed attention owner")?;
            let head = self.tp_head.as_mut().ok_or("Pro B32 graph needs the TP8 head")?;
            let mut graph = B32Graph {
                bucket: &mut bucket,
                packed: &backend.runtime,
                cache: &mut backend.layers,
                head,
                rank: self.rank,
            };
            if resumed {
                graph.resume(pages, plan, &assets)?;
            }
            use_graph(&mut graph, pages)
        })();
        if padded && result.is_ok() {
            bucket.streams.drain(&bucket.origin);
            self.b32_live_buckets.push(bucket);
        } else {
            bucket.destroy(&mut self.packed_backend.as_mut()
                .ok_or("Pro B32 graph packed owner disappeared")?.layers)?;
        }
        result
    }

    /// R2 D-3: the MTP verify graph replaces the B32 buckets.
    pub fn verify_graph_resident(&self) -> bool {
        self.b32_verify_bucket.is_some()
    }

    /// Whether the long verify graph is resident (the long region is open and its startup
    /// capture succeeded). On a long plan a worker votes the long geometry only then.
    pub fn long_verify_graph_resident(&self) -> bool {
        self.b32_verify_bucket_long.is_some()
    }

    pub fn resident_decode_capture_buckets(&self) -> Vec<usize> {
        if self.b32_verify_bucket.is_some() {
            return vec![32];
        }
        let mut sizes: Vec<_> = self.b32_live_buckets.iter().map(B32GraphBucket::physical_rows).collect();
        sizes.sort_unstable();
        sizes
    }

    pub fn resident_b32_capture_step(&self) -> Option<StepId> {
        if let Some(bucket) = &self.b32_verify_bucket {
            return Some(bucket.captured);
        }
        self.b32_live_buckets.iter().find(|bucket| bucket.physical_rows() == 32)
            .map(|bucket| bucket.captured)
    }

    pub(super) fn park_b32_live_graph(&mut self, step: StepId) -> Result<()> {
        let Some(bucket) = self.b32_live_buckets.iter_mut().find(|bucket| !bucket.episode.parked) else { return Ok(()) };
        let backend = self.packed_backend.as_mut().ok_or("Pro B32 graph packed owner disappeared")?;
        bucket.park(step, &mut backend.layers)
    }

    pub(super) fn discard_b32_live_graph(&mut self) -> Result<()> {
        while let Some(bucket) = self.b32_live_buckets.pop() {
            bucket.destroy(&mut self.packed_backend.as_mut()
                .ok_or("Pro B32 graph packed owner disappeared")?.layers)?;
        }
        for geometry in [AttentionGeometry::Long, AttentionGeometry::Short] {
            if let Some(bucket) = self.verify_bucket_slot(geometry).take() {
                bucket.destroy(&mut self.packed_backend.as_mut()
                    .ok_or("Pro B32 graph packed owner disappeared")?.layers)?;
            }
        }
        Ok(())
    }

    /// Pre-capture the qualified physical bucket on non-writing dummy lanes.
    /// Ordinal zero is a capture identity and is never a scheduler step.
    pub(super) fn capture_empty_b32_graph(
        &mut self, pages: &PagedKv, step: StepId, assets: &B32GraphAssets<'_>,
    ) -> Result<()> {
        self.owner.check()?;
        if !self.b32_live_buckets.is_empty() || step.epoch != self.epoch || step.ordinal != 0
            || pages.config().owner != self.rank.rank() || pages.b32_padding_swa_page().is_none()
        {
            return Err("Pro B32 dummy capture requires a fresh padded slot epoch".into());
        }
        let buckets: &[usize] = if assets.lower.is_some() { &DECODE_GRAPH_BUCKETS } else { &[32] };
        // R2 D-3b-1: capture the MTP verify graph once, report its cost, then
        // release it before the B32 buckets (serving is unchanged).
        if std::env::var("IG_PRO_VERIFY_GRAPH").as_deref() == Ok("probe") {
            let (free_before, _) = ig_kernels::mem_info(self.owner.device)?;
            let started = std::time::Instant::now();
            let bucket = self.capture_verify_bucket(pages, step, assets, AttentionGeometry::Short);
            let seconds = started.elapsed().as_secs_f64();
            let (free_after, _) = ig_kernels::mem_info(self.owner.device)?;
            let report = |status: &str| eprintln!("PRO_VERIFY_GRAPH {}", json!({
                "rank": self.rank.rank(), "status": status, "capture_seconds": seconds,
                "free_before": free_before, "free_after": free_after,
                "bytes": free_before.saturating_sub(free_after),
            }));
            match bucket {
                Ok(bucket) => {
                    report("captured");
                    let backend = self.packed_backend.as_mut().ok_or("Pro FULL graph packed owner disappeared")?;
                    bucket.destroy(&mut backend.layers)?;
                }
                Err(error) => {
                    report(&error.to_string());
                    return Err(error);
                }
            }
        }
        // R2 D-3b: the MTP verify graph replaces every B32 bucket. With the long region open
        // the long verify graph follows the short one (each parked before the next binds).
        if verify_graph_enabled() {
            let mut geometries = vec![AttentionGeometry::Short];
            if long_graph_requested(pages)? {
                geometries.push(AttentionGeometry::Long);
            }
            for geometry in geometries {
                let (free_before, _) = ig_kernels::mem_info(self.owner.device)?;
                let started = std::time::Instant::now();
                let mut bucket = match self.capture_verify_bucket(pages, step, assets, geometry) {
                    Ok(bucket) => bucket,
                    Err(error) => {
                        self.discard_b32_live_graph()?;
                        return Err(error);
                    }
                };
                let backend = self.packed_backend.as_mut().ok_or("Pro FULL graph packed owner disappeared")?;
                bucket.streams_drain();
                if let Err(error) = bucket.park(step, &mut backend.layers) {
                    bucket.destroy(&mut backend.layers)?;
                    self.discard_b32_live_graph()?;
                    return Err(error);
                }
                if geometry == AttentionGeometry::Long {
                    let (free_after, _) = ig_kernels::mem_info(self.owner.device)?;
                    eprintln!("PRO_LONG_VERIFY_GRAPH {}", json!({
                        "rank": self.rank.rank(), "capture_seconds": started.elapsed().as_secs_f64(),
                        "bytes": free_before.saturating_sub(free_after),
                    }));
                }
                *self.verify_bucket_slot(geometry) = Some(bucket);
            }
            return Ok(());
        }
        let captured = (|| {
            for &rows in buckets.iter().rev() {
                let mut bucket = self.capture_b32_bucket(
                    pages, B32CaptureInput::Startup(step), assets, true, true, rows,
                )?;
                bucket.streams.drain(&bucket.origin);
                let backend = self.packed_backend.as_mut().ok_or("Pro FULL graph packed owner disappeared")?;
                if let Err(error) = bucket.park(step, &mut backend.layers) {
                    bucket.destroy(&mut backend.layers)?;
                    return Err(error);
                }
                self.b32_live_buckets.push(bucket);
            }
            Ok(())
        })();
        if captured.is_err() {
            self.discard_b32_live_graph()?;
        }
        captured
    }

    fn capture_b32_bucket(
        &mut self,
        pages: &PagedKv,
        capture: B32CaptureInput<'_>,
        assets: &B32GraphAssets<'_>,
        live: bool,
        padded: bool,
        rows: usize,
    ) -> Result<B32GraphBucket> {
        let mut mhc = assets.mhc;
        let mut score_cubin = assets.score_cubin;
        if rows != 32 {
            let lower = assets.lower.as_ref().ok_or("Pro lower graph assets are absent")?;
            if rows < 8 {
                mhc.post_pre = lower.post_pre_tile2;
            }
            score_cubin = match rows {
                1 => lower.score_m1,
                16 => lower.score_m16_aligned,
                _ => lower.score_unaligned,
            };
        }
        let startup = matches!(capture, B32CaptureInput::Startup(_));
        let backend = self.packed_backend.as_mut().filter(|backend| {
            if startup {
                backend.graph_raw_tracking && !backend.graph_raw_state
            } else {
                backend.graph_raw_state && (!live || backend.graph_raw_tracking)
            }
        })
            .ok_or("Pro B32 witness needs the prefilled compressor rings")?;
        bind_compress_prefill(&mut backend.layers, assets)?;
        let query = backend
            .full_prefill
            .as_ref()
            .ok_or("Pro B32 graph needs the official prefill rotary owner")?
            .query_for_b32();
        let experts = self
            .packed_experts
            .as_mut()
            .ok_or("Pro B32 graph needs MegaMoE")?;
        let head = self
            .tp_head
            .as_mut()
            .ok_or("Pro B32 graph needs the TP8 head")?;
        ig_kernels::pro_native_ops::pro_head_warm((rows * DP_OWNERS) as u32)?;
        let origin = Rc::new(SideStream::new()?);
        let streams = AttentionStreams::allocate(
            &self.owner,
            assets.compressor_projection,
            assets.compressor_reduce,
            rows,
            rows,
        )?;
        let score = ProB32ScoreModule::load_rows(
            self.owner.device,
            0,
            assets.score_bridge,
            score_cubin,
            rows,
        )?;
        let fork = (experts.mode() == ProMegaMoeMode::W4A4)
            .then(CaptureFork::new)
            .transpose()?;
        let projection = assets.projection.verify()?;
        let mut input = B32Input::new_rows(&self.owner, rows)?;
        let mut compression = ProB32CompressMetadata::allocate(&self.owner)?;
        let mut output = ProB32AttentionOutput::allocate_rows(&self.owner, &origin, rows)?;
        let mut terminal = B32Terminal::load(
            &self.owner,
            &self.head_hc,
            &self.head_norm,
            self.rank,
            &origin,
            rows,
            assets.terminal_bridge,
            assets.terminal_mhc,
            assets.terminal_rms,
        )?;
        let sampler = B32TailSampler::new(&self.owner, rows)?;
        let marks = (std::env::var("IG_PRO_B32_PROFILE").as_deref() == Ok("marks")).then(|| {
            (0..2 * self.blocks.len() + 2).map(|_| XTimeEvent::new()).collect::<std::result::Result<Vec<_>, _>>()
        }).transpose()?;
        let future_tokens = padded.then(|| input.bind_future_tokens(sampler.pairs())).transpose()?;
        let barrier_send = zero(&self.owner, 4)?;
        let mut barrier_receive = allocate(&self.owner, DP_OWNERS * 4)?;
        let mut bindings = unsafe {
            B32LayerStorage::bind(
                &self.owner,
                &self.blocks,
                &backend.runtime,
                &mut backend.layers,
                pages,
                &self.source.config.compress_ratios,
                query,
                &projection,
                &streams,
                &origin,
                input.residual(),
                experts,
            )
        }?;
        let residual = input.residual();
        // A view carries the original stable address through setup without
        // borrowing the input owner throughout the capture callback.
        let residual = ProBf16Activation {
            data: DeviceBuf::from_dev_ptr(
                residual.buffer().ptr().cast_mut(),
                residual.buffer().bytes(),
            ),
            rows: residual.rows,
            cols: residual.cols,
            owner: self.owner.child(),
        };
        let result = unsafe {
            bindings.with_bindings(&residual, &self.blocks, &origin, mhc, |layers| {
                let mut ops = B32GraphOps {
                    blocks: &self.blocks,
                    packed: &backend.runtime,
                    context: &self.context,
                    embedding: &self.embedding,
                    stream: &origin,
                    fork: fork.as_ref(),
                    score: &score,
                    layers,
                    cache: &mut backend.layers,
                    input: &mut input,
                    compression: &mut compression,
                    attention_output: &mut output,
                    experts,
                    terminal: &mut terminal,
                    head,
                    transport: &mut self.transport,
                    rank: self.rank,
                    barrier_send: &barrier_send,
                    barrier_receive: &mut barrier_receive,
                    padded,
                    marks: marks.as_deref(),
                };
                let c4_snapshot = padded.then(|| B32C4Snapshot::bind(
                    &self.owner, rows, ops.layers.iter().map(|layer| layer.attention.pooled_c4_index()),
                )).transpose()?;
                let executable = ops.capture(pages, capture, &self.owner, &sampler)?;
                let plans = ops.layers.into_iter().flat_map(|layer| {
                    [Some(layer.attention_to_ffn.into_device_plan()),
                     layer.ffn_to_attention.map(ProMhcPostPreB32::into_device_plan)]
                        .into_iter().flatten()
                }).collect();
                Ok(((executable, c4_snapshot), plans))
            })
        };
        let ((executable, c4_snapshot), mhc_plans, mhc_norms) = match result {
            Ok(value) => value,
            Err(error) => {
                if let Some(fork) = &fork { fork.drain(); }
                unsafe { bindings.release_indexes(&mut backend.layers)? };
                return Err(error);
            }
        };
        let B32LayerStorage { attention, residual, ffn, attention_branch, ffn_branch } = bindings;
        Ok(B32GraphBucket {
            executable,
            _mhc_plans: mhc_plans,
            _mhc_norms: mhc_norms,
            _terminal: terminal.into_device_plan(),
            attention: attention.into_iter().map(B32Attention::into_capture).collect(),
            _residual: residual,
            ffn,
            _attention_branch: attention_branch,
            _ffn_branch: ffn_branch,
            input,
            compression,
            output,
            sampler,
            future_tokens,
            c4_snapshot,
            pending_future: None,
            overlap_wait: None,
            _fork: fork,
            _score: score,
            streams,
            origin,
            assets: assets.identity(),
            padded,
            captured: capture.step(),
            marks,
            profile: [0.0; 4],
            attention_profile: ([[0.0; b32_attention_graph::SEGMENTS]; 2], [0; 2], 0),
            episode: B32GraphEpisode {
                step: capture.step(),
                initial_pending: !startup,
                parked: false,
                poisoned: false,
            },
        })
    }
}

pub(super) struct LayerGraph<'model, 'buffers> {
    pub attention: &'buffers mut B32Attention<'model>,
    pub attention_to_ffn: ProMhcPostPreB32<'buffers>,
    pub ffn: BorrowedFfnTail<'buffers>,
    pub ffn_to_attention: Option<ProMhcPostPreB32<'buffers>>,
}

/// All fixed spans are allocated before the post/pre operators bind to them.
pub(super) struct B32LayerStorage<'model> {
    attention: Vec<B32Attention<'model>>,
    residual: Vec<ProBf16Activation>,
    ffn: Vec<ProMhcB32TailWorkspace>,
    attention_branch: Vec<DeviceBuf>,
    ffn_branch: Vec<DeviceBuf>,
}

impl<'model> B32LayerStorage<'model> {
    /// # Safety
    /// Retain the embedding residual and packed page arenas through graph
    /// destruction. This call runs once, before any of its views are captured.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind(
        owner: &ProOperatorOwner,
        blocks: &'model [Block],
        packed: &'model ProPackedAttentionRank,
        cache: &mut [ProPackedAttentionLayer],
        pages: &PagedKv,
        roles: &[u32],
        query: &'model ProPackedFullQuery,
        projection: &PreparedArtifacts,
        streams: &'model AttentionStreams,
        origin: &'model SideStream,
        embedding: &ProBf16Activation,
        experts: &ProMegaMoeRuntime,
    ) -> Result<Self> {
        let rows = embedding.rows;
        const HIDDEN: usize = 7168;
        if blocks.len() != crate::PRO_LAYERS
            || cache.len() != blocks.len()
        {
            return Err("Pro B32 graph storage requires every main layer".into());
        }
        let roles = full_b32_layer_roles(roles)?;
        owner.check()?;
        origin.require_outside_capture()?;
        let residual = (1..blocks.len())
            .map(|_| {
                Ok(ProBf16Activation {
                    data: allocate(owner, rows * HIDDEN * 8)?,
                    rows,
                    cols: HIDDEN * 4,
                    owner: owner.child(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let attention_branch = (0..blocks.len())
            .map(|_| allocate(owner, rows * HIDDEN * 2))
            .collect::<Result<Vec<_>>>()?;
        let ffn_branch = (1..blocks.len())
            .map(|_| allocate(owner, rows * HIDDEN * 2))
            .collect::<Result<Vec<_>>>()?;
        let mut attention: Vec<B32Attention<'model>> = Vec::with_capacity(blocks.len());
        let mut ffn = Vec::with_capacity(blocks.len());
        let binding = (|| {
            for (index, (block, arena)) in blocks.iter().zip(&mut *cache).enumerate() {
                let role = roles[index];
                ffn.push(ProMhcB32TailWorkspace::prepare_resident(
                    &block.ffn, experts, origin, embedding.rows,
                )?);
                let input = if index == 0 {
                    embedding
                } else {
                    &residual[index - 1]
                };
                let mut bound = unsafe {
                    B32Attention::bind(
                        owner,
                        &block.attention,
                        packed,
                        pages,
                        role,
                        query,
                        projection,
                        streams,
                        input,
                        origin,
                        crate::real::pro_packed_attention::AttentionGeometry::Short,
                    )?
                };
                unsafe { bound.bind_index(packed, arena, pages)? };
                attention.push(bound);
            }
            Ok(())
        })();
        if let Err(error) = binding {
            for (bound, arena) in attention.iter().zip(cache) {
                unsafe { bound.release_index(arena)? };
            }
            return Err(error);
        }
        Ok(Self {
            attention,
            residual,
            ffn,
            attention_branch,
            ffn_branch,
        })
    }

    /// # Safety
    /// The captured graph has been destroyed and all its streams drained.
    /// Release through the same cache owners passed to bind.
    pub(super) unsafe fn release_indexes(
        &self,
        cache: &mut [ProPackedAttentionLayer],
    ) -> Result<()> {
        if cache.len() != self.attention.len() {
            return Err("Pro B32 graph release cache length differs".into());
        }
        for (bound, layer) in self.attention.iter().zip(cache) {
            unsafe { bound.release_index(layer)? };
        }
        Ok(())
    }

    /// Calls the full capture owner while the separately bound mHC operands
    /// and their fixed backing allocations are all in scope.
    ///
    /// # Safety
    /// Use the original embedding, blocks and origin from bind. Destroy any
    /// captured graph before returning from the callback. Release the C4
    /// index registrations before dropping the returned attention owners.
    pub(super) unsafe fn with_bindings<T>(
        &mut self,
        embedding: &ProBf16Activation,
        blocks: &'model [Block],
        origin: &Rc<SideStream>,
        assets: Artifacts<'_>,
        run: impl FnOnce(Vec<LayerGraph<'model, '_>>) -> Result<(T, Vec<B32PostPrePlan>)>,
    ) -> Result<(T, Vec<B32PostPrePlan>, Vec<DeviceBuf>)> {
        if blocks.len() != self.attention.len() {
            return Err("Pro B32 graph storage and model layer counts differ".into());
        }
        let attn_inputs = self
            .attention
            .iter()
            .enumerate()
            .map(|(index, attention)| {
                let input = if index == 0 {
                    embedding
                } else {
                    &self.residual[index - 1]
                };
                unsafe { attention.bind_mhc_gates(input) }
            })
            .collect::<Result<Vec<_>>>()?;
        let ffn_inputs = self
            .ffn
            .iter()
            .zip(blocks)
            .take(blocks.len() - 1)
            .map(|(tail, block)| unsafe { tail.post_inputs(&block.ffn, origin) })
            .collect::<Result<Vec<_>>>()?;
        let attn_weights = blocks
            .iter()
            .zip(&attn_inputs)
            .map(|(block, gates)| block.ffn.prepare_mhc_b32_weights(gates, origin))
            .collect::<Result<Vec<_>>>()?;
        let ffn_weights = blocks
            .iter()
            .zip(&self.attention)
            .skip(1)
            .zip(&ffn_inputs)
            .map(|((block, attention), gates)| {
                block
                    .attention
                    .b32_prefix(attention.compression() as usize)?
                    .prepare_b32_cross_layer_mhc_weights(gates, origin)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut next_mhc = self
            .attention
            .iter_mut()
            .skip(1)
            .zip(&mut self.residual)
            .zip(&mut self.ffn_branch)
            .zip(ffn_weights.iter().zip(&ffn_inputs))
            .map(
                |(((attention, residual), branch), (weights, gates))| unsafe {
                    ProMhcPostPreB32::bind_next_attention(
                        weights,
                        gates,
                        branch,
                        attention.fused_mhc_destinations(residual)?,
                        assets,
                        origin,
                    )
                },
            )
            .collect::<Result<Vec<_>>>()?
            .into_iter();
        let mut layers = Vec::with_capacity(blocks.len());
        for (((attention, (weights, gates)), branch), workspace) in self
            .attention
            .iter_mut()
            .zip(attn_weights.iter().zip(&attn_inputs))
            .zip(&mut self.attention_branch)
            .zip(&mut self.ffn)
        {
            let (destination, ffn) = workspace.borrow_for_mhc();
            let attention_to_ffn =
                ProMhcPostPreB32::bind(weights, gates, branch, destination, assets, origin)?;
            layers.push(LayerGraph {
                attention,
                attention_to_ffn,
                ffn,
                ffn_to_attention: next_mhc.next(),
            });
        }
        let (result, plans) = run(layers)?;
        let norms = attn_weights.into_iter().chain(ffn_weights)
            .map(|weights| weights.into_original_norm()).collect();
        Ok((result, plans, norms))
    }
}

pub(super) struct B32GraphOps<'model, 'buffers> {
    pub blocks: &'model [Block],
    pub packed: &'model ProPackedAttentionRank,
    pub context: &'model ProDeepGemmContext,
    pub embedding: &'model ProEmbedding,
    pub stream: &'model SideStream,
    pub fork: Option<&'model CaptureFork>,
    pub score: &'model ProB32ScoreModule,
    pub layers: Vec<LayerGraph<'model, 'buffers>>,
    pub cache: &'buffers mut [ProPackedAttentionLayer],
    pub input: &'buffers mut B32Input,
    pub compression: &'buffers mut ProB32CompressMetadata,
    pub attention_output: &'buffers mut ProB32AttentionOutput,
    pub experts: &'buffers mut ProMegaMoeRuntime,
    pub terminal: &'buffers mut B32Terminal<'model, 'model>,
    pub head: &'buffers mut TpHead,
    pub transport: &'buffers mut ProNccl,
    pub rank: ProRank,
    pub barrier_send: &'buffers DeviceBuf,
    pub barrier_receive: &'buffers mut DeviceBuf,
    padded: bool,
    /// Profiling only (`IG_PRO_B32_PROFILE=marks`): 0 start, 1 + 2L after
    /// layer L attention, 2 + 2L after its FFN, 2 * layers + 1 after the head.
    marks: Option<&'buffers [XTimeEvent]>,
}

impl<'model, 'buffers> B32GraphOps<'model, 'buffers> {
    fn barrier(&mut self) -> Result<()> {
        self.transport.all_gatherv(
            self.barrier_send,
            self.barrier_receive,
            [1; DP_OWNERS],
            1,
            ProCollectiveDtype::I32,
        )
    }

    fn validate(&self, pages: &PagedKv, plan: &RankLocalStepPlan) -> Result<()> {
        let padded = pages.b32_padding_swa_page().is_some();
        let eligible = if padded {
            plan.decode_graph_bucket(9472) == Some(self.input.residual().rows)
        } else { plan.full_decode_b32(9472) };
        let local_phase = plan.rank_modes[self.rank.rank()];
        if pages.config().owner != self.rank.rank()
            || pages.dispatched_phase(plan.id)? != local_phase
            || (!padded && local_phase != Some(Phase::Decode))
            || !eligible
            || self.layers.len() != crate::PRO_LAYERS
            || self.blocks.len() != self.layers.len()
            || self.cache.len() != self.layers.len()
            || self.layers.iter().enumerate().any(|(layer, bound)| {
                bound.ffn_to_attention.is_some() != (layer + 1 < crate::PRO_LAYERS)
            })
        {
            return Err("Pro B32 graph requires the complete fixed 61-layer decode plan".into());
        }
        self.stream.require_outside_capture()?;
        Ok(())
    }

    /// All staging occurs on the origin, ordered after the prior graph drain.
    unsafe fn stage(&mut self, pages: &PagedKv, plan: &RankLocalStepPlan) -> Result<()> {
        self.validate(pages, plan)?;
        let launch = (|| {
            unsafe {
                self.input
                    .stage(&plan.ranks[self.rank.rank()].tokens, self.stream)?;
                self.compression.stage(pages, plan.id, self.stream)?;
            };
            for (layer, cache) in self.layers.iter_mut().zip(&mut *self.cache) {
                unsafe { layer.attention.stage(self.packed, cache, pages, plan)? };
            }
            Ok(())
        })();
        if launch.is_err() {
            self.drain();
        }
        launch
    }

    fn drain(&self) {
        if let Some(layer) = self.layers.iter().find(|layer| layer.attention.has_c4()) {
            // The fixed rank streams are shared by every layer.
            layer.attention.drain();
        }
        if let Err(error) = self.stream.synchronize() {
            eprintln!("Pro B32 full graph stream could not drain: {error}");
            std::process::abort();
        }
    }

    fn verify(
        &self, real_rows: usize, mut read: impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.input.verify_status(&mut read)?;
        for layer in &self.layers {
            layer.attention.verify_status(&mut read)?;
            layer.ffn.check_resident(real_rows, self.padded, &mut read)?;
        }
        unsafe {
            self.attention_output
                .check_finite(0..self.layers.len(), self.stream, &mut read)
        }
    }

    fn bind_readback(
        &self, owner: &ProOperatorOwner, sampler: &B32TailSampler,
    ) -> Result<(B32Readback, Option<B32OverlapReadback>)> {
        let mut ranges = Vec::new();
        let mut size = 0;
        let mut bind = |buffer: &DeviceBuf, offset: usize, len: usize| -> Result<()> {
            if buffer.device() != owner.device || buffer.is_pinned()
                || len == 0 || offset.checked_add(len).is_none_or(|end| end > buffer.bytes())
            {
                return Err("Pro B32 replay status range is outside its resident owner".into());
            }
            ranges.push((buffer.ptr_at(offset).cast::<u8>(), size, len));
            size += len;
            Ok(())
        };
        bind(sampler.pairs(), 0, sampler.pairs().bytes())?;
        // Walk the same reads that will validate the finished host copy.
        // A zero status and an ID/weight pair of zeros are valid placeholders.
        self.verify(self.input.residual().rows, |buffer, offset, bytes| {
            bytes.fill(0);
            bind(buffer, offset, bytes.len())
        })?;
        let overlap = self.padded.then(|| B32OverlapReadback::new(owner, &ranges, size)).transpose()?;
        Ok((B32Readback::new(owner, ranges, size)?, overlap))
    }

    /// # Safety
    /// Token and page metadata are staged for the same step on all eight
    /// peers. Bindings and the capture callback use the same layer order.
    unsafe fn forward(
        &mut self,
        mut attention: impl FnMut(
            usize,
            &mut B32Attention<'_>,
            &mut ProPackedAttentionLayer,
            &ProB32CompressMetadata,
        ) -> Result<()>,
    ) -> Result<()> {
        let marks = self.marks;
        let stream = self.stream;
        let mark = |index: usize| -> Result<()> {
            if let Some(marks) = marks {
                marks.get(index).ok_or("Pro B32 profile mark is absent")?.record_external_on(stream)?;
            }
            Ok(())
        };
        mark(0)?;
        unsafe { self.input.enqueue(self.embedding, self.stream)? };
        let (tokens, routing_bound) = self.input.operands();
        for (index, ((layer, block), cache)) in self
            .layers
            .iter_mut()
            .zip(self.blocks)
            .zip(&mut *self.cache)
            .enumerate()
        {
            attention(index, &mut layer.attention, cache, self.compression)?;
            layer.attention.mark_flash()?;
            let weights = block
                .packed_experts
                .as_ref()
                .ok_or("Pro B32 graph lacks a MegaMoE layer")?;
            unsafe {
                let inputs = layer.attention.enqueue_output(
                    self.context,
                    self.packed,
                    self.attention_output,
                    &mut layer.attention_to_ffn,
                )?;
                mark(1 + 2 * index)?;
                layer.ffn.enqueue_resident(
                    inputs,
                    &block.ffn,
                    self.context,
                    self.experts,
                    weights,
                    tokens,
                    routing_bound,
                    self.score,
                    self.fork,
                    self.stream,
                    layer.ffn_to_attention.as_mut(),
                )?;
            }
            mark(2 + 2 * index)?;
        }
        let layers = self.layers.len();
        let residual = self
            .layers
            .last()
            .ok_or("Pro B32 graph lacks a terminal layer")?
            .ffn
            .residual();
        unsafe {
            let hidden = self.terminal.enqueue(residual)?;
            self.head
                .enqueue_graph_projection(self.transport, hidden, self.stream.raw())?;
        }
        mark(2 * layers + 1)
    }

    /// # Safety
    /// Exclusively own all captured spans, streams and communicators. All
    /// ranks enter setup and replay together. The graph must be destroyed
    /// before any bound layer, allocation or communicator is replaced.
    pub(super) unsafe fn capture(
        &mut self,
        pages: &PagedKv,
        capture: B32CaptureInput<'_>,
        owner: &ProOperatorOwner,
        sampler: &B32TailSampler,
    ) -> Result<B32Executable> {
        let (readback, overlap) = self.bind_readback(owner, sampler)?;
        match capture {
            B32CaptureInput::Dispatched(plan) => unsafe { self.stage(pages, plan)? },
            B32CaptureInput::Startup(step) => {
                let staged = (|| -> Result<()> {
                    unsafe {
                        self.input.stage(&[], self.stream)?;
                        self.compression.stage_empty(pages, self.stream)?;
                        for (layer, cache) in self.layers.iter_mut().zip(&mut *self.cache) {
                            layer.attention.stage_empty(self.packed, cache, pages, step)?;
                        }
                    }
                    Ok(())
                })();
                if staged.is_err() {
                    self.drain();
                }
                staged?;
            }
        }
        self.drain();
        let bindings = self
            .layers
            .iter_mut()
            .zip(&*self.cache)
            .map(|(layer, cache)| unsafe { layer.attention.decode_binding(self.packed, cache) })
            .collect::<Result<Vec<_>>>()?;
        let groups = self.layers.iter()
            .map(|layer| crate::real::pro_flashmla_v4_bridge::schedule_group(layer.attention.compression(), 0))
            .collect::<Vec<_>>();
        let snapshots = match capture {
            B32CaptureInput::Dispatched(plan) => Some(self.cache.iter_mut()
                .map(|layer| unsafe { layer.save_b32_warm_cache(pages, plan.id) })
                .collect::<Result<Vec<_>>>()?),
            // All dummy rows use the same protected read-only SWA sentinel,
            // disjoint compressor raw scratch, and no compressed stores.
            B32CaptureInput::Startup(_) => None,
        };
        let (context, packed, stream) = (self.context, self.packed, self.stream);
        let device = self.rank.rank() as i32;
        let leaf = packed.flash_graph_bridge();
        let eager = |index: usize,
                     layer: &mut B32Attention<'_>,
                     cache: &mut ProPackedAttentionLayer,
                     compression: &ProB32CompressMetadata| {
            let (layout, raw): &(DecodeLayout, RawBuffers) = &bindings[index];
            unsafe {
                layer.enqueue_prepare(context, packed, cache, compression, stream.raw(), index == 0)?;
                leaf.decode_prebound_on_stream(layout, raw, device, stream.raw())
            }
        };
        for _ in 0..2 {
            self.barrier()?;
            let launched = unsafe { self.forward(eager) };
            self.drain();
            if let Some(snapshots) = &snapshots {
                for (layer, snapshot) in self.cache.iter_mut().zip(snapshots) {
                    unsafe { layer.restore_b32_warm_cache(snapshot, capture.step())? };
                }
            }
            launched?;
            self.verify(self.input.real_rows(), |buffer, offset, bytes| Ok(buffer.read(offset, bytes)?))?;
        }
        self.barrier()?;
        let graph = unsafe {
            leaf.capture_block_with_decode(device, stream.raw(), bindings, groups, |capture| {
                self.forward(|index, layer, cache, compression| {
                    layer.enqueue_capture(
                        context, packed, cache, compression, capture, index, index == 0,
                    )
                })
            })
        }?;
        Ok(B32Executable { graph, readback, overlap })
    }
}

/// Diagnostic data and samples are copied in one transfer after graph replay.
struct B32Readback {
    descriptors: DeviceBuf,
    pairs: *const u8,
    count: usize,
    device: DeviceBuf,
    host: DeviceBuf,
    complete: Option<XEvent>,
}

impl B32Readback {
    fn new(owner: &ProOperatorOwner, ranges: Vec<(*const u8, usize, usize)>, size: usize) -> Result<Self> {
        let pairs = ranges.first().ok_or("Pro B32 replay has no sample range")?.0;
        let descriptor_bytes = ranges.len() * size_of::<CopySeg>();
        owner.budget((size + descriptor_bytes) as u64)?;
        let mut device = allocate(owner, size)?;
        let segments: Vec<_> = ranges.into_iter().map(|(src, offset, bytes)| CopySeg {
            src, dst: device.ptr_mut_at(offset).cast::<u8>(), bytes,
        }).collect();
        let mut descriptors = allocate(owner, descriptor_bytes)?;
        descriptors.write(0, ig_kernels::as_bytes(&segments))?;
        Ok(Self {
            descriptors,
            pairs,
            count: segments.len(),
            device,
            host: DeviceBuf::alloc_pinned(size)?,
            complete: Some(XEvent::new()?),
        })
    }

    /// # Safety
    /// All bound source ranges retain their original owners. All producers
    /// have joined the origin before copying and it is outside capture.
    /// The caller drains on error before releasing any owner or stream.
    unsafe fn copy(&self, stream: &SideStream) -> Result<&[u8]> {
        let bytes = self.device.bytes();
        unsafe {
            ig_kernels::copy_segments_on(&self.descriptors, self.count, stream)?;
            ig_kernels::d2h_async_on(&self.host, 0, &self.device, 0, bytes, stream)?;
        }
        let complete = self.complete.as_ref().expect("resident B32 status event");
        complete.record_on(stream)?;
        complete.sync()?;
        self.host.host_bytes(bytes).ok_or("Pro B32 replay status stage is absent".into())
    }
}

impl Drop for B32Readback {
    fn drop(&mut self) {
        if let Some(event) = self.complete.take() {
            let _ = event.destroy();
        }
    }
}

fn consume_status(status: &mut &[u8], target: &mut [u8]) -> Result<()> {
    let (payload, remainder) = status.split_at_checked(target.len())
        .ok_or("Pro B32 replay status payload is truncated")?;
    target.copy_from_slice(payload);
    *status = remainder;
    Ok(())
}

fn verify_readback_rows(
    bytes: &[u8], physical_rows: usize, real_rows: usize, verify: impl FnOnce(&mut &[u8]) -> Result<()>,
) -> Result<[Option<i32>; 32]> {
    let (pairs, mut status) = bytes.split_at_checked(physical_rows * 8)
        .ok_or("Pro B32 replay sample payload is truncated")?;
    let mut tokens = [None; 32];
    super::sampled_head::decode_bucket_pairs(pairs, &mut tokens, physical_rows, real_rows)?;
    verify(&mut status)?;
    if !status.is_empty() {
        return Err("Pro B32 replay status payload has trailing bytes".into());
    }
    Ok(tokens)
}

#[cfg(test)]
fn verify_readback(bytes: &[u8], real_rows: usize, verify: impl FnOnce(&mut &[u8]) -> Result<()>)
    -> Result<[Option<i32>; 32]>
{
    verify_readback_rows(bytes, 32, real_rows, verify)
}

// Drop the graph before ending the exclusive borrow of all captured owners.
/// A sampled host wait on the completed output-copy event. This is not a
/// CUDA elapsed-time measurement or a full forward duration.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct B32OverlapWait {
    pub step: StepId,
    pub copy_event_ready_at_host_wait: bool,
    pub host_sync_ns: u64,
}

struct B32Executable {
    graph: ResidentFlashMlaV4Graph,
    readback: B32Readback,
    overlap: Option<B32OverlapReadback>,
}

// Preserve producer C4 pooled values on the origin before a dependent
// forward reuses them. The live journal still advances only after receipt.
struct B32C4SnapshotBank {
    pooled: Vec<Option<DeviceBuf>>,
    moves: DeviceBuf,
    count: usize,
    step: Option<StepId>,
}

impl B32C4SnapshotBank {
    fn bind<'a>(owner: &ProOperatorOwner, rows: usize, sources: impl Iterator<Item = Option<&'a DeviceBuf>>) -> Result<Self> {
        let mut pooled = Vec::new();
        let mut copies = Vec::new();
        for source in sources {
            let buffer = if let Some(source) = source {
                if source.bytes() != rows * 128 * size_of::<f32>() {
                    return Err("Pro B32 C4 pooled snapshot extent differs".into());
                }
                let mut buffer = allocate(owner, source.bytes())?;
                copies.push(CopySeg { src: source.ptr().cast(), dst: buffer.ptr_mut().cast(), bytes: source.bytes() });
                Some(buffer)
            } else {
                None
            };
            pooled.push(buffer);
        }
        let bytes = ig_kernels::as_bytes(&copies);
        let mut moves = allocate(owner, bytes.len())?;
        if !bytes.is_empty() {
            moves.write(0, bytes)?;
        }
        Ok(Self { pooled, moves, count: copies.len(), step: None })
    }

    /// # Safety
    /// The producer and every fixed span are alive and ordered on origin.
    unsafe fn enqueue(&mut self, step: StepId, origin: &SideStream) -> Result<()> {
        if self.step.is_some() || self.count == 0 {
            return Err("Pro B32 C4 pooled snapshot is unavailable for this producer".into());
        }
        unsafe { ig_kernels::copy_segments_on(&self.moves, self.count, origin)? };
        self.step = Some(step);
        Ok(())
    }
}

struct B32C4Snapshot {
    banks: [B32C4SnapshotBank; 2],
}

impl B32C4Snapshot {
    fn bind<'a>(
        owner: &ProOperatorOwner,
        rows: usize,
        sources: impl Iterator<Item = Option<&'a DeviceBuf>> + Clone,
    ) -> Result<Self> {
        Ok(Self { banks: [
            B32C4SnapshotBank::bind(owner, rows, sources.clone())?,
            B32C4SnapshotBank::bind(owner, rows, sources)?,
        ] })
    }

    fn pending_other_than(&self, step: Option<StepId>) -> bool {
        self.banks.iter().any(|bank| bank.step.is_some() && bank.step != step)
    }

    /// # Safety
    /// The frame's output is still resident on origin. Keep both banks alive
    /// until the copy has drained and its verified journal consumes the data.
    unsafe fn enqueue(&mut self, step: StepId, origin: &SideStream) -> Result<()> {
        if self.banks.iter().any(|bank| bank.step == Some(step)) {
            return Err("Pro B32 C4 snapshot already owns this frame".into());
        }
        let bank = self.banks.iter_mut().find(|bank| bank.step.is_none())
            .ok_or("Pro B32 C4 overlap snapshot capacity exceeded")?;
        unsafe { bank.enqueue(step, origin) }
    }
}

struct B32GraphEpisode {
    step: StepId,
    initial_pending: bool,
    parked: bool,
    poisoned: bool,
}

impl B32GraphEpisode {
    fn require_next(&self, step: StepId, parked: bool) -> Result<()> {
        if self.poisoned || self.initial_pending || self.parked != parked
            || step.epoch != self.step.epoch || step.ordinal <= self.step.ordinal
        {
            return Err("Pro B32 executable needs a newer step of its healthy episode".into());
        }
        Ok(())
    }

    fn require_park(&self, step: StepId) -> Result<()> {
        if self.poisoned || self.initial_pending || self.parked || step != self.step {
            return Err("Pro B32 executable can park only after its drained current commit".into());
        }
        Ok(())
    }
}

/// The graph drops before its stable launch allocations, plans and streams.
/// The enclosing ProModel drops this field before its shared model/cache owners.
pub(super) struct B32GraphBucket {
    executable: B32Executable,
    _mhc_plans: Vec<B32PostPrePlan>,
    _mhc_norms: Vec<DeviceBuf>,
    _terminal: B32TerminalDevicePlan,
    attention: Vec<B32AttentionCapture>,
    _residual: Vec<ProBf16Activation>,
    ffn: Vec<ProMhcB32TailWorkspace>,
    _attention_branch: Vec<DeviceBuf>,
    _ffn_branch: Vec<DeviceBuf>,
    input: B32Input,
    compression: ProB32CompressMetadata,
    output: ProB32AttentionOutput,
    sampler: B32TailSampler,
    future_tokens: Option<B32FutureTokens>,
    c4_snapshot: Option<B32C4Snapshot>,
    pending_future: Option<(StepId, usize)>,
    overlap_wait: Option<B32OverlapWait>,
    _fork: Option<CaptureFork>,
    _score: ProB32ScoreModule,
    streams: AttentionStreams,
    origin: Rc<SideStream>,
    assets: Vec<(std::path::PathBuf, String)>,
    padded: bool,
    captured: StepId,
    episode: B32GraphEpisode,
    marks: Option<Vec<XTimeEvent>>,
    profile: [f64; 4],
    /// Profiling only: summed attention segments per role [C4, C128] and replays.
    attention_profile: ([[f64; b32_attention_graph::SEGMENTS]; 2], [u64; 2], u64),
}

impl B32GraphBucket {
    fn physical_rows(&self) -> usize {
        self.input.residual().rows
    }

    fn park(&mut self, step: StepId, cache: &mut [ProPackedAttentionLayer]) -> Result<()> {
        self.episode.require_park(step)?;
        if self.pending_future.is_some() || self.c4_snapshot.as_ref().is_some_and(|snapshot| snapshot.pending_other_than(None)) {
            return Err("Pro B32 graph cannot park with a pending device result or C4 snapshot".into());
        }
        self.origin.require_outside_capture()?;
        if self.attention.len() != cache.len() {
            return Err("Pro B32 parked index layer owners differ".into());
        }
        for (attention, layer) in self.attention.iter().zip(cache) {
            if attention.has_c4() {
                unsafe { layer.park_c4_graph_score(step, &self.origin, 0)? };
            }
        }
        self.episode.parked = true;
        Ok(())
    }

    fn destroy(self, cache: &mut [ProPackedAttentionLayer]) -> Result<()> {
        self.streams.drain(&self.origin);
        if let Some(fork) = &self._fork { fork.drain(); }
        drop(self.executable);
        if self.attention.len() != cache.len() {
            return Err("Pro B32 graph release cache length differs".into());
        }
        for (attention, layer) in self.attention.iter().zip(cache) {
            unsafe { attention.release_index(layer, &self.origin, &self.streams)? };
        }
        Ok(())
    }
}

pub(super) struct B32Graph<'a> {
    bucket: &'a mut B32GraphBucket,
    packed: &'a ProPackedAttentionRank,
    cache: &'a mut [ProPackedAttentionLayer],
    head: &'a TpHead,
    rank: ProRank,
}

impl B32Graph<'_> {
    fn resume(&mut self, pages: &PagedKv, plan: &RankLocalStepPlan, assets: &B32GraphAssets<'_>) -> Result<()> {
        self.bucket.episode.require_next(plan.id, true)?;
        if self.bucket.assets != assets.identity() {
            return Err("Pro B32 persistent executable assets changed".into());
        }
        self.bucket.episode.poisoned = true;
        unsafe { self.stage(pages, plan)? };
        self.bucket.episode = B32GraphEpisode {
            step: plan.id,
            initial_pending: true,
            parked: false,
            poisoned: false,
        };
        Ok(())
    }

    unsafe fn stage(&mut self, pages: &PagedKv, plan: &RankLocalStepPlan) -> Result<()> {
        let padded = pages.b32_padding_swa_page().is_some();
        let eligible = if padded {
            plan.decode_graph_bucket(9472) == Some(self.bucket.physical_rows())
        } else { plan.full_decode_b32(9472) };
        let local_phase = plan.rank_modes[self.rank.rank()];
        let bucket = &mut self.bucket;
        if padded != bucket.padded
            || pages.config().owner != self.rank.rank()
            || pages.dispatched_phase(plan.id)? != local_phase
            || (!padded && local_phase != Some(Phase::Decode))
            || !eligible
            || bucket.attention.len() != self.cache.len()
        {
            return Err("Pro B32 replay requires its original fixed bucket and dispatched reservation".into());
        }
        bucket.origin.require_outside_capture()?;
        unsafe {
            bucket.input.stage(&plan.ranks[self.rank.rank()].tokens, &bucket.origin)?;
            bucket.compression.stage(pages, plan.id, &bucket.origin)?;
            for (attention, cache) in bucket.attention.iter_mut().zip(&mut *self.cache) {
                attention.stage(self.packed, cache, pages, plan, &bucket.origin)?;
            }
        }
        Ok(())
    }

    /// Queue the graph, its sampler, and an immutable result snapshot.
    /// Only the copy stream waits on the origin producer event.
    unsafe fn enqueue_overlapped(&mut self, step: StepId, keep_c4: bool) -> Result<()> {
        let bucket = &mut self.bucket;
        let readback = bucket.executable.overlap.as_mut().ok_or("Pro B32 overlap readback is absent")?;
        readback.record_staging(&bucket.origin)?;
        unsafe {
            bucket.executable.graph.replay()?;
            bucket.sampler.enqueue_pairs(self.head, self.rank, &bucket.origin)?;
            if keep_c4 {
                bucket.c4_snapshot.as_mut().ok_or("Pro B32 overlap C4 snapshot is absent")?
                    .enqueue(step, &bucket.origin)?;
            }
            readback.enqueue(step, &bucket.origin)?;
        }
        Ok(())
    }

    fn finish_overlapped(&mut self, step: StepId, real_rows: usize) -> Result<[Option<i32>; 32]> {
        let bucket = &mut self.bucket;
        let physical = bucket.physical_rows();
        let readback = bucket.executable.overlap.as_mut().ok_or("Pro B32 overlap readback is absent")?;
        let (tokens, wait) = readback.finish(step, |bytes| verify_readback_rows(bytes, physical, real_rows, |status| {
            let mut read = |_: &DeviceBuf, _: usize, target: &mut [u8]| consume_status(status, target);
            bucket.input.verify_status(&mut read)?;
            for (attention, ffn) in bucket.attention.iter().zip(&bucket.ffn) {
                attention.verify_status(&mut read)?;
                ffn.check_resident(real_rows, bucket.padded, &mut read)?;
            }
            unsafe { bucket.output.check_finite(0..bucket.attention.len(), &bucket.origin, &mut read) }
        }))?;
        bucket.overlap_wait = wait;
        Ok(tokens)
    }

    pub(super) fn take_overlap_wait(&mut self) -> Option<B32OverlapWait> {
        self.bucket.overlap_wait.take()
    }

    /// # Safety
    /// All ranks admitted the same immutable decode future before any
    /// launch. Queue it from the preceding device sample before waiting for
    /// the preceding result. The driver must commit the returned producer,
    /// then verify/commit the future before granting another owner.
    pub(super) unsafe fn enqueue_pair(
        &mut self, producer: &RankLocalStepPlan, future: &DecodeFuture, pages: &mut PagedKv, initial: bool,
    ) -> Result<[Option<i32>; 32]> {
        let owner = self.rank.rank();
        let bucket = &self.bucket;
        if !bucket.padded || bucket.pending_future.is_some() || bucket.episode.poisoned
            || bucket.episode.parked || bucket.episode.initial_pending != initial
            || DecodeFuture::reserve(producer, pages.config().max_context).as_ref() != Ok(future)
        {
            return Err("Pro B32 overlap requires an admitted immediate device-token successor".into());
        }
        if initial {
            if bucket.episode.step != producer.id {
                return Err("Pro B32 overlap producer differs from the staged first step".into());
            }
        } else {
            bucket.episode.require_next(producer.id, false)?;
        }
        self.bucket.episode.poisoned = true;
        if !initial {
            unsafe { self.stage(pages, producer)? };
        }
        self.bucket.episode.initial_pending = false;
        self.bucket.episode.step = producer.id;
        let real_rows = self.bucket.input.real_rows();
        let keep_c4 = producer.ranks[owner].sequences.iter()
            .any(|span| span.positions.end.is_multiple_of(4));
        unsafe { self.enqueue_overlapped(producer.id, keep_c4)? };
        unsafe { self.queue_successor_and_finish(producer, future, pages, real_rows) }
    }

    /// # Safety
    /// The current producer is already queued from the previous device token.
    /// Its predecessor has been committed by all ranks and its journal consumed.
    /// Queue one new successor before waiting for the current producer's result.
    pub(super) unsafe fn extend_future(
        &mut self, producer: &RankLocalStepPlan, future: &DecodeFuture, pages: &mut PagedKv,
    ) -> Result<[Option<i32>; 32]> {
        let real_rows = producer.ranks[self.rank.rank()].sequences.len();
        let bucket = &self.bucket;
        if !bucket.padded || bucket.episode.poisoned || bucket.episode.parked
            || bucket.episode.initial_pending || bucket.episode.step != producer.id
            || bucket.pending_future != Some((producer.id, real_rows))
            || bucket.c4_snapshot.as_ref().is_some_and(|snapshot| snapshot.pending_other_than(Some(producer.id)))
            || DecodeFuture::reserve(producer, pages.config().max_context).as_ref() != Ok(future)
        {
            return Err("Pro B32 overlap cannot extend a stale or uncommitted device future".into());
        }
        self.bucket.episode.poisoned = true;
        unsafe { self.queue_successor_and_finish(producer, future, pages, real_rows) }
    }

    unsafe fn queue_successor_and_finish(
        &mut self, producer: &RankLocalStepPlan, future: &DecodeFuture, pages: &mut PagedKv,
        real_rows: usize,
    ) -> Result<[Option<i32>; 32]> {
        let owner = self.rank.rank();
        // The most recently recorded staging event precedes the producer
        // graph. CPU reuse of pinned operands never waits for its forward.
        self.bucket.executable.overlap.as_ref().ok_or("Pro B32 overlap readback is absent")?
            .wait_staging()?;
        pages.dispatch_decode_future(producer, future)?;
        let bucket = &mut self.bucket;
        let spans = &future.ranks[owner];
        let reservation = (future.step, (!spans.is_empty()).then_some(Phase::Decode), spans.as_slice());
        unsafe {
            bucket.input.stage_future_tokens(
                bucket.future_tokens.as_ref().ok_or("Pro B32 overlap token binding is absent")?,
                bucket.sampler.pairs(), spans.len(), &bucket.origin,
            )?;
            bucket.compression.stage(pages, future.step, &bucket.origin)?;
            for (attention, cache) in bucket.attention.iter_mut().zip(&mut *self.cache) {
                attention.stage_reserved(self.packed, cache, pages, reservation, &bucket.origin)?;
            }
            let keep_c4 = spans.iter().any(|span| span.positions.end.is_multiple_of(4));
            self.enqueue_overlapped(future.step, keep_c4)?;
        }
        let tokens = self.finish_overlapped(producer.id, real_rows)?;
        self.bucket.episode.step = future.step;
        self.bucket.pending_future = Some((future.step, real_rows));
        self.bucket.episode.poisoned = false;
        Ok(tokens)
    }

    pub(super) fn finish_future(&mut self, step: StepId, real_rows: usize) -> Result<[Option<i32>; 32]> {
        if self.bucket.episode.poisoned || self.bucket.episode.parked
            || self.bucket.pending_future != Some((step, real_rows))
            || self.bucket.c4_snapshot.as_ref().is_some_and(|snapshot| snapshot.pending_other_than(Some(step)))
        {
            return Err("Pro B32 overlap future differs or its producer journal is pending".into());
        }
        self.bucket.episode.poisoned = true;
        let tokens = self.finish_overlapped(step, real_rows)?;
        self.bucket.pending_future = None;
        self.bucket.episode.poisoned = false;
        Ok(tokens)
    }

    /// The side producers joined the verified replay; retain the completed
    /// index window before this topology can reuse its pooled output scratch.
    pub(super) fn snapshot_c4_index(&self) -> Result<Vec<Option<DeviceBuf>>> {
        if self.bucket.episode.initial_pending || self.bucket.episode.poisoned {
            return Err("Pro B32 index shadow requires a drained replay".into());
        }
        self.bucket.attention.iter().map(|layer| layer.snapshot_c4_index()).collect()
    }

    /// The selected rows represent independently completed windows of the
    /// drained replay. Keep each slot's F32 journal contiguous across replays.
    pub(super) fn append_c4_journal(
        &mut self, step: StepId, journal: &mut [Option<DeviceBuf>], lane_rows: &[(usize, usize)],
    ) -> Result<()> {
        const ROW_BYTES: usize = 128 * size_of::<f32>();
        let snapshot = self.bucket.c4_snapshot.as_mut().and_then(|snapshot| {
            snapshot.banks.iter_mut().find(|bank| bank.step == Some(step))
        });
        if self.bucket.episode.initial_pending || self.bucket.episode.poisoned
            || (self.bucket.episode.step != step && snapshot.is_none())
            || journal.len() != self.bucket.attention.len()
        {
            return Err("Pro B32 index journal requires its drained replay".into());
        }
        let queued = (|| -> Result<()> {
            for (index, (layer, history)) in self.bucket.attention.iter().zip(journal).enumerate() {
                let pooled = match snapshot.as_ref() {
                    Some(c4) => c4.pooled[index].as_ref(),
                    None => layer.pooled_c4_index(),
                };
                match (pooled, history) {
                    (Some(pooled), Some(history)) => {
                        for &(slot, target_row) in lane_rows {
                            ig_kernels::copy_d2d_async(
                                history, target_row * ROW_BYTES, pooled, slot * ROW_BYTES, ROW_BYTES,
                            )?;
                        }
                    }
                    (None, None) => {}
                    _ => return Err("Pro B32 index journal layer differs".into()),
                }
            }
            Ok(())
        })();
        let drained = ig_kernels::sync_per_thread();
        queued?;
        drained?;
        if let Some(snapshot) = snapshot {
            snapshot.step = None;
        }
        Ok(())
    }

    /// Overlapped variant of [`Self::append_c4_journal`]: the producer's pooled
    /// rows come from its immutable C4 snapshot bank, and one segmented copy on
    /// origin moves them after the already queued successor, without a host
    /// drain. Returns `false` (nothing queued) when the producer has no snapshot
    /// bank, so the caller uses the drained path.
    ///
    /// # Safety
    /// `table` is a mapped pinned descriptor table that no launch still queued
    /// on origin reads, and `journal` outlives every queued copy (the caller
    /// drains origin before reading or dropping it).
    pub(super) unsafe fn append_c4_journal_queued(
        &mut self, step: StepId, journal: &mut [Option<DeviceBuf>], lane_rows: &[(usize, usize)],
        table: &mut DeviceBuf,
    ) -> Result<bool> {
        const ROW_BYTES: usize = 128 * size_of::<f32>();
        let Some(snapshot) = self.bucket.c4_snapshot.as_mut().and_then(|snapshot| {
            snapshot.banks.iter_mut().find(|bank| bank.step == Some(step))
        }) else {
            return Ok(false);
        };
        if self.bucket.episode.initial_pending || self.bucket.episode.poisoned
            || journal.len() != self.bucket.attention.len() || snapshot.pooled.len() != journal.len()
        {
            return Err("Pro B32 queued index journal requires its producer snapshot".into());
        }
        let mut segments = Vec::with_capacity(journal.len() * lane_rows.len());
        for (pooled, history) in snapshot.pooled.iter().zip(journal.iter_mut()) {
            match (pooled.as_ref(), history.as_mut()) {
                (Some(pooled), Some(history)) => {
                    for &(slot, target_row) in lane_rows {
                        if (slot + 1) * ROW_BYTES > pooled.bytes() || (target_row + 1) * ROW_BYTES > history.bytes() {
                            return Err("Pro B32 queued index journal row is out of range".into());
                        }
                        segments.push(CopySeg {
                            src: unsafe { pooled.ptr().cast::<u8>().add(slot * ROW_BYTES) },
                            dst: unsafe { history.ptr_mut().cast::<u8>().add(target_row * ROW_BYTES) },
                            bytes: ROW_BYTES,
                        });
                    }
                }
                (None, None) => {}
                _ => return Err("Pro B32 index journal layer differs".into()),
            }
        }
        if !segments.is_empty() {
            table.write(0, ig_kernels::as_bytes(&segments))?;
            unsafe { ig_kernels::copy_segments_pinned_on(table, segments.len(), &self.bucket.origin)? };
        }
        // Stream order on origin protects the bank: its next producer snapshot
        // is queued after this copy.
        snapshot.step = None;
        Ok(true)
    }

    /// Drain origin so queued journal copies are visible to host-ordered readers.
    pub(super) fn drain_origin(&self) -> Result<()> {
        self.bucket.origin.synchronize()?;
        Ok(())
    }

    /// The initial step was staged during capture. For later steps stage the
    /// next dispatched reservation after the previous result has drained.
    ///
    /// # Safety
    /// The coordinator admits the same decode step on every peer. The caller
    /// owns cache commits and only presents a next plan after all eight drain.
    pub(super) unsafe fn replay(
        &mut self,
        next: Option<(&PagedKv, &RankLocalStepPlan)>,
    ) -> Result<[Option<i32>; 32]> {
        if self.bucket.episode.poisoned || self.bucket.episode.parked || self.bucket.pending_future.is_some() {
            return Err("Pro B32 graph is poisoned, parked, or has a pending future".into());
        }
        if let Some((_, plan)) = next {
            self.bucket.episode.require_next(plan.id, false)?;
        }
        self.bucket.episode.poisoned = true;
        if self.bucket.executable.readback.pairs != self.bucket.sampler.pairs().ptr().cast::<u8>() {
            return Err("Pro B32 replay requires its bound sample owner".into());
        }
        match (self.bucket.episode.initial_pending, next) {
            (true, None) => self.bucket.episode.initial_pending = false,
            (false, Some((pages, plan))) => {
                unsafe { self.stage(pages, plan)? };
                self.bucket.episode.step = plan.id;
            }
            _ => return Err("Pro B32 graph requires one launch per dispatched decode step".into()),
        }
        let bucket = &mut self.bucket;
        unsafe { bucket.executable.graph.replay()? };
        let copied = unsafe {
            bucket.sampler.enqueue_pairs(self.head, self.rank, &bucket.origin)?;
            bucket.executable.readback.copy(&bucket.origin)?
        };
        if bucket.attention.first().is_some_and(|layer| layer.marks.is_some()) {
            let rows = bucket.physical_rows();
            let (sums, layers, replays) = &mut bucket.attention_profile;
            for attention in &bucket.attention {
                if let Some((c4, segments)) = attention.profile()? {
                    let role = usize::from(!c4);
                    for (sum, value) in sums[role].iter_mut().zip(segments) {
                        *sum += value;
                    }
                    layers[role] += 1;
                }
            }
            *replays += 1;
            if *replays % 200 == 0 {
                let names = b32_attention_graph::SEGMENT_NAMES;
                let summary: Vec<_> = (0..2).map(|role| {
                    let per_layer: serde_json::Map<String, Value> = names.iter().zip(sums[role])
                        .map(|(name, sum)| (name.to_string(), json!(sum / layers[role].max(1) as f64)))
                        .collect();
                    json!({"role": if role == 0 { "c4" } else { "c128" },
                           "layers_per_replay": layers[role] as f64 / *replays as f64, "per_layer_us": per_layer})
                }).collect();
                eprintln!("PRO_B32_ATTENTION_PROFILE {}", json!({"rows": rows, "replays": *replays, "roles": summary}));
            }
        }
        if let Some(marks) = &bucket.marks {
            // [attention, ffn, head, count]; host waited for the readback.
            let layers = bucket.attention.len();
            for layer in 0..layers {
                let before = if layer == 0 { 0 } else { 2 * layer };
                bucket.profile[0] += marks[1 + 2 * layer].elapsed(&marks[before])?;
                bucket.profile[1] += marks[2 + 2 * layer].elapsed(&marks[1 + 2 * layer])?;
            }
            bucket.profile[2] += marks[2 * layers + 1].elapsed(&marks[2 * layers])?;
            bucket.profile[3] += 1.0;
            if bucket.profile[3] as u64 % 200 == 0 {
                let n = bucket.profile[3];
                eprintln!("PRO_B32_PROFILE {}", json!({"rows": bucket.physical_rows(), "replays": n,
                    "attention_ms": bucket.profile[0] / n / 1e3, "ffn_ms": bucket.profile[1] / n / 1e3,
                    "head_ms": bucket.profile[2] / n / 1e3}));
            }
        }
        let real_rows = bucket.input.real_rows();
        let tokens = verify_readback_rows(copied, bucket.physical_rows(), real_rows, |status| {
            let mut read = |_: &DeviceBuf, _: usize, target: &mut [u8]| {
                consume_status(status, target)
            };
            bucket.input.verify_status(&mut read)?;
            for (attention, ffn) in bucket.attention.iter().zip(&bucket.ffn) {
                attention.verify_status(&mut read)?;
                ffn.check_resident(real_rows, bucket.padded, &mut read)?;
            }
            unsafe { bucket.output.check_finite(0..bucket.attention.len(), &bucket.origin, &mut read) }
        })?;
        bucket.episode.poisoned = false;
        Ok(tokens)
    }
}



#[cfg(test)]
mod tests {
    /// A plan is long when any owner's span ends past the short context; the long vote carries
    /// the long context and 4,096-page tables (the batcher's expected long vote), the short one
    /// today's 9,472 and 37.
    #[test]
    fn long_plans_take_the_long_verify_graph_and_vote() {
        use super::*;
        use crate::pro_schedule::{RankBatch, RankLocalMode, RequestId, SequenceSpan, SlotId};
        let span = |owner: usize, end: usize| SequenceSpan {
            request: RequestId { epoch: 3, ordinal: 1 + end as u64 },
            slot: SlotId { owner, index: 0, generation: 1 },
            tokens: 0..1,
            positions: end - 1..end,
            sample: true,
        };
        let plan = |ends: [usize; DP_OWNERS]| RankLocalStepPlan {
            id: StepId { epoch: 3, ordinal: 9 },
            mode: RankLocalMode::Decode,
            rank_modes: [Some(Phase::Decode); DP_OWNERS],
            ranks: std::array::from_fn(|owner| RankBatch {
                tokens: vec![1],
                sequences: vec![span(owner, ends[owner])],
                sampling: Vec::new(),
            }),
            global_token_offsets: std::array::from_fn(|owner| owner),
        };
        assert_eq!(plan_geometry(&plan([9472; DP_OWNERS])), AttentionGeometry::Short);
        let mut ends = [4000; DP_OWNERS];
        ends[6] = 9473;
        assert_eq!(plan_geometry(&plan(ends)), AttentionGeometry::Long);
        ends[6] = (1 << 20) - 1;
        assert_eq!(plan_geometry(&plan(ends)), AttentionGeometry::Long);
        assert_eq!(vote_geometry(AttentionGeometry::Short), (9472, 37));
        assert_eq!(vote_geometry(AttentionGeometry::Long), (1 << 20, 4096));
        let long = plan(ends);
        assert!(verify_plan_eligible(&long, crate::pro_geometry::LONG_MAX_CONTEXT));
        assert!(!verify_plan_eligible(&long, 9472));
    }

    #[test]
    fn physical_bucket_readback_uses_its_exact_result_prefix() {
        use super::*;
        for rows in DECODE_GRAPH_BUCKETS {
            let mut bytes = vec![0; rows * 8];
            bytes.extend_from_slice(&[7, 9]);
            let result = verify_readback_rows(&bytes, rows, rows - 1, |status| {
                let mut actual = [0; 2];
                consume_status(status, &mut actual)?;
                assert_eq!(actual, [7, 9]);
                Ok(())
            }).unwrap();
            assert!(result[..rows - 1].iter().all(|sample| *sample == Some(0)));
            assert!(result[rows - 1..].iter().all(Option::is_none));
            assert!(verify_readback_rows(&bytes, rows, rows + 1, |_| Ok(())).is_err());
            assert!(verify_readback_rows(&bytes[..rows * 8 - 1], rows, 0, |_| Ok(())).is_err());
        }
    }

    use super::*;

    #[test]
    fn b32_bucket_park_and_resume_require_a_new_committed_step_in_the_same_epoch() {
        let first = StepId { epoch: 7, ordinal: 33 };
        let next = StepId { ordinal: 48, ..first };
        let mut episode = B32GraphEpisode {
            step: first, initial_pending: true, parked: false, poisoned: false,
        };
        assert!(episode.require_park(first).is_err());
        assert!(episode.require_next(next, false).is_err());

        episode.initial_pending = false;
        assert!(episode.require_park(first).is_ok());
        assert!(episode.require_park(next).is_err());
        assert!(episode.require_next(next, true).is_err());
        episode.parked = true;
        assert!(episode.require_park(first).is_err());
        assert!(episode.require_next(first, true).is_err());
        assert!(episode.require_next(StepId { ordinal: 32, ..first }, true).is_err());
        assert!(episode.require_next(StepId { epoch: 8, ..next }, true).is_err());
        assert!(episode.require_next(next, false).is_err());
        assert!(episode.require_next(next, true).is_ok());

        episode.poisoned = true;
        assert!(episode.require_next(next, true).is_err());
    }

    #[test]
    fn padded_b32_head_never_exposes_the_physical_tail() {
        let mut bytes = [0; RESULT_BYTES];
        for pair in bytes.chunks_exact_mut(8).skip(31) {
            pair[..4].copy_from_slice(&f32::NAN.to_ne_bytes());
            pair[4..].copy_from_slice(&u32::MAX.to_ne_bytes());
        }
        let tokens = verify_readback(&bytes, 31, |_| Ok(())).unwrap();
        assert_eq!(tokens[..31], [Some(0); 31]);
        assert_eq!(tokens[31], None);
        assert_eq!(verify_readback(&bytes, 0, |_| Ok(())).unwrap(), [None; 32]);
        assert!(verify_readback(&bytes, 32, |_| Ok(())).is_err());
    }

    #[test]
    fn b32_readback_validates_samples_before_status_and_keeps_error_order() {
        let mut bytes = [0; RESULT_BYTES + 12];
        bytes[RESULT_BYTES..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        let visit = |status: &mut &[u8]| {
            let mut first = [0; 4];
            let mut second = [0; 8];
            consume_status(status, &mut first)?;
            consume_status(status, &mut second)?;
            assert_eq!(first, [1, 2, 3, 4]);
            assert_eq!(second, [5, 6, 7, 8, 9, 10, 11, 12]);
            Ok(())
        };
        assert_eq!(verify_readback(&bytes, 32, visit).unwrap(), [Some(0); 32]);
        assert!(verify_readback(&bytes[..bytes.len() - 1], 32, visit)
            .unwrap_err().to_string().contains("status payload is truncated"));
        assert!(verify_readback(&bytes, 32, |_| Ok(()))
            .unwrap_err().to_string().contains("status payload has trailing bytes"));
        assert!(verify_readback(&bytes, 32, |_| Err("first layer status".into()))
            .unwrap_err().to_string().contains("first layer status"));
        bytes[4..8].copy_from_slice(&u32::MAX.to_ne_bytes());
        assert!(verify_readback(&bytes, 32, |_| panic!("invalid sample must precede route checks")).is_err());
        assert!(verify_readback(&bytes[..3], 32, |_| panic!("short sample must precede route checks")).is_err());
    }

    #[test]
    fn b32_uses_official_main_roles_and_excludes_the_mtp_layer() {
        let raw: Value = serde_json::from_str(include_str!("../../tests/fixtures/pro-config.json")).unwrap();
        assert_eq!(raw["compress_ratios"].as_array().unwrap().len(), 62);
        assert_eq!(raw["compress_ratios"][61], 0);
        let config = crate::real::pro_native::ProConfig::from_json(raw).unwrap();
        let roles = full_b32_layer_roles(&config.compress_ratios).unwrap();
        assert_eq!((roles.len(), roles[0], roles[60]), (61, Compression::C128, Compression::C4));
        assert_eq!(roles.iter().filter(|&&role| role == Compression::C4).count(), 30);
        let mut invalid = config.compress_ratios;
        invalid[60] = 0;
        assert!(full_b32_layer_roles(&invalid).is_err());
    }
}
