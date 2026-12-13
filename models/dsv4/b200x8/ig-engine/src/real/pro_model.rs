//! Full resident Pro graph, eight independent attention owners and native EP8.
use super::pro_control_ops::ProFfnRmsB32;
use super::pro_woa_fp8::{ProWoaFp8Artifacts, ProWoaFp8Runtime};
use super::{
    pro_ops::ProOperatorOwner, DeviceBuf, ProAttentionRuntime, ProBf16Activation, ProCheckpoint,
    ProCollectiveDtype, ProCollectivePlan, ProDeepGemmContext, ProEmbedding, ProF32Activation,
    ProF32Matrix, ProFfnBoundary, ProHcContext, ProHcRole, ProMegaMoeConfig, ProMegaMoeLayer,
    ProMegaMoeMode, ProMegaMoeRuntime, ProMegaMoeSharedInputs, ProNccl, ProRank, ProRmsNorm,
    ProRotaryCache, Result, PRO_PACKED_MASKED_SLOTS_PER_OWNER,
};
use crate::pro_schedule::MAX_PLANNER_SLOTS_PER_OWNER;
use serde_json::{json, Value};
use std::{path::Path, rc::Rc, sync::Arc, time::Instant};

#[path = "pro_model_slots.rs"]
mod slots;
#[path = "pro_model_packed_slots.rs"]
mod packed_slots;
#[path = "pro_decode_timing.rs"]
mod decode_timing;
#[path = "pro_model_sampled_head.rs"]
mod sampled_head;
#[path = "pro_model_b32_attention_graph.rs"]
mod b32_attention_graph;
#[path = "pro_model_b32_graph.rs"]
mod b32_graph;
pub use b32_graph::{B32GraphAssets, B32LowerGraphAssets, B32GraphMhcAssets, B32GraphProjectionAssets};
pub use slots::{episode_retire_enabled, B32WitnessCommand, B32WitnessEvent, B32_LIVE_MAX_REPLAYS};
#[path = "pro_model_b32_input.rs"]
mod b32_input;
#[path = "pro_model_b32_overlap_device.rs"]
mod b32_overlap_device;
#[path = "pro_model_b32_score.rs"]
mod b32_score;
#[path = "pro_model_full_prefill.rs"]
mod full_prefill;
#[path = "pro_model_nextn.rs"]
mod nextn;
#[path = "pro_model_verify.rs"]
mod verify;
pub use full_prefill::ProFullPrefillArtifacts;
use packed_slots::PackedSlotBackend;
use slots::SlotEpoch;
#[path = "pro_model_tp_head.rs"]
mod tp_head;
#[path = "pro_model_device_sampling.rs"]
mod device_sampling;
#[path = "pro_model_b32_terminal_graph.rs"]
mod b32_terminal_graph;
use tp_head::TpHead;
struct Block {
    attention: ProAttentionRuntime,
    secondary_attention: Option<ProAttentionRuntime>,
    packed_extra_attention: Vec<Option<ProAttentionRuntime>>,
    ffn: ProFfnBoundary,
    packed_experts: Option<ProMegaMoeLayer>,
}

/// R2 D-1: the checkpoint's NextN (MTP) block, loaded as layer 61 when
/// `IG_PRO_NEXTN=1`. It is kept outside `ProModel.blocks`, which stays the 61
/// main layers. Input: `e_proj(enorm(embed(token))) + h_proj(hnorm(h))` per mHC
/// stream, where h is the main model's pre-head residual; output through its own
/// mHC head and norm into the shared TP head.
struct ProNextn {
    block: Block,
    e_proj: super::pro_gemm::ProFp8Matrix,
    h_proj: super::pro_gemm::ProFp8Matrix,
    enorm: ProRmsNorm,
    hnorm: ProRmsNorm,
    head_hc: ProHcContext,
    head_norm: ProRmsNorm,
}
impl Block {
    fn wide_packed_slot_mut(&mut self, slot: usize) -> Result<&mut ProAttentionRuntime> {
        if slot == 0 {
            return Ok(&mut self.attention);
        }
        self.packed_extra_attention
            .get_mut(slot - 1)
            .and_then(Option::as_mut)
            .ok_or("Pro packed attention slot is unreserved".into())
    }

    fn attention_slot_mut(&mut self, slot: usize) -> Result<&mut ProAttentionRuntime> {
        match slot {
            0 => Ok(&mut self.attention),
            1 => self
                .secondary_attention
                .as_mut()
                .ok_or("Pro secondary attention slot is unreserved".into()),
            _ => Err("Pro attention slot index exceeds rank capacity".into()),
        }
    }
}
pub struct ProRuntimeStep {
    pub logits: Option<Vec<f32>>,
    pub position: usize,
    pub owned_pairs: usize,
    pub seconds: f64,
}
/// Non-overlapping wall-clock intervals between model loader stages.
#[derive(Default, serde::Serialize)]
struct ModelLoadStages {
    owner_and_nccl: f64,
    checkpoint: f64,
    frequency: f64,
    runtime: f64,
    experts_read_upload: f64,
    routed_repack_and_shared_input: f64,
    ffn_and_shared: f64,
    attention: f64,
    embedding: f64,
    head_and_finalize: f64,
}

fn finish_load_stage(edge: &mut Instant, accumulated_seconds: &mut f64) {
    let now = Instant::now();
    *accumulated_seconds += now.duration_since(*edge).as_secs_f64();
    *edge = now;
}

pub struct ProModel {
    // Drop graph execs before their shared CUDA model/cache owners.
    b32_live_buckets: Vec<b32_graph::B32GraphBucket>,
    /// R2 D-3: the MTP verify graph (`IG_PRO_VERIFY_GRAPH=1`), parked between episodes.
    b32_verify_bucket: Option<b32_graph::B32VerifyBucket>,
    /// The long verify graph (long residents, to 1,048,576 positions), beside the short one
    /// when the long region is open (`IG_PRO_LONG_POOL_PAGES` > 0).
    b32_verify_bucket_long: Option<b32_graph::B32VerifyBucket>,
    /// R2 E-4 F1 (`IG_PRO_JOURNAL_RESIDENT=1`): the live C4 index journal
    /// buffers, kept between graph episodes instead of freed and reallocated.
    b32_journal_buffers: Option<slots::B32JournalBuffers>,
    transport: ProNccl,
    context: ProDeepGemmContext,
    blocks: Vec<Block>,
    /// R2 D-1: the NextN block when `IG_PRO_NEXTN=1`.
    nextn: Option<ProNextn>,
    embedding: ProEmbedding,
    head_hc: ProHcContext,
    head_norm: ProRmsNorm,
    head: Option<ProF32Matrix>,
    tp_head: Option<TpHead>,
    b32_sampled_head: Option<sampled_head::SampledHead>,
    b32_ffn_rms: Option<ProFfnRmsB32>,
    source: Arc<ProCheckpoint>,
    /// Long geometry: the long frequency tables (`IG_PRO_LONG_FREQUENCY_CACHE`), loaded only
    /// when the long region is on (`IG_PRO_LONG_POOL_PAGES` > 0). The short geometry keeps the
    /// 9472 tables its packed attention and full prefill load.
    long_rotary: Option<Arc<ProRotaryCache>>,
    owner: ProOperatorOwner,
    rank: ProRank,
    position: usize,
    epoch: u64,
    max_context: usize,
    healthy: bool,
    gathered_expert_batch: bool,
    slot_epoch: Option<SlotEpoch>,
    packed_backend: Option<PackedSlotBackend>,
    packed_experts: Option<ProMegaMoeRuntime>,
    pub load_seconds: f64,
    load_stage_seconds: ModelLoadStages,
    pub expert_bytes: u64,
    expert_load_pipeline: super::ProLoadPipelineStats,
    pub total_owned_pairs: u64,
}
fn allocate(owner: &ProOperatorOwner, bytes: usize) -> Result<DeviceBuf> {
    owner.budget(bytes.max(4) as u64)?;
    Ok(DeviceBuf::alloc(bytes.max(4))?)
}
fn zero(owner: &ProOperatorOwner, bytes: usize) -> Result<DeviceBuf> {
    let mut out = allocate(owner, bytes)?;
    let n = out.bytes();
    ig_kernels::zero_async(&mut out, n)?;
    ig_kernels::sync_per_thread()?;
    Ok(out)
}
fn slice_copy(
    owner: &ProOperatorOwner,
    source: &DeviceBuf,
    offset: usize,
    bytes: usize,
) -> Result<DeviceBuf> {
    if source.device() != owner.device
        || source.is_pinned()
        || offset.checked_add(bytes).is_none_or(|n| n > source.bytes())
    {
        return Err("Pro resident slice exceeds its source owner".into());
    }
    let mut out = allocate(owner, bytes)?;
    let call = ig_kernels::copy_d2d_async(&mut out, 0, source, offset, bytes);
    let done = ig_kernels::sync_per_thread();
    call?;
    done?;
    Ok(out)
}
// Opt-in host-wall decomposition; no CUDA calls or extra synchronization.
struct ProStepWallTimings {
    enabled: bool,
    seconds: [f64; 9],
    expert_calls: usize,
    gathered_batches: usize,
    bounded_layers: usize,
    batch_histogram: [usize; 8],
}
impl ProStepWallTimings {
    fn new() -> Self {
        Self {
            enabled: std::env::var("IG_PRO_STEP_WALL").as_deref() == Ok("1"),
            seconds: [0.0; 9],
            expert_calls: 0,
            gathered_batches: 0,
            bounded_layers: 0,
            batch_histogram: [0; 8],
        }
    }
    fn start(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }
    fn end(&mut self, stage: usize, edge: Option<Instant>) {
        if let Some(edge) = edge {
            self.seconds[stage] += edge.elapsed().as_secs_f64();
        }
    }
    fn emit(&self, frame: (usize, u64, usize, usize, [usize; 8]), total: f64) {
        if !self.enabled {
            return;
        }
        let (rank, epoch, begin, rows, sizes) = frame;
        let names = [
            "setup",
            "attention",
            "ffn_prepare",
            "shared_ffn",
            "dispatch",
            "routed_experts",
            "combine",
            "ffn_finish",
            "head",
        ];
        let stages = names
            .into_iter()
            .zip(self.seconds)
            .map(|(name, value)| (name.to_owned(), json!(value)))
            .collect::<serde_json::Map<_, _>>();
        eprintln!(
            "PRO_STEP_WALL {}",
            json!({
                "rank":rank,"epoch":epoch,"begin":begin,"rows":rows,"dp_rows":sizes,
                "layers":61,"expert_calls":self.expert_calls,"gathered_expert_batches":self.gathered_batches,
                "bounded_expert_layers":self.bounded_layers,"expert_batch_histogram":self.batch_histogram,"wall_s":total,
                "unattributed_s":total-self.seconds.iter().sum::<f64>(),"stages_s":stages,
                "clock":"host wall; existing synchronization only",
                "not_kernel_timings":true,"extra_cuda_calls":0
            })
        );
    }
}

pub fn pro_step_sizes(inputs: &[Vec<i32>]) -> Result<[usize; 8]> {
    if inputs.len() != 8 {
        return Err("Pro runtime needs exactly eight DP descriptors".into());
    }
    let mut sizes = [0; 8];
    for (rank, tokens) in inputs.iter().enumerate() {
        if !matches!(tokens.len(), 0 | 1 | 8 | 64 | 128)
            || tokens.iter().any(|&t| !(0..129280).contains(&t))
        {
            return Err("Pro DP token batch/ID outside native domain".into());
        }
        sizes[rank] = tokens.len();
    }
    if sizes.iter().sum::<usize>() == 0 {
        return Err("Pro runtime cannot launch an all-idle step".into());
    }
    Ok(sizes)
}
impl ProModel {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        checkpoint: &Path,
        runtime: &Path,
        frequencies: &Path,
        nccl_library: &Path,
        uid: &[u8],
        rank: ProRank,
        device: i32,
        max_context: usize,
        reserve: u64,
    ) -> Result<Self> {
        Self::load_with_megamoe(checkpoint, runtime, frequencies, nccl_library, uid, rank,
                               device, max_context, reserve, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_megamoe(
        checkpoint: &Path,
        runtime: &Path,
        frequencies: &Path,
        nccl_library: &Path,
        uid: &[u8],
        rank: ProRank,
        device: i32,
        max_context: usize,
        reserve: u64,
        packed_experts: Option<ProMegaMoeConfig<'_>>,
    ) -> Result<Self> {
        Self::load_with_woa_fp8(checkpoint, runtime, frequencies, nccl_library, uid, rank, device,
                                max_context, reserve, packed_experts, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_woa_fp8(
        checkpoint: &Path,
        runtime: &Path,
        frequencies: &Path,
        nccl_library: &Path,
        uid: &[u8],
        rank: ProRank,
        device: i32,
        max_context: usize,
        reserve: u64,
        packed_experts: Option<ProMegaMoeConfig<'_>>,
        woa_fp8: Option<ProWoaFp8Artifacts<'_>>,
    ) -> Result<Self> {
        Self::load_with_options(checkpoint, runtime, frequencies, nccl_library, uid, rank, device,
                                max_context, reserve, packed_experts, woa_fp8, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_options(
        checkpoint: &Path,
        runtime: &Path,
        frequencies: &Path,
        nccl_library: &Path,
        uid: &[u8],
        rank: ProRank,
        device: i32,
        max_context: usize,
        reserve: u64,
        packed_experts: Option<ProMegaMoeConfig<'_>>,
        woa_fp8: Option<ProWoaFp8Artifacts<'_>>,
        tp_head: bool,
    ) -> Result<Self> {
        let mmap_receipt_sha256 = match std::env::var("IG_PRO_EXPERT_MMAP").as_deref() {
            Ok("1") if packed_experts.is_some() => Some(std::env::var("PRO_CHECKPOINT_RECEIPT_SHA256")?),
            Ok("1") => return Err("Pro mmap expert loading requires packed MegaMoE".into()),
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("IG_PRO_EXPERT_MMAP must be 0 or 1".into()),
        };
        if tp_head && (packed_experts.is_none() || !ig_kernels::pro_native_ops::pro_bf16_available()) {
            return Err("Pro TP8 head requires native packed MegaMoE and IG_DENSE_LT=1".into());
        }
        if woa_fp8.is_some() && packed_experts.is_none() {
            return Err("Pro FP8 WoA requires the packed MegaMoE runtime".into());
        }
        if packed_experts.as_ref().is_some_and(|config| config.rank != rank || config.device != device) {
            return Err("Pro model and MegaMoE worker owners differ".into());
        }
        if max_context == 0 || max_context > 16384 || !max_context.is_multiple_of(128) {
            return Err("Pro deployment context must be 128-aligned within 16384".into());
        }
        let fused_wqkv = match std::env::var("IG_PRO_FUSED_PACKED_WQKV") {
            Ok(value) if value == "1" && packed_experts.is_some() && woa_fp8.is_some() => true,
            Ok(value) if value == "0" => false,
            Err(std::env::VarError::NotPresent) => false,
            _ => return Err("Pro fused packed WQKV requires packed MegaMoE and verified FP8 WoA".into()),
        };
        let gathered_expert_batch = match std::env::var("IG_PRO_MOE_GATHER_BATCH") {
            Ok(value) if value == "1" => true,
            Ok(value) if value == "0" => false,
            Err(std::env::VarError::NotPresent) => false,
            _ => return Err("IG_PRO_MOE_GATHER_BATCH must be0 or1".into()),
        };
        let begin = Instant::now();
        let mut edge = begin;
        let mut load_stages = ModelLoadStages::default();
        let trace = |phase: &str| {
            if std::env::var("IG_PRO_LOAD_TRACE").as_deref() == Ok("1") {
                eprintln!(
                    "PRO_LOAD rank={} phase={} elapsed_s={:.6}",
                    rank.rank(),
                    phase,
                    begin.elapsed().as_secs_f64()
                );
            }
        };
        trace("owner_begin");
        let owner = ProOperatorOwner::new(device, reserve)?;
        trace("nccl_begin");
        // NCCL is opened by path before any Torch-linked artifact
        // (the MegaMoE, compressor and C4 bridges below, the D-4a torch ops later), so
        // that libtorch_cuda reuses this copy; keep it first.
        let transport = ProNccl::new(nccl_library, uid, rank, device, reserve)?;
        finish_load_stage(&mut edge, &mut load_stages.owner_and_nccl);
        trace("checkpoint_begin");
        let source = Arc::new(ProCheckpoint::open(checkpoint)?);
        let expert_mmap_receipt = mmap_receipt_sha256.as_deref()
            .map(|sha256| source.verify_expert_mmap(sha256)).transpose()?;
        finish_load_stage(&mut edge, &mut load_stages.checkpoint);
        trace("rotary_begin");
        // The short tables (the 9472 asset) cover the static context; a long configuration's
        // positions past it read the long tables.
        let rotary = Arc::new(ProRotaryCache::load(&source, frequencies, super::static_context(max_context))?);
        let long_rotary = ProRotaryCache::load_long_if_enabled(&source, max_context)?.map(Arc::new);
        finish_load_stage(&mut edge, &mut load_stages.frequency);
        trace("deepgemm_begin");
        // Every DeepGEMM kernel comes precompiled (the runtime's AOT cache and the
        // rank's JIT cache); the runtime's compiler is the read-only stub.
        let context = ProDeepGemmContext::new(runtime, rank, device, reserve)?;
        let woa_fp8 = woa_fp8.map(|artifacts| ProWoaFp8Runtime::open(artifacts, device, reserve))
            .transpose()?.map(Rc::new);
        let packed_experts = packed_experts.map(ProMegaMoeRuntime::open).transpose()?;
        let mut scratch = packed_experts.as_ref()
            .map(ProMegaMoeRuntime::weight_scratch).transpose()?;
        finish_load_stage(&mut edge, &mut load_stages.runtime);
        trace("experts_begin");
        let resident = if let Some(receipt) = expert_mmap_receipt.as_ref() {
            source.load_rank_experts_mapped(rank, reserve, receipt)?
        } else {
            source.load_rank_experts(rank, None, reserve)?
        };
        if resident.experts.len() != source.loaded_layers() || !resident.dense.is_empty() {
            return Err("Pro production expert residency plan is incomplete or duplicated".into());
        }
        let expert_bytes = resident.uploaded_bytes;
        let expert_load_pipeline = resident.load_pipeline.clone();
        trace("experts_done");
        finish_load_stage(&mut edge, &mut load_stages.experts_read_upload);
        if crate::real::pro_r3_mega::enabled() {
            let rows = crate::real::pro_r3_mega::FULL_ROWS;
            crate::real::pro_r3_mega::install(rotary.prefix_bytes(0, rows)?, rotary.prefix_bytes(4, rows)?, rows)?;
        }
        let mut blocks = Vec::with_capacity(source.loaded_layers());
        for (layer, experts) in resident.experts.into_iter().enumerate() {
            if experts.layer != layer || experts.rank != rank {
                return Err("Pro production expert layer order/owner differs".into());
            }
            trace(&format!("block_{layer}_ffn_begin"));
            let (ffn, layer_experts) = if let Some(runtime) = &packed_experts {
                let fused_shared = runtime.mode() == ProMegaMoeMode::W4A8;
                let shared = if fused_shared {
                    let prefix = super::pro_native::layer_prefix(layer);
                    let read = |role| -> Result<_> {
                        let name = format!("{prefix}ffn.shared_experts.{role}.weight");
                        let mut host = source.read(rank, &name)?;
                        // R3 FP4 accuracy simulation (block scales: the bridge requant reads them per block).
                        if let (Some("shared"), crate::real::pro_native::ProHostTensor::Fp8(layout)) =
                            (crate::real::pro_r3_fp4_sim::role_of(&name), &mut host)
                        {
                            if crate::real::pro_r3_fp4_sim::wants("shared") {
                                let (rows, cols, tma) = (layout.rows, layout.cols, layout.tma_mn);
                                let stats = crate::real::pro_r3_fp4_sim::simulate_role(
                                    "shared", &mut layout.weight, &mut layout.sf_packed, rows, cols,
                                    |row, block| (block / 4) * tma + row,
                                )?;
                                crate::real::pro_r3_fp4_sim::record(stats);
                            }
                        }
                        host.upload()
                    };
                    Some(ProMegaMoeSharedInputs {
                        gate: read("w1")?,
                        up: read("w3")?,
                        down: read("w2")?,
                        // The pinned B200 recipe uses DeepGEMM block-FP8 and
                        // requantizes both projections before shared fusion.
                        requantize_for_reference: true,
                    })
                } else {
                    None
                };
                let layer_experts = runtime.prepare_layer(
                    experts, shared, scratch.as_mut().ok_or("MegaMoE weight scratch absent")?,
                )?;
                finish_load_stage(&mut edge, &mut load_stages.routed_repack_and_shared_input);
                let ffn = ProFfnBoundary::load_packed(
                    Arc::clone(&source), &context, rank, layer, runtime, device, reserve,
                )?;
                (ffn, Some(layer_experts))
            } else {
                (ProFfnBoundary::load(Arc::clone(&source), &context, rank, layer, experts,
                                      device, reserve)?, None)
            };
            finish_load_stage(&mut edge, &mut load_stages.ffn_and_shared);
            trace(&format!("block_{layer}_attention_begin"));
            let mut attention = ProAttentionRuntime::load_with_woa(
                Arc::clone(&source),
                &context,
                rank,
                layer,
                device,
                reserve,
                max_context,
                // Long geometry: the slots gather rotary rows from the long tables, whose first 9472
                // rows are the short tables byte for byte (pro_rotary_cache::check_short_prefix), so
                // short positions read the same bytes and long ones resolve.
                Arc::clone(long_rotary.as_ref().unwrap_or(&rotary)),
                woa_fp8.as_ref(),
            )?;
            if fused_wqkv {
                attention.load_packed_fused_wqkv(&context)?;
            }
            if layer < 61 {
                attention.register_r3_mega()?;
            }
            trace(&format!("block_{layer}_done"));
            blocks.push(Block {
                attention,
                secondary_attention: None,
                packed_extra_attention: Vec::new(),
                ffn,
                packed_experts: layer_experts,
            });
            finish_load_stage(&mut edge, &mut load_stages.attention);
        }
        crate::real::pro_r3_mega::self_check()?;
        crate::real::pro_r3_mega::verify_switch()?;
        crate::real::pro_r3_fp4_sim::report();
        // The NextN block was built by the same per-layer loaders as layer 61.
        let nextn = if blocks.len() > 61 {
            let block = blocks.pop().expect("NextN block present");
            trace("nextn_begin");
            Some(ProNextn {
                block,
                e_proj: context.load_fp8(Arc::clone(&source), "mtp.0.e_proj.weight")?,
                h_proj: context.load_fp8(Arc::clone(&source), "mtp.0.h_proj.weight")?,
                enorm: ProRmsNorm::load(Arc::clone(&source), rank, "mtp.0.enorm.weight", device, reserve)?,
                hnorm: ProRmsNorm::load(Arc::clone(&source), rank, "mtp.0.hnorm.weight", device, reserve)?,
                head_hc: ProHcContext::load(Arc::clone(&source), rank, ProHcRole::NextnHead, device, reserve)?,
                head_norm: ProRmsNorm::load(Arc::clone(&source), rank, "mtp.0.norm.weight", device, reserve)?,
            })
        } else {
            None
        };
        trace("embedding_begin");
        let embedding = ProEmbedding::load(Arc::clone(&source), rank, device, reserve)?;
        finish_load_stage(&mut edge, &mut load_stages.embedding);
        trace("head_hc_begin");
        let head_hc =
            ProHcContext::load(Arc::clone(&source), rank, ProHcRole::Head, device, reserve)?;
        trace("head_norm_begin");
        let head_norm =
            ProRmsNorm::load(Arc::clone(&source), rank, "norm.weight", device, reserve)?;
        trace("head_matrix_begin");
        let (head, tp_head) = if tp_head {
            (None, Some(TpHead::load(&source, rank, &owner)?))
        } else {
            (Some(ProF32Matrix::load(Arc::clone(&source), rank, "head.weight", device, reserve)?), None)
        };
        trace("head_matrix_done");
        // The shared cuBLASLt workspace is resident before any pool or graph
        // sizes itself against the remaining HBM.
        super::pro_ops::ensure_lt_workspace(&owner)?;
        owner.budget(0)?;
        // The Torch-linked bridges opened above must have reused the NCCL opened first.
        crate::real::pro_nccl::assert_single_nccl("after the model load")?;
        finish_load_stage(&mut edge, &mut load_stages.head_and_finalize);
        Ok(Self {
            b32_live_buckets: Vec::new(),
            b32_verify_bucket: None,
            b32_verify_bucket_long: None,
            b32_journal_buffers: None,
            transport,
            context,
            blocks,
            nextn,
            embedding,
            head_hc,
            head_norm,
            head,
            b32_sampled_head: None,
            b32_ffn_rms: None,
            tp_head,
            source,
            long_rotary,
            owner,
            rank,
            position: 0,
            epoch: 0,
            max_context,
            healthy: true,
            gathered_expert_batch,
            slot_epoch: None,
            packed_backend: None,
            packed_experts,
            load_seconds: edge.duration_since(begin).as_secs_f64(),
            load_stage_seconds: load_stages,
            expert_bytes,
            expert_load_pipeline,
            total_owned_pairs: 0,
        })
    }
    pub fn tp_head_enabled(&self) -> bool {
        self.tp_head.is_some()
    }

    /// Long geometry: the long frequency tables (main for ratio 0, compressed for C4 / C128;
    /// [`ProRotaryCache::table`]), when the long region is on.
    pub fn long_rotary(&self) -> Option<&Arc<ProRotaryCache>> {
        self.long_rotary.as_ref()
    }

    pub fn megamoe_mode(&self) -> Option<ProMegaMoeMode> {
        self.packed_experts.as_ref().map(ProMegaMoeRuntime::mode)
    }

    /// Qualify one W4A8 official FFN tail without consuming a serving slot.
    /// The worker invokes this diagnostic on all eight ranks simultaneously.
    pub fn verify_w4a8_b32_ffn_tail_graph(&mut self) -> Result<Value> {
        self.verify_b32_ffn_graph(ProMegaMoeMode::W4A8, false)
    }

    pub fn verify_w4a8_b32_hash_ffn_graph(&mut self) -> Result<Value> {
        self.verify_b32_ffn_graph(ProMegaMoeMode::W4A8, true)
    }

    pub fn verify_w4a4_b32_shared_ffn_graph(&mut self) -> Result<Value> {
        self.verify_b32_ffn_graph(ProMegaMoeMode::W4A4, false)
    }

    fn verify_b32_ffn_graph(&mut self, mode: ProMegaMoeMode, route_hash: bool) -> Result<Value> {
        self.owner.check()?;
        if !self.healthy || self.slot_epoch.is_some() || self.position != 0
            || self.megamoe_mode() != Some(mode)
            || (mode == ProMegaMoeMode::W4A4
                && !self.packed_experts.as_ref().is_some_and(ProMegaMoeRuntime::uses_upstream_shared))
        {
            return Err("Pro B32 FFN tail graph requires a fresh worker with the pinned shared mode".into());
        }
        let layer = 2;
        let bridge = self.packed_backend.as_ref().ok_or("Pro FFN graph requires packed assets")?
            .runtime.flash_graph_bridge();
        let ffn = &self.blocks[layer].ffn;
        let weights = self.blocks[layer].packed_experts.as_ref().ok_or("Pro FFN graph weights absent")?;
        let tokens = [0, 1].map(|step| (0..32).map(|row| {
            1200 + self.rank.rank() as i32 * 64 + step * 512 + row
        }).collect::<Vec<_>>());
        let activations = [self.embed_residual(&tokens[0])?, self.embed_residual(&tokens[1])?];
        let prepared = [ffn.prepare_packed(&activations[0], &tokens[0])?,
                        ffn.prepare_packed(&activations[1], &tokens[1])?];
        let input = zero(&self.owner, 4)?;
        let mut output = allocate(&self.owner, 32)?;
        let mut barrier = || self.transport.all_gatherv(
            &input, &mut output, [1; 8], 1, ProCollectiveDtype::I32,
        );
        let runtime = self.packed_experts.as_mut().ok_or("Pro FFN graph runtime absent")?;
        let mut expected = Vec::with_capacity(2);
        for batch in &prepared {
            barrier()?;
            let check = ffn.run_packed(&self.context, batch, runtime.output_kind(), |input, output| {
                // The eager boundary keeps both owners through its stream drain.
                unsafe { runtime.enqueue_packed(weights, input, output) }
            })?;
            let combined = (mode == ProMegaMoeMode::W4A4)
                .then(|| check.branch.read_bytes()).transpose()?;
            expected.push((check.residual.read_bytes()?, combined));
        }
        let mut graph = super::pro_block_ffn::ProFfnTailGraph::capture(
            ffn, bridge, &self.context, runtime, weights, &prepared[0], route_hash.then_some(&tokens[0][..]),
            &mut barrier,
        )?;
        let mut changed = false;
        let mut first = None;
        let mut exact = true;
        let mut combined_exact = true;
        // Finish both replay barriers before checking for observable drift, so a
        // numeric mismatch on one rank cannot strand peers at the second replay.
        let mut routing_exact = true;
        for ((batch, ids), (expected, combined)) in prepared.iter().zip(&tokens).zip(expected) {
            let (result, routes) = graph.replay(batch, route_hash.then_some(&ids[..]), &mut barrier)?;
            let data = result.read_bytes()?;
            exact &= data == expected;
            routing_exact &= routes;
            if let Some(first) = &first {
                changed = first != &data;
            } else {
                first = Some(data);
            }
            if let Some(combined) = combined {
                combined_exact &= graph.combined_branch_exact(&combined)?;
            }
        }
        drop(graph);
        barrier()?;
        if !exact || !combined_exact || !routing_exact || !changed {
            return Err("Pro B32 FFN graph output/routing differs from same-input eager or did not change".into());
        }
        let mut proof = json!({
            "layer": layer, "rows": 32, "ep_ranks": 8, "replays": 2,
            "stages": ["w4a8_predispatch", "routed_and_fused_shared", "mhc_post"],
            "prepared_inputs_outside_graph": true,
            "same_input_eager_exact": exact, "output_changed": changed,
        });
        if route_hash {
            proof["stages"] = json!([
                "bf16_router_logits", "device_hash_topk", "w4a8_predispatch",
                "routed_and_fused_shared", "mhc_post",
            ]);
            proof["router_gemm_rows"] = json!(32);
            proof["routes_prepared_outside_graph"] = json!(false);
            proof["same_input_eager_routes_exact"] = json!(routing_exact);
        }
        if mode == ProMegaMoeMode::W4A4 {
            proof["stages"] = json!([
                "shared_hidden_fp8_quant", "shared_gate_up_fp8", "shared_swiglu_clamp",
                "shared_middle_fp8_quant", "shared_down_fp8", "w4a4_predispatch",
                "w4a4_routed", "routed_plus_shared_bf16", "mhc_post",
            ]);
            proof["routes_prepared_outside_graph"] = json!(true);
            proof["capture_shared_and_routed_streams"] = json!("fork_join");
            proof["same_input_eager_combined_branch_exact"] = json!(combined_exact);
        }
        Ok(proof)
    }

    pub fn shutdown_megamoe(&mut self) -> Result<()> {
        if self.packed_experts.is_none() {
            return Ok(());
        }
        if self.slot_epoch.as_ref().is_some_and(SlotEpoch::packed_in_flight) {
            return Err("Pro MegaMoE worker has an unfinished packed step at shutdown".into());
        }
        // Graph nodes may hold MegaMoE VMM and NCCL registrations.
        self.discard_b32_live_graph()?;
        let runtime = self.packed_experts.as_mut().expect("checked MegaMoE owner");
        runtime.shutdown(|| {
            let input = zero(&self.owner, 4)?;
            let mut output = allocate(&self.owner, 32)?;
            self.transport.all_gatherv(&input, &mut output, [1; 8], 1, ProCollectiveDtype::I32)
        })
    }

    /// Reserve the second request's attention state on this rank. Install it
    /// only after all layers succeed, so a failed reservation leaves slot zero
    /// usable. The legacy worker does not request or dispatch to this slot.
    pub fn reserve_additional_attention_slot(&mut self) -> Result<()> {
        self.owner.check()?;
        if self
            .blocks
            .iter()
            .all(|block| block.secondary_attention.is_some())
        {
            return Ok(());
        }
        let additional = self
            .blocks
            .iter()
            .map(|block| block.attention.allocate_slot())
            .collect::<Result<Vec<_>>>()?;
        for (block, attention) in self.blocks.iter_mut().zip(additional) {
            block.secondary_attention = Some(attention);
        }
        Ok(())
    }

    /// Allocate an extra wide packed slot on demand, across all layers.
    /// An incomplete allocation never installs part of a slot.
    fn reserve_wide_packed_attention_slot(&mut self, slot: usize) -> Result<()> {
        self.owner.check()?;
        if !(1..self.slot_capacity()).contains(&slot) {
            return Err("Pro wide packed attention slot index differs".into());
        }
        let index = slot - 1;
        // R2 D: the NextN block keeps per-slot attention state like a main layer.
        if self.blocks.iter().chain(self.nextn.iter().map(|nextn| &nextn.block)).all(|block| {
            block.packed_extra_attention.get(index).is_some_and(Option::is_some)
        }) {
            return Ok(());
        }
        let additional = self.blocks.iter().chain(self.nextn.iter().map(|nextn| &nextn.block))
            .map(|block| block.attention.allocate_packed_slot())
            .collect::<Result<Vec<_>>>()?;
        let nextn = self.nextn.iter_mut().map(|nextn| &mut nextn.block);
        for (block, attention) in self.blocks.iter_mut().chain(nextn).zip(additional) {
            if block.packed_extra_attention.len() <= index {
                block.packed_extra_attention.resize_with(index + 1, || None);
            }
            block.packed_extra_attention[index] = Some(attention);
        }
        Ok(())
    }

    pub fn descriptor(&self) -> Result<Value> {
        self.owner.check()?;
        let (free, total) = ig_kernels::mem_info(self.owner.device)?;
        let mut descriptor = json!({"rank":self.rank.rank(),"device":self.owner.device,"attention_dp":8,"attention_tp":1,
            "expert_parallel":8,"pipeline_parallel":1,"first_expert":self.rank.first_expert(),"end_expert":self.rank.end_expert(),
            "layers":self.blocks.len(),"tensor_count":self.source.tensor_count(),"expert_device_bytes":self.expert_bytes,
            "head_source_dtype":"BF16","head_compute_dtype":"F32","expert_dtype":"MXFP4","dense_dtype":"FP8_E4M3_UE8M0",
            "combine_dtype":"F32","kv_logical_dtype":"BF16_QAT","weight_offload":false,"mtp":false,"nextn":self.nextn.is_some(),
            "max_context":self.max_context,"free_bytes":free,"total_bytes":total,"load_seconds":self.load_seconds,
            "nccl_version":self.transport.version,"dispatch_calls":self.transport.dispatch_calls,"combine_calls":self.transport.combine_calls,
            "load_stage_seconds":self.load_stage_seconds,
            "expert_load_pipeline":self.expert_load_pipeline,"gathered_expert_batching":self.gathered_expert_batch,"position":self.position,"epoch":self.epoch,"healthy":self.healthy});
        if self.tp_head_enabled() {
            descriptor["head_compute_dtype"] = json!("BF16");
            descriptor["head_accumulation_dtype"] = json!("F32");
            descriptor["head_output_dtype"] = json!("BF16");
            descriptor["head_tp"] = json!(8);
            descriptor["head_backend"] = json!(tp_head::HEAD_BACKEND);
            if let Some(head) = &self.tp_head {
                descriptor["device_sampling"] = json!({
                    "built": cfg!(feature = "device-sampling"), "window_rows": device_sampling::WINDOW,
                    "device_bytes": device_sampling::DeviceSampler::DEVICE_BYTES, "draws": head.sampled_draws(),
                });
            }
        }
        if let Some(runtime) = &self.packed_experts {
            descriptor["combine_dtype"] = json!("BF16");
            descriptor["expert_mode"] = json!(runtime.mode().name());
            if runtime.uses_upstream_shared() {
                descriptor["w4a4_shared"] = json!({"gate_up_n": 6144, "decode_rows": 32, "source": "sglang-297e54fd105e"});
            }
            descriptor["expert_workspace_bytes"] = json!(runtime.workspace_bytes());
        }
        if let Some(head) = &self.b32_sampled_head {
            descriptor["b32_sampled_head"] = head.descriptor();
        }
        if let Some(backend) = &self.packed_backend {
            if backend.b32_attention_prepare.is_some() || backend.b32_attention_finish.is_some() {
                descriptor["rank_local_b32_decode"] = json!({
                    "rows_per_rank": MAX_PLANNER_SLOTS_PER_OWNER,
                    "prepare_launches": backend.rank_local_b32_prepare_launches,
                    "finish_launches": backend.rank_local_b32_finish_launches,
                });
            }
            if let Some(graph) = backend.layers.iter().find_map(|layer| layer.c4_graph_descriptor()) {
                descriptor["packed_c4_layer_graph"] = graph;
            }
            if let Some(c4) = backend.runtime.c4_index_counters(&backend.layers) {
                descriptor["packed_c4_index"] = c4;
            }
        }
        Ok(descriptor)
    }
    pub fn set_gathered_expert_batch_for_diagnostic(
        &mut self,
        epoch: u64,
        enabled: bool,
    ) -> Result<()> {
        self.owner.check()?;
        if std::env::var("IG_PRO_AB_CONTROL").as_deref() != Ok("1")
            || !self.healthy
            || self.epoch != epoch
            || self.position != 0
        {
            return Err(
                "Pro diagnostic expert batching can change only after an authorized reset".into(),
            );
        }
        self.gathered_expert_batch = enabled;
        Ok(())
    }
    pub fn reset(&mut self, epoch: u64) -> Result<()> {
        self.owner.check()?;
        if epoch <= self.epoch {
            return Err("Pro request epoch must increase".into());
        }
        if self.slot_epoch.is_some() && !self.healthy {
            return Err("Pro poisoned slot cohort must restart".into());
        }
        if self.slot_epoch.as_ref().is_some_and(SlotEpoch::packed_in_flight) {
            return Err("Pro packed slot step must commit before reset".into());
        }
        self.healthy = false;
        self.discard_b32_live_graph()?;
        for block in self.blocks.iter_mut().chain(self.nextn.iter_mut().map(|nextn| &mut nextn.block)) {
            block.attention.reset()?;
            if let Some(attention) = &mut block.secondary_attention {
                attention.reset()?;
            }
            for attention in block.packed_extra_attention.iter_mut().flatten() {
                attention.reset()?;
            }
        }
        self.position = 0;
        self.epoch = epoch;
        self.slot_epoch = None;
        self.healthy = true;
        Ok(())
    }
    fn embed_residual(&self, tokens: &[i32]) -> Result<ProBf16Activation> {
        let m = tokens.len();
        let embed = self.embedding.gather(tokens)?.round_bf16()?;
        let mut data = allocate(&self.owner, m * 28672 * 2)?;
        let copy = if m <= 8192 {
            ig_kernels::pro_native_ops::pro_broadcast_hc4_async(&mut data, embed.buffer(), m)
                .map_err(Into::into)
        } else {
            // Legacy long-context callers retain their admitted row domain.
            (|| -> Result<()> {
                for row in 0..m {
                    for lane in 0..4 {
                        ig_kernels::copy_d2d_async(
                            &mut data, (row * 4 + lane) * 7168 * 2,
                            embed.buffer(), row * 7168 * 2, 7168 * 2,
                        )?;
                    }
                }
                Ok(())
            })()
        };
        let done = ig_kernels::sync_per_thread();
        copy?;
        done?;
        Ok(ProBf16Activation {
            data,
            rows: m,
            cols: 28672,
            owner: self.owner.child(),
        })
    }

    /// Open this rank's padding dump when a diagnostic recipe
    /// sets `IG_PRO_PADDING_DUMP` (no effect otherwise).
    /// Per-rank op markers and a signal report when a
    /// diagnostic recipe sets `IG_PRO_CRASH_DIAG` (no effect otherwise).
    pub fn enable_crash_diag(&self) -> Result<()> {
        match super::pro_crash_diag::requested()? {
            Some(root) => super::pro_crash_diag::install(&root, self.rank.rank()),
            None => Ok(()),
        }
    }

    pub fn enable_padding_dump(&self) -> Result<()> {
        match super::pro_padding_dump::requested()? {
            Some(root) => super::pro_padding_dump::open(&root, self.rank.rank()),
            None => Ok(()),
        }
    }

    pub fn enable_w4a4_parity_trace(&self, root: Option<&Path>) -> Result<()> {
        use super::pro_parity_trace as trace;
        if !trace::requested()? {
            return Ok(());
        }
        if self.megamoe_mode() != Some(ProMegaMoeMode::W4A4) || self.slot_capacity() != 32 {
            return Err("Pro parity trace requires W4A4 MegaMoE with 32 packed slots".into());
        }
        trace::open(root.ok_or("Pro parity trace directory is absent")?, self.rank.rank())
    }

    fn last_logits_device(&self, residual: &ProBf16Activation) -> Result<ProF32Activation> {
        let m = residual.rows;
        let last = ProBf16Activation {
            data: slice_copy(
                &self.owner,
                residual.buffer(),
                (m - 1) * 28672 * 2,
                28672 * 2,
            )?,
            rows: 1,
            cols: 28672,
            owner: self.owner.child(),
        };
        let pre = self.head_hc.pre(&last)?;
        let normalized = self.head_norm.apply_bf16(&pre.activation)?;
        super::pro_parity_trace::row("head_input", normalized.buffer(), 7168 * 2, false)?;
        self.head.as_ref().ok_or("Pro F32 head is not resident")?
            .apply(&normalized.widen_f32()?)
    }

    fn last_logits(&self, residual: &ProBf16Activation) -> Result<Vec<f32>> {
        let values = self.last_logits_device(residual)?
            .read_bits()?
            .into_iter()
            .map(f32::from_bits)
            .collect::<Vec<_>>();
        if values.len() != 129280 || values.iter().any(|v| !v.is_finite()) {
            return Err("Pro full-model logits extent/nonfinite failure".into());
        }
        Ok(values)
    }

    pub fn forward(
        &mut self,
        epoch: u64,
        inputs: &[Vec<i32>],
        need_logits: bool,
    ) -> Result<ProRuntimeStep> {
        if self.packed_experts.is_some() {
            return Err("Pro MegaMoE worker requires packed slot steps".into());
        }
        self.owner.check()?;
        if self.slot_epoch.is_some() {
            return Err("Pro legacy forward cannot run in a slot epoch".into());
        }
        let sizes = pro_step_sizes(inputs)?;
        let m = sizes[self.rank.rank()];
        if !self.healthy
            || epoch != self.epoch
            || self
                .position
                .checked_add(m)
                .is_none_or(|n| n > crate::pro_geometry::position_cap(self.max_context))
        {
            return Err("Pro full-model epoch/context invalid or poisoned".into());
        }
        self.healthy = false;
        let started = Instant::now();
        let mut timings = ProStepWallTimings::new();
        let edge = timings.start();
        let begin = self.position;
        let mut residual = if m > 0 {
            Some(self.embed_residual(&inputs[self.rank.rank()])?)
        } else {
            None
        };
        let mut owned_pairs = 0;
        let plan = ProCollectivePlan::new(sizes, self.rank, 7168, ProCollectiveDtype::Bf16)?;
        let dummy = zero(&self.owner, 4)?;
        timings.end(0, edge);
        for block in &mut self.blocks {
            let edge = timings.start();
            let attended = match residual.take() {
                Some(x) => Some(block.attention_slot_mut(0)?.run(&self.context, &x, begin)?),
                None => None,
            };
            timings.end(1, edge);
            let edge = timings.start();
            let prepared = match &attended {
                Some(x) => Some(block.ffn.prepare(x, &inputs[self.rank.rank()])?),
                None => None,
            };
            timings.end(2, edge);
            let edge = timings.start();
            let shared = match &prepared {
                Some(p) => Some(block.ffn.shared(&self.context, p)?),
                None => None,
            };
            timings.end(3, edge);
            let edge = timings.start();
            let mut hidden_all = allocate(&self.owner, plan.total * 7168 * 2)?;
            let mut ids_all = allocate(&self.owner, plan.total * 6 * 4)?;
            let mut weights_all = allocate(&self.owner, plan.total * 6 * 4)?;
            self.transport.all_gatherv(
                prepared.as_ref().map_or(&dummy, |p| p.hidden().buffer()),
                &mut hidden_all,
                sizes,
                7168,
                ProCollectiveDtype::Bf16,
            )?;
            self.transport.all_gatherv(
                prepared.as_ref().map_or(&dummy, |p| p.routing().ids()),
                &mut ids_all,
                sizes,
                6,
                ProCollectiveDtype::I32,
            )?;
            self.transport.all_gatherv(
                prepared
                    .as_ref()
                    .map_or(&dummy, |p| p.routing().weights().buffer()),
                &mut weights_all,
                sizes,
                6,
                ProCollectiveDtype::F32,
            )?;
            timings.end(4, edge);
            let edge = timings.start();
            let bounded = self.gathered_expert_batch
                && matches!(plan.total, 1 | 8 | 64 | 128 | 256 | 512 | 1024);
            let batches = if bounded {
                block.ffn.gathered_partitions(plan.total, &ids_all)?
            } else {
                sizes
                    .iter()
                    .enumerate()
                    .filter_map(|(dp, &rows)| (rows > 0).then_some((plan.offsets[dp], rows)))
                    .collect::<Vec<_>>()
            };
            if timings.enabled {
                timings.batch_histogram[batches.len() - 1] += 1;
                timings.bounded_layers += usize::from(bounded);
            }
            let partial = if bounded && batches.len() == 1 {
                let hidden = ProBf16Activation {
                    data: hidden_all,
                    rows: plan.total,
                    cols: 7168,
                    owner: self.owner.child(),
                };
                let weights = ProF32Activation {
                    data: weights_all,
                    rows: plan.total,
                    cols: 6,
                    owner: self.owner.child(),
                };
                if timings.enabled {
                    timings.expert_calls += 1;
                    timings.gathered_batches += 1;
                }
                let local =
                    block
                        .ffn
                        .local_native_gathered(&self.context, &hidden, &ids_all, &weights)?;
                owned_pairs += local.plan.rows.len();
                local.routed
            } else {
                let mut partial = zero(&self.owner, plan.total * 7168 * 4)?;
                for (offset, rows) in batches {
                    let hidden = ProBf16Activation {
                        data: slice_copy(
                            &self.owner,
                            &hidden_all,
                            offset * 7168 * 2,
                            rows * 7168 * 2,
                        )?,
                        rows,
                        cols: 7168,
                        owner: self.owner.child(),
                    };
                    let ids = slice_copy(&self.owner, &ids_all, offset * 6 * 4, rows * 6 * 4)?;
                    let weights = ProF32Activation {
                        data: slice_copy(&self.owner, &weights_all, offset * 6 * 4, rows * 6 * 4)?,
                        rows,
                        cols: 6,
                        owner: self.owner.child(),
                    };
                    if timings.enabled {
                        timings.expert_calls += 1;
                    }
                    let local = if bounded {
                        block
                            .ffn
                            .local_native_gathered(&self.context, &hidden, &ids, &weights)?
                    } else {
                        block
                            .ffn
                            .local_native(&self.context, &hidden, &ids, &weights)?
                    };
                    owned_pairs += local.plan.rows.len();
                    let copy = ig_kernels::copy_d2d_async(
                        &mut partial,
                        offset * 7168 * 4,
                        local.routed.buffer(),
                        0,
                        rows * 7168 * 4,
                    );
                    let done = ig_kernels::sync_per_thread();
                    copy?;
                    done?;
                }
                ProF32Activation {
                    data: partial,
                    rows: plan.total,
                    cols: 7168,
                    owner: self.owner.child(),
                }
            };
            timings.end(5, edge);
            let edge = timings.start();
            let mut global = ProF32Activation {
                data: allocate(&self.owner, m * 7168 * 4)?,
                rows: m,
                cols: 7168,
                owner: self.owner.child(),
            };
            self.transport
                .reduce_scatter_f32(partial.buffer(), &mut global.data, sizes, 7168)?;
            timings.end(6, edge);
            let edge = timings.start();
            if let (Some(prepared), Some(shared)) = (&prepared, &shared) {
                residual = Some(block.ffn.finish_native(prepared, &global, shared)?.residual);
                if block.attention.next_position() != begin + m {
                    return Err("Pro layer cache cursor differs from the request".into());
                }
            }
            timings.end(7, edge);
        }
        let edge = timings.start();
        let logits = if need_logits && m > 0 {
            let residual = residual.as_ref().ok_or("Pro final residual absent")?;
            Some(self.last_logits(residual)?)
        } else {
            None
        };
        timings.end(8, edge);
        self.position += m;
        self.total_owned_pairs += owned_pairs as u64;
        self.healthy = true;
        let total_s = started.elapsed().as_secs_f64();
        timings.emit((self.rank.rank(), epoch, begin, m, sizes), total_s);
        Ok(ProRuntimeStep {
            logits,
            position: self.position,
            owned_pairs,
            seconds: total_s,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn request_shapes_require_eight_owners_and_bounded_ids() {
        let mut x = vec![Vec::new(); 8];
        x[0] = vec![17; 128];
        assert_eq!(pro_step_sizes(&x).unwrap(), [128, 0, 0, 0, 0, 0, 0, 0]);
        x[7] = vec![129279];
        assert_eq!(pro_step_sizes(&x).unwrap()[7], 1);
        x[7][0] = 129280;
        assert!(pro_step_sizes(&x).is_err());
        assert!(pro_step_sizes(&vec![Vec::new(); 8]).is_err());
        assert!(pro_step_sizes(&vec![vec![1]; 7]).is_err());
        x[7] = vec![1; 2];
        assert!(pro_step_sizes(&x).is_err());
    }
}
