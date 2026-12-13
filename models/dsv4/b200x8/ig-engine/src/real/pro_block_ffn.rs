//! Pro P2 resolved FFN boundary and rank-local native expert qualification.
//! The explicit dispatch map is qualification-only host metadata. Activation
//! rows and routing weights stay on device. A packed backend can borrow
//! those outputs directly and reuse the model's shared and residual stages.
use super::pro_control_ops::ProFfnRmsB32;
use super::pro_f32_ops::{packed_ffn_block_rows_supported, PRO_WIDE_PACKED_FFN_ROWS};
use super::pro_megamoe_abi::pt_stream;
use super::pro_megamoe_runtime::FULL_PREFILL_ROWS;
use super::pro_megamoe_weights::ProSharedOps;
use super::pro_ops::ProOperatorOwner;
use super::{
    pro_swiglu, DeviceBuf, ProBf16Activation, ProCheckpoint, ProDeepGemmContext,
    ProDeviceExpertLayer, ProF32Activation, ProFp8Activation, ProFp8Matrix, ProHcContext, ProHcGates, ProHcRole,
    ProMxfp4Layer, ProRank, ProRmsNorm, ProRouter, ProRouting, Result,
};
use std::sync::Arc;

#[path = "pro_block_ffn_graph.rs"]
mod graph;
pub(super) use graph::ProFfnTailGraph;
#[allow(unused_imports)]
pub(super) use graph::{BorrowedFfnTail, CaptureFork, TailWorkspace as ProMhcB32TailWorkspace};
pub(super) use graph::{router_lanes_parallel, RouteLane, VerifyFfnInputs, VerifyMhcHalves, VerifyRouteHalves};

#[derive(Debug, PartialEq, Eq)]
pub struct ProDispatchRow {
    pub token: usize,
    pub route_slot: usize,
    pub sorted_slot: usize,
    pub physical_row: usize,
}
#[derive(Debug)]
pub struct ProExpertDispatchPlan {
    pub counts: [i32; 48],
    pub rows: Vec<ProDispatchRow>,
    m: usize,
    rank: ProRank,
}
/// Per-owner admission of the packed worker's masked EP path.
pub const PRO_PACKED_MASKED_SLOTS_PER_OWNER: usize = 8;

#[derive(Clone, Copy)]
enum ExpertRows {
    LegacyRank,
    LegacyGathered,
    SlotStep,
    PackedSlotStep,
}

impl ExpertRows {
    fn admits(self, rows: usize) -> bool {
        match self {
            Self::LegacyRank => matches!(rows, 1 | 8 | 64 | 128),
            Self::LegacyGathered => matches!(rows, 1 | 8 | 64 | 128 | 256 | 512 | 1024),
            Self::SlotStep => (1..=crate::pro_schedule::DP_OWNERS
                * crate::pro_schedule::MAX_SLOTS_PER_OWNER)
                .contains(&rows),
            Self::PackedSlotStep => (1..=crate::pro_schedule::DP_OWNERS
                * PRO_PACKED_MASKED_SLOTS_PER_OWNER)
                .contains(&rows),
        }
    }
}

impl ProExpertDispatchPlan {
    pub fn rank(&self) -> ProRank {
        self.rank
    }
    pub fn tokens(&self) -> usize {
        self.m
    }
    pub fn from_proof(rank: ProRank, m: usize, ids: &[i32], weights: &[u32]) -> Result<Self> {
        Self::from_proof_inner(rank, m, ids, weights, ExpertRows::LegacyRank)
    }
    pub(crate) fn from_gathered_proof(
        rank: ProRank,
        m: usize,
        ids: &[i32],
        weights: &[u32],
    ) -> Result<Self> {
        Self::from_proof_inner(rank, m, ids, weights, ExpertRows::LegacyGathered)
    }
    pub(crate) fn gathered_capacity(rank: ProRank, m: usize, ids: &[i32]) -> Result<bool> {
        if !matches!(m, 1 | 8 | 64 | 128 | 256 | 512 | 1024) {
            return Ok(false);
        }
        if ids.len() != m * 6 {
            return Err("Pro gathered expert IDs have an invalid extent".into());
        }
        let mut counts = [0usize; 48];
        for row in ids.chunks_exact(6) {
            let mut sorted = [0; 6];
            sorted.copy_from_slice(row);
            sorted.sort_unstable();
            if sorted.iter().any(|id| !(0..384).contains(id))
                || sorted.windows(2).any(|pair| pair[0] == pair[1])
            {
                return Err("Pro gathered expert IDs must be unique and in range".into());
            }
            for expert in sorted {
                let expert = expert as usize;
                if (rank.first_expert()..rank.end_expert()).contains(&expert) {
                    counts[expert - rank.first_expert()] += 1;
                }
            }
        }
        Ok(counts.iter().all(|&count| count <= 128))
    }
    pub(crate) fn gathered_partitions(
        rank: ProRank,
        rows: usize,
        ids: &[i32],
    ) -> Result<Vec<(usize, usize)>> {
        if !matches!(rows, 1 | 8 | 64 | 128 | 256 | 512 | 1024) || ids.len() != rows * 6 {
            return Err("Pro bounded gathered partition extent differs".into());
        }
        fn append(
            rank: ProRank,
            offset: usize,
            rows: usize,
            ids: &[i32],
            out: &mut Vec<(usize, usize)>,
        ) -> Result<()> {
            if ProExpertDispatchPlan::gathered_capacity(rank, rows, ids)? {
                out.push((offset, rows));
                return Ok(());
            }
            if rows <= 128 {
                return Err("Pro unique top-six routes exceeded a128-row expert chunk".into());
            }
            let half = rows / 2;
            append(rank, offset, half, &ids[..half * 6], out)?;
            append(rank, offset + half, half, &ids[half * 6..], out)
        }
        let mut out = Vec::new();
        append(rank, 0, rows, ids, &mut out)?;
        if out.is_empty()
            || out.len() > 8
            || out.iter().map(|(_, rows)| rows).sum::<usize>() != rows
        {
            return Err("Pro bounded gathered partition coverage differs".into());
        }
        Ok(out)
    }
    fn from_proof_inner(
        rank: ProRank,
        m: usize,
        ids: &[i32],
        weights: &[u32],
        domain: ExpertRows,
    ) -> Result<Self> {
        if !domain.admits(m)
            || ids.len() != m * 6
            || weights.len() != m * 6
            || weights
                .iter()
                .any(|&b| !f32::from_bits(b).is_finite() || f32::from_bits(b) < 0.0)
        {
            let message = match domain {
                ExpertRows::LegacyRank => {
                    "Pro FFN dispatch needs finite M1/8/64/128 top-six metadata"
                }
                ExpertRows::LegacyGathered | ExpertRows::SlotStep | ExpertRows::PackedSlotStep => {
                    "Pro gathered FFN dispatch needs finite bounded top-six metadata"
                }
            };
            return Err(message.into());
        }
        let mut sorted_slots = vec![0; m * 6];
        for token in 0..m {
            let mut pairs: Vec<_> = ids[token * 6..(token + 1) * 6]
                .iter()
                .copied()
                .enumerate()
                .collect();
            pairs.sort_unstable_by_key(|p| p.1);
            if pairs.iter().any(|p| !(0..384).contains(&p.1))
                || pairs.windows(2).any(|p| p[0].1 == p[1].1)
            {
                return Err(
                    "Pro FFN dispatch requires six unique in-range global expert IDs".into(),
                );
            }
            for (sorted, (slot, _)) in pairs.into_iter().enumerate() {
                sorted_slots[token * 6 + slot] = sorted;
            }
        }
        let mut counts = [0; 48];
        let mut rows = Vec::new();
        for expert in rank.first_expert()..rank.end_expert() {
            let group = expert - rank.first_expert();
            for token in 0..m {
                if let Some(slot) = ids[token * 6..(token + 1) * 6]
                    .iter()
                    .position(|&id| id == expert as i32)
                {
                    let row = counts[group] as usize;
                    if row >= 128 {
                        return Err("Pro FFN dispatch exceeded physical M128".into());
                    }
                    rows.push(ProDispatchRow {
                        token,
                        route_slot: slot,
                        sorted_slot: sorted_slots[token * 6 + slot],
                        physical_row: group * 128 + row,
                    });
                    counts[group] += 1;
                }
            }
        }
        Ok(Self {
            counts,
            rows,
            m,
            rank,
        })
    }
}

fn zero_bf16(owner: &ProOperatorOwner, rows: usize, cols: usize) -> Result<ProBf16Activation> {
    owner.budget((rows * cols * 2) as u64)?;
    let mut data = DeviceBuf::alloc(rows * cols * 2)?;
    let call = ig_kernels::zero_async(&mut data, rows * cols * 2);
    let done = ig_kernels::sync_per_thread();
    call?;
    done?;
    Ok(ProBf16Activation {
        data,
        rows,
        cols,
        owner: owner.child(),
    })
}
fn zero_f32(owner: &ProOperatorOwner, rows: usize, cols: usize) -> Result<ProF32Activation> {
    owner.budget((rows * cols * 4) as u64)?;
    let mut data = DeviceBuf::alloc(rows * cols * 4)?;
    let call = ig_kernels::zero_async(&mut data, rows * cols * 4);
    let done = ig_kernels::sync_per_thread();
    call?;
    done?;
    Ok(ProF32Activation {
        data,
        rows,
        cols,
        owner: owner.child(),
    })
}
pub struct ProFfnBoundary {
    source: Arc<ProCheckpoint>,
    rank: ProRank,
    layer: usize,
    hc: ProHcContext,
    norm: ProRmsNorm,
    pub(super) router: ProRouter,
    experts: Option<ProMxfp4Layer>,
    shared_weights: Option<SharedWeights>,
    owner: ProOperatorOwner,
}
enum SharedWeights {
    Separate([ProFp8Matrix; 3]),
    Upstream {
        gate_up: ProFp8Matrix,
        down: ProFp8Matrix,
        operators: ProSharedOps,
    },
}

pub struct ProFfnPrepared<'a> {
    hidden: ProBf16Activation,
    qualification_pre: Option<Vec<u8>>,
    gates: ProHcGates<'a>,
    routing: ProRouting,
    source: Arc<ProCheckpoint>,
    rank: ProRank,
    layer: usize,
}
impl ProFfnPrepared<'_> {
    pub fn qualification_pre(&self) -> Option<&[u8]> {
        self.qualification_pre.as_deref()
    }
    pub fn hidden(&self) -> &ProBf16Activation {
        &self.hidden
    }
    pub fn routing(&self) -> &ProRouting {
        &self.routing
    }
    pub fn post_mix(&self) -> &DeviceBuf {
        self.gates.post_buffer()
    }
    pub fn comb_mix(&self) -> &DeviceBuf {
        self.gates.comb_buffer()
    }
}
/// Compact device buffers. A zero-row participant has non-null placeholder
/// owners and still enters the packed expert collective.
pub struct ProFfnPackedInputs<'a> {
    pub logical_rows: usize,
    pub device: i32,
    pub hidden_bf16: &'a DeviceBuf,
    pub expert_ids_i32: &'a DeviceBuf,
    pub route_weights_f32: &'a DeviceBuf,
}

pub struct ProFfnPackedPrepared<'a>(ProFfnPrepared<'a>);

impl ProFfnPackedPrepared<'_> {
    /// Inert routes for the padding rows of padded prefill tails.
    pub(super) fn mask_padding_rows(&mut self, rows: impl IntoIterator<Item = std::ops::Range<usize>>) -> Result<()> {
        for range in rows {
            self.0.routing.mask_rows(range)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProFfnPackedOutput {
    /// W4A4's adapter returns only routed output.
    RoutedOnly,
    /// W4A8's adapter already incorporated the shared output.
    RoutedAndShared,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Preparation {
    Legacy,
    Trace,
    Packed,
}

const FFN_HIDDEN: usize = 7168;
const SHARED_INTERMEDIATE: usize = 3072;

pub(super) struct FullPrefillSharedWorkspace {
    input: ProFp8Activation,
    gate_up: DeviceBuf,
    activated: DeviceBuf,
    activated_fp8: ProFp8Activation,
    pub(super) output: ProBf16Activation,
    // R3 hybrid prefill: the W4A8 shared [W1; W3] rows restored per layer (44 MB).
    restored: Option<DeviceBuf>,
}

impl FullPrefillSharedWorkspace {
    pub(super) fn allocate_for(owner: &ProOperatorOwner, hybrid: bool) -> Result<Self> {
        let rows = FULL_PREFILL_ROWS;
        let branch_bytes = rows * (3 * SHARED_INTERMEDIATE + FFN_HIDDEN) * 2;
        owner.budget(branch_bytes as u64)?;
        let gate_up = DeviceBuf::alloc(rows * 2 * SHARED_INTERMEDIATE * 2)?;
        let activated = DeviceBuf::alloc(rows * SHARED_INTERMEDIATE * 2)?;
        let output = ProBf16Activation {
            data: DeviceBuf::alloc(rows * FFN_HIDDEN * 2)?,
            rows, cols: FFN_HIDDEN, owner: owner.child(),
        };
        Ok(Self {
            input: ProSharedOps::allocate_quant(owner, rows, FFN_HIDDEN)?,
            gate_up, activated,
            activated_fp8: ProSharedOps::allocate_quant(owner, rows, SHARED_INTERMEDIATE)?,
            output,
            restored: if hybrid {
                owner.budget((2 * SHARED_INTERMEDIATE * FFN_HIDDEN) as u64)?;
                Some(DeviceBuf::alloc(2 * SHARED_INTERMEDIATE * FFN_HIDDEN)?)
            } else {
                None
            },
        })
    }

    /// R3 hybrid prefill: the separate shared FP8 branch of one layer from its W4A8 shared
    /// weights (restored [W1; W3] rows, W2 as packed, block-FP8 source scales), with the same
    /// pinned quantize / GEMM / clamp / quantize / GEMM sequence as the W4A4 eager path.
    /// # Safety
    /// Keep this workspace and the layer resident through the per-thread stream drain.
    pub(super) unsafe fn enqueue_hybrid(
        &mut self,
        runtime: &super::ProMegaMoeRuntime,
        layer: &super::ProMegaMoeLayer,
        hidden: &ProBf16Activation,
    ) -> Result<()> {
        hidden.owner.check()?;
        let operators = runtime.hybrid_shared_ops().ok_or("Hybrid prefill shared operators are absent")?;
        if hidden.rows != FULL_PREFILL_ROWS || hidden.cols != FFN_HIDDEN
            || hidden.buffer().bytes() != FULL_PREFILL_ROWS * FFN_HIDDEN * 2 || hidden.buffer().is_pinned()
        {
            return Err("Hybrid shared full prefill requires exact resident M8192 rows".into());
        }
        let restored = self.restored.as_mut().ok_or("Hybrid shared workspace lacks the restored rows")?;
        let stream = pt_stream();
        let device = self.output.owner.device;
        unsafe {
            let weights = runtime.hybrid_shared(layer, restored, stream)?;
            operators.enqueue_quant(device, hidden.buffer(), &mut self.input, stream)?;
            // R3 FP4 activation simulation (measurement only).
            let sim = crate::real::pro_r3_fp4_sim::act_active();
            if sim {
                crate::real::pro_r3_fp4_sim::simulate_activation(
                    &mut self.input.data, &mut self.input.scales, FULL_PREFILL_ROWS, FFN_HIDDEN)?;
            }
            let gate_up = super::pro_gemm::upstream_shared_operands_for(
                &self.input, &self.gate_up, restored, weights.gate_up_scale, 2 * SHARED_INTERMEDIATE, FFN_HIDDEN)?;
            operators.enqueue_gemm(device, &gate_up, stream)?;
            operators.enqueue_clamp(device, &self.gate_up, &mut self.activated, FULL_PREFILL_ROWS, stream)?;
            operators.enqueue_quant(device, &self.activated, &mut self.activated_fp8, stream)?;
            if sim {
                crate::real::pro_r3_fp4_sim::simulate_activation(
                    &mut self.activated_fp8.data, &mut self.activated_fp8.scales, FULL_PREFILL_ROWS,
                    SHARED_INTERMEDIATE)?;
            }
            let down = super::pro_gemm::upstream_shared_operands_for(
                &self.activated_fp8, &self.output.data, weights.down, weights.down_scale, FFN_HIDDEN, SHARED_INTERMEDIATE)?;
            operators.enqueue_gemm(device, &down, stream)
        }
    }
}
const FFN_ROUTES: usize = 6;

fn packed_buffer_bytes(logical_rows: usize) -> Result<[usize; 3]> {
    if logical_rows != 0 && !packed_ffn_block_rows_supported(logical_rows) {
        return Err("Pro packed FFN exceeds the operator row domain".into());
    }
    let rows = logical_rows.max(1);
    Ok([
        rows * FFN_HIDDEN * 2,
        rows * FFN_ROUTES * 4,
        rows * FFN_ROUTES * 4,
    ])
}

// The separate native FP8 shared GEMM already admits only these row buckets.
fn shared_bucket(rows: usize) -> usize {
    [1, 8, 64, 128, PRO_WIDE_PACKED_FFN_ROWS]
        .into_iter()
        .find(|&bucket| bucket >= rows)
        .expect("packed preparation bounds rows")
}

fn upstream_shared_bucket(rows: usize) -> Result<usize> {
    [1, 8, 32, 64, 128, PRO_WIDE_PACKED_FFN_ROWS]
        .into_iter()
        .find(|&bucket| bucket >= rows)
        .ok_or_else(|| "Pro shared experts exceed the packed row bound".into())
}

pub struct ProFfnLocal {
    pub routed: ProF32Activation,
    pub plan: ProExpertDispatchPlan,
}
pub struct ProFfnShared {
    activation: ProBf16Activation,
    qualification_stages: Vec<super::ProBlockStage>,
    source: Arc<ProCheckpoint>,
    rank: ProRank,
    layer: usize,
}
impl ProFfnShared {
    pub fn qualification_stages(&self) -> &[super::ProBlockStage] {
        &self.qualification_stages
    }
    pub fn activation(&self) -> &ProBf16Activation {
        &self.activation
    }
}
pub struct ProFfnFinished {
    pub branch: ProBf16Activation,
    pub residual: ProBf16Activation,
}
fn legacy_experts(experts: Option<&ProMxfp4Layer>) -> Result<&ProMxfp4Layer> {
    experts.ok_or_else(|| "Pro packed FFN boundary has no legacy routed expert owner".into())
}

impl ProFfnBoundary {
    pub(super) fn prepare_mhc_b32_weights(
        &self,
        attention: &super::pro_mhc_post_pre_b32::PostInputs<'_>,
        stream: &ig_kernels::SideStream,
    ) -> Result<super::pro_mhc_post_pre_b32::Weights<'_>> {
        self.owner.check()?;
        attention.matches_layer(&self.source, self.layer)?;
        if stream.capture_status() != 0 || ig_kernels::capture_status() != 0
            || self.rank != attention.rank || self.owner.device != attention.device
            || !Arc::ptr_eq(&self.source, attention.source)
        {
            return Err("B32 mHC requires matching attention and FFN layer owners".into());
        }
        let original_norm = self.hc.load_mhc_b32_norm(&self.norm, self.rank)?;
        super::pro_mhc_post_pre_b32::Weights::new(&self.hc, original_norm, &self.owner, &self.source, self.rank, attention)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        source: Arc<ProCheckpoint>,
        context: &ProDeepGemmContext,
        rank: ProRank,
        layer: usize,
        resident: ProDeviceExpertLayer,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        Self::load_impl(
            source,
            context,
            rank,
            layer,
            Some(resident),
            true,
            device,
            reserve,
        )
    }

    /// Load ordinary FFN components while the model retains its packed routed
    /// tensor owner separately. Only the packed expert path can consume it.
    pub fn load_packed(
        source: Arc<ProCheckpoint>,
        context: &ProDeepGemmContext,
        rank: ProRank,
        layer: usize,
        runtime: &super::ProMegaMoeRuntime,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        let separate_shared = runtime.mode() == super::ProMegaMoeMode::W4A4;
        let mut boundary = Self::load_impl(source, context, rank, layer, None, separate_shared, device, reserve)?;
        if let Some(SharedWeights::Separate([mut gate, mut up, mut down])) = boundary.shared_weights.take() {
            // Both rows in the concatenation are on 128x128 weight block
            // boundaries, so per-block requantization commutes with concat.
            for projection in [&mut gate, &mut up, &mut down] {
                projection.requantize_megamoe_shared(runtime)?;
            }
            boundary.shared_weights = Some(match runtime.shared_operators() {
                Some(operators) => SharedWeights::Upstream {
                    gate_up: ProFp8Matrix::merge_shared_gate_up(gate, up, layer)?,
                    down,
                    operators,
                },
                None => SharedWeights::Separate([gate, up, down]),
            });
        }
        Ok(boundary)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_impl(
        source: Arc<ProCheckpoint>,
        context: &ProDeepGemmContext,
        rank: ProRank,
        layer: usize,
        resident: Option<ProDeviceExpertLayer>,
        separate_shared: bool,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        if layer > crate::real::pro_native::PRO_NEXTN_LAYER
            || context.rank() != rank
            || resident
                .as_ref()
                .is_some_and(|weights| weights.layer != layer || weights.rank != rank)
        {
            return Err("Pro FFN source layer, expert owner or context rank mismatch".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        let name = |s: &str| format!("{}{s}", crate::real::pro_native::layer_prefix(layer));
        Ok(Self {
            hc: ProHcContext::load(
                Arc::clone(&source),
                rank,
                ProHcRole::Ffn(layer),
                device,
                reserve,
            )?,
            norm: ProRmsNorm::load(
                Arc::clone(&source),
                rank,
                &name("ffn_norm.weight"),
                device,
                reserve,
            )?,
            router: ProRouter::load(Arc::clone(&source), rank, layer, device, reserve)?,
            experts: resident
                .map(|weights| context.adopt_experts(Arc::clone(&source), weights))
                .transpose()?,
            shared_weights: if separate_shared {
                let load = |role| context.load_fp8(Arc::clone(&source), &name(role));
                Some(SharedWeights::Separate([
                    load("ffn.shared_experts.w1.weight")?,
                    load("ffn.shared_experts.w3.weight")?,
                    load("ffn.shared_experts.w2.weight")?,
                ]))
            } else {
                None
            },
            source,
            rank,
            layer,
            owner,
        })
    }
    fn prepared(&self, x: &ProFfnPrepared<'_>) -> Result<()> {
        self.owner.check()?;
        x.hidden.owner.check()?;
        if !Arc::ptr_eq(&self.source, &x.source)
            || self.rank != x.rank
            || self.layer != x.layer
            || x.hidden.owner.device != self.owner.device
            || !packed_ffn_block_rows_supported(x.hidden.rows)
            || x.hidden.cols != 7168
            || x.hidden.data.bytes() != x.hidden.rows * 7168 * 2
        {
            return Err(
                "Pro FFN prepared boundary belongs to another source, role or owner".into(),
            );
        }
        Ok(())
    }
    pub fn prepare<'a>(
        &self,
        residual: &'a ProBf16Activation,
        tokens: &[i32],
    ) -> Result<ProFfnPrepared<'a>> {
        self.prepare_impl(residual, tokens, Preparation::Legacy, None)
    }
    pub fn prepare_stage_trace<'a>(
        &self,
        residual: &'a ProBf16Activation,
        tokens: &[i32],
    ) -> Result<ProFfnPrepared<'a>> {
        self.prepare_impl(residual, tokens, Preparation::Trace, None)
    }
    /// Prepare compact resident rows in rank-local planner order.
    pub fn prepare_packed<'a>(
        &self,
        residual: &'a ProBf16Activation,
        tokens: &[i32],
    ) -> Result<ProFfnPackedPrepared<'a>> {
        self.prepare_impl(residual, tokens, Preparation::Packed, None)
            .map(ProFfnPackedPrepared)
    }
    pub(super) fn prepare_packed_b32<'a>(
        &self,
        residual: &'a ProBf16Activation,
        tokens: &[i32],
        rms: &mut ProFfnRmsB32,
    ) -> Result<ProFfnPackedPrepared<'a>> {
        self.prepare_impl(residual, tokens, Preparation::Packed, Some(rms))
            .map(ProFfnPackedPrepared)
    }
    fn prepare_impl<'a>(
        &self,
        residual: &'a ProBf16Activation,
        tokens: &[i32],
        preparation: Preparation,
        rms: Option<&mut ProFfnRmsB32>,
    ) -> Result<ProFfnPrepared<'a>> {
        self.owner.check()?;
        residual.owner.check()?;
        let rows_valid = if preparation == Preparation::Packed {
            packed_ffn_block_rows_supported(residual.rows)
        } else {
            matches!(residual.rows, 1 | 8 | 64 | 128)
        };
        if !rows_valid
            || residual.cols != 28672
            || residual.owner.device != self.owner.device
            || residual.data.bytes() != residual.rows * 28672 * 2
            || tokens.len() != residual.rows
            || tokens.iter().any(|&t| !(0..129280).contains(&t))
        {
            return Err("Pro FFN requires a complete resident HC4 batch and bounded tokens".into());
        }
        // Varlen prefill: a packed block with an mHC plan (256 / 512 / 1024 rows, and a
        // 2048-row block over the 1024 plan per piece) runs SGLang's split-K prenorm and the
        // fused pre + FFN norm (as the official M8192 plan does); switch off or other rows:
        // the generic operators below (which refuse 2048 rows).
        let planned = (preparation == Preparation::Packed && rms.is_none())
            .then(|| super::pro_packed_attention::varlen::varlen_mhc_pre(&self.hc, residual, self.layer, true))
            .flatten();
        if let Some(result) = planned {
            let (hidden, post, comb) = result?;
            let routing = self.router.apply_packed_ffn(&hidden, tokens)?;
            return Ok(ProFfnPrepared {
                qualification_pre: None,
                hidden,
                gates: self.hc.gates_from_parts(residual, post, comb)?,
                routing,
                source: Arc::clone(&self.source),
                rank: self.rank,
                layer: self.layer,
            });
        }
        let pre = if preparation == Preparation::Packed {
            self.hc.pre_packed_ffn(residual)?
        } else {
            self.hc.pre(residual)?
        };
        let hidden = match rms {
            Some(workspace) => self.norm.apply_bf16_ffn_b32(&pre.activation, workspace)?,
            None if preparation == Preparation::Packed => self.norm.apply_packed_ffn(&pre.activation)?,
            None => self.norm.apply_bf16(&pre.activation)?,
        };
        if preparation == Preparation::Packed {
            super::pro_parity_trace::row("ffn_pre", pre.activation.buffer(), FFN_HIDDEN * 2, true)?;
            super::pro_parity_trace::row("ffn_hidden", hidden.buffer(), FFN_HIDDEN * 2, true)?;
        }
        let routing = if preparation == Preparation::Packed {
            self.router.apply_packed_ffn(&hidden, tokens)?
        } else {
            self.router.apply(&hidden, tokens)?
        };
        if preparation == Preparation::Packed {
            super::pro_parity_trace::row("route_ids", routing.ids(), FFN_ROUTES * 4, true)?;
            super::pro_parity_trace::row("route_weights", routing.weights().buffer(), FFN_ROUTES * 4, true)?;
        }
        Ok(ProFfnPrepared {
            qualification_pre: if preparation == Preparation::Trace {
                Some(pre.activation.read_bytes()?)
            } else {
                None
            },
            hidden,
            gates: pre.gates,
            routing,
            source: Arc::clone(&self.source),
            rank: self.rank,
            layer: self.layer,
        })
    }
    /// The adapter enqueues one call on the native per-thread stream. Input
    /// and output owners are borrowed until that stream drains. The adapter
    /// must fill the compact BF16 output buffer, whose physical row count is
    /// max(logical_rows, 1). It receives the existing router's scaled weights.
    pub fn run_packed(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFfnPackedPrepared<'_>,
        output_kind: ProFfnPackedOutput,
        launch: impl FnOnce(ProFfnPackedInputs<'_>, &mut DeviceBuf) -> Result<()>,
    ) -> Result<ProFfnFinished> {
        let input = &input.0;
        self.prepared(input)?;
        let shared = match self.shared_weights.as_ref() {
            Some(SharedWeights::Upstream { .. }) if output_kind == ProFfnPackedOutput::RoutedOnly => {
                Some(self.shared_packed(context, &input.hidden)?)
            }
            _ => None,
        };
        let route = input.routing();
        let branch = self.launch_packed(
            ProFfnPackedInputs {
                logical_rows: input.hidden.rows,
                device: self.owner.device,
                hidden_bf16: input.hidden.buffer(),
                expert_ids_i32: route.ids(),
                route_weights_f32: route.weights().buffer(),
            },
            launch,
        )?;
        match output_kind {
            ProFfnPackedOutput::RoutedOnly => {
                super::pro_parity_trace::row("routed_bf16", branch.buffer(), FFN_HIDDEN * 2, true)?;
                let shared = match shared {
                    Some(shared) => shared,
                    None => self.shared_packed(context, &input.hidden)?,
                };
                super::pro_parity_trace::row("shared_bf16", shared.activation.buffer(), FFN_HIDDEN * 2, true)?;
                let finished = self.finish_native(input, &branch.widen_f32()?, &shared)?;
                super::pro_parity_trace::row("combined_bf16", finished.branch.buffer(), FFN_HIDDEN * 2, true)?;
                Ok(finished)
            }
            ProFfnPackedOutput::RoutedAndShared => self.finish_branch(input, branch),
        }
    }

    /// Join the packed collective when no local requests are active.
    pub fn run_packed_idle(
        &self,
        launch: impl FnOnce(ProFfnPackedInputs<'_>, &mut DeviceBuf) -> Result<()>,
    ) -> Result<()> {
        self.owner.check()?;
        let [hidden, ids, weights] = packed_buffer_bytes(0)?;
        self.owner.budget((hidden + ids + weights) as u64)?;
        // The descriptors declare zero logical rows, so these are never read.
        let hidden = DeviceBuf::alloc(hidden)?;
        let ids = DeviceBuf::alloc(ids)?;
        let weights = DeviceBuf::alloc(weights)?;
        self.launch_packed(
            ProFfnPackedInputs {
                logical_rows: 0,
                device: self.owner.device,
                hidden_bf16: &hidden,
                expert_ids_i32: &ids,
                route_weights_f32: &weights,
            },
            launch,
        )?;
        Ok(())
    }

    fn launch_packed(
        &self,
        input: ProFfnPackedInputs<'_>,
        launch: impl FnOnce(ProFfnPackedInputs<'_>, &mut DeviceBuf) -> Result<()>,
    ) -> Result<ProBf16Activation> {
        let lengths = packed_buffer_bytes(input.logical_rows)?;
        let rows = input.logical_rows.max(1);
        for (buffer, bytes) in [
            input.hidden_bf16,
            input.expert_ids_i32,
            input.route_weights_f32,
        ]
        .into_iter()
        .zip(lengths)
        {
            if buffer.bytes() != bytes || buffer.device() != self.owner.device || buffer.is_pinned()
            {
                return Err("Pro packed FFN input must have compact resident device owners".into());
            }
        }
        self.owner.budget(lengths[0] as u64)?;
        let mut data = DeviceBuf::alloc(lengths[0])?;
        let address = data.ptr();
        let launched = launch(input, &mut data);
        let drained = super::pro_packed_attention::varlen::boundary_drain(launched.is_err());
        launched?;
        drained?;
        if data.ptr() != address
            || data.bytes() != lengths[0]
            || data.device() != self.owner.device
            || data.is_pinned()
        {
            return Err("Pro packed FFN adapter changed the output owner".into());
        }
        Ok(ProBf16Activation {
            data,
            rows,
            cols: FFN_HIDDEN,
            owner: self.owner.child(),
        })
    }

    /// P2 only: host reads route metadata; all payload rows use resident D2D.
    pub fn local_qualification(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFfnPrepared<'_>,
    ) -> Result<ProFfnLocal> {
        self.prepared(input)?;
        self.local_native(
            context,
            &input.hidden,
            input.routing.ids(),
            input.routing.weights(),
        )
    }
    /// Native expert consumption for one source DP chunk after GPU dispatch.
    /// Host reads only route metadata; all activation math remains on device.
    pub(crate) fn gathered_partitions(
        &self,
        rows: usize,
        ids_buffer: &DeviceBuf,
    ) -> Result<Vec<(usize, usize)>> {
        legacy_experts(self.experts.as_ref())?;
        if !matches!(rows, 1 | 8 | 64 | 128 | 256 | 512 | 1024) {
            return Err("Pro bounded gathered rows are unsupported".into());
        }
        self.owner.check()?;
        if ids_buffer.bytes() != rows * 6 * 4
            || ids_buffer.device() != self.owner.device
            || ids_buffer.is_pinned()
        {
            return Err("Pro gathered route buffer has an invalid extent or owner".into());
        }
        let mut bytes = vec![0; ids_buffer.bytes()];
        ids_buffer.read(0, &mut bytes)?;
        let ids = bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        ProExpertDispatchPlan::gathered_partitions(self.rank, rows, &ids)
    }
    pub(crate) fn local_native_gathered(
        &self,
        context: &ProDeepGemmContext,
        hidden: &ProBf16Activation,
        ids_buffer: &DeviceBuf,
        route_weights: &ProF32Activation,
    ) -> Result<ProFfnLocal> {
        self.local_native_inner(
            context,
            hidden,
            ids_buffer,
            route_weights,
            ExpertRows::LegacyGathered,
        )
    }

    pub(crate) fn local_native_slot_step(
        &self,
        context: &ProDeepGemmContext,
        hidden: &ProBf16Activation,
        ids_buffer: &DeviceBuf,
        route_weights: &ProF32Activation,
        wide_packed: bool,
    ) -> Result<ProFfnLocal> {
        let domain = if wide_packed {
            ExpertRows::PackedSlotStep
        } else {
            ExpertRows::SlotStep
        };
        self.local_native_inner(context, hidden, ids_buffer, route_weights, domain)
    }
    pub fn local_native(
        &self,
        context: &ProDeepGemmContext,
        hidden: &ProBf16Activation,
        ids_buffer: &DeviceBuf,
        route_weights: &ProF32Activation,
    ) -> Result<ProFfnLocal> {
        self.local_native_inner(
            context,
            hidden,
            ids_buffer,
            route_weights,
            ExpertRows::LegacyRank,
        )
    }
    fn local_native_inner(
        &self,
        context: &ProDeepGemmContext,
        hidden: &ProBf16Activation,
        ids_buffer: &DeviceBuf,
        route_weights: &ProF32Activation,
        domain: ExpertRows,
    ) -> Result<ProFfnLocal> {
        let experts = legacy_experts(self.experts.as_ref())?;
        self.owner.check()?;
        hidden.owner.check()?;
        route_weights.owner.check()?;
        let m = hidden.rows;
        if !domain.admits(m)
            || hidden.cols != 7168
            || route_weights.rows != m
            || route_weights.cols != 6
            || ids_buffer.bytes() != m * 6 * 4
            || route_weights.data.bytes() != m * 6 * 4
            || hidden.owner.device != self.owner.device
            || ids_buffer.device() != self.owner.device
            || ids_buffer.is_pinned()
            || route_weights.owner.device != self.owner.device
        {
            return Err("Pro native expert route/hidden extent or owner mismatch".into());
        }
        if context.rank() != self.rank {
            return Err("Pro FFN local context rank mismatch".into());
        }
        let mut bytes = vec![0; ids_buffer.bytes()];
        ids_buffer.read(0, &mut bytes)?;
        let ids = bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        let weights = route_weights.read_bits()?;
        let plan = match domain {
            ExpertRows::LegacyRank => {
                ProExpertDispatchPlan::from_proof(self.rank, m, &ids, &weights)?
            }
            ExpertRows::LegacyGathered => {
                ProExpertDispatchPlan::from_gathered_proof(self.rank, m, &ids, &weights)?
            }
            ExpertRows::SlotStep | ExpertRows::PackedSlotStep => {
                ProExpertDispatchPlan::from_proof_inner(self.rank, m, &ids, &weights, domain)?
            }
        };
        let mut routed = zero_f32(&self.owner, hidden.rows, 7168)?;
        if plan.rows.is_empty() {
            return Ok(ProFfnLocal { routed, plan });
        }
        let mut gathered = zero_bf16(&self.owner, 48 * 128, 7168)?;
        let mut row_weights = zero_f32(&self.owner, 48 * 128, 1)?;
        let gather = (|| -> Result<()> {
            for row in &plan.rows {
                ig_kernels::copy_d2d_async(
                    &mut gathered.data,
                    row.physical_row * 7168 * 2,
                    hidden.buffer(),
                    row.token * 7168 * 2,
                    7168 * 2,
                )?;
                ig_kernels::copy_d2d_async(
                    &mut row_weights.data,
                    row.physical_row * 4,
                    route_weights.buffer(),
                    (row.token * 6 + row.route_slot) * 4,
                    4,
                )?;
            }
            Ok(())
        })();
        let done = ig_kernels::sync_per_thread();
        gather?;
        done?;
        let mask = context.mask(&plan.counts)?;
        let quant = gathered.quantize_fp8(48, 128)?;
        let mut gate_up = zero_bf16(&self.owner, 48 * 128, 6144)?;
        experts.apply_into(context, &quant, &mask, false, &mut gate_up.data)?;
        let mid = pro_swiglu(&self.source, &gate_up, Some(&row_weights))?;
        let mid_quant = mid.quantize_fp8(48, 128)?;
        let mut down = zero_bf16(&self.owner, 48 * 128, 7168)?;
        experts.apply_into(context, &mid_quant, &mask, true, &mut down.data)?;
        let wide = down.widen_f32()?;
        let mut slots = zero_f32(&self.owner, hidden.rows * 6, 7168)?;
        let scatter = (|| -> Result<()> {
            for row in &plan.rows {
                ig_kernels::copy_d2d_async(
                    &mut slots.data,
                    (row.token * 6 + row.sorted_slot) * 7168 * 4,
                    wide.buffer(),
                    row.physical_row * 7168 * 4,
                    7168 * 4,
                )?;
            }
            ig_kernels::moe_slot_sum(
                &mut routed.data,
                slots.buffer(),
                7168,
                6,
                hidden.rows as u32,
            )?;
            Ok(())
        })();
        let done = ig_kernels::sync_per_thread();
        scatter?;
        done?;
        Ok(ProFfnLocal { routed, plan })
    }
    pub fn shared(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFfnPrepared<'_>,
    ) -> Result<ProFfnShared> {
        self.shared_impl(context, input, false)
    }
    pub fn shared_stage_trace(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFfnPrepared<'_>,
    ) -> Result<ProFfnShared> {
        self.shared_impl(context, input, true)
    }
    fn shared_impl(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFfnPrepared<'_>,
        trace: bool,
    ) -> Result<ProFfnShared> {
        self.prepared(input)?;
        self.shared_hidden(context, &input.hidden, trace)
    }

    fn shared_packed(
        &self,
        context: &ProDeepGemmContext,
        hidden: &ProBf16Activation,
    ) -> Result<ProFfnShared> {
        // The separate shared branch (W4A4's routed-only MegaMoE) has no 2048-row bucket:
        // varlen 2048 runs the W4A8 MegaMoE, whose output includes the shared experts.
        if hidden.rows > PRO_WIDE_PACKED_FFN_ROWS {
            return Err("Pro separate shared experts take at most 1024 packed rows".into());
        }
        let rows = if matches!(self.shared_weights, Some(SharedWeights::Upstream { .. })) {
            upstream_shared_bucket(hidden.rows)?
        } else {
            shared_bucket(hidden.rows)
        };
        if rows == hidden.rows {
            return self.shared_hidden(context, hidden, false);
        }
        let padded = self.copy_shared_rows(hidden, rows)?;
        let mut result = self.shared_hidden(context, &padded, false)?;
        result.activation = self.copy_shared_rows(&result.activation, hidden.rows)?;
        Ok(result)
    }

    fn copy_shared_rows(
        &self,
        input: &ProBf16Activation,
        rows: usize,
    ) -> Result<ProBf16Activation> {
        let mut output = zero_bf16(&self.owner, rows, FFN_HIDDEN)?;
        let copied = ig_kernels::copy_d2d_async(
            &mut output.data,
            0,
            input.buffer(),
            0,
            rows.min(input.rows) * FFN_HIDDEN * 2,
        );
        let drained = ig_kernels::sync_per_thread();
        copied?;
        drained?;
        Ok(output)
    }

    pub(super) fn full_prefill_mhc(&self) -> &ProHcContext {
        &self.hc
    }

    /// The packed gate's rows linear (from the full prefill assets).
    pub(super) fn provision_rows_linear(&mut self, linear: Option<super::ProRowsLinear>) {
        self.router.provision_rows_linear(linear);
    }

    pub(super) fn load_full_prefill_mhc_norm(&self) -> Result<DeviceBuf> {
        self.hc.load_m8192_mhc_norm(&self.norm, self.rank)
    }

    /// Produce this official layer's M8192 FP32 logits for the eager hash or
    /// score TopK kernel. The caller supplies normalized BF16 hidden rows.
    ///
    /// # Safety
    /// Retain the FFN, normalized rows, and logits workspace until the stream
    /// drains. Use this eagerly, outside CUDA graph capture.
    pub unsafe fn full_prefill_router_logits(
        &self,
        runtime: &super::ProMegaMoeRuntime,
        hidden: &ProBf16Activation,
        logits: &mut ProF32Activation,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.check_full_prefill_rank(self.rank)?;
        unsafe { self.router.full_prefill_logits(runtime, hidden, logits) }
    }

    /// Use the official hash table for this layer and the wave's resident I64
    /// tokens. Output weights carry the routed scale for MegaMoE predispatch.
    ///
    /// # Safety
    /// Retain the FFN, logits, token owner and routing workspace through drain.
    pub unsafe fn full_prefill_hash_routes(
        &self,
        runtime: &super::ProMegaMoeRuntime,
        logits: &ProF32Activation,
        tokens: &super::ProMegaMoeFullPrefillTokens,
        routes: &mut super::ProMegaMoeFullPrefillRoutes,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.check_full_prefill_rank(self.rank)?;
        unsafe { self.router.full_prefill_hash_routes(runtime, logits, tokens, routes) }
    }

    /// Route with this official layer's correction bias and the wave's
    /// resident real-token bound. Returns scaled weights for MegaMoE.
    ///
    /// # Safety
    /// Retain the FFN, logits, token owner and routing workspace through drain.
    pub unsafe fn full_prefill_score_routes(
        &self,
        runtime: &super::ProMegaMoeRuntime,
        logits: &ProF32Activation,
        tokens: &super::ProMegaMoeFullPrefillTokens,
        routes: &mut super::ProMegaMoeFullPrefillRoutes,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.check_full_prefill_rank(self.rank)?;
        unsafe { self.router.full_prefill_score_routes(runtime, logits, tokens, routes) }
    }

    /// Produce the replicated W4A4 branch from this layer's normalized eager
    /// rows. The caller runs this before the routed collective and merges its
    /// BF16 output with the routed-only branch after the collective.
    /// # Safety
    /// Keep the shared workspace resident through all layers on this worker's stream.
    pub(super) unsafe fn enqueue_shared_full_prefill(
        &self,
        context: &ProDeepGemmContext,
        hidden: &ProBf16Activation,
        scratch: &mut FullPrefillSharedWorkspace,
    ) -> Result<()> {
        self.owner.check()?;
        hidden.owner.check()?;
        let Some(SharedWeights::Upstream { gate_up, down, operators }) = &self.shared_weights else {
            return Err("Pro W4A4 shared full prefill requires pinned upstream operators".into());
        };
        if context.rank() != self.rank
            || hidden.rows != FULL_PREFILL_ROWS
            || hidden.cols != FFN_HIDDEN
            || hidden.buffer().device() != self.owner.device
            || hidden.buffer().is_pinned()
            || hidden.buffer().bytes() != FULL_PREFILL_ROWS * FFN_HIDDEN * 2
        {
            return Err("Pro W4A4 shared full prefill requires pinned upstream operators and exact resident M8192".into());
        }
        if super::pro_parity_trace::requested()? {
            return Err("Pro frozen shared-expert witness requires legacy operators".into());
        }
        let stream = pt_stream();
        let device = self.owner.device;
        unsafe {
            operators.enqueue_quant(device, hidden.buffer(), &mut scratch.input, stream)?;
            gate_up.enqueue_upstream_shared(context, &scratch.input, &mut scratch.gate_up, operators, stream)?;
            operators.enqueue_clamp(device, &scratch.gate_up, &mut scratch.activated, FULL_PREFILL_ROWS, stream)?;
            operators.enqueue_quant(device, &scratch.activated, &mut scratch.activated_fp8, stream)?;
            down.enqueue_upstream_shared(context, &scratch.activated_fp8, &mut scratch.output.data, operators, stream)
        }
    }

    fn shared_hidden(
        &self,
        context: &ProDeepGemmContext,
        hidden: &ProBf16Activation,
        trace: bool,
    ) -> Result<ProFfnShared> {
        let shared = self.shared_weights.as_ref()
            .ok_or("Pro fused shared experts have no separate FP8 branch")?;
        if let SharedWeights::Upstream { gate_up, down, operators } = shared {
            if trace || super::pro_parity_trace::requested()? {
                return Err("Pro frozen shared-expert witness requires legacy operators".into());
            }
            let quant = operators.quantize(hidden)?;
            let gate_up = gate_up.apply_upstream_shared(context, &quant, operators)?;
            let mid = operators.clamp(&gate_up)?;
            let activation = down.apply_upstream_shared(context, &operators.quantize(&mid)?, operators)?;
            return Ok(ProFfnShared {
                activation,
                qualification_stages: Vec::new(),
                source: Arc::clone(&self.source),
                rank: self.rank,
                layer: self.layer,
            });
        }
        let SharedWeights::Separate([gate, up, down]) = shared else { unreachable!() };
        let mut stages = Vec::new();
        let mut record = |name: &str, x: &ProBf16Activation| -> Result<()> {
            if trace {
                stages.push(super::ProBlockStage {
                    name: name.into(),
                    rows: x.rows,
                    cols: x.cols,
                    dtype: "BF16",
                    bytes: x.read_bytes()?,
                });
            }
            Ok(())
        };
        let quant = hidden.quantize_fp8(1, hidden.rows)?;
        if super::pro_parity_trace::detailed() {
            let mut scales = Vec::with_capacity(FFN_HIDDEN / 128);
            let pitch = hidden.rows.div_ceil(4) * 4;
            for scale in 0..FFN_HIDDEN / 128 {
                let mut word = [0; 4];
                quant.scales().read((scale / 4) * pitch * 4, &mut word)?;
                scales.push(word[scale % 4]);
            }
            super::pro_parity_trace::host("shared_quant_scales", scales,
                serde_json::json!({"bucket":hidden.rows}))?;
            super::pro_parity_trace::row("shared_quant_codes", quant.buffer(), FFN_HIDDEN, true)?;
        }
        let gate = gate.apply(context, &quant)?;
        let up = up.apply(context, &quant)?;
        record("shared_gate", &gate)?;
        record("shared_up", &up)?;
        super::pro_parity_trace::row("shared_gate", gate.buffer(), 3072 * 2, true)?;
        super::pro_parity_trace::row("shared_up", up.buffer(), 3072 * 2, true)?;
        let mut combined = zero_bf16(&self.owner, hidden.rows, 6144)?;
        let shape = ig_kernels::pro_copy_ops::ProF32RowCopy {
            rows: hidden.rows,
            width: 3072 / 2,
            src_pitch: 3072 / 2,
            dst_pitch: 6144 / 2,
            src_column: 0,
        };
        let copied = [(0, gate.buffer()), (3072 / 2, up.buffer())]
            .into_iter()
            .try_for_each(|(column, source)| {
                ig_kernels::pro_copy_ops::copy_row_words_async(
                    &mut combined.data, column, source, shape,
                )
            });
        let drained = ig_kernels::sync_per_thread();
        copied?;
        drained?;
        let mid = pro_swiglu(&self.source, &combined, None)?;
        record("shared_middle", &mid)?;
        super::pro_parity_trace::row("shared_swiglu", mid.buffer(), 3072 * 2, true)?;
        let activation = down.apply(context, &mid.quantize_fp8(1, hidden.rows)?)?;
        record("shared_down", &activation)?;
        Ok(ProFfnShared {
            qualification_stages: stages,
            activation,
            source: Arc::clone(&self.source),
            rank: self.rank,
            layer: self.layer,
        })
    }
    /// An external qualification orchestrator supplies the explicit F32 sum.
    /// Production must replace that boundary with real EP transport in P3.
    pub fn finish_qualification(
        &self,
        input: &ProFfnPrepared<'_>,
        global_routed: &ProF32Activation,
        shared: &ProFfnShared,
    ) -> Result<ProFfnFinished> {
        self.finish_native(input, global_routed, shared)
    }
    /// The production caller supplies a completed native F32 EP reduction.
    pub fn finish_native(
        &self,
        input: &ProFfnPrepared<'_>,
        global_routed: &ProF32Activation,
        shared: &ProFfnShared,
    ) -> Result<ProFfnFinished> {
        self.prepared(input)?;
        global_routed.owner.check()?;
        shared.activation.owner.check()?;
        if !Arc::ptr_eq(&shared.source, &self.source)
            || shared.rank != self.rank
            || shared.layer != self.layer
        {
            return Err("Pro FFN shared result belongs to another source, rank or layer".into());
        }
        let shared = &shared.activation;
        let m = input.hidden.rows;
        if global_routed.rows != m
            || global_routed.cols != 7168
            || global_routed.data.bytes() != m * 7168 * 4
            || shared.rows != m
            || shared.cols != 7168
            || shared.data.bytes() != m * 7168 * 2
            || global_routed.owner.device != self.owner.device
            || shared.owner.device != self.owner.device
        {
            return Err("Pro FFN final reduction/shared owner or geometry mismatch".into());
        }
        let shared_wide = shared.widen_f32()?;
        let mut output = zero_f32(&self.owner, m, 7168)?;
        let call = ig_kernels::add(
            &mut output.data,
            global_routed.buffer(),
            shared_wide.buffer(),
            (m * 7168) as u32,
        );
        let done = ig_kernels::sync_per_thread();
        call?;
        done?;
        self.finish_branch(input, output.round_bf16()?)
    }

    fn finish_branch(
        &self,
        input: &ProFfnPrepared<'_>,
        branch: ProBf16Activation,
    ) -> Result<ProFfnFinished> {
        let residual = self.hc.post(&branch, &input.gates)?;
        Ok(ProFfnFinished { branch, residual })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_routed_owner_refuses_legacy_dispatch() {
        let error = legacy_experts(None)
            .err()
            .expect("missing legacy owner must fail");
        assert_eq!(
            error.to_string(),
            "Pro packed FFN boundary has no legacy routed expert owner"
        );
    }

    #[test]
    fn compact_ffn_shapes_and_shared_buckets_keep_distinct_row_domains() {
        assert_eq!(packed_buffer_bytes(0).unwrap(), [7168 * 2, 6 * 4, 6 * 4]);
        for (rows, bucket) in [
            (1, 1),
            (2, 8),
            (8, 8),
            (9, 64),
            (32, 64),
            (64, 64),
            (65, 128),
            (128, 128),
        ] {
            assert_eq!(
                packed_buffer_bytes(rows).unwrap(),
                [rows * 7168 * 2, rows * 6 * 4, rows * 6 * 4]
            );
            assert_eq!(shared_bucket(rows), bucket);
            for hash in [true, false] {
                let geometry = ig_kernels::pro_router_ops::ProRoutingGeometry {
                    rows: rows as u32,
                    hash,
                };
                assert_eq!(geometry.bytes().unwrap()[0], rows * 6 * 4);
            }
        }
        // An aggregate of 129..=1023 rows reaches the operators as 1024 rows.
        assert!(packed_buffer_bytes(129).is_err());
        assert!(packed_buffer_bytes(1023).is_err());
        assert!(packed_buffer_bytes(1025).is_err());
        assert_eq!(packed_buffer_bytes(1024).unwrap(), [14_680_064, 24_576, 24_576]);
        assert_eq!(shared_bucket(1024), 1024);
        assert_eq!(upstream_shared_bucket(32).unwrap(), 32);
        assert_eq!(upstream_shared_bucket(1024).unwrap(), 1024);
        assert!(upstream_shared_bucket(1025).is_err());
    }

    #[test]
    fn slot_step_groups_all_sixteen_logical_rows_under_physical_m128() {
        let rank = ProRank::new(0, 8).unwrap();
        for m in [2, 5, 16] {
            let ids = [0, 49, 97, 145, 193, 241].repeat(m);
            let weights = vec![1.0f32.to_bits(); m * 6];
            let plan = ProExpertDispatchPlan::from_proof_inner(
                rank,
                m,
                &ids,
                &weights,
                ExpertRows::SlotStep,
            )
            .unwrap();
            assert_eq!(plan.counts[0], m as i32);
            assert_eq!(plan.rows.len(), m);
            for (token, row) in plan.rows.iter().enumerate() {
                assert_eq!(
                    (row.token, row.route_slot, row.sorted_slot, row.physical_row),
                    (token, 0, 0, token)
                );
            }
            assert!(ProExpertDispatchPlan::from_proof(rank, m, &ids, &weights).is_err());
            let mut invalid = ids;
            invalid[(m - 1) * 6 + 1] = 0;
            assert!(ProExpertDispatchPlan::from_proof_inner(
                rank,
                m,
                &invalid,
                &weights,
                ExpertRows::SlotStep
            )
            .is_err());
        }
        assert!(!ExpertRows::SlotStep.admits(17));
    }
    #[test]
    fn packed_masked_slot_domain_keeps_the_physical_expert_batch_at_m128() {
        let domain = ExpertRows::PackedSlotStep;
        assert!(!domain.admits(0));
        assert!(domain.admits(17));
        assert!(domain.admits(64));
        assert!(!domain.admits(65));
        assert!(!domain.admits(256));
        assert!(!ExpertRows::SlotStep.admits(17));

        let ids = [0, 49, 97, 145, 193, 241].repeat(64);
        let weights = vec![1.0f32.to_bits(); ids.len()];
        let mut total = 0;
        for owner in 0..8 {
            let rank = ProRank::new(owner, 8).unwrap();
            let plan = ProExpertDispatchPlan::from_proof_inner(rank, 64, &ids, &weights, domain)
                .unwrap();
            total += plan.rows.len();
            for (token, row) in plan.rows.iter().enumerate() {
                assert_eq!(row.token, token);
                assert_eq!(row.physical_row, (ids[row.route_slot] as usize % 48) * 128 + token);
            }
            assert!(plan.counts.iter().all(|&count| count <= 64));
        }
        assert_eq!(total, 64 * 6);
    }

    #[test]
    fn eight_owner_dispatch_conserves_all_pairs_and_sorted_slots() {
        for m in [1, 8, 64, 128] {
            let ids: Vec<_> = (0..m)
                .flat_map(|t| [383, 0, 48, 95, 96, 192].map(|id| (id + t as i32) % 384))
                .collect();
            let weights = vec![1.0f32.to_bits(); m * 6];
            let mut visited = vec![false; m * 6];
            let mut total = 0;
            for rank in 0..8 {
                let owner = ProRank::new(rank, 8).unwrap();
                let p = ProExpertDispatchPlan::from_proof(owner, m, &ids, &weights).unwrap();
                assert_eq!(p.counts.iter().sum::<i32>() as usize, p.rows.len());
                let mut physical = std::collections::HashSet::new();
                for r in p.rows {
                    let id = ids[r.token * 6 + r.route_slot] as usize;
                    assert!(owner.owns(id));
                    assert!(physical.insert(r.physical_row));
                    assert_eq!(r.physical_row / 128, id - owner.first_expert());
                    let mut sorted = ids[r.token * 6..r.token * 6 + 6].to_vec();
                    sorted.sort_unstable();
                    assert_eq!(sorted[r.sorted_slot], id as i32);
                    assert!(!visited[r.token * 6 + r.route_slot]);
                    visited[r.token * 6 + r.route_slot] = true;
                    total += 1;
                }
            }
            assert_eq!(total, m * 6);
            assert!(visited.iter().all(|&v| v));
        }
    }
    #[test]
    fn dispatch_refuses_bad_ids_weights_extents_and_duplicates() {
        let rank = ProRank::new(0, 8).unwrap();
        let ids = [0, 1, 48, 49, 382, 383];
        let weights = [1f32.to_bits(); 6];
        assert!(ProExpertDispatchPlan::from_proof(rank, 1, &ids, &weights).is_ok());
        for m in [0, 2, 129, usize::MAX] {
            assert!(ProExpertDispatchPlan::from_proof(rank, m, &ids, &weights).is_err());
        }
        for bad in [-1, 384] {
            let mut x = ids;
            x[0] = bad;
            assert!(ProExpertDispatchPlan::from_proof(rank, 1, &x, &weights).is_err());
        }
        let mut duplicate = ids;
        duplicate[1] = duplicate[0];
        assert!(ProExpertDispatchPlan::from_proof(rank, 1, &duplicate, &weights).is_err());
        assert!(ProExpertDispatchPlan::from_proof(rank, 1, &ids[..5], &weights).is_err());
        assert!(ProExpertDispatchPlan::from_proof(rank, 1, &ids, &weights[..5]).is_err());
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            let mut bad = weights;
            bad[0] = value.to_bits();
            assert!(ProExpertDispatchPlan::from_proof(rank, 1, &ids, &bad).is_err());
        }
    }
}

#[path = "pro_block_ffn_witness.rs"]
mod qualification_witness;

#[cfg(test)]
mod gathered_plan_tests {
    use super::*;
    use std::collections::BTreeSet;

    fn metadata(rows: usize) -> (Vec<i32>, Vec<u32>) {
        let ids = (0..rows)
            .flat_map(|token| (0..6).map(move |slot| ((token * 17 + slot * 59) % 384) as i32))
            .collect();
        (ids, vec![0.125f32.to_bits(); rows * 6])
    }

    #[test]
    fn gathered_rows_preserve_partitioned_token_route_owner_mapping() {
        for (rows, chunk) in [
            (1, 1),
            (8, 1),
            (64, 8),
            (128, 128),
            (256, 128),
            (512, 128),
            (1024, 128),
        ] {
            let (ids, weights) = metadata(rows);
            let mut owned_total = 0;
            for owner in 0..8 {
                let rank = ProRank::new(owner, 8).unwrap();
                assert!(ProExpertDispatchPlan::gathered_capacity(rank, rows, &ids).unwrap());
                let gathered =
                    ProExpertDispatchPlan::from_gathered_proof(rank, rows, &ids, &weights).unwrap();
                let actual = gathered
                    .rows
                    .iter()
                    .map(|r| (r.token, r.route_slot, r.sorted_slot, r.physical_row / 128))
                    .collect::<BTreeSet<_>>();
                let mut expected = BTreeSet::new();
                let mut counts = [0; 48];
                for offset in (0..rows).step_by(chunk) {
                    let end = offset + chunk;
                    let plan = ProExpertDispatchPlan::from_proof(
                        rank,
                        chunk,
                        &ids[offset * 6..end * 6],
                        &weights[offset * 6..end * 6],
                    )
                    .unwrap();
                    for row in plan.rows {
                        assert!(expected.insert((
                            row.token + offset,
                            row.route_slot,
                            row.sorted_slot,
                            row.physical_row / 128
                        )));
                    }
                    for (target, count) in counts.iter_mut().zip(plan.counts) {
                        *target += count;
                    }
                }
                assert_eq!(actual, expected);
                assert_eq!(gathered.counts, counts);
                assert!(gathered.rows.iter().all(|row| row.physical_row < 48 * 128));
                assert_eq!(gathered.tokens(), rows);
                owned_total += gathered.rows.len();
            }
            assert_eq!(owned_total, rows * 6);
        }
    }

    #[test]
    fn physical_capacity_128_is_preserved_and_overflow_falls_back() {
        let rank = ProRank::new(0, 8).unwrap();
        for repeats in [128, 129] {
            let ids = (0..1024)
                .flat_map(|token| {
                    (0..6).map(move |slot| {
                        if token < repeats {
                            42 + slot as i32
                        } else {
                            48 + ((token * 17 + slot * 59) % 336) as i32
                        }
                    })
                })
                .collect::<Vec<_>>();
            let weights = vec![0.125f32.to_bits(); 1024 * 6];
            assert_eq!(
                ProExpertDispatchPlan::gathered_capacity(rank, 1024, &ids).unwrap(),
                repeats == 128
            );
            let gathered = ProExpertDispatchPlan::from_gathered_proof(rank, 1024, &ids, &weights);
            if repeats == 128 {
                let gathered = gathered.unwrap();
                assert_eq!(
                    gathered.rows.iter().map(|row| row.physical_row).max(),
                    Some(48 * 128 - 1)
                );
            } else {
                assert!(gathered.is_err());
            }
            for offset in (0..1024).step_by(128) {
                assert!(ProExpertDispatchPlan::from_proof(
                    rank,
                    128,
                    &ids[offset * 6..(offset + 128) * 6],
                    &weights[offset * 6..(offset + 128) * 6]
                )
                .is_ok());
            }
        }
    }

    #[test]
    fn legacy_domain_and_unsupported_global_shapes_remain_rejected() {
        let rank = ProRank::new(0, 8).unwrap();
        for rows in [256, 512, 1024] {
            let (ids, weights) = metadata(rows);
            assert!(ProExpertDispatchPlan::from_proof(rank, rows, &ids, &weights).is_err());
            assert!(ProExpertDispatchPlan::from_gathered_proof(rank, rows, &ids, &weights).is_ok());
        }
        for rows in [0, 3, 384, 1025, usize::MAX] {
            assert!(!ProExpertDispatchPlan::gathered_capacity(rank, rows, &[]).unwrap());
            assert!(ProExpertDispatchPlan::from_gathered_proof(rank, rows, &[], &[]).is_err());
        }
    }

    #[test]
    fn gathered_invalid_ids_duplicates_and_nonfinite_weights_are_rejected() {
        let rank = ProRank::new(0, 8).unwrap();
        let (ids, weights) = metadata(8);
        for invalid in [-1, 384] {
            let mut broken = ids.clone();
            broken[0] = invalid;
            assert!(ProExpertDispatchPlan::gathered_capacity(rank, 8, &broken).is_err());
            assert!(
                ProExpertDispatchPlan::from_gathered_proof(rank, 8, &broken, &weights).is_err()
            );
        }
        let mut duplicate = ids.clone();
        duplicate[0] = duplicate[1];
        assert!(ProExpertDispatchPlan::gathered_capacity(rank, 8, &duplicate).is_err());
        assert!(ProExpertDispatchPlan::from_gathered_proof(rank, 8, &duplicate, &weights).is_err());
        for value in [f32::NAN, f32::INFINITY, -1.0] {
            let mut broken = weights.clone();
            broken[0] = value.to_bits();
            assert!(ProExpertDispatchPlan::from_gathered_proof(rank, 8, &ids, &broken).is_err());
        }
        assert!(ProExpertDispatchPlan::gathered_capacity(rank, 8, &ids[..47]).is_err());
    }
}

#[cfg(test)]
mod bounded_partition_tests {
    use super::*;
    use std::collections::BTreeSet;

    fn proof(rows: usize, hot: usize) -> Vec<i32> {
        (0..rows)
            .flat_map(|token| {
                (0..6).map(move |slot| {
                    if token < hot {
                        slot as i32
                    } else {
                        (48 + (token * 17 + slot * 59) % 336) as i32
                    }
                })
            })
            .collect()
    }

    #[test]
    fn bounded_hot_routes_split_without_exceeding_physical_capacity() {
        let rank = ProRank::new(0, 8).unwrap();
        for hot in [0, 128, 129, 256, 512, 1024] {
            let ids = proof(1024, hot);
            let chunks = ProExpertDispatchPlan::gathered_partitions(rank, 1024, &ids).unwrap();
            let expected = match hot {
                0 | 128 => vec![(0, 1024)],
                129 | 256 => vec![(0, 128), (128, 128), (256, 256), (512, 512)],
                512 => vec![(0, 128), (128, 128), (256, 128), (384, 128), (512, 512)],
                1024 => (0..8).map(|i| (i * 128, 128)).collect(),
                _ => unreachable!(),
            };
            assert_eq!(chunks, expected);
            let mut next = 0;
            for (offset, rows) in chunks {
                assert_eq!(offset, next);
                assert!(ProExpertDispatchPlan::gathered_capacity(
                    rank,
                    rows,
                    &ids[offset * 6..(offset + rows) * 6]
                )
                .unwrap());
                next += rows;
            }
            assert_eq!(next, 1024);
        }
    }

    #[test]
    fn bounded_chunks_preserve_every_legacy_route_owner_and_sorted_slot() {
        let ids = proof(1024, 256);
        let weights = vec![0.125f32.to_bits(); 1024 * 6];
        for owner in 0..8 {
            let rank = ProRank::new(owner, 8).unwrap();
            let partitions = ProExpertDispatchPlan::gathered_partitions(rank, 1024, &ids).unwrap();
            let mut actual = BTreeSet::new();
            let mut expected = BTreeSet::new();
            let mut grouped_counts = [0; 48];
            let mut legacy_counts = [0; 48];
            for (offset, rows) in partitions {
                let plan = ProExpertDispatchPlan::from_gathered_proof(
                    rank,
                    rows,
                    &ids[offset * 6..(offset + rows) * 6],
                    &weights[offset * 6..(offset + rows) * 6],
                )
                .unwrap();
                for row in plan.rows {
                    assert!(actual.insert((
                        row.token + offset,
                        row.route_slot,
                        row.sorted_slot,
                        row.physical_row / 128
                    )));
                }
                for (sum, count) in grouped_counts.iter_mut().zip(plan.counts) {
                    *sum += count;
                }
            }
            for offset in (0..1024).step_by(128) {
                let plan = ProExpertDispatchPlan::from_proof(
                    rank,
                    128,
                    &ids[offset * 6..(offset + 128) * 6],
                    &weights[offset * 6..(offset + 128) * 6],
                )
                .unwrap();
                for row in plan.rows {
                    assert!(expected.insert((
                        row.token + offset,
                        row.route_slot,
                        row.sorted_slot,
                        row.physical_row / 128
                    )));
                }
                for (sum, count) in legacy_counts.iter_mut().zip(plan.counts) {
                    *sum += count;
                }
            }
            assert_eq!(actual, expected);
            assert_eq!(grouped_counts, legacy_counts);
        }
        for rows in [0, 3, 384, 1025, usize::MAX] {
            assert!(ProExpertDispatchPlan::gathered_partitions(
                ProRank::new(0, 8).unwrap(),
                rows,
                &[]
            )
            .is_err());
        }
        let mut invalid = ids;
        invalid[0] = invalid[1];
        assert!(ProExpertDispatchPlan::gathered_partitions(
            ProRank::new(0, 8).unwrap(),
            1024,
            &invalid
        )
        .is_err());
    }
}
