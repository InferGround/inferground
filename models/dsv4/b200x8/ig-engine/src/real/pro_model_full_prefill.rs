//! Eager full-prompt rank paired with the existing per-layer EP8 loop.
use super::super::pro_block_ffn::FullPrefillSharedWorkspace;
use super::super::pro_megamoe_runtime::{
    ProMegaMoeFullPrefillRoutes, ProMegaMoeFullPrefillTokens, FULL_PREFILL_ROWS,
};
use super::super::ProF32Activation;
use super::super::pro_mhc_m8192::{Destinations, Previous, ProMhcM8192, Weights};
use super::super::pro_packed_attention::ProFullPrefillAttention;
use super::decode_timing::{DecodePhase, DecodeTiming};
use super::*;
use ring::digest::{digest, Context, SHA256};
use crate::{
    pro_paged_kv::PagedKv, pro_schedule::StepId, ProFullAttentionArtifacts, ProMegaMoeArtifact,
    ProMhcM8192Artifacts, ProPackedAttentionLayer, ProPackedAttentionRank,
};

const HIDDEN: usize = 7168;
const HC: usize = 4;
const M: usize = FULL_PREFILL_ROWS;
pub(super) const BACKEND: &str = "packed_sglang_full_prefill";

pub(super) fn tail_sha256(activation: &ProBf16Activation, cols: usize) -> Result<String> {
    if activation.rows != M || activation.cols != cols
        || activation.buffer().bytes() != M * cols * 2
    {
        return Err("Full prefill boundary has unexpected BF16 geometry".into());
    }
    hash_span(activation.buffer(), (M - 1) * cols * 2, cols * 2)
}

fn hash_span(buffer: &DeviceBuf, offset: usize, bytes: usize) -> Result<String> {
    if offset.checked_add(bytes).is_none_or(|end| end > buffer.bytes()) {
        return Err("Full prefill detail exceeded the resident buffer".into());
    }
    let mut row = vec![0; bytes];
    buffer.read(offset, &mut row)?;
    Ok(digest(&SHA256, &row).as_ref().iter().map(|byte| format!("{byte:02x}")).collect())
}

fn hash_slab(buffer: &DeviceBuf, bytes: usize) -> Result<String> {
    if bytes == 0 || bytes > buffer.bytes() {
        return Err("Full prefill slab exceeded the resident buffer".into());
    }
    let mut state = Context::new(&SHA256);
    let mut host = vec![0; (16 << 20).min(bytes)];
    for offset in (0..bytes).step_by(host.len()) {
        let size = host.len().min(bytes - offset);
        buffer.read(offset, &mut host[..size])?;
        state.update(&host[..size]);
    }
    Ok(state.finish().as_ref().iter().map(|byte| format!("{byte:02x}")).collect())
}

#[derive(Default)]
pub(super) struct PrefillTrace {
    pub layers: Vec<[String; 4]>,
    pub layer1_attention: std::collections::BTreeMap<&'static str, String>,
    pub layer0_ffn: std::collections::BTreeMap<&'static str, String>,
    pub layer0_attention: std::collections::BTreeMap<&'static str, String>,
    pub layer2_flashmla_inputs: std::collections::BTreeMap<&'static str, String>,
    pub layer2_flashmla_indices: std::collections::BTreeMap<String, Vec<i32>>,
    pub layer2_flashmla_c4_membership: Option<String>,
    pub layer2_flashmla_output: std::collections::BTreeMap<String, String>,
}

pub struct ProFullPrefillArtifacts<'a> {
    pub attention: ProFullAttentionArtifacts<'a>,
    pub mhc: ProMhcM8192Artifacts<'a>,
    pub score_topk: ProMegaMoeArtifact<'a>,
}

pub(super) struct FullPrefillBackend {
    attention: ProFullPrefillAttention,
    mhc: ProMhcM8192,
    norms: Vec<[DeviceBuf; 2]>,
    middle: ProBf16Activation,
    hidden: ProBf16Activation,
    attention_gates: Gates,
    ffn_gates: Gates,
    attention_output: ProBf16Activation,
    ffn: FullPrefillFfnWorkspace,
}

// All operations using these buffers enqueue on the rank's per-thread stream.
// The same allocations can serve the next layer after the previous layer's
// consumers in stream order. The wave guard drains before input owners drop.
struct FullPrefillFfnWorkspace {
    logits: ProF32Activation,
    routes: ProMegaMoeFullPrefillRoutes,
    routed: ProBf16Activation,
    shared: Option<FullPrefillSharedWorkspace>,
}

impl FullPrefillFfnWorkspace {
    fn allocate(owner: &ProOperatorOwner, split_shared: bool, hybrid: bool) -> Result<Self> {
        const EXPERTS: usize = 384;
        Ok(Self {
            logits: ProF32Activation {
                data: allocate(owner, M * EXPERTS * 4)?,
                rows: M, cols: EXPERTS, owner: owner.child(),
            },
            routes: ProMegaMoeFullPrefillRoutes::allocate(owner)?,
            routed: activation(owner, HIDDEN)?,
            shared: split_shared.then(|| FullPrefillSharedWorkspace::allocate_for(owner, hybrid)).transpose()?,
        })
    }
}

struct Gates {
    post: DeviceBuf,
    comb: DeviceBuf,
}

impl Gates {
    fn allocate(owner: &ProOperatorOwner) -> Result<Self> {
        Ok(Self {
            post: allocate(owner, M * HC * 4)?,
            comb: allocate(owner, M * HC * HC * 4)?,
        })
    }

    fn outputs<'a>(&'a mut self, hidden: &'a mut ProBf16Activation) -> Destinations<'a> {
        Destinations {
            post: &mut self.post,
            comb: &mut self.comb,
            hidden,
        }
    }

    fn previous<'a>(
        &'a self,
        residual: &'a ProBf16Activation,
        branch: &'a ProBf16Activation,
    ) -> Previous<'a> {
        Previous {
            residual,
            branch,
            post: &self.post,
            comb: &self.comb,
        }
    }
}

fn activation(owner: &ProOperatorOwner, cols: usize) -> Result<ProBf16Activation> {
    Ok(ProBf16Activation {
        data: allocate(owner, M * cols * 2)?,
        rows: M,
        cols,
        owner: owner.child(),
    })
}

fn drain_stream() {
    if let Err(error) = ig_kernels::sync_per_thread() {
        eprintln!("Full prefill worker failed to drain: {error}");
        std::process::abort();
    }
}

// Declared after the wave's tokens and residual, so it also drains first on
// early returns. Success resolves once, after terminal sampling.
pub(super) struct WaveDrain(bool);

impl WaveDrain {
    pub(super) fn new(full_prefill: bool) -> Self {
        Self(full_prefill)
    }

    pub(super) fn finish(&mut self) {
        if self.0 {
            drain_stream();
            self.0 = false;
        }
    }
}

impl Drop for WaveDrain {
    fn drop(&mut self) {
        self.finish();
    }
}

fn drain_boundary<T>(queued: Result<T>, timed: bool) -> Result<T> {
    if timed || queued.is_err() {
        drain_stream();
    }
    queued
}

impl FullPrefillBackend {
    pub(super) fn query_for_b32(&self) -> &crate::real::pro_packed_attention::ProPackedFullQuery {
        &self.attention.query
    }

    pub(super) fn allocate(
        owner: &ProOperatorOwner,
        rank: &ProPackedAttentionRank,
        blocks: &mut [Block],
        experts: &mut ProMegaMoeRuntime,
        artifacts: ProFullPrefillArtifacts<'_>,
        reserve: u64,
    ) -> Result<Self> {
        let mhc = ProMhcM8192::open(owner, artifacts.mhc)?;
        experts.load_full_prefill_score(artifacts.score_topk)?;
        let attention = ProFullPrefillAttention::allocate(
            rank,
            blocks.iter_mut().map(|block| &mut block.attention),
            artifacts.attention,
            reserve,
        )?;
        // The packed MoE gates share the joined library's rows entry.
        if crate::real::packed_rows_linear() && attention.compressor.rows_linear().is_none() {
            return Err("IG_PRO_PACKED_ROWS_LINEAR=1 needs the joined compressor library's ds_pro_rows_mm_f32".into());
        }
        for block in blocks.iter_mut() {
            block.ffn.provision_rows_linear(attention.compressor.rows_linear());
        }
        // Packed blocks' index head weights may take the same library's SGLang linear
        // (IG_PRO_INDEX_WEIGHTS_LINEAR).
        crate::real::pro_index::provision_index_linear(attention.compressor.index_linear());
        let norms = blocks
            .iter()
            .map(|block| {
                Ok([
                    block.attention.load_full_prefill_mhc_norm()?,
                    block.ffn.load_full_prefill_mhc_norm()?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            attention,
            mhc,
            norms,
            middle: activation(owner, HC * HIDDEN)?,
            hidden: activation(owner, HIDDEN)?,
            attention_gates: Gates::allocate(owner)?,
            ffn_gates: Gates::allocate(owner)?,
            attention_output: activation(owner, HIDDEN)?,
            ffn: FullPrefillFfnWorkspace::allocate(
                owner, experts.mode() == ProMegaMoeMode::W4A4 || experts.hybrid_prefill(), experts.hybrid_prefill(),
            )?,
        })
    }

    /// R2 D-1b: append the NextN block's mHC norms and Q LoRA weight as layer
    /// 61. It has no compressors (pure SWA), so nothing is provisioned there.
    pub(super) fn attach_nextn(&mut self, block: &mut Block) -> Result<()> {
        let layer = crate::real::pro_native::PRO_NEXTN_LAYER;
        if self.norms.len() != layer || self.attention.q_lora_weights.len() != layer {
            return Err("NextN full prefill must follow the 61 main layers".into());
        }
        block.ffn.provision_rows_linear(self.attention.compressor.rows_linear());
        let weight = block.attention.load_full_q_lora_weight(&self.attention.q_lora)?;
        self.norms.push([
            block.attention.load_full_prefill_mhc_norm()?,
            block.ffn.load_full_prefill_mhc_norm()?,
        ]);
        self.attention.q_lora_weights.push(weight);
        Ok(())
    }

    pub(super) fn stage_sparse_metadata(
        &mut self, rank: &ProPackedAttentionRank, pages: &PagedKv, step: StepId,
    ) -> Result<()> {
        self.attention.workspace.clear_gather_status()?;
        self.attention.workspace.stage_full_dense(rank, pages, step)?;
        self.attention.c4_writer.prepare_step(rank, pages, step, &self.attention.c4_selector)
    }

    /// R2 E-3: the deferred gather status of a drained prefill step.
    pub(super) fn check_gather_status(&self) -> Result<()> {
        self.attention.workspace.check_gather_status()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer(
        &mut self,
        index: usize,
        block: &mut Block,
        slot: usize,
        context: &ProDeepGemmContext,
        rank: &ProPackedAttentionRank,
        packed_layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
        step: StepId,
        experts: &mut ProMegaMoeRuntime,
        tokens: &ProMegaMoeFullPrefillTokens,
        residual: &mut ProBf16Activation,
        timing: &mut Option<DecodeTiming>,
        mut record: Option<&mut PrefillTrace>,
    ) -> Result<()> {
        let [attn_gamma, ffn_gamma] = self
            .norms
            .get(index)
            .ok_or("Full prefill norm layer is absent")?;
        let slot_attention = block.wide_packed_slot_mut(slot)?;
        let attn_controls = Weights::bind(slot_attention.full_prefill_mhc(), attn_gamma);
        let attn_residual = record.as_ref().map(|_| tail_sha256(residual, HC * HIDDEN)).transpose()?;
        let timed = timing.is_some() || record.is_some();
        DecodeTiming::layer_start(timing);
        DecodeTiming::segment_start(timing);
        let queued = unsafe {
            self.mhc.pre(
                &attn_controls,
                residual,
                self.attention_gates.outputs(&mut self.hidden),
            )
        };
        drain_boundary(queued, timed)?;
        DecodeTiming::segment(timing, "mhc_pre");
        let attn_normalized = record.as_ref().map(|_| tail_sha256(&self.hidden, HIDDEN)).transpose()?;
        if let Some(trace) = record.as_mut().filter(|_| index == 0) {
            trace.layer0_ffn.insert("attention_input", hash_span(self.hidden.buffer(), 0, M * HIDDEN * 2)?);
        }
        if let Some(trace) = record.as_mut().filter(|_| index == 1) {
            let bytes = M * HIDDEN * 2;
            trace.layer1_attention.insert("normalized_slab", hash_span(self.hidden.buffer(), 0, bytes)?);
        }
        let full_layer0 = index == 0 && context.rank().rank() == 0;
        let full_layer2 = index == 2 && context.rank().rank() == 0;
        if let Some(trace) = record.as_mut().filter(|_| full_layer0) {
            trace.layer0_attention.insert("attention_residual", hash_slab(residual.buffer(), M * HC * HIDDEN * 2)?);
            trace.layer0_attention.insert("attention_post", hash_slab(&self.attention_gates.post, M * HC * 4)?);
            trace.layer0_attention.insert("attention_comb", hash_slab(&self.attention_gates.comb, M * HC * HC * 4)?);
        }
        let queued = slot_attention.finish_full_prefill_output(
            context,
            &mut self.attention,
            rank,
            packed_layer,
            pages,
            step,
            &self.hidden,
            &mut self.attention_output,
            |name, buffer, row_bytes| {
                // Undrained segment ends at each observation point (timing only).
                let label = match name {
                    "q_lora_norm" => Some("attn.q_lora"),
                    "wq_b" => Some("attn.wq_b"),
                    "qkv_a" => Some("attn.qkv_compressors"),
                    "query" => Some("attn.query_out"),
                    "flashmla" => Some("attn.core"),
                    "inverse_rope" => Some("attn.inverse_rope"),
                    "woa" => Some("attn.woa"),
                    "wob" => Some("attn.wob"),
                    _ => None,
                };
                if let Some(label) = label {
                    DecodeTiming::segment(timing, label);
                }
                let query_detail = matches!(name, "q_lora_norm" | "wq_b");
                if let Some(trace) = record.as_mut().filter(|_| index == 1 && !query_detail) {
                    trace.layer1_attention.insert(name, hash_span(buffer, (M - 1) * row_bytes, row_bytes)?);
                } else if let Some(trace) = record.as_mut().filter(|_| full_layer0) {
                    trace.layer0_attention.insert(name, hash_slab(buffer, M * row_bytes)?);
                }
                if let Some(trace) = record.as_mut().filter(|_| full_layer2) {
                    match name {
                        "query" => {
                            trace.layer2_flashmla_inputs.insert("q", hash_slab(buffer, M * row_bytes)?);
                        }
                        "c4_sink" => {
                            trace.layer2_flashmla_inputs.insert("sink", hash_slab(buffer, row_bytes)?);
                        }
                        "flashmla" => {
                            for row in [4095, 4099, 8191] {
                                trace.layer2_flashmla_output.insert(
                                    row.to_string(), hash_span(buffer, row * row_bytes, row_bytes)?,
                                );
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            },
        );
        DecodeTiming::segment(timing, "attn.finish_return");
        drain_boundary(queued, timed)?;
        DecodeTiming::segment(timing, "attn.drain");
        DecodeTiming::layer_end(timing);
        if let Some(trace) = record.as_mut().filter(|_| full_layer2) {
            let indices = self.attention.workspace.visit_c4_full_inputs(
                |name, buffer, bytes| {
                    trace.layer2_flashmla_inputs.insert(name, hash_slab(buffer, bytes)?);
                    Ok(())
                },
            )?;
            trace.layer2_flashmla_inputs.insert("indices", indices.indices_sha256);
            trace.layer2_flashmla_c4_membership = Some(indices.c4_membership_sha256);
            trace.layer2_flashmla_indices = indices.samples;
        }

        DecodeTiming::mark(timing, DecodePhase::AttentionExecute);
        let ffn_controls = Weights::bind(block.ffn.full_prefill_mhc(), ffn_gamma);
        let queued = unsafe {
            self.mhc.post_pre(
                &ffn_controls,
                self.attention_gates.previous(residual, &self.attention_output),
                &mut self.middle,
                self.ffn_gates.outputs(&mut self.hidden),
            )
        };
        drain_boundary(queued, timed)?;
        if let Some(trace) = record.as_mut().filter(|_| index == 0) {
            trace.layer0_ffn.insert("ffn_input", hash_span(self.hidden.buffer(), 0, M * HIDDEN * 2)?);
        }
        if let Some(trace) = record.as_mut().filter(|_| full_layer0) {
            trace.layer0_attention.insert("ffn_residual", hash_slab(self.middle.buffer(), M * HC * HIDDEN * 2)?);
        }
        if let (Some(record), Some(attn_residual), Some(attn_normalized)) =
            (record.as_mut(), attn_residual, attn_normalized)
        {
            record.layers.push([
                attn_residual,
                attn_normalized,
                tail_sha256(&self.middle, HC * HIDDEN)?,
                tail_sha256(&self.hidden, HIDDEN)?,
            ]);
        }
        let done = run_experts(
            index,
            block,
            experts,
            context,
            &self.hidden,
            tokens,
            timing,
            &mut self.ffn,
            |branch| {
                if let Some(trace) = record.as_mut().filter(|_| index == 0) {
                    trace.layer0_ffn.insert(
                        "ffn_branch", hash_span(branch.buffer(), 0, M * HIDDEN * 2)?,
                    );
                }
                unsafe {
                    self.mhc.post(self.ffn_gates.previous(&self.middle, branch), residual)
                }
            },
        );
        let done = drain_boundary(done, record.is_some());
        DecodeTiming::mark(timing, DecodePhase::FfnSplit);
        done
    }
}

#[allow(clippy::too_many_arguments)]
fn run_experts(
    layer: usize,
    block: &Block,
    experts: &mut ProMegaMoeRuntime,
    context: &ProDeepGemmContext,
    hidden: &ProBf16Activation,
    tokens: &ProMegaMoeFullPrefillTokens,
    timing: &mut Option<DecodeTiming>,
    scratch: &mut FullPrefillFfnWorkspace,
    finish: impl FnOnce(&ProBf16Activation) -> Result<()>,
) -> Result<()> {
    let weights = block
        .packed_experts
        .as_ref()
        .ok_or("Full prefill experts are absent")?;
    let FullPrefillFfnWorkspace { logits, routes, routed, shared } = scratch;
    // R3 hybrid: a step with idle or decoding peers keeps the W4A8 fused shared experts.
    let split = experts.mode() == ProMegaMoeMode::W4A4 || experts.hybrid_step();
    let mut shared = shared.as_mut().filter(|_| split);
    let queued = unsafe {
        if let Some(shared) = shared.as_deref_mut() {
            if experts.hybrid_step() {
                // R3 hybrid: the separate shared branch from the W4A8 shared weights.
                shared.enqueue_hybrid(experts, weights, hidden)?;
            } else {
                block.ffn.enqueue_shared_full_prefill(context, hidden, shared)?;
            }
        }
        block.ffn.full_prefill_router_logits(experts, hidden, logits)?;
        if layer < 3 {
            block.ffn.full_prefill_hash_routes(experts, logits, tokens, routes)
        } else {
            block.ffn.full_prefill_score_routes(experts, logits, tokens, routes)
        }
    };
    let timed = timing.is_some();
    drain_boundary(queued, timed)?;
    let input = routes.packed(hidden)?;
    DecodeTiming::mark(timing, DecodePhase::FfnPrepare);
    let queued = DecodeTiming::enqueue(timing, || unsafe {
        experts.enqueue_full_prefill(weights, input, &mut routed.data)
    });
    // R2 E-2 (profiling only): warm relaunches of the same layer, before the
    // shared add, so the layer's output is unchanged.
    let queued = queued.and_then(|()| DecodeTiming::repeat(timing, || unsafe {
        experts.enqueue_full_prefill(weights, routes.packed(hidden)?, &mut routed.data)
    }));
    let queued = queued.and_then(|()| {
        if let Some(shared) = shared.as_deref() {
            unsafe { experts.add_full_prefill_shared(&mut routed.data, &shared.output) }?;
        }
        Ok(())
    });
    drain_boundary(queued, timed)?;
    DecodeTiming::after_ffn_drain(timing)?;
    DecodeTiming::mark(timing, DecodePhase::FfnOperator);
    finish(routed)
}
