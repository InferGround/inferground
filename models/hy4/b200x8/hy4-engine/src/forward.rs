//! The host decode step -- one token through the trunk to f32 logits.
//!
//! This is the host reference decode path: a single
//! token, `S = 1`, all 78 trunk layers, no device at all. Every operator it needs that the
//! kernel list does not have yet (RMSNorm, element-wise glue, the BF16 `lm_head` GEMV) runs
//! here through the host twins in `hy4-kernels`, which is what makes the step runnable
//! on a plain CPU and, therefore, comparable against an independent Python reference.
//!
//! Layout of the work:
//!
//! | step | here |
//! | -- | -- |
//! | 0-9 | attention: norms, the five FP8 projections, MLA RoPE, the packed BF16 KV write |
//! | 10-16 | the DSA indexer: prepare, RoPE, encode/cache, score, mask, top-k, cache write |
//! | 15 | `full` layers publish the set, `shared` layers reuse it (`TopkChain` fail-fast) |
//! | 17-21 | KV expansion, sparse MLA attention, `o_proj`, residual, post-attention norm |
//! | 22-25 | router, top-8 experts, shared expert (or the dense MLP on layers 0-2) |
//! | 26-27 | final norm and the BF16 `lm_head` logits |
//!
//! Two decisions from the spec are load-bearing here and are **not** the upstream W8A8
//! path: activations stay f32, and both KV arena layouts are implemented -- BF16
//! (the first pass: `1024 bf16 NoPE + 0 scale + 128 B bf16 rope`) and the FP8
//! packed row (`512 e4m3 NoPE + 16 B of four f32 dynamic block scales + 128 B bf16 rope`).
//! The FP8 **producer/consumer** pair (quantize on write, dequantize on read) is part of
//! the FP8 KV rule, so it lives here rather than in a later wave; the legacy 576-byte row
//! is refused before any numeric run by `KvGeometry::validate`.
//!
//! Three things the spec could not have known are recorded as corrections, all verified
//! against the pinned upstream source (`_scratch/hy4/refs/tf_glm_moe_dsa.py`):
//!
//! 1. **`q_a_layernorm` / `kv_a_layernorm` use eps `1e-6`, not the config's `rms_norm_eps`
//!    (1e-5).** Both call sites construct the norm with no eps argument (`:336`, `:344`),
//!    so the class default at `:49` applies, while the trunk norms pass
//!    `config.rms_norm_eps` (`:594-595`, `:673`). Using one epsilon for both is a silent
//!    correctness bug; see [`QKV_A_LAYERNORM_EPS`].
//! 2. **The indexer K cache holds the *post-RoPE* key.** Upstream rotates first and then
//!    calls `update_indexer` (`:229-237`), so the engine rope-encodes the current row,
//!    caches it, and scores the decoded rows directly instead of rotating them again.
//! 3. **The dense/sparse branch comes from `mlp_layer_types`, with `first_k_dense_replace`
//!    as the fallback**, and the two are cross-checked (`Hy4Config::dense_layers`).
//!
//! The capture-window check (no host round trip inside a capture) cannot be exercised yet:
//! there is no capture and no device step on the host path. The device step owns that gate.

use hy4_kernels::act_quant::act_quant_dynamic_host;
use hy4_kernels::dequant::{bf16_to_f32, dequant_block_f32_host, f32_to_bf16_rne};
use hy4_kernels::elementwise::{
    accumulate_scaled_host, add_in_place_host, narrow_host, silu_mul_host,
};
use hy4_kernels::fp8_layout::scale_shape;
use hy4_kernels::grouped_gemm::{grouped_gemm_host, GroupedGemmKind, GroupedWeight};
use hy4_kernels::indexer::{
    causal_mask, indexer_prepare_host, indexer_scores_only_host, topk_indices_host, INDEX_HEAD_DIM,
    INDEX_N_HEADS, INDEX_TOPK,
};
use hy4_kernels::indexer_k::{decode_row, decode_row_bf16, encode_row, encode_row_bf16};
use hy4_kernels::moe::router_host;
use hy4_kernels::norm::{rms_norm_host, CLASS_DEFAULT_EPS};
use hy4_kernels::rope::{apply_rope_interleaved_host, RopeLayout, RopeTable, ROPE_DIM};
use hy4_kernels::sparse::{sparse_mla_attention_host, SparsePlan};
use hy4_kernels::{Fp8Error, Fp8ScaleFmt};

use crate::graph::{layer_plan, LayerPlan, LayerStep, TopkChain};
use crate::kv::{KvConfig, KvDtype, KvHost};
use crate::mtp::{DraftSource, SpecLoop, SpeculationOutcome, SpeculativeConfig, VerifyPolicy};
use crate::sampling::argmax;
use crate::weights::{Dtype, LinearProj, PlanEntry, TensorRole, SCALE_SUFFIX};
use crate::{Error, LayerBytes, Model, Result};

/// The indexer's head count, fixed by the kernel crate (`INDEX_N_HEADS`), so the config is
/// checked against it instead of being threaded through every signature.
pub const INDEXER_HEADS: u32 = INDEX_N_HEADS;

// ---------------------------------------------------------------------------
// The host reference's internal clocks
// ---------------------------------------------------------------------------
//
// The 78-layer host reference was measured as one unmeasured leg: `leg=host_ref 732697 ms`
// in a GLM-5.3 end-to-end lane, 12.2 min of a 949 s lane and the only leg past
// its 10 min budget. A single number cannot say *where* the wall clock went, so this module
// splits the same work into four non-overlapping wall-clock sums without touching one value:
//
//   * `weights` -- the checkpoint reads the layer pays for (its non-expert tensors, the
//     routed experts it selected) plus the embedding row;
//   * `attn`    -- the attention block: input norm, the FP8 projections, MLA RoPE, the KV
//     write, the DSA indexer, KV expansion, sparse attention and `o_proj` + residual;
//   * `moe`     -- the MLP block: post-attention norm, the router, the selected experts'
//     three projections, their f64 accumulation, the shared expert and the residual;
//   * `head`    -- the final norm and the BF16 `lm_head` logits (the output head).
//
// The counters are relaxed atomics of nanoseconds and are disabled by default, so every
// other caller pays one relaxed load per region and the probe can never change an ordering.
// The parts are mutually exclusive: a nested region reports its own part and the enclosing
// part's clock is shortened by exactly that much, which keeps `sum(parts) <= parent`.
pub mod host_ref_probe {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    /// The four parts, in the order the producer emits them.
    pub const PART_NAMES: [&str; 4] = ["weights", "attn", "moe", "head"];

    /// One part of the host reference's work.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Part {
        Weights = 0,
        Attn = 1,
        Moe = 2,
        Head = 3,
    }

    impl Part {
        fn index(self) -> usize {
            self as usize
        }
    }

    static ENABLED: AtomicBool = AtomicBool::new(false);
    static NANOS: [AtomicU64; 4] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    static CALLS: [AtomicU64; 4] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];

    /// Turn the probe on (resetting the counters) or off. The producer enables it around the
    /// host reference only, so an ordinary forward pass is not instrumented.
    pub fn enable(on: bool) {
        if on {
            reset();
        }
        ENABLED.store(on, Ordering::Relaxed);
    }

    /// Whether the probe is on. A disabled probe makes [`add`] a no-op.
    pub fn enabled() -> bool {
        ENABLED.load(Ordering::Relaxed)
    }

    /// Clear every counter.
    pub fn reset() {
        for i in 0..NANOS.len() {
            NANOS[i].store(0, Ordering::Relaxed);
            CALLS[i].store(0, Ordering::Relaxed);
        }
    }

    /// Add one region's elapsed time to `part`. No-op when the probe is off.
    pub fn add(part: Part, elapsed: Duration) {
        if !enabled() {
            return;
        }
        let nanos = elapsed.as_nanos().min(u128::from(u64::MAX)) as u64;
        NANOS[part.index()].fetch_add(nanos, Ordering::Relaxed);
        CALLS[part.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// The four `(milliseconds, calls)` pairs, in [`PART_NAMES`] order.
    pub fn snapshot() -> [(u128, u64); 4] {
        let mut out = [(0u128, 0u64); 4];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = (
                u128::from(NANOS[i].load(Ordering::Relaxed)) / 1_000_000,
                CALLS[i].load(Ordering::Relaxed),
            );
        }
        out
    }

    /// One region's clock: adds its wall time to `part` when it drops, so an early `?`
    /// return is still measured instead of silently disappearing.
    pub struct Region {
        part: Part,
        start: Instant,
    }

    impl Region {
        /// Start timing `part`.
        pub fn new(part: Part) -> Self {
            Self {
                part,
                start: Instant::now(),
            }
        }
    }

    impl Drop for Region {
        fn drop(&mut self) {
            add(self.part, self.start.elapsed());
        }
    }
}

/// The indexer's head width, fixed by the kernel crate (`INDEX_HEAD_DIM`).
pub const INDEXER_HEAD_DIM: u32 = INDEX_HEAD_DIM;
/// `index_topk` ceiling the kernel-side top-k selector enforces (`INDEX_TOPK`).
pub const INDEX_TOPK_MAX: u32 = INDEX_TOPK;

/// Eps of `q_a_layernorm` / `kv_a_layernorm`: the upstream class default, **not** the
/// config's `rms_norm_eps`. See the module comment, correction 1.
pub const QKV_A_LAYERNORM_EPS: f32 = CLASS_DEFAULT_EPS;

/// Tokens per KV block for the host decode arena (matches `KvConfig::validate`'s 128 multiple).
pub const E2_BLOCK_TOKENS: u32 = 128;
/// Default arena length for a host decode smoke run. The checkpoint allows 1M positions, but a 1M
/// BF16 arena is 95 GB, so the default is a short prefix and the caller asks for more.
pub const E2_DEFAULT_MAX_TOKENS: u32 = 2048;

/// The shapes the decode step resolved from the config **and** the real tensor headers.
///
/// Nothing here is a literal from memory except the two indexer constants the kernel crate
/// already fixes: the head count comes from `q_b_proj`'s declared output width divided by
/// the config's head dim, and the vocabulary from `lm_head`'s declared row count.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardShape {
    pub layers: u32,
    pub hidden: u32,
    pub vocab: u32,
    pub num_heads: u32,
    pub qk_nope: u32,
    pub qk_rope: u32,
    pub v_head: u32,
    pub kv_lora: u32,
    pub q_lora: u32,
    pub index_heads: u32,
    pub index_dim: u32,
    pub index_topk: u32,
    pub top_k: u32,
    pub first_dense: u32,
    pub eps: f32,
    pub norm_topk_prob: bool,
    pub routed_scaling: f32,
    pub max_position_embeddings: Option<u32>,
    pub dense_layers: Vec<bool>,
}

impl ForwardShape {
    /// `qk_nope + qk_rope`: the MLA query/key head width.
    pub fn qk_head(&self) -> u32 {
        self.qk_nope + self.qk_rope
    }

    /// Resolve the step's shapes and check every cross-relation that ties a tensor header to
    /// the config. A disagreement is a named error, never a re-sliced buffer.
    pub fn resolve(model: &Model) -> Result<Self> {
        let config = model.config();
        if config.enable_ihc == Some(true) {
            // This forward (and the derived line's device paths that share
            // its shapes) carries one residual row, without Hy4's iHC and output gate.
            return Err(Error::new(
                "forward: this configuration enables Hy4's iHC (4 residual streams) and output \
                 gate; the host forward carries one residual row without them, so it never runs \
                 it: Hy4 runs on the capacity path",
            ));
        }
        config.check_shape()?;
        let fwd = config.forward_config()?;
        if fwd.hidden_size == 0 || fwd.vocab_size == 0 {
            return Err(Error::new(
                "forward: hidden_size and vocab_size must be non-zero",
            ));
        }
        if fwd.top_k == 0 {
            return Err(Error::new("forward: num_experts_per_tok must be positive"));
        }
        if config.index_topk == 0 || config.index_topk > INDEX_TOPK_MAX {
            return Err(Error::new(format!(
                "forward: index_topk is {} but the kernel top-k selector accepts 1..={INDEX_TOPK_MAX}",
                config.index_topk
            )));
        }
        if config.index_n_heads != INDEXER_HEADS {
            return Err(Error::new(format!(
                "forward: index_n_heads is {} but the indexer kernel is fixed at {INDEXER_HEADS}",
                config.index_n_heads
            )));
        }
        if config.index_head_dim != INDEXER_HEAD_DIM {
            return Err(Error::new(format!(
                "forward: index_head_dim is {} but the indexer kernel is fixed at {INDEXER_HEAD_DIM}",
                config.index_head_dim
            )));
        }
        let layers = config.num_hidden_layers;
        if layers == 0 {
            return Err(Error::new("forward: num_hidden_layers must be positive"));
        }
        let dense_layers = config.dense_layers()?;
        let qk_rope = config.qk_rope_head_dim;
        let qk_nope = config.qk_nope_head_dim;
        if qk_rope != hy4_kernels::rope::ROPE_DIM {
            return Err(Error::new(format!(
                "forward: qk_rope_head_dim is {qk_rope}, the rope table is fixed at {}",
                hy4_kernels::rope::ROPE_DIM
            )));
        }

        // The head count is a tensor fact: q_b_proj is [heads * (nope + rope), q_lora].
        let qb = linear_entry(model, 0, LinearProj::QB)?;
        let (qb_out, qb_in) = qb.shape_2d().ok_or_else(|| {
            Error::new(format!("forward: {} is not a 2-D weight", qb.name))
        })?;
        if qk_nope + qk_rope == 0 || qb_out % (qk_nope + qk_rope) != 0 {
            return Err(Error::new(format!(
                "forward: {} has {qb_out} output rows, not a multiple of qk_nope + qk_rope = {}",
                qb.name,
                qk_nope + qk_rope
            )));
        }
        let num_heads = qb_out / (qk_nope + qk_rope);
        if qb_in != config.q_lora_rank {
            return Err(Error::new(format!(
                "forward: {} input is {qb_in} but q_lora_rank is {}",
                qb.name, config.q_lora_rank
            )));
        }
        let o = linear_entry(model, 0, LinearProj::O)?;
        let (o_out, o_in) = o
            .shape_2d()
            .ok_or_else(|| Error::new(format!("forward: {} is not a 2-D weight", o.name)))?;
        let v_head = config.v_head_dim;
        if o_in != num_heads * v_head {
            return Err(Error::new(format!(
                "forward: {} input is {o_in} but num_heads * v_head_dim is {}",
                o.name,
                num_heads * v_head
            )));
        }
        if o_out != fwd.hidden_size {
            return Err(Error::new(format!(
                "forward: {} output is {o_out} but hidden_size is {}",
                o.name, fwd.hidden_size
            )));
        }

        // The vocabulary is a tensor fact: lm_head is [vocab, hidden].
        let lm = weight_entry(model, "lm_head.weight")?;
        let (lm_rows, lm_cols) = lm.shape_2d().ok_or_else(|| {
            Error::new("forward: lm_head.weight is not a 2-D weight")
        })?;
        if lm_rows != fwd.vocab_size {
            return Err(Error::new(format!(
                "forward: lm_head.weight has {lm_rows} rows but vocab_size is {}",
                fwd.vocab_size
            )));
        }
        if lm_cols != fwd.hidden_size {
            return Err(Error::new(format!(
                "forward: lm_head.weight has {lm_cols} columns but hidden_size is {}",
                fwd.hidden_size
            )));
        }
        let emb = weight_entry(model, "model.embed_tokens.weight")?;
        let (emb_rows, emb_cols) = emb.shape_2d().ok_or_else(|| {
            Error::new("forward: model.embed_tokens.weight is not a 2-D weight")
        })?;
        if emb_rows != fwd.vocab_size || emb_cols != fwd.hidden_size {
            return Err(Error::new(format!(
                "forward: embed_tokens is [{emb_rows}, {emb_cols}] but the contract is \
                 [{}, {}]",
                fwd.vocab_size, fwd.hidden_size
            )));
        }
        let num_experts = model.num_experts();
        if u32::from(num_experts) < fwd.top_k {
            return Err(Error::new(format!(
                "forward: num_experts_per_tok is {} but the checkpoint carries {num_experts} experts",
                fwd.top_k
            )));
        }

        Ok(ForwardShape {
            layers,
            hidden: fwd.hidden_size,
            vocab: fwd.vocab_size,
            num_heads,
            qk_nope,
            qk_rope,
            v_head,
            kv_lora: config.kv_lora_rank,
            q_lora: config.q_lora_rank,
            index_heads: INDEXER_HEADS,
            index_dim: INDEXER_HEAD_DIM,
            index_topk: config.index_topk,
            top_k: fwd.top_k,
            first_dense: fwd.first_dense,
            eps: fwd.rms_norm_eps,
            norm_topk_prob: fwd.norm_topk_prob,
            routed_scaling: fwd.routed_scaling,
            max_position_embeddings: fwd.max_position_embeddings,
            dense_layers,
        })
    }
}

/// The engine state a decode step mutates: the KV arena, the layer table, the rope table and
/// the full/shared top-k chain. Constructed only from the load plan and the config.
#[derive(Debug)]
pub struct DecodeState {
    shape: ForwardShape,
    kv: KvHost,
    layers: Vec<LayerPlan>,
    chain: TopkChain<Vec<u32>>,
    rope: RopeTable,
    /// The post-final-norm hidden the last host decode step produced (`forward.rs:931`,
    /// the `trunk_norm` output) and the request it belongs to. This is the MTP head's
    /// `hidden` entry; `None` until a decode step runs.
    trunk_hidden: Option<(u32, Vec<f32>)>,
    /// The cross-step host weight residency (`host_residency`). `None` is the
    /// explicit `HY4_E5_RESIDENCY=0` arm, which keeps the earlier read-every-step
    /// behaviour for an A/B. `Some` pays each layer's and each selected expert's read once.
    residency: Option<crate::host_residency::HostResidency>,
}

impl DecodeState {
    /// Build the state, cross-checking the KV arena against the config's layer/full sets.
    ///
    /// The cross-checks are all "two descriptors of one model must name the same thing": the
    /// arena's geometry (which `KvGeometry::validate` also holds to the packed
    /// `pass || scale || rot` row contract), its layer count, and its full-layer set against
    /// `indexer_types`. A disagreement here means a shared layer would read another layer's
    /// index cache.
    pub fn new(model: &Model, kv: KvHost) -> Result<Self> {
        let shape = ForwardShape::resolve(model)?;
        let config = model.config();
        // The geometry is the byte contract of the packed MLA row and of the indexer row;
        // `KvConfig::geometry` runs `KvGeometry::validate`, so a legacy 576-byte FP8 row
        // (512 NoPE with no scale slot) cannot reach a numeric run.
        let blocks = kv.physical_blocks().max(1);
        let stride = kv.config().blocks_per_request().max(1);
        kv.config()
            .geometry(blocks, stride)
            .map_err(|e| Error::new(format!("forward: KV geometry: {e}")))?;
        if kv.config().layers != shape.layers {
            return Err(Error::new(format!(
                "forward: the KV arena has {} layers but the config has {}",
                kv.config().layers, shape.layers
            )));
        }
        let full = config.full_layers();
        if kv.config().full_layers != full {
            let missing: Vec<u16> = full
                .iter()
                .copied()
                .filter(|l| !kv.config().full_layers.contains(l))
                .collect();
            let extra: Vec<u16> = kv.config()
                .full_layers
                .iter()
                .copied()
                .filter(|l| !full.contains(l))
                .collect();
            return Err(Error::new(format!(
                "forward: the KV arena's full-layer set disagrees with indexer_types \
                 (missing {missing:?}, extra {extra:?}); a shared layer would read the wrong \
                 index cache"
            )));
        }
        let layers = layer_plan(shape.layers as u16, shape.first_dense, &full)?;
        for (l, plan) in layers.iter().enumerate() {
            if plan.dense != shape.dense_layers[l] {
                return Err(Error::new(format!(
                    "forward: layer {l} is dense={} in the layer table but dense={} in the \
                     config's mlp_layer_types",
                    plan.dense, shape.dense_layers[l]
                )));
            }
        }
        let sparse = SparsePlan::from_full_layers(shape.layers as u16, &full)
            .map_err(|e| Error::new(format!("forward: layer classification refused: {e}")))?;
        let rope =
            RopeTable::model().map_err(|e| Error::new(format!("forward: rope table: {e}")))?;
        // The environment is read once, where the decode state is built. A malformed
        // switch/budget is the host_residency module's named refusal, not a silent default.
        let residency = crate::host_residency::HostResidency::from_env()?;
        Ok(Self {
            shape,
            kv,
            layers,
            chain: TopkChain::new(sparse),
            rope,
            trunk_hidden: None,
            residency,
        })
    }

    /// The cross-step host weight cache, when it is enabled.
    pub fn residency(&self) -> Option<&crate::host_residency::HostResidency> {
        self.residency.as_ref()
    }

    /// The residency witness snapshot, when the cache is enabled.
    pub fn residency_stats(&self) -> Option<crate::host_residency::ResidencyStats> {
        self.residency.as_ref().map(|cache| cache.stats())
    }

    /// Enable the cross-step host weight cache with an explicit byte budget.
    ///
    /// This is the test/CLI arm of the environment switch; production reads
    /// `HY4_E5_RESIDENCY` / `HY4_E5_RESIDENCY_BYTES` in [`DecodeState::new`]. A zero
    /// budget is the module's named refusal.
    pub fn enable_residency(&mut self, budget_bytes: u64) -> Result<()> {
        self.residency = Some(crate::host_residency::HostResidency::with_budget(
            budget_bytes,
        )?);
        Ok(())
    }

    /// Disable the cache explicitly (`HY4_E5_RESIDENCY=0`'s in-process arm).
    pub fn disable_residency(&mut self) {
        self.residency = None;
    }

    /// One layer's non-expert bytes through the residency cache (or a direct read when the
    /// cache is explicitly off). The `Arc` keeps the bytes alive after the mutable borrow of
    /// `self` ends, so the layer body can hold them across its `state.kv` mutations.
    pub fn layer_bytes(
        &mut self,
        model: &Model,
        layer: u16,
    ) -> Result<std::sync::Arc<LayerBytes>> {
        match self.residency.as_mut() {
            Some(cache) => cache.layer_bytes(model, layer),
            None => Ok(std::sync::Arc::new(
                model.read_layer_without_experts(layer)?,
            )),
        }
    }

    /// One routed expert's bytes through the residency cache (or a direct read when off).
    pub fn expert_bytes(
        &mut self,
        model: &Model,
        layer: u16,
        expert: u16,
    ) -> Result<std::sync::Arc<LayerBytes>> {
        match self.residency.as_mut() {
            Some(cache) => cache.expert_bytes(model, layer, expert),
            None => Ok(std::sync::Arc::new(
                model.read_experts(layer, &[expert])?,
            )),
        }
    }

    pub fn shape(&self) -> &ForwardShape {
        &self.shape
    }

    pub fn kv(&self) -> &KvHost {
        &self.kv
    }

    pub fn kv_mut(&mut self) -> &mut KvHost {
        &mut self.kv
    }

    pub fn layers(&self) -> &[LayerPlan] {
        &self.layers
    }

    pub fn rope(&self) -> &RopeTable {
        &self.rope
    }

    /// Start a forward pass: the top-k carry must be empty again.
    pub fn reset_forward(&mut self) {
        self.chain.reset_forward();
    }

    /// Record the post-final-norm hidden of a completed decode step for request `req`.
    pub fn set_trunk_hidden(&mut self, req: u32, hidden: Vec<f32>) {
        self.trunk_hidden = Some((req, hidden));
    }

    /// The post-final-norm hidden of the **most recent** decode step of `req`.
    ///
    /// This is the `trunk_norm` output (`forward.rs:931`), not the pre-norm residual and
    /// not an empty placeholder: a request that has not run a decode step, a request other
    /// than the one that ran, and a stored vector whose length is not `hidden_size` are all
    /// the same named refusal.
    pub fn trunk_hidden(&self, req: u32) -> Result<&[f32]> {
        match &self.trunk_hidden {
            Some((owner, hidden))
                if *owner == req && hidden.len() == self.shape.hidden as usize =>
            {
                Ok(hidden)
            }
            _ => Err(Error::new(format!(
                "mtp78: the post-final-norm hidden is not available (call order or length); \
                 request {req} has no completed decode step in this state"
            ))),
        }
    }

    /// What `layer` of sequence `seq` must do with the index set, and the fail-fast when a
    /// shared layer is reached without a live set (the engine never recomputes or
    /// zero-fills one). The sequence is named in every refusal.
    pub fn begin_layer(&mut self, layer: u16, seq: u32) -> Result<LayerStep> {
        self.chain.begin(layer, seq)
    }

    /// Publish the index set a `full` layer of sequence `seq` computed.
    pub fn publish_topk(&mut self, layer: u16, seq: u32, indices: Vec<u32>) -> Result<()> {
        self.chain.publish(layer, seq, indices)
    }

    /// The live index set of sequence `seq` in this forward pass.
    pub fn live_topk(&self, seq: u32) -> Result<Vec<u32>> {
        self.chain.carry(seq).map(|(_, v)| v.clone()).ok_or_else(|| {
            Error::new(format!(
                "forward: no indexer top-k set is live for sequence {seq} in this forward pass"
            ))
        })
    }

    /// `(published, consumed)` counters, for the lane report.
    pub fn topk_stats(&self) -> (u32, u32) {
        self.chain.stats()
    }
}

// ---------------------------------------------------------------------------
// The prefill batch shape
// ---------------------------------------------------------------------------

/// One sequence of a prefill batch: already attached, `tokens.len() >= 1`, `pos` = the
/// first new token's logical position (= the KV length already written for `request`).
///
/// A batch carries `B >= 1` of these. One sequence is one request: the KV block
/// table is addressed per request, so two sequences sharing a request would overwrite each
/// other's positions and are refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PrefillSeq<'a> {
    pub request: u32,
    pub tokens: &'a [u32],
    pub pos: u32,
}

/// A resolved sequence of a prefill batch: the request, the number of *new* (query) tokens
/// this step adds, and the first new token's logical position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SeqPlan {
    pub request: u32,
    pub len: u32,
    pub pos0: u32,
}

/// One packed query row of a prefill batch: which sequence it belongs to and its logical
/// position. The rows are sequence-major.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowRef {
    pub seq: u32,
    pub pos: u32,
}

impl SeqPlan {
    /// `T_b = pos0_b + L_b`: the number of keys this sequence's queries can see.
    pub fn key_len(&self) -> u32 {
        self.pos0 + self.len
    }

    /// The fixed top-k width of this sequence's index sets: `min(index_topk, T_b)` (D6).
    pub fn topk_width(&self, index_topk: u32) -> u32 {
        index_topk.min(self.key_len())
    }

    /// How many of query row `q`'s fixed-width entries are real selections rather than
    /// masked padding. Causal visibility is `qpos + 1` with `qpos = pos0 + q`.
    pub fn valid_row(&self, q: u32, index_topk: u32) -> u32 {
        self.topk_width(index_topk).min(self.pos0 + q + 1)
    }
}

// ---------------------------------------------------------------------------
// Model entrances
// ---------------------------------------------------------------------------

impl Model {
    /// The KV geometry of this checkpoint for a given dtype, ready for
    /// [`Model::init_decode`]. `max_tokens` and `block_tokens` are the caller's, because the
    /// arena size is a capacity decision and not a property of the weights.
    pub fn kv_config(
        &self,
        dtype: KvDtype,
        max_tokens: u32,
        block_tokens: u32,
    ) -> Result<KvConfig> {
        let config = self.config();
        if max_tokens > crate::lifecycle::MAX_CONTEXT_TOKENS {
            return Err(Error::new(format!(
                "forward: max_tokens {max_tokens} exceeds the GLM-5.3 context contract of {} \
                 (1M); the arena is sized from this number, so a larger value is refused rather \
                 than truncated",
                crate::lifecycle::MAX_CONTEXT_TOKENS
            )));
        }
        if let Some(cap) = config.max_position_embeddings {
            if max_tokens > cap {
                return Err(Error::new(format!(
                    "forward: max_tokens {max_tokens} exceeds max_position_embeddings {cap}"
                )));
            }
        }
        Ok(KvConfig {
            layers: config.num_hidden_layers,
            full_layers: config.full_layers(),
            block_tokens,
            max_tokens,
            dtype,
        })
    }

    /// Install the decode state. Every later [`Model::forward_decode`] needs it, and there is
    /// deliberately no implicit default arena. A second call is refused by the lifecycle
    /// instead of replacing the arena in place, and a checkpoint loaded with
    /// `LoadMode::AllowPartial` is refused because a forward over missing shards would read
    /// the wrong tensors.
    pub fn init_decode(&mut self, kv: KvHost) -> Result<()> {
        self.lifecycle.check_init_decode()?;
        if !self.plan.is_complete() {
            return Err(Error::new(format!(
                "lifecycle: init_decode refuses a checkpoint loaded with LoadMode::AllowPartial: \
                 {} shard(s) referenced by the index are absent ({:?}); a forward over it would \
                 read the wrong or missing tensors",
                self.plan.missing_shards.len(),
                self.plan.missing_shards
            )));
        }
        let state = DecodeState::new(self, kv)?;
        self.decode = Some(state);
        self.lifecycle.mark_decode_ready();
        Ok(())
    }

    pub fn decode_state(&self) -> Option<&DecodeState> {
        self.decode.as_ref()
    }

    pub fn decode_state_mut(&mut self) -> Option<&mut DecodeState> {
        self.decode.as_mut()
    }

    /// The host weight residency snapshot (`None` when the cache is explicitly off).
    pub fn residency_stats(&self) -> Option<crate::host_residency::ResidencyStats> {
        self.decode.as_ref()?.residency_stats()
    }

    /// The flushed witness line this decode's residency state would report.
    pub fn residency_line(&self) -> Option<String> {
        self.residency_stats().map(|stats| stats.witness_line())
    }

    /// Switch the host weight residency cache at run time.
    ///
    /// `Some(budget)` enables it with an explicit byte bound (a zero bound is the
    /// module's named refusal), `None` disables it and restores the uncached
    /// read-on-every-step arm. Production uses the `HY4_E5_RESIDENCY*` environment; this
    /// exists so the unit suite can A/B the two arms in one process without touching the
    /// process environment that other tests share.
    pub fn set_host_residency(&mut self, budget_bytes: Option<u64>) -> Result<()> {
        let state = self.decode.as_mut().ok_or_else(|| {
            Error::new(
                "forward: call init_decode before switching the host weight residency cache",
            )
        })?;
        match budget_bytes {
            Some(budget) => state.enable_residency(budget),
            None => {
                state.disable_residency();
                Ok(())
            }
        }
    }

    /// Attach a request whose logical blocks map to the given physical blocks.
    ///
    /// The lifecycle names the missing step when the arena was never installed.
    ///
    /// Behaviour change (KV table row reuse): the returned id is the **smallest empty table
    /// row** (`KvTables` row reuse), so a row freed by [`Model::detach_request`] is handed
    /// to the next request instead of growing a monotonic id. Every caller must take the
    /// returned id; none may assume it is the number of requests attached so far.
    pub fn attach_request(&mut self, table: Vec<u32>) -> Result<u32> {
        self.lifecycle.check_attach_request()?;
        let state = self
            .decode
            .as_mut()
            .ok_or_else(|| Error::new("forward: call init_decode before attach_request"))?;
        let req = state.kv.attach_request(table)?;
        self.lifecycle.mark_request_attached(req);
        Ok(req)
    }

    /// Drop a request and return its blocks to the free pool. Its table row becomes the
    /// first reuse candidate for the next attach.
    pub fn detach_request(&mut self, req: u32) -> Result<Vec<u32>> {
        self.lifecycle.check_detach_request(req)?;
        let state = self
            .decode
            .as_mut()
            .ok_or_else(|| Error::new("forward: call init_decode before detach_request"))?;
        let table = state.kv.detach_request(req)?;
        self.lifecycle.mark_request_detached(req);
        Ok(table)
    }

    /// One decode step: write the KV, run the trunk, return f32 logits.
    ///
    /// Sampling is not part of the host step (the sampler owns it); the caller receives the whole
    /// `[vocab]` logits vector so the drift gate and the top-1 comparison can both run.
    pub fn forward_decode(&mut self, req: u32, token: u32, pos: u32) -> Result<Vec<f32>> {
        self.lifecycle.check_forward(req)?;
        let mut state = self.decode.take().ok_or_else(|| {
            Error::new(
                "forward: the decode state is not initialised (call Model::init_decode with a \
                 BF16 KV arena)",
            )
        })?;
        let out = forward_token_host(self, &mut state, req, token, pos);
        self.decode = Some(state);
        out
    }

    /// The **post-final-norm** hidden of the most recent decode step of `req`
    /// (the `trunk_norm` output at `forward.rs:931`).
    ///
    /// This is the MTP head's `hidden` input. It is the norm output, not the residual and
    /// not a pre-norm value; a request that has not run a decode step is refused by name
    /// rather than returning an empty vector.
    pub fn trunk_hidden(&self, req: u32) -> Result<&[f32]> {
        let state = self.decode.as_ref().ok_or_else(|| {
            Error::new(format!(
                "mtp78: the post-final-norm hidden is not available (call order or length); \
                 request {req} has no decode state"
            ))
        })?;
        state.trunk_hidden(req)
    }

    /// One layer of the host step, reading that layer's own tensors (the per-layer entrance).
    ///
    /// The caller supplies the layer input, so a reference implementation can feed layer `i`
    /// with its own output and localise the first layer that drifts.
    pub fn forward_layer(&mut self, layer: u16, req: u32, pos: u32, h: &[f32]) -> Result<Vec<f32>> {
        self.lifecycle.check_forward(req)?;
        let mut state = self.decode.take().ok_or_else(|| {
            Error::new("forward: the decode state is not initialised (call Model::init_decode)")
        })?;
        let shape = state.shape.clone();
        let out = forward_layer_host(self, &mut state, &shape, layer, req, pos, h);
        self.decode = Some(state);
        out
    }

    /// One `full` layer's indexer step for one position, reading that layer's own tensors.
    ///
    /// `apply_rope = false` exists for the RoPE discriminating negative; the engine's own
    /// path always passes `true`.
    pub fn indexer_topk(
        &mut self,
        layer: u16,
        req: u32,
        pos: u32,
        h1: &[f32],
        q_resid: &[f32],
        apply_rope: bool,
    ) -> Result<Vec<u32>> {
        // Take the state first so the layer read goes through the same cross-step cache the
        // decode loop uses; a read failure must put the state back, so the call is wrapped.
        let mut state = self.decode.take().ok_or_else(|| {
            Error::new("forward: the decode state is not initialised (call Model::init_decode)")
        })?;
        let out = (|| {
            let bytes = state.layer_bytes(self, layer)?;
            indexer_topk_host(
                self,
                &mut state,
                &bytes,
                layer,
                req,
                pos,
                h1,
                q_resid,
                apply_rope,
            )
        })();
        self.decode = Some(state);
        out
    }

    /// One `full` layer's indexer step over `len` query rows of one request (the prefill
    /// form of [`Model::indexer_topk`]). `h1` is `[len, hidden]`, `q_resid` is
    /// `[len, q_lora]`, and the result is the fixed-width `[len, min(index_topk, T)]` index
    /// buffer with `T = pos0 + len`.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_prefill_topk(
        &mut self,
        layer: u16,
        req: u32,
        pos0: u32,
        len: u32,
        h1: &[f32],
        q_resid: &[f32],
        apply_rope: bool,
    ) -> Result<Vec<u32>> {
        let mut state = self.decode.take().ok_or_else(|| {
            Error::new("forward: the decode state is not initialised (call Model::init_decode)")
        })?;
        let out = (|| {
            let bytes = state.layer_bytes(self, layer)?;
            indexer_topk_seq_host(
                self,
                &mut state,
                &bytes,
                layer,
                req,
                pos0,
                len,
                pos0 + len,
                h1,
                q_resid,
                apply_rope,
            )
        })();
        self.decode = Some(state);
        out
    }

    /// One prefill forward over a ragged batch: one `[vocab]` logits vector per
    /// sequence, for that sequence's last token. `S = sum(tokens.len())`; the layer loop runs
    /// **once** over the packed `[S, H]`, and attention / KV / the indexer chain are
    /// per sequence.
    ///
    /// `S == 1` is exactly the decode step ([`Model::forward_decode`]), the `B = 1, L = 1`
    /// special case; `S > 1` is the real batch path. There is no fallback: an
    /// unsupported shape (an empty batch, two sequences on one request, a row outside the KV
    /// arena, a `S*T` above the u32 mask index space) is a named `Err`.
    pub fn forward_prefill(&mut self, seqs: &[PrefillSeq<'_>]) -> Result<Vec<Vec<f32>>> {
        if seqs.is_empty() {
            return Err(Error::new(
                "lifecycle: forward_prefill needs at least one sequence (got S=0)",
            ));
        }
        let mut s: u64 = 0;
        for sp in seqs {
            s += sp.tokens.len() as u64;
        }
        if s == 0 {
            return Err(Error::new(
                "lifecycle: forward_prefill needs at least one token (got S=0)",
            ));
        }
        // One sequence per request. The KV block table is addressed per request, so
        // two sequences sharing one request would overwrite each other's positions.
        for (i, a) in seqs.iter().enumerate() {
            if seqs[i + 1..].iter().any(|b| b.request == a.request) {
                return Err(Error::new(format!(
                    "prefill: request {} appears in two sequences of the same batch; a \
                     sequence must own its request (the KV block table is addressed per \
                     request)",
                    a.request
                )));
            }
        }
        let (shape, max_tokens) = {
            let state = self.decode.as_ref().ok_or_else(|| {
                Error::new(
                    "forward: the decode state is not initialised (call Model::init_decode \
                     with a KV arena)",
                )
            })?;
            (state.shape.clone(), state.kv.config().max_tokens)
        };
        let mut t_max = 0u32;
        for (b, sp) in seqs.iter().enumerate() {
            if sp.tokens.is_empty() {
                return Err(Error::new(format!(
                    "prefill: sequence {b} carries no token (L=0)"
                )));
            }
            for (i, &token) in sp.tokens.iter().enumerate() {
                // Every row is checked, not only the first one.
                let pos = sp.pos.checked_add(i as u32).ok_or_else(|| {
                    Error::new(format!(
                        "prefill: sequence {b} row {i} overflows the position space (pos0={})",
                        sp.pos
                    ))
                })?;
                if pos >= max_tokens {
                    return Err(Error::new(format!(
                        "prefill: sequence {b} row {i} is at position {pos}, outside the KV \
                         arena (max_tokens={max_tokens})"
                    )));
                }
                if token >= shape.vocab {
                    return Err(Error::new(format!(
                        "prefill: token id {token} (sequence {b} row {i}) is outside the \
                         vocabulary (vocab={})",
                        shape.vocab
                    )));
                }
            }
            t_max = t_max.max(sp.pos + sp.tokens.len() as u32);
        }
        let s32 = u32::try_from(s).map_err(|_| {
            Error::new(format!(
                "prefill: S = {s} exceeds the u32 row index space"
            ))
        })?;
        check_prefill_mask_space(s32, t_max)?;
        // Every request of the batch walks the same lifecycle check, and a refusal
        // names the request that failed.
        for sp in seqs {
            self.lifecycle.check_forward(sp.request)?;
        }
        if s32 == 1 {
            // O5(a): one sequence, one token is the decode step, not a re-implementation.
            let sp = &seqs[0];
            return Ok(vec![self.forward_decode(sp.request, sp.tokens[0], sp.pos)?]);
        }
        let mut state = self.decode.take().ok_or_else(|| {
            Error::new("forward: the decode state is not initialised (call Model::init_decode)")
        })?;
        let out = forward_prefill_host(self, &mut state, seqs);
        self.decode = Some(state);
        out
    }

    /// Temperature-0 speculative generation over one attached request.
    ///
    /// The prompt is ingested by the ordinary host decode step; each iteration then drafts
    /// `cfg.draft_steps` tokens through `source`, verifies them against the **real** host
    /// target, and emits only tokens the target would itself emit greedily. The output is
    /// therefore token for token the non-speculative greedy sequence (proved constructively
    /// by `tests/e5_mtp.rs`), and the accept length is an observation, never a gate.
    ///
    /// `policy` is the negative injection: `VerifyPolicy::AcceptAlways` takes a draft
    /// unconditionally and **must** break token identity, which is how the identity gate is
    /// shown to have teeth. Every engine call passes `VerifyPolicy::Correct`.
    ///
    /// The draft source is the seam the MTP head plugs into. Producing draft tokens through
    /// the real layer-78 projections needs device-resident MTP weights (the device `STEP_GAPS`
    /// gap), so the head is a node-only leg; this host loop is where the speculative token-identity
    /// criterion is judged.
    pub fn forward_speculative<D: DraftSource>(
        &mut self,
        req: u32,
        prompt: &[u32],
        new_tokens: u32,
        cfg: SpeculativeConfig,
        source: &mut D,
        policy: VerifyPolicy,
    ) -> Result<SpeculationOutcome> {
        cfg.validate()?;
        if prompt.is_empty() {
            return Err(Error::new(
                "forward: forward_speculative needs at least one prompt token to predict from",
            ));
        }
        if new_tokens == 0 {
            return Err(Error::new(
                "forward: forward_speculative needs new_tokens >= 1",
            ));
        }
        let shape = self
            .decode
            .as_ref()
            .ok_or_else(|| {
                Error::new(
                    "forward: the decode state is not initialised (call Model::init_decode)",
                )
            })?
            .shape
            .clone();
        // Ingest the prompt; the last logits name the target's greedy token at the first
        // generated position.
        let mut last = Vec::new();
        for (i, &token) in prompt.iter().enumerate() {
            if token >= shape.vocab {
                return Err(Error::new(format!(
                    "forward: speculative prompt token {token} at {i} is outside the vocabulary \
                     (vocab={})",
                    shape.vocab
                )));
            }
            last = self.forward_decode(req, token, i as u32)?;
        }
        // `cur` is always the target's own greedy token for `pos`: accepted drafts equal it,
        // and a rejected draft is replaced by it, which is why the emitted sequence cannot
        // differ from the non-speculative one for a correct verify.
        let mut cur = argmax(&last)?;
        let mut pos = prompt.len() as u32;
        let mut spec = SpecLoop::new(cfg)?;
        let mut outcome = SpeculationOutcome {
            tokens: Vec::new(),
            config: cfg,
            iterations: 0,
            accepted: 0,
            replayed: 0,
            accept_lengths: Vec::new(),
            shares: Vec::new(),
        };
        while outcome.tokens.len() < new_tokens as usize {
            spec.begin_iteration()?;
            // The sharing rule: with sharing on, step 0 computes the set and the rest reuse
            // it; with sharing off every step computes its own.
            let computed = source.index_set()?;
            let owned: Vec<Option<Vec<u32>>> = if cfg.head.share_index {
                (0..cfg.draft_steps)
                    .map(|step| if step == 0 { Some(computed.clone()) } else { None })
                    .collect()
            } else {
                let mut sets = Vec::with_capacity(cfg.draft_steps as usize);
                sets.push(Some(computed));
                for _ in 1..cfg.draft_steps {
                    sets.push(Some(source.index_set()?));
                }
                sets
            };
            let refs: Vec<Option<&[u32]>> = owned.iter().map(|set| set.as_deref()).collect();
            let steps = spec.draft_iteration(&refs)?;
            outcome.shares.extend(steps.iter().map(|step| step.share));
            let mut drafts = Vec::with_capacity(cfg.draft_steps as usize);
            for step in 0..cfg.draft_steps {
                let token = source.propose(step, pos + step)?;
                if token >= shape.vocab {
                    return Err(Error::new(format!(
                        "forward: speculative draft token {token} at step {step} is outside the \
                         vocabulary (vocab={})",
                        shape.vocab
                    )));
                }
                drafts.push(token);
            }
            let mut accepted_here = 0u32;
            let mut emitted_here = 0u32;
            // `cur` is the target's own greedy token for position `pos + step`; `drafts[step]`
            // is the proposal for the same position. A draft is accepted exactly when it
            // equals `cur`; either way the token that is placed and forwarded is a token the
            // target itself would emit, which is the token-identity argument. The injection
            // (`AcceptAlways`) places the draft instead, so it must diverge.
            let mut step = 0usize;
            while step <= cfg.draft_steps as usize {
                if outcome.tokens.len() >= new_tokens as usize {
                    break;
                }
                let draft = if step < cfg.draft_steps as usize {
                    Some(drafts[step])
                } else {
                    None
                };
                let accept = draft.is_some_and(|d| d == cur);
                let take = match policy {
                    VerifyPolicy::Correct => accept,
                    VerifyPolicy::AcceptAlways => draft.is_some(),
                };
                let place = if take { draft.unwrap_or(cur) } else { cur };
                let logits = self.forward_decode(req, place, pos + step as u32)?;
                let greedy = argmax(&logits)?;
                outcome.tokens.push(place);
                emitted_here += 1;
                if let Some(d) = draft {
                    spec.verify(d, cur);
                    if take {
                        accepted_here += 1;
                    } else {
                        // The correction ends the iteration: later drafts were conditioned on
                        // the rejected one and are discarded.
                        cur = greedy;
                        break;
                    }
                }
                cur = greedy;
                step += 1;
            }
            spec.close_iteration()?;
            outcome.accept_lengths.push(accepted_here);
            pos += emitted_here;
            outcome.iterations = spec.iterations();
        }
        let (accepted, replayed) = spec.acceptance();
        outcome.accepted = accepted;
        outcome.replayed = replayed;
        Ok(outcome)
    }
}

// ---------------------------------------------------------------------------
// The step
// ---------------------------------------------------------------------------

/// One decode step on the host: `token` at `pos` of request `req` -> f32 logits.
pub fn forward_token_host(
    model: &Model,
    state: &mut DecodeState,
    req: u32,
    token: u32,
    pos: u32,
) -> Result<Vec<f32>> {
    let shape = state.shape.clone();
    let max_tokens = state.kv.config().max_tokens;
    if pos >= max_tokens {
        return Err(Error::new(format!(
            "forward: position {pos} is outside the KV arena (max_tokens={max_tokens})"
        )));
    }
    if token >= shape.vocab {
        return Err(Error::new(format!(
            "forward: token id {token} is outside the vocabulary (vocab={})",
            shape.vocab
        )));
    }
    require_attached(state, req, pos)?;
    state.reset_forward();

    let embed_clock = std::time::Instant::now();
    let mut h = embedding_row(model, token, &shape)?;
    host_ref_probe::add(host_ref_probe::Part::Weights, embed_clock.elapsed());
    for layer in 0..shape.layers as u16 {
        h = forward_layer_host(model, state, &shape, layer, req, pos, &h)?;
    }
    // The output head (final norm + the BF16 `lm_head` GEMV) is the fourth
    // host-reference part; the per-layer parts are counted inside the loop above.
    let head_clock = std::time::Instant::now();
    let hn = trunk_norm(model, &h, &shape)?;
    // The post-final-norm hidden is the MTP head's `hidden` input, so it
    // is recorded here (it used to be consumed by the LM head and dropped).
    state.set_trunk_hidden(req, hn.clone());
    let logits = lm_head_logits(model, &hn, &shape)?;
    host_ref_probe::add(host_ref_probe::Part::Head, head_clock.elapsed());
    Ok(logits)
}

/// One trunk layer of the host decode step (the layer-slicing entrance).
///
/// Public on purpose: the layer-level A/B against the reference feeds layer `i` with the
/// reference's own input, so this is where a per-layer drift is localised.
///
/// This is the `B = 1, L = 1` special case of [`forward_layer_batch_host`], which is the
/// single implementation.
pub fn forward_layer_host(
    model: &Model,
    state: &mut DecodeState,
    shape: &ForwardShape,
    layer: u16,
    req: u32,
    pos: u32,
    h: &[f32],
) -> Result<Vec<f32>> {
    let seqs = [SeqPlan {
        request: req,
        len: 1,
        pos0: pos,
    }];
    let rows = [RowRef { seq: 0, pos }];
    forward_layer_batch_host(model, state, shape, layer, &seqs, &rows, h)
}

/// Prefix sum of the sequence lengths: the first packed row of sequence `b`.
fn row_start(seqs: &[SeqPlan], b: usize) -> u32 {
    seqs[..b].iter().map(|s| s.len).sum()
}

/// One trunk layer over a packed prefill batch: `h` is `[S, H]` sequence-major, `rows[r]`
/// names the `(sequence, logical position)` of row `r`.
///
/// Every row-dominated operator runs once with `rows = S` (`rms_norm_host`,
/// `fp8_linear_rows`, the dense/shared MLP, `o_proj`); attention, the indexer, the KV
/// writes and the 21/57 top-k chain are **per sequence**, because the KV arena and the
/// indexer K cache are addressed per request. `S = 1` reproduces
/// [`forward_layer_host`]'s previous arithmetic exactly.
pub fn forward_layer_batch_host(
    model: &Model,
    state: &mut DecodeState,
    shape: &ForwardShape,
    layer: u16,
    seqs: &[SeqPlan],
    rows: &[RowRef],
    h: &[f32],
) -> Result<Vec<f32>> {
    let s = rows.len() as u32;
    if layer as u32 >= shape.layers {
        return Err(Error::new(format!(
            "forward: layer {layer} is out of range (0..{})",
            shape.layers
        )));
    }
    if s == 0 {
        return Err(Error::new(format!(
            "forward: layer {layer} got an empty prefill row set"
        )));
    }
    if h.len() < s as usize * shape.hidden as usize {
        return Err(Error::new(format!(
            "forward: layer {layer} input is {} wide, expected {} for S={s}",
            h.len(),
            s as usize * shape.hidden as usize
        )));
    }
    // The packed row map must be exactly sequence-major over the plans: a mismatch here is
    // the ragged-arithmetic defect, so it is named before any weight is read.
    let mut expect = 0u32;
    for (b, sp) in seqs.iter().enumerate() {
        for q in 0..sp.len {
            let r = &rows[expect as usize];
            if r.seq != b as u32 || r.pos != sp.pos0 + q {
                return Err(Error::new(format!(
                    "forward: layer {layer}: packed row {expect} is (seq {}, pos {}) but \
                     sequence {b} row {q} must be (seq {b}, pos {})",
                    r.seq,
                    r.pos,
                    sp.pos0 + q
                )));
            }
            expect += 1;
        }
    }
    if expect != s {
        return Err(Error::new(format!(
            "forward: layer {layer}: the row map carries {s} rows but the sequence plans need \
             {expect}"
        )));
    }
    let hay = format!("model.layers.{layer}");
    let dense = shape.dense_layers[layer as usize];

    // The layer's non-expert tensors: attention, norms, router, shared experts and, on the
    // dense layers, the MLP. The routed experts are streamed separately, after routing.
    // Read **once** per layer for the whole batch and, with the host
    // residency cache, **once per process** rather than once per decode step.
    let weights_clock = std::time::Instant::now();
    let layer_bytes = state.layer_bytes(model, layer)?;
    let bytes: &LayerBytes = &layer_bytes;
    host_ref_probe::add(host_ref_probe::Part::Weights, weights_clock.elapsed());

    // ---- attention ------------------------------------------------------
    let attn_clock = std::time::Instant::now();
    let h1 = rms_tensor_rows(
        model,
        bytes,
        &format!("{hay}.input_layernorm.weight"),
        h,
        s,
        shape.hidden,
        shape.eps,
    )?;
    let qa = fp8_linear_rows(
        model,
        bytes,
        &format!("{hay}.self_attn.q_a_proj.weight"),
        &h1,
        s,
        shape.q_lora,
        shape.hidden,
    )?;
    let q_resid = rms_tensor_rows(
        model,
        bytes,
        &format!("{hay}.self_attn.q_a_layernorm.weight"),
        &qa,
        s,
        shape.q_lora,
        QKV_A_LAYERNORM_EPS,
    )?;
    let kv_lora_rope = shape.kv_lora + shape.qk_rope;
    let kva = fp8_linear_rows(
        model,
        bytes,
        &format!("{hay}.self_attn.kv_a_proj_with_mqa.weight"),
        &h1,
        s,
        kv_lora_rope,
        shape.hidden,
    )?;
    let kpass = rms_tensor_strided(
        model,
        bytes,
        &format!("{hay}.self_attn.kv_a_layernorm.weight"),
        &kva,
        s,
        kv_lora_rope,
        shape.kv_lora,
        QKV_A_LAYERNORM_EPS,
    )?;
    // The tables are per position, and every row of the packed batch has its own.
    let positions: Vec<u32> = rows.iter().map(|r| r.pos).collect();
    let (cos, sin) = state
        .rope
        .cos_sin(&positions)
        .map_err(|e| Error::new(format!("forward: layer {layer} rope table: {e}")))?;
    let rope = shape.qk_rope as usize;
    let kv_lora = shape.kv_lora as usize;
    let mut krot = vec![0.0f32; s as usize * rope];
    for r in 0..s as usize {
        let src = r * kv_lora_rope as usize + kv_lora;
        krot[r * rope..(r + 1) * rope].copy_from_slice(&kva[src..src + rope]);
    }
    apply_rope_interleaved_host(&mut krot, &cos, &sin, s, shape.qk_rope, RopeLayout::MlaRopeLast)
        .map_err(|e| Error::new(format!("forward: layer {layer} kv rope: {e}")))?;
    // Each row is written at its own sequence's request and its own position.
    for r in 0..s as usize {
        let request = seqs[rows[r].seq as usize].request;
        write_mla_row(
            &mut state.kv,
            request,
            layer,
            rows[r].pos,
            &kpass[r * kv_lora..(r + 1) * kv_lora],
            &krot[r * rope..(r + 1) * rope],
        )?;
    }

    let mut q = fp8_linear_rows(
        model,
        bytes,
        &format!("{hay}.self_attn.q_b_proj.weight"),
        &q_resid,
        s,
        shape.num_heads * shape.qk_head(),
        shape.q_lora,
    )?;
    apply_mla_query_rope_host(&mut q, &cos, &sin, s, shape.num_heads, shape.qk_head())
        .map_err(|e| Error::new(format!("forward: layer {layer} q rope: {e}")))?;

    // ---- DSA indexer + full/shared chaining (per sequence) --------------
    let mut seq_indices: Vec<Vec<u32>> = Vec::with_capacity(seqs.len());
    for (b, sp) in seqs.iter().enumerate() {
        let lo = row_start(seqs, b) as usize * shape.hidden as usize;
        let hi = lo + sp.len as usize * shape.hidden as usize;
        let qlo = row_start(seqs, b) as usize * shape.q_lora as usize;
        let qhi = qlo + sp.len as usize * shape.q_lora as usize;
        let step = state
            .begin_layer(layer, b as u32)
            .map_err(|e| Error::new(format!("forward: layer {layer}: {e}")))?;
        match step {
            LayerStep::Compute => {
                let idx = indexer_topk_seq_host(
                    model,
                    state,
                    bytes,
                    layer,
                    sp.request,
                    sp.pos0,
                    sp.len,
                    sp.key_len(),
                    &h1[lo..hi],
                    &q_resid[qlo..qhi],
                    true,
                )?;
                state.publish_topk(layer, b as u32, idx.clone())?;
                seq_indices.push(idx);
            }
            LayerStep::Reuse { .. } => seq_indices.push(state.live_topk(b as u32)?),
        }
    }

    // ---- expand the cached latents, attend, project (per sequence) ------
    let heads = shape.num_heads as usize;
    let qk = shape.qk_head() as usize;
    let vh = shape.v_head as usize;
    let mut o = vec![0.0f32; s as usize * heads * vh];
    for (b, sp) in seqs.iter().enumerate() {
        let r0 = row_start(seqs, b) as usize;
        let (keys, values) = expand_kv(
            model,
            state,
            bytes,
            layer,
            sp.request,
            sp.pos0,
            sp.len,
            shape,
        )?;
        let t = sp.key_len();
        let k_sel = sp.topk_width(shape.index_topk);
        // The fixed-width row carries real selections first and masked padding
        // after; `valid` is how many of the fixed-width entries are real for each row.
        let valid: Vec<u32> = (0..sp.len)
            .map(|q| sp.valid_row(q, shape.index_topk))
            .collect();
        let q_lo = r0 * heads * qk;
        let q_hi = q_lo + sp.len as usize * heads * qk;
        let o_seq = sparse_mla_attention_host(
            &q[q_lo..q_hi],
            &keys,
            &values,
            &seq_indices[b],
            &valid,
            sp.len,
            t,
            k_sel,
            shape.num_heads,
            shape.qk_head(),
            shape.v_head,
        )
        .map_err(|e| Error::new(format!("forward: layer {layer} sparse attention: {e}")))?;
        let o_lo = r0 * heads * vh;
        o[o_lo..o_lo + o_seq.len()].copy_from_slice(&o_seq);
    }
    let oa = fp8_linear_rows(
        model,
        bytes,
        &format!("{hay}.self_attn.o_proj.weight"),
        &o,
        s,
        shape.hidden,
        shape.num_heads * shape.v_head,
    )?;
    let mut h2 = h.to_vec();
    add_in_place_host(&mut h2, &oa).map_err(map_glue)?;
    host_ref_probe::add(host_ref_probe::Part::Attn, attn_clock.elapsed());

    // ---- MLP ------------------------------------------------------------
    // The MLP block is its own part. The routed-expert read inside
    // `moe_mlp` reports to `weights`, so this clock subtracts exactly that read and the two
    // parts stay disjoint.
    let moe_clock = std::time::Instant::now();
    let h3 = rms_tensor_rows(
        model,
        bytes,
        &format!("{hay}.post_attention_layernorm.weight"),
        &h2,
        s,
        shape.hidden,
        shape.eps,
    )?;
    let (y, expert_read) = if dense {
        (
            swiglu_prefix_rows(model, bytes, &format!("{hay}.mlp"), &h3, s, shape.hidden)?,
            std::time::Duration::ZERO,
        )
    } else {
        moe_mlp(model, bytes, layer, &h3, s, shape, state)?
    };
    host_ref_probe::add(
        host_ref_probe::Part::Moe,
        moe_clock.elapsed().saturating_sub(expert_read),
    );
    let mut h4 = h2;
    add_in_place_host(&mut h4, &y).map_err(map_glue)?;
    Ok(h4)
}

/// One `full` layer's indexer step for one position, reading that layer's own tensors.
///
/// This is the `L = 1` special case of [`indexer_topk_seq_host`], which is the single
/// implementation.
#[allow(clippy::too_many_arguments)]
pub fn indexer_topk_host(
    model: &Model,
    state: &mut DecodeState,
    bytes: &LayerBytes,
    layer: u16,
    req: u32,
    pos: u32,
    h1: &[f32],
    q_resid: &[f32],
    apply_rope: bool,
) -> Result<Vec<u32>> {
    indexer_topk_seq_host(model, state, bytes, layer, req, pos, 1, pos + 1, h1, q_resid, apply_rope)
}

/// One `full` layer's indexer step over `len` query rows of one request: prepare, RoPE,
/// encode/cache, score, causal mask, top-k (steps 10-16 of the prefill dataflow table).
///
/// `apply_rope` is a parameter only so the RoPE negative can run the same code with the
/// rotation skipped and show the selected set changes; every engine call passes `true`.
///
/// The indexer's `k_norm` is **not** an RMSNorm: it is a `LayerNorm(128, eps = 1e-6)` with
/// both a weight and a bias (operator contract O6), which is why it is read as a pair and
/// why `indexer_prepare_host` runs the mean/variance path rather than [`rms_norm_host`].
///
/// `h1` and `q_resid` are `[len, hidden]` / `[len, q_lora]` for the sequence's own query
/// rows. `key_len` is that sequence's own addressable key count `T_b` (`valid_len`,
/// never the batch maximum), so the returned buffer is `[len, min(index_topk, T_b)]` (D6
/// fixed width).
#[allow(clippy::too_many_arguments)]
pub fn indexer_topk_seq_host(
    model: &Model,
    state: &mut DecodeState,
    bytes: &LayerBytes,
    layer: u16,
    req: u32,
    pos0: u32,
    len: u32,
    key_len: u32,
    h1: &[f32],
    q_resid: &[f32],
    apply_rope: bool,
) -> Result<Vec<u32>> {
    let shape = state.shape.clone();
    if len == 0 {
        return Err(Error::new(format!(
            "forward: layer {layer} indexer got L=0 for request {req}"
        )));
    }
    if key_len < pos0 + len {
        return Err(Error::new(format!(
            "forward: layer {layer} indexer key axis {key_len} does not cover sequence rows \
             {pos0}..{} of request {req}",
            pos0 + len
        )));
    }
    if !state
        .layers()
        .get(layer as usize)
        .map(|p| matches!(p.kind, hy4_kernels::sparse::LayerKind::Full))
        .unwrap_or(false)
    {
        return Err(Error::new(format!(
            "forward: layer {layer} has no indexer (it is a shared layer), so it cannot compute an index set"
        )));
    }
    let hay = format!("model.layers.{layer}");
    let ikey = format!("{hay}.self_attn.indexer");
    // The indexer kernels consume f32 weights: the two FP8 projections are
    // dequantized, and k_norm / weights_proj are read from their BF16 storage.
    let wk = dequant_weight_f32(model, bytes, &format!("{ikey}.wk.weight"))?;
    let wq_b = dequant_weight_f32(model, bytes, &format!("{ikey}.wq_b.weight"))?;
    let k_norm_w = bf16_tensor(model, bytes, &format!("{ikey}.k_norm.weight"))?;
    let k_norm_b = bf16_tensor(model, bytes, &format!("{ikey}.k_norm.bias"))?;
    let weights_proj = bf16_tensor(model, bytes, &format!("{ikey}.weights_proj.weight"))?;

    // The query half is this sequence's `len` new rows; the key half is the same `len`
    // projected rows (`key_len = len`), which are written to this request's indexer K cache.
    // The keys of the earlier positions come from that cache.
    let (mut q_scratch, k_row) = indexer_prepare_host(
        h1,
        q_resid,
        &wq_b,
        &wk,
        &k_norm_w,
        &k_norm_b,
        len,
        len,
        shape.hidden,
        shape.q_lora,
    )
    .map_err(|e| Error::new(format!("forward: indexer prepare: {e}")))?;
    let mut k_current = k_row;
    // The table is per position, and row `r = q * index_heads + h` belongs to position
    // `pos0 + q` -- `r / index_heads` of the expanded table.
    let positions: Vec<u32> = (0..len).map(|q| pos0 + q).collect();
    if apply_rope {
        let (cos, sin) = state
            .rope
            .cos_sin(&positions)
            .map_err(|e| Error::new(format!("forward: indexer rope table: {e}")))?;
        // The indexer scores all `index_heads` heads, so the query rotation must cover the
        // first 64 dims of EVERY head of EVERY query row, not only the first head of a row.
        // The first 64 dims are the RoPE half: the loader serves `wq_b`, `wk` and `k_norm`
        // with each head's RoPE half (the checkpoint's dims 64..128) moved to the front
        // (`weights::indexer_layout`), as SGLang's loader does before its indexer splits
        // `[..., :qk_rope_head_dim]` off every head (python/sglang/srt/layers/attention/dsa/
        // dsa_indexer.py:1106-1116), with cos/sin broadcast over the head axis.
        // `apply_rope_interleaved_host` reads one 64-wide table row per row it rotates
        // (`cos[r*64..(r+1)*64]`), so the table is expanded to one row per
        // `(position, head)` and the query is rotated as `len * index_heads` rows of
        // `index_dim`. Passing `len` rows of `index_heads * index_dim` rotates only head 0
        // of each query row; passing a single position's table rotates only position 0.
        let (cos_heads, sin_heads) = rope_table_per_head(&cos, &sin, len, shape.index_heads);
        apply_rope_interleaved_host(
            &mut q_scratch,
            &cos_heads,
            &sin_heads,
            len * shape.index_heads,
            shape.index_dim,
            RopeLayout::IndexerRopeFirst,
        )
        .map_err(|e| Error::new(format!("forward: indexer q rope: {e}")))?;
        apply_rope_interleaved_host(
            &mut k_current,
            &cos,
            &sin,
            len,
            shape.index_dim,
            RopeLayout::IndexerRopeFirst,
        )
        .map_err(|e| Error::new(format!("forward: indexer k rope: {e}")))?;
    }
    // Upstream caches the post-rope key (`refs/tf_glm_moe_dsa.py:229-237`: rotate, then
    // `update_indexer`), so the row written here is the roped one and the scores read it back.
    // Each new row is written at `(request, pos0 + q)` -- the sequence's own positions.
    let row_bytes = state.kv.config().dtype.indexer_row_bytes() as usize;
    let dim = shape.index_dim as usize;
    for q in 0..len as usize {
        let mut row = vec![0u8; row_bytes];
        match state.kv.config().dtype {
            KvDtype::Bf16 => encode_row_bf16(&k_current[q * dim..(q + 1) * dim], &mut row),
            KvDtype::Fp8E4M3 => encode_row(&k_current[q * dim..(q + 1) * dim], &mut row),
        }
        .map_err(|e| Error::new(format!("forward: indexer K encode: {e}")))?;
        state
            .kv
            .write_indexer_k(req, layer, pos0 + q as u32, &row)
            .map_err(|e| Error::new(format!("forward: indexer K write layer {layer}: {e}")))?;
    }

    // The key axis is this sequence's own `0..T_b`; nothing outside it is addressable.
    let t = key_len;
    let mut k_scratch = vec![0.0f32; (t * shape.index_dim) as usize];
    for p in 0..t {
        let mut cached = vec![0u8; row_bytes];
        state
            .kv
            .read_indexer_k(req, layer, p, &mut cached)
            .map_err(|e| Error::new(format!("forward: indexer K read layer {layer}: {e}")))?;
        let lo = (p * shape.index_dim) as usize;
        match state.kv.config().dtype {
            KvDtype::Bf16 => {
                decode_row_bf16(&cached, &mut k_scratch[lo..lo + shape.index_dim as usize])
            }
            KvDtype::Fp8E4M3 => {
                decode_row(&cached, &mut k_scratch[lo..lo + shape.index_dim as usize])
            }
        }
        .map_err(|e| Error::new(format!("forward: indexer K decode: {e}")))?;
    }
    let scores = indexer_scores_only_host(
        h1,
        &weights_proj,
        &q_scratch,
        &k_scratch,
        len,
        t,
        shape.hidden,
    )
    .map_err(|e| Error::new(format!("forward: indexer scores: {e}")))?;
    let mask = causal_mask(len, t, pos0);
    let k_sel = shape.index_topk.min(t);
    topk_indices_host(&scores, &mask, len, t, k_sel)
        .map_err(|e| Error::new(format!("forward: indexer top-k: {e}")))
}

// ---------------------------------------------------------------------------
// Layer helpers
// ---------------------------------------------------------------------------

/// The router, the top-8 experts and the shared expert, summed (`O7`/`O8`/`O9`).
///
/// `h3` is `[rows, hidden]`. The router runs once with `rows = rows` (one
/// launch / one group per expert); the routed experts are evaluated per `(row, slot)` so the
/// per-row accumulation order is the slot order, which keeps `rows = 1` bit-identical to the
/// host decode step. Grouping several rows of one expert into a single `grouped_gemm_host`
/// call is a throughput item, not a prefill correctness one.
///
/// **Parallelism without moving a value.** The `top_k` slots of one row
/// are independent: each reads its own expert's staged bytes and runs the same three
/// projections on the same input. Their outputs are computed in parallel through the
/// project's checked split ([`crate::ep8_moe::map_parallel`], the `MULTI_CARD_HOST_RULE`
/// shape: `std::thread::scope`, bounded chunks, every result placed back at its request
/// index), while the f64 accumulation still runs slot `0..top_k` in the reference's own
/// order -- so the reduction order, and therefore every bit of `moe_out`, is unchanged.
///
/// The second return value is the time spent reading the routed experts, which the caller
/// books to the `weights` part and subtracts from its own `moe` clock.
///
/// **Host residency.** The experts are fetched one `(layer, expert)` set at a time
/// through [`DecodeState::expert_bytes`], which is a checkpoint read only on the first
/// selection and a cache hit afterwards. The sets are resolved **before** the parallel map
/// (the cache is `&mut`), then each slot borrows its own set, so the workers still see the
/// exact bytes the serial read produced and the arithmetic is untouched.
#[allow(clippy::too_many_arguments)]
fn moe_mlp(
    model: &Model,
    bytes: &LayerBytes,
    layer: u16,
    h3: &[f32],
    rows: u32,
    shape: &ForwardShape,
    state: &mut DecodeState,
) -> Result<(Vec<f32>, std::time::Duration)> {
    if rows == 0 {
        return Err(Error::new(format!(
            "forward: layer {layer} MoE got an empty row set"
        )));
    }
    let hay = format!("model.layers.{layer}");
    let gate_w = bf16_tensor(model, bytes, &format!("{hay}.mlp.gate.weight"))?;
    let ne = model.num_experts();
    if gate_w.len() != ne as usize * shape.hidden as usize {
        return Err(Error::new(format!(
            "forward: {hay}.mlp.gate.weight is {} values, expected [{ne}, {}]",
            gate_w.len(),
            shape.hidden
        )));
    }
    let bias = f32_tensor(
        model,
        bytes,
        &format!("{hay}.mlp.gate.e_score_correction_bias"),
    )?;
    if bias.len() != ne as usize {
        return Err(Error::new(format!(
            "forward: {hay}.mlp.gate.e_score_correction_bias is {} values, expected {ne}",
            bias.len()
        )));
    }
    if h3.len() < rows as usize * shape.hidden as usize {
        return Err(Error::new(format!(
            "forward: layer {layer} MoE input is {} wide, expected [{rows}, {}]",
            h3.len(),
            shape.hidden
        )));
    }
    let routed = router_host(
        h3,
        &gate_w,
        &bias,
        rows,
        shape.hidden,
        u32::from(ne),
        shape.top_k,
        shape.norm_topk_prob,
        shape.routed_scaling,
    )
    .map_err(|e| Error::new(format!("forward: layer {layer} router: {e}")))?;

    // One read per distinct routed expert, in first-occurrence order (for `rows = 1` that is
    // exactly the decode list: the router picks distinct experts). With the residency cache the
    // read happens only the first time this process selects the expert.
    let mut picked: Vec<u16> = Vec::new();
    for e in &routed.indices {
        let expert = u16::try_from(*e).map_err(|_| {
            Error::new(format!(
                "forward: layer {layer} router returned expert {e}, out of range"
            ))
        })?;
        if !picked.contains(&expert) {
            picked.push(expert);
        }
    }
    // The routed experts' own bytes are the layer's expert I/O: booked to `weights` so the
    // MLP part reports compute and not disk.
    let read_clock = std::time::Instant::now();
    let mut expert_sets: Vec<std::sync::Arc<LayerBytes>> = Vec::with_capacity(picked.len());
    for expert in &picked {
        expert_sets.push(state.expert_bytes(model, layer, *expert)?);
    }
    let expert_read = read_clock.elapsed();
    host_ref_probe::add(host_ref_probe::Part::Weights, expert_read);

    let hidden = shape.hidden as usize;
    let top_k = shape.top_k as usize;
    let shared = swiglu_prefix_rows(
        model,
        bytes,
        &format!("{hay}.mlp.shared_experts"),
        h3,
        rows,
        shape.hidden,
    )?;
    // One key per (row, slot), in the reference's own order, so the parallel results come
    // back in slot order and the accumulation below is the serial loop's. `set_of_slot`
    // maps each slot to its entry in `expert_sets`, resolved above.
    let slots: Vec<(usize, usize)> = (0..rows as usize)
        .flat_map(|r| (0..top_k).map(move |slot| (r, slot)))
        .collect();
    let mut set_of_slot = Vec::with_capacity(slots.len());
    for &(r, slot) in &slots {
        let expert = routed.indices[r * top_k + slot];
        let expert = u16::try_from(expert)
            .map_err(|_| Error::new(format!("forward: layer {layer} router expert out of range")))?;
        let index = picked.iter().position(|p| *p == expert).ok_or_else(|| {
            Error::new(format!(
                "forward: layer {layer} router selected expert {expert} after the read set was \
                 resolved"
            ))
        })?;
        set_of_slot.push(index);
    }
    let workers = crate::ep8_moe::host_parallel_workers(slots.len());
    let per_slot = crate::ep8_moe::map_parallel(&slots, workers, |&(r, slot)| {
        let expert = routed.indices[r * top_k + slot];
        let x = &h3[r * hidden..(r + 1) * hidden];
        swiglu_prefix_rows(
            model,
            &expert_sets[set_of_slot[r * top_k + slot]],
            &format!("{hay}.mlp.experts.{expert}"),
            x,
            1,
            shape.hidden,
        )
    })?;
    let mut out = vec![0.0f32; rows as usize * hidden];
    for r in 0..rows as usize {
        let mut acc = vec![0.0f64; hidden];
        for slot in 0..top_k {
            accumulate_scaled_host(
                &mut acc,
                &per_slot[r * top_k + slot],
                routed.weights[r * top_k + slot] as f64,
            )
            .map_err(map_glue)?;
        }
        let o = &mut out[r * hidden..(r + 1) * hidden];
        narrow_host(&acc, o).map_err(map_glue)?;
        add_in_place_host(o, &shared[r * hidden..(r + 1) * hidden]).map_err(map_glue)?;
    }
    Ok((out, expert_read))
}

/// `down(silu(gate(x)) * up(x))` for one FP8 projection prefix (dense MLP, shared expert or
/// one routed expert -- all three share this shape, only the intermediate width differs,
/// and it is read from the gate weight's own declared rows): one `grouped_gemm_host` group
/// per projection with `rows_per_expert = rows` (steps 23b/24 of the prefill dataflow table).
fn swiglu_prefix_rows(
    model: &Model,
    bytes: &LayerBytes,
    prefix: &str,
    x: &[f32],
    rows: u32,
    hidden: u32,
) -> Result<Vec<f32>> {
    let gate_name = format!("{prefix}.gate_proj.weight");
    let gate_entry = weight_entry(model, &gate_name)?;
    let mi = gate_entry
        .shape_2d()
        .map(|(rows, _)| rows)
        .ok_or_else(|| Error::new(format!("forward: {gate_name} is not a 2-D weight")))?;
    let gate = fp8_linear_rows(model, bytes, &gate_name, x, rows, mi, hidden)?;
    let up = fp8_linear_rows(
        model,
        bytes,
        &format!("{prefix}.up_proj.weight"),
        x,
        rows,
        mi,
        hidden,
    )?;
    let mut act = vec![0.0f32; rows as usize * mi as usize];
    silu_mul_host(&gate, &up, &mut act).map_err(map_glue)?;
    fp8_linear_rows(
        model,
        bytes,
        &format!("{prefix}.down_proj.weight"),
        &act,
        rows,
        hidden,
        mi,
    )
}

/// Expand the cached latents of every visible position into `K`/`V` (`O4`'s `expand_kv`).
///
/// `k_pass` is the cached 512-wide latent, `kv_b_proj` expands it to
/// `[heads, qk_nope + v_head]` per position, `k_rot` is shared across the heads, and the key
/// is `cat(k_nope, k_rot)` (`refs/tf_glm_moe_dsa.py:362-379`).
///
/// The visible key axis is the sequence's own `0..T` with `T = pos0 + len`: the MLA
/// rows of earlier positions plus this step's `len` new rows.
#[allow(clippy::too_many_arguments)]
fn expand_kv(
    model: &Model,
    state: &mut DecodeState,
    bytes: &LayerBytes,
    layer: u16,
    req: u32,
    pos0: u32,
    len: u32,
    shape: &ForwardShape,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let name = format!("model.layers.{layer}.self_attn.kv_b_proj.weight");
    let kvb = dequant_weight_f32(model, bytes, &name)?;
    let heads = shape.num_heads as usize;
    let per_head = (shape.qk_nope + shape.v_head) as usize;
    if kvb.len() != heads * per_head * shape.kv_lora as usize {
        return Err(Error::new(format!(
            "forward: {name} is {} values, expected [{}, {}]",
            kvb.len(),
            heads * per_head,
            shape.kv_lora
        )));
    }
    if len == 0 {
        return Err(Error::new(format!(
            "forward: layer {layer} expand_kv got L=0 for request {req}"
        )));
    }
    let t = pos0 + len;
    let mut keys = vec![0.0f32; t as usize * heads * shape.qk_head() as usize];
    let mut values = vec![0.0f32; t as usize * heads * shape.v_head as usize];
    for p in 0..t {
        let (latent, rot) = read_mla_row(&state.kv, req, layer, p, shape)?;
        let mut expanded = vec![0.0f32; heads * per_head];
        matvec_f64(
            &kvb,
            &latent,
            (heads * per_head) as u32,
            shape.kv_lora,
            &mut expanded,
        );
        for h in 0..heads {
            let src = h * per_head;
            let k_base = (p as usize * heads + h) * shape.qk_head() as usize;
            let v_base = (p as usize * heads + h) * shape.v_head as usize;
            let nope = shape.qk_nope as usize;
            let rope = shape.qk_rope as usize;
            let vdim = shape.v_head as usize;
            keys[k_base..k_base + nope].copy_from_slice(&expanded[src..src + nope]);
            keys[k_base + nope..k_base + nope + rope].copy_from_slice(&rot[..rope]);
            values[v_base..v_base + vdim].copy_from_slice(&expanded[src + nope..src + nope + vdim]);
        }
    }
    Ok((keys, values))
}

// ---------------------------------------------------------------------------
// Weight access
// ---------------------------------------------------------------------------

/// A `[rows, scope]` FP8 linear over one row of activations, through the existing grouped
/// GEMM host twin (one expert group of one row), which is the host-twin decision: the block-128
/// dequantizer and the f64 accumulation have exactly one implementation. A projection served at
/// the checkpoint's BF16 (the process's revert table's, `weights::active_revert_set`) takes the same f64
/// accumulation over its widened BF16 weight ([`fp8_linear_rows`]).
pub fn fp8_linear(
    model: &Model,
    bytes: &LayerBytes,
    name: &str,
    x: &[f32],
    out_dim: u32,
    in_dim: u32,
) -> Result<Vec<f32>> {
    fp8_linear_rows(model, bytes, name, x, 1, out_dim, in_dim)
}

/// The `rows`-row form of [`fp8_linear`]: the same single expert group, with
/// `rows_per_expert = rows` instead of `1`, so the whole packed batch runs through one call.
/// `x` is `[rows, in_dim]` and the result is `[rows, out_dim]`.
pub fn fp8_linear_rows(
    model: &Model,
    bytes: &LayerBytes,
    name: &str,
    x: &[f32],
    rows: u32,
    out_dim: u32,
    in_dim: u32,
) -> Result<Vec<f32>> {
    if rows == 0 {
        return Err(Error::new(format!(
            "forward: {name} got an empty row set (rows=0)"
        )));
    }
    let entry = weight_entry(model, name)?;
    if matches!(entry.role, TensorRole::Bf16Linear { .. } | TensorRole::Bf16Indexer { .. } | TensorRole::Bf16SharedExpert { .. }) {
        // A projection the revert table serves at the checkpoint's BF16 (`weights::active_revert_set`): the
        // BF16 weight widened, the products summed in f64, no FP8 rounding of either operand.
        check_shape_2d(entry, out_dim, in_dim)?;
        let weight = bf16_tensor(model, bytes, name)?;
        let (rows, out_dim, in_dim) = (rows as usize, out_dim as usize, in_dim as usize);
        if x.len() != rows * in_dim || weight.len() != out_dim * in_dim {
            return Err(Error::new(format!(
                "forward: {name}: {} input values for {rows} rows of {in_dim}, or a weight of {} values",
                x.len(),
                weight.len()
            )));
        }
        let mut out = vec![0.0f32; rows * out_dim];
        for (row, output) in x.chunks_exact(in_dim).zip(out.chunks_exact_mut(out_dim)) {
            for (value, column) in output.iter_mut().zip(weight.chunks_exact(in_dim)) {
                *value = row.iter().zip(column).map(|(&a, &w)| f64::from(a) * f64::from(w)).sum::<f64>() as f32;
            }
        }
        return Ok(out);
    }
    check_2d(entry, out_dim, in_dim)?;
    check_scale(entry, out_dim, in_dim)?;
    let weight = entry_bytes(bytes, name)?;
    let scale_name = format!("{name}{SCALE_SUFFIX}");
    let scale = le_f32(entry_bytes(bytes, &scale_name)?);
    let mut out = vec![0.0f32; rows as usize * out_dim as usize];
    let grouped = GroupedWeight {
        weight,
        scale: &scale,
        out_dim,
        in_dim,
    };
    grouped_gemm_host(&[x], &[grouped], &mut out, &[rows], GroupedGemmKind::Plain)
        .map_err(|e| Error::new(format!("forward: {name}: {e}")))?;
    Ok(out)
}

/// Dequantize one FP8 weight to f32 host memory (the f32 weight conversion, in the same
/// dequantizer the device path uses).
pub fn dequant_weight_f32(model: &Model, bytes: &LayerBytes, name: &str) -> Result<Vec<f32>> {
    let entry = weight_entry(model, name)?;
    if entry.dtype == Dtype::BF16 && entry.scale.is_none() {
        // Hy4's kv_b_proj is BF16 in the checkpoint and stays BF16 (the absorbed bmm).
        return bf16_tensor(model, bytes, name);
    }
    let (out_dim, in_dim) = entry
        .shape_2d()
        .ok_or_else(|| Error::new(format!("forward: {name} is not a 2-D weight")))?;
    check_2d(entry, out_dim, in_dim)?;
    check_scale(entry, out_dim, in_dim)?;
    let weight = entry_bytes(bytes, name)?;
    let scale_name = format!("{name}{SCALE_SUFFIX}");
    let scale = le_f32(entry_bytes(bytes, &scale_name)?);
    let mut out = vec![0.0f32; out_dim as usize * in_dim as usize];
    dequant_block_f32_host(
        weight,
        &scale,
        out_dim,
        in_dim,
        scale_shape(out_dim, in_dim),
        &mut out,
    )
    .map_err(|e| Error::new(format!("forward: {name}: {e}")))?;
    Ok(out)
}

/// A whole BF16 tensor as f32 (norms, the router gate, `indexer.weights_proj`).
pub fn bf16_tensor(model: &Model, bytes: &LayerBytes, name: &str) -> Result<Vec<f32>> {
    let entry = weight_entry(model, name)?;
    require_dtype(entry, &Dtype::BF16)?;
    let raw = entry_bytes(bytes, name)?;
    let want = entry.shape.iter().product::<u64>() as usize;
    if raw.len() != want * 2 {
        return Err(Error::new(format!(
            "forward: {name} has {} bytes but its shape {:?} implies {} f32 values",
            raw.len(),
            entry.shape,
            want
        )));
    }
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

/// A whole F32 tensor (the router's correction bias).
pub fn f32_tensor(model: &Model, bytes: &LayerBytes, name: &str) -> Result<Vec<f32>> {
    let entry = weight_entry(model, name)?;
    require_dtype(entry, &Dtype::F32)?;
    let raw = entry_bytes(bytes, name)?;
    let want = entry.shape.iter().product::<u64>() as usize;
    if raw.len() != want * 4 {
        return Err(Error::new(format!(
            "forward: {name} has {} bytes but its shape {:?} implies {} f32 values",
            raw.len(),
            entry.shape,
            want
        )));
    }
    Ok(le_f32(raw))
}

/// One RMSNorm over `rows` rows, with the norm weight read from this layer's bytes (prefill
/// dataflow step 1): `x` is `[rows, width]` contiguous, and `rows = 1` is the decode form.
fn rms_tensor_rows(
    model: &Model,
    bytes: &LayerBytes,
    name: &str,
    x: &[f32],
    rows: u32,
    width: u32,
    eps: f32,
) -> Result<Vec<f32>> {
    let weight = bf16_tensor(model, bytes, name)?;
    if weight.len() != width as usize {
        return Err(Error::new(format!(
            "forward: {name} is {} values but the row is {width} wide",
            weight.len()
        )));
    }
    let mut out = vec![0.0f32; rows as usize * width as usize];
    rms_norm_host(x, &weight, rows, width, eps, &mut out)
        .map_err(|e| Error::new(format!("forward: {name}: {e}")))?;
    Ok(out)
}

/// The strided form used by `kv_a_layernorm`: it norms the first `width` values of each
/// `stride`-wide row (the RoPE slice that follows is not normalized). One row at a time, so
/// `rows = 1` is bit-identical to the `rows = 1` arm of `rms_tensor_rows`.
#[allow(clippy::too_many_arguments)]
fn rms_tensor_strided(
    model: &Model,
    bytes: &LayerBytes,
    name: &str,
    x: &[f32],
    rows: u32,
    stride: u32,
    width: u32,
    eps: f32,
) -> Result<Vec<f32>> {
    let weight = bf16_tensor(model, bytes, name)?;
    if weight.len() != width as usize {
        return Err(Error::new(format!(
            "forward: {name} is {} values but the row is {width} wide",
            weight.len()
        )));
    }
    if stride < width {
        return Err(Error::new(format!(
            "forward: {name} row stride {stride} is shorter than its width {width}"
        )));
    }
    if x.len() < rows as usize * stride as usize {
        return Err(Error::new(format!(
            "forward: {name} input is {} wide, expected [{rows}, {stride}]",
            x.len()
        )));
    }
    let mut out = vec![0.0f32; rows as usize * width as usize];
    for r in 0..rows as usize {
        let src = r * stride as usize;
        let dst = r * width as usize;
        rms_norm_host(
            &x[src..src + width as usize],
            &weight,
            1,
            width,
            eps,
            &mut out[dst..dst + width as usize],
        )
        .map_err(|e| Error::new(format!("forward: {name}: {e}")))?;
    }
    Ok(out)
}

/// The final `model.norm.weight` norm (a global tensor, not a layer one).
fn trunk_norm(model: &Model, h: &[f32], shape: &ForwardShape) -> Result<Vec<f32>> {
    trunk_norm_rows(model, h, 1, shape)
}

/// The `rows`-row form of [`trunk_norm`] (the prefill batch's final norm).
fn trunk_norm_rows(model: &Model, h: &[f32], rows: u32, shape: &ForwardShape) -> Result<Vec<f32>> {
    let entry = weight_entry(model, "model.norm.weight")?;
    require_dtype(entry, &Dtype::BF16)?;
    let weight = bf16_tensor_global(model, "model.norm.weight")?;
    if weight.len() != shape.hidden as usize {
        return Err(Error::new(format!(
            "forward: model.norm.weight is {} values but hidden_size is {}",
            weight.len(),
            shape.hidden
        )));
    }
    let mut out = vec![0.0f32; rows as usize * shape.hidden as usize];
    rms_norm_host(h, &weight, rows, shape.hidden, shape.eps, &mut out)
        .map_err(|e| Error::new(format!("forward: model.norm: {e}")))?;
    Ok(out)
}

/// A global BF16 tensor (not carried in a `LayerBytes`): read on its own.
fn bf16_tensor_global(model: &Model, name: &str) -> Result<Vec<f32>> {
    let entry = weight_entry(model, name)?;
    require_dtype(entry, &Dtype::BF16)?;
    let raw = model.read_entry(name)?;
    let want = entry.shape.iter().product::<u64>() as usize;
    if raw.len() != want * 2 {
        return Err(Error::new(format!(
            "forward: {name} has {} bytes but its shape {:?} implies {} f32 values",
            raw.len(),
            entry.shape,
            want
        )));
    }
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

/// One embedding row, read by range: the whole table is ~1.9 GiB.
pub fn embedding_row(model: &Model, token: u32, shape: &ForwardShape) -> Result<Vec<f32>> {
    let entry = weight_entry(model, "model.embed_tokens.weight")?;
    require_dtype(entry, &Dtype::BF16)?;
    let start = u64::from(token) * u64::from(shape.hidden) * 2;
    let raw = model.read_entry_range(
        "model.embed_tokens.weight",
        start,
        u64::from(shape.hidden) * 2,
    )?;
    if raw.len() != shape.hidden as usize * 2 {
        return Err(Error::new(format!(
            "forward: embedding row {token} read {} bytes, expected {}",
            raw.len(),
            shape.hidden * 2
        )));
    }
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

/// `lm_head` logits, one row chunk at a time (the whole matrix is ~1.9 GiB BF16).
pub fn lm_head_logits(
    model: &Model,
    h: &[f32],
    shape: &ForwardShape,
) -> Result<Vec<f32>> {
    let entry = weight_entry(model, "lm_head.weight")?;
    check_shape_2d(entry, shape.vocab, shape.hidden)?;
    require_dtype(entry, &Dtype::BF16)?;
    /// Rows per read: 4096 * 6144 * 2 B is ~50 MiB, small enough to stay out of the way and
    /// large enough that the syscall overhead disappears.
    const CHUNK_ROWS: u32 = 4096;
    let mut out = vec![0.0f32; shape.vocab as usize];
    let hidden = shape.hidden as usize;
    let mut row = 0u32;
    while row < shape.vocab {
        let n = CHUNK_ROWS.min(shape.vocab - row);
        let start = u64::from(row) * u64::from(shape.hidden) * 2;
        let raw = model.read_entry_range(
            "lm_head.weight",
            start,
            u64::from(n) * u64::from(shape.hidden) * 2,
        )?;
        if raw.len() != n as usize * hidden * 2 {
            return Err(Error::new(format!(
                "forward: lm_head rows {row}..{} read {} bytes, expected {}",
                row + n,
                raw.len(),
                n as usize * hidden * 2
            )));
        }
        for r in 0..n as usize {
            let base = r * hidden * 2;
            let mut acc = 0.0f64;
            for (c, hv) in h.iter().enumerate().take(hidden) {
                let o = base + c * 2;
                let w = bf16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]));
                acc += *hv as f64 * w as f64;
            }
            out[(row as usize) + r] = acc as f32;
        }
        row += n;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Small shared helpers
// ---------------------------------------------------------------------------

/// The plan entry of one linear projection of one layer: FP8, or the checkpoint's BF16 on
/// a layer the revert table serves at BF16, `weights::active_revert_set` (the shape is what callers read).
pub fn linear_entry(model: &Model, layer: u16, proj: LinearProj) -> Result<&PlanEntry> {
    model
        .plan()
        .entries
        .iter()
        .find(|e| e.role == TensorRole::Fp8Linear { layer, proj } || e.role == TensorRole::Bf16Linear { layer, proj })
        .ok_or_else(|| {
            Error::new(format!(
                "forward: layer {layer} has no planned {proj:?} projection"
            ))
        })
}

fn weight_entry<'a>(model: &'a Model, name: &str) -> Result<&'a PlanEntry> {
    model.planned_entry(name).ok_or_else(|| {
        Error::new(format!(
            "forward: {name} is not in the load plan ({} planned entries)",
            model.plan().entries.len()
        ))
    })
}

fn entry_bytes<'a>(bytes: &'a LayerBytes, name: &str) -> Result<&'a [u8]> {
    bytes.get(name).ok_or_else(|| {
        Error::new(format!(
            "forward: layer {} lacks the tensor {name} (the layer read returned {} tensors)",
            bytes.layer,
            bytes.tensors.len()
        ))
    })
}

fn require_dtype(entry: &PlanEntry, want: &Dtype) -> Result<()> {
    if &entry.dtype != want {
        return Err(Error::new(format!(
            "forward: {} is {} but this path needs {}",
            entry.name, entry.dtype, want
        )));
    }
    Ok(())
}

    /// The declared shape must be exactly the requested one, with no dtype claim.
/// The declared shape must be exactly the requested one, with no dtype claim.
pub fn check_shape_2d(entry: &PlanEntry, want_out: u32, want_in: u32) -> Result<()> {
    match entry.shape_2d() {
        Some((rows, cols)) if rows == want_out && cols == want_in => Ok(()),
        other => Err(Error::new(format!(
            "forward: {} is declared {other:?} but the contract is [{want_out}, {want_in}]",
            entry.name
        ))),
    }
}

/// The declared shape must be exactly what the config-derived shape says; a mismatch names
/// both instead of letting a wrong-width weight be sliced from its longer buffer.
fn check_2d(entry: &PlanEntry, want_out: u32, want_in: u32) -> Result<()> {
    if entry.dtype != Dtype::F8E4M3 {
        return Err(Error::new(format!(
            "forward: {} is {} but the FP8 path needs F8_E4M3",
            entry.name, entry.dtype
        )));
    }
    check_shape_2d(entry, want_out, want_in)
}

fn check_scale(entry: &PlanEntry, out_dim: u32, in_dim: u32) -> Result<()> {
    let want = scale_shape(out_dim, in_dim);
    match &entry.scale {
        Some(s) if s.shape.len() == 2 && (s.shape[0] as u32, s.shape[1] as u32) == want => Ok(()),
        Some(s) => Err(Error::new(format!(
            "forward: {}{} has shape {:?} but the block-128 contract is {:?}",
            entry.name, SCALE_SUFFIX, s.shape, want
        ))),
        None => Err(Error::new(format!(
            "forward: {} carries no {} sibling",
            entry.name, SCALE_SUFFIX
        ))),
    }
}

fn le_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A single f64-accumulated matvec for a weight already in f32.
///
/// This is `grouped_gemm_host`'s inner dot loop with the dequantizer hoisted out of the KV
/// position loop: `kv_b_proj` is dequantized once per layer instead of once per visible
/// token, which would be `T` times the same work. The arithmetic is identical.
fn matvec_f64(weight: &[f32], x: &[f32], out_dim: u32, in_dim: u32, out: &mut [f32]) {
    let od = out_dim as usize;
    let id = in_dim as usize;
    for o in 0..od {
        let mut acc = 0.0f64;
        for c in 0..id {
            acc += x[c] as f64 * weight[o * id + c] as f64;
        }
        out[o] = acc as f32;
    }
}

/// Write one token's packed MLA row, in whichever layout the arena was built with.
///
/// * **BF16** (the first pass): `1024 B bf16 NoPE + 0 scale + 128 B bf16 rope`, each f32
///   narrowed once. No quantization, so the row is byte-for-byte reversible up to bf16.
/// * **FP8**: the NoPE segment is quantized **per token, per 128-wide block** with
///   the device activation quantizer (`512 e4m3 + 4 x f32 dynamic scales`, 16 B), and the RoPE
///   slice stays bf16 (`128 B`, upstream does not quantize it) -- `512 + 16 + 128 = 656 B`.
///   The scale format is `Fp8ScaleFmt::F32`, not UE8M0: the layout reserves four **f32**
///   slots, which is exactly what upstream's dynamic per-block scale needs, and coercing to
///   a power of two would throw the mantissa bits away for nothing. This is the FP8 KV producer
///   side; the reader below is its consumer side.
///
/// Both are written through `KvHost::write_mla`, which takes the three segments separately,
/// so a caller cannot forget the scale slot.
fn write_mla_row(
    kv: &mut KvHost,
    req: u32,
    layer: u16,
    pos: u32,
    kpass: &[f32],
    krot: &[f32],
) -> Result<()> {
    let dtype = kv.config().dtype;
    let (pass_segment, scale_segment) = match dtype {
        KvDtype::Bf16 => (bf16_bytes(kpass), Vec::new()),
        KvDtype::Fp8E4M3 => {
            let as_bf16: Vec<u16> = kpass.iter().map(|v| f32_to_bf16_rne(*v)).collect();
            let mut payload = vec![0u8; kpass.len()];
            let groups = kpass.len() / 128;
            let mut scales = vec![0.0f32; groups];
            act_quant_dynamic_host(
                &as_bf16,
                &mut payload,
                &mut scales,
                1,
                kpass.len() as u32,
                Fp8ScaleFmt::F32,
            )
            .map_err(|e| Error::new(format!("forward: layer {layer} NoPE quantization: {e}")))?;
            let mut scale_bytes = Vec::with_capacity(groups * 4);
            for s in &scales {
                scale_bytes.extend_from_slice(&s.to_le_bytes());
            }
            (payload, scale_bytes)
        }
    };
    let rot_segment = bf16_bytes(krot);
    kv.write_mla(req, layer as u32, pos, &pass_segment, &scale_segment, &rot_segment)
        .map_err(|e| Error::new(format!("forward: layer {layer} kv write at {pos}: {e}")))
}

/// Read one token's packed MLA row back into f32 `(k_pass, k_rot)`, inverting
/// [`write_mla_row`]: the FP8 NoPE segment is dequantized with its 4 block scales, and the
/// RoPE segment is bf16 in both layouts.
fn read_mla_row(
    kv: &KvHost,
    req: u32,
    layer: u16,
    pos: u32,
    shape: &ForwardShape,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let dtype = kv.config().dtype;
    let mut pass = vec![0u8; dtype.k_pass_bytes() as usize];
    let mut scale = vec![0u8; dtype.mla_scale_bytes() as usize];
    let mut rot = vec![0u8; dtype.k_rot_bytes() as usize];
    kv.read_mla(req, layer as u32, pos, &mut pass, &mut scale, &mut rot)
        .map_err(|e| Error::new(format!("forward: layer {layer} kv read at {pos}: {e}")))?;
    let latent = match dtype {
        KvDtype::Bf16 => {
            if pass.len() != shape.kv_lora as usize * 2 {
                return Err(Error::new(format!(
                    "forward: the BF16 arena's k_pass is {} bytes but kv_lora is {}",
                    pass.len(),
                    shape.kv_lora
                )));
            }
            bf16_decode(&pass)
        }
        KvDtype::Fp8E4M3 => {
            if pass.len() != shape.kv_lora as usize {
                return Err(Error::new(format!(
                    "forward: the FP8 arena's k_pass is {} bytes but kv_lora is {}",
                    pass.len(),
                    shape.kv_lora
                )));
            }
            let scales = le_f32(&scale);
            let groups = scale_shape(1, shape.kv_lora);
            if scales.len() != groups.1 as usize {
                return Err(Error::new(format!(
                    "forward: the FP8 arena's NoPE row carries {} scales, expected {}",
                    scales.len(),
                    groups.1
                )));
            }
            let mut out = vec![0.0f32; shape.kv_lora as usize];
            dequant_block_f32_host(&pass, &scales, 1, shape.kv_lora, groups, &mut out)
                .map_err(|e| Error::new(format!("forward: layer {layer} NoPE dequant: {e}")))?;
            out
        }
    };
    let rope = bf16_decode(&rot);
    if rope.len() != shape.qk_rope as usize {
        return Err(Error::new(format!(
            "forward: the arena's k_rot is {} values but qk_rope_head_dim is {}",
            rope.len(),
            shape.qk_rope
        )));
    }
    Ok((latent, rope))
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        out.extend_from_slice(&f32_to_bf16_rne(*v).to_le_bytes());
    }
    out
}

fn bf16_decode(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

/// The request lifecycle check: a forward needs an attached request whose block table
/// reaches `pos`. Probing the KV arena is the cheapest way to say *which* of the two is wrong.
fn require_attached(state: &DecodeState, req: u32, pos: u32) -> Result<()> {
    let dtype = state.kv.config().dtype;
    let mut kp = vec![0u8; dtype.k_pass_bytes() as usize];
    let mut ks = vec![0u8; dtype.mla_scale_bytes() as usize];
    let mut kr = vec![0u8; dtype.k_rot_bytes() as usize];
    state
        .kv
        .read_mla(req, 0, pos, &mut kp, &mut ks, &mut kr)
        .map(|_| ())
        .map_err(|e| {
            Error::new(format!(
                "forward: request {req} is not usable for position {pos} \
                 (attach_request first): {e}"
            ))
        })
}

/// Expand a `[positions, ROPE_DIM]` table to one row per `(position, head)` pair: row `r`
/// belongs to position `r / heads`, exactly the cos/sin broadcast upstream applies over the
/// head axis (`refs/tf_glm_moe_dsa.py:226-234`).
///
/// **One helper for both legs:** the MLA query RoPE
/// ([`apply_mla_query_rope_host`]) and the indexer query RoPE
/// ([`indexer_topk_seq_host`]) call this, so a per-position regression cannot land in one of
/// them alone. `positions = 1` reproduces the old "repeat one row per head" form exactly.
pub fn rope_table_per_head(
    cos: &[f32],
    sin: &[f32],
    positions: u32,
    heads: u32,
) -> (Vec<f32>, Vec<f32>) {
    let rope = ROPE_DIM as usize;
    let rows = positions as usize * heads as usize;
    let mut ec = Vec::with_capacity(rows * rope);
    let mut es = Vec::with_capacity(rows * rope);
    if rows == 0 {
        return (ec, es);
    }
    let heads_usize = heads as usize;
    for r in 0..rows {
        let p = r / heads_usize;
        ec.extend_from_slice(&cos[p * rope..(p + 1) * rope]);
        es.extend_from_slice(&sin[p * rope..(p + 1) * rope]);
    }
    (ec, es)
}

/// The batch MLA query RoPE: every query row's last 64 dims are rotated with its **own**
/// `(position, head)` table row. `cos`/`sin` are the `[rows, ROPE_DIM]` table for the packed
/// rows' positions, in row order.
pub fn apply_mla_query_rope_host(
    q: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    rows: u32,
    heads: u32,
    qk_head: u32,
) -> Result<()> {
    let (cos_heads, sin_heads) = rope_table_per_head(cos, sin, rows, heads);
    apply_rope_interleaved_host(
        q,
        &cos_heads,
        &sin_heads,
        rows * heads,
        qk_head,
        RopeLayout::MlaRopeLast,
    )
    .map_err(|e| Error::new(format!("forward: q rope: {e}")))
}

/// Checked `S * T` for the u32 mask index space: the device causal-mask entry
/// takes `u32` lengths, so a product above `u32::MAX` is refused by name rather than wrapping.
pub fn check_prefill_mask_space(seq_len: u32, key_len: u32) -> Result<u32> {
    if seq_len == 0 || key_len == 0 {
        return Err(Error::new(
            "prefill: the mask index space needs non-zero S and T",
        ));
    }
    let product = seq_len as u64 * key_len as u64;
    if product > u32::MAX as u64 {
        return Err(Error::new(format!(
            "prefill: S*T = {product} exceeds the u32 mask index space (S={seq_len}, T={key_len})"
        )));
    }
    Ok(product as u32)
}

/// One prefill forward over a ragged batch: `S = sum(L_b)` packed rows, one `[vocab]` logits
/// vector **per sequence** (its last token). This is the `S > 1` half of the batch; `S == 1` is
/// routed to the decode step by [`Model::forward_prefill`].
pub fn forward_prefill_host(
    model: &Model,
    state: &mut DecodeState,
    seqs: &[PrefillSeq<'_>],
) -> Result<Vec<Vec<f32>>> {
    let shape = state.shape.clone();
    let plans: Vec<SeqPlan> = seqs
        .iter()
        .map(|s| SeqPlan {
            request: s.request,
            len: s.tokens.len() as u32,
            pos0: s.pos,
        })
        .collect();
    let s: u32 = plans.iter().map(|p| p.len).sum();
    let mut rows = Vec::with_capacity(s as usize);
    for (b, sp) in plans.iter().enumerate() {
        for q in 0..sp.len {
            rows.push(RowRef {
                seq: b as u32,
                pos: sp.pos0 + q,
            });
        }
    }
    // Step 0: the embeddings of the packed rows, sequence-major.
    let hidden = shape.hidden as usize;
    let mut h = vec![0.0f32; s as usize * hidden];
    let mut row = 0usize;
    for sp in seqs {
        for &token in sp.tokens {
            let e = embedding_row(model, token, &shape)?;
            h[row * hidden..(row + 1) * hidden].copy_from_slice(&e);
            row += 1;
        }
    }
    let _ = row;

    // One layer loop for the whole batch: the weights of each layer are read once.
    state.reset_forward();
    for layer in 0..shape.layers as u16 {
        h = forward_layer_batch_host(model, state, &shape, layer, &plans, &rows, &h)?;
    }
    let hn = trunk_norm_rows(model, &h, s, &shape)?;
    // Step 27: only the last row of each sequence reaches `lm_head`.
    let mut out = Vec::with_capacity(seqs.len());
    let mut last = 0u32;
    for sp in &plans {
        last += sp.len;
        let r = (last - 1) as usize;
        out.push(lm_head_logits(
            model,
            &hn[r * hidden..(r + 1) * hidden],
            &shape,
        )?);
    }
    Ok(out)
}

fn map_glue(e: Fp8Error) -> Error {
    Error::new(format!("forward: element-wise glue: {e}"))
}
