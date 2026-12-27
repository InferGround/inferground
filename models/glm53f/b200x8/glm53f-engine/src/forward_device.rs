//! The **eager** full device forward, its per-layer uploader and
//! the device-side block mover.
//!
//! # What this module is
//!
//! The residency plan ([`crate::resident`]) says *what* stays on the device and what
//! streams; the KV tier ([`crate::kv_tier`]) says *when* a block may move. This module
//! is the driver between them:
//!
//! 1. **cold start**: the resident set (non-expert weights) is uploaded once from the
//!    [`ResidencyPlan`] and stays;
//! 2. **per layer**: `upload -> compute -> release`, layer by layer, over the
//!    layer-scoped streamed arena;
//! 3. **the head chain is real** ([`EagerForwardDevice::compute_head`]): the staged
//!    decode step's embedding row (from the resident BF16 table; `cfg.prompt_ids.last()`
//!    when nothing was staged) -> `model.norm` -> `lm_head`, retaining the device logits
//!    buffer the E8 line fingerprints. A multi-token prompt is fed by
//!    [`EagerForwardDevice::stage_prompt_position`] one token per pass at positions
//!    `0..S-1`, the same walk `e2e_generate` uses, so a `steps=1` run fingerprints the
//!    **last prompt position's** logits and not a single-token-at-0 stand-in;
//! 4. **the trunk chain is honest, not a smoke**: [`compute_layer`](EagerForwardDevice::compute_layer)
//!    used to launch real entries on a fresh buffer without chaining the hidden state, so
//!    its output was not the host twin's math. It now refuses by name at the first unwired
//!    step of [`TRUNK_HOST_ORDER`] (the per-step blockers are in [`trunk_chain_status`]),
//!    and [`layer_drift`] is the per-layer observation that localises the first divergence
//!    once the chain is wired. `ComputeMode::HeadOnly` reaches the wired head without
//!    pretending the trunk ran (explicit `reason`);
//! 5. **the rope cos/sin tables are part of the resident device set**, because
//!    `rope::apply_rope_interleaved` takes `&DeviceBuf` (no host
//!    slice may enter a device entry, which is also why no kernel signature changes);
//! 6. **the uploader** stages through a ring of [`COPY_RING_DEPTH`] pinned slots and
//!    queues `h2d_async` on a dedicated copy stream with per-slot fork/done events.
//!    The source must be pinned: an unpinned stage is a named refusal, never a silent
//!    implicit synchronisation;
//! 7. **the ledger** ([`ResidencyLedger`]) accounts every upload and release and the
//!    conservation identity is asserted, producing the named
//!    `glm53f-resident` line.
//! 8. **per-layer observation** ([`EagerForwardDevice::observe_layer`]): after each device
//!    trunk layer the running hidden row is read back and recorded as a
//!    `glm53f-device-layer-amax` line, plus -- when a host reference row was installed with
//!    [`EagerForwardDevice::set_layer_reference`] -- the [`layer_drift`] comparator's
//!    `glm53f-device-layer-drift` line. Both are `judge=none`: they localise the first
//!    diverging layer for the next lease and never gate.
//!
//! # No new kernel, no signature change
//!
//! [`DEVICE_ENTRIES`] is the ten-entry reuse surface: every device weight enters a
//! kernel as a non-owning [`DeviceBuf`] view over the arena
//! ([`crate::resident::WeightArena::view`]), so the existing signatures are reused
//! verbatim. The grouped GEMM is called with `GroupedGemmKind::Plain` only
//! ([`GROUPED_GEMM_PLAIN`]): the fused layout is incompatible with the expert
//! sub-slot order the plan fixes, and the spec rules it out of this package.
//!
//! # Capture is an observation, not a judgement
//!
//! Nothing here is captured. The eager path explicitly refuses to run inside a
//! capture window ([`CaptureGuard`]) and the layer loop holds a
//! [`crate::kv_tier::StepWindow`] whenever a KV tier is handed in, so block moves can
//! only happen at a step boundary.
//!
//! # Sandbox scope
//!
//! The byte movement, the ledger and the mover guards are exercised without a GPU:
//! [`EagerForwardDevice::attach`] adopts caller-built arenas (a pinned allocation is
//! device-visible and writable in the declarations-only build). The numerics are a
//! lease item: the device entry body needs real device memory, real H2D and real
//! weights (review gate G-P5A1-8). A declarations-only build has no device to
//! allocate an arena on, so [`EagerForwardDevice::new`] is a named refusal there,
//! exactly as `EngineDeviceStep::capture` is in E4.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

use glm53f_kernels::grouped_gemm::{self, GroupedGemmKind};
use glm53f_kernels::host::{DeviceBuf, Event, Stream};
use glm53f_kernels::indexer_k::{self, IndexerKRow};
use glm53f_kernels::kv_dev::{KvDevice, KvGeometry, KvTables};
use glm53f_kernels::rope::{RopeLayout, ROPE_CHUNK, ROPE_DIM};
use glm53f_kernels::{
    act_quant, dequant, elementwise, indexer, lm_head, moe, norm, rope, sparse, CaptureGuard,
    Fp8ScaleFmt,
};

use crate::device_mem::DeviceMemItem;
use crate::device_step::step_param_bytes;
use crate::dp_attn::{
    check_stamp, is_ownership_refusal, DpAttnResult, OwnedAttention, OwnedDeviceKv, ReqOwnership,
    StampedTopkChain, TopkStamp,
};
use crate::ep8::{EP8_HIDDEN, EP8_LAYERS, EP8_MOE_INTER};
use crate::expert_cache::{disabled_stats, ExpertCacheStats, ExpertWindowCache};
use crate::ep8_moe::{
    shard_peer, ExpertTensorSource, MoeShardDevice, MoeShardPlan, MoeShardReport,
    ExpertExecutor,
};
use crate::ROUTED_TOP_K;
use crate::forward::{INDEXER_HEAD_DIM, INDEXER_HEADS, QKV_A_LAYERNORM_EPS};
use crate::graph::{DecodeParams, LayerStep};
use crate::kv::{KvConfig, KvDtype};
use crate::kv_tier::{BlockMover, KvTier};
use crate::rank_arena::{ArenaDevice, AttentionScopeWitness, PlacementWitness, RankArena};
use crate::resident::{
    LayerPlan, ResidencyLedger, ResidencyPlan, TensorSlot, WeightArena, GLOBAL_LAYER, SLOT_ALIGN,
};
use crate::weights::{Dtype, LoadPlan};
use crate::w8a8;
use crate::{Error, Result};

// ---------------------------------------------------------------------------
// The reuse surface
// ---------------------------------------------------------------------------

/// The ten device entries of the reuse surface. The eager layer body may
/// **only** reach kernels through these entries; a new device entry would be a
/// package-scope violation.
pub const DEVICE_ENTRIES: [&str; 10] = [
    "norm::rms_norm_device",
    "lm_head::lm_head_gemv_device",
    "moe::router",
    "indexer::indexer_prepare_device",
    "indexer::indexer_scores_device",
    "indexer::topk_indices_params_with_order",
    "sparse::sparse_mla_attention",
    "act_quant::act_quant_dynamic",
    "rope::apply_rope_interleaved",
    "elementwise::concat_k_nope_rot_device",
];

/// The grouped GEMM entry and the only kind this package may use (`Plain` x2, never
/// `GateUpFused`).
pub const GROUPED_GEMM_PLAIN: &str = "grouped_gemm::grouped_gemm (GroupedGemmKind::Plain)";

/// The kind the expert arena is laid out for. Kept as a constant so the "Plain only"
/// design decision is a checked fact, not a comment.
pub const GROUPED_GEMM_KIND: GroupedGemmKind = GroupedGemmKind::Plain;

/// The auxiliary device entries the step 2c body reaches through the reuse surface
/// **besides** the ten [`DEVICE_ENTRIES`] the table pins down (the grouped
/// GEMM is the re-exported `grouped_gemm_device`, the narrowing/quantizer family, the
/// paged KV writes/reads, the indexer K row encoder/reader and the k_nope/k_rot concat).
/// Keeping them in one checked list means "which kernels the eager body calls" is a fact
/// a test can read, not a claim in prose.
pub const AUX_DEVICE_ENTRIES: [&str; 14] = [
    "grouped_gemm::grouped_gemm (GroupedGemmKind::Plain)",
    "elementwise::narrow_f32_bf16_device",
    "act_quant::act_quant_dynamic",
    "kv_dev::KvDevice::write_mla_params",
    "kv_dev::KvDevice::attach_request",
    "indexer_k::encode_row_device",
    "kv_dev::KvDevice::read_indexer_k",
    "indexer::causal_mask_device",
    "elementwise::concat_k_nope_rot_device",
    "kv_dev::KvDevice::read_mla",
    "moe::swiglu_mul",
    "elementwise::accumulate_scaled_device",
    "elementwise::narrow_f64_f32_device",
    "elementwise::add_in_place_device",
];

/// The staging ring depth (llama.cpp's pinned ring starts
/// at four slots).
pub const COPY_RING_DEPTH: usize = 4;

/// The per-entry buffer contract of the whole device chain, audited entry by entry.
///
/// Each row is `(entry, buffer argument, what the entry's own check requires, verdict)`.
/// The verdicts are:
///
///   * `ok` - the arena view already satisfies the entry;
///   * `widened` - the arena holds BF16/FP8 but the entry requires f32, so the engine
///     widens on the host from the arena's own bytes (the established route);
///   * `narrowed` - the arena/scratch holds f32 but the entry (or the packed segment it
///     writes) requires BF16, so the engine narrows on the device
///     ([`elementwise::narrow_f32_bf16_device`]);
///   * `gap` - an entry with no size check that a caller could under-size (recorded so
///     the next revision does not have to rediscover it).
///
/// The rows are checked by [`check_entry_contracts`] (verdict vocabulary, non-empty
/// fields, unique name) and by `p5a1_entry_contract_table_is_checked`, which also
/// asserts every named entry appears in this module's source. The 2026-09-27 lease
/// found the `input_layernorm` row the expensive way; the norm rows and the `k_rot` row
/// are the widen/narrow fixes of this revision.
pub const ENTRY_CONTRACTS: [(&str, &str, &str, &str); 32] = [
    (
        "norm::rms_norm_device",
        "input_layernorm.weight",
        "f32[hidden] (weight.bytes() == width*4)",
        "widened: BF16[x2] -> f32[x4]",
    ),
    (
        "norm::rms_norm_device",
        "self_attn.q_a_layernorm.weight",
        "f32[q_lora]",
        "widened: BF16[q_lora*2] -> f32[q_lora*4]",
    ),
    (
        "norm::rms_norm_device",
        "self_attn.kv_a_layernorm.weight",
        "f32[kv_lora]",
        "widened: BF16[kv_lora*2] -> f32[kv_lora*4]",
    ),
    (
        "norm::rms_norm_device",
        "post_attention_layernorm.weight",
        "f32[hidden]",
        "widened: BF16[hidden*2] -> f32[hidden*4]",
    ),
    (
        "norm::rms_norm_device",
        "model.norm.weight",
        "f32[hidden]",
        "widened: BF16[hidden*2] -> f32[hidden*4]",
    ),
    (
        "grouped_gemm::grouped_gemm (Plain)",
        "self_attn.q_a_proj / kv_a_proj_with_mqa / o_proj weight + scale_inv",
        "fp8[out_dim, in_dim] (1 B/elem) + f32 scale grid, in_dim % 128 == 0",
        "ok",
    ),
    (
        "grouped_gemm::grouped_gemm (Plain)",
        "self_attn.q_b_proj weight + scale_inv",
        "fp8[heads*qk_head, q_lora] + f32 scale grid",
        "ok",
    ),
    (
        "grouped_gemm::grouped_gemm (Plain)",
        "self_attn.kv_b_proj weight + scale_inv",
        "fp8[heads*(qk_nope+v_head), kv_lora] + f32 scale grid",
        "ok",
    ),
    (
        "grouped_gemm::grouped_gemm (Plain)",
        "mlp.{gate,up,down}_proj / shared_experts / experts.N weights + scales",
        "fp8[out_dim, in_dim] + f32 scale grid (dense/shared/streamed alike)",
        "ok",
    ),
    (
        "moe::router",
        "mlp.gate.weight",
        "f32[num_experts, hidden]",
        "widened: BF16 -> f32 (resident_bf16_f32)",
    ),
    (
        "moe::router",
        "mlp.gate.e_score_correction_bias",
        "f32[num_experts]",
        "ok (arena view is F32RouterBias)",
    ),
    (
        "kv_dev::KvDevice::write_mla_params",
        "k_pass",
        "pass_bytes (kv_lora u8 fp8 / bf16)",
        "ok: narrowed/quantized from f32 kpass first",
    ),
    (
        "kv_dev::KvDevice::write_mla_params",
        "k_rot",
        "rot_bytes == qk_rope*2 (BF16 in both dtypes)",
        "narrowed: f32[qk_rope*4] -> BF16[qk_rope*2] (was raw f32 bytes)",
    ),
    (
        "lm_head::lm_head_gemv_device",
        "lm_head.weight",
        "bf16[out_dim, in_dim] (x2 bytes)",
        "ok (LmHead role; entry wants BF16, not f32)",
    ),
    (
        "lm_head::lm_head_gemv_device",
        "model.embed_tokens.weight",
        "bf16[vocab, hidden]; one row widened on the host",
        "ok: head width from TrunkDims::hidden, not ShapeIndex::hidden_width",
    ),
    (
        "indexer::indexer_prepare_device",
        "indexer wk / wq_b / k_norm.{weight,bias}",
        "f32 (entry has no dtype conversion)",
        "widened: FP8 dequant + BF16 -> f32 (resident_fp8_f32 / resident_bf16_f32)",
    ),
    (
        "indexer::indexer_scores_only_device",
        "indexer weights_proj + k_scratch",
        "f32[32, hidden]; k_scratch f32[key_len, 128]",
        "widened: BF16 -> f32; cached K rows decoded on the host",
    ),
    (
        "indexer::topk_indices_params_with_order",
        "scores / mask / params / out_indices",
        "f32[S,T] / u8[S,T] / u32[4] / u32[S,k]",
        "ok",
    ),
    (
        "indexer::causal_mask_device",
        "mask",
        "u8[seq_len, key_len]",
        "ok",
    ),
    (
        "indexer::indexer_prepare_device",
        "hidden / q_resid (entry checks only q_scratch / k_scratch)",
        "f32; the other four pointers are dereferenced without a size check",
        "gap: the caller sizes them from TrunkDims / INDEXER_*",
    ),
    (
        "indexer::indexer_scores_only_device",
        "hidden / weights_proj / q_scratch / k_scratch (only scores is checked)",
        "f32; the four input pointers have no size check",
        "gap: the caller sizes them (weights_proj widened f32, K rows f32 staging)",
    ),
    (
        "rope::apply_rope_interleaved",
        "cos / sin",
        "f32[rows, 64] resident tables",
        "ok (f32 resident; broadcast tables allocated f32)",
    ),
    (
        "sparse::sparse_mla_attention",
        "q / k / v / allowed / valid",
        "f32 / f32 / f32 / u32[min(topk,T)] / u32[1]",
        "ok",
    ),
    (
        "moe::swiglu_mul",
        "gate / up / act",
        "f32[rows*intermediate]",
        "ok",
    ),
    (
        "elementwise::add_in_place_device",
        "dst / src (attention residual, MLP residual)",
        "f32[n]",
        "ok",
    ),
    (
        "elementwise::narrow_f32_bf16_device",
        "k_pass / k_rot source",
        "x f32[n], out bf16[n*2]",
        "ok: the narrowing half of the two fixes above",
    ),
    (
        "elementwise::narrow_f64_f32_device",
        "MoE accumulator -> routed",
        "acc f64[n*8], out f32[n*4]",
        "ok",
    ),
    (
        "elementwise::accumulate_scaled_device",
        "acc / expert y",
        "acc f64[n*8], src f32[n*4], finite f64 weight",
        "ok",
    ),
    (
        "elementwise::concat_k_nope_rot_device",
        "expanded / rot / keys / values",
        "f32[heads*(qk_nope+v_head)], f32[qk_rope], f32[heads*qk_head], f32[heads*v_head]",
        "ok",
    ),
    (
        "indexer_k::encode_row_device",
        "idx_k / row / bf16 scratch",
        "k f32[128]; row 132 B (fp8) or 260 B (bf16); scratch 256 B",
        "ok",
    ),
    (
        "act_quant::act_quant_dynamic",
        "kv fp8 pass / indexer row",
        "x bf16, out u8[cols], scale f32[rows*groups], cols % 128 == 0",
        "ok",
    ),
    (
        "kv_dev::KvDevice::read_mla",
        "k_pass / k_scale / k_rot destination",
        "pass_bytes / scale_bytes / rot_bytes byte segments",
        "ok: the cached row is widened on the host (bf16 -> f32) before use",
    ),
];

/// The self-check of [`ENTRY_CONTRACTS`]: a checked fact, not prose.
pub fn check_entry_contracts() -> Result<()> {
    let known = ["ok", "widened", "narrowed", "gap"];
    let mut seen: Vec<(&str, &str)> = Vec::new();
    for (entry, buffer, expected, verdict) in ENTRY_CONTRACTS {
        if entry.is_empty() || buffer.is_empty() || expected.is_empty() {
            return Err(Error::new(
                "forward-device: an entry-contract row has an empty field",
            ));
        }
        let first = verdict
            .split(|c: char| c == ':' || c.is_whitespace())
            .next()
            .unwrap_or(verdict);
        if !known.contains(&first) {
            return Err(Error::new(format!(
                "forward-device: entry contract {entry}/{buffer} has verdict {verdict:?}; the \
                 vocabulary is {known:?}"
            )));
        }
        if seen.contains(&(entry, buffer)) {
            return Err(Error::new(format!(
                "forward-device: entry contract {entry}/{buffer} is declared twice"
            )));
        }
        seen.push((entry, buffer));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The DSA index carry table (full layers publish, shared layers reuse)
// ---------------------------------------------------------------------------

/// What the trunk body must do with the DSA index set when the forward reaches a layer.
///
/// This is the device twin of the host twin's `graph::LayerStep`: a layer in
/// `KvConfig::full_layers` (the checkpoint's `indexer_types`) owns an indexer and
/// **publishes** its set; every other layer **reuses** the set the most recent preceding
/// full layer published in this same forward. There is no third option -- recomputing or
/// zero-filling a shared layer's set is the silent fallback the host twin refuses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IndexCarryRole {
    /// The layer is in `full_layers`: it computes and publishes its own index set.
    Publish,
    /// The layer is not in `full_layers`: it reuses the set of `from` (the nearest
    /// preceding full layer) from this same forward.
    Reuse { from: u16 },
}

/// The indexer-K cache address of one layer whose indexer the checkpoint's `full_layers`
/// list does not carry (the MTP head's layer 78).
///
/// The trunk addresses its indexer cache by a layer's **position** inside `full_layers`
/// ([`EagerForwardDevice::full_layer_index`]), and `trunk_index_carry_role` therefore judges
/// layer 78 as `Reuse { from: 77 }`. The head is not a trunk layer: it owns its own DSA
/// indexer in the checkpoint's tensor surface, so the MTP path pins it to `Publish` at the
/// first free cache position after the trunk's full-layer positions (`full_layers.len()`).
/// The pin is installed only by [`EagerForwardDevice::compute_layer_with_indexer_cache`] and
/// cleared on exit, so the trunk body's own predicate is never replaced.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IndexerCachePin {
    /// The layer whose indexer runs under this pin.
    pub layer: u16,
    /// The indexer-K cache slot: `full_layers.len()`, appended after the trunk positions.
    pub slot: u32,
}

/// Whether the installed arena's geometry can physically address `slot` for `layer`.
///
/// The head's derived slot must be a real row: an arena whose indexer geometry stops at the
/// trunk's `full_layers.len()` positions cannot write the head's row, and silently wrapping
/// it into the next block would corrupt the trunk's cached rows. This is the host-side
/// precondition [`EagerForwardDevice::compute_layer_with_indexer_cache`] checks before any
/// kernel, extracted so the refusal is constructively testable without a CUDA device. It
/// names the missing reservation and never clamps.
pub fn check_indexer_cache_slot_addressable(slots: u32, slot: u32, layer: u16) -> Result<()> {
    if slots <= slot {
        return Err(Error::new(format!(
            "forward-device: the installed KV arena addresses {slots} full-layer indexer \
             slot(s), so layer {layer}'s indexer-K row cannot be written at slot {slot}; the \
             lease must install the arena with the head's dedicated slot reserved"
        )));
    }
    Ok(())
}

/// The carry role of `layer` under `full_layers` (the checkpoint's `indexer_types`), with
/// the MTP head's layer forced to [`IndexCarryRole::Publish`].
///
/// Membership in `full_layers` is the predicate for **trunk** layers only. Layer
/// `mtp_layer` (78) owns its own DSA indexer in the checkpoint's tensor surface even
/// though the official `indexer_types` omits it (the registry measures 22 indexer
/// tensors: 21 trunk full layers plus layer 78), so judging it by membership would return
/// `Reuse { from: 77 }` -- a silent reuse of the trunk's top-k with no error and a broken
/// draft. The MTP layer is therefore unconditional `Publish`, and a `full_layers` that
/// wrongly contains it is a named refusal rather than a silent publish. A layer that is
/// not full and has no preceding full layer still cannot reuse anything, which is a named
/// refusal here (the host twin refuses the whole plan in `SparsePlan::from_full_layers`).
pub fn index_carry_role(
    full_layers: &[u16],
    mtp_layer: u16,
    layer: u16,
) -> Result<IndexCarryRole> {
    if layer == mtp_layer {
        if full_layers.contains(&layer) {
            return Err(Error::new(format!(
                "mtp78: layer {layer} appears in full_layers (indexer ownership conflict); \
                 the trunk owns layers 0..num_hidden_layers-1 only"
            )));
        }
        return Ok(IndexCarryRole::Publish);
    }
    trunk_index_carry_role(full_layers, layer)
}

/// The **trunk body's** carry predicate: full-layer membership is the only input.
///
/// This is the predicate the eager trunk body (`EagerForwardDevice::compute_layer`)
/// judges **every** layer it runs by, including the head layer 78 that the transfer plan
/// stages when `cfg.mtp_head` is set (`ForwardTransferPlan::derive`). The trunk must not
/// use [`index_carry_role`] here: layer 78 is deliberately absent from the official
/// `indexer_types`, so the head's forced-`Publish` arm would ask the trunk's publish branch
/// for a full-layer index that does not exist and the eager forward would refuse at
/// position 0 (the 2026-09-29 eight-card lease,
/// `reports/glm53f-p5b/20260929-181219`). The head's forced `Publish` is the **MTP head
/// path's** predicate (`crate::mtp78_device`); it is reachable only there.
///
/// A layer that is not full and has no preceding full layer cannot reuse anything, which
/// is a named refusal here (the host twin refuses the whole plan in
/// `SparsePlan::from_full_layers`).
pub fn trunk_index_carry_role(full_layers: &[u16], layer: u16) -> Result<IndexCarryRole> {
    if full_layers.contains(&layer) {
        return Ok(IndexCarryRole::Publish);
    }
    full_layers
        .iter()
        .copied()
        .filter(|l| *l < layer)
        .max()
        .map(|from| IndexCarryRole::Reuse { from })
        .ok_or_else(|| {
            Error::new(format!(
                "forward-device: trunk layer {layer} is shared but the full-layer set has no \
                 full layer before it to reuse"
            ))
        })
}

/// The **retired-for-the-head** predicate: the same trunk predicate under the name the
/// MTP-head carry gate reads it by.
///
/// It is the trunk's own predicate (production uses [`trunk_index_carry_role`]); the
/// gate computes what judging the MTP head by membership alone would return
/// (`Reuse { from: 74 }` for the sandbox full set) and refuses it by name via
/// [`check_mtp78_carry_role`]. It is correct for every trunk layer and wrong for the
/// head, which is exactly why the head forces `Publish`.
pub fn index_carry_role_old(full_layers: &[u16], layer: u16) -> Result<IndexCarryRole> {
    trunk_index_carry_role(full_layers, layer)
}

/// Refuse a role that judged the MTP head's layer as a shared/reused layer.
///
/// This is the constructive check the retired predicate fails: it names the layer, the
/// `Reuse` source it was judged as, and why full-layer membership is not a valid predicate
/// for the head. A [`IndexCarryRole::Publish`] for the head passes.
pub fn check_mtp78_carry_role(role: IndexCarryRole, mtp_layer: u16, layer: u16) -> Result<()> {
    if layer != mtp_layer {
        return Ok(());
    }
    match role {
        IndexCarryRole::Publish => Ok(()),
        IndexCarryRole::Reuse { from } => Err(Error::new(format!(
            "mtp78: layer {layer} is the MTP head and must publish its own top-k; membership \
             in full_layers is not a valid predicate for it (judged Reuse{{from:{from}}})"
        ))),
    }
}


/// One row of the checked index-carry table: the trunk layer and what the body must do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IndexCarryRow {
    pub layer: u16,
    pub role: IndexCarryRole,
}

/// The per-layer carry table for the `layers` **trunk** layers whose indexer owners are
/// `full_layers`: every full layer publishes and every shared layer reuses the nearest
/// preceding full layer, by the trunk predicate [`trunk_index_carry_role`].
///
/// `mtp_layer` is the head's layer index (`crate::mtp::MTP_LAYER`). The trunk table is
/// over trunk layers only, so a request whose range would reach the head layer is a
/// named refusal: the head layer 78 is not a trunk layer, has no full-layer index, and
/// judging it here is exactly the leak that made the eager trunk refuse at position 0
/// (2026-09-29 lease). The forced `Publish` for the head is the MTP path's predicate
/// ([`index_carry_role`]), never this table's.
pub fn index_carry_table(
    full_layers: &[u16],
    mtp_layer: u16,
    layers: u16,
) -> Result<Vec<IndexCarryRow>> {
    check_trunk_carry_range(mtp_layer, layers)?;
    let mut rows = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        rows.push(IndexCarryRow {
            layer,
            role: trunk_index_carry_role(full_layers, layer)?,
        });
    }
    Ok(rows)
}

/// Refuse a trunk carry table whose range would include the head layer.
///
/// The trunk owns layers `0..mtp_layer`; asking for `layers > mtp_layer` rows would put
/// the head layer in the trunk table, which is the shape the regression took.
fn check_trunk_carry_range(mtp_layer: u16, layers: u16) -> Result<()> {
    if layers > mtp_layer {
        return Err(Error::new(format!(
            "forward-device: the trunk carry table covers {layers} layers but the MTP head is \
             layer {mtp_layer}; the trunk table must not include the head layer"
        )));
    }
    Ok(())
}

/// The checked self-test of a carry table: one ascending row per trunk layer, each row's
/// role exactly what [`trunk_index_carry_role`] derives from `full_layers`.
///
/// The negative is structural: a table that covers the head layer, that marks a `full`
/// layer as reusing (the layer would never publish) or a `shared` layer as publishing (it
/// would silently recompute) goes red by name, as does a shared layer whose `from` is not
/// the nearest preceding full layer.
pub fn check_index_carry_table(
    rows: &[IndexCarryRow],
    full_layers: &[u16],
    mtp_layer: u16,
    layers: u16,
) -> Result<()> {
    check_trunk_carry_range(mtp_layer, layers)?;
    if rows.len() != layers as usize {
        return Err(Error::new(format!(
            "forward-device: the index-carry table has {} rows but the trunk runs {layers} \
             layers",
            rows.len()
        )));
    }
    for (i, row) in rows.iter().enumerate() {
        if row.layer as usize != i {
            return Err(Error::new(format!(
                "forward-device: the index-carry table row {i} names layer {}; the table must \
                 be one ascending row per trunk layer",
                row.layer
            )));
        }
        let want = trunk_index_carry_role(full_layers, row.layer)?;
        if row.role != want {
            let kind = if full_layers.contains(&row.layer) {
                "full"
            } else {
                "shared"
            };
            return Err(Error::new(format!(
                "forward-device: trunk layer {} is {kind} but the table says {:?} instead of \
                 {want:?}; a full layer must publish and a shared layer must reuse",
                row.layer, row.role
            )));
        }
    }
    Ok(())
}

/// The fixed top-k width of one decode row: `min(index_topk, key_len)` (D6).
///
/// A forward pass is one decode position, so every layer of the pass shares this width;
/// the first positions (`key_len` 1..=3) select all visible keys, and a shared layer's
/// reused carry has exactly this many real entries.
pub fn carry_width(index_topk: u32, key_len: u32) -> Result<u32> {
    if index_topk == 0 || key_len == 0 {
        return Err(Error::new(format!(
            "forward-device: the top-k width needs a positive index_topk and key_len (got \
             index_topk={index_topk}, key_len={key_len})"
        )));
    }
    Ok(index_topk.min(key_len))
}

// ---------------------------------------------------------------------------
// The trunk chain order and its honest coverage (the device chain
// must mirror the host twin's order so the drift comparator is meaningful)
// ---------------------------------------------------------------------------

/// The host twin's per-trunk-layer op order (`forward.rs::forward_layer_batch_host`:
/// `input_layernorm` -> attention -> DSA -> sparse MLA -> `o_proj`/residual ->
/// `post_attention_layernorm` -> MLP -> residual). One entry per named step, in order.
///
/// The device chain must execute these in exactly this order for the per-layer drift
/// observation to localise the first diverging step; the constant is the single place the
/// order is written down, so a device body and its test cannot drift apart silently.
pub const TRUNK_HOST_ORDER: [&str; 20] = [
    "input_layernorm",
    "q_a_proj",
    "q_a_layernorm",
    "kv_a_proj_with_mqa",
    "kv_a_layernorm",
    "mla_kv_rope",
    "kv_write",
    "q_b_proj",
    "mla_q_rope",
    "dsa_indexer_prepare",
    "dsa_indexer_rope",
    "dsa_indexer_k_encode_write",
    "dsa_indexer_scores",
    "dsa_causal_mask_topk",
    "expand_kv",
    "sparse_mla_attention",
    "o_proj_residual",
    "post_attention_layernorm",
    "mlp_routed_or_dense",
    "mlp_residual",
];

/// Whether one trunk step of [`TRUNK_HOST_ORDER`] is wired end to end on the device in
/// this revision. `Unwired` always carries the concrete blocker, never a bare "TODO".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainStatus {
    Wired,
    Unwired { blocker: &'static str },
}

impl ChainStatus {
    pub fn is_wired(&self) -> bool {
        matches!(self, ChainStatus::Wired)
    }

    pub fn blocker(&self) -> Option<&'static str> {
        match self {
            ChainStatus::Wired => None,
            ChainStatus::Unwired { blocker } => Some(blocker),
        }
    }
}

/// The call each trunk step of [`TRUNK_HOST_ORDER`] makes, in the same order.
///
/// This is the step 2c wiring table: for a **wired** step the row is the exact call the
/// eager body makes in that step's region (the FP8 projections go through
/// `fp8_linear_device`, the checked wrapper around `grouped_gemm::grouped_gemm_device`
/// with `GroupedGemmKind::Plain`; the MLP step's row is `mlp_device`, the checked wrapper
/// around `moe::router_device` + the streamed experts' `Plain` grouped GEMMs +
/// `moe::swiglu_mul`). A sandbox test reads the body region and asserts the
/// wired rows really appear between the step's marker and the next one, so this table and
/// the body cannot drift apart.
pub const TRUNK_STEP_OPS: [&str; 20] = [
    "rms_norm_device",          // input_layernorm
    "fp8_linear_device",        // q_a_proj (wraps grouped_gemm_device, Plain)
    "rms_norm_device",          // q_a_layernorm
    "fp8_linear_device",        // kv_a_proj_with_mqa
    "rms_norm_device",          // kv_a_layernorm
    "apply_rope_interleaved",   // mla_kv_rope
    "write_mla_params",         // kv_write
    "fp8_linear_device",        // q_b_proj
    "apply_rope_interleaved",   // mla_q_rope
    "indexer_prepare_device",   // dsa_indexer_prepare
    "apply_rope_interleaved",   // dsa_indexer_rope
    "encode_row_device",        // dsa_indexer_k_encode_write
    "indexer_scores_only_device", // dsa_indexer_scores
    "topk_indices_params_with_order",      // dsa_causal_mask_topk
    "concat_k_nope_rot_device", // expand_kv
    "sparse_mla_attention",     // sparse_mla_attention
    "fp8_linear_device",        // o_proj_residual
    "rms_norm_device",          // post_attention_layernorm
    "mlp_device",               // mlp_routed_or_dense (router_device + Plain GEMMs + swiglu_mul)
    "add_in_place_device",      // mlp_residual
];
/// The number of leading [`TRUNK_HOST_ORDER`] steps the eager device body really runs
/// end to end. The status table derives "wired" from this number, so the
/// wired set is a contiguous prefix of the host order and can never claim a step whose
/// predecessors refuse.
///
/// Step 2c wired the attention-projection half (`input_layernorm` -> the four FP8
/// projections -> the two RMSNorms -> the MLA key/query RoPE -> the packed KV write), the
/// whole DSA indexer chain (`dsa_indexer_prepare` -> the indexer RoPE -> the indexer K
/// encode/write -> the indexer scores -> the causal mask + top-k), the cached-latent
/// expansion, sparse MLA, the `o_proj` residual and `post_attention_layernorm`, and the
/// MLP half (`swiglu_mul` over the resident dense/shared weights and the streamed routed
/// experts, with the `main` residual). Full layers compute the index set; shared layers
/// reuse the preceding full layer's set **within the same forward** (the device twin of
/// `graph.rs::TopkChain`). All twenty steps are wired, so `chain_incomplete` is no longer
/// reachable from the trunk body.
pub const TRUNK_WIRED_STEPS: usize = 20;

/// The concrete blocker of one unwired trunk step. Never a bare "TODO": the text names the
/// missing device capability the step needs.
fn trunk_step_blocker(step: &str) -> &'static str {
    match step {
        "mlp_routed_or_dense" => {
            "the router top-k indices/weights are not read back to select the streamed expert \
             sub-slots"
        }
        "mlp_residual" => "downstream of mlp_routed_or_dense: the MLP output y is not produced",
        _ => "not wired in this revision (first cut of the trunk chain)",
    }
}

/// The honest coverage of the trunk chain: every step of [`TRUNK_HOST_ORDER`] with its
/// status. This is the table the refusal of [`chain_incomplete`] is derived from, so
/// "which layers are real" is a checked fact rather than a claim in a report.
///
/// **Revision status**: the head chain (embedding -> `model.norm` ->
/// `lm_head`) is wired ([`EagerForwardDevice::compute_head`]) and the trunk body runs
/// **all twenty** [`TRUNK_HOST_ORDER`] steps per layer: `norm` -> four FP8 grouped GEMMs
/// -> two RMSNorms -> MLA RoPE on the resident tables -> the packed `KvDevice` MLA write
/// -> the DSA indexer prepare/RoPE/K-write/scores/mask+top-k chain -> the cached-latent
/// `expand_kv` -> sparse MLA -> `o_proj` residual -> `post_attention_layernorm` -> the
/// routed/dense MLP -> `mlp_residual`. Every entry is one of the ten reuse-surface device
/// entries (plus the auxiliary list above); the numerics are still a lease item
/// (G-P5A1-8/11), which is why [`layer_drift`] observes each layer.
pub fn trunk_chain_status() -> Vec<(&'static str, ChainStatus)> {
    TRUNK_HOST_ORDER
        .iter()
        .enumerate()
        .map(|(i, step)| {
            let status = if i < TRUNK_WIRED_STEPS {
                ChainStatus::Wired
            } else {
                ChainStatus::Unwired {
                    blocker: trunk_step_blocker(step),
                }
            };
            (*step, status)
        })
        .collect()
}

/// The first unwired trunk step, if any: the step [`chain_incomplete`] names.
pub fn first_unwired_trunk_step() -> Option<(&'static str, &'static str)> {
    trunk_chain_status()
        .into_iter()
        .find_map(|(step, status)| status.blocker().map(|blocker| (step, blocker)))
}

/// True when every trunk step is wired end to end.
pub fn trunk_chain_is_wired() -> bool {
    trunk_chain_status().iter().all(|(_, s)| s.is_wired())
}


// ---------------------------------------------------------------------------
// Named failures (including the capture-window guards)
// ---------------------------------------------------------------------------

fn requires_cuda(what: &str) -> Error {
    Error::new(format!(
        "forward-device: {what} requires a CUDA build (this is the declarations-only build); \
         attach pinned arenas instead to exercise the transfer and ledger structure"
    ))
}

fn ring_depth_error(depth: usize) -> Error {
    Error::new(format!(
        "forward-device: the copy ring is {COPY_RING_DEPTH} pinned slots; {depth} was requested \
         (the depth is structural, not a tuning knob)"
    ))
}

fn stage_not_pinned(bytes: usize) -> Error {
    Error::new(format!(
        "forward-device: staging source is not pinned (DeviceBuf::is_pinned() == false, {bytes} B): \
         an unpinned source with an async copy lets CUDA synchronise implicitly and breaks the \
         fork/done event semantics"
    ))
}

fn stage_too_small(have: usize, want: usize) -> Error {
    Error::new(format!(
        "forward-device: upload failed: the staging slot is {have} B, the transfer is {want} B"
    ))
}

fn layer_needs(layer: u16, need: u64, have: u64) -> Error {
    Error::new(format!(
        "forward-device: layer {layer} needs {need} B, arena has {have} B"
    ))
}

fn missing_layer(layer: u16) -> Error {
    Error::new(format!(
        "forward-device: layer {layer} is missing from the residency plan (a skipped layer must be \
         named, never silently dropped)"
    ))
}

/// The `kv_write` step's named precondition: the packed MLA row is written through the
/// existing paged arena, and no arena has been installed.
fn kv_arena_missing(layer: u16) -> Error {
    Error::new(format!(
        "forward-device: trunk layer {layer}: the kv_write step needs the paged KV arena \
         (KvDevice), and none is installed; call install_kv_arena before running the device \
         body. The MLA row never goes to a private buffer"
    ))
}

/// The honest refusal of an unwired trunk step. The eager device body may **not** run a
/// structural stand-in: a layer whose chain is not complete refuses by name at the first
/// unwired step, so the lease run can never mistake a kernel smoke for a forward
/// (G-P5A1-8: a wrong number is a defect, and a silent pass-through is worse).
pub fn chain_incomplete(layer: u16, step: &str, blocker: &str) -> Error {
    Error::new(format!(
        "forward-device: trunk chain incomplete at layer {layer}: step {step} is not wired on the \
         device ({blocker}); refusing rather than running a structural stand-in"
    ))
}

// ---------------------------------------------------------------------------
// Per-layer drift observation (G-P5A1-8; observation only, no threshold)
// ---------------------------------------------------------------------------

/// One layer's device-vs-host drift observation.
///
/// The definition is the existing comparator's (`ig_cli_glm53f.rs`: `rel = max_abs / amax`
/// with `amax = max|host|`), reused here so a per-layer line and the whole-logits gate
/// cannot disagree about what `rel` means. There is deliberately **no threshold** in this
/// struct: the layer line is an observation that localises the first diverging layer; only
/// G-P5A1-8 judges (`rel <= 5e-3` + top-1 equality) on the final logits.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerDrift {
    pub layer: u16,
    pub max_abs: f32,
    /// `max|host|` (the reference's own magnitude).
    pub amax: f32,
    /// `max_abs / amax` (`0` when the reference is all zero).
    pub rel: f32,
    /// `max(max_abs_i / max(|host_i|, 1e-6))`: reported next to the gate, never gating.
    pub max_rel: f32,
    /// RMS relative error over `|host| >= 1e-3`: reported, never gating.
    pub rms_rel: f32,
}

impl LayerDrift {
    /// The per-layer observation line. `judge=none` is explicit: this line never gates.
    pub fn line(&self) -> String {
        format!(
            "glm53f-device-layer-drift detail=layer={} rel={:.6e} amax={:.6e} max_abs={:.6e} \
             max_rel={:.6e} rms_rel={:.6e} judge=none",
            self.layer, self.rel, self.amax, self.max_abs, self.max_rel, self.rms_rel
        )
    }
}

/// Compare a device layer output against the host twin for the same layer with the exact
/// comparator the whole-logits drift gate uses.
///
/// This is the piece that makes the first lease run actionable: a `layer=<l>` line with a
/// large `rel` localises the defect to the first layer whose output diverges, instead of
/// leaving only a final `top1 != 64`.
pub fn layer_drift(layer: u16, device: &[f32], host: &[f32]) -> Result<LayerDrift> {
    if device.len() != host.len() {
        return Err(Error::new(format!(
            "forward-device: layer {layer} drift needs two equal-width rows, got {} (device) and \
             {} (host)",
            device.len(),
            host.len()
        )));
    }
    if device.is_empty() {
        return Err(Error::new(format!(
            "forward-device: layer {layer} drift got an empty row"
        )));
    }
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut amax = 0.0f32;
    let mut sq = 0.0f64;
    let mut counted = 0usize;
    for (a, b) in device.iter().zip(host) {
        let abs = (a - b).abs();
        max_abs = max_abs.max(abs);
        amax = amax.max(b.abs());
        max_rel = max_rel.max(abs / b.abs().max(1e-6));
        if b.abs() >= 1e-3 {
            let r = (abs / b.abs()) as f64;
            sq += r * r;
            counted += 1;
        }
    }
    if !(max_abs.is_finite() && max_rel.is_finite() && amax.is_finite()) {
        return Err(Error::new(format!(
            "forward-device: layer {layer} drift comparison is non-finite"
        )));
    }
    let rel = if amax > 0.0 { max_abs / amax } else { 0.0 };
    let rms_rel = if counted == 0 {
        0.0
    } else {
        (sq / counted as f64).sqrt() as f32
    };
    Ok(LayerDrift {
        layer,
        max_abs,
        amax,
        rel,
        max_rel,
        rms_rel,
    })
}

/// The device-only per-layer magnitude observation, used when the host twin cannot be run
/// in the same process (the CLI has no `DecodeState`): it says so explicitly rather than
/// printing a `rel` it cannot compute.
pub fn layer_amax_line(layer: u16, device_amax: f32, host_amax: Option<f32>) -> String {
    match host_amax {
        Some(h) => {
            let rel = if h > 0.0 {
                (device_amax - h).abs() / h
            } else {
                0.0
            };
            format!(
                "glm53f-device-layer-amax detail=layer={layer} amax_device={device_amax:.6e} \
                 amax_host={h:.6e} rel={rel:.6e} judge=none"
            )
        }
        None => format!(
            "glm53f-device-layer-amax detail=layer={layer} amax_device={device_amax:.6e} \
             amax_host=unavailable rel=unavailable judge=none"
        ),
    }
}

/// The `rms_norm_device` weight precondition, mirrored from the kernel crate's own check
/// (`glm53f-kernels/src/glm53f/norm.rs:144-148`: `weight.bytes() != width as usize * 4`).
///
/// The GPU lease of 2026-09-27 found this class the expensive way: the checkpoint's norm
/// weights are BF16 (`TensorRole::Bf16Norm`, `width * 2` bytes), the arena view handed to
/// the entry was half the needed size, and the failure surfaced only on the device. This
/// helper makes the same precondition fail **by name in the sandbox**, on the real path,
/// before the kernel is launched.
pub fn check_norm_weight(bytes: usize, width: u32) -> Result<()> {
    if width == 0 {
        return Err(Error::new(
            "forward-device: rms norm weight width is zero (an empty row has no weight)",
        ));
    }
    if bytes != width as usize * 4 {
        return Err(Error::new(format!(
            "forward-device: rms norm weight length must equal the row width: the buffer is \
             {bytes} B, the {width}-wide f32 weight needs {} B (a BF16 source is {} B and must \
             be widened on the host first)",
            width as usize * 4,
            width as usize * 2
        )));
    }
    Ok(())
}

fn eager_in_capture() -> Error {
    Error::new(
        "forward-device: the eager layer loop refuses to run inside a capture window \
         (CaptureGuard::active()); capture/replay is an observation item on this path, not a \
         judgement, and a weight upload is illegal inside the window (I-G3)",
    )
}

/// The explicit capture-window refusal on the device mover path. Public so the
/// sandbox gate can prove it is reachable without a device.
pub fn capture_move_refusal() -> Error {
    Error::new(
        "forward-device: device tier move refused: the capture window is active \
         (CaptureGuard::active()); block moves happen only at a step boundary (I-G3)",
    )
}

fn host_error(e: glm53f_kernels::Error) -> Error {
    Error::new(format!("forward-device: {e}"))
}

/// Upload one f32 row into a fresh device buffer (the host-widening staging path: the
/// widening is a host-side conversion of the **arena's own bytes**, and the device entry
/// receives only the resulting `DeviceBuf`, so no host slice enters a device entry).
fn upload_f32(values: &[f32]) -> Result<DeviceBuf> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut dev = DeviceBuf::alloc(bytes.len()).map_err(host_error)?;
    dev.write(0, &bytes)
        .map_err(|e| Error::new(format!("forward-device: f32 staging upload failed: {e}")))?;
    Ok(dev)
}

/// Upload one u32 row into a fresh device buffer (the `valid`/count side of the sparse
/// attention entry).
fn upload_u32(values: &[u32]) -> Result<DeviceBuf> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut dev = DeviceBuf::alloc(bytes.len()).map_err(host_error)?;
    dev.write(0, &bytes)
        .map_err(|e| Error::new(format!("forward-device: u32 staging upload failed: {e}")))?;
    Ok(dev)
}

/// Order a host readback after the kernels that produced the bytes it copies.
///
/// `DeviceBuf::read` copies on the calling thread's per-thread default stream, while the
/// eager trunk launches its kernels on `Stream::new_nonblocking()`. A non-blocking stream
/// has no implicit ordering with the per-thread default stream, so a readback issued right
/// after a launch can copy the buffer's **pre-kernel** contents (an earlier device run read
/// a stale f32 bit pattern as an expert id). The house pattern for kernel-produced bytes is
/// an ordering event recorded on the producing stream and waited for on the host
/// (`ig_cli_glm53f.rs`'s `w5_router_device` device selftest does exactly this); this is the
/// eager path, so the host wait is legal (no capture window).
pub(crate) fn fence_kernel_writes(stream: &Stream, fence: &Event, what: &str) -> Result<()> {
    fence.record(stream).and_then(|_| fence.sync()).map_err(|e| {
        Error::new(format!(
            "forward-device: the {what} readback cannot be ordered after the kernel that \
             produced it: {e}"
        ))
    })
}

/// [`fence_kernel_writes`] with a one-shot ordering event.
///
/// The event never escapes, so its only effect is "every operation enqueued on `stream`
/// so far has completed". When a non-blocking `cudaStreamQuery` already reports that (for
/// example a drain right after another drain), the event is not created, recorded or
/// waited for; a sticky failure reported by the query is returned like a failed wait.
pub(crate) fn sync_kernel_writes(stream: &Stream, what: &str) -> Result<()> {
    match stream.query_complete() {
        Ok(true) => return Ok(()),
        Ok(false) => {}
        Err(e) => {
            return Err(Error::new(format!(
                "forward-device: the {what} readback cannot be ordered after the kernel that \
                 produced it: {e}"
            )));
        }
    }
    // The one-shot event is reused per thread and device instead of being created and
    // destroyed around every wait: it is recorded and waited for before anything else
    // can observe it, exactly like a fresh event.
    let device = glm53f_kernels::host::current_device_index();
    ONE_SHOT_FENCE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().map(|(owner, _)| *owner) != Some(device) {
            *slot = Some((device, Event::new_disable_timing().map_err(host_error)?));
        }
        let (_, fence) = slot.as_ref().expect("fence cached for the current device");
        fence_kernel_writes(stream, fence, what)
    })
}

thread_local! {
    /// [`sync_kernel_writes`]' private ordering event for this thread's current device.
    static ONE_SHOT_FENCE: RefCell<Option<(i32, Event)>> = const { RefCell::new(None) };
}

pub(crate) fn r5_widen_on_decode_stream(
    stream: &Stream, input: &DeviceBuf, output: &mut DeviceBuf, values: usize,
) -> glm53f_kernels::Result<()> {
    use glm53f_kernels::glm53f::r4_group_rows;
    if CaptureGuard::active() {
        // The native decode graph owns the cold-admitted stream and drops before its buffers.
        unsafe { r4_group_rows::widen_on_admitted_capture(stream, input, output, values) }
    } else {
        r4_group_rows::widen(stream, input, output, values)
    }
}

/// Refuse a router selection the kernel could never have produced.
///
/// The router contract (`glm53f_router.cu`) is `[rows, top_k]` row-major for **both**
/// outputs, `rows == 1` in the eager decode path: `ids` are the `uint32_t` expert indices
/// and `weights` the f32 gates, exactly `top_k` of each. An id `>= n_experts` is not a
/// selection to clamp, skip or round: it means the host did not see the kernel's writes
/// (an earlier device run read the stale f32 bit pattern `0xbc63df92` = -0.0139 as id
/// 3160661906), so the pass must refuse **by name** here rather than let the id build a
/// nonexistent `...mlp.experts.<id>.gate_proj.weight` shape lookup.
pub fn check_router_selection(
    layer: u16,
    ids: &[u32],
    weights: &[f32],
    n_experts: u16,
    top_k: u16,
) -> Result<()> {
    let want = top_k as usize;
    if ids.len() != want || weights.len() != want {
        return Err(Error::new(format!(
            "forward-device: layer {layer} router readback has {} id(s) and {} weight(s), but \
             the kernel writes exactly top_k={top_k} of each (one [rows=1, top_k] row)",
            ids.len(),
            weights.len()
        )));
    }
    if n_experts == 0 {
        return Err(Error::new(format!(
            "forward-device: layer {layer} router selection needs a positive expert count"
        )));
    }
    for (slot, id) in ids.iter().enumerate() {
        if *id >= u32::from(n_experts) {
            return Err(Error::new(format!(
                "forward-device: layer {layer} router slot {slot} selected expert id {id}, but \
                 n_experts={n_experts} (valid ids 0..{}); refusing to fabricate an expert whose \
                 weights do not exist",
                n_experts - 1
            )));
        }
    }
    for (slot, w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(Error::new(format!(
                "forward-device: layer {layer} router slot {slot} gate weight is {w}, not a \
                 finite value; refusing to scale an expert with it"
            )));
        }
    }
    Ok(())
}

fn kernel(e: glm53f_kernels::Fp8Error) -> Error {
    Error::new(format!("forward-device: {e}"))
}

fn kv_error(e: glm53f_kernels::Fp8Error) -> Error {
    Error::new(format!("forward-device: {e}"))
}

// ---------------------------------------------------------------------------
// Tensor shapes (for the device entry arguments)
// ---------------------------------------------------------------------------

/// One 2-D weight's `[out_dim, in_dim]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorShape {
    pub out_dim: u32,
    pub in_dim: u32,
}

/// One global ([`GLOBAL_LAYER`]) resident tensor read out of the eager driver's own
/// resident arena: the checkpoint name, the non-owning device view and the checkpoint's
/// declared `[out_dim, in_dim]` geometry.
///
/// The layer-78 MTP entry table reads the trunk `lm_head.weight` through this type, so the
/// draft-head GEMV consumes the same plan slot the trunk's own head step
/// ([`EagerForwardDevice::compute_head`]) consumes: the global resident set `cold_start`
/// uploaded. It is deliberately the **only** device head source the table holds; a staged
/// window's rebased head slot is the host leg's source, and a second device path is refused
/// by name.
pub struct GlobalResidentView {
    /// The checkpoint name of the tensor (`lm_head.weight`).
    pub name: String,
    /// A non-owning device view of the global resident slot's bytes.
    pub buf: DeviceBuf,
    /// The checkpoint's declared in-dimension (the GEMV row width).
    pub in_dim: u32,
    /// The checkpoint's declared out-dimension (for `lm_head.weight`, the checkpoint vocab).
    pub out_dim: u32,
}

impl std::fmt::Debug for GlobalResidentView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlobalResidentView")
            .field("name", &self.name)
            .field("bytes", &self.buf.bytes())
            .field("in_dim", &self.in_dim)
            .field("out_dim", &self.out_dim)
            .finish()
    }
}

/// Pick the one `name` tensor out of a global ([`GLOBAL_LAYER`]) resident set.
///
/// The trunk head has exactly one plan slot: zero matches is the named "not staged" refusal,
/// and two or more is a duplicate path and is refused too -- the draft-head op reads the one
/// global plan entry, so silently choosing among several candidate heads is never allowed.
pub fn global_resident_tensor<'s>(slots: &'s [TensorSlot], name: &str) -> Result<&'s TensorSlot> {
    let mut found: Option<&TensorSlot> = None;
    for slot in slots.iter().filter(|slot| slot.name == name) {
        if found.is_some() {
            return Err(Error::new(format!(
                "forward-device: the global resident set carries {name} more than once; a \
                 duplicate trunk-head path is refused (the draft head reads the one global plan \
                 slot, never one of several)"
            )));
        }
        found = Some(slot);
    }
    found.ok_or_else(|| {
        Error::new(format!(
            "forward-device: the global resident set carries no {name}; the trunk head must be \
             staged through the residency plan (cold_start) before the head step can read it"
        ))
    })
}

/// The loader's shapes, keyed by tensor name (a scale name resolves to its weight).
///
/// The device entries take explicit `(rows, in_dim, out_dim)`; the plan carries only
/// slot lengths and offsets, so the driver keeps the loader's shape table rather than
/// re-deriving dimensions from byte counts.
#[derive(Debug, Clone, Default)]
pub struct ShapeIndex {
    shapes: BTreeMap<String, TensorShape>,
    /// The declared dtype of every indexed weight. The plan fixes the dtype a role
    /// is loaded as (`TensorRole::expected_dtype`), so the device driver can print
    /// the declared dtype of the row it consumed instead of inferring it from a
    /// byte count -- the inference is exactly what a misclassified row defeats.
    dtypes: BTreeMap<String, Dtype>,
}

impl ShapeIndex {
    /// Build the index from the loader plan.
    pub fn from_load_plan(plan: &LoadPlan) -> Result<Self> {
        let mut shapes = BTreeMap::new();
        let mut dtypes = BTreeMap::new();
        for entry in &plan.entries {
            dtypes.insert(entry.name.clone(), entry.dtype.clone());
            let Some((rows, cols)) = entry.shape_2d() else {
                continue;
            };
            if rows == 0 || cols == 0 {
                return Err(Error::new(format!(
                    "forward-device: {} declares a zero dimension ({rows}, {cols})",
                    entry.name
                )));
            }
            shapes.insert(
                entry.name.clone(),
                TensorShape {
                    out_dim: rows,
                    in_dim: cols,
                },
            );
        }
        Ok(ShapeIndex { shapes, dtypes })
    }

    /// The dtype the plan declared for a weight (a `_scale_inv` name strips to its
    /// weight, the same rule [`Self::get`] uses).
    pub fn dtype(&self, name: &str) -> Option<&Dtype> {
        let base = name.strip_suffix(crate::weights::SCALE_SUFFIX).unwrap_or(name);
        self.dtypes.get(base)
    }

    /// The shape of a weight, given a slot name (a `_scale_inv` name strips to its
    /// weight).
    pub fn get(&self, name: &str) -> Option<TensorShape> {
        let base = name.strip_suffix(crate::weights::SCALE_SUFFIX).unwrap_or(name);
        self.shapes.get(base).copied()
    }

    /// The widest `in_dim` in the index.
    ///
    /// **Not** the model's hidden width, despite the name this helper carried in the
    /// first cut: the dense MLP's `down_proj` has `in_dim = intermediate_size` (12288 on
    /// GLM-5.3, vs `hidden_size` 6144), so this is larger than the hidden state's width.
    /// The head chain must use [`head_hidden_width`] instead; this stays as the
    /// "widest entry argument" observation and is what makes the two distinguishable.
    pub fn hidden_width(&self) -> u32 {
        self.shapes.values().map(|s| s.in_dim).max().unwrap_or(ROPE_DIM)
    }

    /// Number of indexed weights.
    pub fn len(&self) -> usize {
        self.shapes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }
}

/// The trunk layer's dimensions, resolved from the loader's tensor headers **and**
/// cross-checked so a disagreement is a named error rather than a re-sliced buffer.
///
/// Nothing here is a model literal: the head count falls out of the three MLA projections
/// (`q_b_proj` = `heads * qk_head`, `kv_b_proj` = `heads * (qk_nope + v_head)`, `o_proj`
/// in = `heads * v_head`) against the rope width the kernel crate fixes, exactly as
/// `forward.rs::ForwardShape::resolve` derives it from the same headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrunkDims {
    pub hidden: u32,
    pub q_lora: u32,
    pub kv_lora: u32,
    /// `kv_lora + qk_rope`: the width of `kv_a_proj_with_mqa`'s output.
    pub kv_lora_rope: u32,
    pub qk_nope: u32,
    pub qk_rope: u32,
    /// `qk_nope + qk_rope`.
    pub qk_head: u32,
    pub v_head: u32,
    pub num_heads: u32,
}

impl TrunkDims {
    /// Resolve the dims from the shape index (layer 0's attention headers).
    pub fn resolve(shapes: &ShapeIndex) -> Result<Self> {
        let get = |name: &str| -> Result<TensorShape> {
            shapes.get(name).ok_or_else(|| {
                Error::new(format!(
                    "forward-device: the shape index has no {name}; the trunk chain cannot size \
                     its buffers"
                ))
            })
        };
        if let Some(emb) = shapes.get("model.language_model.embed_tokens.weight") {
            // GLM-5.3-Flash: first DSA layer is layer 3, NoPE MLA (qk_rope = 0, qk_nope = 256, v = 256, 64H).
            let hay = "model.language_model.layers.3";
            let hidden = emb.in_dim;
            let qa = get(&format!("{hay}.self_attn.q_a_proj.weight"))?;
            let kva = get(&format!("{hay}.self_attn.kv_a_proj_with_mqa.weight"))?;
            let qb = get(&format!("{hay}.self_attn.q_b_proj.weight"))?;
            let kvb = get(&format!("{hay}.self_attn.kv_b_proj.weight"))?;
            let o = get(&format!("{hay}.self_attn.o_proj.weight"))?;
            if qa.in_dim != hidden || o.out_dim != hidden || qb.in_dim != qa.out_dim {
                return Err(Error::new("forward-device: GLM-5.3-Flash DSA projection dims disagree"));
            }
            let kv_lora = kva.out_dim;
            if kvb.in_dim != kv_lora {
                return Err(Error::new(format!(
                    "forward-device: kv_b_proj in_dim {} does not match kv_lora {kv_lora}",
                    kvb.in_dim
                )));
            }
            let num_heads = crate::flash_contract::ATTENTION_HEADS as u32;
            let qk_nope = qb.out_dim / num_heads;
            let v_head = o.in_dim / num_heads;
            if kvb.out_dim != num_heads * (qk_nope + v_head) {
                return Err(Error::new(format!(
                    "forward-device: kv_b_proj out {} != heads * (qk_nope + v_head) = {}",
                    kvb.out_dim,
                    num_heads * (qk_nope + v_head)
                )));
            }
            return Ok(TrunkDims {
                hidden,
                q_lora: qa.out_dim,
                kv_lora,
                kv_lora_rope: kv_lora,
                qk_nope,
                qk_rope: 0,
                qk_head: qk_nope,
                v_head,
                num_heads,
            });
        }
        let hay = "model.layers.0";
        let hidden = get("model.embed_tokens.weight")?.in_dim;
        let qa = get(&format!("{hay}.self_attn.q_a_proj.weight"))?;
        let kva = get(&format!("{hay}.self_attn.kv_a_proj_with_mqa.weight"))?;
        let qb = get(&format!("{hay}.self_attn.q_b_proj.weight"))?;
        let kvb = get(&format!("{hay}.self_attn.kv_b_proj.weight"))?;
        let o = get(&format!("{hay}.self_attn.o_proj.weight"))?;
        if qa.in_dim != hidden {
            return Err(Error::new(format!(
                "forward-device: q_a_proj in_dim {} does not match the hidden width {hidden}",
                qa.in_dim
            )));
        }
        let qk_rope = ROPE_DIM;
        if kva.out_dim <= qk_rope {
            return Err(Error::new(format!(
                "forward-device: kv_a_proj_with_mqa out_dim {} is not wider than the {} rope dims",
                kva.out_dim, qk_rope
            )));
        }
        let kv_lora_rope = kva.out_dim;
        let kv_lora = kv_lora_rope - qk_rope;
        if kvb.in_dim != kv_lora {
            return Err(Error::new(format!(
                "forward-device: kv_b_proj in_dim {} does not match kv_lora {kv_lora}",
                kvb.in_dim
            )));
        }
        if qb.in_dim != qa.out_dim {
            return Err(Error::new(format!(
                "forward-device: q_b_proj in_dim {} does not match q_a_proj out_dim {}",
                qb.in_dim, qa.out_dim
            )));
        }
        if o.out_dim != hidden {
            return Err(Error::new(format!(
                "forward-device: o_proj out_dim {} does not match the hidden width {hidden}",
                o.out_dim
            )));
        }
        // heads * qk_rope = q_b_proj.out - kv_b_proj.out + o_proj.in
        let heads_rope = qb.out_dim as i64 - kvb.out_dim as i64 + o.in_dim as i64;
        if heads_rope <= 0 || heads_rope % qk_rope as i64 != 0 {
            return Err(Error::new(format!(
                "forward-device: the MLA headers disagree: q_b_proj {} - kv_b_proj {} + o_proj \
                 {} is not a positive multiple of the rope width {qk_rope}",
                qb.out_dim, kvb.out_dim, o.in_dim
            )));
        }
        let num_heads = heads_rope as u32 / qk_rope;
        if o.in_dim % num_heads != 0 || qb.out_dim % num_heads != 0 {
            return Err(Error::new(format!(
                "forward-device: the MLA headers disagree: {num_heads} heads do not divide o_proj \
                 in {} and q_b_proj out {}",
                o.in_dim, qb.out_dim
            )));
        }
        let v_head = o.in_dim / num_heads;
        let qk_head = qb.out_dim / num_heads;
        if qk_head <= qk_rope {
            return Err(Error::new(format!(
                "forward-device: qk_head {qk_head} is not wider than the rope width {qk_rope}"
            )));
        }
        let qk_nope = qk_head - qk_rope;
        if kvb.out_dim != num_heads * (qk_nope + v_head) {
            return Err(Error::new(format!(
                "forward-device: kv_b_proj out {} does not match heads * (qk_nope + v_head) = {}",
                kvb.out_dim,
                num_heads * (qk_nope + v_head)
            )));
        }
        Ok(TrunkDims {
            hidden,
            q_lora: qa.out_dim,
            kv_lora,
            kv_lora_rope,
            qk_nope,
            qk_rope,
            qk_head,
            v_head,
            num_heads,
        })
    }
}

/// The width of the head chain's hidden state: the trunk's own [`TrunkDims::hidden`].
///
/// **This is not [`ShapeIndex::hidden_width`].** That helper is `max(in_dim)` over every
/// planned weight, and the dense MLP's `down_proj` contributes `in_dim =
/// intermediate_size` (12288 on GLM-5.3, against `hidden_size` 6144). The first cut used
/// it to size [`EagerForwardDevice::ensure_hidden`]'s buffer and its embedding-row read,
/// which made the row twice as wide as the table row and read the wrong token's bytes;
/// it also made [`EagerForwardDevice::compute_head`]'s `model.norm` call use
/// `intermediate_size` as the row width, so the final norm weight could never match. The
/// trunk bug masked both. Both head-chain sites now derive the width here, and
/// `p5a1_head_hidden_width_is_the_trunk_hidden` pins the distinction.
pub fn head_hidden_width(shapes: &ShapeIndex) -> Result<u32> {
    Ok(TrunkDims::resolve(shapes)?.hidden)
}

// ---------------------------------------------------------------------------
// Host byte source
// ---------------------------------------------------------------------------

/// The host bytes behind a planned slot. The real loader reads from the checkpoint
/// shards; the sandbox transfers zeros of the declared length.
pub trait HostBytes {
    fn bytes_for(&self, name: &str, len: usize) -> Result<Vec<u8>>;

    /// Read `len` bytes starting at `offset` inside `name`.
    ///
    /// The MTP draft step stages **one embedding row** per accepted token; the table is
    /// `vocab * hidden * 2` bytes (~1.9 GiB at the official shape), so materialising it to
    /// slice one row is the cost this entrance exists to avoid. The default arm refuses by
    /// name rather than falling back to `bytes_for` plus a slice, because that fallback is
    /// exactly the materialisation. A real source overrides it with a range read.
    fn bytes_at(&self, name: &str, offset: u64, len: usize) -> Result<Vec<u8>> {
        Err(Error::new(format!(
            "forward-device: the host byte source cannot read {len} byte(s) at offset {offset} \
             of {name}; the on-demand embedding-row staging needs a range-reading source"
        )))
    }

    /// Read every tensor of one layer, in request order.
    ///
    /// The default is the sequential loop (one `bytes_for` per request). A source
    /// that can read a whole layer's tensors in parallel overrides it; the returned
    /// vector must have exactly `reqs.len()` entries in the same order, each of the
    /// requested length, or the layer's transfer is a named refusal. The split here
    /// is over independent tensors, so parallelism cannot change any byte.
    fn bytes_for_many(&self, reqs: &[(String, usize)]) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::with_capacity(reqs.len());
        for (name, len) in reqs {
            let bytes = self.bytes_for(name, *len)?;
            if bytes.len() != *len {
                return Err(Error::new(format!(
                    "forward-device: {name} read {} bytes, the residency plan declares {len}",
                    bytes.len()
                )));
            }
            out.push(bytes);
        }
        Ok(out)
    }
}

/// A zero-filled source: every slot resolves to `len` zero bytes.
pub struct ZeroHostBytes;

impl HostBytes for ZeroHostBytes {
    fn bytes_for(&self, _name: &str, len: usize) -> Result<Vec<u8>> {
        Ok(vec![0u8; len])
    }
}

// ---------------------------------------------------------------------------
// Compute mode
// ---------------------------------------------------------------------------

/// What the per-layer step does after the upload.
///
/// Every non-full mode is a declared mode, not a silent degradation (the same discipline
/// as [`crate::resident::StreamingPolicy`]): each must carry a non-empty reason, so a run
/// that never launches the full trunk chain cannot be mistaken for a real forward.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeMode {
    /// Upload the layer, then run the device entry body.
    Device,
    /// Upload the layers, skip the (unwired) trunk chain, and run only the **wired** head
    /// chain: embedding -> `model.norm` -> `lm_head`. This is the reachable subset of the
    /// real chain in the eager forward's first cut; the mandatory reason must name the
    /// skipped trunk so the mode can never masquerade as a full forward.
    HeadOnly { reason: String },
    /// Upload and release the layer without launching kernels, with the mandatory
    /// declaration of why.
    TransferOnly { reason: String },
}

impl ComputeMode {
    /// Declare a transfer-only pass. A non-empty reason is mandatory.
    pub fn transfer_only(reason: impl Into<String>) -> Result<Self> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(Error::new(
                "forward-device: a transfer-only pass must declare a non-empty reason (a silent \
                 no-forward is forbidden)",
            ));
        }
        Ok(ComputeMode::TransferOnly { reason })
    }

    /// Declare a head-only pass. A non-empty reason is mandatory and must name the skipped
    /// trunk chain.
    pub fn head_only(reason: impl Into<String>) -> Result<Self> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(Error::new(
                "forward-device: a head-only pass must declare a non-empty reason naming the \
                 skipped trunk chain (a silent partial forward is forbidden)",
            ));
        }
        Ok(ComputeMode::HeadOnly { reason })
    }

    /// True only for the full per-layer device body.
    pub fn is_device(&self) -> bool {
        matches!(self, ComputeMode::Device)
    }

    /// True when the pass runs the wired head chain (embedding -> `model.norm` ->
    /// `lm_head`).
    pub fn runs_head(&self) -> bool {
        matches!(self, ComputeMode::Device | ComputeMode::HeadOnly { .. })
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            ComputeMode::Device => None,
            ComputeMode::HeadOnly { reason } | ComputeMode::TransferOnly { reason } => Some(reason),
        }
    }

    pub fn named_line(&self) -> String {
        match self {
            ComputeMode::Device => "forward-device compute=device".to_string(),
            ComputeMode::HeadOnly { reason } => {
                format!("forward-device compute=head-only reason={reason}")
            }
            ComputeMode::TransferOnly { reason } => {
                format!("forward-device compute=transfer-only reason={reason}")
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Transfer plan
// ---------------------------------------------------------------------------

/// One upload of one tensor slot inside a layer window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferStep {
    pub name: String,
    /// Layer-local offset inside the streamed arena window.
    pub off: usize,
    pub len: usize,
}

/// One layer's streamed transfer: its slots, its accounting bytes and its aligned
/// arena window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerTransfer {
    pub layer: u16,
    pub slots: Vec<TransferStep>,
    /// Sum of the slot lengths (what `LayerPlan::streamed_bytes` measures).
    pub accounting_bytes: u64,
    /// The aligned window the arena must hold for this layer.
    pub window_bytes: u64,
}

/// The deterministic transfer sequence of one forward pass: the cold-start resident
/// upload followed by the per-layer streamed uploads.
///
/// Derived from the plan alone, so the same plan twice yields an identical sequence
/// (the sandbox determinism gate).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardTransferPlan {
    /// The resident slots, in plan order (cold start, uploaded once).
    pub resident: Vec<TransferStep>,
    /// The resident slots of the global ([`GLOBAL_LAYER`]) entry, kept separately so
    /// the driver can name them.
    pub global: Vec<TransferStep>,
    /// The streamed layers to run, ascending.
    pub layers: Vec<LayerTransfer>,
    /// The configured number of trunk layers.
    pub trunk_layers: u16,
    pub mtp_head: bool,
}

impl ForwardTransferPlan {
    /// Round `off` up to the slot alignment.
    fn align_up(off: usize) -> Result<usize> {
        let rem = off % SLOT_ALIGN;
        if rem == 0 {
            return Ok(off);
        }
        off.checked_add(SLOT_ALIGN - rem)
            .ok_or_else(|| Error::new("forward-device: arena offset overflow while aligning"))
    }

    fn window_of(layer: &LayerPlan) -> Result<u64> {
        let mut end = 0usize;
        for slot in layer.streamed_slots() {
            end = end.max(slot.off.checked_add(slot.len).ok_or_else(|| {
                Error::new(format!(
                    "forward-device: layer {} slot {} overflows",
                    layer.layer, slot.name
                ))
            })?);
        }
        Ok(Self::align_up(end)? as u64)
    }

    fn steps_of(layer: &LayerPlan) -> Vec<TransferStep> {
        layer
            .streamed_slots()
            .map(|s| TransferStep {
                name: s.name.clone(),
                off: s.off,
                len: s.len,
            })
            .collect()
    }

    fn resident_steps(layer: &LayerPlan) -> Vec<TransferStep> {
        layer
            .resident
            .iter()
            .map(|s| TransferStep {
                name: s.name.clone(),
                off: s.off,
                len: s.len,
            })
            .collect()
    }

    /// Derive the transfer plan for the layers this configuration runs.
    ///
    /// Every requested trunk layer must exist in the plan: a missing layer is a
    /// named refusal, so no layer can be dropped without being named.
    pub fn derive(plan: &ResidencyPlan, cfg: &ForwardDeviceConfig) -> Result<Self> {
        cfg.validate(plan)?;
        let mut resident = Vec::new();
        let mut global = Vec::new();
        let mut layers = Vec::new();
        for layer in &plan.layers {
            let slots = Self::resident_steps(layer);
            // The resident set is uploaded once, whole: every resident slot of every
            // plan layer belongs to the cold-start sequence.
            resident.extend(slots.iter().cloned());
            if layer.layer == GLOBAL_LAYER {
                global.extend(slots);
                continue;
            }
            let runs = layer.layer < cfg.layers || (cfg.mtp_head && layer.layer == cfg.layers);
            if !runs {
                continue;
            }
            layers.push(LayerTransfer {
                layer: layer.layer,
                slots: Self::steps_of(layer),
                accounting_bytes: layer.streamed_bytes,
                window_bytes: Self::window_of(layer)?,
            });
        }
        for trunk in 0..cfg.layers {
            if !layers.iter().any(|l| l.layer == trunk) {
                return Err(missing_layer(trunk));
            }
        }
        Ok(ForwardTransferPlan {
            resident,
            global,
            layers,
            trunk_layers: cfg.layers,
            mtp_head: cfg.mtp_head,
        })
    }

    /// The transfer of one layer, or a named refusal.
    ///
    /// This is the single lookup entrance for "which streamed slots does layer `L` own":
    /// the entries are the layer's `LayerPlan.streamed_slots()`, the same enumeration the
    /// trunk pass uploads. A layer the configuration does not run is refused by name
    /// rather than silently skipped (a dense layer is present here with a zero-byte
    /// window; a layer the plan or the configuration omits is not).
    pub fn layer(&self, layer: u16) -> Result<&LayerTransfer> {
        self.layers
            .iter()
            .find(|l| l.layer == layer)
            .ok_or_else(|| {
                Error::new(format!(
                    "forward-device: layer {layer} has no streamed transfer in the eager plan \
                     (trunk_layers={}, mtp_head={}); the layer's LayerPlan.streamed set is not in \
                     the plan's streamed window, so no streamed slots can be staged for it",
                    self.trunk_layers, self.mtp_head
                ))
            })
    }

    /// Total accounting bytes over the streamed layers.
    pub fn streamed_accounting_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.accounting_bytes).sum()
    }

    /// The peak layer window, which is the `plan.streamed_arena_bytes` the plan
    /// announces.
    pub fn peak_window_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.window_bytes).max().unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// The eager forward configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardDeviceConfig {
    /// Trunk layers to run (`78` for the full model).
    pub layers: u16,
    /// Include the MTP head layer (id == `layers`) when the plan carries it.
    pub mtp_head: bool,
    /// The staging ring depth; must be [`COPY_RING_DEPTH`].
    pub ring_depth: usize,
    /// Stage through the pinned ring + `h2d_async` copy stream. `false` uses the
    /// synchronous pinned write path (the sandbox-testable transfer).
    pub async_copy: bool,
    /// Number of streamed arena windows (1 = sequential, 2 = ping-pong overlap).
    pub windows: usize,
    /// What the per-layer step does after the upload.
    pub compute: ComputeMode,
    /// The prompt token ids the head chain embeds (default `3,5,7`). The
    /// head chain consumes the last id, which is the position whose next-token logits the
    /// E8 line's `top1` is taken from.
    pub prompt_ids: Vec<u32>,
    /// The RMSNorm epsilon of `model.norm` / the trunk norms. The host twin reads it from
    /// the checkpoint config; the device head chain must use the same number or the drift
    /// is meaningless.
    pub eps: f32,
    /// The checkpoint's `index_topk`: the DSA indexer's fixed selection width. The CLI
    /// overwrites this from `Model::config()`; the entry's default is the kernel
    /// selector's ceiling and is **never** used to fit an expected result.
    pub index_topk: u32,
    /// The checkpoint's MoE routing: `num_experts_per_tok`, `norm_topk_prob`,
    /// `routed_scaling_factor`. The CLI overwrites them from `Model::config()`; the
    /// entry's defaults are the kernel crate's declared GLM-5.3 constants.
    pub top_k: u32,
    pub norm_topk_prob: bool,
    pub routed_scaling: f32,
}

impl ForwardDeviceConfig {
    /// A default configuration for a plan, with the device compute body.
    pub fn for_plan(plan: &ResidencyPlan) -> Self {
        let layers = plan
            .layers
            .iter()
            .filter(|l| l.layer != GLOBAL_LAYER)
            .map(|l| l.layer)
            .max()
            .map(|l| l + 1)
            .unwrap_or(0);
        ForwardDeviceConfig {
            layers,
            mtp_head: false,
            ring_depth: COPY_RING_DEPTH,
            async_copy: true,
            windows: 1,
            compute: ComputeMode::Device,
            prompt_ids: vec![3, 5, 7],
            eps: 1e-5,
            index_topk: glm53f_kernels::indexer::INDEX_TOPK,
            top_k: glm53f_kernels::moe::TOP_K,
            norm_topk_prob: true,
            routed_scaling: glm53f_kernels::moe::ROUTED_SCALING,
        }
    }

    fn validate(&self, _plan: &ResidencyPlan) -> Result<()> {
        if self.layers == 0 {
            return Err(Error::new(
                "forward-device: the configuration runs zero layers",
            ));
        }
        if self.ring_depth != COPY_RING_DEPTH {
            return Err(ring_depth_error(self.ring_depth));
        }
        if self.windows == 0 || self.windows > 2 {
            return Err(Error::new(format!(
                "forward-device: windows={} is outside 1..=2 (one window is sequential, two is \
                 the ping-pong overlap structure)",
                self.windows
            )));
        }
        if self.index_topk == 0 || self.index_topk > glm53f_kernels::indexer::INDEX_TOPK {
            return Err(Error::new(format!(
                "forward-device: index_topk={} is outside 1..={} (the kernel selector's \
                 ceiling; it is never clamped)",
                self.index_topk,
                glm53f_kernels::indexer::INDEX_TOPK
            )));
        }
        if self.top_k == 0 || self.top_k > glm53f_kernels::moe::NUM_EXPERTS {
            return Err(Error::new(format!(
                "forward-device: top_k={} is outside 1..={} (the router's expert count; it is \
                 never clamped)",
                self.top_k,
                glm53f_kernels::moe::NUM_EXPERTS
            )));
        }
        if !(self.routed_scaling.is_finite() && self.routed_scaling > 0.0) {
            return Err(Error::new(format!(
                "forward-device: routed_scaling={} must be positive and finite",
                self.routed_scaling
            )));
        }
        Ok(())
    }

    /// The bytes the streamed arena must provide: `windows` copies of the plan's
    /// peak window.
    pub fn streamed_arena_need(&self, plan: &ResidencyPlan) -> u64 {
        plan.streamed_arena_bytes.saturating_mul(self.windows as u64)
    }
}

// ---------------------------------------------------------------------------
// The uploader
// ---------------------------------------------------------------------------

/// Queue one H2D copy through a pinned stage on `stream`.
///
/// The pinning check is explicit and comes first: an unpinned source is a named
/// refusal before any CUDA call, exactly as `h2d_async` requires.
pub fn upload_async(
    dst: &mut DeviceBuf,
    dst_off: usize,
    bytes: &[u8],
    stage: &DeviceBuf,
    stream: &Stream,
) -> Result<()> {
    if !stage.is_pinned() {
        return Err(stage_not_pinned(stage.bytes()));
    }
    if stage.bytes() < bytes.len() {
        return Err(stage_too_small(stage.bytes(), bytes.len()));
    }
    glm53f_kernels::h2d_async(dst, dst_off, bytes, stage, 0, stream)
        .map_err(|e| Error::new(format!("forward-device: upload failed: {e}")))
}

/// One pinned ring slot with its fork/done event pair.
struct RingSlot {
    /// The pinned staging source. `DeviceBuf::is_pinned()` is the transport contract.
    stage: DeviceBuf,
    /// Recorded on the copy stream once the H2D copy is queued: the compute stream
    /// waits on it before the layer's kernels.
    fork: Event,
    /// Recorded on the compute stream once the layer is done: the copy stream waits
    /// on it before the slot is reused (llama.cpp's ring discipline).
    done: Event,
}

// ---------------------------------------------------------------------------
// The staging lease: a pinned stage may be refilled only after its copy finished
// ---------------------------------------------------------------------------
//
// The ring's `done` event answers "may the copy stream write this *window* again"; it is
// keyed by the compute that read the window. It does **not** answer the other question,
// and conflating the two is what left the trunk's streamed expert weights corrupt:
//
//   `h2d_async` first `memcpy`s the caller's bytes into the slot's **pinned** stage and
//   then queues `cudaMemcpyAsync(stage -> arena)`. The CUDA runtime's API synchronization
//   contract makes that copy asynchronous **with respect to the host** ("for all other
//   transfers, the function should be fully asynchronous"), so the stage must not change
//   until the copy reading it has completed. A layer window is staged as *many* tensors
//   through *one* ring slot (a real sparse layer's window is hundreds of expert sub-slots),
//   so a loop that refills the stage for tensor `k+1` while the DMA for tensor `k` is still
//   in flight hands the arena a mixture of the layer's tensors instead of the plan's slots.
//   A mis-read FP8 weight row against a mis-read block scale is a non-finite expert output,
//   which poisons the residual, and the *next* layer's router is the first host readback
//   that names it -- "layer 4 router slot 0 gate weight is NaN" while the checkpoint row
//   itself is finite.
//
// `StageLease` is the pure half of the rule ("which copy may still be reading this pinned
// stage"), so the sandbox drives exactly what the pass runs; `UploadRing::submit` binds it
// to the slot's `fork` event.

/// The identity of one H2D copy out of a pinned stage: which layer, and where in the
/// layer's streamed slot list. Named so the lease can report the copy it waited for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageCopy {
    pub layer: u16,
    /// The tensor's position in the layer's streamed slot list (`0`-based).
    pub tensor: u32,
}

/// Which copy may still be reading one pinned stage, per ring slot.
///
/// Pure: no CUDA, no device, so the sandbox can drive the *same* rule the pass runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageLease {
    /// The copy that may still be reading each pinned stage (`None`: the stage is free).
    in_flight: Vec<Option<StageCopy>>,
    /// How many refills had to wait for the copy that read the stage, and how many found
    /// it free. Observation only.
    waits: u64,
    free: u64,
}

impl StageLease {
    /// One in-flight record per pinned stage.
    pub fn new(depth: usize) -> Result<Self> {
        if depth == 0 {
            return Err(Error::new(
                "forward-device: the staging lease needs at least one pinned stage",
            ));
        }
        Ok(StageLease {
            in_flight: vec![None; depth],
            waits: 0,
            free: 0,
        })
    }

    /// Record that `copy` is about to be queued out of stage `slot`, and report the copy
    /// whose bytes the refill would overwrite: `Some(previous)` means the caller must wait
    /// for `previous` **before** the host refills the stage.
    pub fn begin_copy(&mut self, slot: usize, copy: StageCopy) -> Option<StageCopy> {
        let previous = self.in_flight.get(slot).copied().flatten();
        if let Some(record) = self.in_flight.get_mut(slot) {
            *record = Some(copy);
        }
        if previous.is_some() {
            self.waits += 1;
        } else {
            self.free += 1;
        }
        previous
    }

    /// Re-mark stage `slot` as leased by `copy` after the caller waited for the copy that
    /// read it. The counters are not touched: the refill this belongs to is already counted
    /// by the [`Self::begin_copy`] that reported the wait.
    pub fn reclaim(&mut self, slot: usize, copy: StageCopy) {
        if let Some(record) = self.in_flight.get_mut(slot) {
            *record = Some(copy);
        }
    }

    /// The copy that may still be reading stage `slot`, if any.
    pub fn in_flight(&self, slot: usize) -> Option<StageCopy> {
        self.in_flight.get(slot).copied().flatten()
    }

    /// How many refills waited for the copy that read the stage, and how many did not.
    pub fn counts(&self) -> (u64, u64) {
        (self.waits, self.free)
    }

    /// The naming line: the staging shape the pass actually ran.
    pub fn line(&self) -> String {
        let in_flight = self.in_flight.iter().filter(|s| s.is_some()).count();
        format!(
            "forward-device staging-lease stages={} refills_waited={} refills_free={} \
             in_flight={in_flight}",
            self.in_flight.len(),
            self.waits,
            self.free
        )
    }
}

/// The pinned staging ring plus the dedicated copy stream.
pub struct UploadRing {
    slots: Vec<RingSlot>,
    copy_stream: Stream,
    cursor: usize,
    /// Which copy may still be reading each pinned stage (the rule a refill waits on).
    lease: StageLease,
}

impl std::fmt::Debug for UploadRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UploadRing")
            .field("depth", &self.slots.len())
            .field("cursor", &self.cursor)
            .finish()
    }
}

impl UploadRing {
    /// Build a ring of `depth` pinned slots of `slot_bytes` each.
    ///
    /// The copy stream is dedicated: it never carries a kernel, so a fork event on it
    /// is exactly "the layer's bytes are in the arena".
    pub fn new(depth: usize, slot_bytes: usize) -> Result<Self> {
        if depth != COPY_RING_DEPTH {
            return Err(ring_depth_error(depth));
        }
        if slot_bytes == 0 {
            return Err(Error::new(
                "forward-device: the staging ring needs a non-zero slot size",
            ));
        }
        let mut slots = Vec::with_capacity(depth);
        for i in 0..depth {
            let stage = DeviceBuf::alloc_pinned(slot_bytes).map_err(|e| {
                Error::new(format!(
                    "forward-device: staging slot {i} pinned alloc of {slot_bytes} B failed: {e}"
                ))
            })?;
            if !stage.is_pinned() {
                return Err(stage_not_pinned(stage.bytes()));
            }
            let fork = Event::new_disable_timing().map_err(host_error)?;
            let done = Event::new_disable_timing().map_err(host_error)?;
            slots.push(RingSlot { stage, fork, done });
        }
        let copy_stream = Stream::new_nonblocking().map_err(host_error)?;
        Ok(UploadRing {
            slots,
            copy_stream,
            cursor: 0,
            lease: StageLease::new(depth)?,
        })
    }

    pub fn depth(&self) -> usize {
        self.slots.len()
    }

    /// The dedicated copy stream.
    pub fn copy_stream(&self) -> &Stream {
        &self.copy_stream
    }

    /// The staging buffer of one slot (always pinned).
    pub fn stage(&self, i: usize) -> Result<&DeviceBuf> {
        self.slots
            .get(i)
            .map(|s| &s.stage)
            .ok_or_else(|| Error::new(format!("forward-device: ring slot {i} does not exist")))
    }

    /// The next ring slot in rotation.
    pub fn next_slot(&mut self) -> Result<usize> {
        if self.slots.is_empty() {
            return Err(Error::new("forward-device: the ring has no slots"));
        }
        let i = self.cursor;
        self.cursor = (self.cursor + 1) % self.slots.len();
        Ok(i)
    }

    /// Queue `bytes` into `dst` out of slot `i`'s pinned stage and record the fork event.
    ///
    /// Two different leases guard the two different resources this touches, and the copy
    /// is only correct when **both** hold:
    ///
    /// 1. the **window lease** (`done`, keyed by the compute that read the arena window):
    ///    it is a *stream* wait, so the copy still queues asynchronously; waiting on a
    ///    `done` event that was never recorded is a stream no-op, so the first rotation
    ///    through the ring needs no special case;
    /// 2. the **staging lease** ([`StageLease`], keyed by the copy that read the *pinned
    ///    stage*): the host memcpy below refills the stage, and a pinned host-to-device
    ///    `cudaMemcpyAsync` is asynchronous with respect to the host, so this one is a
    ///    **host** wait on the slot's `fork` event. Without it the second tensor of a layer
    ///    overwrites the first tensor's bytes while their copy is still in flight -- the
    ///    layer arena then holds a mixture of the layer's tensors, its expert output goes
    ///    non-finite, and the next layer's router is the first readback that names it.
    ///
    /// `copy` is the `(layer, tensor index)` this submit carries, so a wait can say which
    /// copy it ordered behind (observation only, never a gate).
    pub fn submit(
        &mut self,
        i: usize,
        dst: &mut DeviceBuf,
        bytes: &[u8],
        copy: StageCopy,
    ) -> Result<()> {
        if i >= self.slots.len() {
            return Err(Error::new(format!(
                "forward-device: ring slot {i} does not exist ({} slots)",
                self.slots.len()
            )));
        }
        // The staging lease: order the *host* refill behind the copy that reads the stage.
        if let Some(previous) = self.lease.begin_copy(i, copy) {
            self.slots[i].fork.sync().map_err(|e| {
                Error::new(format!(
                    "forward-device: layer {}'s tensor {} cannot be staged into ring slot {i} \
                     until layer {}'s tensor {} has finished copying out of the same pinned \
                     stage: {e}",
                    copy.layer, copy.tensor, previous.layer, previous.tensor
                ))
            })?;
            // The wait freed the stage; the copy that just started now owns it.
            self.lease.reclaim(i, copy);
        }
        // The window lease: order the *copy stream* behind the compute that read the
        // window. A stream wait, not a host sync, so the copy still queues asynchronously.
        self.copy_stream
            .wait(&self.slots[i].done)
            .map_err(host_error)?;
        upload_async(dst, 0, bytes, &self.slots[i].stage, &self.copy_stream)?;
        self.slots[i]
            .fork
            .record(&self.copy_stream)
            .map_err(host_error)?;
        Ok(())
    }

    /// The staging-lease line (how many refills had to wait for the copy that read the
    /// stage). Observation only: it names the staging shape, it never gates.
    pub fn staging_line(&self) -> String {
        self.lease.line()
    }

    /// The compute stream waits for the fork event of the copy that filled `i`.
    pub fn wait_for_data(&self, i: usize, compute: &Stream) -> Result<()> {
        let slot = self
            .slots
            .get(i)
            .ok_or_else(|| Error::new(format!("forward-device: ring slot {i} does not exist")))?;
        compute.wait(&slot.fork).map_err(host_error)
    }

    /// Mark the compute that consumed slot `i` as done.
    pub fn mark_compute_done(&self, i: usize, compute: &Stream) -> Result<()> {
        let slot = self
            .slots
            .get(i)
            .ok_or_else(|| Error::new(format!("forward-device: ring slot {i} does not exist")))?;
        slot.done.record(compute).map_err(host_error)
    }

    /// The structural overlap description (no timing judgement).
    pub fn overlap_line(&self) -> String {
        format!(
            "forward-device overlap ring_depth={} pinned={} copy_stream=dedicated fork=Event done=Event",
            self.slots.len(),
            self.slots.iter().all(|s| s.stage.is_pinned())
        )
    }
}

// ---------------------------------------------------------------------------
// The streamed-window reuse discipline
// ---------------------------------------------------------------------------
//
// Two **different** device resources are reused while a pass runs, and they need two
// different fences:
//
//   * the pinned staging buffer (`UploadRing`'s slot) is reused by the host, so a copy
//     may not be submitted from a slot whose previous copy is still in flight. That is
//     the ring's own `done` event, and it is keyed by **ring slot**;
//   * the streamed arena **window** is reused by the copy engine, so a layer's bytes may
//     not be written into a window the compute stream is still reading. That is keyed by
//     **window**, and it is a different key: with one window (`windows = 1`, the default)
//     *every* streamed layer targets the same window, while the ring slot rotates over
//     `COPY_RING_DEPTH` layers.
//
// Keying the arena fence on the ring slot is the defect this module exists to close: the
// copy for the layer after the first streamed layer waits on the `done` event of a slot
// the *dense* layers consumed (they record no compute), i.e. on nothing at all, so the
// next layer's H2D copy can overwrite the window while the previous layer's kernels read
// it. The first layer that can be corrupted that way is the layer right after the first
// streamed layer (layer 4 of the real 78-layer config: dense 0..=2, streamed from 3), and
// its symptom is not a wrong number in that layer but garbage in the *next* one -- an
// uninitialised window reads as arbitrary bytes, so a downstream norm/router sees a
// non-finite row and the router's own refusal names a NaN gate weight.
//
// `WindowReaders` is the pure half (which layer last read which window, and the waits the
// pass performed), so the ordering can be proven in a sandbox with no device;
// `WindowFence` binds it to the per-window CUDA events.

/// Which compute a layer's stage must wait for, per streamed arena window.
///
/// Pure: no CUDA, no device, so the sandbox can drive the *same* rule the pass runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowReaders {
    windows: usize,
    /// The layer whose compute last read each window in this pass (`None`: never read).
    reader: Vec<Option<u16>>,
    /// Every stage decision, in the order the pass made it:
    /// `(staged layer, window index, the layer it had to wait for)`.
    waits: Vec<(u16, usize, Option<u16>)>,
}

impl WindowReaders {
    /// One reader record per streamed arena window (`1..=2`).
    pub fn new(windows: usize) -> Result<Self> {
        if windows == 0 || windows > 2 {
            return Err(Error::new(format!(
                "forward-device: windows={windows} is outside 1..=2; the window reuse fence \
                 needs one reader record per window"
            )));
        }
        Ok(WindowReaders {
            windows,
            reader: vec![None; windows],
            waits: Vec::new(),
        })
    }

    /// The window transfer index `i` stages into (the same mapping [`EagerForwardDevice`]
    /// uses for the arena offsets: one window means every layer targets window 0).
    pub fn window_of(&self, transfer_index: usize) -> usize {
        if self.windows <= 1 {
            0
        } else {
            transfer_index % self.windows
        }
    }

    /// Record that transfer `i` (for `layer`) is about to stage, and report the compute it
    /// must be ordered after: `(window, reader)`. The reader is cleared because the new
    /// bytes are the ones in the window from now on.
    pub fn begin_stage(&mut self, transfer_index: usize, layer: u16) -> (usize, Option<u16>) {
        let window = self.window_of(transfer_index);
        let reader = self.reader[window].take();
        self.waits.push((layer, window, reader));
        (window, reader)
    }

    /// Record that `layer`'s compute (transfer `i`) reads the window: the next stage into
    /// that window must wait for it.
    pub fn note_compute(&mut self, transfer_index: usize, layer: u16) {
        let window = self.window_of(transfer_index);
        self.reader[window] = Some(layer);
    }

    /// The stage decisions made so far, in pass order.
    pub fn waits(&self) -> &[(u16, usize, Option<u16>)] {
        &self.waits
    }

    /// The layer whose compute currently owns `window`, if any.
    pub fn reader_of(&self, window: usize) -> Option<u16> {
        self.reader.get(window).copied().flatten()
    }

    /// The naming line: how many streamed layers staged and how many had to wait.
    pub fn line(&self) -> String {
        format!(
            "forward-device window-fence windows={} stages={} waits={}",
            self.windows,
            self.waits.len(),
            self.waits.iter().filter(|(_, _, r)| r.is_some()).count()
        )
    }
}

/// [`WindowReaders`] bound to one ordering event per streamed arena window.
pub struct WindowFence {
    readers: WindowReaders,
    done: Vec<Event>,
    /// Whether `done[w]` has been recorded at least once (a `wait` on a never-recorded
    /// event is legal, but a host `sync` on one is not worth relying on).
    recorded: Vec<bool>,
}

impl std::fmt::Debug for WindowFence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowFence")
            .field("windows", &self.readers.windows)
            .field("stages", &self.readers.waits.len())
            .finish()
    }
}

impl WindowFence {
    /// One ordering event per window.
    pub fn new(windows: usize) -> Result<Self> {
        let readers = WindowReaders::new(windows)?;
        let mut done = Vec::with_capacity(windows);
        for _ in 0..windows {
            done.push(Event::new_disable_timing().map_err(host_error)?);
        }
        Ok(WindowFence {
            readers,
            done,
            recorded: vec![false; windows],
        })
    }

    /// The pure half (the sandbox drives this one).
    pub fn readers(&self) -> &WindowReaders {
        &self.readers
    }

    /// Order the copy stream behind the compute that last read the target window, then
    /// record the stage decision. Called **before** the layer's H2D copies are queued.
    pub fn wait_for_window(
        &mut self,
        transfer_index: usize,
        layer: u16,
        copy: &Stream,
    ) -> Result<()> {
        let (window, reader) = self.readers.begin_stage(transfer_index, layer);
        if let (Some(reader), true) = (reader, self.recorded[window]) {
            self.done[window].wait_on(copy).map_err(|e| {
                Error::new(format!(
                    "forward-device: layer {layer}'s copy into streamed window {window} cannot be \
                     ordered after layer {reader}'s compute that read it: {e}"
                ))
            })?;
        }
        Ok(())
    }

    /// [`Self::wait_for_window`] for the synchronous staging path: the host waits for the
    /// compute instead of ordering a stream (`stage_layer_window` runs outside a pass and
    /// must return with the bytes already in the arena).
    pub fn wait_for_window_host(&mut self, transfer_index: usize, layer: u16) -> Result<()> {
        let (window, reader) = self.readers.begin_stage(transfer_index, layer);
        if let (Some(reader), true) = (reader, self.recorded[window]) {
            self.done[window].sync().map_err(|e| {
                Error::new(format!(
                    "forward-device: layer {layer}'s synchronous staging into streamed window \
                     {window} cannot be ordered after layer {reader}'s compute that read it: {e}"
                ))
            })?;
        }
        Ok(())
    }

    /// Record that `layer`'s compute (transfer `i`) has been enqueued and reads the
    /// window: the event fires when those kernels finish, which is what the next stage
    /// into the same window waits for.
    pub fn note_compute(
        &mut self,
        transfer_index: usize,
        layer: u16,
        compute: &Stream,
    ) -> Result<()> {
        let window = self.readers.window_of(transfer_index);
        self.done[window].record(compute).map_err(|e| {
            Error::new(format!(
                "forward-device: layer {layer}'s compute on streamed window {window} cannot be \
                 marked for the next reuse of that window: {e}"
            ))
        })?;
        self.recorded[window] = true;
        self.readers.note_compute(transfer_index, layer);
        Ok(())
    }

    /// The naming line the pass reports (observation, never a gate).
    pub fn line(&self) -> String {
        self.readers.line()
    }
}

// ---------------------------------------------------------------------------
// The run report and per-layer trace
// ---------------------------------------------------------------------------

/// One layer's byte trace, the deterministic record the determinism gate compares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerTrace {
    pub layer: u16,
    pub slots: usize,
    pub accounting_bytes: u64,
    pub window_bytes: u64,
}

/// The result of one eager pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardRunReport {
    pub layers: Vec<LayerTrace>,
    pub uploaded_bytes: u64,
    pub released_bytes: u64,
    pub peak_arena_bytes: u64,
    pub resident_bytes: u64,
    pub compute: String,
    pub overlap: String,
}

// ---------------------------------------------------------------------------
// The device block mover (MLA and indexer-K move together)
// ---------------------------------------------------------------------------

/// The device-side [`BlockMover`]: whole blocks in and out of the existing
/// [`KvDevice`] arena through `KvDevice::{spill_blocks, fill_blocks}`.
///
/// A block payload is the whole packed block -- the MLA region **and** the indexer-K
/// region -- so "move only half" is impossible: the kernel's `fill_blocks` already
/// refuses a payload whose length is not `block_bytes`, and
/// [`crate::kv_tier::KvTier`] refuses it again before it commits.
///
/// The explicit [`CaptureGuard::active`] check sits at every entry, in front of the
/// device call, so a move inside a capture window is a named refusal rather than a
/// late indirect refusal from `DeviceBuf::write` (I-G3).
pub struct DeviceBlockMover {
    kv: KvDevice,
    tables: KvTables,
}

impl DeviceBlockMover {
    /// Allocate the device arena and its block tables.
    ///
    /// A declarations-only build has no device arena, so this is a named refusal.
    pub fn new(geom: KvGeometry, table_stride: u32, blocks: u32) -> Result<Self> {
        if CaptureGuard::active() {
            return Err(capture_move_refusal());
        }
        if glm53f_kernels::is_stub_build() {
            return Err(requires_cuda("the device block mover"));
        }
        let tables = KvTables::new(blocks.max(1), table_stride.max(1), geom.block_tokens)
            .map_err(kv_error)?;
        let kv = KvDevice::new(geom).map_err(kv_error)?;
        Ok(DeviceBlockMover { kv, tables })
    }

    /// Adopt an already-built arena and table set (the node path builds these once
    /// and shares them with the decode step).
    pub fn from_device(kv: KvDevice, tables: KvTables) -> Result<Self> {
        if CaptureGuard::active() {
            return Err(capture_move_refusal());
        }
        Ok(DeviceBlockMover { kv, tables })
    }

    /// Attach a request's block table to the device arena.
    pub fn attach_request(&mut self, table: &[u32]) -> Result<u32> {
        if CaptureGuard::active() {
            return Err(capture_move_refusal());
        }
        let req = self.tables.attach(table).map_err(kv_error)?;
        self.kv.attach_request(table).map_err(kv_error)?;
        Ok(req)
    }

    /// The arena geometry.
    pub fn geometry(&self) -> &KvGeometry {
        self.kv.geometry()
    }
}

impl BlockMover for DeviceBlockMover {
    fn physical_blocks(&self, req: u32, logical: &[u32]) -> Result<Vec<u32>> {
        if CaptureGuard::active() {
            return Err(capture_move_refusal());
        }
        self.tables.spill_list(req, logical).map_err(kv_error)
    }

    fn spill_blocks(&mut self, req: u32, logical: &[u32]) -> Result<Vec<Vec<u8>>> {
        if CaptureGuard::active() {
            return Err(capture_move_refusal());
        }
        self.kv.spill_blocks(req, logical).map_err(kv_error)
    }

    fn fill_blocks(&mut self, req: u32, logical: &[u32], payloads: &[Vec<u8>]) -> Result<()> {
        if CaptureGuard::active() {
            return Err(capture_move_refusal());
        }
        self.kv.fill_blocks(req, logical, payloads).map_err(kv_error)
    }
}

/// The named line the tier lane parses for the device mover (observation only).
pub fn mover_named_line() -> String {
    "forward-device mover=device-arena whole_block=MLA+indexer-K guards=CaptureGuard+StepWindow"
        .to_string()
}

// ---------------------------------------------------------------------------
// The eager driver
// ---------------------------------------------------------------------------

/// The resident rope table set: the cos/sin tables of the resident device set
/// (the device entries take them as `&DeviceBuf`, so they cannot be re-uploaded
/// per layer).
pub struct RopeResidency {
    cos: DeviceBuf,
    sin: DeviceBuf,
    chunks: u32,
}

impl RopeResidency {
    /// Allocate and fill the resident rope tables.
    ///
    /// `chunks` chunks of [`ROPE_CHUNK`] positions are materialised from the model's
    /// [`rope::RopeTable`], so the table derivation stays in the kernel crate.
    pub fn alloc(chunks: u32, pinned: bool) -> Result<Self> {
        if chunks == 0 {
            return Err(Error::new(
                "forward-device: the rope residency needs at least one chunk",
            ));
        }
        let chunk_bytes = (ROPE_CHUNK as usize) * (ROPE_DIM as usize) * 4;
        let total = chunk_bytes
            .checked_mul(chunks as usize)
            .ok_or_else(|| Error::new("forward-device: rope table size overflows"))?;
        let alloc = |what: &str| -> Result<DeviceBuf> {
            if pinned {
                DeviceBuf::alloc_pinned(total).map_err(|e| {
                    Error::new(format!("forward-device: rope {what} alloc failed: {e}"))
                })
            } else {
                DeviceBuf::alloc(total).map_err(|e| {
                    Error::new(format!("forward-device: rope {what} alloc failed: {e}"))
                })
            }
        };
        let mut cos = alloc("cos")?;
        let mut sin = alloc("sin")?;
        let table = rope::RopeTable::model().map_err(kernel)?;
        for chunk in 0..chunks {
            let positions: Vec<u32> = (0..ROPE_CHUNK).map(|p| chunk * ROPE_CHUNK + p).collect();
            let (c, s) = table.cos_sin(&positions).map_err(kernel)?;
            let cb: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
            let sb: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
            let off = chunk as usize * chunk_bytes;
            cos.write(off, &cb)
                .map_err(|e| Error::new(format!("forward-device: rope cos upload failed: {e}")))?;
            sin.write(off, &sb)
                .map_err(|e| Error::new(format!("forward-device: rope sin upload failed: {e}")))?;
        }
        Ok(RopeResidency { cos, sin, chunks })
    }

    pub fn cos(&self) -> &DeviceBuf {
        &self.cos
    }

    pub fn sin(&self) -> &DeviceBuf {
        &self.sin
    }

    pub fn bytes(&self) -> u64 {
        self.cos.bytes() as u64 + self.sin.bytes() as u64
    }

    pub fn chunks(&self) -> u32 {
        self.chunks
    }
}

/// The paged KV arena the trunk's `kv_write` step writes into (the MLA
/// row never goes to a private buffer).
///
/// The 16-byte parameter slot carries `(request, position, valid_len)`, so the write's
/// address travels as device data exactly as in the E4 captured step; the arena is the
/// same [`KvDevice`] the tiering path moves whole blocks in and out of.
enum KvBacking {
    Plain(Box<KvDevice>),
    Ranked(Box<RankArena<KvDevice>>),
}

impl std::ops::Deref for KvBacking {
    type Target = KvDevice;
    fn deref(&self) -> &KvDevice {
        match self { Self::Plain(dev) => dev, Self::Ranked(arena) => arena.device() }
    }
}

struct KvArena {
    dev: KvBacking,
    request: u32,
    params: DeviceBuf,
    params_owner:Option<std::sync::Arc<std::sync::Mutex<DeviceBuf>>>,
    dtype: KvDtype,
    position: u32,
    /// `max_tokens` of the config the arena was installed from: the highest staged
    /// position plus one. [`EagerForwardDevice::stage_prompt_position`] bounds its write
    /// against this, never against the first block's width.
    max_tokens: u32,
    /// The model's full-layer set (`KvConfig::full_layers`): the indexer's cache is
    /// addressed by the **full-layer position**, so the eager body maps a trunk layer to
    /// its index here. A layer absent from this list is shared and reuses the carry.
    full_layers: Vec<u16>,
}

/// The eight-card sharded routed-expert context installed on the eager trunk
/// ([`EagerForwardDevice::install_moe_shard`]).
///
/// The context owns the per-card owned-expert compute (`OwnedExpertCompute`: one
/// stream plus one scratch set per card, and the tensor source for the real
/// per-layer weights) and the per-layer [`MoeShardReport`]s. The per-layer
/// four-slot buffers are layer-scoped by default. The opt-in reusable round owns
/// capacity for every possible top-k receiver distribution; each layer replaces
/// routing metadata after the previous round has completed.
struct MoeShardState {
    cards: u32,
    hidden: u32,
    inter: u32,
    compute: ExpertExecutor,
    round: Option<MoeShardDevice>,
    reuse_round: bool,
    round_allocations: u64,
    round_reuses: u64,
    layers: Vec<MoeShardReport>,
}

impl MoeShardState {
    /// The arm witness of the sharded expert compute (see
    /// [`ExpertExecutor::gemm_witness_line`]).
    fn gemm_witness_line(&self) -> String {
        format!("{} round_allocations={} round_reuses={}", self.compute.gemm_witness_line(), self.round_allocations, self.round_reuses)
    }
}

// ---------------------------------------------------------------------------
// Phase-level timing (observation only, `judge=none`)
// ---------------------------------------------------------------------------
//
// The 2026-09-29 report: real-machine wall time is dominated by the host pegging
// one core while the device sits idle. The `glm53f-phase-time` lines below split a
// pass into the phases the report names -- the host staging read/widen, the H2D
// copy, the device body, the D2H observation readback and the host judge -- and
// carry a CPU-side `cores_busy` reading measured from `/proc/self/stat` deltas.
// Nothing here gates: no threshold, no verdict, `judge=none`.

/// One phase of the eager device forward. The `glm53f-phase-time` line names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Host staging: the checkpoint read plus the host widen/dequant of one layer.
    Host,
    /// H2D: queueing the staged bytes into the streamed arena on the copy stream.
    H2d,
    /// Device: launching the layer's kernels, plus the end-of-pass stream drain.
    Device,
    /// D2H: the per-layer observation readback of the hidden row.
    D2h,
    /// Judge: the host-side amax/drift comparison of one observation.
    Judge,
}

impl Phase {
    /// The line's `phase=`/`kind=` token.
    pub fn name(self) -> &'static str {
        match self {
            Phase::Host => "host",
            Phase::H2d => "h2d",
            Phase::Device => "device",
            Phase::D2h => "d2h",
            Phase::Judge => "judge",
        }
    }

    /// Every phase, in report order.
    pub fn all() -> [Phase; 5] {
        [
            Phase::Host,
            Phase::H2d,
            Phase::Device,
            Phase::D2h,
            Phase::Judge,
        ]
    }

    fn index(self) -> usize {
        match self {
            Phase::Host => 0,
            Phase::H2d => 1,
            Phase::Device => 2,
            Phase::D2h => 3,
            Phase::Judge => 4,
        }
    }
}

/// Accumulated wall time, process CPU time and call count of one phase.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PhaseTime {
    pub wall_ns: u128,
    pub cpu_ns: u128,
    pub calls: u64,
}

impl PhaseTime {
    /// The CPU-side observation: process CPU nanoseconds consumed per wall
    /// nanosecond of this phase. `1.0` is one core fully pegged; a value above
    /// `1.0` means more than one thread was busy during the phase.
    pub fn cores_busy(&self) -> f64 {
        if self.wall_ns == 0 {
            0.0
        } else {
            self.cpu_ns as f64 / self.wall_ns as f64
        }
    }

    pub fn wall_ms(&self) -> f64 {
        self.wall_ns as f64 / 1e6
    }
}

/// The start mark of one phase-timed section.
#[derive(Debug, Clone, Copy)]
struct PhaseClock {
    t0: std::time::Instant,
    cpu0: Option<u128>,
}

/// The phase ledger of one pass. Observation only: every number is a wall/CPU
/// reading of this process, never a threshold.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PhaseLedger {
    times: [PhaseTime; 5],
    pass_wall_ns: u128,
    pass_cpu_ns: u128,
    device_drain_ns: u128,
    /// How many layer transfers were submitted one layer ahead of the compute
    /// that consumes them (the double-buffered prefetch).
    pub prefetch_hits: u64,
    /// How many transfers had to stay in order because the next layer would have
    /// landed in the window the current layer is still computing from.
    pub prefetch_skips: u64,
    /// The streamed arena window count the pass ran with.
    pub windows: usize,
    /// The ordered stage/compute ops this pass drove (the schedule it followed).
    pub stage_ops: Vec<StageOp>,
}

impl PhaseLedger {
    fn start(&self) -> PhaseClock {
        PhaseClock {
            t0: std::time::Instant::now(),
            cpu0: process_cpu_ns(),
        }
    }

    fn stop(&mut self, clock: PhaseClock, phase: Phase) {
        let wall = clock.t0.elapsed().as_nanos();
        let cpu = match (clock.cpu0, process_cpu_ns()) {
            (Some(a), Some(b)) => b.saturating_sub(a),
            _ => 0,
        };
        self.add(phase, wall, cpu);
    }

    /// Add one externally measured phase window.
    pub fn add(&mut self, phase: Phase, wall_ns: u128, cpu_ns: u128) {
        let t = &mut self.times[phase.index()];
        t.wall_ns = t.wall_ns.saturating_add(wall_ns);
        t.cpu_ns = t.cpu_ns.saturating_add(cpu_ns);
        t.calls += 1;
    }

    pub fn time(&self, phase: Phase) -> PhaseTime {
        self.times[phase.index()]
    }

    pub fn pass_wall_ms(&self) -> f64 {
        self.pass_wall_ns as f64 / 1e6
    }

    pub fn device_drain_ms(&self) -> f64 {
        self.device_drain_ns as f64 / 1e6
    }

    /// True when this pass pre-submitted a layer transfer ahead of the compute
    /// that consumes it (the overlap structure the report asks for).
    pub fn prefetched(&self) -> bool {
        self.prefetch_hits > 0
    }

    /// The host-stall estimate: host wall time the device had to wait on.
    ///
    /// The estimate is deliberately conservative and named as one. With the
    /// double-buffered prefetch, a transfer submitted ahead of the layer that is
    /// computing is hidden behind that layer's device body, so up to
    /// `min(host, device)` of the staging leaves the critical path; without it,
    /// none does. The per-layer synchronous D2H observation is charged in full,
    /// because a readback fences the compute stream and the device is idle for
    /// its whole host round trip.
    pub fn host_stall_ns(&self) -> u128 {
        let host = self.time(Phase::Host).wall_ns;
        let device = self.time(Phase::Device).wall_ns;
        let hidden = if self.prefetched() {
            host.min(device)
        } else {
            0
        };
        host.saturating_sub(hidden) + self.time(Phase::D2h).wall_ns
    }

    /// The stall estimate as a fraction of the pass wall time, clamped to `0..=1`.
    pub fn host_stall_fraction(&self) -> f64 {
        if self.pass_wall_ns == 0 {
            0.0
        } else {
            (self.host_stall_ns() as f64 / self.pass_wall_ns as f64).clamp(0.0, 1.0)
        }
    }

    /// One `glm53f-phase-time detail=phase=...` observation line.
    pub fn line(&self, phase: Phase) -> String {
        let t = self.time(phase);
        format!(
            "glm53f-phase-time detail=phase={} kind={} wall_ms={:.3} cores_busy={:.3} \
             calls={} judge=none",
            phase.name(),
            phase.name(),
            t.wall_ms(),
            t.cores_busy(),
            t.calls
        )
    }

    /// Every phase line, in report order.
    pub fn lines(&self) -> Vec<String> {
        Phase::all().iter().map(|p| self.line(*p)).collect()
    }

    /// The single-process `pass_cores_busy` reading: this process's pass CPU
    /// nanoseconds per pass wall nanosecond. It is the value the timing lanes of
    /// B2/B3/B4 carry, and it stays `judge=none` -- a single process cannot prove
    /// a **process-group** split, which only the process-group aggregate can judge.
    pub fn pass_cores_busy(&self) -> f64 {
        if self.pass_wall_ns == 0 {
            0.0
        } else {
            self.pass_cpu_ns as f64 / self.pass_wall_ns as f64
        }
    }

    /// The summary line: the phase split, the stall estimate and its fraction,
    /// plus the prefetch/window structure the split was produced under.
    ///
    /// Observation only (`judge=none`, this process's own `pass_cores_busy`). The
    /// judged process-group form is [`Self::summary_line_judged`].
    pub fn summary_line(&self) -> String {
        self.summary_line_judged(self.pass_cores_busy(), "none")
    }

    /// [`Self::summary_line`] with an explicit `pass_cores_busy` reading and
    /// `judge=` token.
    ///
    /// The process-group aggregate is measured by the
    /// launcher (over `LauncherRun::pids()` / the per-rank printed rows), so it
    /// cannot be known inside one rank's process; the launcher renders the
    /// judged summary line through this entry point with the group reading and
    /// `judge=parallel`/`judge=serial`. The single-process path passes its own
    /// reading and `judge=none`, so nothing it prints changes.
    pub fn summary_line_judged(&self, cores_busy: f64, judge: &str) -> String {
        let mut parts = Vec::new();
        for phase in Phase::all() {
            parts.push(format!("{}=ms:{:.3}", phase.name(), self.time(phase).wall_ms()));
        }
        format!(
            "glm53f-phase-time summary {} pass_ms={:.3} device_drain_ms={:.3} host_stall_ms={:.3} \
             stall_fraction={:.4} prefetch_hits={} prefetch_skips={} windows={} \
             pass_cores_busy={:.3} judge={judge}",
            parts.join(" "),
            self.pass_wall_ms(),
            self.device_drain_ms(),
            self.host_stall_ns() as f64 / 1e6,
            self.host_stall_fraction(),
            self.prefetch_hits,
            self.prefetch_skips,
            self.windows,
            cores_busy
        )
    }
}

/// The process CPU nanoseconds consumed so far by **this** process, from
/// `/proc/self/stat` (`utime + stime`). `None` when the file is not readable.
///
/// The two fields are clock ticks; Linux's default `USER_HZ` is 100, which is
/// what this converts with. The reading is a cheap observation (one small file
/// read) and is only ever used to report `cores_busy`, never to gate.
pub fn process_cpu_ns() -> Option<u128> {
    process_cpu_ns_of(std::process::id())
}

/// [`process_cpu_ns`] for an arbitrary pid. The process-group `pass_cores_busy`
/// aggregation reads each rank executor's own
/// `/proc/<pid>/stat` through this, not just the launcher's own.
pub fn process_cpu_ns_of(pid: u32) -> Option<u128> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The comm field is parenthesised and may contain spaces, so parse from the
    // last ')' -- everything before it is pid + comm.
    let after = &stat[stat.rfind(')')? + 1..];
    let fields: Vec<&str> = after.split_whitespace().collect();
    // After the comm field the first token is `state` (field 3), so utime
    // (field 14) is index 11 and stime (field 15) is index 12.
    let utime: u128 = fields.get(11)?.parse().ok()?;
    let stime: u128 = fields.get(12)?.parse().ok()?;
    Some((utime + stime) * 10_000_000)
}

/// Validate one `glm53f-phase-time` line's fields.
///
/// Every named field must be present and sane: a phase line needs `detail=phase=`,
/// `kind=`, `wall_ms=` and `cores_busy=`; the summary needs `pass_ms=`,
/// `host_stall_ms=`, `stall_fraction=`, `prefetch_hits=` and `windows=`. Every
/// line carries a `judge=` token from the closed set `none` / `parallel` /
/// `serial`: a per-phase line is observation only (`judge=none`), and only the
/// summary may carry the process-group judgement B6 wires.
/// A token outside that set is refused, so a threshold smuggled onto the line
/// cannot read as a judge. This is the sandbox check a gate runs over the lines
/// a pass produced -- and over a corrupted line, which it must refuse.
pub fn check_phase_time_line(line: &str) -> Result<()> {
    let refuse = |what: String| {
        Err(Error::new(format!(
            "forward-device: phase-time line {what} (line: {line})"
        )))
    };
    if !line.starts_with("glm53f-phase-time ") {
        return refuse("does not carry the glm53f-phase-time prefix".to_string());
    }
    let field = |key: &str| -> Option<&str> {
        line.split_whitespace().find_map(|t| t.strip_prefix(key))
    };
    // The judge token is the **last** `judge=` token: one phase is itself named
    // `judge` and renders `judge=ms:<wall>`, so the first match is not the token.
    let judge = match line
        .split_whitespace()
        .last()
        .and_then(|t| t.strip_prefix("judge="))
    {
        Some(j) => j,
        None => return refuse("is missing judge= (none/parallel/serial)".to_string()),
    };
    if !matches!(judge, "none" | "parallel" | "serial") {
        return refuse(format!("carries an unknown judge token judge={judge}"));
    }
    let parse = |key: &str| -> Result<f64> {
        let raw = field(key)
            .ok_or_else(|| Error::new(format!("forward-device: phase-time line has no {key}")))?;
        raw.parse::<f64>().map_err(|_| {
            Error::new(format!(
                "forward-device: phase-time line field {key}{raw} is not a number"
            ))
        })
    };
    if field("detail=phase=").is_some() {
        if judge != "none" {
            return refuse(format!(
                "is a per-phase line but carries judge={judge}; only the summary is judged"
            ));
        }
        for key in ["kind=", "wall_ms=", "cores_busy="] {
            if field(key).is_none() {
                return refuse(format!("has no {key} field"));
            }
        }
        let wall = parse("wall_ms=")?;
        if !(wall.is_finite() && wall >= 0.0) {
            return refuse(format!("has a non-finite or negative wall_ms={wall}"));
        }
        let cores = parse("cores_busy=")?;
        if !(cores.is_finite() && cores >= 0.0) {
            return refuse(format!("has a non-finite or negative cores_busy={cores}"));
        }
    } else if line.contains("summary ") {
        for key in [
            "pass_ms=",
            "host_stall_ms=",
            "stall_fraction=",
            "prefetch_hits=",
            "windows=",
        ] {
            if field(key).is_none() {
                return refuse(format!("has no {key} field"));
            }
        }
        let pass = parse("pass_ms=")?;
        if !(pass.is_finite() && pass >= 0.0) {
            return refuse(format!("has a non-finite or negative pass_ms={pass}"));
        }
        let frac = parse("stall_fraction=")?;
        if !(frac.is_finite() && (0.0..=1.0).contains(&frac)) {
            return refuse(format!("has a stall_fraction={frac} outside 0..=1"));
        }
    } else {
        return refuse("is neither a phase line nor a summary line".to_string());
    }
    Ok(())
}

/// One op of the pass's transfer/compute schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageOp {
    /// The host read plus the H2D submit of one streamed layer.
    Stage(u16),
    /// The ledger hold, the device body, the observation and the release of one
    /// layer (dense and streamed alike).
    Compute(u16),
}

/// The ordered stage/compute schedule of one pass.
///
/// With a single window the schedule is exactly `Stage(i), Compute(i)` per layer:
/// the arena holds one layer, so a transfer cannot be submitted before the
/// previous layer's compute finished reading the same bytes. With two windows
/// (`windows >= 2`) a transfer whose window differs from the current layer's is
/// submitted **before** that layer's compute, so its H2D copy overlaps the device
/// body instead of serialising in front of it. The window test is the exact
/// safety condition: a transfer landing in the window the current layer computes
/// from is never prefetched, it is skipped and stays in order.
pub fn stage_schedule(layers: &[LayerTransfer], windows: usize) -> Vec<StageOp> {
    let n = layers.len();
    let prefetch = windows >= 2;
    let window_of = |i: usize| if windows <= 1 { 0 } else { i % windows };
    let mut staged = vec![false; n];
    let mut out = Vec::with_capacity(n * 2);
    let next_streamed = |from: usize| -> Option<usize> {
        (from..n).find(|&j| layers[j].window_bytes > 0)
    };
    for i in 0..n {
        if !staged[i] && layers[i].window_bytes > 0 {
            out.push(StageOp::Stage(layers[i].layer));
            staged[i] = true;
        }
        if prefetch && layers[i].window_bytes > 0 {
            if let Some(j) = next_streamed(i + 1) {
                if window_of(j) != window_of(i) && !staged[j] {
                    out.push(StageOp::Stage(layers[j].layer));
                    staged[j] = true;
                }
            }
        }
        out.push(StageOp::Compute(layers[i].layer));
    }
    for i in 0..n {
        if !staged[i] && layers[i].window_bytes > 0 {
            out.push(StageOp::Stage(layers[i].layer));
        }
    }
    out
}

/// Host-staging parallelism: how many threads a pure host byte loop is split
/// over.
///
/// This is the helper behind the project rule `ep8_moe::MULTI_CARD_HOST_RULE`:
/// on B200 a test that uses more than one card must do its host work in several
/// processes or threads, or the bottleneck is the host. Every host byte loop of
/// the multi-card lanes goes through here (`bytes_for_many`,
/// `parallel_widen_cached_mla_rows`, `stage_keys_parallel`'s worker count); the
/// gate is `scripts/glm53f/phase-time-check.sh` and the `glm53f-host-parallel`
/// path table in `ep8_moe.rs`. `BTreeMap` iteration is not involved; the chunking is over a contiguous
/// slice, so the result is bit-identical to the scalar loop regardless of the
/// count. One chunk per 256 KiB of input, capped at the machine's parallelism
/// and at `MAX_STAGE_THREADS`.
pub const MAX_STAGE_THREADS: usize = 8;

/// The thread count for a pure host byte loop over `bytes`, or `1` when the
/// input is too small for the split to pay for itself.
pub fn stage_threads(bytes: usize) -> usize {
    let by_machine = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let by_size = (bytes / (256 * 1024)).max(1);
    by_machine.min(by_size).clamp(1, MAX_STAGE_THREADS)
}

/// Widen BF16 bytes to f32 with `threads` chunked threads.
///
/// The output is exactly `dequant::bf16_to_f32` on the same little-endian pair
/// order: each chunk writes a disjoint, correctly aligned output range, so the
/// bytes are identical to the scalar loop no matter how the split lands (the
/// last chunk absorbs a remainder). A `raw` whose length is odd is refused by
/// the caller's own length check, exactly as before.
pub fn par_widen_bf16(raw: &[u8], threads: usize) -> Vec<f32> {
    let pairs = raw.len() / 2;
    let mut out = vec![0.0f32; pairs];
    if pairs == 0 {
        return out;
    }
    let threads = threads.max(1).min(pairs);
    if threads == 1 {
        for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
            *o = dequant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
        }
        return out;
    }
    let per = pairs.div_ceil(threads);
    std::thread::scope(|scope| {
        for (t, out_chunk) in out.chunks_mut(per).enumerate() {
            let lo = t * per;
            let raw_chunk = &raw[lo * 2..(lo + out_chunk.len()) * 2];
            scope.spawn(move || {
                for (o, c) in out_chunk.iter_mut().zip(raw_chunk.chunks_exact(2)) {
                    *o = dequant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            });
        }
    });
    out
}

/// The per-projection row bound the hoisted activation-quantiser scratch is sized for.
///
/// Every projection the eager driver serves is **one row**: [`EagerForwardDevice::mlp_device`]
/// passes `rows = 1` to `swiglu_prefix_device` for the dense MLP, the shared expert and each of
/// the `top_k` routed experts, and [`EagerForwardDevice::compute_layer`] passes `1` to every
/// attention projection. One row is therefore the whole demand, and the scratch needs no
/// per-projection growth.
///
/// A future batched path must size the scratch at construction. It must **not** reintroduce a
/// per-projection allocation: before the scratch was hoisted the `mma` arm allocated two buffers
/// per projection, which is the ~600 `cudaMalloc`/`cudaFree` device-quiesce pairs per pass that
/// the two hung `GLM53F_W8A8_GEMM=1` lanes had. A call above this bound is
/// a named refusal in [`EagerForwardDevice::w8a8_quantised_device`], never a silent
/// `cudaMalloc`.
pub const W8A8_SCRATCH_ROWS: u32 = 1;

/// The activation-quantiser scratch one projection needs: `rows * in_dim` e4m3 bytes plus
/// `rows * ceil(in_dim / 128)` f32 `1x128` scales.
///
/// These are exactly the two lengths the projection path passed to `DeviceBuf::alloc` before
/// the buffers were hoisted out of it, so hoisting them changes no launch
/// and no byte layout -- it only moves the two allocations out of the projection path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W8a8ScratchNeed {
    /// e4m3 activation bytes: one byte per element of the `rows x in_dim` activation.
    pub elems: usize,
    /// f32 `1x128` scale bytes: four bytes per 128-column group.
    pub scale_bytes: usize,
}

impl W8a8ScratchNeed {
    /// The need of quantising one `rows x in_dim` activation with the `1x128` block layout.
    pub fn for_projection(rows: u32, in_dim: u32) -> Result<Self> {
        let groups = glm53f_kernels::fp8_layout::act_groups(in_dim).map_err(|e| {
            Error::new(format!(
                "p6w1: K is not a multiple of the 128 block (in_dim={in_dim}: {e}; the activation \
                 quantiser's 1x128 groups cannot tile it)"
            ))
        })?;
        Ok(Self {
            elems: rows as usize * in_dim as usize,
            scale_bytes: rows as usize * groups as usize * 4,
        })
    }

    /// The need that bounds **every** projection the eager driver can be handed, derived from
    /// the loader's own shape index rather than from a model literal.
    ///
    /// [`ShapeIndex::hidden_width`] is the widest `in_dim` in the index -- the documented
    /// "widest entry argument", larger than the hidden width because the MLP's `down_proj`
    /// takes `intermediate_size` -- and every projection weight the driver serves is one of
    /// those entries, so rounding it up to the quantiser's 128-column block bounds all of
    /// them. The row factor is [`W8A8_SCRATCH_ROWS`].
    pub fn for_index(shapes: &ShapeIndex) -> Self {
        let block = glm53f_kernels::fp8_layout::FP8_BLOCK;
        let width = shapes.hidden_width().div_ceil(block) * block;
        let rows = W8A8_SCRATCH_ROWS;
        Self {
            elems: rows as usize * width as usize,
            scale_bytes: rows as usize * (width / block) as usize * 4,
        }
    }

    /// Whether `self` can hold everything `other` needs.
    pub fn covers(self, other: Self) -> bool {
        self.elems >= other.elems && self.scale_bytes >= other.scale_bytes
    }

    /// The two buffers' total bytes (the device-memory item's figure).
    pub const fn bytes(self) -> u64 {
        (self.elems + self.scale_bytes) as u64
    }
}

/// The activation-quantiser scratch, hoisted out of the per-projection path (Fix A, ledger
/// #213).
///
/// Before this type existed [`EagerForwardDevice::w8a8_quantised_device`] called
/// `DeviceBuf::alloc` twice per projection -- `cudaMalloc`, and the `cudaFree` its `Drop`
/// performs (`glm53f-kernels/src/host.rs:296`, `:499`). Both are device-wide quiesce points, and
/// the `mma` arm took that pair ~600 times per pass **inside a layer body** that runs on a
/// non-blocking compute stream overlapped with the copy stream by event fences. Allocating the
/// pair once, outside every layer body, removes all of them.
///
/// The pair is allocated on the **first** `mma`-arm projection rather than at construction for
/// one reason: a lane that never takes that arm (the default `f32` path, and the scalar arm)
/// must keep spending zero extra device bytes, so `G-P6-1.1`'s "the switch-off path is the
/// pre-w8a8 path" stays true of the device-memory account as well as of the numbers.
struct W8a8Scratch {
    /// The e4m3 activation bytes (`rows * in_dim`, one byte per element).
    q: DeviceBuf,
    /// The f32 `1x128` scales (`rows * in_dim / 128`, four bytes each).
    s: DeviceBuf,
    /// What `q`/`s` were sized for; a projection above it is a named refusal.
    need: W8a8ScratchNeed,
}

impl W8a8Scratch {
    /// The one allocation **site** of the whole process for this arm: the `q`/`s` pair.
    fn alloc(need: W8a8ScratchNeed) -> Result<Self> {
        let q = DeviceBuf::alloc(need.elems).map_err(host_error)?;
        let s = DeviceBuf::alloc(need.scale_bytes).map_err(host_error)?;
        Ok(Self { q, s, need })
    }
}

/// The scalar arm's dequantised f32 activation, hoisted out of the per-projection path.
///
/// The scalar arm dequantises on the host (the unchanged Plain grouped GEMM takes an f32
/// activation), so the dequantised tensor needs a device home. It used to get a fresh one per
/// projection from `upload_f32`: a `cudaMalloc`, the H2D, and then the `cudaFree` its `Drop`
/// performs -- **while the GEMM the bytes were for had only been launched**, not completed. The
/// GEMM's input lifetime therefore rested on `cudaFree` quiescing a non-blocking stream, an
/// assumption this tree has never measured, and the per-projection alloc/free pair is the same
/// shape the hoisted scratch removed from the `mma` arm (two lanes hung on it). One buffer owned by
/// the driver removes the question entirely:
///
///   * the write is [`DeviceBuf::write`], which queues its H2D copy on the per-thread default
///     stream and `cudaStreamSynchronize`s that stream
///     (`glm53f-kernels/src/host.rs:405-437`, `:819-827`), so the bytes are in device memory
///     before the call returns -- the upload is host-synchronous, not speculative;
///   * it runs **after** the scalar bridge's [`sync_kernel_writes`] fence, and that fence drains
///     the pass stream past the projection's quantiser launch, which the pass stream ordered
///     after the *previous* projection's GEMM. So the next projection's write cannot overwrite
///     an activation a still-running GEMM is reading;
///   * the GEMM that follows is launched on the pass stream after the write returned, and the
///     buffer is never freed while the driver lives.
///
/// It is installed on the first scalar-arm projection only: the default `f32` lane and the
/// `mma` arm (which never dequantises on the host) keep [`EagerForwardDevice::w8a8_act`] at
/// `None` and spend no extra device bytes.
struct W8a8ActScratch {
    /// `rows * in_dim` f32: one per e4m3 element of [`W8a8Scratch`]'s `q`.
    act: DeviceBuf,
}

impl W8a8ActScratch {
    /// The scalar arm's one allocation, sized by the same rule as the quantiser scratch.
    fn alloc(need: W8a8ScratchNeed) -> Result<Self> {
        let act = DeviceBuf::alloc(need.elems * 4).map_err(host_error)?;
        Ok(Self { act })
    }

    /// Write one projection's dequantised activation and lend it to the GEMM.
    ///
    /// `bytes` is the little-endian f32 tensor [`crate::w8a8::scalar_activation_bytes`]
    /// produced from the read-back `q`/`s`, so the GEMM receives exactly the tensor the host
    /// bridge judges. The returned buffer is a **non-owning view**
    /// ([`DeviceBuf::from_dev_ptr`]): the storage belongs to the driver and is reused by the
    /// next projection, which is safe for the reasons the type documents (that projection's
    /// write follows this projection's GEMM on the pass stream).
    fn write_activation(&mut self, bytes: &[u8], rows: u32, cols: u32) -> Result<DeviceBuf> {
        let need = rows as usize * cols as usize * 4;
        if bytes.len() < need {
            return Err(Error::new(format!(
                "p6w1: the dequantised activation is {} B, the {rows}x{cols} projection needs \
                 {need} B",
                bytes.len()
            )));
        }
        if self.act.bytes() < need {
            return Err(Error::new(format!(
                "p6w1: the scalar arm's f32 activation buffer holds {} B but this {rows}x{cols} \
                 projection needs {need} B (sized once from the loader's widest in_dim x \
                 {W8A8_SCRATCH_ROWS} row(s), never grown with a per-projection cudaMalloc)",
                self.act.bytes()
            )));
        }
        self.act.write(0, &bytes[..need]).map_err(|e| {
            Error::new(format!(
                "forward-device: the w8a8 dequantised activation write failed: {e}"
            ))
        })?;
        Ok(DeviceBuf::from_dev_ptr(self.act.ptr().cast_mut(), need))
    }
}

/// Debug-only layer digest hook (`digest` feature); expands to nothing otherwise.
macro_rules! capacity_digest {
    ($stream:expr, $layer:expr, $point:expr, $buf:expr, $bytes:expr, $rows:expr) => {{
        #[cfg(feature = "digest")]
        crate::forward_device::capacity_digest::record($stream, $layer, $point, $buf, $bytes, $rows)?;
    }};
}

#[cfg(feature = "digest")]
#[path = "capacity_digest.rs"]
pub(crate) mod capacity_digest;

#[path = "capacity_forward.rs"]
pub mod capacity;

#[path = "capacity_worker.rs"]
pub mod capacity_worker;

#[path = "capacity_l2.rs"]
pub(crate) mod capacity_l2;

#[path = "capacity_sampler.rs"]
pub(crate) mod capacity_sampler;

#[path = "capacity_requests.rs"]
pub(crate) mod capacity_requests;

#[path = "capacity_nn.rs"]
pub(crate) mod capacity_nn;

#[path = "r5_native_indexer.rs"]
mod r5_native_indexer;
#[path = "r5_sglang_indexer_k.rs"]
mod r5_sglang_indexer_k;

#[path = "r5_native_qkv_norm.rs"]
mod r5_native_qkv_norm;

#[path = "r5_native_head.rs"]
pub(crate) mod r5_native_head;

#[path = "r5_native_router.rs"]
mod r5_native_router;

#[path = "r6_mlp_output.rs"]
mod r6_mlp_output;

#[path = "r5_native_decode_graph.rs"]
mod r5_native_decode_graph;

/// The eager full device forward driver.
pub struct EagerForwardDevice {
    // Native graphs drain before every actual allocation, cache, peer and Frame.
    r5_decode_graphs: Option<r5_native_decode_graph::Pair>,
    r5_graph_io: Option<r5_native_decode_graph::Io>,
    r4_layer_graph:Option<crate::r4_layer_graph::Backend>,
    r4_layer_graph_config:Option<crate::r4_layer_graph::Config>,
    r5_native_mla: Option<crate::r5_native_mla::Runtime>,
    r5_native_indexer: Option<r5_native_indexer::Runtime>,
    r5_sglang_indexer_k: Option<r5_sglang_indexer_k::Runtime>,
    r5_bf16_direct: bool,
    r6_bf16_mlp_input: bool,
    r6_bf16_qkv_input: bool,
    r5_bf16_value_direct: bool,
    r7_bf16_rope_chain: bool,
    r7_fused_rope_frame: bool,
    r7_bf16_value_chain: bool,
    r7_shared_early_fork: bool,
    r5_native_dense: Option<crate::r5_native_dense::Runtime>,
    r5_native_qkv_norm: Option<r5_native_qkv_norm::Runtime>,
    r5_native_head: Option<r5_native_head::Runtime>,
    r5_native_router: Option<r5_native_router::Runtime>,
    r6_mlp_output: Option<r6_mlp_output::Runtime>,
    r5_native_moe: Option<crate::r5_native_moe::Runtime>,
    r5_native_prefill: BTreeMap<usize, r4_prefill_trunk::Prepared>,
    r4_layer_graph_values:Option<crate::r4_layer_graph_frame::Frame>,
    r4_layer_graph_guard_images:Vec<serde_json::Value>,
    // Context drains before actual callers, resident weights and workspaces drop.
    r4_router: Option<crate::r4_router::Backend>,
    r4_router_requested: bool,
    all_selected_order: indexer::AllSelectedOrder,
    plan: ResidencyPlan,
    shapes: ShapeIndex,
    cfg: ForwardDeviceConfig,
    transfer: ForwardTransferPlan,
    resident: WeightArena,
    streamed: WeightArena,
    ring: UploadRing,
    rope: RopeResidency,
    ledger: ResidencyLedger,
    held_bytes: u64,
    peak_held_bytes: u64,
    peak_ledger: Option<ResidencyLedger>,
    trace: Vec<LayerTrace>,
    /// The final `lm_head` output of the pass, when the head ran. This is the
    /// **device logits** buffer the E8 evidence line fingerprints:
    /// it is read back to the host for the greedy argmax and the FNV-1a 64 digest,
    /// and it is `None` until a head layer actually produced it.
    logits: Option<DeviceBuf>,
    logits_rows: u32,
    r5_greedy: Option<glm53f_kernels::glm53f::r5_greedy::Workspace>,
    r5_greedy_forward: Option<u64>,
    r5_greedy_enabled: bool,
    r5_greedy_delivered: std::cell::Cell<Option<u64>>,
    r5_feedback_step: bool,
    /// The running hidden state of the head chain (embedding -> `model.norm` -> head). It is
    /// `None` until the embedding step ran; the trunk chain, once wired, will read and
    /// write this same buffer layer by layer.
    hidden: Option<DeviceBuf>,
    /// The token the next pass embeds, staged by
    /// [`EagerForwardDevice::stage_prompt_position`]. `None` keeps the configured
    /// single-token default (`cfg.prompt_ids.last()`).
    pending_token: Option<u32>,
    /// The token whose embedding row [`Self::hidden`] currently holds: the embedding
    /// cache key, so a staged position with a new token always rebuilds the row.
    embedded_token: Option<u32>,
    /// The host reference rows installed by [`EagerForwardDevice::set_layer_reference`],
    /// keyed by trunk layer id (observation only; never a gate).
    reference: BTreeMap<u16, Vec<f32>>,
    /// The per-layer drift observations recorded this pass (`layer_drift`).
    drifts: Vec<LayerDrift>,
    /// The device-only per-layer magnitude observations, when no host row was available.
    amax_lines: Vec<String>,
    /// The paged KV arena the trunk's `kv_write` step writes into, once installed
    /// ([`EagerForwardDevice::install_kv_arena`]).
    kv: Option<KvArena>,
    /// The indexer-cache pin installed for the duration of one
    /// [`EagerForwardDevice::compute_layer_with_indexer_cache`] call. `None` keeps the
    /// trunk body's own predicate (`trunk_index_carry_role`) untouched.
    indexer_cache_pin: Option<IndexerCachePin>,
    /// The full layer's indexer top-k carry of the **current** forward pass (the device
    /// twin of `graph.rs::TopkChain`): a full layer publishes its selection, the shared
    /// layers that follow reuse it. Reset at the start of every pass, so a shared layer
    /// reached without a live set is a named refusal rather than a stale read.
    index_carry: Option<(u16, DeviceBuf)>,
    /// The provenance stamp of [`Self::index_carry`]: the forward and the rank
    /// that published it. The shared layers that follow check it through
    /// `dp_attn::check_stamp`, so a set carried across a forward or a rank is a
    /// named refusal rather than a silently reused index set.
    index_carry_stamp: Option<TopkStamp>,
    /// The DP-attention request -> rank ownership table the device KV reads are
    /// gated on. It starts as a one-card table, where every request is rank 0's,
    /// so the single-card path has no foreign rank to refuse; a multi-card caller
    /// replaces it with [`Self::install_ownership`].
    ownership: ReqOwnership,
    /// This rank, as [`Self::ownership`] sees it.
    my_rank: u8,
    /// Attention stages this driver admitted through the ownership gate since the
    /// multi-card table was installed. It is the run's own witness that the
    /// attention half was actually gated rather than merely described; it is reset
    /// by [`Self::install_ownership`], so it counts only stages run under the
    /// installed table.
    attention_gated_steps: u64,
    /// The per-rank placement half's witnesses (attention-scope witnesses 3-4),
    /// installed from a rank's [`RankArena`] once the launcher assembles one. The
    /// single-card path and today's multi-card eager path hold no per-rank arena,
    /// so this is `None` and the attention scope stays `replicated` -- the
    /// truthful value, never a claim the numbers contradict.
    placement: Option<PlacementWitness>,
    /// Monotone forward counter; it is the `forward_id` of every stamp this
    /// driver publishes.
    forward_id: u64,
    /// The widened f32 norm weights, keyed by their arena slot name. Every checkpoint
    /// norm weight is BF16 (`TensorRole::Bf16Norm`) while `rms_norm_device` requires
    /// exactly `width` f32 values, so each is widened once, on the host, from the arena's
    /// own bytes and kept here for the rest of the process (the cache is **not** reset per
    /// pass: the arena's bytes do not change, so neither does the widening).
    norm_widen: BTreeMap<String, DeviceBuf>,
    r2_weight_views: RefCell<Option<crate::r2_views::ViewCache<DeviceBuf>>>,
    r2_poisoned: Cell<bool>,
    r2_source_exposed: Cell<bool>,
    r2_history_budget: u64,
    r2_history: RefCell<Option<crate::r2_history::HistoryPool>>,
    /// The total bytes of [`Self::norm_widen`]: extra device allocations **outside** the
    /// residency arena and its ledger. Printed in [`Self::named_line`] so the extra is
    /// accounted for by name rather than silently assumed away.
    widen_bytes: u64,
    /// The eight-card sharded routed-expert context. `None` keeps the single-card
    /// local walk of [`Self::mlp_device`] byte-identical (the reference path).
    moe_shard: Option<MoeShardState>,
    dp8_moe: Option<crate::dp8_moe::Dp8MoePeer>,
    r4_route_producer:Option<crate::r4_route_producer::Producer>,
    r3_request: Option<crate::r3_request::RequestLedger>,
    // Retire the real reserved claim before the original pool.
    r4_attention_rope_frame:Option<crate::r4_attention_rope_frame::Frame>,
    r3_workspace: RefCell<Option<crate::r3_workspace::Workspace>>,
    /// Capture each layer's hidden row during the next pass
    /// ([`Self::capture_layer_rows`]). It is the input the 1-vs-8 per-layer
    /// comparison needs and it is off unless a caller asks for it.
    capture_rows: bool,
    captured_rows: Vec<(u16, Vec<f32>)>,
    /// The per-layer observation readback opt-in (default off: one batched
    /// observation per pass, at the last trunk layer).
    per_layer_obs: bool,
    /// Measurement-only omission of the final hidden payload, retaining its fence.
    r4_omit_final_observation: bool,
    r4_history: r4_device_history::State,
    r4_dense_requested: bool,
    r4_dense_ready: bool,
    r4_dense3_ready: bool,
    r4_dense_batch_ready: bool,
    r4_prefill: Option<r4_prefill_trunk::Prepared>,
    r4_short_indexer_enabled: bool,
    r4_short_indexer_calls: u64,
    r4_decode_param_view: bool,
    r4_decode_param_view_calls: u64,
    /// The phase-level timing of the last [`EagerForwardDevice::run`] pass. It is
    /// observation only (`judge=none`) and is reset at the start of every pass.
    phase: PhaseLedger,
    /// The layers whose streamed window was staged **on demand** by
    /// [`EagerForwardDevice::stage_layer_window`], with the window's byte length. It is
    /// what makes a second staging of the same layer a named refusal: the layer has
    /// exactly one streamed weight source (the plan's `LayerPlan.streamed` window), so a
    /// duplicate staging path cannot be added silently.
    staged_windows: BTreeMap<u16, u64>,
    /// The cross-step routed-expert cache. `None` keeps the whole-window staging
    /// (the reference path); `Some` stages only the router's selected experts and keeps
    /// a bounded LRU across decode steps ([`crate::expert_cache::ExpertWindowCache`]).
    expert_cache: Option<ExpertWindowCache>,
    /// Per-cache-set completion events: before a set is overwritten, the copy stream
    /// waits for the compute that last read it. Keyed by cache set, not by layer.
    lazy_events: BTreeMap<usize, Event>,
    /// Bytes staged by the lazy path for each layer in the current pass (trace only).
    lazy_layer_bytes: BTreeMap<u16, u64>,
    /// Experts staged by the lazy path for each layer in the current pass (trace only).
    lazy_layer_experts: BTreeMap<u16, usize>,
    /// The streamed-window reuse fence: one ordering event per arena window, so a layer's
    /// copy is ordered after the compute that last read the window it is written into.
    /// Keyed by **window**, never by ring slot -- the two rotate at different rates
    /// ([`WindowReaders`] carries the rule and the sandbox proof).
    window_fence: WindowFence,
    /// The layer-body sub-observation opt-in (the layer-78 MTP body-face witness). When
    /// set, [`Self::compute_layer`] reads the post-attention residual row and the MLP
    /// half's own output back after the kernels that produced them, plus the indexer's
    /// published top-k set. Off by default: the trunk pass pays no extra readback.
    body_obs: bool,
    /// The last observed mid-body values: the post-attention residual row and the MLP
    /// half's own output, in that order.
    body_obs_attention: Option<Vec<f32>>,
    /// The pre-residual `o_proj` row (the attention projection alone), for the MoE-input
    /// witness. `body_obs_attention` is the post-residual row; the pair separates the
    /// attention projection from the residual add.
    body_obs_attention_proj: Option<Vec<f32>>,
    /// The *widened f32* post-attention RMSNorm weight the norm kernel was launched over.
    /// Read back from the device so the operand witness can digest the bytes the kernel
    /// consumed (the norm-weight dtype/widening class), not the host's idea of them.
    body_obs_norm_weight: Option<Vec<f32>>,
    body_obs_moe: Option<Vec<f32>>,
    /// The last observed index set the body published (the fixed-width top-k row).
    body_obs_index: Option<Vec<u32>>,
    /// The last observed MoE input: the post-attention RMSNorm's output, i.e. the exact row
    /// the router and both expert families consumed (the MLP half's `moe_input`).
    body_obs_moe_input: Option<Vec<f32>>,
    /// The last observed routed experts' weighted sum alone (before the shared expert).
    body_obs_routed: Option<Vec<f32>>,
    /// The last observed shared expert's own output (exactly once).
    body_obs_shared: Option<Vec<f32>>,
    /// The last observed router selection: the eight expert ids in selection order and the
    /// weights paired with them (normalised and scaled, the exact values the accumulator
    /// consumed).
    body_obs_routing: Option<(Vec<u32>, Vec<f32>)>,
    /// The layer whose attention -> router hand-off is witnessed
    /// ([`Self::set_handoff_witness`]). One device pass pays a handful of 24 KiB
    /// readbacks for it, and it is the diagnostic that separates "the row arrived
    /// non-finite" from "the post-attention norm's own input or weight is non-finite".
    handoff_witness: Option<u16>,
    /// The `glm53f-e2e-l4` witness lines collected by the last pass, in emission order.
    handoff_lines: Vec<String>,
    /// How many layer bodies this pass has run: the hand-off witness's write epoch. A row
    /// whose epoch is this layer's turn was written by this layer, not left in the buffer
    /// by an earlier one.
    layer_epoch: u64,
    /// The stage-integrity witness for [`Self::handoff_witness`]'s layer: the digest of
    /// the first streamed slot's **host** bytes, which the layer body compares against a
    /// readback of the same arena slot. It is what proves whether the streamed window
    /// held the plan's bytes or a mixture of the layer's tensors.
    stage_witness: Option<StageWitness>,
    /// The lane's w8a8 counters, accumulated by [`Self::fp8_linear_gemm`] over every
    /// FP8 projection the pass served.
    ///
    /// `Cell` because the projection helpers take `&self` (the layer body owns the driver
    /// mutably but the GEMM wrappers do not need `&mut`); the counters are pure
    /// observation, so no numeric path branches on them and a `GLM53F_W8A8=0` run stays the
    /// pre-w8a8 path bit for bit. Before this field existed no lane printed the witness at
    /// all, which made `grep -ci w8a8` unreadable on a lane log.
    w8a8_lane: Cell<w8a8::W8a8LaneWitness>,
    /// The activation quantiser's two scratch buffers, hoisted out
    /// of the per-projection path.
    ///
    /// It is `Option` because it is installed at the **first** w8a8 projection (the `mma` arm
    /// and the scalar arm both quantise) and never for a lane that takes none, so the
    /// default (`f32`) lane still allocates nothing here. `RefCell` for the same reason as
    /// [`Self::w8a8_lane`]: the projection helpers take `&self`, and a second concurrent
    /// borrow is a named refusal rather than a panic (the helper is not reentrant).
    w8a8_scratch: RefCell<Option<W8a8Scratch>>,
    /// The scalar arm's dequantised f32 activation ([`W8a8ActScratch`]), hoisted out of the
    /// per-projection path so the GEMM's input is never a buffer freed right after the launch.
    /// `None` for the default lane and for the `mma` arm, which never dequantise on the host.
    w8a8_act: RefCell<Option<W8a8ActScratch>>,
    // Declared last so all GPU borrowers retire before the actual compute stream owner.
    r4_return_compute_stream: Option<crate::r4_grouped_moe::return_frames::ComputeStream>,
    r4_return_compute_stream_device_bytes: u64,

}

/// The stage-integrity witness of one streamed window: the plan slot, its length and the
/// digest of the host bytes the copy was given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageWitness {
    /// The layer whose window this is.
    pub layer: u16,
    /// The first streamed slot's checkpoint name.
    pub name: String,
    /// Its planned byte length.
    pub len: usize,
    /// The digest of the bytes the H2D copy was handed (the plan's own bytes).
    pub host_digest: u64,
}

impl StageWitness {
    /// The witness line's fields: `stage=match|MISMATCH host_digest=<hex> arena_digest=<hex>`.
    pub fn compare_line(&self, arena_digest: u64) -> String {
        format!(
            "stage={} stage_slot='{}' stage_bytes={} stage_host_digest={:016x} \
             stage_arena_digest={:016x}",
            if arena_digest == self.host_digest {
                "match"
            } else {
                "MISMATCH"
            },
            self.name,
            self.len,
            self.host_digest,
            arena_digest
        )
    }
}

/// The FNV-1a 64 digest the witness lines use for one buffer's bytes.
///
/// The same primitive the producer's `logits_sha` uses (`ig_cli_glm53f.rs::fnv1a64`), so a
/// witness digest and an evidence digest are the same kind of number. Observation only.
pub(crate) fn fnv1a64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The finite sentinel the hand-off witness writes into the post-attention normed buffer
/// before the norm kernel.
///
/// Finite on purpose: a NaN sentinel would forge the exact failure the witness exists to
/// explain. "The buffer still holds the sentinel everywhere after the kernel" therefore
/// means the norm never wrote it, and that reading cannot be confused with a numeric fault.
pub const HANDOFF_SENTINEL: f32 = -9_876_543.0;

/// The non-finite count and first non-finite element index of an f32 byte buffer.
fn non_finite_f32_bytes(raw: &[u8]) -> (usize, Option<usize>) {
    let mut count = 0usize;
    let mut first = None;
    for (index, chunk) in raw.chunks_exact(4).enumerate() {
        let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if bits & 0x7F80_0000 == 0x7F80_0000 {
            count += 1;
            if first.is_none() {
                first = Some(index);
            }
        }
    }
    (count, first)
}

/// `first=<i>` / `first=none`, the witness field's spelling.
fn first_index_field(first: Option<usize>) -> String {
    first.map_or_else(|| "none".to_string(), |i| i.to_string())
}

/// The ownership table a forward starts from: one card, so every request is rank
/// 0's and the single-card path has no foreign rank to refuse.
///
/// The construction is deterministic and can only fail on a zero card count, so
/// the fallible table builders are unwrapped here rather than threaded through
/// every constructor.
fn single_card_ownership() -> ReqOwnership {
    let mut own = ReqOwnership::new(1).expect("one card is a valid ownership table");
    own.admit(0, 0).expect("request 0 admits at sequence 0 on a fresh table");
    own
}

/// The bounded chunk of the cached-MLA batch: one chunk's raw device rows are
/// held at once, so the batch's device and host memory cannot grow with the
/// context length.
pub const CACHED_MLA_STAGE_CHUNK: usize = 16;

/// Which cached-MLA latent layout one raw readback row is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachedMlaLayout {
    /// BF16 latents and RoPE slice, no block scales.
    Bf16,
    /// e4m3 latents with f32 per-128 block scales; the RoPE slice stays BF16.
    Fp8E4M3,
}

/// One cached MLA row's raw readback, still in the arena's dtype.
#[derive(Debug, Clone, Copy)]
pub struct CachedMlaRaw<'a> {
    /// The latents' dtype.
    pub layout: CachedMlaLayout,
    /// The packed latents (`kv_lora` values).
    pub pass: &'a [u8],
    /// The f32 per-128 block scales (empty for `Bf16`).
    pub scale: &'a [u8],
    /// The RoPE slice (bf16).
    pub rot: &'a [u8],
    /// The latent width of this row.
    pub kv_lora: u32,
    /// The RoPE width of this row.
    pub qk_rope: u32,
}

/// Widen one cached MLA row's raw bytes to f32 (the host half of the round trip).
///
/// Pure: the result is a function of the raw bytes and the declared widths only,
/// so a batch split over any number of threads produces the values the per-row
/// scalar loop produced. A short or odd row is a named refusal, exactly as the
/// per-row path refused it.
pub fn widen_cached_mla_row(row: &CachedMlaRaw<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
    let latent: Vec<f32> = match row.layout {
        CachedMlaLayout::Bf16 => row
            .pass
            .chunks_exact(2)
            .map(|c| dequant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        CachedMlaLayout::Fp8E4M3 => {
            let groups = (row.kv_lora / 128).max(1);
            let scales: Vec<f32> = row
                .scale
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut out = vec![0.0f32; row.kv_lora as usize];
            dequant::dequant_block_f32_host(
                row.pass,
                &scales,
                row.kv_lora,
                1,
                (1, groups),
                &mut out,
            )
            .map_err(|e| {
                Error::new(format!(
                    "forward-device: cached MLA latent dequant failed: {e}"
                ))
            })?;
            out
        }
    };
    let roped: Vec<f32> = row
        .rot
        .chunks_exact(2)
        .map(|c| dequant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    if latent.len() != row.kv_lora as usize || roped.len() != row.qk_rope as usize {
        return Err(Error::new(format!(
            "forward-device: cached MLA row widen produced {} latent / {} rope values, \
             expected {} / {}",
            latent.len(),
            roped.len(),
            row.kv_lora,
            row.qk_rope
        )));
    }
    Ok((latent, roped))
}

/// One widened cached MLA row: the latent values then the RoPE values, in f32.
pub type WidenedCachedMlaRow = (Vec<f32>, Vec<f32>);

/// The parallel widen's per-row publication slot: `None` until the worker that
/// owns the row index publishes either its values or its named error.
type WidenedCachedMlaSlot = Option<Result<WidenedCachedMlaRow>>;

/// Widen every row of `rows` over `threads` bounded chunks, preserving order.
///
/// The parallel twin of `rows.iter().map(widen_cached_mla_row)`: each worker
/// widens a contiguous chunk of independent rows and every result is placed back
/// at its row index, so the returned values are the serial loop's. The split
/// serves the project rule `ep8_moe::MULTI_CARD_HOST_RULE`: a multi-card test
/// must not serialise its host work. A worker that dies before publishing leaves
/// a named error at its row index rather than a silently missing row.
pub fn parallel_widen_cached_mla_rows(
    rows: &[CachedMlaRaw<'_>],
    threads: usize,
) -> Result<Vec<WidenedCachedMlaRow>> {
    let n = rows.len();
    let mut out: Vec<WidenedCachedMlaSlot> = (0..n).map(|_| None).collect();
    let threads = threads.max(1).min(n.max(1));
    if threads <= 1 || n == 0 {
        for (i, row) in rows.iter().enumerate() {
            out[i] = Some(widen_cached_mla_row(row));
        }
    } else {
        let per = n.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t, chunk) in rows.chunks(per).enumerate() {
                let base = t * per;
                handles.push(scope.spawn(move || {
                    let local: Vec<Result<WidenedCachedMlaRow>> =
                        chunk.iter().map(widen_cached_mla_row).collect();
                    (base, local)
                }));
            }
            for handle in handles {
                let Ok((base, local)) = handle.join() else {
                    continue;
                };
                for (k, v) in local.into_iter().enumerate() {
                    if let Some(slot) = out.get_mut(base + k) {
                        *slot = Some(v);
                    }
                }
            }
        });
    }
    out.into_iter()
        .enumerate()
        .map(|(i, slot)| {
            slot.unwrap_or_else(|| {
                Err(Error::new(format!(
                    "forward-device: the cached MLA widen worker holding row {i} failed \
                     before publishing its values"
                )))
            })
        })
        .collect()
}

/// One rank's per-rank attention execution record.
///
/// It carries the admitted request set the rank walked, the partition it produced
/// (attended = owned, refused = foreign or unadmitted), and the **global** block
/// ids it placed for the attended requests. Every field is recomputable from the
/// run rather than declared, so the union over ranks is judged, not trusted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankAttentionRun {
    rank: u8,
    cards: u8,
    admitted: Vec<u32>,
    attended: Vec<u32>,
    refused: Vec<u32>,
    placements: Vec<(u32, Vec<u32>)>,
    /// The KV / indexer-K rows this rank's arena actually wrote
    /// for the requests it attended, and the rows it read back. They are zero for
    /// the placement-only form ([`EagerForwardDevice::run_owned_attention`]),
    /// which is what keeps that form's scope `replicated`.
    kv_rows: u64,
    indexer_k_rows: u64,
    kv_reads: u64,
    indexer_k_reads: u64,
}

/// The per-rank row route's input: the admitted requests' KV footprint (the B7
/// ledger's `RequestKv` input), the trunk layer count, and the full-layer set the
/// indexer-K rows are addressed by. The row counts the route writes are
/// `positions * layers` and `positions * full_layers`, exactly the products the
/// ledger accounts.
struct RowRoute<'a> {
    positions: &'a [crate::kv_ledger::RequestKv],
    layers: u32,
    full_layers: &'a [u16],
}

impl RankAttentionRun {
    fn new(rank: u8, cards: u8, admitted: Vec<u32>) -> Self {
        Self {
            rank,
            cards,
            admitted,
            attended: Vec::new(),
            refused: Vec::new(),
            placements: Vec::new(),
            kv_rows: 0,
            indexer_k_rows: 0,
            kv_reads: 0,
            indexer_k_reads: 0,
        }
    }

    fn record_attended(&mut self, req: u32, globals: Vec<u32>) {
        self.attended.push(req);
        self.placements.push((req, globals));
    }

    fn record_refused(&mut self, req: u32) {
        self.refused.push(req);
    }

    /// Record the rows one attended request's rank route wrote and read.
    fn record_rows(&mut self, kv: u64, indexer: u64, kv_reads: u64, indexer_reads: u64) {
        self.kv_rows += kv;
        self.indexer_k_rows += indexer;
        self.kv_reads += kv_reads;
        self.indexer_k_reads += indexer_reads;
    }

    /// The KV rows this rank's arena actually wrote through the attention step.
    pub const fn kv_rows(&self) -> u64 {
        self.kv_rows
    }

    /// The indexer-K rows this rank's arena actually wrote.
    pub const fn indexer_k_rows(&self) -> u64 {
        self.indexer_k_rows
    }

    pub const fn kv_reads(&self) -> u64 {
        self.kv_reads
    }

    pub const fn indexer_k_reads(&self) -> u64 {
        self.indexer_k_reads
    }

    /// Whether the attention step drove the per-rank arena's rows at all.
    pub const fn rank_kv_wired(&self) -> bool {
        self.kv_rows > 0 && self.indexer_k_rows > 0
    }

    pub const fn rank(&self) -> u8 {
        self.rank
    }
    pub const fn cards(&self) -> u8 {
        self.cards
    }

    /// The admitted request set this rank walked, in ascending id order.
    pub fn admitted(&self) -> &[u32] {
        &self.admitted
    }

    /// The requests this rank attended (all owned by it).
    pub fn attended(&self) -> &[u32] {
        &self.attended
    }

    /// The requests this rank refused: the ownership gate named them as another
    /// rank's (or unadmitted), so their attention was never executed here.
    pub fn refused(&self) -> &[u32] {
        &self.refused
    }

    /// `(request, global block ids)` for every attended request, in placement
    /// order. The ids are `rank_base(rank) + local`, so a rank's placements are
    /// disjoint from every other rank's by construction.
    pub fn placements(&self) -> &[(u32, Vec<u32>)] {
        &self.placements
    }

    /// Every global block id this rank placed, flattened.
    pub fn blocks(&self) -> Vec<u32> {
        self.placements
            .iter()
            .flat_map(|(_, blocks)| blocks.iter().copied())
            .collect()
    }

    /// The per-rank partition predicate, recomputed: `attended` and `refused` are
    /// disjoint and together cover exactly `admitted`. A request the rank walked
    /// and neither attended nor refused is the "silently unattended" failure this
    /// names.
    pub fn partitions(&self) -> bool {
        let admitted: BTreeSet<u32> = self.admitted.iter().copied().collect();
        let attended: BTreeSet<u32> = self.attended.iter().copied().collect();
        let refused: BTreeSet<u32> = self.refused.iter().copied().collect();
        admitted.len() == self.admitted.len()
            && attended.len() == self.attended.len()
            && refused.len() == self.refused.len()
            && attended.is_disjoint(&refused)
            && attended.union(&refused).copied().collect::<BTreeSet<u32>>() == admitted
    }

    /// The cross-rank union predicate, recomputed from the runs and the admitted
    /// set: every admitted request is attended by **exactly one** rank (none
    /// twice, none unattended) and every run partitions the admitted set. A rank
    /// that skipped a request it owns leaves the union short, which is the
    /// "no request unattended" red.
    pub fn union_is_complete(runs: &[Self], all: &[u32]) -> bool {
        let mut attended_by: BTreeMap<u32, u8> = BTreeMap::new();
        for run in runs {
            if !run.partitions() {
                return false;
            }
            for &req in &run.attended {
                if attended_by.insert(req, run.rank).is_some() {
                    return false;
                }
            }
        }
        all.iter().all(|req| attended_by.contains_key(req))
            && attended_by.len() == all.len()
    }

    /// No run attended a request another rank owns, and no run refused one it
    /// owns. It reads the one ownership table rather than the run's own claim.
    pub fn ownership_respected(runs: &[Self], own: &ReqOwnership) -> bool {
        runs.iter().all(|run| {
            run.attended
                .iter()
                .all(|&req| own.owner_rank(req).is_ok_and(|owner| owner == run.rank))
                && run
                    .refused
                    .iter()
                    .all(|&req| own.owner_rank(req).is_ok_and(|owner| owner != run.rank))
        })
    }

    /// The plan-level evidence line the p5b judge recomputes the per-rank facts
    /// from: the admitted/attended/refused sets and the `union=` verdict, derived
    /// by [`Self::partitions`] rather than declared.
    pub fn line(&self) -> String {
        let render = |reqs: &[u32]| {
            reqs.iter()
                .map(|r| r.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            "glm53f-p5d5-rank-attention detail=cards={} rank={} admitted=<{}> attended=<{}> \
             refused=<{}> blocks=<{}> union={}",
            self.cards,
            self.rank,
            render(&self.admitted),
            render(&self.attended),
            render(&self.refused),
            render(&self.blocks()),
            if self.partitions() { "complete" } else { "incomplete" },
        )
    }
}

/// One process's per-rank top-k selection record.
///
/// It carries the admitted request set this process walked, the requests it
/// selected a fresh index set for (`selected`), the requests whose set it reused
/// from an earlier layer of the same forward (`reused`), and the foreign requests
/// it refused. Every field is recomputable from the run rather than declared, so
/// the union over ranks is judged, not trusted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankTopkRun {
    rank: u8,
    cards: u8,
    forward_id: u64,
    admitted: Vec<u32>,
    selected: Vec<u32>,
    reused: Vec<u32>,
    refused: Vec<u32>,
}

impl RankTopkRun {
    fn new(rank: u8, cards: u8, forward_id: u64, admitted: Vec<u32>) -> Self {
        Self {
            rank,
            cards,
            forward_id,
            admitted,
            selected: Vec::new(),
            reused: Vec::new(),
            refused: Vec::new(),
        }
    }

    fn record_selected(&mut self, req: u32) {
        self.selected.push(req);
    }

    fn record_reused(&mut self, req: u32) {
        self.reused.push(req);
    }

    fn record_refused(&mut self, req: u32) {
        self.refused.push(req);
    }

    pub const fn rank(&self) -> u8 {
        self.rank
    }

    pub const fn cards(&self) -> u8 {
        self.cards
    }

    /// The process forward id every stamp of this run carries: the same value as
    /// [`EagerForwardDevice::forward_id`].
    pub const fn forward_id(&self) -> u64 {
        self.forward_id
    }

    /// The admitted request set this process walked, in ascending id order.
    pub fn admitted(&self) -> &[u32] {
        &self.admitted
    }

    /// The requests this process selected a fresh index set for (all owned by it).
    pub fn selected(&self) -> &[u32] {
        &self.selected
    }

    /// The requests whose set this process reused from an earlier layer of the
    /// same forward (all owned by it), via the frozen `StampedTopkChain` `Reuse`.
    pub fn reused(&self) -> &[u32] {
        &self.reused
    }

    /// The foreign (or unadmitted) requests this process refused: their indexer
    /// surface was never read here.
    pub fn refused(&self) -> &[u32] {
        &self.refused
    }

    /// `selected` and `reused` together: every request this process's chain
    /// covered in this layer step.
    pub fn covered(&self) -> Vec<u32> {
        let mut out = self.selected.clone();
        out.extend(self.reused.iter().copied());
        out
    }

    /// The per-rank partition predicate, recomputed: `selected`, `reused` and
    /// `refused` are pairwise disjoint and together cover exactly `admitted`. A
    /// request the process walked and neither selected, reused nor refused is the
    /// "silently unattended" failure this names.
    pub fn partitions(&self) -> bool {
        let admitted: BTreeSet<u32> = self.admitted.iter().copied().collect();
        let selected: BTreeSet<u32> = self.selected.iter().copied().collect();
        let reused: BTreeSet<u32> = self.reused.iter().copied().collect();
        let refused: BTreeSet<u32> = self.refused.iter().copied().collect();
        if admitted.len() != self.admitted.len()
            || selected.len() != self.selected.len()
            || reused.len() != self.reused.len()
            || refused.len() != self.refused.len()
        {
            return false;
        }
        let mut covered = selected.clone();
        covered.extend(reused.iter().copied());
        covered.is_disjoint(&refused)
            && selected.is_disjoint(&reused)
            && covered.union(&refused).copied().collect::<BTreeSet<u32>>() == admitted
    }

    /// The cross-rank union predicate, recomputed from the runs and the admitted
    /// set: every admitted request is covered by **exactly one** rank (none twice,
    /// none unattended) and every run partitions the admitted set. A rank that
    /// skipped a request it owns leaves the union short, which is the "no request
    /// unattended" red.
    pub fn union_is_complete(runs: &[Self], all: &[u32]) -> bool {
        let mut covered_by: BTreeMap<u32, u8> = BTreeMap::new();
        for run in runs {
            if !run.partitions() {
                return false;
            }
            for req in run.covered() {
                if covered_by.insert(req, run.rank).is_some() {
                    return false;
                }
            }
        }
        all.iter().all(|req| covered_by.contains_key(req)) && covered_by.len() == all.len()
    }

    /// No run selected or reused a request another rank owns, and no run refused
    /// one it owns. It reads the one ownership table rather than the run's own
    /// claim, so a run judged against a diverged table goes red.
    pub fn ownership_respected(runs: &[Self], own: &ReqOwnership) -> bool {
        runs.iter().all(|run| {
            run.covered()
                .iter()
                .all(|&req| own.owner_rank(req).is_ok_and(|owner| owner == run.rank))
                && run
                    .refused
                    .iter()
                    .all(|&req| own.owner_rank(req).is_ok_and(|owner| owner != run.rank))
        })
    }

    /// The plan-level evidence line the p5b judge recomputes the per-rank top-k
    /// facts from: the admitted/selected/reused/refused sets and the `union=`
    /// verdict, derived by [`Self::partitions`] rather than declared.
    pub fn line(&self) -> String {
        let render = |reqs: &[u32]| {
            reqs.iter()
                .map(|r| r.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            "glm53f-p5d5-topk detail=cards={} rank={} forward={} admitted=<{}> selected=<{}> \
             reused=<{}> refused=<{}> union={}",
            self.cards,
            self.rank,
            self.forward_id,
            render(&self.admitted),
            render(&self.selected),
            render(&self.reused),
            render(&self.refused),
            if self.partitions() { "complete" } else { "incomplete" },
        )
    }
}

fn validate_r4_observation_policy(
    omit: bool,
    per_layer: bool,
    reference: bool,
    body: bool,
    handoff: bool,
) -> Result<()> {
    if omit && (per_layer || reference || body || handoff) {
        return Err(Error::new("observation omission conflicts with an explicit numeric diagnostic"));
    }
    Ok(())
}

impl EagerForwardDevice {
    /// Allocate the arenas on the device and build the driver.
    ///
    /// The rope tables are part of the resident set: the device
    /// entry takes them as `&DeviceBuf`, so they are uploaded once alongside the
    /// resident weights.
    pub fn new(plan: ResidencyPlan, shapes: ShapeIndex, cfg: ForwardDeviceConfig) -> Result<Self> {
        let r4_dense_requested = crate::r4_dense::Config::from_env()?.is_some();
        let r4_short_indexer_enabled = crate::r4_prefill_state::short_indexer_from_env()?;
        let r4_router_requested = crate::r4_router::requested()?;
        if glm53f_kernels::is_stub_build() {
            return Err(requires_cuda("the eager device forward"));
        }
        let transfer = ForwardTransferPlan::derive(&plan, &cfg)?;
        let resident = WeightArena::alloc(plan.resident_arena_bytes as usize)?;
        let streamed = WeightArena::alloc(cfg.streamed_arena_need(&plan) as usize)?;
        let ring = UploadRing::new(cfg.ring_depth, ring_slot_bytes(&transfer))?;
        let window_fence = WindowFence::new(cfg.windows)?;
        let rope = RopeResidency::alloc(1, false)?;
        Ok(Self::finish(
            plan,
            shapes,
            cfg,
            transfer,
            resident,
            streamed,
            ring,
            window_fence,
            rope,
            r4_dense_requested,
            r4_short_indexer_enabled,
            r4_router_requested,
        ))
    }

    /// Adopt caller-built arenas (the sandbox path: a pinned allocation is
    /// device-visible and writable in the declarations-only build).
    pub fn attach(
        plan: ResidencyPlan,
        shapes: ShapeIndex,
        cfg: ForwardDeviceConfig,
        resident: WeightArena,
        streamed: WeightArena,
    ) -> Result<Self> {
        let r4_dense_requested = crate::r4_dense::Config::from_env()?.is_some();
        let r4_short_indexer_enabled = crate::r4_prefill_state::short_indexer_from_env()?;
        let r4_router_requested = crate::r4_router::requested()?;
        let transfer = ForwardTransferPlan::derive(&plan, &cfg)?;
        if (streamed.bytes() as u64) < cfg.streamed_arena_need(&plan) {
            return Err(layer_needs(
                0,
                cfg.streamed_arena_need(&plan),
                streamed.bytes() as u64,
            ));
        }
        if (resident.bytes() as u64) < plan.resident_arena_bytes {
            return Err(Error::new(format!(
                "forward-device: the resident arena is {} B, the plan needs {} B",
                resident.bytes(),
                plan.resident_arena_bytes
            )));
        }
        let ring = UploadRing::new(cfg.ring_depth, ring_slot_bytes(&transfer))?;
        let window_fence = WindowFence::new(cfg.windows)?;
        let rope = RopeResidency::alloc(1, true)?;
        Ok(Self::finish(
            plan,
            shapes,
            cfg,
            transfer,
            resident,
            streamed,
            ring,
            window_fence,
            rope,
            r4_dense_requested,
            r4_short_indexer_enabled,
            r4_router_requested,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        plan: ResidencyPlan,
        shapes: ShapeIndex,
        cfg: ForwardDeviceConfig,
        transfer: ForwardTransferPlan,
        resident: WeightArena,
        streamed: WeightArena,
        ring: UploadRing,
        window_fence: WindowFence,
        rope: RopeResidency,
        r4_dense_requested: bool,
        r4_short_indexer_enabled: bool,
        r4_router_requested: bool,
    ) -> Self {
        EagerForwardDevice {
            r5_decode_graphs: None,
            r5_graph_io: None,
            r5_native_mla: None,
            r5_native_indexer: None,
            r5_sglang_indexer_k: None,
            r5_bf16_direct: false,
            r6_bf16_mlp_input: false,
            r6_bf16_qkv_input: false,
            r5_bf16_value_direct: false,
            r7_bf16_rope_chain: false,
            r7_fused_rope_frame: false,
            r7_bf16_value_chain: false,
            r7_shared_early_fork: false,
            r5_native_dense: None,
            r5_native_qkv_norm: None,
            r5_native_head: None,
            r5_native_router: None,
            r6_mlp_output: None,
            r5_native_moe: None,
            r5_native_prefill: BTreeMap::new(),
            r4_layer_graph:None,r4_layer_graph_config:None,r4_layer_graph_values:None,r4_layer_graph_guard_images:Vec::new(),
            r4_router: None,
            r4_router_requested,
            all_selected_order: indexer::AllSelectedOrder::Legacy,
            plan,
            shapes,
            cfg,
            transfer,
            resident,
            streamed,
            ring,
            window_fence,
            rope,
            ledger: ResidencyLedger::default(),
            held_bytes: 0,
            peak_held_bytes: 0,
            peak_ledger: None,
            trace: Vec::new(),
            logits: None,
            logits_rows: 0,
            r5_greedy: None,
            r5_greedy_forward: None,
            r5_greedy_enabled: false,
            r5_greedy_delivered: std::cell::Cell::new(None),
            r5_feedback_step: false,
            hidden: None,
            pending_token: None,
            embedded_token: None,
            reference: BTreeMap::new(),
            drifts: Vec::new(),
            amax_lines: Vec::new(),
            kv: None,
            indexer_cache_pin: None,
            index_carry: None,
            index_carry_stamp: None,
            ownership: single_card_ownership(),
            my_rank: 0,
            attention_gated_steps: 0,
            placement: None,
            forward_id: 0,
            norm_widen: BTreeMap::new(),
            r2_weight_views: RefCell::new(None),
            r2_poisoned: Cell::new(false),
            r2_source_exposed: Cell::new(false),
            r2_history_budget: 0,
            r2_history: RefCell::new(None),
            widen_bytes: 0,
            moe_shard: None,
            dp8_moe: None,
            r4_route_producer:None,
            r3_request: None,
            r4_attention_rope_frame:None,
            r3_workspace: RefCell::new(None),
            capture_rows: false,
            captured_rows: Vec::new(),
            per_layer_obs: false,
            r4_omit_final_observation: false,
            r4_history: r4_device_history::State::default(),
            r4_dense_requested,
            r4_dense_ready: false,
            r4_dense3_ready: false,
            r4_dense_batch_ready: false,
            r4_prefill: None,
            r4_short_indexer_enabled,
            r4_short_indexer_calls: 0,
            r4_decode_param_view: false,
            r4_decode_param_view_calls: 0,
            phase: PhaseLedger::default(),
            staged_windows: BTreeMap::new(),
            expert_cache: None,
            lazy_events: BTreeMap::new(),
            lazy_layer_bytes: BTreeMap::new(),
            lazy_layer_experts: BTreeMap::new(),
            body_obs: false,
            body_obs_attention: None,
            body_obs_attention_proj: None,
            body_obs_norm_weight: None,
            body_obs_moe: None,
            body_obs_index: None,
            body_obs_moe_input: None,
            body_obs_routed: None,
            body_obs_shared: None,
            body_obs_routing: None,
            handoff_witness: None,
            handoff_lines: Vec::new(),
            layer_epoch: 0,
            stage_witness: None,
            w8a8_lane: Cell::new(w8a8::W8a8LaneWitness::default()),
            w8a8_scratch: RefCell::new(None),
            w8a8_act: RefCell::new(None),
            r4_return_compute_stream: None,
            r4_return_compute_stream_device_bytes: 0,
        }
    }

    /// Install a bounded resource policy before any forward or source exposure.
    pub fn set_r2_weight_view_budget(&mut self, budget: u64) -> Result<()> {
        if self.forward_id != 0 || self.r2_poisoned.get() || self.r2_source_exposed.get() {
            return Err(Error::new("persistent resource policy must be installed before the first forward"));
        }
        if budget != 0 { self.r2_validate_device()?; }
        if budget.checked_add(self.r2_history_budget).is_none_or(|n| n > 4 * 1024 * 1024 * 1024) {
            return Err(Error::new("persistent resource budget exceeds 4 GiB"));
        }
        *self.r2_weight_views.borrow_mut() = if budget == 0 { None } else {
            Some(crate::r2_views::ViewCache::new(budget))
        };
        Ok(())
    }

    pub fn set_r2_history_budget(&mut self, budget: u64) -> Result<()> {
        if self.forward_id != 0 || self.r2_poisoned.get() || self.r2_source_exposed.get() {
            return Err(Error::new("KV history policy must be installed before execution or source exposure"));
        }
        if budget != 0 { self.r2_validate_device()?; }
        let weight_budget = self.r2_weight_views.borrow().as_ref().map(|c| c.stats().budget_bytes).unwrap_or(0);
        if budget.checked_add(weight_budget).is_none_or(|n| n > 4 * 1024 * 1024 * 1024) {
            return Err(Error::new("total persistent resource budget exceeds 4 GiB"));
        }
        if budget != 0 && self.cfg.mtp_head {
            return Err(Error::new("R2 history requires the ordinary trunk body"));
        }
        self.r2_history_budget = budget;
        *self.r2_history.borrow_mut() = None;
        Ok(())
    }

    fn r2_history_identity(&self) -> crate::r2_history::Identity {
        crate::r2_history::Identity {device: glm53f_kernels::host::current_device_index(),
            owner: self.my_rank, request: self.attention_request()}
    }

    fn r2_prepare_history(&self, cfg: &KvConfig, reserved_indexer_slots: u32, request: u32) -> Result<()> {
        if self.r2_history_budget == 0 { return Ok(()); }
        if cfg.dtype != KvDtype::Bf16 || cfg.max_tokens > crate::r2_history::CAPACITY
            || cfg.layers != u32::from(self.cfg.layers) || self.cfg.mtp_head || reserved_indexer_slots != 0 {
            return Err(Error::new("R2 history requires bounded BF16 trunk KV without reserved draft slots"));
        }
        let dims = TrunkDims::resolve(&self.shapes)?;
        let key_width = (dims.num_heads as usize).checked_mul(dims.qk_head as usize)
            .ok_or_else(|| Error::new("KV history key width overflow"))?;
        let value_width = (dims.num_heads as usize).checked_mul(dims.v_head as usize)
            .ok_or_else(|| Error::new("KV history value width overflow"))?;
        let identity = crate::r2_history::Identity {device: glm53f_kernels::host::current_device_index(),
            owner: self.my_rank, request};
        *self.r2_history.borrow_mut() = Some(crate::r2_history::HistoryPool::new(
            self.r2_history_budget, identity, self.cfg.layers, cfg.full_layers.len() as u32, key_width, value_width)?);
        Ok(())
    }

    fn r2_history_begin(&self, slot: crate::r2_history::Slot, pos: u32, key_len: u32) -> Result<(Vec<DeviceBuf>, Vec<u32>)> {
        self.r2_history.borrow_mut().as_mut().ok_or_else(|| Error::new("KV history has no preflight KV geometry"))?
            .begin(self.r2_history_identity(), slot, pos, key_len)
    }

    fn r2_history_commit(&self, stream: &Stream, slot: crate::r2_history::Slot, missing: &[u32]) -> Result<()> {
        self.r2_history.borrow_mut().as_mut().ok_or_else(|| Error::new("KV history has no preflight KV geometry"))?
            .commit(self.r2_history_identity(), stream, slot, missing)
    }

    fn r2_validate_device(&self) -> Result<i32> {
        let current = glm53f_kernels::host::current_device_index();
        crate::r2_views::check_resource_devices(self.resident.device(), self.streamed.device(),
            current, glm53f_kernels::is_stub_build())?;
        Ok(current)
    }

    fn r2_enabled(&self) -> bool {
        self.r2_weight_views.borrow().is_some() || self.r2_history_budget != 0 || self.r3_workspace.borrow().is_some()
    }

    fn r2_refuse_rebind(&self, operation: &str) -> Result<()> {
        if self.r2_enabled() { self.r2_validate_device()?; }
        if self.r2_enabled() && (self.forward_id != 0 || self.r2_poisoned.get()) {
            return Err(Error::new(format!("R2 refuses {operation} after execution; create a new instance")));
        }
        Ok(())
    }

    pub fn r2_resource_metrics(&self) -> serde_json::Value {
        let stats = self.r2_weight_views.borrow().as_ref().map(|cache| cache.stats()).unwrap_or_default();
        let mut metrics=serde_json::json!({"weight_views": {"budget_bytes": stats.budget_bytes,
            "resident_bytes": stats.resident_bytes, "entries": stats.entries,
            "hits": stats.hits, "misses": stats.misses, "conversions": stats.conversions},
            "history": self.r2_history.borrow().as_ref().map(|pool| pool.metrics())
                .unwrap_or_else(|| serde_json::json!({"budget_bytes":self.r2_history_budget,"resident_bytes":0})),
            "workspace": self.r3_workspace.borrow().as_ref().map(|pool| pool.metrics()).unwrap_or_else(|| serde_json::json!({"budget_bytes":0})),
            "poisoned": self.r2_poisoned.get()});
        if let Some(profile)=self.r4_route_producer.as_ref().and_then(crate::r4_route_producer::Producer::host_metrics) {
            metrics["device_route_host_phases"]=profile;
        }
        metrics
    }

    fn r2_converted_view(
        &self, layer: u16, role: &str, dtype: &'static str,
        out_dim: usize, in_dim: usize, build: impl FnOnce() -> Result<DeviceBuf>,
    ) -> Result<DeviceBuf> {
        let device = self.r2_validate_device()?;
        let bytes = out_dim.checked_mul(in_dim).and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::new("converted view size overflow"))?;
        let key = crate::r2_views::WeightViewKey {
            device, layer, role: role.to_owned(), dtype, out_dim, in_dim,
        };
        let mut held = self.r2_weight_views.borrow_mut();
        let cache = held.as_mut().ok_or_else(|| Error::new("converted view policy is disabled"))?;
        let buffer = cache.get_or_try_insert(key, bytes as u64, || {
            let value = build()?;
            if value.bytes() != bytes || value.device() != device {
                return Err(Error::new("converted view device or byte extent mismatch"));
            }
            Ok(value)
        })?;
        Ok(DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes()))
    }

    pub fn config(&self) -> &ForwardDeviceConfig {
        &self.cfg
    }

    /// Install the multi-card ownership table the device KV reads are gated on.
    ///
    /// After this, a device read for a request another rank owns is the named
    /// refusal `dp-attn: request <r> KV belongs to rank <o>, not rank <m>`,
    /// decided on the host before the launch.
    pub fn install_ownership(&mut self, own: ReqOwnership, my_rank: u8) -> Result<()> {
        self.r2_refuse_rebind("ownership replacement")?;
        if my_rank >= own.cards() {
            return Err(Error::new(format!(
                "forward-device: rank {my_rank} is outside the ownership table's {} card(s)",
                own.cards()
            )));
        }
        self.ownership = own;
        self.my_rank = my_rank;
        // The attention-gate witness counts stages run under the installed table;
        // a reference arm that ran under the one-card default must not be counted
        // as the multi-card run's evidence.
        self.attention_gated_steps = 0;
        Ok(())
    }

    /// The process's current top-k forward id: the `forward_id` every
    /// stamp this process publishes through [`Self::run_owned_topk`] carries.
    pub const fn forward_id(&self) -> u64 {
        self.forward_id
    }

    /// This process's bound rank: the `my_rank` every per-rank step
    /// and every top-k stamp carries. It is the process's own binding, set by
    /// [`Self::install_ownership`] from the launcher's explicit rank, and the one
    /// source the per-rank execution body checks an arena and a geometry against.
    pub const fn my_rank(&self) -> u8 {
        self.my_rank
    }

    /// The card count of this process's installed ownership table: `1` for the
    /// one-card default, the launcher's `cards` for a per-rank process.
    pub fn cards(&self) -> u8 {
        self.ownership.cards()
    }

    /// Start a new forward for the per-process top-k chain: the carry
    /// and its provenance stamp are cleared and the forward id advances, so a set
    /// published in an earlier forward can never be consumed as this one's.
    ///
    /// [`Self::run`] performs the same reset inline at the start of every pass
    /// (the reset region there is pinned by the same-forward gate). A caller that
    /// drives [`Self::run_owned_topk`] directly calls this once per forward; the
    /// chain's own `reset_forward` is the caller-owned half, and skipping it is
    /// exactly the cross-forward reuse the stamp refuses.
    pub fn begin_topk_forward(&mut self) -> u64 {
        self.index_carry = None;
        self.index_carry_stamp = None;
        self.forward_id += 1;
        self.forward_id
    }

    /// The immutable global request row of this context's actual KV arena.
    /// Legacy installation uses zero; the DP8 route keeps its admitted global id.
    /// The same identity reaches stage parameters, ownership gates and cached reads.
    fn attention_request(&self) -> u32 {
        self.kv.as_ref().map_or(0, |arena| arena.request)
    }

    /// The attention stage's ownership gate for one request.
    ///
    /// It runs at the stage boundary, before the cached-read branch is chosen. At
    /// position 0 the visible axis is the current scratch row alone, so the
    /// `read_indexer_k` / `read_mla` gates are never reached: without this call a
    /// foreign request would be attended with local data and no refusal at all.
    /// A stage that passes is counted, so the run reports its own gate witness.
    ///
    /// [`OwnedAttention::begin`] is the stage boundary check (host-only, so the
    /// refusal exists even when no paged arena is installed); where a paged arena
    /// is installed, the device wrapper's `gate` composes the very same frozen
    /// refusal, so the stage gate and every device KV read cannot drift apart.
    /// The counter moves only for a request that passed, so a refused foreign
    /// request never inflates the gated-step witness.
    fn owned_attention_stage_for(&mut self, req: u32) -> DpAttnResult<()> {
        OwnedAttention::new(&self.ownership, self.my_rank)?.begin(req)?;
        if self.kv.is_some() {
            let gate = self.owned_device_kv()?;
            gate.gate(req)?;
        }
        self.attention_gated_steps += 1;
        Ok(())
    }

    /// The single-request stage gate the eager trunk body calls for the request it
    /// attends ([`Self::attention_request`]). It is the per-request form above
    /// with the trunk's own request, kept as one composition so the single-process
    /// path and the per-rank loop cannot use two different gates.
    fn owned_attention_stage(&mut self) -> Result<()> {
        let req = self.attention_request();
        self.owned_attention_stage_for(req)
            .map_err(|e| Error::new(e.to_string()))
    }

    /// The per-rank attention step: walk the admitted request set and
    /// run the attention stage for **every request this rank owns**, refusing each
    /// foreign request by name. It is the B3 entry point B5's launcher calls once
    /// per process.
    ///
    /// Ordering per request, always:
    ///   1. the stage boundary gate ([`Self::owned_attention_stage_for`]), decided
    ///      on the host before any device surface is touched, so a foreign
    ///      request's attention is refused and never executed here -- and with it
    ///      every KV/indexer-K read the stage body composes, which only runs for an
    ///      attended request;
    ///   2. only for an owned request, the block placement through
    ///      [`RankArena::alloc`], whose returned ids are **global**
    ///      (`rank_base(rank) + local`);
    ///   3. for a refused request, the arena's own placement gate must refuse it
    ///      too. That refusal is not wasted: it is the placement witness the
    ///      attention-scope derivation reads (witness 4), and a
    ///      placement that accepted the request would be a second, weaker gate and
    ///      is reported by name.
    ///
    /// The run record carries the full admitted set plus the attended/refused
    /// partition, so the union over ranks is recomputable instead of asserted
    /// ([`RankAttentionRun::union_is_complete`]) and an unattended request is
    /// visible as a short union. The placement witnesses are **not** installed
    /// here: the caller feeds them with [`Self::install_placement`], so a run that
    /// executed the loop but never installed a placement keeps reporting the
    /// truthful `replicated` scope.
    pub fn run_owned_attention<D: ArenaDevice>(
        &mut self,
        arena: &mut RankArena<D>,
        blocks_per_request: u32,
    ) -> Result<RankAttentionRun> {
        self.run_owned_attention_inner(arena, blocks_per_request, None)
    }

    /// The per-rank attention step **with the rank arena's KV rows**: the same
    /// walk, its gate and its placement, plus one real MLA-row write per trunk
    /// layer and one real indexer-K-row write per full layer per position, all in
    /// **this rank's** device at this rank's geometry, addressed by the global
    /// request id the arena's table row is keyed on.
    ///
    /// This is the wiring the placement-only form deliberately lacked: the arena
    /// a caller installs is the arena the attention path reads, so the scope
    /// derivation's witnesses 3-4 are about storage the step actually touched and
    /// `kv=per-rank` is a fact rather than a label. `positions` is the admitted
    /// requests' KV footprint (the B7 ledger's input): a missing entry, or a rank
    /// whose arena cannot serve the request, is a named refusal -- there is no
    /// fallback to the process-wide arena, because a fallback is exactly the
    /// silent downgrade that would keep `owned` untrue.
    pub fn run_owned_attention_rows<D: ArenaDevice>(
        &mut self,
        arena: &mut RankArena<D>,
        blocks_per_request: u32,
        positions: &[crate::kv_ledger::RequestKv],
        layers: u32,
        full_layers: &[u16],
    ) -> Result<RankAttentionRun> {
        self.run_owned_attention_inner(
            arena,
            blocks_per_request,
            Some(RowRoute {
                positions,
                layers,
                full_layers,
            }),
        )
    }

    fn run_owned_attention_inner<D: ArenaDevice>(
        &mut self,
        arena: &mut RankArena<D>,
        blocks_per_request: u32,
        rows: Option<RowRoute<'_>>,
    ) -> Result<RankAttentionRun> {
        if arena.rank() != self.my_rank {
            return Err(Error::new(format!(
                "forward-device: rank {}'s attention step cannot run over rank {}'s arena",
                self.my_rank,
                arena.rank()
            )));
        }
        let admitted = self.ownership.admitted_requests();
        let mut run = RankAttentionRun::new(self.my_rank, self.ownership.cards(), admitted.clone());
        for &req in &admitted {
            match self.owned_attention_stage_for(req) {
                Ok(()) => {
                    let globals = arena
                        .alloc(req, blocks_per_request, &self.ownership)
                        .map_err(|e| Error::new(e.to_string()))?;
                    if let Some(route) = rows.as_ref() {
                        let positions = route
                            .positions
                            .iter()
                            .find(|entry| entry.request() == req)
                            .map(|entry| entry.tokens())
                            .ok_or_else(|| {
                                Error::new(format!(
                                    "forward-device: global request {req} has no KV footprint in \
                                     the row route input, so its rows cannot be addressed"
                                ))
                            })?;
                        let positions = u32::try_from(positions).map_err(|_| {
                            Error::new(format!(
                                "forward-device: global request {req} has {positions} KV \
                                 position(s), which does not fit u32"
                            ))
                        })?;
                        let (kv, indexer) = arena
                            .write_request_rows(
                                req,
                                &self.ownership,
                                positions,
                                route.layers,
                                route.full_layers,
                            )
                            .map_err(|e| Error::new(e.to_string()))?;
                        let (kv_reads, indexer_reads) = arena
                            .read_request_rows(
                                req,
                                &self.ownership,
                                positions,
                                route.layers,
                                route.full_layers,
                            )
                            .map_err(|e| Error::new(e.to_string()))?;
                        run.record_rows(kv, indexer, kv_reads, indexer_reads);
                    }
                    run.record_attended(req, globals);
                }
                Err(e) if is_ownership_refusal(&e) => {
                    if let Ok(globals) = arena.alloc(req, blocks_per_request, &self.ownership) {
                        return Err(Error::new(format!(
                            "forward-device: the stage gate refused global request {req} but the \
                             placement gate placed it as <{}>",
                            globals
                                .iter()
                                .map(|b| b.to_string())
                                .collect::<Vec<_>>()
                                .join(",")
                        )));
                    }
                    run.record_refused(req);
                }
                Err(e) => return Err(Error::new(e.to_string())),
            }
        }
        Ok(run)
    }

    /// The per-process top-k step: walk the admitted request set and
    /// run the frozen [`StampedTopkChain`] for **every request this process
    /// owns**, refusing each foreign request by name. It is the B4 entry point
    /// B5's launcher calls once per process and per layer.
    ///
    /// The chain belongs to this process, so the stamp it
    /// carries is `(self.forward_id, self.my_rank)`. `self.my_rank` is the only
    /// rank source -- a caller cannot pass one in -- and a set published by
    /// another process or in another forward is the frozen named refusal from
    /// [`crate::dp_attn::check_stamp`], never a silent reuse.
    ///
    /// Ordering per request, always: the ownership gate is decided on the host
    /// **before** `select` is called, so a foreign request's indexer-K / scores
    /// surface is never read here. `select` is only ever handed an owned request;
    /// it publishes the freshly computed index-set handle for it. A shared layer
    /// never recomputes: it takes the frozen `Reuse` step and the carry is read
    /// back, so a reused set is the one `begin` checked rather than a new read.
    pub fn run_owned_topk<T, F>(
        &self,
        chain: &mut StampedTopkChain<T>,
        layer: u16,
        mut select: F,
    ) -> Result<RankTopkRun>
    where
        F: FnMut(u32) -> Result<T>,
    {
        let admitted = self.ownership.admitted_requests();
        let mut run =
            RankTopkRun::new(self.my_rank, self.ownership.cards(), self.forward_id, admitted.clone());
        // One stamp for the whole step: the process that computes is this one, on
        // this forward. The rank is `my_rank`, never a request's owner, so a chain
        // published for another rank's request can never be presented as ours.
        let stamp = TopkStamp { forward_id: self.forward_id, owner_rank: self.my_rank };
        for (seq, &req) in admitted.iter().enumerate() {
            // The sequence slot is the request's index in the admitted batch: the
            // same value on every rank, derived from the one owner vector.
            let seq = seq as u32;
            match self.owner_rank_of(req) {
                Ok(owner) if owner == self.my_rank => {}
                Ok(_) => {
                    run.record_refused(req);
                    continue;
                }
                Err(e) => return Err(e),
            }
            let step = chain
                .begin(layer, seq, stamp)
                .map_err(|e| Error::new(e.to_string()))?;
            match step {
                LayerStep::Compute => {
                    let indices = select(req)?;
                    chain
                        .publish(layer, seq, indices, stamp)
                        .map_err(|e| Error::new(e.to_string()))?;
                    run.record_selected(req);
                }
                LayerStep::Reuse { from } => match chain.carry(seq) {
                    Some((carried, _)) if *carried == from => run.record_reused(req),
                    Some((carried, _)) => {
                        return Err(Error::new(format!(
                            "forward-device: the per-process top-k chain reused layer {from} for \
                             request {req} but the live carry is from layer {carried}"
                        )))
                    }
                    None => {
                        return Err(Error::new(format!(
                            "forward-device: the per-process top-k chain reused layer {from} for \
                             request {req} with no live carry"
                        )))
                    }
                },
            }
        }
        Ok(run)
    }

    /// Install the per-rank placement witnesses from `arena` (attention-scope
    /// witnesses 3-4).
    ///
    /// The witnesses are read from the arena's own [`RankArena::installed`] /
    /// [`RankArena::placement_refusals`] accessors rather than taken as literals,
    /// so the forward cannot be told a placement the arena does not report. An
    /// arena bound to another rank is refused by name: the rank axis has exactly
    /// one source, [`Self::my_rank`].
    pub fn install_placement<D: ArenaDevice>(&mut self, arena: &RankArena<D>) -> Result<()> {
        if arena.rank() != self.my_rank {
            return Err(Error::new(format!(
                "forward-device: placement witnesses for rank {} cannot be installed on rank {}",
                arena.rank(),
                self.my_rank
            )));
        }
        self.placement = Some(arena.witness());
        Ok(())
    }

    /// The five witnesses the attention-scope claim derives from, read
    /// from this run's own state: the ownership table's card count and
    /// foreign-request count, the per-rank placement witnesses, and the stage
    /// gate's step count.
    pub fn attention_scope_witness(&self) -> AttentionScopeWitness {
        AttentionScopeWitness::new(
            self.ownership.cards(),
            self.ownership.foreign_count(self.my_rank),
            self.kv.as_ref().and_then(|arena| match &arena.dev {
                KvBacking::Ranked(rank) => Some(rank.witness()),
                KvBacking::Plain(_) => None,
            }).or(self.placement).unwrap_or(PlacementWitness::not_installed()),
            self.attention_gated_steps,
        )
    }

    /// Whether this run's attention stage gate is load bearing, derived from the
    /// gate witness rather than declared: true only when a multi-card table is
    /// installed, the table really carries a foreign request for the gate to
    /// refuse, and at least one attention stage passed the gate. The single-card
    /// reference and the one-card default are both `false`.
    ///
    /// This is the **gate** half only: the stage attends only the requests its
    /// rank owns and refuses the rest by name. The **placement** half (per-card KV
    /// residency) is one process-wide arena in this driver until a per-rank
    /// [`RankArena`] is installed, which [`Self::attention_scope`] reports
    /// separately. The two halves are orthogonal, so a live gate never inflates
    /// the placement claim.
    pub fn attention_gate_owned(&self) -> bool {
        self.attention_scope_witness().gate_owned()
    }

    /// The placement scope of this run's attention half, **derived** from the five
    /// witnesses rather than declared: `owned` only when a
    /// per-rank arena is installed, its placement gate has actually refused, and
    /// the gate half is live; `replicated` otherwise. A state with no per-rank
    /// placement installed reports `replicated` -- the truthful current value --
    /// so the line can never claim a placement the numbers contradict. The
    /// derivation itself lives in [`AttentionScopeWitness::scope`].
    pub fn attention_scope(&self) -> &'static str {
        self.attention_scope_witness().scope()
    }

    /// The `glm53f-p5b-attention` honesty line: the attention half's placement
    /// scope, the gate witness, and every witness the scope was derived from, so
    /// the claim can be checked against the numbers instead of trusted. The
    /// `kv=` field is derived by the same quantity: `per-rank` iff the scope is
    /// `owned`, `single-process` otherwise. `peer=` is the sharded routed-expert
    /// plane's own mode (`sym`/`d2d`/`mixed`/`none`) from the arm's rounds, so a
    /// D2D fallback can never travel as the symmetric path.
    pub fn attention_line(&self) -> String {
        let witness = self.attention_scope_witness();
        let scope = witness.scope();
        format!(
            "glm53f-p5b-attention detail=scope={} gate={} cards={} rank={} gated_steps={} \
             foreign={} arena_installed={} placement_refusals={} kv_rows={} kv={} peer={}",
            scope,
            if witness.gate_owned() { "owned" } else { "none" },
            witness.cards(),
            self.my_rank,
            witness.attention_gated_steps(),
            witness.foreign_count(),
            if witness.placement().installed() { "yes" } else { "no" },
            witness.placement().placement_refusals(),
            witness.placement().kv_rows(),
            if scope == "owned" { "per-rank" } else { "single-process" },
            self.moe_shard_peer(),
        )
    }

    /// The peer mode of the installed sharded routed-expert arm, derived from its
    /// own round rows ([`shard_peer`]); `none` when the shard is not installed or
    /// never ran. This is the one value both the attention line and the arm
    /// provenance read, so a fallback cannot be labelled symmetric in one place
    /// and d2d in another.
    pub fn moe_shard_peer(&self) -> &'static str {
        self.moe_shard
            .as_ref()
            .map(|state| shard_peer(&state.layers))
            .unwrap_or("none")
    }

    /// The named refusal a foreign request produces at the attention stage, with
    /// no stage run and no counter moved. It is the product-code probe the
    /// sharded evidence uses to prove the gate is live in this run.
    pub fn check_attention_ownership(&self, req: u32) -> Result<()> {
        self.owned_device_kv()?
            .gate(req)
            .map_err(|e| Error::new(e.to_string()))
    }

    /// The rank that owns `req`, taken from the one ownership table.
    fn owner_rank_of(&self, req: u32) -> Result<u8> {
        self.ownership.owner_rank(req).map_err(|e| Error::new(e.to_string()))
    }

    // -----------------------------------------------------------------------
    // The eight-card sharded routed-expert step
    // -----------------------------------------------------------------------

    /// Install the eight-card sharded routed-expert step.
    ///
    /// After this, every sparse trunk layer's routed-expert half runs through
    /// [`MoeShardPlan`] / [`MoeShardDevice`]: each owner card computes only the
    /// `(token, slot)` cells its expert owns, through the four-slot wire path, and
    /// the home card re-accumulates them in router slot order -- the host replay
    /// [`MoeShardPlan::replay_combine`] is the single-card f64 accumulator. The
    /// attention half, the dense layers and the shared expert stay replicated on
    /// the home card, exactly as the single-card path runs them.
    ///
    /// `source` is where each owner card's real FP8 weights and block scales come
    /// from; it is the same checkpoint entry the streamed upload feeds the
    /// single-card path. A synthetic source is allowed for a wiring probe and is
    /// the caller's to name.
    ///
    /// The single-card path (`moe_shard == None`) is untouched: this is the only
    /// switch, and installing it is what makes the trunk an eight-card run.
    pub fn install_moe_shard(
        &mut self,
        cards: u32,
        source: Box<dyn ExpertTensorSource + Send + Sync>,
    ) -> Result<()> {
        if cards < 2 {
            return Err(Error::new(format!(
                "forward-device: a sharded MoE step needs at least two cards, got {cards}"
            )));
        }
        let dims = TrunkDims::resolve(&self.shapes)?;
        let hidden = dims.hidden;
        if hidden as u64 != EP8_HIDDEN {
            return Err(Error::new(format!(
                "forward-device: the sharded MoE step is the {EP8_HIDDEN}-wide expert plan, the \
                 trunk hidden width is {hidden}"
            )));
        }
        if self.cfg.top_k != ROUTED_TOP_K as u32 {
            return Err(Error::new(format!(
                "forward-device: the sharded MoE step routes the top-{ROUTED_TOP_K} selection, \
                 the configuration routes top-{}",
                self.cfg.top_k
            )));
        }
        let inter = u32::try_from(EP8_MOE_INTER).map_err(|_| {
            Error::new(format!(
                "forward-device: the expert intermediate width {EP8_MOE_INTER} does not fit u32"
            ))
        })?;
        let compute = ExpertExecutor::new(cards, hidden, inter, source)?;
        self.moe_shard = Some(MoeShardState {
            cards,
            hidden,
            inter,
            compute,
            round: None,
            round_allocations: 0,
            round_reuses: 0,
            reuse_round: crate::ep8_moe::reuse_round(std::env::var("GLM53F_EP8_REUSE_ROUND").ok().as_deref())?,
            layers: Vec::new(),
        });
        Ok(())
    }

    /// Remove the sharded step: every later pass is the single-card reference again.
    /// Bind this attention context to its single shared EP8 group endpoint.
    pub fn install_dp8_moe(&mut self, peer: crate::dp8_moe::Dp8MoePeer) -> Result<()> {
        if peer.owner() != self.my_rank || self.attention_request() != self.my_rank as u32 ||
            self.ownership.cards() != 8 || !matches!(self.kv.as_ref().map(|kv| &kv.dev), Some(KvBacking::Ranked(_))) ||
            self.moe_shard.is_some() || self.dp8_moe.is_some() {
            return Err(Error::new("forward-device: invalid or duplicate DP8 endpoint binding"));
        }
        self.dp8_moe = Some(peer);
        Ok(())
    }

    pub fn clear_moe_shard(&mut self) {
        self.moe_shard = None;
    }

    /// Whether the eight-card sharded step is installed.
    pub fn has_moe_shard(&self) -> bool {
        self.moe_shard.is_some()
    }

    /// The arm witness of the installed sharded expert compute: which GEMM its
    /// per-cell projections ran and how many it actually served.
    pub fn moe_shard_gemm_line(&self) -> String {
        self.moe_shard
            .as_ref()
            .map(MoeShardState::gemm_witness_line)
            .unwrap_or_else(|| {
                "glm53f-p5b-expert-arm detail=arm=none calls=0 judge=none".to_string()
            })
    }

    /// The per-layer sharded-round reports of the passes that ran with the step
    /// installed, in layer order.
    pub fn moe_shard_reports(&self) -> &[MoeShardReport] {
        self.moe_shard
            .as_ref()
            .map(|s| s.layers.as_slice())
            .unwrap_or(&[])
    }

    /// Drop the recorded sharded-round reports, so one pass's evidence is not mixed
    /// with the next pass's.
    pub fn clear_moe_shard_reports(&mut self) {
        if let Some(state) = self.moe_shard.as_mut() {
            state.layers.clear();
        }
    }

    /// Install the policy before the first forward; published index carries must
    /// never outlive a policy change.
    pub fn set_all_selected_order(&mut self, order: indexer::AllSelectedOrder) -> Result<()> {
        if self.forward_id != 0 || self.index_carry.is_some() {
            return Err(Error::new("DSA order must be installed before the first forward"));
        }
        self.all_selected_order = order;
        Ok(())
    }

    pub fn all_selected_order(&self) -> indexer::AllSelectedOrder {
        self.all_selected_order
    }

    /// Capture each layer's hidden row during the next pass.
    ///
    /// The row is the one [`Self::observe_layer`] already reads back; capturing it
    /// lets a caller install the single-card pass's rows as the reference of the
    /// eight-card pass and read the per-layer `rel` off [`Self::drift_lines`]. It is
    /// an observation and the flag is off by default.
    pub fn capture_layer_rows(&mut self, on: bool) {
        self.capture_rows = on;
        if !on {
            self.captured_rows.clear();
        }
    }

    /// Take the rows captured during the last pass, in layer order.
    pub fn take_captured_rows(&mut self) -> Vec<(u16, Vec<f32>)> {
        std::mem::take(&mut self.captured_rows)
    }

    /// The plan's routed-expert schedule: every non-global layer with whether it
    /// carries a routed expert (a non-empty streamed expert window). One source
    /// for the EP8 ordinal and for the eight-card arm's layer count.
    fn routed_schedule(&self) -> Vec<(u16, bool)> {
        self.plan
            .layers
            .iter()
            .filter(|l| l.layer != GLOBAL_LAYER)
            .map(|l| (l.layer, !l.streamed.is_empty()))
            .collect()
    }

    /// The number of routed-expert trunk layers the installed plan routes. The
    /// eight-card arm must cover every one of them; the producer's arm witness
    /// reads this value, so a short arm cannot claim `arm8=8cards`.
    pub fn routed_layer_count(&self) -> usize {
        self.routed_schedule()
            .iter()
            .filter(|(_, sparse)| *sparse)
            .count()
    }

    /// The EP8 plan layer index of a trunk layer.
    ///
    /// The routed-expert plan spans the model's MoE layers (the sparse trunk layers
    /// plus the MTP head layer, [`EP8_LAYERS`]). A dense trunk layer carries no
    /// routed expert, so it has no index; the index of a sparse layer is the count
    /// of sparse layers below it. The owner table is the uniform `expert % cards`
    /// rule, which is layer-invariant, so the index only has to be in range and
    /// distinct per routed layer -- both of which are checked here rather than
    /// assumed.
    ///
    /// This is the single gate between the eager trunk and the sharded step: it
    /// refuses a dense layer by name **before** any `model.layers.<l>.mlp.experts.*`
    /// name can be built, which is the constructive negative the sharded-expert gate pins.
    fn ep8_layer_of(&self, layer: u16) -> Result<u32> {
        ep8_layer_index(&self.routed_schedule(), layer)
    }

    /// Stage an owned activation only after its producing stream completes.
    fn dp8_routed_device(
        &mut self, stream: &Stream, layer: u16, h3: &DeviceBuf,
        picked: &[u32], wts: &[f32],
    ) -> Result<DeviceBuf> {
            let ordinal = self.ep8_layer_of(layer)?;
            let hidden = TrunkDims::resolve(&self.shapes)?.hidden;
            if self.dp8_moe.as_ref().expect("installed DP8 peer").uses_device_payload() {
                let owner = self.dp8_moe.as_ref().expect("installed DP8 peer").owner();
                if h3.device() != owner as i32 || h3.bytes() < hidden as usize * 4 {
                    return Err(Error::new("forward-device: invalid DP8 device activation owner or extent"));
                }
                let mut staged = DeviceBuf::alloc(hidden as usize * 4).map_err(host_error)?;
                let complete = Event::new_disable_timing().map_err(host_error)?;
                // Both owners remain live until this producing stream completes.
                let copied = unsafe {
                    glm53f_kernels::d2d_async(stream, staged.ptr_mut(), h3.ptr(), hidden as usize * 4)
                };
                if let Err(failure) = fence_kernel_writes(stream, &complete, "DP8 owned D2D contribution") {
                    eprintln!("forward-device: DP8 staging final fence failed: {failure}; aborting with live storage");
                    std::process::abort();
                }
                copied.map_err(host_error)?;
                return self.dp8_moe.as_mut().expect("installed DP8 peer").compute_device(
                    self.forward_id, ordinal, layer as u32, staged, picked.to_vec(), wts.to_vec(),
                );
            }
            sync_kernel_writes(stream, "DP8 activation contribution")?;
            let row = h3.read_f32(hidden as usize).map_err(host_error)?;
            let values = self.dp8_moe.as_mut().expect("installed DP8 peer").compute(
                self.forward_id, ordinal, layer as u32, row, picked.to_vec(), wts.to_vec(),
            )?;
            let mut output = DeviceBuf::alloc(hidden as usize * 4).map_err(host_error)?;
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            output.write(0, &bytes).map_err(host_error)?;
            Ok(output)
    }

    /// The routed-expert half of one sparse layer through the eight-card sharded
    /// step: build the layer's partition from the live router selection, stage the
    /// layer's activation row, run the owned-only round over the wire path, replay
    /// the home accumulation in slot order and upload the replayed row.
    ///
    /// Every failure is named and nothing is fabricated: a layer whose plan cannot
    /// be built, whose dispatch row cannot be read back or whose round cannot run
    /// returns the named error instead of a zero row.
    fn moe_shard_routed_device(
        &mut self,
        stream: &Stream,
        layer: u16,
        h3: &DeviceBuf,
        picked: &[u32],
        wts: &[f32],
    ) -> Result<DeviceBuf> {
        if self.dp8_moe.is_some() {
            return self.dp8_routed_device(stream, layer, h3, picked, wts);
        }
        let state = self.moe_shard.as_ref().ok_or_else(|| {
            Error::new("forward-device: the sharded MoE step is not installed")
        })?;
        let (cards, hidden, inter) = (state.cards, state.hidden, state.inter);
        if picked.len() != ROUTED_TOP_K as usize || wts.len() != picked.len() {
            return Err(Error::new(format!(
                "forward-device: layer {layer} hands the sharded step {} id(s) / {} weight(s), \
                 the top-{ROUTED_TOP_K} contract needs {} of each",
                picked.len(),
                wts.len(),
                ROUTED_TOP_K
            )));
        }
        // The gate first, before any `experts.` name or geometry is looked up: a
        // dense trunk layer has no routed expert, and the sharded step must refuse
        // it by name instead of asking the shape index or the load plan for a
        // tensor that cannot exist. This is the constructive negative G-P5B-25
        // pins on hardware and in the sandbox.
        let ep8_layer = self.ep8_layer_of(layer)?;
        // The per-card scratch is sized from the plan's expert geometry, so the layer's
        // own gate weight must declare that geometry; a checkpoint whose expert width
        // differs would otherwise be written past the scratch. The single-card walk
        // reads the same shape, so this cannot disagree with the reference.
        let gate_name = format!("model.layers.{layer}.mlp.experts.0.gate_proj.weight");
        let gate_shape = self.shapes.get(&gate_name).ok_or_else(|| {
            Error::new(format!(
                "forward-device: the shape index has no {gate_name}; the sharded MoE step \
                 cannot size its expert scratch"
            ))
        })?;
        if gate_shape.in_dim != hidden || gate_shape.out_dim != inter {
            return Err(Error::new(format!(
                "forward-device: layer {layer} expert gate is [{}, {}], the sharded step's \
                 [{inter}, {hidden}] expert geometry",
                gate_shape.out_dim, gate_shape.in_dim
            )));
        }
        // The router ran on `stream`; the dispatch row is read back on the per-thread
        // default stream, which is not ordered with it, so fence first -- exactly the
        // discipline the router-selection readback above uses.
        sync_kernel_writes(stream, &format!("layer {layer} sharded MoE dispatch row"))?;
        let row = h3.read_f32(hidden as usize).map_err(|e| {
            Error::new(format!(
                "forward-device: layer {layer} sharded MoE dispatch readback failed: {e}"
            ))
        })?;
        // One decode row: the single token is home on the trunk's card (0).
        let owners = [0u8; 1];
        // Two layer numbers, deliberately distinct: `ep8_layer` indexes the
        // owner/wire plane (the sparse-layer ordinal), while the checkpoint names
        // the routed experts of the **trunk** layer. Handing the ordinal to the
        // expert source is what made the first eight-card lease read
        // `model.layers.0.mlp.experts.*` while running trunk layer 3 (layer 0 is
        // dense and owns no routed expert).
        let plan = MoeShardPlan::build(cards, ep8_layer, 1, picked, wts, &owners)?
            .with_tensor_layer(layer as u32);
        let gate_owned = self.attention_gate_owned();
        let state = self
            .moe_shard
            .as_mut()
            .ok_or_else(|| Error::new("forward-device: the sharded MoE step vanished mid-layer"))?;
        if !state.reuse_round { state.round = None; }
        match &mut state.round {
            Some(device) => {
                device.reset_plan(plan.clone())?;
                state.round_reuses += 1;
            }
            slot @ None => {
                *slot = Some(if state.reuse_round {
                    MoeShardDevice::alloc_reusable(plan.clone())?
                } else {
                    MoeShardDevice::alloc(plan.clone())?
                });
                state.round_allocations += 1;
            }
        }
        let device = state.round.as_mut().expect("installed round");
        device.set_attention_gate_owned(gate_owned);
        device.upload_token_rows(&[row])?;
        let report = device.run(&mut state.compute)?;
        state.layers.push(report);
        // The home card's combine slot holds the owner outputs in the accumulation
        // walk order; the replay is the single-card f64 accumulator, narrowed once.
        let comb = device.read_comb_rows(0)?;
        let rows = plan.combine_rows(0).to_vec();
        let mut per_cell: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cards as usize];
        for (i, r) in rows.iter().enumerate() {
            let cell = r.card as usize;
            let at = r.src_row as usize;
            if per_cell[cell].len() <= at {
                per_cell[cell].resize(at + 1, Vec::new());
            }
            per_cell[cell][at] = comb[i].clone();
        }
        if !state.reuse_round { state.round = None; }
        let replayed = plan.replay_combine(&per_cell)?;
        let routed_row = replayed.first().ok_or_else(|| {
            Error::new("forward-device: the sharded MoE replay produced no token row")
        })?;
        let mut routed = DeviceBuf::alloc(hidden as usize * 4).map_err(host_error)?;
        let bytes: Vec<u8> = routed_row.iter().flat_map(|v| v.to_le_bytes()).collect();
        routed.write(0, &bytes).map_err(|e| {
            Error::new(format!(
                "forward-device: layer {layer} sharded MoE routed-row upload failed: {e}"
            ))
        })?;
        Ok(routed)
    }

    /// The gate around the device KV read entries.
    ///
    /// The device forward reaches `read_mla` / `read_indexer_k` only through
    /// this wrapper, so the bare entries have exactly one caller and a cross-rank
    /// read is refused by name before any launch.
    fn owned_device_kv(&self) -> Result<OwnedDeviceKv<'_>> {
        let arena = self.kv.as_ref().ok_or_else(|| {
            Error::new("forward-device: a device KV read needs the installed paged arena")
        })?;
        OwnedDeviceKv::new(&arena.dev, &self.ownership, self.my_rank)
            .map_err(|e| Error::new(e.to_string()))
    }

    pub fn transfer_plan(&self) -> &ForwardTransferPlan {
        &self.transfer
    }

    pub fn ledger(&self) -> &ResidencyLedger {
        &self.ledger
    }

    pub fn resident_arena(&self) -> &WeightArena {
        self.r2_source_exposed.set(true);
        if self.r2_enabled() {
            self.r2_poisoned.set(true);
        }
        &self.resident
    }

    /// Resolve one global ([`GLOBAL_LAYER`]) resident tensor into a non-owning device view
    /// plus its checkpoint geometry.
    ///
    /// This is the entrance the layer-78 MTP entry table reads the trunk `lm_head.weight`
    /// through (step 8 of the draft chain): the same global plan slot
    /// [`Self::compute_head`] reads, so the trunk head has one source inside the driver and
    /// no second, private path. A plan without the global entry, a global set that does not
    /// carry the tensor, a duplicated slot or a loader plan without the tensor's 2-D geometry
    /// is refused by name.
    pub fn global_resident_view(&self, name: &str) -> Result<GlobalResidentView> {
        let global = self
            .plan
            .layers
            .iter()
            .find(|layer| layer.layer == GLOBAL_LAYER)
            .ok_or_else(|| {
                Error::new(
                    "forward-device: the plan has no global layer entry, so the global resident \
                     tensors (model.norm / lm_head) have no slot",
                )
            })?;
        let slot = global_resident_tensor(&global.resident, name)?;
        let shape = self.shapes.get(name).ok_or_else(|| {
            Error::new(format!(
                "forward-device: the loader plan declares no 2-D geometry for {name}, so the \
                 global resident slot {} cannot be sized as a GEMV weight",
                slot.name
            ))
        })?;
        if shape.in_dim == 0 || shape.out_dim == 0 {
            return Err(Error::new(format!(
                "forward-device: {name} declares a zero dimension (out_dim {}, in_dim {})",
                shape.out_dim, shape.in_dim
            )));
        }
        Ok(GlobalResidentView {
            name: name.to_string(),
            buf: self.resident.view(slot),
            in_dim: shape.in_dim,
            out_dim: shape.out_dim,
        })
    }

    pub fn streamed_arena(&self) -> &WeightArena {
        &self.streamed
    }

    pub fn rope(&self) -> &RopeResidency {
        &self.rope
    }

    pub fn ring(&self) -> &UploadRing {
        &self.ring
    }

    /// The phase-level timing of the last pass (observation only, `judge=none`).
    pub fn phase_ledger(&self) -> &PhaseLedger {
        &self.phase
    }

    /// The per-phase `glm53f-phase-time` lines of the last pass, summary last.
    pub fn phase_time_lines(&self) -> Vec<String> {
        let mut lines = self.phase.lines();
        lines.push(self.phase.summary_line());
        lines
    }

    /// The structural staging/overlap description of the last pass: the window
    /// count, whether the prefetch actually fired, and the arena need.
    pub fn schedule_line(&self) -> String {
        format!(
            "forward-device schedule windows={} prefetch={} prefetch_hits={} prefetch_skips={} \
             arena_bytes={} staging_threads={} judge=none",
            self.cfg.windows,
            if self.phase.prefetched() { "on" } else { "off" },
            self.phase.prefetch_hits,
            self.phase.prefetch_skips,
            self.plan.streamed_arena_bytes,
            MAX_STAGE_THREADS
        )
    }

    /// The device logits row length of the last pass, `0` when no head ran.
    pub fn logits_rows(&self) -> u32 {
        self.logits_rows
    }

    /// Prepare the rank's greedy reduction once before the first decode pass.
    pub fn prepare_r5_device_greedy(&mut self) -> Result<()> {
        use glm53f_kernels::glm53f::r5_greedy::Workspace;
        if self.r5_greedy.is_none() {
            let vocab = self.shapes.get("lm_head.weight")
                .ok_or_else(|| Error::new("device greedy requires the lm_head shape"))?.out_dim;
            self.r5_greedy = Some(Workspace::new(vocab).map_err(kernel)?);
        }
        self.r5_greedy_forward = None;
        self.r5_greedy_delivered.set(None);
        self.r5_greedy_enabled = true;
        Ok(())
    }

    fn launch_r5_device_greedy(&mut self, stream: &Stream, logits: &DeviceBuf, vocab: u32) -> Result<()> {
        if self.r5_greedy_enabled {
            let workspace = self.r5_greedy.as_mut()
                .expect("device greedy enable requires a prepared workspace");
            if let Err(error) = workspace.launch(stream, logits, vocab) {
                // CUB can report an error after partially submitting the reduction.
                if !CaptureGuard::active() && sync_kernel_writes(stream, "device greedy launch failure").is_err() {
                    eprintln!("device greedy could not drain its producer stream");
                    std::process::abort();
                }
                return Err(kernel(error));
            }
            self.r5_greedy_forward = Some(self.forward_id);
        }
        Ok(())
    }

    /// End decode sampling before reusing the rank for another request's prefill.
    pub fn finish_r5_device_greedy(&mut self) {
        self.r5_greedy_enabled = false;
        self.r5_feedback_step = false;
        self.r5_greedy_delivered.set(None);
        self.r5_greedy_forward = None;
    }

    /// Read the token produced by the most recent successful head and exit drain.
    pub fn read_r5_device_greedy(&self) -> Result<u32> {
        use glm53f_kernels::glm53f::r5_greedy::Reduced;
        let workspace = self.r5_greedy.as_ref()
            .filter(|_| self.r5_greedy_forward == Some(self.forward_id))
            .ok_or_else(|| Error::new("device greedy did not run for this forward"))?;
        match workspace.read_after_drain().map_err(kernel)? {
            Reduced::Token(id) => {
                self.r5_greedy_delivered.set(Some(self.forward_id));
                Ok(id)
            },
            Reduced::NonFinite(id) => Err(Error::new(format!("sampling: logits[{id}] is non-finite"))),
        }
    }

    /// Copy the last pass's device logits back to the host as raw f32 bytes.
    ///
    /// The E8 evidence line's `logits_sha` is the FNV-1a 64 of exactly these bytes
    /// (the device logits buffer's f32 bytes, an identity
    /// fingerprint). `Ok(None)` means no head layer produced logits, which the
    /// producer must treat as a failed forward rather than an empty success.
    pub fn read_logits_bytes(&self) -> Result<Option<Vec<u8>>> {
        let Some(buf) = &self.logits else {
            return Ok(None);
        };
        let mut bytes = vec![0u8; buf.bytes()];
        buf.read(0, &mut bytes).map_err(|e| {
            Error::new(format!(
                "forward-device: the device logits readback failed: {e}"
            ))
        })?;
        Ok(Some(bytes))
    }

    /// The named observation line, plus the rope residency.
    pub fn named_line(&self) -> String {
        format!(
            "{} rope_bytes={} rope_chunks={} windows={} norm_widen_bytes={} norm_widen_tensors={} \
             {} {}",
            self.ledger.named_line(),
            self.rope.bytes(),
            self.rope.chunks(),
            self.cfg.windows,
            self.widen_bytes,
            self.norm_widen.len(),
            self.cfg.compute.named_line(),
            self.ring.overlap_line()
        )
    }

    /// Cold start: register and upload the resident set once.
    ///
    /// The resident bytes are counted as uploads (they do travel H2D once) but not
    /// through [`ResidencyLedger::record_upload`], because the resident set is still
    /// held at the end of the pass: `resident_initial == resident_final` is what
    /// keeps the conservation identity about the *streamed* arena.
    pub fn cold_start(&mut self, src: &mut impl HostBytes) -> Result<()> {
        self.r2_refuse_rebind("resident upload")?;
        if CaptureGuard::active() {
            return Err(eager_in_capture());
        }
        let slots: Vec<TensorSlot> = self
            .plan
            .layers
            .iter()
            .flat_map(|l| l.resident.iter().cloned())
            .collect();
        self.resident.register(slots.clone())?;
        // Read in batches of about COLD_READ_BATCH bytes through `bytes_for_many`, so a
        // source that reads independent tensors in parallel can; upload in slot order.
        const COLD_READ_BATCH: usize = 2 << 30;
        let mut start = 0;
        while start < slots.len() {
            let mut end = start;
            let mut batch_bytes = 0usize;
            while end < slots.len() && (end == start || batch_bytes + slots[end].len <= COLD_READ_BATCH) {
                batch_bytes += slots[end].len;
                end += 1;
            }
            let requests: Vec<(String, usize)> =
                slots[start..end].iter().map(|slot| (slot.name.clone(), slot.len)).collect();
            let batch = src.bytes_for_many(&requests)?;
            if batch.len() != requests.len() {
                return Err(Error::new("forward-device: resident batch read count changed"));
            }
            for (slot, bytes) in slots[start..end].iter().zip(batch) {
                if bytes.len() != slot.len {
                    return Err(Error::new(format!(
                        "forward-device: {} read {} bytes, the residency plan declares {}",
                        slot.name,
                        bytes.len(),
                        slot.len
                    )));
                }
                self.resident.upload(slot, &bytes)?;
                self.ledger.h2d_calls += 1;
                self.ledger.h2d_bytes = self.ledger.h2d_bytes.saturating_add(slot.len as u64);
            }
            start = end;
        }
        let resident_bytes: u64 = self.resident.slots().iter().map(|s| s.len as u64).sum();
        self.ledger.resident_bytes = resident_bytes;
        self.ledger.layer_bytes_uploaded = self
            .ledger
            .layer_bytes_uploaded
            .saturating_add(resident_bytes);
        self.ledger.peak_resident_bytes = resident_bytes;
        if let Some(path) = std::env::var_os("GLM53F_R5_NATIVE_MLA_DIR") {
            self.prepare_r5_native_mla(std::path::Path::new(&path))?;
        }
        Ok(())
    }

    /// The window base offset of the layer at transfer index `i`.
    fn window_base(&self, i: usize) -> usize {
        if self.cfg.windows <= 1 {
            0
        } else {
            (i % self.cfg.windows) * self.plan.streamed_arena_bytes as usize
        }
    }

    /// The layer-local slots of one layer, shifted into its arena window.
    fn window_slots(&self, i: usize, lt: &LayerTransfer) -> Vec<TensorSlot> {
        let base = self.window_base(i);
        lt.slots
            .iter()
            .map(|s| TensorSlot {
                name: s.name.clone(),
                off: base + s.off,
                len: s.len,
            })
            .collect()
    }

    /// Transfer one layer into its window and return the ring slot used, when the
    /// asynchronous path ran.
    ///
    /// With `async_copy` the bytes go through the pinned ring on the dedicated copy
    /// stream and the fork event is recorded; otherwise the synchronous pinned write
    /// path is used (the sandbox path). The ring/fork/done structure is present in
    /// both, because it is what the overlap structure is made of.
    fn transfer_layer(
        &mut self,
        i: usize,
        lt: &LayerTransfer,
        src: &mut impl HostBytes,
    ) -> Result<Option<usize>> {
        let async_copy = self.cfg.async_copy;
        self.transfer_layer_mode(i, lt, src, async_copy)
    }

    /// [`Self::transfer_layer`] with the transport chosen by the caller.
    ///
    /// The pass uses the configuration's transport (the overlap schedule). The on-demand
    /// staging ([`Self::stage_layer_window`]) uses the synchronous pinned write: it runs
    /// outside a pass, so there is no compute stream to order the ring's fork event
    /// against, and the bytes must be in the arena when it returns. Both arms read the
    /// same slots through [`HostBytes::bytes_for_many`] and write them at the same
    /// offsets, so the arena content is identical.
    fn transfer_layer_mode(
        &mut self,
        i: usize,
        lt: &LayerTransfer,
        src: &mut impl HostBytes,
        async_copy: bool,
    ) -> Result<Option<usize>> {
        let slots = self.window_slots(i, lt);
        if lt.window_bytes > self.plan.streamed_arena_bytes {
            return Err(layer_needs(
                lt.layer,
                lt.window_bytes,
                self.plan.streamed_arena_bytes,
            ));
        }
        self.streamed.register(slots.clone())?;
        // A dense layer has no streamed window: nothing is copied, so it must not rotate the
        // ring (the pinned staging buffer) either. Consuming a slot here desynchronises the
        // ring's `done` events from the layers that actually copy, which is what let the
        // first streamed layer's window be overwritten before it was read.
        if slots.is_empty() {
            return Ok(None);
        }
        // The arena window this layer is about to write must not be one the compute stream is
        // still reading. The fence is keyed by WINDOW: with one window every streamed layer
        // targets the same bytes, while the ring slot rotates over `COPY_RING_DEPTH` layers,
        // so a ring-slot-keyed wait can name a layer that never touched the window (and, for
        // the dense layers before the first streamed one, a slot whose compute was never
        // recorded at all). Order the copy after the reader, or -- on the synchronous path --
        // wait for it on the host; the bytes must be in the arena when this returns.
        if async_copy {
            self.window_fence
                .wait_for_window(i, lt.layer, self.ring.copy_stream())?;
        } else {
            self.window_fence.wait_for_window_host(i, lt.layer)?;
        }
        // The host phase is the checkpoint read plus the host widen/dequant; it is
        // timed separately from the H2D submit because that is the split the report
        // needs (`cores_busy` shows whether the read used one core or several).
        let reqs: Vec<(String, usize)> = slots
            .iter()
            .map(|s| (s.name.clone(), s.len))
            .collect();
        let host_clock = self.phase.start();
        let bytes = src.bytes_for_many(&reqs)?;
        self.phase.stop(host_clock, Phase::Host);
        if bytes.len() != slots.len() {
            return Err(Error::new(format!(
                "forward-device: layer {} asked for {} tensors and the source returned {}",
                lt.layer,
                slots.len(),
                bytes.len()
            )));
        }
        let h2d_clock = self.phase.start();
        if async_copy {
            let ring_slot = self.ring.next_slot()?;
            for (tensor, (slot, slot_bytes)) in slots.iter().zip(bytes.iter()).enumerate() {
                let mut view = self.streamed.view(slot);
                // Every tensor of one layer shares the layer's ring slot, so the pinned
                // stage is refilled once per tensor: the submit's staging lease is what
                // keeps tensor `k`'s copy from reading tensor `k+1`'s bytes.
                self.ring.submit(
                    ring_slot,
                    &mut view,
                    slot_bytes,
                    StageCopy {
                        layer: lt.layer,
                        tensor: tensor as u32,
                    },
                )?;
            }
            // The staging witness (observation only): remember the first streamed slot's
            // host digest so the layer body (or the router's refusal, for any layer) can
            // prove whether the arena holds the plan's bytes.
            if self.handoff_witness.is_some() {
                if let (Some(slot), Some(first)) = (slots.first(), bytes.first()) {
                    self.stage_witness = Some(StageWitness {
                        layer: lt.layer,
                        name: slot.name.clone(),
                        len: slot.len,
                        host_digest: fnv1a64_bytes(first),
                    });
                }
            }
            self.phase.stop(h2d_clock, Phase::H2d);
            Ok(Some(ring_slot))
        } else {
            for (slot, slot_bytes) in slots.iter().zip(bytes.iter()) {
                self.streamed.upload(slot, slot_bytes)?;
            }
            self.phase.stop(h2d_clock, Phase::H2d);
            Ok(None)
        }
    }

    /// The streamed slots of one layer's window, from the transfer plan.
    ///
    /// The layer-78 MTP device leg needs the head layer's routed-expert slots before any
    /// pass runs; this is the read-only view of the same enumeration the trunk pass
    /// uploads, so a caller can check the family (or a gate can judge it) without a
    /// second enumeration. A layer the configuration does not run is a named refusal.
    pub fn streamed_layer_slots(&self, layer: u16) -> Result<Vec<TensorSlot>> {
        Ok(self
            .transfer
            .layer(layer)?
            .slots
            .iter()
            .map(|s| TensorSlot {
                name: s.name.clone(),
                off: s.off,
                len: s.len,
            })
            .collect())
    }

    /// The byte length of the window [`Self::stage_layer_window`] staged for `layer`, or
    /// `None` when it has not staged one. Observation for the lease's own report; the
    /// device body reads the arena through [`Self::streamed_view`], never through this.
    pub fn staged_window_bytes(&self, layer: u16) -> Option<u64> {
        self.staged_windows.get(&layer).copied()
    }

    /// Install the cross-step routed-expert cache.
    ///
    /// With the cache installed, a sparse layer's whole streamed window is no longer
    /// staged before its body. The router runs first (it only needs the resident gate and
    /// the post-attention normed row), and the selected experts are staged on demand:
    /// a resident set is served from the layer arena without a read, a miss goes through
    /// the same `HostBytes::bytes_for_many` entrance and the same `UploadRing` (with its
    /// [`StageLease`]) the whole-window pass uses. The cache is bounded and persists
    /// across [`Self::run`] calls, which is the decode-step reuse.
    ///
    /// Only the device forward can stage on demand (the sandbox transfer-only mode has no
    /// router), so a non-device configuration is a named refusal.
    pub fn enable_expert_cache(&mut self, max_experts: usize) -> Result<()> {
        if !self.cfg.compute.is_device() {
            return Err(Error::new(
                "forward-device: the cross-step expert cache needs the device forward (the \
                 router selects the experts on demand); transfer-only/head-only cannot fill it",
            ));
        }
        if !self.staged_windows.is_empty() {
            return Err(Error::new(
                "forward-device: stage_layer_window already staged a layer; the cross-step \
                 expert cache owns the streamed slot table, so the two staging paths cannot \
                 be mixed",
            ));
        }
        let cache = ExpertWindowCache::from_plan(&self.plan, max_experts)?;
        self.streamed.register(Vec::<TensorSlot>::new())?;
        self.expert_cache = Some(cache);
        self.lazy_events.clear();
        Ok(())
    }

    /// Install the cache from its environment switches.
    ///
    /// Returns `true` when the cache is installed, `false` when
    /// `GLM53F_P5B_LAZY_EXPERTS=0` disabled it explicitly. An unparsable switch is a named
    /// refusal.
    pub fn enable_expert_cache_from_env(&mut self) -> Result<bool> {
        match ExpertWindowCache::from_env(&self.plan)? {
            Some(cache) => {
                if !self.cfg.compute.is_device() {
                    return Err(Error::new(
                        "forward-device: the cross-step expert cache needs the device forward",
                    ));
                }
                self.streamed.register(Vec::<TensorSlot>::new())?;
                self.expert_cache = Some(cache);
                self.lazy_events.clear();
                Ok(true)
            }
            None => {
                self.expert_cache = None;
                Ok(false)
            }
        }
    }

    /// Whether a cross-step expert cache is installed.
    pub fn has_expert_cache(&self) -> bool {
        self.expert_cache.is_some()
    }

    /// The cache's evidence counters (`cache=off` when none is installed).
    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.expert_cache
            .as_ref()
            .map(ExpertWindowCache::stats)
            .unwrap_or_else(disabled_stats)
    }

    /// The cache's named evidence line.
    pub fn expert_cache_line(&self) -> String {
        match &self.expert_cache {
            Some(cache) => cache.line(),
            None => "glm53f-p5b-expert-cache detail=cache=off".to_string(),
        }
    }

    /// The number of experts staged by the lazy path for `layer` in the last pass.
    pub fn lazy_experts(&self, layer: u16) -> usize {
        self.lazy_layer_experts.get(&layer).copied().unwrap_or(0)
    }

    /// The bytes staged by the lazy path for `layer` in the last pass.
    pub fn lazy_bytes(&self, layer: u16) -> u64 {
        self.lazy_layer_bytes.get(&layer).copied().unwrap_or(0)
    }

    /// Whether the current layer arena holds a streamed slot whose name ends in `suffix`.
    ///
    /// The read-only twin of [`Self::streamed_view`]'s lookup: a caller that must report
    /// whether a staged window really holds a tensor (rather than that the plan declares
    /// it) asks here.
    pub fn streamed_window_holds(&self, suffix: &str) -> bool {
        self.streamed.slots().iter().any(|s| s.name.ends_with(suffix))
    }

    /// Stage one streamed layer window **on demand** into the reusable layer arena.
    ///
    /// The MTP head (layer 78 in `cfg.layers`, `cfg.mtp_head = true`) is a layer of the
    /// eager transfer plan, but the layer-78 device leg calls
    /// [`Self::compute_layer_with_indexer_cache`] directly instead of running a whole
    /// pass, so the window would otherwise hold no slots and the `moe` op would refuse at
    /// [`Self::streamed_view`] ("the layer arena does not hold it"). This entrance fills
    /// exactly that window.
    ///
    /// It is the trunk's own path, not a parallel one: the slots are the plan's
    /// `LayerPlan.streamed_slots()` for the layer (via `ForwardTransferPlan::layer`), the
    /// bytes come from `HostBytes::bytes_for_many` (the registered parallel host path,
    /// `ep8_moe::MULTI_CARD_HOST_RULE`), and the upload is [`Self::transfer_layer`].
    /// There is no private enumeration and no serial multi-tensor host read.
    ///
    /// Named refusals, all before any arena write: a layer the transfer plan does not run,
    /// a layer whose streamed set is empty (no `LayerPlan.streamed` family to stage), and a
    /// second staging of a layer this entrance already staged (one streamed weight source
    /// per layer -- a duplicate staging path is refused, not merged).
    ///
    /// The staging uses the synchronous pinned write rather than the pass's ring: it runs
    /// outside a pass, so there is no compute stream to order the ring's fork event
    /// against, and the caller may compute on any stream once this returns. The host read
    /// is still the one batched `bytes_for_many` call.
    pub fn stage_layer_window(&mut self, layer: u16, src: &mut impl HostBytes) -> Result<u64> {
        if self.expert_cache.is_some() {
            return Err(Error::new(
                "forward-device: the cross-step expert cache owns the streamed slot table, so \
                 stage_layer_window cannot stage a whole layer window next to it",
            ));
        }
        if let Some(bytes) = self.staged_windows.get(&layer) {
            return Err(Error::new(format!(
                "forward-device: layer {layer}'s streamed window ({bytes} B) is already staged by \
                 stage_layer_window; a second staging path for the same layer is refused -- the \
                 layer has exactly one streamed weight source, the plan's LayerPlan.streamed \
                 window"
            )));
        }
        let lt = self.transfer.layer(layer)?.clone();
        if lt.window_bytes == 0 {
            return Err(Error::new(format!(
                "forward-device: layer {layer}'s streamed set (LayerPlan.streamed) is empty, so the \
                 eager plan has no window to stage for it; a streamed family must be enumerated by \
                 the plan, never staged through a private path"
            )));
        }
        let index = self
            .transfer
            .layers
            .iter()
            .position(|l| l.layer == layer)
            .ok_or_else(|| {
                Error::new(format!(
                    "forward-device: layer {layer} disappeared from the eager transfer plan"
                ))
            })?;
        // Synchronous (no ring): the staged bytes must be in the arena when this returns,
        // because the caller's compute stream is not the pass's stream.
        self.transfer_layer_mode(index, &lt, src, false)?;
        // The window stays in the arena; the ledger records the upload and its release so
        // the conservation identity (`uploaded == released + held`) stays exact.
        self.hold_layer(&lt);
        self.release_layer(&lt);
        self.staged_windows.insert(layer, lt.window_bytes);
        Ok(lt.window_bytes)
    }

    /// Account and hold one layer's window.
    fn hold_layer(&mut self, lt: &LayerTransfer) {
        self.ledger.record_upload(lt.layer, lt.window_bytes);
        self.held_bytes = self.held_bytes.saturating_add(lt.window_bytes);
        if self.held_bytes > self.peak_held_bytes {
            self.peak_held_bytes = self.held_bytes;
            // The peak-instant snapshot: the conservation identity is checked while
            // the peak window is still held.
            self.peak_ledger = Some(self.ledger.clone());
        }
    }

    /// Release one layer's window.
    fn release_layer(&mut self, lt: &LayerTransfer) {
        self.ledger.record_release(lt.window_bytes);
        self.held_bytes = self.held_bytes.saturating_sub(lt.window_bytes);
    }

    /// The conservation identity at the peak instant and at the end of the pass.
    ///
    /// `uploaded + resident_initial == released + resident_final + peak_arena_bytes`
    /// The resident set is on both sides (`resident_initial ==
    /// resident_final == plan.resident_bytes`), so the identity is about the streamed
    /// arena; a byte that was uploaded and neither released nor held makes it fail.
    pub fn verify_conservation(&self) -> Result<()> {
        let resident = self.plan.resident_bytes;
        if let Some(peak) = &self.peak_ledger {
            peak.check_conservation(0, resident, self.peak_held_bytes)?;
        }
        self.ledger.check_conservation(0, resident, self.held_bytes)?;
        Ok(())
    }

    /// Run one eager pass.
    ///
    /// When a [`KvTier`] is handed in, the pass holds its
    /// [`crate::kv_tier::StepWindow`]: block moves happen at step boundaries only, so
    /// a mover entry reached inside the loop is the tier's named `in_step` refusal.
    pub fn run(
        &mut self,
        src: &mut impl HostBytes,
        tier: Option<&mut KvTier>,
    ) -> Result<ForwardRunReport> {
        self.r5_greedy_forward = None;
        validate_r4_observation_policy(
            self.r4_omit_final_observation,
            self.per_layer_observation(),
            !self.reference.is_empty(),
            self.body_obs,
            self.handoff_witness.is_some(),
        )?;
        if self.r2_poisoned.get() {
            return Err(Error::new("persistent resources are poisoned after an earlier failure or source exposure"));
        }
        if self.r2_enabled() {
            if let Err(error) = self.r2_validate_device() {
                self.r2_poisoned.set(true);
                return Err(error);
            }
        }
        let result = self.run_inner(src, tier);
        if result.is_err() {
            self.r5_greedy_forward = None;
            if let Some(request) = self.r3_request.as_mut() { request.poison(); }
        }
        if result.is_err() && self.r2_enabled() {
            self.r2_poisoned.set(true);
        }
        #[cfg(test)]
        if let Err(failure) = &result {
            if self.forward_id == 18 && crate::r4_local_s5_measurement::integrated() {
                let before = self.r4_layer_graph_metrics();
                assert!(self.r2_poisoned.get(), "integrated graph owner must be poisoned");
                let refusal = self.run(src, None).err().expect("poisoned graph owner reused");
                assert!(refusal.to_string().contains("resources are poisoned"));
                let after = self.r4_layer_graph_metrics();
                assert_eq!(before, after, "refused reuse changed graph or Frame counters");
                crate::r4_local_s5_measurement::trace_attention(i32::from(self.my_rank),
                    "graph_forward_failed_and_reuse_refused", serde_json::json!({
                        "forward": self.forward_id, "failure": failure.to_string(),
                        "refusal": refusal.to_string(), "before": before, "after": after,
                    }));
            }
        }
        result
    }

    fn run_inner(
        &mut self,
        src: &mut impl HostBytes,
        tier: Option<&mut KvTier>,
    ) -> Result<ForwardRunReport> {
        if CaptureGuard::active() {
            return Err(eager_in_capture());
        }
        if self.cfg.compute.is_device() && glm53f_kernels::is_stub_build() {
            return Err(requires_cuda("the device entry body"));
        }
        if self.r5_native_mla.is_some() || self.r5_native_moe.is_some()
            || std::env::var_os("GLM53F_R5_NATIVE_MLA_DIR").is_some()
        {
            if tier.is_some() {
                return Err(Error::new("native forward requires resident KV ownership"));
            }
            return self.run_r5_native(src);
        }
        let _window = match tier {
            Some(tier) => Some(tier.begin_step()?),
            None => None,
        };
        let persistent=self.r4_return_compute_stream.clone();
        if crate::r4_grouped_moe::return_frames::requested()? && persistent.is_none() {
            return Err(Error::new("fixed output compute stream was not cold-prepared"));
        }
        let temporary=if persistent.is_none(){Some(Stream::new_nonblocking().map_err(host_error)?)}else{None};
        let retained=match persistent.as_ref(){Some(owner)=>Some(owner.lock().map_err(|_|Error::new("fixed compute stream ownership poisoned"))?),None=>None};
        let compute_stream:&Stream=match retained.as_ref(){Some(stream)=>stream,None=>temporary.as_ref().expect("original eager stream")};
        let events = self.r3_workspace.borrow().as_ref().is_some_and(|pool| pool.events_enabled());
        if persistent.is_some() && !events {return Err(Error::new("fixed compute stream requires actual workspace event mode"));}
        if events {
            crate::r3_workspace::with_drained_owner(self,
                |owner| owner.run_on_stream(src, compute_stream),
                |owner| {
                    if sync_kernel_writes(compute_stream, "event-mode owned eager exit").is_err() {
                        eprintln!("eager exit completion unknown; aborting with engine and stream alive");
                        std::process::abort();
                    }
                    if let Some(frame)=owner.r4_attention_rope_frame.as_ref().filter(|f|f.fixed_head_enabled()) {
                        // The original mandatory exit drain above has completed on this exact stream.
                        if unsafe{frame.fixed_head_after_actual_drain(compute_stream)}.is_err() {
                            eprintln!("fixed head original exit completion acknowledgement failed; abort with actual owners alive");
                            std::process::abort();
                        }
                    }
                })
        } else {
            self.run_on_stream(src, compute_stream)
        }
    }

    fn r5_qkv_norm_eps(&self) -> f32 {
        if self.r5_native_mla.as_ref().is_some_and(|mla| mla.qkv_config_eps) {
            self.cfg.eps
        } else {
            QKV_A_LAYERNORM_EPS
        }
    }

    fn prepare_r5_native_mla(&mut self, directory: &std::path::Path) -> Result<()> {
        if self.r5_native_mla.is_some() {
            return Err(Error::new("native MLA is already prepared"));
        }
        let kv = self.kv.as_ref().ok_or_else(|| Error::new("native MLA requires bound KV"))?;
        let geom = *kv.dev.geometry();
        let dims = TrunkDims::resolve(&self.shapes)?;
        if self.cfg.mtp_head {
            return Err(Error::new("native MLA requires the trunk without the MTP body"));
        }
        if self.cfg.layers != 78 || !self.cfg.compute.runs_head()
            || kv.dtype != KvDtype::Bf16 || kv.max_tokens != 128 || kv.position != 0
            || geom.block_tokens != 128 || self.r4_layer_graph_config.is_some()
            || self.r4_return_compute_stream.is_some() || self.r4_prefill.is_some()
            || self.r4_decode_param_view || crate::r4_grouped_moe::return_frames::requested()?
            || (dims.num_heads, dims.qk_nope, dims.qk_rope, dims.kv_lora, dims.v_head)
                != (64, 192, 64, 512, 256)
        {
            return Err(Error::new("native MLA requires the qualified BF16 78-layer eager geometry"));
        }
        let stream = std::sync::Arc::new(std::sync::Mutex::new(Stream::new_nonblocking().map_err(host_error)?));
        self.r5_native_mla = Some(crate::r5_native_mla::Runtime::new(
            directory, stream, glm53f_kernels::host::current_device_index(),
            geom.table_stride, geom.blocks, 0.0625,
            |layer| Ok((self.resident_view(layer, "self_attn.kv_b_proj.weight")?,
                self.resident_view(layer, "self_attn.kv_b_proj.weight_scale_inv")?)),
        )?);
        Ok(())
    }

    pub fn configure_r5_native_moe(
        &mut self,
        directory: &std::path::Path,
        rank: i32,
        source: &dyn HostBytes,
        cookie: &[u8; crate::r5_native_moe::COOKIE_BYTES],
    ) -> Result<()> {
        if self.r5_native_moe.is_some() || self.dp8_moe.is_some() || self.moe_shard.is_some()
            || self.expert_cache.is_some() || self.cfg.layers != 78 || self.cfg.mtp_head
            || !self.cfg.compute.runs_head() || self.r4_prefill.is_some()
            || self.r4_layer_graph_config.is_some() || self.r4_return_compute_stream.is_some()
            || crate::r4_grouped_moe::return_frames::requested()? || CaptureGuard::active()
        {
            return Err(Error::new("native MoE requires an unshared eager rank owner"));
        }
        let stream = match self.r5_native_mla.as_ref() {
            Some(mla) => mla.stream.clone(),
            None => std::sync::Arc::new(std::sync::Mutex::new(Stream::new_nonblocking().map_err(host_error)?)),
        };
        self.r5_native_moe = Some(crate::r5_native_moe::Runtime::new(directory, rank, stream, source, cookie)?);
        Ok(())
    }

    /// Keep converted router and indexer parameters resident before serving any requests.
    pub fn prepare_r5_native_decode_views(&mut self) -> Result<bool> {
        match std::env::var("GLM53F_R5_NATIVE_COLD_VIEWS").as_deref() {
            Ok("1") => {}
            Ok("0") | Err(std::env::VarError::NotPresent) => return Ok(false),
            _ => return Err(Error::new("GLM53F_R5_NATIVE_COLD_VIEWS must be 0 or 1")),
        }
        if self.forward_id != 0 || self.r2_poisoned.get() || self.r5_native_mla.is_none()
            || self.r5_native_moe.is_none() || CaptureGuard::active()
        {
            return Err(Error::new("native cold views require a fresh native trunk"));
        }
        let kv = self.kv.as_ref().ok_or_else(|| Error::new("native cold views require bound KV"))?;
        let full_layers = kv.full_layers.clone();
        let short = crate::r4_prefill_state::short_indexer_admitted(
            self.r4_short_indexer_enabled,
            self.all_selected_order == indexer::AllSelectedOrder::Ascending,
            false, kv.max_tokens, self.cfg.index_topk,
        );
        let dims = TrunkDims::resolve(&self.shapes)?;
        if self.r2_weight_views.borrow().is_none() {
            self.set_r2_weight_view_budget(4 * 1024 * 1024 * 1024)?;
        }
        for layer in 3..self.cfg.layers {
            let values = (256 * dims.hidden) as usize;
            self.resident_bf16_f32(layer, "mlp.gate.weight", values)?;
        }
        for layer in full_layers {
            self.resident_fp8_f32(layer, "self_attn.indexer.wk.weight", INDEXER_HEAD_DIM, dims.hidden)?;
            for role in ["self_attn.indexer.k_norm.weight", "self_attn.indexer.k_norm.bias"] {
                self.resident_bf16_f32(layer, role, INDEXER_HEAD_DIM as usize)?;
            }
            if !short {
                self.resident_fp8_f32(
                    layer, "self_attn.indexer.wq_b.weight", INDEXER_HEADS * INDEXER_HEAD_DIM, dims.q_lora,
                )?;
                self.resident_bf16_f32(
                    layer, "self_attn.indexer.weights_proj.weight", (INDEXER_HEADS * dims.hidden) as usize,
                )?;
            }
        }
        self.r2_weight_views.borrow_mut().as_mut().expect("prepared native view owner").seal();
        Ok(true)
    }

    /// Keep legacy index selection and gather its causal K history on the rank stream.
    pub fn prepare_r5_native_device_indexer(&mut self) -> Result<bool> {
        match std::env::var("GLM53F_R5_NATIVE_DEVICE_INDEXER").as_deref() {
            Ok("1") => {}
            Ok("0") | Err(std::env::VarError::NotPresent) => return Ok(false),
            _ => return Err(Error::new("GLM53F_R5_NATIVE_DEVICE_INDEXER must be 0 or 1")),
        }
        let kv = self.kv.as_ref().ok_or_else(|| Error::new("native device indexer requires bound KV"))?;
        let live = self.r5_native_mla.as_ref()
            .is_some_and(|mla| mla.device_rope && mla.uses_live_decode_frame());
        if !live || self.forward_id != 0 || self.r2_poisoned.get() || self.r5_native_indexer.is_some()
            || kv.max_tokens != 128 || kv.request != 0 || kv.dtype != KvDtype::Bf16
            || !matches!(kv.dev, KvBacking::Plain(_)) || self.r2_history_budget != 0
            || self.cfg.index_topk < 128 || self.all_selected_order != indexer::AllSelectedOrder::Legacy
            || !self.r2_weight_views.borrow().as_ref().is_some_and(|views| views.sealed())
        {
            return Err(Error::new("native device indexer requires the fixed legacy BF16 lane with sealed views"));
        }
        self.r5_native_indexer = Some(r5_native_indexer::Runtime::new()?);
        Ok(true)
    }

    pub fn prepare_r5_ordered_decode_workspace(&mut self) -> Result<bool> {
        match std::env::var("GLM53F_R5_NATIVE_ORDERED_WORKSPACE").as_deref() {
            Ok("1") => {}
            Ok("0") | Err(std::env::VarError::NotPresent) => return Ok(false),
            _ => return Err(Error::new("GLM53F_R5_NATIVE_ORDERED_WORKSPACE must be 0 or 1")),
        }
        let mla = self.r5_native_mla.as_ref()
            .filter(|mla| mla.device_rope && mla.uses_live_decode_frame())
            .ok_or_else(|| Error::new("native ordered workspace requires live MLA and RoPE"))?;
        let kv = self.kv.as_ref().ok_or_else(|| Error::new("native ordered workspace requires bound KV"))?;
        let short = crate::r4_prefill_state::short_indexer_admitted(
            self.r4_short_indexer_enabled,
            self.all_selected_order == indexer::AllSelectedOrder::Ascending,
            false, kv.max_tokens, self.cfg.index_topk,
        );
        if !(short || self.r5_native_indexer.is_some()) || self.forward_id != 0
            || self.r2_poisoned.get() || self.r5_native_moe.is_none()
            || self.r3_workspace.borrow().is_some() || self.r2_history_budget != 0
            || self.per_layer_observation() || self.body_obs || self.handoff_witness.is_some()
            || self.r4_layer_graph_config.is_some() || self.r4_router_requested || !self.reference.is_empty()
        {
            return Err(Error::new("native ordered workspace requires a fresh fixed native decode without diagnostics"));
        }
        let dims = TrunkDims::resolve(&self.shapes)?;
        let h = dims.hidden as usize;
        let ql = dims.q_lora as usize;
        let kl = dims.kv_lora as usize;
        let kr = dims.qk_rope as usize;
        let id = INDEXER_HEAD_DIM as usize;
        let top = self.cfg.top_k as usize;
        let max_mlp = self.shapes.shapes.iter()
            .filter(|(name, _)| name.contains(".mlp.") && name.ends_with(".gate_proj.weight"))
            .map(|(_, shape)| shape.out_dim as usize).max()
            .ok_or_else(|| Error::new("native ordered workspace has no MLP geometry"))?;
        let roles = [
            ("h1", h * 4), ("qa", ql * 4), ("q-resid", ql * 4),
            ("kva", dims.kv_lora_rope as usize * 4), ("kpass", kl * 4),
            ("payload", kl * 2), ("scale", 16), ("rot-bf16", kr * 2),
            ("q", (dims.num_heads * dims.qk_head) as usize * 4),
            ("idx-k", id * 4), ("idx-row", id * 2 + 16), ("idx-bf16", id * 2),
            ("idx-q", INDEXER_HEADS as usize * id * 4),
            ("attn", (dims.num_heads * dims.v_head) as usize * 4), ("oa", h * 4), ("h3", h * 4),
            ("mlp-gate", max_mlp * 4), ("mlp-up", max_mlp * 4), ("mlp-act", max_mlp * 4),
            ("mlp-y", h * 4), ("router-weights", top * 4), ("router-indices", top * 4),
            ("r5-native-routed", h * 4),
        ].into_iter().map(|(name, bytes)| (name.to_owned(), bytes)).collect();
        *self.r3_workspace.borrow_mut() = Some(crate::r3_workspace::Workspace::new_ordered(
            self.r2_validate_device()?, roles, mla.stream.clone(),
        )?);
        Ok(true)
    }

    /// Prepare the rank-local fused DeepGEMM projection bank before admitting requests.
    pub fn prepare_r5_native_dense(&mut self) -> Result<Option<usize>> {
        use crate::r5_native_dense::{Input, Role, Runtime};
        let kv_b = match std::env::var("GLM53F_R5_NATIVE_KVB_DENSE").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err(Error::new("GLM53F_R5_NATIVE_KVB_DENSE must be 0 or 1")),
        };
        let bf16_mlp = match std::env::var("GLM53F_R5_NATIVE_BF16_MLP").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err(Error::new("GLM53F_R5_NATIVE_BF16_MLP must be 0 or 1")),
        };
        let overlap = match std::env::var("GLM53F_R5_OVERLAP_SHARED").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err(Error::new("GLM53F_R5_OVERLAP_SHARED must be 0 or 1")),
        };
        if overlap && !bf16_mlp {
            return Err(Error::new("native shared overlap requires BF16 MLP"));
        }
        let Some(directory) = std::env::var_os("GLM53F_R5_NATIVE_DENSE_DIR") else {
            if kv_b || bf16_mlp {
                return Err(Error::new("native KV-B or BF16 MLP requires the native dense bundle"));
            }
            return Ok(None);
        };
        if self.r5_native_dense.is_some() || self.forward_id != 0 || self.r2_poisoned.get()
            || self.cfg.layers != 78 || self.r5_native_moe.is_none() || self.r4_dense_requested
        {
            return Err(Error::new("native dense requires a fresh native trunk and an exclusive projection owner"));
        }
        if crate::r5_native_moe::mega_requested()? {
            return Err(Error::new("Mega MoE verify runs on the capacity NN path, not this native dense path"));
        }
        let owner = self.r5_native_mla.as_ref().ok_or_else(|| Error::new("native dense requires a native rank stream"))?.stream.clone();
        let mut bank = Runtime::open(std::path::Path::new(&directory), owner.clone())?;
        if bf16_mlp {
            let prefill = std::env::var_os("GLM53F_R5_NATIVE_PREFILL_MOE_DIR")
                .ok_or_else(|| Error::new("native BF16 MLP requires the qualified SGLang activation module"))?;
            bank.configure_bf16_mlp(std::path::Path::new(&prefill))?;
        }
        if overlap {
            bank.configure_shared_overlap()?;
        }
        let stream = owner.lock().map_err(|_| Error::new("native dense stream ownership poisoned"))?;
        for layer in 0..self.cfg.layers {
            let prefix = if layer < 3 { "mlp" } else { "mlp.shared_experts" };
            let gate = format!("{prefix}.gate_proj.weight");
            let up = format!("{prefix}.up_proj.weight");
            let down = format!("{prefix}.down_proj.weight");
            let roles: [(Role, &[&str]); 6] = [
                (Role::QkvA, &["self_attn.q_a_proj.weight", "self_attn.kv_a_proj_with_mqa.weight"]),
                (Role::QueryB, &["self_attn.q_b_proj.weight"]),
                (Role::KvB, &["self_attn.kv_b_proj.weight"]),
                (Role::AttentionOut, &["self_attn.o_proj.weight"]),
                (Role::GateUp, &[&gate, &up]),
                (Role::Down, &[&down]),
            ];
            for (role, names) in roles {
                if role == Role::KvB && !kv_b {
                    continue;
                }
                let inputs = names.iter().map(|name| {
                    let slot = self.resident_slot(layer, name)?;
                    let shape = self.shapes.get(&slot.name).ok_or_else(|| Error::new(format!("missing shape for {}", slot.name)))?;
                    Ok(Input {
                        weight: self.resident_view(layer, name)?,
                        scales: self.resident_view(layer, &format!("{name}{}", crate::weights::SCALE_SUFFIX))?,
                        n: shape.out_dim as usize,
                        k: shape.in_dim as usize,
                    })
                }).collect::<Result<Vec<_>>>()?;
                bank.pack(&stream, layer, role, &inputs)?;
            }
        }
        let bytes = bank.bytes();
        self.r5_native_dense = Some(bank);
        Ok(Some(bytes))
    }

    pub fn prepare_r5_native_qkv_norm(&mut self) -> Result<bool> {
        let residual = match std::env::var("GLM53F_R5_NATIVE_BF16_RESIDUAL").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err(Error::new("GLM53F_R5_NATIVE_BF16_RESIDUAL must be 0 or 1")),
        };
        let Some(directory) = std::env::var_os("GLM53F_R5_NATIVE_QKV_NORM_DIR") else {
            if residual {
                return Err(Error::new("native BF16 residual requires the native norm library"));
            }
            return Ok(false);
        };
        if self.r5_native_qkv_norm.is_some() || self.r5_native_dense.is_none()
            || !self.cfg.compute.is_device() || self.cfg.layers != 78 || self.forward_id != 0
        {
            return Err(Error::new("native BF16 Q/KV norm requires the cold native dense trunk"));
        }
        let owner = self.r5_native_mla.as_ref()
            .ok_or_else(|| Error::new("native BF16 Q/KV norm requires the native rank stream"))?.stream.clone();
        let weights = (0..self.cfg.layers).map(|layer| Ok([
            self.resident_view(layer, "self_attn.q_a_layernorm.weight")?,
            self.resident_view(layer, "self_attn.kv_a_layernorm.weight")?,
        ])).collect::<Result<Vec<_>>>()?;
        let residual_weights = if residual {
            Some(r5_native_qkv_norm::ResidualWeights {
                layers: (0..self.cfg.layers).map(|layer| Ok([
                    self.resident_view(layer, "input_layernorm.weight")?,
                    self.resident_view(layer, "post_attention_layernorm.weight")?,
                ])).collect::<Result<Vec<_>>>()?,
                head: self.resident_view(GLOBAL_LAYER, "model.norm.weight")?,
            })
        } else {
            None
        };
        self.r5_native_qkv_norm = Some(r5_native_qkv_norm::Runtime::open(
            std::path::Path::new(&directory), owner, weights, self.cfg.eps, residual_weights,
        )?);
        Ok(true)
    }

    fn r5_bf16_residual(&self) -> Option<&r5_native_qkv_norm::Runtime> {
        self.r5_native_qkv_norm.as_ref().filter(|norm| norm.uses_residual())
    }

    pub fn prepare_r5_native_head(&mut self) -> Result<bool> {
        let Some(directory) = std::env::var_os("GLM53F_R5_NATIVE_HEAD_DIR") else {
            return Ok(false);
        };
        if self.r5_native_head.is_some() || !self.cfg.compute.is_device() || self.forward_id != 0 {
            return Err(Error::new("native BF16 head requires a cold native trunk"));
        }
        let owner = self.r5_native_mla.as_ref()
            .ok_or_else(|| Error::new("native BF16 head requires the native rank stream"))?.stream.clone();
        self.r5_native_head = Some(r5_native_head::Runtime::open(std::path::Path::new(&directory), owner)?);
        Ok(true)
    }

    pub fn prepare_r5_native_router(&mut self) -> Result<bool> {
        let Some(directory) = std::env::var_os("GLM53F_R5_NATIVE_ROUTER_DIR") else {
            return Ok(false);
        };
        if self.r5_native_router.is_some() || self.r4_router_requested
            || self.r5_native_moe.is_none() || self.r5_bf16_residual().is_none()
            || self.cfg.layers != 78 || self.cfg.top_k != 8
            || !self.cfg.norm_topk_prob || self.cfg.routed_scaling != 2.5 || self.forward_id != 0
        {
            return Err(Error::new("native SGLang router requires the cold BF16 residual native trunk"));
        }
        let stream = self.r5_native_mla.as_ref()
            .ok_or_else(|| Error::new("native SGLang router requires the native rank stream"))?.stream.clone();
        self.r5_native_router = Some(r5_native_router::Runtime::open(
            std::path::Path::new(&directory), stream,
        )?);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn r5_route(&self, router: &r5_native_router::Runtime, stream: &Stream, layer: u16,
                input: &DeviceBuf, weights: &mut DeviceBuf, ids: &mut DeviceBuf, rows: usize, input_bf16: bool) -> Result<()> {
        router.route(stream, input, &self.resident_view(layer, "mlp.gate.weight")?,
                     &self.resident_view(layer, "mlp.gate.e_score_correction_bias")?, weights, ids, rows, input_bf16)
    }

    fn r6_mlp_contribution(
        &mut self, stream: &Stream, layer: u16, input: &DeviceBuf,
    ) -> Result<()> {
        if !(3..78).contains(&layer) || input.bytes() != 6144 * 2 {
            return Err(Error::new("BF16 MLP contribution requires one routed decode row"));
        }
        let mut weights = self.r3_temp(stream, "router-weights", 8 * 4)?;
        let mut ids = self.r3_temp(stream, "router-indices", 8 * 4)?;
        let storage = self.r3_temp(stream, "mlp-y", 6144 * 4)?;
        let mut shared = DeviceBuf::from_dev_ptr(storage.ptr().cast_mut(), 6144 * 2);
        let router = self.r5_native_router.as_ref()
            .ok_or_else(|| Error::new("BF16 MLP contribution lost its router"))?;
        if self.r7_shared_early_fork {
            self.r5_native_dense.as_ref()
                .ok_or_else(|| Error::new("early shared-MLP dependency lost its dense owner"))?
                .prepare_shared_before_router(stream)?;
        }
        let routed = self.r5_route(router, stream, layer, input, &mut weights, &mut ids, 1, true);
        if routed.is_err() && self.r7_shared_early_fork {
            self.r5_native_dense.as_ref().expect("prepared shared owner")
                .cancel_shared_before_router(stream)?;
        }
        routed?;
        let dense = self.r5_native_dense.as_ref()
            .ok_or_else(|| Error::new("BF16 MLP contribution lost its dense bank"))?;
        let merge = self.r6_mlp_output.as_ref()
            .ok_or_else(|| Error::new("BF16 MLP contribution lost its merge owner"))?;
        let norm = self.r5_native_qkv_norm.as_ref()
            .ok_or_else(|| Error::new("BF16 MLP contribution lost its norm owner"))?;
        let contribution = norm.contribution_output(stream)?;
        dense.launch_shared_bf16(stream, layer, input, &mut shared)?;
        let mut shared_join_attempted = false;
        let mut consume = |routed: &DeviceBuf| {
            shared_join_attempted = true;
            dense.join_shared(stream)?;
            merge.merge(stream, routed, &shared, &contribution)
        };
        let collective = self.r5_native_moe.as_mut()
            .ok_or_else(|| Error::new("BF16 MLP contribution lost its collective"))?
            .run(stream, layer, Some(crate::r5_native_moe::Active {
                input, input_bf16: true, ids: &ids, weights: &weights,
                output: crate::r5_native_moe::Output::ConsumeBf16(&mut consume),
            }));
        let cleanup_join = if shared_join_attempted { Ok(()) } else { dense.join_shared(stream) };
        collective?;
        cleanup_join?;
        if !shared_join_attempted {
            return Err(Error::new("BF16 MLP result consumer was not called"));
        }
        Ok(())
    }

    fn r5_merge_experts(&self, stream: &Stream, routed: &mut DeviceBuf, shared: &DeviceBuf,
                        values: usize) -> Result<()> {
        if let Some(router) = self.r5_native_router.as_ref() {
            return router.merge(stream, routed, shared, values);
        }
        elementwise::add_in_place_device(stream, routed, shared, values).map_err(kernel)
    }

    fn r5_head_matmul(
        &self, stream: &Stream, weight: &DeviceBuf, input: &DeviceBuf, output: &mut DeviceBuf,
        dimensions: (u32, u32),
    ) -> Result<()> {
        if let Some(head) = self.r5_native_head.as_ref() {
            head.run(stream, weight, input, output)
        } else {
            lm_head::lm_head_gemv_device(
                stream, weight, input, output, 1, dimensions.0, dimensions.1,
            ).map_err(kernel)
        }
    }

    pub fn r5_native_prefill_requested() -> Result<bool> {
        crate::r5_native_mla::native_prefill_requested()
    }

    pub fn prepare_r5_sglang_indexer_k(&mut self) -> Result<bool> {
        let r7_rope = crate::r7_bf16_chain::requested(crate::r7_bf16_chain::ROPE)?;
        let r7_value = crate::r7_bf16_chain::requested(crate::r7_bf16_chain::VALUE)?;
        let r7_early = crate::r7_bf16_chain::requested(crate::r7_shared_fork::SWITCH)?;
        let r7_fused = crate::r7_bf16_chain::requested(crate::r7_bf16_chain::FUSED)?;
        let r7_route = crate::r7_bf16_chain::requested(crate::r7_bf16_chain::MOE_STATUS)?;
        if r7_fused && (!r7_rope || !r7_value) {
            return Err(Error::new("fused BF16 frame requires both BF16 chains"));
        }
        let mlp_input = crate::r5_native_moe::bf16_input_requested()?;
        let direct = match std::env::var("GLM53F_R5_BF16_DIRECT").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err(Error::new("GLM53F_R5_BF16_DIRECT must be 0 or 1")),
        };
        if mlp_input && (!direct || self.r5_native_router.is_none()
            || self.r4_layer_graph_config.is_some()
            || !self.r5_native_dense.as_ref().is_some_and(|dense| dense.has_bf16_mlp())) {
            return Err(Error::new("BF16 MLP input requires admitted native BF16 consumers"));
        }
        let qkv_input = r5_native_qkv_norm::bf16_qkv_requested()?;
        let skip_unused_indexer_k = r5_sglang_indexer_k::skip_unused_decode_requested()?;
        if skip_unused_indexer_k && (!qkv_input || !mlp_input) {
            return Err(Error::new("unused BF16 indexer K requires admitted BF16 QKV and MLP input"));
        }
        if qkv_input && (!direct || self.r5_native_qkv_norm.is_none()
            || self.r5_native_dense.is_none() || self.r4_layer_graph_config.is_some()
            || cfg!(test)) {
            return Err(Error::new("BF16 QKV input requires production native BF16 consumers"));
        }
        let value_direct = match std::env::var("GLM53F_R5_BF16_VALUE_DIRECT").as_deref() {
            Ok("1") if direct => true,
            Ok("1") => return Err(Error::new("native BF16 value output requires direct BF16 projections")),
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err(Error::new("GLM53F_R5_BF16_VALUE_DIRECT must be 0 or 1")),
        };
        let mlp_output = r6_mlp_output::requested()?;
        let pipeline_enabled = std::env::var("GLM53F_R6_DECODE_PIPELINE").as_deref() == Ok("1");
        if mlp_output && (!pipeline_enabled || !mlp_input || !qkv_input || !skip_unused_indexer_k || value_direct
            || !self.r5_native_dense.as_ref().is_some_and(|dense| dense.overlaps_shared())) {
            return Err(Error::new("BF16 MLP output requires sealed BF16 consumers and shared overlap"));
        }
        let Some(directory) = std::env::var_os("GLM53F_R5_SGLANG_INDEX_K_DIR") else {
            if direct || r7_rope || r7_value || r7_early || r7_fused || r7_route {
                return Err(Error::new("native BF16 direct projections require the SGLang indexer K cache"));
            }
            return Ok(false);
        };
        if direct && (self.r5_native_dense.is_none() || self.r5_bf16_residual().is_none()) {
            return Err(Error::new("native BF16 direct projections require native dense and residual norm"));
        }
        let cublas = std::env::var_os("GLM53F_R5_NATIVE_HEAD_DIR")
            .ok_or_else(|| Error::new("SGLang indexer K requires the admitted cuBLAS module"))?;
        let arena = self.kv.as_ref().ok_or_else(|| Error::new("SGLang indexer K requires a bound KV arena"))?;
        if qkv_input && arena.dtype != KvDtype::Bf16 {
            return Err(Error::new("BF16 QKV input requires the BF16 main KV cache"));
        }
        let short = crate::r4_prefill_state::short_indexer_admitted(
            self.r4_short_indexer_enabled,
            self.all_selected_order == indexer::AllSelectedOrder::Ascending,
            false, arena.max_tokens, self.cfg.index_topk,
        );
        if !short || self.cfg.layers != 78 || arena.max_tokens != 128 || arena.full_layers.len() != 21
            || !matches!(arena.dev, KvBacking::Plain(_)) || self.forward_id != 0
            || self.r5_sglang_indexer_k.is_some() || self.r5_native_indexer.is_some()
            || self.r5_native_moe.is_none() || self.r2_poisoned.get()
            || !self.r5_native_prefill.is_empty() || self.per_layer_observation()
        {
            return Err(Error::new("SGLang indexer K requires a fresh sealed all-selected native rank"));
        }
        if (r7_rope || r7_value || r7_early || r7_fused || r7_route) && (!direct || !qkv_input || !mlp_input || !pipeline_enabled
            || !skip_unused_indexer_k || !mlp_output || value_direct
            || arena.dtype != KvDtype::Bf16
            || std::env::var("GLM53F_R5_NATIVE_ORDERED_WORKSPACE").as_deref() != Ok("1")
            || !self.r5_native_dense.as_ref().is_some_and(|dense| dense.overlaps_shared())) {
            return Err(Error::new("BF16 chain requires the sealed BF16 MLP pipeline and original workspace extents"));
        }
        if r7_rope != self.r5_native_mla.as_ref().is_some_and(|mla| mla.bf16_rope.is_some()) {
            return Err(Error::new("BF16 RoPE cold preparation does not match the native MLA owner"));
        }
        let owner = self.r5_native_mla.as_ref()
            .filter(|mla| mla.device_rope && mla.uses_live_decode_frame())
            .ok_or_else(|| Error::new("SGLang indexer K requires live native MLA and RoPE"))?
            .stream.clone();
        let mlp_output = if mlp_output {
            Some(r6_mlp_output::Runtime::open(owner.clone())?)
        } else { None };
        let mut cache = r5_sglang_indexer_k::Runtime::open(
            std::path::Path::new(&directory), std::path::Path::new(&cublas), owner.clone(),
            skip_unused_indexer_k,
        )?;
        let stream = owner.lock().map_err(|_| Error::new("SGLang indexer K stream ownership poisoned"))?;
        for &layer in &arena.full_layers {
            let wk = self.resident_fp8_f32(layer, "self_attn.indexer.wk.weight", INDEXER_HEAD_DIM, 6144)?;
            let gates = self.resident_view(layer, "self_attn.indexer.weights_proj.weight")?;
            let gamma = self.resident_bf16_f32(layer, "self_attn.indexer.k_norm.weight", 128)?;
            let beta = self.resident_bf16_f32(layer, "self_attn.indexer.k_norm.bias", 128)?;
            cache.add_layer(&stream, &wk, &gates, gamma, beta)?;
        }
        self.r5_sglang_indexer_k = Some(cache);
        self.r5_bf16_direct = direct;
        self.r6_bf16_mlp_input = mlp_input;
        self.r6_bf16_qkv_input = qkv_input;
        self.r5_bf16_value_direct = value_direct;
        self.r7_bf16_rope_chain = r7_rope;
        self.r7_fused_rope_frame = r7_fused;
        self.r7_bf16_value_chain = r7_value;
        self.r7_shared_early_fork = r7_early;
        self.r6_mlp_output = mlp_output;
        Ok(true)
    }

    pub fn prepare_r5_native_prefill(&mut self, rows: usize) -> Result<()> {
        if self.r5_native_prefill.contains_key(&rows) || self.r4_prefill.is_some()
            || self.r5_native_mla.is_none() || self.r5_native_moe.is_none()
        {
            return Err(Error::new("native ragged prefill requires the native MLA and MoE owners"));
        }
        let prepared = r4_prefill_trunk::Prepared::new_native(self, rows)?;
        self.r5_native_prefill.insert(rows, prepared);
        Ok(())
    }

    /// Select the same collective mode across all eight ranks before a service epoch.
    pub fn set_r5_native_moe_extend(&mut self, extend: bool) -> Result<()> {
        self.r5_native_moe.as_mut().ok_or_else(|| Error::new("native collective mode requires native MoE"))?
            .set_extend(extend)
    }

    pub fn run_r5_native_prefill(&mut self, tokens: &[u32]) -> Result<()> {
        self.run_r5_native_prefill_impl(tokens, false).map(|_| ())
    }

    /// Observe selected last-prompt-token residual rows on the actual eager rank stream.
    pub fn observe_r5_native_prefill(&mut self, tokens: &[u32]) -> Result<Vec<(u16, Vec<f32>)>> {
        Ok(self.run_r5_native_prefill_impl(tokens, true)?.hidden.into_iter()
            .map(|(_, layer, values)| (layer, values)).collect())
    }

    fn run_r5_native_prefill_impl(
        &mut self, tokens: &[u32], observe_rows: bool,
    ) -> Result<r4_prefill_trunk::Output> {
        if self.r5_native_moe.as_ref().is_some_and(|moe| !moe.expects_extend()) {
            return Err(Error::new("native prefill requires an all-rank extend epoch"));
        }
        let rows = tokens.len();
        if !self.r5_native_prefill.contains_key(&rows) {
            return Err(Error::new("native ragged prefill was not prepared for this shape"));
        }
        self.begin_r3_request()?;
        let prepared = self.r5_native_prefill.remove(&rows).expect("admitted native prefill shape");
        let result = prepared.run_native(self, tokens, observe_rows).and_then(|output| {
            self.r5_native_mla.as_ref().expect("native MLA owner").check_prefill_after_drain()?;
            self.r5_native_moe.as_ref().expect("native MoE owner").check_after_drain()?;
            Ok(output)
        });
        self.r5_native_prefill.insert(rows, prepared);
        if result.is_err() {
            self.r2_poisoned.set(true);
            if let Some(request) = self.r3_request.as_mut() { request.poison(); }
        }
        result
    }

    pub fn run_r5_native_idle(&mut self) -> Result<()> {
        if self.r2_poisoned.get() {
            return Err(Error::new("native idle rank is poisoned"));
        }
        let owner = self.r5_native_moe.as_ref().ok_or_else(|| Error::new("native idle rank requires native MoE"))?.stream.clone();
        let stream = owner.lock().map_err(|_| Error::new("native idle rank stream ownership poisoned"))?;
        let result = self.submit_r5_idle(&stream);
        if sync_kernel_writes(&stream, "native idle rank completion").is_err() {
            eprintln!("native idle rank completion unknown; aborting with owners alive");
            std::process::abort();
        }
        let result = result.and_then(|()| self.r5_native_moe.as_ref().expect("native idle owner").check_after_drain());
        if result.is_err() {
            self.r2_poisoned.set(true);
        }
        result
    }

    fn run_r5_native(&mut self, src: &mut impl HostBytes) -> Result<ForwardRunReport> {
        if self.r5_native_mla.is_none() && std::env::var_os("GLM53F_R5_NATIVE_MLA_DIR").is_some() {
            return Err(Error::new("native MLA must be prepared during cold_start"));
        }
        let owner = self.r5_native_mla.as_ref().map(|mla| mla.stream.clone())
            .or_else(|| self.r5_native_moe.as_ref().map(|moe| moe.stream.clone()))
            .ok_or_else(|| Error::new("native compute stream is absent"))?;
        let stream = owner.lock().map_err(|_| Error::new("native stream ownership poisoned"))?;
        let result = self.run_on_stream(src, &stream).and_then(|report| {
            if let Some(mla) = self.r5_native_mla.as_mut() { mla.check_after_drain()?; }
            if let Some(indexer) = self.r5_native_indexer.as_ref() { indexer.check_after_drain()?; }
            if let Some(moe) = self.r5_native_moe.as_ref() { moe.check_after_drain()?; }
            Ok(report)
        });
        if result.is_err() {
            if sync_kernel_writes(&stream, "failed native pass").is_err() {
                eprintln!("native forward completion unknown; aborting with owners alive");
                std::process::abort();
            }
            self.r2_poisoned.set(true);
        }
        result
    }

    fn run_on_stream(&mut self, src: &mut impl HostBytes, compute_stream: &Stream) -> Result<ForwardRunReport> {
        if self.r4_layer_graph_config.is_some() {
            if !crate::r4_layer_graph::requested()? || self.r2_poisoned.get() || self.body_obs || self.handoff_witness.is_some()
                || self.r4_layer_graph.as_ref().is_some_and(|graph|graph.observed()!=self.per_layer_observation()) {
                return Err(Error::new("layer graph immutable mode, owner or observation scope changed before the pass"));
            }
            self.r2_validate_device()?;
        }

        self.trace.clear();
        self.drifts.clear();
        self.amax_lines.clear();
        // The hand-off witness is per pass: a refusal anywhere in the pass leaves whatever
        // the witness layers already recorded in `handoff_lines`, which is exactly what the
        // producer prints on the failure path.
        self.handoff_lines.clear();
        self.layer_epoch = 0;
        self.stage_witness = None;
        // The lazy expert path's per-pass observations, and the cache's own slot table:
        // the arena registers every resident expert set, so a later hit's `streamed_view`
        // resolves without a second staging path.
        self.lazy_layer_bytes.clear();
        self.lazy_layer_experts.clear();
        if let Some(cache) = &self.expert_cache {
            let slots = cache.registered_slots()?;
            self.streamed.register(slots)?;
        }
        // The same-forward indexer top-k chain starts empty: a shared layer reached before
        // its full layer is a named refusal, never a stale carry (graph.rs::TopkChain).
        // This is the same reset [`Self::begin_topk_forward`] performs for a caller that
        // drives the per-process chain directly; the pins on this pass's
        // reset region read the literals here.
        self.index_carry = None;
        // The carry's provenance stamp is cleared with it; the forward id advances so a
        // set published in an earlier forward can never be consumed as this one's.
        self.index_carry_stamp = None;
        self.forward_id += 1;
        if let Some(frame)=self.r4_attention_rope_frame.as_ref().filter(|f|f.fixed_head_enabled()) {
            let position=self.kv.as_ref().ok_or_else(||Error::new("fixed head lost actual KV position"))?.position;
            frame.begin_fixed_head(compute_stream,self.forward_id,position)?;
        }
        // The trunk's input is the prompt token's embedding row: materialise it before the
        // layer loop so layer 0's `input_layernorm` has a real hidden state to read.
        if self.cfg.compute.is_device() {
            self.ensure_hidden(&compute_stream)?;
        }
        let mut layers = self.transfer.layers.clone();
        if self.r5_native_moe.is_some() {
            for layer in &mut layers {
                if layer.window_bytes != 0 {
                    layer.slots.clear();
                    layer.accounting_bytes = 0;
                    layer.window_bytes = 0;
                }
            }
        }
        // Phase ledger for this pass (observation only). The schedule is the one
        // source of truth for the transfer/compute order: with a single window it
        // is exactly `Stage(i), Compute(i)`; with two it pre-submits the next
        // streamed layer's transfer before the current layer's device body, which
        // is what hides the H2D copy behind the compute.
        self.phase = PhaseLedger::default();
        self.phase.windows = self.cfg.windows;
        let pass_clock = self.phase.start();
        let schedule = stage_schedule(&layers, self.cfg.windows);
        self.phase.stage_ops = schedule.clone();
        self.phase.prefetch_hits = schedule
            .windows(2)
            .filter(|w| {
                matches!((w[0], w[1]), (StageOp::Stage(a), StageOp::Compute(b)) if a != b)
            })
            .count() as u64;
        if self.cfg.windows >= 2 {
            let streamed: Vec<usize> = (0..layers.len())
                .filter(|&i| layers[i].window_bytes > 0)
                .collect();
            self.phase.prefetch_skips = streamed
                .windows(2)
                .filter(|w| w[0] % self.cfg.windows == w[1] % self.cfg.windows)
                .count() as u64;
        } else {
            self.phase.prefetch_skips = layers
                .iter()
                .filter(|l| l.window_bytes > 0)
                .count()
                .saturating_sub(1) as u64;
        }
        let mut ring_of: BTreeMap<u16, Option<usize>> = BTreeMap::new();
        // The last layer of the schedule: the batched observation reads its hidden
        // row once, at the end of the loop.
        let mut last_computed: Option<u16> = None;
        let observe_each = self.per_layer_observation();
        for op in &schedule {
            match *op {
                StageOp::Stage(layer) => {
                    let Some((i, lt)) = layers.iter().enumerate().find(|(_, l)| l.layer == layer)
                    else {
                        continue;
                    };
                    // The cross-step cache stages the router's selection on demand
                    // (inside the layer body, after the router ran); the whole window is
                    // never streamed in this mode.
                    if self.expert_cache.is_some() && lt.window_bytes > 0 {
                        continue;
                    }
                    let slot = self.transfer_layer(i, lt, src)?;
                    ring_of.insert(layer, slot);
                }
                StageOp::Compute(layer) => {
                    let Some((i, lt)) = layers
                        .iter()
                        .enumerate()
                        .find(|(_, l)| l.layer == layer)
                        .map(|(i, l)| (i, l.clone()))
                    else {
                        continue;
                    };
                    let ring_slot = ring_of.remove(&layer).flatten();
                    last_computed = Some(lt.layer);
                    // A dense (resident-only) trunk layer has no streamed window, but it is
                    // still a layer of this forward: its entry body advances the hidden state,
                    // and when the layer is `full` (layers 0..=2 of the real config) it is what
                    // publishes the DSA index carry the first shared layer reuses.
                    if lt.window_bytes == 0 {
                        if self.cfg.compute.is_device() {
                            let clock = self.phase.start();
                            let src_ref: Option<&dyn HostBytes> =
                                if self.expert_cache.is_some() { Some(&*src) } else { None };
                            self.compute_layer_with_source(lt.layer, &compute_stream, src_ref)?;
                            self.phase.stop(clock, Phase::Device);
                            if observe_each {
                                self.observe_r4_graph_layer(lt.layer, &compute_stream)?;
                            }
                        }
                        self.trace.push(LayerTrace {
                            layer: lt.layer,
                            slots: 0,
                            accounting_bytes: lt.accounting_bytes,
                            window_bytes: 0,
                        });
                        continue;
                    }
                    if self.expert_cache.is_some() {
                        // The router is inside the layer body; it stages its selection
                        // through the same ring (and the same StageLease) the whole-window
                        // pass uses. The trace carries the bytes actually staged.
                        if self.cfg.compute.is_device() {
                            let clock = self.phase.start();
                            let src_ref: Option<&dyn HostBytes> = Some(&*src);
                            self.compute_layer_with_source(lt.layer, &compute_stream, src_ref)?;
                            self.phase.stop(clock, Phase::Device);
                            if observe_each {
                                self.observe_r4_graph_layer(lt.layer, &compute_stream)?;
                            }
                        }
                        let staged = self.lazy_bytes(lt.layer);
                        let experts = self.lazy_experts(lt.layer);
                        self.trace.push(LayerTrace {
                            layer: lt.layer,
                            slots: experts,
                            accounting_bytes: staged,
                            window_bytes: staged,
                        });
                        continue;
                    }
                    if let Some(ring_slot) = ring_slot {
                        self.ring.wait_for_data(ring_slot, &compute_stream)?;
                    }
                    self.hold_layer(&lt);
                    if self.cfg.compute.is_device() {
                        let clock = self.phase.start();
                        let src_ref: Option<&dyn HostBytes> =
                            if self.expert_cache.is_some() { Some(&*src) } else { None };
                        self.compute_layer_with_source(lt.layer, &compute_stream, src_ref)?;
                        self.phase.stop(clock, Phase::Device);
                        if observe_each {
                            self.observe_r4_graph_layer(lt.layer, &compute_stream)?;
                        }
                    }
                    // The layer's kernels now read this window: mark it before the pass is
                    // allowed to stage the next layer into it (the window fence's `done`
                    // event fires when those kernels finish, not when they are enqueued).
                    self.window_fence
                        .note_compute(i, lt.layer, &compute_stream)?;
                    if let Some(ring_slot) = ring_slot {
                        self.ring.mark_compute_done(ring_slot, &compute_stream)?;
                    }
                    self.release_layer(&lt);
                    self.trace.push(LayerTrace {
                        layer: lt.layer,
                        slots: lt.slots.len(),
                        accounting_bytes: lt.accounting_bytes,
                        window_bytes: lt.window_bytes,
                    });
                }
            }
        }
        // The batched observation (default): one hidden-row readback per pass, for
        // the last layer the schedule computed, instead of one per layer. The
        // per-layer walk stays available (`set_per_layer_observation`, or
        // `capture_layer_rows`) as the localisation switch a mismatch hunt turns on.
        if self.cfg.compute.is_device() && !observe_each {
            if let Some(last) = last_computed {
                self.observe_layer(last, &compute_stream)?;
            }
        }
        if self.cfg.compute.runs_head() {
            let clock = self.phase.start();
            self.compute_head(&compute_stream)?;
            self.phase.stop(clock, Phase::Device);
        }
        self.r5_feedback_step = false;
        if self.cfg.compute.is_device() {
            // The pass is the last place that owns the compute stream. Order every kernel it
            // launched before the host readbacks that follow `run()` (`read_logits_bytes`, the
            // drift/amax observations): `DeviceBuf::read` copies on the per-thread default
            // stream, which is not ordered with `compute_stream`. The drain wait is the one
            // window in which the host waits on queued device work, so it is accounted as
            // `device_drain_ms` instead of being folded into any host phase.
            let clock = self.phase.start();
            if let Err(error) = sync_kernel_writes(&compute_stream, "the pass's device results") {
                if self.r5_greedy_forward.is_some() || self.r5_native_mla.is_some() || self.r5_native_moe.is_some() {
                    eprintln!("native forward completion unknown; aborting with owners alive");
                    std::process::abort();
                }
                return Err(error);
            }
            self.phase.device_drain_ns = clock.t0.elapsed().as_nanos();
        }
        self.phase.pass_wall_ns = pass_clock.t0.elapsed().as_nanos();
        self.phase.pass_cpu_ns = match (pass_clock.cpu0, process_cpu_ns()) {
            (Some(a), Some(b)) => b.saturating_sub(a),
            _ => 0,
        };
        self.verify_conservation()?;
        if let Some(frame)=self.r4_attention_rope_frame.as_ref().filter(|f|f.fixed_head_enabled()) {frame.fixed_head_success()?;}
        Ok(ForwardRunReport {
            layers: self.trace.clone(),
            uploaded_bytes: self.ledger.layer_bytes_uploaded,
            released_bytes: self.ledger.released_bytes,
            peak_arena_bytes: self.peak_held_bytes,
            resident_bytes: self.ledger.resident_bytes,
            compute: self.cfg.compute.named_line(),
            overlap: self.ring.overlap_line(),
        })
    }

    /// Record one layer's observation after its entry body ran: the device hidden-state
    /// `amax`, and -- when the caller installed a host row for this layer with
    /// [`Self::set_layer_reference`] -- the existing [`layer_drift`] comparator's `rel`.
    ///
    /// Observation only (`judge=none`): nothing here gates and no number is invented. A
    /// layer without a host row gets `amax_host=unavailable`, never a fabricated reference.
    /// The readback fences this layer's kernel writes first, exactly as the end-of-pass
    /// logits readback does, because `DeviceBuf::read` copies on the per-thread default
    /// stream which is not ordered with the pass's `compute_stream`.
    fn observe_layer(&mut self,layer:u16,stream:&Stream)->Result<()> {
        let Some(hidden)=self.hidden.as_ref() else{return Ok(());};
        let source=DeviceBuf::from_dev_ptr(hidden.ptr().cast_mut(),hidden.bytes());
        self.observe_layer_buffer(layer,stream,&source)
    }
    fn observe_layer_buffer(&mut self,layer:u16,stream:&Stream,hidden:&DeviceBuf)->Result<()> {
        let width = head_hidden_width(&self.shapes)? as usize;
        let d2h_clock = self.phase.start();
        let row: Vec<f32> = {
            if hidden.bytes() < width * 4 {
                return Err(Error::new(format!(
                    "forward-device: layer {layer} observation needs a {width}-wide f32 hidden \
                     row, the buffer is {} bytes",
                    hidden.bytes()
                )));
            }
            sync_kernel_writes(stream, &format!("layer {layer} observation"))?;
            if self.r4_omit_final_observation {
                // Keep the original completion boundary. Only the diagnostic
                // payload and its host amax/drift calculation are omitted.
                self.phase.stop(d2h_clock, Phase::D2h);
                println!("glm53f-r4-observation final_hidden_payload=omitted completion_fence=preserved layer={layer}");
                return Ok(());
            }
            hidden.read_f32(width).map_err(|e| {
                Error::new(format!(
                    "forward-device: layer {layer} observation readback failed: {e}"
                ))
            })?
        };
        self.phase.stop(d2h_clock, Phase::D2h);
        let judge_clock = self.phase.start();
        let device_amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if self.capture_rows {
            self.captured_rows.push((layer, row.clone()));
        }
        // A reference row of a different width is not a reference for this layer: the line
        // says `amax_host=unavailable` rather than comparing two differently shaped rows.
        let host_amax = self
            .reference
            .get(&layer)
            .filter(|host| host.len() == row.len())
            .map(|h| h.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        self.record_layer_amax(layer, device_amax, host_amax);
        let host_row = self
            .reference
            .get(&layer)
            .filter(|host| host.len() == row.len());
        if let Some(host) = host_row {
            let drift = layer_drift(layer, &row, host)?;
            self.record_layer_drift(drift);
        }
        self.phase.stop(judge_clock, Phase::Judge);
        Ok(())
    }

    /// Measurement-only opt-in; explicit numeric diagnostics remain mandatory.
    /// The original observation completion fence and final pass drain remain.
    pub fn set_r4_omit_final_observation(&mut self, on: bool) {
        self.r4_omit_final_observation = on;
    }

    /// Prepare the qualified dense owner before the first forward, outside capture.
    pub fn configure_r4_dense(&mut self) -> Result<bool> {
        let config = crate::r4_dense::Config::from_env()?;
        if config.is_some() != self.r4_dense_requested {
            return Err(Error::new("r4-dense: mode changed after forward construction"));
        }
        let Some(config) = config else { return Ok(false); };
        if self.forward_id != 0 || glm53f_kernels::CaptureGuard::active() {
            return Err(Error::new("r4-dense: owner preparation must precede forward and capture"));
        }
        // The original quantizer owns this pair; allocate it in cold preparation.
        let mut scratch = self.w8a8_scratch.try_borrow_mut()
            .map_err(|_| Error::new("r4-dense: quantizer scratch is already borrowed"))?;
        if scratch.is_none() {
            *scratch = Some(W8a8Scratch::alloc(W8a8ScratchNeed::for_index(&self.shapes))?);
        }
        crate::r4_dense::configure(&config)?;
        self.r4_dense_ready = true;
        Ok(true)
    }

    /// Actual new dispatch is diagnostic; the old witness judge remains strict.
    pub fn r4_dense_line(&self) -> Result<Option<String>> {
        if !self.r4_dense_requested { return Ok(None); }
        if !self.r4_dense_ready { return Err(Error::new("r4-dense: requested owner is not prepared")); }
        crate::r4_dense::line().map(Some)
    }

    /// Prepare the native3 owner in a controlled cold qualification or batch setup.
    pub fn configure_r4_dense3(&mut self) -> Result<bool> {
        let Some(config) = crate::r4_dense3::Config::from_env()? else { return Ok(false); };
        if !self.r4_dense_requested || !self.r4_dense_ready
            || (!self.r4_dense3_ready && self.forward_id != 0)
            || glm53f_kernels::CaptureGuard::active() {
            return Err(Error::new("r4-dense3: healthy cold M1 dense preparation required"));
        }
        crate::r4_dense3::configure(&config)?;
        self.r4_dense3_ready = true;
        Ok(true)
    }

    /// Prepare the opt-in owner on the real attention thread before readiness.
    pub fn configure_r4_router(&mut self) -> Result<bool> {
        let config=crate::r4_router::Config::from_env()?;
        if !self.r4_router_requested {
            if config.is_some() {return Err(Error::new("fixed-owner router mode changed after forward construction"));}
            return Ok(false);
        }
        let config=config.ok_or_else(||Error::new("fixed-owner router mode changed after forward construction"))?;
        crate::r4_router::cold_admission(self.forward_id,self.r2_poisoned.get(),CaptureGuard::active(),
            self.r3_workspace.borrow().is_some(),self.r3_request.is_some(),self.r4_router.is_some())?;
        if self.cfg.top_k!=8 || !self.cfg.norm_topk_prob || self.cfg.routed_scaling.to_bits()!=2.5f32.to_bits() || TrunkDims::resolve(&self.shapes)?.hidden!=6144 {
            return Err(Error::new("fixed-owner router configuration differs from the qualified checkpoint"));
        }
        let compute=self.r4_return_compute_stream.clone().ok_or_else(||Error::new("fixed-owner router requires the actual persistent decode stream"))?;
        let prefill=self.r4_prefill.as_ref().ok_or_else(||Error::new("fixed-owner router requires actual cold matrix prefill"))?.stream_owner();
        let device=self.r2_validate_device()?;
        if device!=i32::from(self.my_rank) {return Err(Error::new("fixed-owner router actual device and request owner disagree"));}
        self.r4_router=Some(crate::r4_router::Backend::new(&config,device,compute,prefill)?);
        Ok(true)
    }

    pub fn r4_router_metrics(&self) -> Result<Option<serde_json::Value>> {
        let Some(backend)=self.r4_router.as_ref() else {return Ok(None);};
        let r=backend.resources()?;
        Ok(Some(serde_json::json!({"backend":"persistent_fp32_pedantic_sg_warp","workspace_bytes":r.workspace_bytes,
            "scratch_bytes":r.scratch_bytes,"calls":r.calls,"caller_streams":r.caller_streams,"poisoned":r.poisoned,
            "deducted_reserve_bytes":crate::r4_router_budget::ROUTER_RESERVE,"quality":"UNJUDGED",
            "cold_memory_points_free_total":backend.cold_memory(),"cold_memory_scope":"before DLL load; after DLL load; after native create and resource query; primary context and all original model owners already resident",
            "physical_transient_peak_qualified":false})))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn r4_router_device(&mut self,stream:&Stream,input:&DeviceBuf,gate:&DeviceBuf,bias:&DeviceBuf,
        weights:&mut DeviceBuf,ids:&mut DeviceBuf,rows:u32,hidden:u32,experts:u32,top:u32,normalized:bool,scale:f32)->Result<()> {
        if self.r4_router_requested {
            let backend=self.r4_router.as_mut().ok_or_else(||Error::new("fixed-owner router actual owner was not cold-prepared"))?;
            return backend.route(stream,input,gate,bias,weights,ids,rows,hidden,experts,top,normalized,scale);
        }
        moe::router_device(stream,input,gate,bias,weights,ids,rows,hidden,experts,top,normalized,scale).map_err(kernel)
    }

    pub fn configure_r4_dense_batch(&mut self)->Result<bool> {
        let Some(config)=crate::r4_dense_batch::Config::from_env()? else {return Ok(false);};
        if !self.r4_dense_requested || !self.r4_dense_ready || (!self.r4_dense_batch_ready && self.forward_id!=0) || CaptureGuard::active() {return Err(Error::new("wide dense batch requires a healthy cold M1 owner"));}
        crate::r4_dense_batch::configure(&config)?;self.r4_dense_batch_ready=true;Ok(true)
    }
    pub fn finish_r4_dense_batch(&self)->Result<()> {if self.r4_dense_batch_ready {crate::r4_dense_batch::finish()?;}Ok(())}
    pub fn r4_dense_batch_line(&self)->Result<Option<String>> {if !self.r4_dense_batch_ready {return Ok(None);}crate::r4_dense_batch::line().map(Some)}
    pub fn r4_prefill_wide(&mut self,tokens:&[u32])->Result<Option<R4PrefillOutput>> {
        self.r4_prefill_wide_for_generation(tokens,true)
    }

    /// Explicit output demand; historical callers always request complete heads.
    pub fn r4_prefill_wide_for_generation(&mut self,tokens:&[u32],complete_heads:bool)->Result<Option<R4PrefillOutput>> {
        if !crate::dp8_moe::r4_wide_prefill_requested()? {return Ok(None);}
        let prepared=self.r4_prefill.take().ok_or_else(||Error::new("wide prefill prefix was not cold-prepared"))?;
        let result=prepared.run_wide(self,tokens,complete_heads);self.r4_prefill=Some(prepared);result.map(Some)
    }

    /// Prepare all layer bindings once, outside generation timing and capture.
    pub fn configure_r4_prefill(&mut self) -> Result<bool> {
        if crate::r4_prefill_state::mode_rows()? == 1 { return Ok(false); }
        if std::env::var_os("GLM53F_R5_NATIVE_MLA_DIR").is_some() {
            return Err(Error::new("native MLA cannot use the wide matrix prefill path"));
        }
        if self.r4_prefill.is_some() { return Err(Error::new("wide prefill prefix was already prepared")); }
        self.r4_prefill = Some(r4_prefill_trunk::Prepared::new(self)?);
        Ok(true)
    }

    pub fn r4_return_frame_retirement_metrics(&self)->serde_json::Value {
        let mut value=self.r4_route_producer.as_ref().map_or_else(||serde_json::json!({"observed":false,"completed_buffer_drops":0}),
            crate::r4_route_producer::Producer::return_frame_retirement_metrics);
        if self.r4_return_compute_stream.is_some() {
            value["persistent_compute_stream"]=serde_json::json!(true);
            value["cold_compute_stream_device_bytes"]=serde_json::json!(self.r4_return_compute_stream_device_bytes);
            value["cold_compute_stream_explicit_host_bytes"]=serde_json::json!(crate::r4_grouped_moe::return_frames::compute_stream_host_bytes());
        }
        value
    }
    pub fn r4_short_indexer_metrics(&self) -> serde_json::Value {
        serde_json::json!({"enabled":self.r4_short_indexer_enabled,
            "submitted_k_only_calls":self.r4_short_indexer_calls,"new_device_capacity_bytes":0})
    }

    pub fn r4_prefill_resource_metrics(&self) -> serde_json::Value {
        self.r4_prefill.as_ref().map_or(serde_json::Value::Null,|prepared|prepared.metrics(self))
    }

    /// One complete three-row prefill; legacy generation receives None unchanged.
    pub fn r4_prefill_three(&mut self, tokens: [u32; 3]) -> Result<Option<R4PrefillOutput>> {
        self.r4_prefill_three_for_generation(tokens,true)
    }

    /// Explicit output demand; full observations override the optional last row.
    pub fn r4_prefill_three_for_generation(&mut self, tokens: [u32; 3], complete_heads: bool) -> Result<Option<R4PrefillOutput>> {
        if crate::r4_prefill_state::mode_rows()? == 1 { return Ok(None); }
        let prepared = self.r4_prefill.take().ok_or_else(|| Error::new("wide prefill prefix was not cold-prepared"))?;
        let result = prepared.run(self, tokens, complete_heads);
        self.r4_prefill = Some(prepared);
        result.map(Some)
    }

    /// Complete every native3 reader before caller-owned tensors leave scope.
    pub fn finish_r4_dense3(&self) -> Result<()> {
        if self.r4_dense3_ready { crate::r4_dense3::finish()?; }
        Ok(())
    }

    pub fn r4_dense3_line(&self) -> Result<Option<String>> {
        if !self.r4_dense3_ready { return Ok(None); }
        crate::r4_dense3::line().map(Some)
    }

    /// Opt into the per-layer observation readback (default off).
    ///
    /// `false` (the default) reads back one hidden row per pass -- the last trunk
    /// layer's -- instead of one per layer. The per-layer readback fences the
    /// compute stream and round-trips the host for every layer, which is exactly
    /// the host stall the `glm53f-phase-time` split measures; turning it on is the
    /// switch a numeric-mismatch hunt uses to localise the first diverging layer.
    /// [`Self::capture_layer_rows`] implies it, because capturing rows *is* the
    /// explicit localisation request.
    pub fn set_per_layer_observation(&mut self, on: bool) {
        self.per_layer_obs = on;
    }

    /// Whether the per-layer observation readback is on.
    pub fn per_layer_observation(&self) -> bool {
        self.per_layer_obs || self.capture_rows
    }

    /// Opt into the attention -> router hand-off witness for one layer
    /// (`glm53f-e2e-l4`).
    ///
    /// The witness answers the one question the finite/non-finite refusal cannot: *which*
    /// row was already non-finite when the router read it, and whether this layer wrote it.
    /// For the witness layer `L` and its predecessor `L-1` it records, per row, the digest
    /// and the non-finite count (the layer input, the post-attention residual, and the
    /// post-attention **normed** row the router consumes), whether the normed buffer was
    /// written by this layer's own norm kernel (a finite sentinel fill plus a post-kernel
    /// check), the norm weight's own digest and non-finite count, the window-fence wait the
    /// layer's stage actually took (`waits=Some(k)` / `waits=None`), and -- for the witness
    /// layer -- whether the streamed window still holds the bytes the copy was given.
    ///
    /// Observation only (`judge=none`): it never refuses, never gates and never writes a
    /// value a later step reads. It costs a handful of 24 KiB readbacks and one 12 MiB
    /// readback per pass, and it prints even when the pass refuses, so the next lease is
    /// diagnostic on failure too.
    pub fn set_handoff_witness(&mut self, layer: Option<u16>) {
        self.handoff_witness = layer;
    }

    /// The layer the hand-off witness is installed for.
    pub fn handoff_witness(&self) -> Option<u16> {
        self.handoff_witness
    }

    /// The `glm53f-e2e-l4` witness lines of the last pass, in emission order. They exist
    /// even when the pass refused, so a producer prints them on **both** paths.
    pub fn handoff_lines(&self) -> &[String] {
        &self.handoff_lines
    }

    /// The staging lease line of the last pass (how many stage refills had to wait for the
    /// copy that read the stage).
    pub fn staging_line(&self) -> String {
        self.ring.staging_line()
    }


    /// Install the host reference row of one trunk layer (observation only).
    ///
    /// The row is the host oracle's running hidden state after the same layer at the
    /// logits-producing position (`Model::forward_layer`). It is compared with the device
    /// row by [`layer_drift`] and never gates; a layer without a row is reported as
    /// `amax_host=unavailable`.
    pub fn set_layer_reference(&mut self, layer: u16, row: Vec<f32>) {
        self.reference.insert(layer, row);
    }

    /// Whether any host reference row was installed.
    pub fn has_layer_reference(&self) -> bool {
        !self.reference.is_empty()
    }

    /// Stage the prompt token and logical position of the next [`Self::run`].
    ///
    /// This is the device twin of one host `Model::forward_decode(req, token, pos)` step:
    /// the next pass embeds `token`'s row and addresses the KV / indexer writes at
    /// `position` with `valid_len = position + 1` in the 16-byte parameter slot. A
    /// multi-token prompt is therefore walked as one decode step per token at positions
    /// `0..S-1` -- exactly the loop `e2e_generate` runs to produce the host `top1` the E8
    /// judge cross-checks -- instead of a single pass over the last token at position 0.
    ///
    /// Nothing is launched here; the caller controls the ordering. A position outside the
    /// installed arena is a named refusal before any device data is written.
    /// Start a new logical request in an immutable owner slot.
    /// Fixed-capacity owner buffers; construction is excluded from generation timing.
    pub fn configure_r3_workspace(&mut self) -> Result<()> {
        let output_events=crate::r3_workspace::output_events_requested()?;
        let param_view=crate::r4_decode_param_view::requested()?;
        let rope_frame=crate::r4_attention_rope_frame::requested()?;
        let static_index=crate::r4_attention_rope_frame::static_index::requested()?;
        let fixed_head=crate::r4_attention_rope_frame::fixed_head::requested()?;
        let layer_graph_config=crate::r4_layer_graph::Config::from_env()?;
        if layer_graph_config.is_some() && !(rope_frame&&static_index&&fixed_head&&param_view&&!output_events
            && self.r4_dense_requested&&self.r4_short_indexer_enabled
            && std::env::var("GLM53F_R4_LOCAL_COMPLETION_SNAPSHOT").as_deref()==Ok("1")
            && self.all_selected_order==indexer::AllSelectedOrder::Ascending) {
            return Err(Error::new("layer graph requires the qualified fixed-owner dense, completion, metadata, RoPE, index and head path"));
        }

        if fixed_head&&!static_index {return Err(Error::new("fixed head requires the immutable all-selected index frame"));}
        if static_index && !rope_frame {return Err(Error::new("immutable index requires the actual reserved RoPE frame"));}
        if rope_frame && !param_view {return Err(Error::new("RoPE frame requires the qualified original parameter views"));}
        let events = crate::r3_workspace::event_mode(std::env::var("GLM53F_R4_WORKSPACE_EVENTS").ok().as_deref())?;
        let budget = crate::r3_workspace::budget(std::env::var("GLM53F_R3_WORKSPACE_MIB").ok().as_deref())?;
        if budget == 0 {
            if events || param_view || output_events { return Err(Error::new("workspace events and metadata views require the original workspace pool")); }
            return Ok(());
        }
        if events && !self.r2_enabled() {
            return Err(Error::new("workspace events require the original fixed-owner resource state"));
        }
        if self.forward_id != 0 || self.r2_poisoned.get() || self.r3_workspace.borrow().is_some()
            || self.dp8_moe.is_none() || self.cfg.mtp_head {
            return Err(Error::new("fixed-owner workspace requires a fresh fixed-owner trunk DP8 instance"));
        }
        let device = self.r2_validate_device()?;
        let dims = TrunkDims::resolve(&self.shapes)?;
        if fixed_head {
            let vocab=self.shapes.get("lm_head.weight").ok_or_else(||Error::new("fixed head has no resident vocabulary geometry"))?.out_dim;
            crate::r4_attention_rope_frame::fixed_head::admit(fixed_head,static_index,dims.hidden,vocab)?;
        }
        let kv = self.kv.as_ref().ok_or_else(|| Error::new("fixed-owner workspace requires bound KV"))?;
        if kv.max_tokens > 128 || kv.dtype != KvDtype::Bf16 {
            return Err(Error::new("fixed-owner workspace requires bounded BF16 KV"));
        }
        if layer_graph_config.is_some() {
            crate::r4_layer_graph::admit(&crate::r4_layer_graph::Admission {
                events,frames:crate::r4_grouped_moe::return_frames::requested()?,params:param_view,
                parameter_parent:kv.params_owner.is_some(),rope:rope_frame,index:static_index,head:fixed_head,
                dense:self.r4_dense_requested,completion:std::env::var("GLM53F_R4_LOCAL_COMPLETION_SNAPSHOT").as_deref()==Ok("1"),
                history:self.r2_history_budget!=0&&std::env::var("GLM53F_R4_DEVICE_HISTORY").as_deref()==Ok("1"),
                short:self.r4_short_indexer_enabled,ascending:self.all_selected_order==indexer::AllSelectedOrder::Ascending,
                route:self.dp8_moe.as_ref().is_some_and(|peer|peer.uses_device_route()),
                trunk:self.cfg.layers==78&&!self.cfg.mtp_head&&self.cfg.compute.runs_head(),
                rows:crate::r4_prefill_state::mode_rows()?,max_tokens:kv.max_tokens,output_events,
            })?;
        }
        if param_view {
            crate::r4_decode_param_view::admit(&crate::r4_decode_param_view::ColdContext {
                events,frames:crate::r4_grouped_moe::return_frames::requested()?,
                route:self.dp8_moe.as_ref().is_some_and(|p|p.uses_device_route()),
                history:self.r2_history_budget!=0 && std::env::var("GLM53F_R4_DEVICE_HISTORY").as_deref()==Ok("1"),
                short:self.r4_short_indexer_enabled,rows:crate::r4_prefill_state::mode_rows()?,
                max_tokens:kv.max_tokens,index_topk:self.cfg.index_topk,params_bytes:kv.params.bytes(),
            })?;
        }
        if output_events {
            crate::r3_workspace::admit_output_events(&crate::r3_workspace::OutputAdmission {
                events,parameters:param_view,rope:rope_frame,static_index,fixed_head,
                history:self.r2_history_budget!=0 && std::env::var("GLM53F_R4_DEVICE_HISTORY").as_deref()==Ok("1"),
                short:self.r4_short_indexer_enabled,route:self.dp8_moe.as_ref().is_some_and(|p|p.uses_device_route()),
                rows:crate::r4_prefill_state::mode_rows()?,max_tokens:kv.max_tokens,
            })?;
        }
        let max_mlp = self.shapes.shapes.iter().filter(|(name, _)| name.contains(".mlp.") && name.ends_with(".gate_proj.weight"))
            .map(|(_, shape)| shape.out_dim as usize).max().ok_or_else(|| Error::new("fixed-owner workspace has no MLP geometry"))?;
        let h = dims.hidden as usize;
        let ql = dims.q_lora as usize;
        let kl = dims.kv_lora as usize;
        let kr = dims.qk_rope as usize;
        let heads = dims.num_heads as usize;
        let key = heads * dims.qk_head as usize;
        let value = heads * dims.v_head as usize;
        let ih = INDEXER_HEADS as usize;
        let id = INDEXER_HEAD_DIM as usize;
        let mut roles: Vec<(String, usize)> = [
            ("h1",h*4), ("qa",ql*4), ("q-resid",ql*4), ("kva",dims.kv_lora_rope as usize*4),
            ("kpass",kl*4), ("payload",kl*2), ("scale",16), ("rot-bf16",kr*2), ("kv-bf16",kl*2),
            ("q",key*4), ("idx-q",ih*id*4), ("idx-k",id*4), ("idx-row",id*2+16),
            ("idx-bf16",id*2), ("idx-scores",128*4), ("idx-mask",128),
            ("keys",128*key*4), ("values",128*value*4), ("expanded",heads*(dims.qk_nope+dims.v_head) as usize*4),
            ("attn",value*4), ("oa",h*4), ("h3",h*4), ("mlp-gate",max_mlp*4),
            ("mlp-up",max_mlp*4), ("mlp-act",max_mlp*4), ("mlp-y",h*4),
            ("router-weights",self.cfg.top_k as usize*4), ("router-indices",self.cfg.top_k as usize*4),
            ("indexer-cache-row",id*2+16), ("indexer-rows",128*id*4),
            ("mla-rope-cos",ROPE_DIM as usize*heads*4), ("mla-rope-sin",ROPE_DIM as usize*heads*4),
            ("idx-rope-cos",ROPE_DIM as usize*ih*4), ("idx-rope-sin",ROPE_DIM as usize*ih*4),
        ].into_iter().map(|(role, bytes)| (role.to_string(), bytes)).collect();
        for pos in 0..128 {
            for (role, bytes) in [("pass",kl*2), ("scale",16), ("rot",kr*2), ("latent",kl*4), ("roped",kr*4)] {
                roles.push((format!("history-{role}-{pos}"),bytes));
            }
        }
        if crate::r4_prefill_state::mode_rows()? == 3 { roles = r4_prefill_trunk::roles()?; }
        *self.r3_workspace.borrow_mut() = Some(if crate::dp8_moe::r4_wide_prefill_requested()? {
            crate::r3_workspace::Workspace::new_matrix(device,crate::r4_prefill_state::mode_rows()?)?
        } else {crate::r3_workspace::Workspace::new(device, roles)?});
        if events { self.r3_workspace.borrow_mut().as_mut().unwrap().enable_events()?; }
        if output_events { self.r3_workspace.borrow_mut().as_mut().unwrap().enable_output_events()?; }
        if crate::r4_grouped_moe::return_frames::requested()? {
            if !events {return Err(Error::new("fixed output frames require actual workspace event-mode admission"));}
            if self.r4_return_compute_stream.is_none() {
                let (stream,bytes)=crate::r4_grouped_moe::return_frames::prepare_compute_stream()?;
                self.r4_return_compute_stream=Some(stream);self.r4_return_compute_stream_device_bytes=bytes;
            }
        }
        self.r4_decode_param_view=param_view;
        if rope_frame {
            crate::r4_attention_rope_frame::admit(&crate::r4_attention_rope_frame::Admission {
                params:param_view,frames:self.r4_return_compute_stream.is_some(),events,
                history:self.r2_history_budget!=0&&std::env::var("GLM53F_R4_DEVICE_HISTORY").as_deref()==Ok("1"),
                route:self.dp8_moe.as_ref().is_some_and(|p|p.uses_device_route()),short:self.r4_short_indexer_enabled,
                trunk:self.cfg.layers==78&&!self.cfg.mtp_head&&self.cfg.compute.runs_head(),
                rows:crate::r4_prefill_state::mode_rows()?,max_tokens:kv.max_tokens,
                hidden:dims.hidden,heads:dims.num_heads,qk:dims.qk_head,rope:ROPE_DIM as u32,index_topk:self.cfg.index_topk,
            })?;
            let stream=std::sync::Arc::clone(self.r4_return_compute_stream.as_ref().expect("actual qualified compute stream"));
            let pool=self.r3_workspace.borrow();
            self.r4_attention_rope_frame=Some(crate::r4_attention_rope_frame::Frame::new(
                pool.as_ref().expect("actual original role pool"),stream,self.rope.cos(),self.rope.sin())?);
        }
        if layer_graph_config.is_some() {
            let stream=std::sync::Arc::clone(self.r4_return_compute_stream.as_ref().ok_or_else(||Error::new("layer graph actual retained compute stream absent"))?);
            let pool=self.r3_workspace.borrow();
            self.r4_layer_graph_values=Some(crate::r4_layer_graph_frame::Frame::new(pool.as_ref().expect("actual original role pool"),stream,true,128)?);
        }
        self.r4_layer_graph_config=layer_graph_config;

        Ok(())
    }

    pub fn r4_attention_rope_frame_metrics(&self)->serde_json::Value {
        self.r4_attention_rope_frame.as_ref().map_or_else(||serde_json::json!({"enabled":false}),|f|f.metrics())
    }

    pub fn r4_static_index_metrics(&self)->serde_json::Value {
        self.r4_attention_rope_frame.as_ref().map_or_else(||serde_json::json!({"enabled":false}),|frame|frame.static_index_metrics())
    }

    pub fn r4_fixed_head_metrics(&self)->serde_json::Value {
        self.r4_attention_rope_frame.as_ref().map_or_else(||serde_json::json!({"enabled":false}),|frame|frame.fixed_head_metrics())
    }

    pub fn r4_decode_param_view_metrics(&self)->serde_json::Value {
        crate::r4_decode_param_view::metrics(self.r4_decode_param_view,self.r4_decode_param_view_calls)
    }

    fn r3_temp<'s>(&self, stream: &'s Stream, role: &str, bytes: usize) -> Result<crate::r3_workspace::Buffer<'s>> {
        Self::r3_temp_pool(&self.r3_workspace, stream, role, bytes)
    }

    fn r3_temp_pool<'s>(workspace: &RefCell<Option<crate::r3_workspace::Workspace>>, stream: &'s Stream,
                        role: &str, bytes: usize) -> Result<crate::r3_workspace::Buffer<'s>> {
        if let Some(pool) = workspace.borrow().as_ref() {
            return pool.lease(role, bytes, stream);
        }
        DeviceBuf::alloc(bytes).map(crate::r3_workspace::Buffer::owned).map_err(host_error)
    }

    fn r3_upload<'s>(&self, stream: &'s Stream, role: &str, values: &[f32]) -> Result<crate::r3_workspace::Buffer<'s>> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buffer = self.r3_temp(stream, role, bytes.len())?;
        buffer.write(0, &bytes).map_err(host_error)?;
        Ok(buffer)
    }

    pub fn begin_r3_request(&mut self) -> Result<u64> {
        let result = self.begin_r3_request_inner();
        if result.is_err() {
            self.r2_poisoned.set(true);
            if let Some(request) = self.r3_request.as_mut() { request.poison(); }
        }
        result
    }

    fn begin_r3_request_inner(&mut self) -> Result<u64> {
        if self.r2_poisoned.get() || (self.dp8_moe.is_none() && self.r5_native_moe.is_none()) {
            return Err(Error::new("workspace reset requires a healthy fixed-owner DP8 instance"));
        }
        self.r2_validate_device()?;
        let epoch = self.r3_request.get_or_insert_with(Default::default).begin()?;
        if let Some(history) = self.r2_history.borrow_mut().as_mut() {
            if let Err(error) = history.reset_request() {
                self.r3_request.as_mut().unwrap().poison();
                return Err(error);
            }
        }
        self.logits = None;
        self.hidden = None;
        self.pending_token = None;
        self.embedded_token = None;
        self.index_carry = None;
        self.index_carry_stamp = None;
        self.captured_rows.clear();
        self.r5_feedback_step = false;
        self.r5_greedy_delivered.set(None);
        let arena = self.kv.as_mut().ok_or_else(|| Error::new("workspace reset requires KV storage"))?;
        arena.position = 0;
        arena.params.write(0, &step_param_bytes(&DecodeParams {
            request: arena.request, position: 0, valid_len: 0,
        })).map_err(host_error)?;
        Ok(epoch)
    }

    pub fn finish_r3_request(&mut self) -> Result<()> {
        self.r3_request.as_mut()
            .ok_or_else(|| Error::new("workspace request was never started"))?.finish()
    }

    pub fn stage_prompt_position(&mut self, token: u32, position: u32) -> Result<()> {
        self.stage_decode_position(position)?;
        self.pending_token = Some(token);
        self.r5_feedback_step = false;
        Ok(())
    }

    /// Keep the last delivered greedy key as the next decode input on this rank.
    pub fn stage_r5_device_feedback(&mut self, position: u32) -> Result<()> {
        if self.r5_native_moe.is_none()
            || self.r5_greedy_forward != Some(self.forward_id)
            || self.r5_greedy_delivered.get() != Some(self.forward_id)
            || self.kv.as_ref().and_then(|arena| arena.position.checked_add(1)) != Some(position)
        {
            return Err(Error::new("device feedback requires the immediately preceding delivered native token"));
        }
        self.stage_decode_position(position)?;
        self.r5_greedy_delivered.set(None);
        self.pending_token = None;
        self.r5_feedback_step = true;
        Ok(())
    }

    /// Feed a frozen teacher token through the same device embedding slot used by replay.
    pub fn stage_r5_teacher_feedback(&mut self, position: u32, token: u32) -> Result<()> {
        self.stage_r5_device_feedback(position)?;
        let workspace = self.r5_greedy.as_mut().expect("admitted device feedback owner");
        if let Err(failure) = workspace.write_teacher_after_drain(token) {
            self.r2_poisoned.set(true);
            if let Some(request) = self.r3_request.as_mut() {
                request.poison();
            }
            return Err(kernel(failure));
        }
        Ok(())
    }

    fn stage_decode_position(&mut self, position: u32) -> Result<()> {
        if let Some(request) = self.r3_request.as_mut() {
            request.stage(position)?;
        }
        let arena = self.kv.as_mut().ok_or_else(|| {
            Error::new(
                "forward-device: stage_prompt_position needs the paged KV arena; call \
                 install_kv_arena before staging a prompt position",
            )
        })?;
        if position >= arena.max_tokens {
            return Err(Error::new(format!(
                "forward-device: the KV arena covers max_tokens={} positions, so prompt \
                 position {position} cannot be staged",
                arena.max_tokens
            )));
        }
        arena
            .params
            .write(
                0,
                &step_param_bytes(&DecodeParams {
                    request: arena.request,
                    position,
                    valid_len: position + 1,
                }),
            )
            .map_err(|e| {
                Error::new(format!(
                    "forward-device: the parameter slot write at position {position} failed: {e}"
                ))
            })?;
        if let Some(indexer) = self.r5_sglang_indexer_k.as_mut() {
            if let Err(error) = indexer.stage_position(position) {
                self.r2_poisoned.set(true);
                if let Some(request) = self.r3_request.as_mut() {
                    request.poison();
                }
                return Err(error);
            }
        }
        arena.position = position;
        // The hidden state is the embedding row of `token`: a new token must rebuild it,
        // never re-read the previous step's post-trunk residual.
        self.hidden = None;
        self.embedded_token = None;
        Ok(())
    }

    /// Stage one explicit hidden row as the layer body's input, at an explicit position.
    ///
    /// `stage_prompt_position` stages a **token** and the embedding step derives the row;
    /// the MTP head's `eh_proj` output is a value the caller already computed, so this
    /// entrance uploads it directly and writes the KV parameter slot, exactly as
    /// `stage_prompt_position` does. A row whose width is not the trunk hidden width, or a
    /// position outside the installed arena, is a named refusal.
    pub fn stage_hidden_row(&mut self, row: &[f32], position: u32) -> Result<()> {
        if self.r4_attention_rope_frame.as_ref().is_some_and(|f|f.fixed_head_enabled()) {
            return Err(Error::new("fixed head refuses foreign explicit hidden inputs"));
        }
        let width = head_hidden_width(&self.shapes)? as usize;
        if row.len() != width {
            return Err(Error::new(format!(
                "forward-device: the staged hidden row has {} value(s), the trunk hidden width is \
                 {width}",
                row.len()
            )));
        }
        let arena = self.kv.as_mut().ok_or_else(|| {
            Error::new(
                "forward-device: stage_hidden_row needs the paged KV arena; call install_kv_arena \
                 before staging a layer input",
            )
        })?;
        if position >= arena.max_tokens {
            return Err(Error::new(format!(
                "forward-device: the KV arena covers max_tokens={} positions, so layer position \
                 {position} cannot be staged",
                arena.max_tokens
            )));
        }
        arena
            .params
            .write(
                0,
                &step_param_bytes(&DecodeParams {
                    request: arena.request,
                    position,
                    valid_len: position + 1,
                }),
            )
            .map_err(|e| {
                Error::new(format!(
                    "forward-device: the parameter slot write at position {position} failed: {e}"
                ))
            })?;
        arena.position = position;
        let mut bytes = Vec::with_capacity(row.len() * 4);
        for value in row {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        match self.hidden.as_mut() {
            Some(hidden) if hidden.bytes() == bytes.len() => hidden.write(0, &bytes).map_err(|e| {
                Error::new(format!("forward-device: the staged hidden row upload failed: {e}"))
            })?,
            _ => {
                let mut hidden = DeviceBuf::alloc(bytes.len()).map_err(host_error)?;
                hidden.write(0, &bytes).map_err(|e| {
                    Error::new(format!(
                        "forward-device: the staged hidden row upload failed: {e}"
                    ))
                })?;
                self.hidden = Some(hidden);
            }
        }
        // The row is explicit, so the embedding cache key no longer describes it: a later
        // `ensure_hidden` must rebuild rather than trust the token cache.
        self.pending_token = None;
        self.r5_feedback_step = false;
        self.embedded_token = None;
        Ok(())
    }

    /// Read the running hidden state back as f32 (the layer body's output row).
    ///
    /// The MTP entry table reads the body's output through this entrance: the body fuses
    /// the MLP residual into its own hidden buffer, so the read-back is the value the
    /// frozen chain's `moe` op carries as `mlp_out` plus the layer input.
    pub fn read_hidden_row(&self) -> Result<Vec<f32>> {
        let width = head_hidden_width(&self.shapes)? as usize;
        let hidden = self.hidden.as_ref().ok_or_else(|| {
            Error::new(
                "forward-device: no running hidden state exists, so there is no layer output to \
                 read back",
            )
        })?;
        let mut raw = vec![0u8; width * 4];
        hidden.read(0, &mut raw).map_err(|e| {
            Error::new(format!("forward-device: the hidden read-back failed: {e}"))
        })?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// The `width` f32 values of one device buffer, read back to the host.
    ///
    /// Observation only (the layer-78 MTP body face): every caller fences the producing
    /// kernel's stream **first**, because `DeviceBuf::read` copies on the per-thread
    /// default stream, which is not ordered with the non-blocking stream the kernels run
    /// on (the stale-read lesson of an early device run).
    fn read_f32_row(&self, buf: &DeviceBuf, width: u32, what: &str) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; width as usize * 4];
        buf.read(0, &mut raw)
            .map_err(|e| Error::new(format!("forward-device: the {what} readback failed: {e}")))?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Enable the layer-body sub-observation (the layer-78 MTP body-face witness).
    ///
    /// With it set, the next [`Self::compute_layer`] call additionally reads two
    /// hidden-width rows back to the host **after** the kernels that produced them (with
    /// an ordering fence, so the copy cannot race the kernel):
    ///
    /// * `attention_out` -- the running hidden after the `o_proj` residual add, i.e. the
    ///   attention op's output including its residual;
    /// * `moe_out` -- the MLP half's own output (routed experts plus the shared expert)
    ///   **before** the MLP residual add;
    ///
    /// plus the indexer's published top-k row. The readbacks are observation only: they
    /// feed the body-face witness, never a branch of the body. Off by default, so the
    /// trunk pass (which runs this body 29 times per forward) pays no extra traffic.
    pub fn set_body_observation(&mut self, on: bool) {
        self.body_obs = on;
        if !on {
            self.body_obs_attention = None;
            self.body_obs_attention_proj = None;
            self.body_obs_norm_weight = None;
            self.body_obs_moe = None;
            self.body_obs_index = None;
            self.body_obs_moe_input = None;
            self.body_obs_routed = None;
            self.body_obs_shared = None;
            self.body_obs_routing = None;
        }
    }

    /// Whether the body sub-observation is enabled.
    pub fn body_observation(&self) -> bool {
        self.body_obs
    }

    /// Take the last observed `(attention_out, moe_out)` pair, if the observation ran.
    ///
    /// Taking clears the values, so one observation cannot be read twice as if two bodies
    /// had produced it.
    pub fn take_body_observation(&mut self) -> Option<(Vec<f32>, Vec<f32>)> {
        match (self.body_obs_attention.take(), self.body_obs_moe.take()) {
            (Some(attention), Some(moe)) => Some((attention, moe)),
            _ => None,
        }
    }

    /// Take the last observed indexer top-k set, if the observation ran.
    pub fn take_body_index(&mut self) -> Option<Vec<u32>> {
        self.body_obs_index.take()
    }

    /// Take the last observed MoE input row (the post-attention RMSNorm's output).
    pub fn take_body_moe_input(&mut self) -> Option<Vec<f32>> {
        self.body_obs_moe_input.take()
    }

    /// The pre-residual `o_proj` row read back inside the layer body, when the body
    /// observation is on. `None` means the body did not produce it.
    pub fn take_body_attention_proj(&mut self) -> Option<Vec<f32>> {
        self.body_obs_attention_proj.take()
    }

    /// The widened f32 post-attention RMSNorm weight the norm kernel consumed, read back
    /// from the device. `None` when the body observation is off.
    pub fn take_body_norm_weight(&mut self) -> Option<Vec<f32>> {
        self.body_obs_norm_weight.take()
    }

    /// Take the last observed `(routed, shared)` contributions, if the MLP half ran.
    ///
    /// Taking clears the pair, for the same reason [`Self::take_body_observation`] does.
    pub fn take_body_moe_split(&mut self) -> Option<(Vec<f32>, Vec<f32>)> {
        match (self.body_obs_routed.take(), self.body_obs_shared.take()) {
            (Some(routed), Some(shared)) => Some((routed, shared)),
            _ => None,
        }
    }

    /// Take the last observed router selection `(indices, weights)`.
    pub fn take_body_routing(&mut self) -> Option<(Vec<u32>, Vec<f32>)> {
        self.body_obs_routing.take()
    }

    /// Install the paged KV arena the trunk's `kv_write` step writes into.
    ///
    /// The arena is one physical block per table stride (the smallest arena that can
    /// address `max_tokens`), attached as request `0`; the 16-byte parameter slot carries
    /// `(request, position, valid_len)` so the write address travels as device data, exactly
    /// as in the E4 captured step. A declarations-only build has no device to allocate the
    /// arena on, so this is a named refusal there.
    pub fn install_kv_arena(&mut self, cfg: &KvConfig, position: u32) -> Result<()> {
        self.install_kv_arena_reserving(cfg, position, 0, 0)
    }

    /// Install the paged KV arena with `reserved_indexer_slots` dedicated indexer-K
    /// positions appended after the trunk's full-layer set and a device row table
    /// sized for `global_req_bound` global request ids.
    ///
    /// The MTP head's layer-78 indexer-K slot is not a trunk position: it is
    /// `full_layers.len()`, the first position after the trunk's set. The arena must
    /// therefore address `full_layers.len() + reserved_indexer_slots` rows, or
    /// [`Self::compute_layer_with_indexer_cache`] refuses the head's pin because its
    /// derived slot has no physical row. The **stored** full-layer list stays the
    /// checkpoint's `indexer_types` set, so every trunk cache address and the
    /// `trunk_index_carry_role` predicate are unchanged, and layer 78 is never inserted
    /// into it (a head pin on a trunk full layer stays refused). `reserved_indexer_slots == 0`
    /// is byte-identical to [`Self::install_kv_arena`].
    ///
    /// `global_req_bound` is one past the largest **global** request id this arena must
    /// address. `table_stride` is a conflated axis -- it is both the
    /// per-request block cap and the device row count (`table_bytes = table_stride^2 *
    /// 4`) -- so it must satisfy the joint condition
    /// `table_stride >= max(blocks_per_request(), global_req_bound)`. The previous
    /// assembly took `blocks_per_request()` only, which accepts the stride but leaves a
    /// global row unaddressable; the bound is therefore an explicit parameter now. When
    /// `global_req_bound <= blocks_per_request()` the stride is unchanged and the arena
    /// is byte-identical to the old single-request one. `global_req_bound == 0` means
    /// "no global bound", the zero-cost no-op the single-card paths pass.
    pub fn install_kv_arena_reserving(
        &mut self,
        cfg: &KvConfig,
        position: u32,
        reserved_indexer_slots: u32,
        global_req_bound: u32,
    ) -> Result<()> {
        self.r2_refuse_rebind("KV arena replacement")?;
        if CaptureGuard::active() {
            return Err(eager_in_capture());
        }
        cfg.validate()
            .map_err(|e| Error::new(format!("forward-device: kv config: {e}")))?;
        // The joint condition's host half. Small bound: stride unchanged.
        let stride = crate::rank_arena::joint_table_stride(
            cfg.blocks_per_request(),
            global_req_bound,
        )
        .max(1);
        if position >= cfg.max_tokens || position >= cfg.block_tokens {
            return Err(Error::new(format!(
                "forward-device: the KV arena's write position {position} is outside the first \
                 block (block_tokens {}, max_tokens {})",
                cfg.block_tokens, cfg.max_tokens
            )));
        }
        self.r2_prepare_history(cfg, reserved_indexer_slots, 0)?;
        let geom = cfg
            .geometry_reserving(stride.max(1), stride, reserved_indexer_slots)
            .map_err(|e| Error::new(format!("forward-device: kv geometry: {e}")))?;
        let mut dev = KvDevice::new(geom).map_err(kernel)?;
        // One physical block per logical block: the arena is the minimum that can address
        // the whole table, so no two logical blocks alias.
        let table: Vec<u32> = (0..stride).collect();
        let req = dev.attach_request(&table).map_err(kernel)?;
        if req != 0 {
            return Err(Error::new(format!(
                "forward-device: the eager arena attaches its first request as 0, got {req}"
            )));
        }
        let mut params = DeviceBuf::alloc(glm53f_kernels::decode::DECODE_PARAM_BYTES)
            .map_err(host_error)?;
        params
            .write(
                0,
                &step_param_bytes(&DecodeParams {
                    request: 0,
                    position,
                    valid_len: position + 1,
                }),
            )
            .map_err(|e| Error::new(format!("forward-device: the parameter slot write failed: {e}")))?;
        let (params,params_owner)=crate::r4_layer_graph::retain_storage(params)?;
        self.kv = Some(KvArena {
            dev: KvBacking::Plain(Box::new(dev)),
            request: 0,
            params,params_owner,
            dtype: cfg.dtype,
            position,
            max_tokens: cfg.max_tokens,
            full_layers: cfg.full_layers.clone(),
        });
        Ok(())
    }

    /// Whether the paged KV arena is installed (the `kv_write` step's precondition).
    /// Install the actual per-rank storage used by this context's trunk payloads.
    pub fn install_rank_kv_arena(&mut self, cfg: &KvConfig, request: u32) -> Result<()> {
        self.r2_refuse_rebind("rank KV arena replacement")?;
        cfg.validate().map_err(|e| Error::new(e.to_string()))?;
        self.ownership.gate_read(request, self.my_rank).map_err(|e| Error::new(e.to_string()))?;
        self.r2_prepare_history(cfg, 0, request)?;
        let blocks = cfg.blocks_per_request();
        let geometry = crate::rank_arena::RankGeometry::derive(
            self.my_rank, self.ownership.cards(), blocks, blocks, self.ownership.admitted_requests().into_iter().max().unwrap_or(0).checked_add(1)
                .ok_or_else(|| Error::new("forward-device: request bound overflow"))?,
        ).map_err(|e| Error::new(e.to_string()))?;
        let device_geom = geometry.device_geometry(cfg).map_err(|e| Error::new(e.to_string()))?;
        geometry.check_device_geometry(&device_geom).map_err(|e| Error::new(e.to_string()))?;
        let dev = KvDevice::new(device_geom).map_err(kernel)?;
        let mut arena = RankArena::new(self.my_rank,
            geometry.local_geometry(cfg).map_err(|e| Error::new(e.to_string()))?, dev)
            .map_err(|e| Error::new(e.to_string()))?;
        let globals = arena.alloc(request, blocks, &self.ownership).map_err(|e| Error::new(e.to_string()))?;
        geometry.check_global_entries(&device_geom, &globals).map_err(|e| Error::new(e.to_string()))?;
        let foreign = self.ownership.admitted_requests().into_iter()
            .find(|&r| self.ownership.owner_rank(r).ok() != Some(self.my_rank))
            .ok_or_else(|| Error::new("forward-device: ranked arena requires a foreign negative"))?;
        if arena.attach(foreign, &self.ownership).is_ok() {
            return Err(Error::new("forward-device: foreign placement was accepted"));
        }
        let mut params = DeviceBuf::alloc(glm53f_kernels::decode::DECODE_PARAM_BYTES).map_err(host_error)?;
        params.write(0, &step_param_bytes(&DecodeParams { request, position: 0, valid_len: 1 })).map_err(host_error)?;
        let (params,params_owner)=crate::r4_layer_graph::retain_storage(params)?;
        self.kv = Some(KvArena { dev: KvBacking::Ranked(Box::new(arena)), request, params, params_owner, dtype: cfg.dtype,
            position: 0, max_tokens: cfg.max_tokens, full_layers: cfg.full_layers.clone() });
        if self.check_attention_ownership(foreign).is_ok() {
            return Err(Error::new("forward-device: foreign cached read was accepted"));
        }
        Ok(())
    }

    pub fn rank_kv_witness_line(&self) -> Result<String> {
        let arena = self.kv.as_ref().ok_or_else(|| Error::new("forward-device: no KV arena"))?;
        let KvBacking::Ranked(rank) = &arena.dev else { return Err(Error::new("forward-device: no retained rank arena")); };
        Ok(format!("glm53f-dp8-kv rank={} request={} blocks={:?} placement_refusals={} kv_rows={} indexer_rows={} scope={}",
            self.my_rank, arena.request, rank.blocks(), rank.placement_refusals(), rank.kv_rows_written(),
            rank.indexer_k_rows_written(), self.attention_scope_witness().scope()))
    }

    pub fn has_kv_arena(&self) -> bool {
        self.kv.is_some()
    }

    /// The layer's plan entry (a missing layer is a named refusal, never a skip).
    fn plan_layer(&self, layer: u16) -> Result<&LayerPlan> {
        self.plan
            .layers
            .iter()
            .find(|l| l.layer == layer)
            .ok_or_else(|| missing_layer(layer))
    }

    /// One resident slot of `layer`, matched on a dot boundary (and exact global norm match
    /// so `layers.45.{enorm,hnorm,shared_head.norm}.weight` can never shadow `model.language_model.norm.weight`).
    fn resident_slot(&self, layer: u16, suffix: &str) -> Result<TensorSlot> {
        let dot_suffix = format!(".{suffix}");
        self.plan_layer(layer)?
            .resident
            .iter()
            .find(|s| {
                if layer == GLOBAL_LAYER && suffix == "norm.weight" {
                    s.name == "model.language_model.norm.weight" || s.name == "model.norm.weight"
                } else {
                    s.name == suffix || s.name.ends_with(&dot_suffix)
                }
            })
            .cloned()
            .ok_or_else(|| {
                Error::new(format!(
                    "forward-device: layer {layer} has no resident slot ending in {suffix}; the \
                     trunk chain cannot find its weight"
                ))
            })
    }

    /// A non-owning device view of one resident weight of `layer`.
    fn resident_view(&self, layer: u16, suffix: &str) -> Result<DeviceBuf> {
        let slot = self.resident_slot(layer, suffix)?;
        self.resident.check_slot(&slot)?;
        Ok(self.resident.view(&slot))
    }

    /// The quantised activation the block-scaled GEMM reads -- the e4m3 bytes plus
    /// the `1x128` f32 scales, with no read-back and no host dequantisation.
    ///
    /// The `mma` arm calls this whether or not `GLM53F_W8A8` is set: e4m3 plus a 1x128 scale
    /// grid *is* that GEMM's input format. It is not a second activation switch, and the
    /// kernel's only dequantisation is the 128-K block fold.
    ///
    /// **This function allocates nothing per call.** The two scratch
    /// buffers live in [`Self::w8a8_scratch`] and are sized once, from the loader's widest
    /// `in_dim` ([`W8a8ScratchNeed::for_index`]), so the ~600 `cudaMalloc`/`cudaFree` pairs the
    /// `mma` arm used to perform per pass are gone. The buffers are handed to `f` as borrowed
    /// `&DeviceBuf`s; `f` runs while the scratch is borrowed, so `f` must not call back into
    /// this helper (a re-entrant call is the named refusal below, never a panic).
    ///
    /// A callback that copies `q`/`s` back to the host must fence `stream` first
    /// ([`sync_kernel_writes`]): the quantiser runs on `stream` while `DeviceBuf::read`
    /// copies on the per-thread default stream, and the two have no implicit ordering. The
    /// scalar arm is the only callback that reads back (`w8a8_activation_device`); the `mma`
    /// arm hands the scratch straight to a kernel on the same stream.
    ///
    /// The same fence is what makes the scalar arm's write-back safe. Its dequantised activation
    /// goes into the hoisted f32 buffer ([`W8a8ActScratch`]) with a host-synchronous
    /// `DeviceBuf::write` that runs *after* this fence -- and the fence has drained `stream`
    /// past this projection's quantiser, which `stream` ordered after the previous projection's
    /// GEMM. A callback that writes **before** fencing (or from another thread) would hand the
    /// GEMM an activation a still-running kernel can still be reading.
    ///
    /// A projection the scratch cannot hold -- a wider `in_dim` than any indexed weight, or
    /// more than [`W8A8_SCRATCH_ROWS`] rows -- is a **named refusal**, not a silent
    /// `cudaMalloc`: the sizing rule is "at construction, from the plan", and a call that
    /// breaks it must be fixed there.
    fn w8a8_quantised_device<T>(
        &self,
        stream: &Stream,
        x: &DeviceBuf,
        rows: u32,
        cols: u32,
        f: impl FnOnce(&DeviceBuf, &DeviceBuf) -> Result<T>,
    ) -> Result<T> {
        let need = W8a8ScratchNeed::for_projection(rows, cols)?;
        let mut slot = self.w8a8_scratch.try_borrow_mut().map_err(|_| {
            Error::new(
                "p6w1: the activation-quantiser scratch is already borrowed; the quantiser \
                 helper is not reentrant (the projection callback owns it for the duration of \
                 one projection)",
            )
        })?;
        if slot.is_none() {
            // The one allocation of the whole process for this arm: sized for the widest
            // projection the loader indexed, so it can never need to grow later.
            *slot = Some(W8a8Scratch::alloc(W8a8ScratchNeed::for_index(&self.shapes))?);
        }
        let scratch = slot
            .as_mut()
            .expect("the scratch was installed immediately above");
        if !scratch.need.covers(need) {
            return Err(Error::new(format!(
                "p6w1: the hoisted activation-quantiser scratch holds {}/{} B but this {rows}x\
                 {cols} projection needs {}/{} B (e4m3/scales). The scratch is sized once from \
                 the loader's widest in_dim x {W8A8_SCRATCH_ROWS} row(s); a projection above \
                 that bound must grow the scratch at construction, never with a per-projection \
                 cudaMalloc",
                scratch.need.elems, scratch.need.scale_bytes, need.elems, need.scale_bytes
            )));
        }
        act_quant::act_quant_dynamic_f32(
            stream,
            x,
            &mut scratch.q,
            &mut scratch.s,
            rows,
            cols,
            Fp8ScaleFmt::F32,
        )
        .map_err(|e| {
            Error::new(format!(
                "p6w1: activation quantiser has no device entry ({e}); the switch-on arm \
                 refuses rather than sending the f32 activation straight to the GEMM"
            ))
        })?;
        f(&scratch.q, &scratch.s)
    }

    /// The opt-in (`GLM53F_W8A8=1`) scalar-arm bridge -- quantise the f32 activation
    /// to e4m3 plus one f32 scale per 1x128 group with the f32 quantiser, dequantise it back to
    /// f32, and hand the resulting tensor to the caller.
    ///
    /// The GEMM is **not** in this function on purpose: the caller feeds either this tensor
    /// or its own `x` to the same `grouped_gemm_device` call, so the only variable this arm adds is
    /// the quantisation error (the `mma` arm changes the GEMM separately).
    ///
    /// With `GLM53F_W8A8=0` (the default) this returns `None` before it allocates a buffer,
    /// launches a kernel or touches the activation, so a default run is the pre-w8a8 path bit
    /// for bit (`G-P6-1.1`). An unknown switch value is a named refusal, never a fallback
    /// (`G-P6-1.9` (3)). The `mma` arm bypasses this function (it has no f32 GEMM to feed).
    fn w8a8_activation_device(
        &self,
        stream: &Stream,
        x: &DeviceBuf,
        rows: u32,
        cols: u32,
    ) -> Result<Option<DeviceBuf>> {
        let switches = w8a8::switches()?;
        if !switches.quantises() {
            return Ok(None);
        }
        self.w8a8_quantised_device(stream, x, rows, cols, |q, s| {
            // Order the readback after the quantiser kernel before copying one byte of it.
            //
            // The quantiser was launched on the pass's non-blocking stream, while
            // `DeviceBuf::read` queues its D2H copy on the calling thread's per-thread default
            // stream (glm53f-kernels/src/host.rs:9-16, :442-462). Those two streams have no
            // implicit ordering, so a read issued right after the launch can copy the
            // scratch's **pre-kernel** contents -- the stale-read defect
            // `sync_kernel_writes` documents from an earlier device run (:1083). The certification
            // run measured exactly that shape:
            // the scalar arm reported `rel=1.347058` against a same-lease f32 control
            // (`775dacea9fee4cd4`, top1=64) while its quantiser witness was green, because
            // the host dequantised whatever the scratch held at copy time instead of this
            // projection's quantisation. The `mma` arm deliberately has no fence here: it
            // hands `q`/`s` to a kernel on the same `stream`, so nothing crosses a stream.
            sync_kernel_writes(stream, "the w8a8 activation-quantiser readback")?;

            // The dequantisation half runs on the host: the scalar GEMM takes f32. The
            // block-scaled GEMM reads `q`/`s` directly and dequantises one 128-K block per
            // scale slot inside the kernel, which is why the `mma` arm does not call this
            // function. This leg and the sandbox lane both call `w8a8::dequant_host`, so
            // there is one implementation.
            let mut q_host = vec![0u8; rows as usize * cols as usize];
            q.read(0, &mut q_host).map_err(|e| {
                Error::new(format!(
                    "forward-device: the w8a8 quantised activation read failed: {e}"
                ))
            })?;
            let mut s_bytes = vec![0u8; s.bytes()];
            s.read(0, &mut s_bytes).map_err(|e| {
                Error::new(format!(
                    "forward-device: the w8a8 activation scale read failed: {e}"
                ))
            })?;
            let s_host: Vec<f32> = s_bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            // The dequantisation itself is host code (the unchanged Plain grouped GEMM takes
            // f32), and the result is written into the scalar arm's **hoisted** f32 buffer rather
            // than a per-projection allocation. Both halves of that are ordered explicitly
            // (`W8a8ActScratch`): `DeviceBuf::write` synchronises the per-thread default stream
            // so the bytes are in device memory before it returns, and it runs after the fence
            // above -- which drained the pass stream past this projection's quantiser launch,
            // itself ordered after the previous projection's GEMM. So the buffer cannot be
            // overwritten under a GEMM that is still reading it, and it is never freed while
            // the pass can still reach it (`upload_f32`'s owned temporary used to be dropped
            // with `cudaFree` right after the GEMM was launched).
            let bytes = w8a8::scalar_activation_bytes(&q_host, &s_host, rows, cols)?;
            let mut slot = self.w8a8_act.try_borrow_mut().map_err(|_| {
                Error::new(
                    "p6w1: the scalar arm's f32 activation buffer is already borrowed; the w8a8 \
                     bridge is not reentrant (one projection owns it at a time)",
                )
            })?;
            if slot.is_none() {
                // The scalar arm's one allocation: sized for the widest projection the loader
                // indexed, so no projection can need it to grow (the hoisted-scratch rule).
                *slot = Some(W8a8ActScratch::alloc(W8a8ScratchNeed::for_index(&self.shapes))?);
            }
            slot.as_mut()
                .expect("the f32 activation buffer was installed immediately above")
                .write_activation(&bytes, rows, cols)
                .map(Some)
        })
    }

    /// One FP8 projection through the GEMM the switches select.
    ///
    /// The `scalar` arm is the opt-in path: an optional quantise -> dequantise bridge in front of
    /// the unchanged grouped GEMM. The `mma` arm quantises the activation and calls the
    /// block-scaled entry, whose kernel folds one `s_a * s_w` per 128-K block; the host never
    /// dequantises on that arm. Both branches live here so the resident and streamed wrappers
    /// cannot drift, and the default (`scalar`, switches off) is byte-for-byte the old call.
    #[allow(clippy::too_many_arguments)]
    fn fp8_linear_gemm(
        &self,
        stream: &Stream,
        weight: &DeviceBuf,
        scale: &DeviceBuf,
        x: &DeviceBuf,
        rows: u32,
        in_dim: u32,
        out_dim: u32,
        out: &mut DeviceBuf,
    ) -> Result<()> {
        let switches = w8a8::switches()?;
        // The w8a8 lane witness: count the projection and, below, the quantiser work it took.
        // Observation only -- the counters change no buffer, no launch and no branch on the
        // numeric path, so the switch-off lane stays the pre-w8a8 path (G-P6-1.1).
        let mut lane = self.w8a8_lane.get();
        lane.note_call();
        if self.r4_dense3_ready && rows != 1 {
            if !self.r4_dense_ready || switches.gemm != w8a8::GemmArm::Mma {
                return Err(Error::new("r4-dense3: prepared dense owner and original MMA quantizer required"));
            }
            let result = crate::r4_dense3::project(stream, weight, scale, x, rows, in_dim, out_dim, out);
            if result.is_ok() {
                lane.note_dispatch(w8a8::KernelUsed::R4CutlassDenseNative3);
                lane.record_quantised(rows, in_dim, false)?;
            }
            self.w8a8_lane.set(lane);
            return result;
        }
        if self.r4_dense_requested {
            if !self.r4_dense_ready || switches.gemm != w8a8::GemmArm::Mma {
                return Err(Error::new("r4-dense: prepared owner and original mma quantizer are required"));
            }
            lane.note_dispatch(w8a8::KernelUsed::R4CutlassDense);
            let result = crate::r4_dense::projection(stream, rows, out_dim, in_dim, |backend| {
                self.w8a8_quantised_device(stream, x, rows, in_dim, |q, s| {
                    backend.run(stream, q, s, weight, scale, out, rows, in_dim, out_dim)
                })
            });
            let recorded = lane.record_quantised(rows, in_dim, false);
            self.w8a8_lane.set(lane);
            recorded?;
            return result;
        }
        if switches.gemm == w8a8::GemmArm::Mma {
            let (scale_rows, scale_cols) =
                glm53f_kernels::fp8_layout::scale_shape(out_dim, in_dim);
            // Record the kernel the dispatch actually takes, next to the function
            // pointer that is called. `kernel_used=` must never be derived from the parsed
            // switches: that is the shape that let a lane print `w8a8-quant-mma` on top of
            // f32-baseline numbers.
            let gemm_entry = grouped_gemm::w8a8_gemm_device;
            lane.note_dispatch(w8a8::KernelUsed::W8a8Mma);
            // The quantiser writes the hoisted scratch and this callback
            // is the whole rest of the projection -- one launch on the two borrowed buffers,
            // and nothing is allocated here. The two device allocations that used to sit on
            // this line (a `cudaMalloc` plus the `cudaFree` in `Drop`, both device-wide quiesce
            // points) ran ~600 times per pass inside an overlapped layer body, which is the
            // shape the two hung `GLM53F_W8A8_GEMM=1` lanes had.
            let result = self.w8a8_quantised_device(stream, x, rows, in_dim, |q, s| {
                gemm_entry(
                    stream,
                    q,
                    s,
                    weight,
                    scale,
                    out,
                    rows,
                    in_dim,
                    out_dim,
                    scale_rows,
                    scale_cols,
                )
                .map_err(kernel)
            });
            let recorded = lane.record_quantised(rows, in_dim, false);
            self.w8a8_lane.set(lane);
            recorded?;
            return result;
        }
        // S2: the opt-in activation arm. Off (the default) resolves to `None` here -- no
        // buffer, no launch -- and the GEMM below sees the caller's own `x`, so the
        // switch-off path is the pre-w8a8 path (G-P6-1.1) and the switch-on path feeds the
        // same GEMM call (this arm adds quantisation only).
        let quantised = self.w8a8_activation_device(stream, x, rows, in_dim)?;
        let activation = quantised.as_ref().unwrap_or(x);
        let gemm_entry = grouped_gemm::grouped_gemm_device;
        lane.note_dispatch(w8a8::KernelUsed::Plain);
        let result = gemm_entry(
            stream,
            activation,
            weight,
            scale,
            out,
            rows,
            in_dim,
            out_dim,
            GROUPED_GEMM_KIND,
        )
        .map_err(kernel);
        let recorded = if quantised.is_some() {
            lane.record_quantised(rows, in_dim, true)
        } else {
            Ok(())
        };
        self.w8a8_lane.set(lane);
        recorded?;
        result
    }

    /// The lane's w8a8 witness, resolved against the process switches.
    ///
    /// One line per lane, printed by the lane driver after the forward
    /// ([`Self::judge_w8a8_lane`] is the matching gate): the arm the switches name plus this
    /// pass's counters. A lane that never reaches an FP8 projection therefore prints the
    /// `f32-baseline` (or the requested arm with `quantiser_runs=0`) instead of leaving a
    /// silent zero that no reader can attribute -- the defect `w8a8_any=0` had on
    /// `reports/glm53f-e5-e2e/20261022-074015`.
    pub fn w8a8_line(&self) -> String {
        let lane = self.w8a8_lane.get();
        match w8a8::switches() {
            Ok(switches) => lane.line(switches),
            // A refused switch is a named refusal, never a plausible arm: the lane driver
            // turns this into its own FAIL line instead of a witness it cannot back.
            Err(e) => format!("w8a8 refusal={}", e.message()),
        }
    }

    /// How many FP8 projections the switch-selected path served in this process.
    pub fn w8a8_calls(&self) -> u64 {
        self.w8a8_lane.get().calls
    }

    /// The hoisted w8a8 scratch's bytes: the quantiser's `q`/`s` pair (allocated once)
    /// plus, on the scalar arm, the dequantised f32 activation ([`W8a8ActScratch`]).
    ///
    /// `0` until the first w8a8 projection installs the pair, and `0` for the whole life of a
    /// lane that takes no w8a8 projection -- which is why it is a **named** device-memory item
    /// ([`Self::device_mem_items`]) rather than an unaccounted extra: it appears in the
    /// `cudaMemGetInfo` drop after the first pass, so an unnamed term would show up as a
    /// nonzero `residual_bytes` and make the G-P5A1-9 identity red for the wrong reason.
    pub fn w8a8_scratch_bytes(&self) -> u64 {
        let quantiser = match self.w8a8_scratch.try_borrow() {
            Ok(slot) => slot.as_ref().map_or(0, |s| s.need.bytes()),
            // A borrow in flight means a projection is mid-flight; reporting `0` would
            // understate the account, so report the sizing rule's figure instead of a guess.
            Err(_) => W8a8ScratchNeed::for_index(&self.shapes).bytes(),
        };
        let activation = match self.w8a8_act.try_borrow() {
            Ok(slot) => slot.as_ref().map_or(0, |s| s.act.bytes() as u64),
            // Same rule as above: a projection mid-flight holds the borrow and the buffer.
            Err(_) => W8a8ScratchNeed::for_index(&self.shapes).elems as u64 * 4,
        };
        quantiser + activation
    }

    /// The lane-level w8a8 gate: the counters must match the arm the switches name.
    ///
    /// `GLM53F_W8A8=0` with any quantiser work is red by name (the switch-off promise is
    /// exactly what a false green would claim), a switch-on lane that skipped the quantiser is
    /// red too, and a lane with no projection cannot claim the arm ran.
    pub fn judge_w8a8_lane(&self) -> Result<()> {
        self.w8a8_lane.get().judge(w8a8::switches()?)
    }

    /// The lane-level discriminating gate: an arm that ran must have moved the device logits.
    ///
    /// Called by the e5-e2e producer with the digest it is about to print and the **control
    /// digest measured in the same lease** (resolved from
    /// `GLM53F_W8A8_CONTROL_SHA`/`GLM53F_W8A8_CONTROL_JOB` by [`w8a8::control_digest`]; `None`
    /// when the pair is absent or from another job). The control lane's own digest is the
    /// control; an arm is red **only** when its digest equals that control, and an arm with
    /// no control is `no-op=unjudged` by name instead of firing on a bare constant (ledger
    /// #214/#215). The digest constant is no longer this gate's comparison object.
    pub fn judge_w8a8_logits(
        &self,
        logits_sha: u64,
        control: Option<u64>,
    ) -> w8a8::W8a8LogitsVerdict {
        self.w8a8_lane.get().judge_logits(logits_sha, control)
    }

    /// The arm this lane's recorded dispatch says ran (`off`/`s2`/`s4`/`unrecorded`).
    ///
    /// Read from the witness, never re-derived from `GLM53F_W8A8*`: the digest line prints it
    /// so the digest is never separated from the arm that produced it.
    pub fn w8a8_arm(&self) -> &'static str {
        self.w8a8_lane.get().arm().as_str()
    }

    /// The kernel the lane's dispatch recorded, for the verdict line.
    pub fn w8a8_kernel_used(&self) -> &'static str {
        self.w8a8_lane
            .get()
            .kernel_used
            .map(w8a8::KernelUsed::as_str)
            .unwrap_or("unrecorded")
    }

    /// One FP8 projection through the existing grouped GEMM (`Plain`, one expert group of
    /// `rows` rows), with both the weight and its block scale as resident arena views.
    #[allow(clippy::too_many_arguments)]
    fn fp8_linear_device(
        &self,
        stream: &Stream,
        layer: u16,
        suffix: &str,
        x: &DeviceBuf,
        rows: u32,
        out_dim: u32,
        in_dim: u32,
        out: &mut DeviceBuf,
    ) -> Result<()> {
        if let Some(dense) = self.r5_native_dense.as_ref() {
            use crate::r5_native_dense::Role;
            let role = match suffix {
                "self_attn.q_b_proj.weight" => Some(Role::QueryB),
                "self_attn.kv_b_proj.weight" if dense.contains(layer, Role::KvB) => Some(Role::KvB),
                "self_attn.o_proj.weight" => Some(Role::AttentionOut),
                name if name.ends_with("mlp.down_proj.weight")
                    || name.ends_with("mlp.shared_experts.down_proj.weight") => Some(Role::Down),
                _ => None,
            };
            if let Some(role) = role {
                return dense.project(stream, layer, role, rows, x, (out, None));
            }
        }
        let weight = self.resident_view(layer, suffix)?;
        let scale = self.resident_view(layer, &format!("{suffix}{}", crate::weights::SCALE_SUFFIX))?;
        if weight.bytes() < out_dim as usize * in_dim as usize {
            return Err(Error::new(format!(
                "forward-device: layer {layer} {suffix} is {} B, the [{out_dim}, {in_dim}] FP8 \
                 weight needs {} B",
                weight.bytes(),
                out_dim as usize * in_dim as usize
            )));
        }
        // The switch-selected GEMM. With both switches off (the default) this
        // is the old scalar call with the caller's own `x`, so the default path is the
        // pre-w8a8 path (G-P6-1.1).
        self.fp8_linear_gemm(stream, &weight, &scale, x, rows, in_dim, out_dim, out)
    }

    /// A non-owning view of the running hidden state (the layer input / residual base).
    fn hidden_view(&self) -> Result<DeviceBuf> {
        let h = self.hidden.as_ref().ok_or_else(|| {
            Error::new(
                "forward-device: the trunk chain has no hidden state; the embedding step must run \
                 first",
            )
        })?;
        Ok(DeviceBuf::from_dev_ptr(h.ptr().cast_mut(), h.bytes()))
    }

    fn rotate_r5_rope(
        &self, stream: &Stream, x: &mut DeviceBuf, rows: u32, row_len: u32, layout: RopeLayout,
    ) -> Result<()> {
        let arena = self.kv.as_ref().ok_or_else(|| Error::new("native live RoPE requires bound KV"))?;
        rope::apply_rope_interleaved_position(
            stream, x, self.rope.cos(), self.rope.sin(), rows, row_len, layout,
            &arena.params, arena.max_tokens,
        ).map_err(kernel)
    }

    /// The `[1, 64]` view of the resident rope tables for `pos` (the cos/sin pair the rope
    /// entry reads; the tables are resident device buffers).
    fn rope_row(&self, pos: u32) -> Result<(DeviceBuf, DeviceBuf)> {
        let row = ROPE_DIM as usize * 4;
        let off = pos as usize * row;
        let cos = self.rope.cos();
        let sin = self.rope.sin();
        if off + row > cos.bytes() || off + row > sin.bytes() {
            return Err(Error::new(format!(
                "forward-device: position {pos} is outside the resident rope table ({} B, {} \
                 positions)",
                cos.bytes(),
                cos.bytes() / row
            )));
        }
        Ok((
            DeviceBuf::from_dev_ptr(cos.ptr_at(off).cast_mut(), row),
            DeviceBuf::from_dev_ptr(sin.ptr_at(off).cast_mut(), row),
        ))
    }

    /// A `[rows, 64]` rope table for `pos`, built by replicating the resident row `rows`
    /// times.
    ///
    /// `apply_rope_interleaved` reads one 64-wide table row per row it rotates, so rotating
    /// `heads` rows of a `qk_head`-wide query needs the position's row broadcast over the
    /// head axis (host `forward.rs::rope_table_per_head`). The resident table is one row per
    /// position, so the broadcast is materialised here from **those** device bytes (a read
    /// back and a small upload; the eager path is not inside a capture window, and no new
    /// kernel is allowed).
    fn rope_broadcast<'s>(&self, stream: &'s Stream, pos: u32, rows: u32, role: &str) -> Result<(crate::r3_workspace::Buffer<'s>, crate::r3_workspace::Buffer<'s>)> {
        if rows == 0 {
            return Err(Error::new(
                "forward-device: the rope broadcast needs at least one row",
            ));
        }
        let row = ROPE_DIM as usize * 4;
        let off = pos as usize * row;
        let cos = self.rope.cos();
        let sin = self.rope.sin();
        if off + row > cos.bytes() || off + row > sin.bytes() {
            return Err(Error::new(format!(
                "forward-device: position {pos} is outside the resident rope table"
            )));
        }
        let mut one_c = vec![0u8; row];
        let mut one_s = vec![0u8; row];
        cos.read(off, &mut one_c)
            .map_err(|e| Error::new(format!("forward-device: rope cos read failed: {e}")))?;
        sin.read(off, &mut one_s)
            .map_err(|e| Error::new(format!("forward-device: rope sin read failed: {e}")))?;
        let mut c = Vec::with_capacity(row * rows as usize);
        let mut s = Vec::with_capacity(row * rows as usize);
        for _ in 0..rows {
            c.extend_from_slice(&one_c);
            s.extend_from_slice(&one_s);
        }
        let mut cos_out = self.r3_temp(stream, &format!("{role}-cos"), c.len())?;
        let mut sin_out = self.r3_temp(stream, &format!("{role}-sin"), s.len())?;
        cos_out
            .write(0, &c)
            .map_err(|e| Error::new(format!("forward-device: the rope cos broadcast failed: {e}")))?;
        sin_out
            .write(0, &s)
            .map_err(|e| Error::new(format!("forward-device: the rope sin broadcast failed: {e}")))?;
        Ok((cos_out, sin_out))
    }

    /// The f32 view of one FP8 resident weight (weight + block scale).
    ///
    /// The DSA indexer device entries and `moe::router` consume f32 weights (host
    /// `forward.rs::indexer_topk_seq_host` dequantizes `wk`/`wq_b` before projecting), but
    /// the arena holds them FP8. There is no generic fp8->f32 widening device entry in the
    /// reuse surface and the eager path is not inside a capture window, so the widening
    /// happens on the host from the **arena's own bytes** and the f32 result is uploaded:
    /// the device entry still receives only a `DeviceBuf`, and no new
    /// kernel is added.
    fn resident_fp8_f32(
        &self, layer: u16, suffix: &str, out_dim: u32, in_dim: u32,
    ) -> Result<DeviceBuf> {
        if self.r2_weight_views.borrow().is_some() {
            return self.r2_converted_view(layer, suffix, "fp8", out_dim as usize, in_dim as usize,
                || self.resident_fp8_f32_uncached(layer, suffix, out_dim, in_dim));
        }
        self.resident_fp8_f32_uncached(layer, suffix, out_dim, in_dim)
    }

    fn resident_fp8_f32_uncached(
        &self,
        layer: u16,
        suffix: &str,
        out_dim: u32,
        in_dim: u32,
    ) -> Result<DeviceBuf> {
        let weight = self.resident_view(layer, suffix)?;
        let scale = self.resident_view(layer, &format!("{suffix}{}", crate::weights::SCALE_SUFFIX))?;
        let need = out_dim as usize * in_dim as usize;
        if weight.bytes() < need {
            return Err(Error::new(format!(
                "forward-device: layer {layer} {suffix} is {} B, the [{out_dim}, {in_dim}] \
                 weight needs {need} B",
                weight.bytes()
            )));
        }
        let (sr, sc) = glm53f_kernels::fp8_layout::scale_shape(out_dim, in_dim);
        let scale_need = sr as usize * sc as usize * 4;
        if scale.bytes() < scale_need {
            return Err(Error::new(format!(
                "forward-device: layer {layer} {suffix} scale is {} B, needs {scale_need} B",
                scale.bytes()
            )));
        }
        let mut raw = vec![0u8; need];
        weight.read(0, &mut raw).map_err(|e| {
            Error::new(format!(
                "forward-device: layer {layer} {suffix} weight readback failed: {e}"
            ))
        })?;
        let mut sraw = vec![0u8; scale_need];
        scale.read(0, &mut sraw).map_err(|e| {
            Error::new(format!(
                "forward-device: layer {layer} {suffix} scale readback failed: {e}"
            ))
        })?;
        let scales: Vec<f32> = sraw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut out = vec![0.0f32; need];
        dequant::dequant_block_f32_host(&raw, &scales, out_dim, in_dim, (sr, sc), &mut out)
            .map_err(|e| {
                Error::new(format!(
                    "forward-device: layer {layer} {suffix} dequant failed: {e}"
                ))
            })?;
        upload_f32(&out)
    }

    /// The f32 view of one BF16 resident tensor (the indexer's `k_norm` pair and
    /// `weights_proj`, the router gate).
    ///
    /// Same no-device-widening route as [`Self::resident_fp8_f32`]: the BF16 bytes come
    /// from the arena and the widening is the host scalar twin.
    fn resident_bf16_f32(&self, layer: u16, suffix: &str, values: usize) -> Result<DeviceBuf> {
        if self.r2_weight_views.borrow().is_some() {
            return self.r2_converted_view(layer, suffix, "bf16", values, 1,
                || self.resident_bf16_f32_uncached(layer, suffix, values));
        }
        self.resident_bf16_f32_uncached(layer, suffix, values)
    }

    fn resident_bf16_f32_uncached(&self, layer: u16, suffix: &str, values: usize) -> Result<DeviceBuf> {
        let view = self.resident_view(layer, suffix)?;
        let need = values * 2;
        // Exactly, not "at least": a slot that is *larger* than the BF16 row is the
        // dangerous case, because reading its first `need` bytes as BF16 pairs the two
        // halves of a wider element. A `F32`-stored router row widened that way lands on
        // BF16 NaN patterns, so the size disagreement is refused here by name instead of
        // being reinterpreted (the plan already refuses a declared dtype that disagrees
        // with the role; this is the second net for a slot built some other way).
        if view.bytes() != need {
            return Err(Error::new(format!(
                "forward-device: layer {layer} {suffix} is {} B, but the {values}-value BF16 \
                 role needs exactly {need} B; a wider slot is not a longer BF16 row (an \
                 F32-stored row read as BF16 pairs the halves of every f32 value), so the \
                 widen path refuses the size rather than reinterpreting the declared bytes",
                view.bytes()
            )));
        }
        let mut raw = vec![0u8; need];
        view.read(0, &mut raw).map_err(|e| {
            Error::new(format!(
                "forward-device: layer {layer} {suffix} readback failed: {e}"
            ))
        })?;
        let out: Vec<f32> = par_widen_bf16(&raw, stage_threads(raw.len()));
        upload_f32(&out)
    }

    /// The host-side non-finite count of one device buffer, as a witness field.
    ///
    /// Terminal-refusal observation only: the pass has already refused, so one extra
    /// readback buys the next lease the distinction between a corrupt weight row and a
    /// corrupt input row. A buffer that cannot be read or scanned is reported as such
    /// instead of failing the diagnosis it exists to serve.
    fn non_finite_witness(buf: &DeviceBuf, dtype: &Dtype, values: usize) -> String {
        let Some(elem) = dtype.element_size() else {
            return format!("unscannable(dtype {dtype})");
        };
        let need = values.saturating_mul(elem as usize);
        if buf.bytes() < need {
            return format!("unreadable(need {need} B, have {} B)", buf.bytes());
        }
        let mut raw = vec![0u8; need];
        if let Err(e) = buf.read(0, &mut raw) {
            return format!("readback-failed({e})");
        }
        match crate::weights::scan_non_finite(dtype, &raw) {
            Ok(scan) => format!(
                "{} first={}",
                scan.count,
                scan.first
                    .map_or_else(|| "none".to_string(), |i| i.to_string())
            ),
            Err(e) => format!("scan-refused({e})"),
        }
    }

    /// One row's hand-off witness fields: `digest=<hex> non_finite=<n> first=<i|none>`.
    ///
    /// The readback is fenced first ([`sync_kernel_writes`]) because `DeviceBuf::read` copies
    /// on the per-thread default stream while the layer body launches on the pass's
    /// non-blocking stream: without the fence the "row" would be the buffer's pre-kernel
    /// contents, i.e. the very confusion this witness exists to end. Observation only, so an
    /// unreadable row is reported as such instead of failing the pass.
    fn handoff_row_witness(
        &self,
        buf: &DeviceBuf,
        width: u32,
        stream: &Stream,
        prefix: &str,
        what: &str,
    ) -> String {
        let unreadable = |why: String| {
            format!(
                "{prefix}digest=unreadable({why}) {prefix}non_finite=unreadable \
                 {prefix}first=unreadable"
            )
        };
        if let Err(e) = sync_kernel_writes(stream, what) {
            return unreadable(e.to_string());
        }
        let need = width as usize * 4;
        if buf.bytes() < need {
            return unreadable(format!("need {need} B, have {} B", buf.bytes()));
        }
        let mut raw = vec![0u8; need];
        if let Err(e) = buf.read(0, &mut raw) {
            return unreadable(e.to_string());
        }
        let (count, first) = non_finite_f32_bytes(&raw);
        format!(
            "{prefix}digest={:016x} {prefix}non_finite={count} {prefix}first={}",
            fnv1a64_bytes(&raw),
            first_index_field(first)
        )
    }

    /// The window-fence wait a layer's stage actually took, as the `waits=Some(k)` field the
    /// next lease reads: `fence_wait=Some(3)` is "ordered behind layer 3's compute",
    /// `fence_wait=None` is "no wait", `fence_wait=unused` is "this layer never staged".
    /// `fence_stages` / `fence_ordered` are the pass's counts *so far* (the line is emitted
    /// inside the layer, so the schedule after it has not been staged yet).
    fn window_wait_witness(&self, layer: u16) -> String {
        let waits = self.window_fence.readers().waits();
        let staged = waits.len();
        let ordered = waits.iter().filter(|(_, _, r)| r.is_some()).count();
        let field = match waits.iter().find(|(l, _, _)| *l == layer) {
            Some((_, window, Some(reader))) => format!("window={window} waits=Some({reader})"),
            Some((_, window, None)) => format!("window={window} waits=None"),
            None => "window=none waits=unused".to_string(),
        };
        format!(
            "{field} expected_reader={} stages={staged} ordered={ordered}",
            self.expected_window_reader(layer)
        )
    }

    /// The layer this pass *should* have ordered `layer`'s stage behind, derived from the
    /// transfer plan and the window mapping alone. It is the independent expectation the
    /// fence's own `waits=Some(k)` is compared against: a fence that waited for nobody prints
    /// `waits=None expected_reader=Some(3)`, which is the whole defect in two fields.
    fn expected_window_reader(&self, layer: u16) -> String {
        let layers = &self.transfer.layers;
        let Some(index) = layers.iter().position(|l| l.layer == layer) else {
            return "None".to_string();
        };
        if layers[index].window_bytes == 0 {
            return "None".to_string();
        }
        let windows = self.cfg.windows.max(1);
        let window_of = |i: usize| if windows <= 1 { 0 } else { i % windows };
        let window = window_of(index);
        let reader = (0..index)
            .rev()
            .find(|j| layers[*j].window_bytes > 0 && window_of(*j) == window)
            .map(|j| layers[j].layer);
        match reader {
            Some(reader) => format!("Some({reader})"),
            None => "None".to_string(),
        }
    }

    /// The streamed-window integrity field of the witness layer: did the arena slot the
    /// copy filled still hold the bytes the copy was handed?
    ///
    /// This is the field the resident-gate witness could not produce: `host_non_finite=0`
    /// on the resident router row says the *checkpoint* row is clean and says nothing about
    /// the **streamed** window the expert kernels read. A `stage=MISMATCH` here is a staging
    /// defect (the arena did not hold the plan's bytes); `stage=match` excludes it.
    fn stage_integrity_witness(&self, layer: u16, stream: &Stream) -> String {
        let Some(stage) = self.stage_witness.as_ref() else {
            return "stage=no-witness".to_string();
        };
        if stage.layer != layer {
            return format!("stage=other-layer(witness={})", stage.layer);
        }
        let Some(slot) = self
            .streamed
            .slots()
            .iter()
            .find(|s| s.name == stage.name)
            .cloned()
        else {
            return "stage=slot-absent".to_string();
        };
        // The copy that filled the window was waited for by the compute stream before this
        // layer's first kernel, so a fenced readback reads exactly what the kernels read.
        if let Err(e) = sync_kernel_writes(stream, "the streamed-window integrity witness") {
            return format!("stage=unreadable({e})");
        }
        let view = self.streamed.view(&slot);
        let len = stage.len.min(view.bytes());
        let mut raw = vec![0u8; len];
        if let Err(e) = view.read(0, &mut raw) {
            return format!("stage=unreadable({e})");
        }
        // The FP8 e4m3 layout this witness also reports: an all-ones exponent with a
        // non-zero mantissa is NaN, so a mis-read weight row is *visible* as non-finite.
        let fp8_nan = raw.iter().filter(|b| (**b & 0x7F) == 0x7F).count();
        format!(
            "{} fp8_nan={fp8_nan}",
            stage.compare_line(fnv1a64_bytes(&raw))
        )
    }

    /// The f32 norm weight the device entry requires, widened once from its BF16 arena
    /// slot and cached by slot name.
    ///
    /// Every checkpoint norm weight is BF16 (`TensorRole::Bf16Norm`) while
    /// `rms_norm_device` requires exactly `width` f32 values, so the arena view alone is
    /// half the size the entry checks for. The widening takes the **same established
    /// route** as the indexer weights and the router gate ([`Self::resident_bf16_f32`]):
    /// the BF16 bytes are read back from the arena and widened with the crate's host
    /// scalar twin (`dequant::bf16_to_f32`), then re-uploaded as f32. No new kernel and
    /// no signature change; the device entry still receives only a `DeviceBuf`.
    ///
    /// The widened buffer is an **extra device allocation outside the residency arena**;
    /// it is counted in [`Self::widen_bytes`] and printed by [`Self::named_line`]. The
    /// cache is keyed by the arena slot's own name and is kept for the process (the
    /// arena's bytes never change), so each of the 4/layer + 1 final norm weights is
    /// widened once rather than per call.
    fn norm_weight_f32(&mut self, layer: u16, suffix: &str, width: u32) -> Result<DeviceBuf> {
        let slot = self.resident_slot(layer, suffix)?;
        self.cached_norm_weight_f32(slot, width)
    }

    /// [`Self::norm_weight_f32`] over an already-resolved slot (the head's `GLOBAL_LAYER`
    /// `model.norm.weight`).
    fn cached_norm_weight_f32(&mut self, slot: TensorSlot, width: u32) -> Result<DeviceBuf> {
        self.resident.check_slot(&slot)?;
        if let Some(buf) = self.norm_widen.get(&slot.name) {
            check_norm_weight(buf.bytes(), width)?;
            return Ok(DeviceBuf::from_dev_ptr(buf.ptr().cast_mut(), buf.bytes()));
        }
        let view = self.resident.view(&slot);
        let f32_bytes = width as usize * 4;
        let bf16_bytes = width as usize * 2;
        if view.bytes() == f32_bytes {
            // Already f32 (a checkpoint that stores the norm at full precision): the
            // arena view is the entry's weight directly, nothing to widen or cache.
            check_norm_weight(view.bytes(), width)?;
            return Ok(view);
        }
        if view.bytes() != bf16_bytes {
            return Err(Error::new(format!(
                "forward-device: norm weight {} is {} B, neither the {width}-wide BF16 source \
                 ({bf16_bytes} B) nor the f32 weight ({f32_bytes} B); refusing rather than \
                 guessing the dtype",
                slot.name,
                view.bytes()
            )));
        }
        let mut raw = vec![0u8; bf16_bytes];
        view.read(0, &mut raw).map_err(|e| {
            Error::new(format!(
                "forward-device: norm weight {} readback failed: {e}",
                slot.name
            ))
        })?;
        let out: Vec<f32> = par_widen_bf16(&raw, stage_threads(raw.len()));
        let widened = upload_f32(&out)?;
        check_norm_weight(widened.bytes(), width)?;
        self.widen_bytes = self.widen_bytes.saturating_add(widened.bytes() as u64);
        let key = slot.name.clone();
        self.norm_widen.insert(key.clone(), widened);
        let buf = self
            .norm_widen
            .get(&key)
            .expect("the widened norm weight was just inserted");
        Ok(DeviceBuf::from_dev_ptr(buf.ptr().cast_mut(), buf.bytes()))
    }

    /// The bytes of the widened f32 norm weights held outside the arena (observation of
    /// the extra allocation, not part of the arena ledger).
    pub fn widen_bytes(&self) -> u64 {
        self.widen_bytes
    }

    /// The number of distinct norm weights widened on the host.
    pub fn widen_tensors(&self) -> usize {
        self.norm_widen.len()
    }

    /// The peak streamed-arena window held at any instant (`peak_held_bytes`), the
    /// `arena_peak` figure. The *allocation* that holds it is `streamed_arena().bytes()`.
    pub fn peak_arena_bytes(&self) -> u64 {
        self.peak_held_bytes
    }

    /// The device bytes of the installed paged KV arena: the block pool, the block table
    /// and the 16-byte decode parameter slot. Derived from the geometry the arena was built
    /// from, so it needs no change to the kernels' `KvDevice` surface.
    pub fn kv_device_bytes(&self) -> u64 {
        self.kv
            .as_ref()
            .map(|a| {
                let g = a.dev.geometry();
                g.blocks as u64 * g.block_bytes + g.table_bytes() + a.params.bytes() as u64
            })
            .unwrap_or(0)
    }

    /// The device bytes of the running hidden state (the embedding -> norm -> head row),
    /// `0` before the embedding step ran.
    pub fn hidden_bytes(&self) -> u64 {
        self.hidden.as_ref().map(|b| b.bytes() as u64).unwrap_or(0)
    }

    /// The device bytes of the logits row produced by the head, `0` when no head ran.
    pub fn logits_bytes(&self) -> u64 {
        self.logits.as_ref().map(|b| b.bytes() as u64).unwrap_or(0)
    }

    /// The device bytes of the live indexer top-k carry.
    pub fn index_carry_bytes(&self) -> u64 {
        self.index_carry
            .as_ref()
            .map(|(_, b)| b.bytes() as u64)
            .unwrap_or(0)
    }

    /// Every named device allocation alive at the end of the pass, for the G-P5A1-9
    /// reconciliation. The list is the *physical* side of the identity:
    /// `resident_arena` is the aligned arena, not the ledger's accounting sum, because
    /// slot alignment pads it and `cudaMemGetInfo` sees the padded bytes. The pinned
    /// staging ring is host memory and is listed as an explicit zero so "considered and
    /// excluded" is visible rather than assumed.
    ///
    /// The transient per-step scratch buffers (the GEMM staging, the rope scratch, the
    /// readback rows) are allocated and freed inside the pass, so they are not live at the
    /// closing reading and are not items; the persistent workspace rows are the
    /// `hidden_row`, `logits_row` and `index_carry` items above.
    pub fn device_mem_items(&self) -> Vec<DeviceMemItem> {
        vec![
            DeviceMemItem::alloc("resident_arena", self.resident.bytes() as u64),
            DeviceMemItem::alloc("layer_arena", self.streamed.bytes() as u64),
            DeviceMemItem::alloc("kv_device", self.kv_device_bytes()),
            DeviceMemItem::alloc("norm_widen", self.widen_bytes),
            DeviceMemItem::alloc("rope_tables", self.rope.bytes()),
            DeviceMemItem::alloc("hidden_row", self.hidden_bytes()),
            DeviceMemItem::alloc("logits_row", self.logits_bytes()),
            DeviceMemItem::alloc("index_carry", self.index_carry_bytes()),
            DeviceMemItem::alloc("pinned_uva_ring", 0),
            // The hoisted activation-quantiser scratch, plus the
            // scalar arm's hoisted f32 activation. Named so the bytes they keep alive past the
            // first pass cannot surface as an anonymous `residual_bytes`; both are `0` on
            // every lane that takes no w8a8 projection.
            DeviceMemItem::alloc("w8a8_scratch", self.w8a8_scratch_bytes()),
        ]
    }

    /// The full-layer position of `layer` in the indexer's cache, or `None` when the layer
    /// is shared. The list is the one `install_kv_arena` pinned (the checkpoint's
    /// `indexer_types`), so the indexer steps are launched only for layers that own one.
    fn full_layer_index(&self, layer: u16) -> Result<Option<u32>> {
        let arena = self.kv.as_ref().ok_or_else(|| kv_arena_missing(layer))?;
        Ok(arena
            .full_layers
            .iter()
            .position(|l| *l == layer)
            .map(|i| i as u32))
    }

    /// Run one layer through the eager trunk body with an explicit indexer-K cache pin
    /// (the layer-78 MTP entry).
    ///
    /// The MTP head's layer owns a DSA indexer the checkpoint's `indexer_types` omits, so
    /// neither the trunk predicate (`trunk_index_carry_role` -> `Reuse { from: 77 }`) nor
    /// [`Self::full_layer_index`] (`None`) can address it. This entrance is the **MTP
    /// path's** predicate: it is public so the layer-78 device entry table
    /// ([`crate::mtp78_device::Mtp78EntryTable`]) can install a real
    /// `attention`/`indexer`/`moe` driver, and it forces `Publish` at the pin's slot for
    /// exactly the one call it makes.
    ///
    /// Four constructive refusals run **before** the body:
    /// * a pin whose layer is in the installed `full_layers` is an ownership conflict;
    /// * a pin whose slot is not `full_layers.len()` is not the head's derived address (the
    ///   address is appended after the trunk positions, never chosen);
    /// * an installed arena whose indexer geometry has no room for the slot cannot write the
    ///   row: the lease must install the arena with the head's dedicated slot reserved;
    /// * a pin nested inside another pin is a named refusal (the pin is not reentrant).
    pub fn compute_layer_with_indexer_cache(
        &mut self,
        pin: IndexerCachePin,
        stream: &Stream,
    ) -> Result<()> {
        let arena = self.kv.as_ref().ok_or_else(|| kv_arena_missing(pin.layer))?;
        if arena.full_layers.contains(&pin.layer) {
            return Err(Error::new(format!(
                "forward-device: layer {} is in the installed full-layer set, so it already \
                 owns a trunk cache position; the MTP head's pin is only for a layer the \
                 checkpoint's indexer_types omits (an ownership conflict)",
                pin.layer
            )));
        }
        if pin.slot as usize != arena.full_layers.len() {
            return Err(Error::new(format!(
                "forward-device: the indexer-K cache slot {} is not the first free position \
                 ({}) after the trunk's full-layer positions; the head's address is derived, \
                 never chosen",
                pin.slot,
                arena.full_layers.len()
            )));
        }
        let slots = arena.dev.geometry().full_layers;
        check_indexer_cache_slot_addressable(slots, pin.slot, pin.layer)?;
        if let Some(live) = self.indexer_cache_pin {
            return Err(Error::new(format!(
                "forward-device: the indexer-cache pin for layer {} is still installed while \
                 layer {} asks for one; the pin is installed for exactly one layer body",
                live.layer, pin.layer
            )));
        }
        self.indexer_cache_pin = Some(pin);
        let result = self.compute_layer(pin.layer, stream);
        self.indexer_cache_pin = None;
        result
    }

    /// Build the `[key_len, 128]` f32 indexer K staging the score entry reads.
    ///
    /// The current position's row is the just-roped f32 scratch; the earlier rows are read
    /// back from the paged indexer K cache and widened on the host with the indexer's own
    /// scalar decoders (`indexer_k::decode_row{,_bf16}`). This is the no-new-kernel route
    /// around `STEP_GAPS`' "device bf16 KV consumer": the score kernel is fed a f32 staging
    /// buffer rather than the cached fp8/bf16 region.
    fn indexer_k_score_rows(
        &self,
        stream: &Stream,
        full_index: u32,
        key_len: u32,
        pos: u32,
        current: &DeviceBuf,
    ) -> Result<DeviceBuf> {
        if self.r2_history_budget != 0 {
            return self.r2_indexer_k_score_rows(stream, full_index, key_len, pos, current);
        }
        let dim = INDEXER_HEAD_DIM as usize;
        let arena = self.kv.as_ref().ok_or_else(|| {
            Error::new(
                "forward-device: the indexer score rows need the installed paged KV arena",
            )
        })?;
        if key_len != pos + 1 {
            return Err(Error::new(format!(
                "forward-device: the indexer score rows cover positions 0..{key_len} but the \
                 decode position is {pos}; the visible key axis is pos + 1"
            )));
        }
        let row_bytes = arena.dtype.indexer_row_bytes() as usize;
        let mut out = vec![0.0f32; key_len as usize * dim];
        // `current` was produced by the trunk's kernels on `stream`, and each cached row by
        // the `read_indexer_k` kernel on `stream`; the host copies below run on the
        // per-thread default stream, so fence each read back to the kernel that wrote it.
        let fence = Event::new_disable_timing().map_err(host_error)?;
        for p in 0..key_len {
            let lo = p as usize * dim;
            if p == pos {
                let mut raw = vec![0u8; dim * 4];
                fence_kernel_writes(stream, &fence, "indexer K current row")?;
                current.read(0, &mut raw).map_err(|e| {
                    Error::new(format!(
                        "forward-device: indexer K row readback failed: {e}"
                    ))
                })?;
                for (i, c) in raw.chunks_exact(4).enumerate() {
                    out[lo + i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            } else {
                let mut row = self.r3_temp(stream, "indexer-cache-row", row_bytes)?;
                // The indexer-K read goes through the ownership gate: a request
                // another rank owns is the named refusal, never a device read.
                self.owned_device_kv()?
                    .read_indexer_k(stream, self.attention_request(), full_index, p, &mut row)
                    .map_err(|e| Error::new(e.to_string()))?;
                let mut cached = vec![0u8; row_bytes];
                fence_kernel_writes(stream, &fence, "cached indexer K row")?;
                row.read(0, &mut cached).map_err(|e| {
                    Error::new(format!(
                        "forward-device: cached indexer K row readback failed: {e}"
                    ))
                })?;
                match arena.dtype {
                    KvDtype::Bf16 => {
                        indexer_k::decode_row_bf16(&cached, &mut out[lo..lo + dim]).map_err(kernel)?
                    }
                    KvDtype::Fp8E4M3 => {
                        indexer_k::decode_row(&cached, &mut out[lo..lo + dim]).map_err(kernel)?
                    }
                }
            }
        }
        upload_f32(&out)
    }

    fn r2_indexer_k_score_rows(&self, stream: &Stream, full_index: u32, key_len: u32, pos: u32, current: &DeviceBuf) -> Result<DeviceBuf> {
        if self.r4_history.enabled {
            return self.r4_device_indexer_rows(stream, full_index, key_len, pos, current);
        }
        let arena = self.kv.as_ref().ok_or_else(|| Error::new("indexer history requires an installed KV arena"))?;
        if arena.dtype != KvDtype::Bf16 { return Err(Error::new("indexer history requires BF16 KV")); }
        let slot = crate::r2_history::Slot::Indexer(full_index);
        let (mut views, missing) = self.r2_history_begin(slot, pos, key_len)?;
        let mut out = views.remove(0);
        let dim = INDEXER_HEAD_DIM as usize;
        for p in missing.iter().copied().chain(std::iter::once(pos)) {
            let mut decoded = vec![0.0f32; dim];
            if p == pos {
                let mut raw = vec![0u8; dim * 4];
                self.r2_history.borrow().as_ref().expect("installed history pool").fence(stream, slot)?;
                current.read(0, &mut raw).map_err(host_error)?;
                for (i, c) in raw.chunks_exact(4).enumerate() {
                    decoded[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            } else {
                let row_bytes = arena.dtype.indexer_row_bytes() as usize;
                let mut row = self.r3_temp(stream, "indexer-cache-row", row_bytes)?;
                self.owned_device_kv()?.read_indexer_k(stream, self.attention_request(), full_index, p, &mut row)
                    .map_err(|e| Error::new(e.to_string()))?;
                self.r2_history.borrow().as_ref().expect("installed history pool").fence(stream, slot)?;
                let mut raw = vec![0u8; row_bytes];
                row.read(0, &mut raw).map_err(host_error)?;
                indexer_k::decode_row_bf16(&raw, &mut decoded).map_err(kernel)?;
            }
            let bytes: Vec<u8> = decoded.iter().flat_map(|v| v.to_le_bytes()).collect();
            out.write(p as usize * dim * 4, &bytes).map_err(host_error)?;
        }
        self.r2_history_commit(stream, slot, &missing)?;
        Ok(out)
    }

    /// Widen every **cached** MLA row (`k_pass` + `k_rot`) of the given earlier
    /// positions to f32, in one batched host round trip per bounded chunk.
    ///
    /// `expand_kv` reads the cached latents of positions `0..t`; the arena stores
    /// them BF16 (or FP8 + block scale) while the `kv_b_proj` grouped GEMM and
    /// `concat_k_nope_rot_device` consume f32. The device has no widening entry
    /// (`STEP_GAPS`), so each cached row is read back and widened with the crate's
    /// own scalar dequantizer before being re-uploaded as the f32 source.
    ///
    /// The host half is the one the project rule is about
    /// (`ep8_moe::MULTI_CARD_HOST_RULE`): every earlier position's readback and
    /// widen is one batch, the widen runs over
    /// [`parallel_widen_cached_mla_rows`]' bounded chunks, and a chunk's
    /// `read_mla` launches share a single fence instead of one fence per position.
    /// The values are the per-position path's exactly: the same scalar widen on
    /// the same raw bytes, so the produced f32 rows are identical element by
    /// element.
    fn cached_mla_rows_f32<'s>(
        &self,
        stream: &'s Stream,
        layer: u16,
        positions: &[u32],
    ) -> Result<Vec<(crate::r3_workspace::Buffer<'s>, crate::r3_workspace::Buffer<'s>)>> {
        if self.r4_history.enabled {
            return self.r4_device_mla_rows(stream, layer, positions);
        }
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        let arena = self.kv.as_ref().ok_or_else(|| kv_arena_missing(layer))?;
        let geom = *arena.dev.geometry();
        let layout = match arena.dtype {
            KvDtype::Bf16 => CachedMlaLayout::Bf16,
            KvDtype::Fp8E4M3 => CachedMlaLayout::Fp8E4M3,
        };
        let kv_lora = match arena.dtype {
            KvDtype::Bf16 => geom.pass_bytes / 2,
            KvDtype::Fp8E4M3 => geom.pass_bytes,
        };
        let qk_rope = geom.rot_bytes / 2;
        let per_chunk = positions.len().min(CACHED_MLA_STAGE_CHUNK);
        let threads = stage_threads(geom.pass_bytes as usize * per_chunk);
        let mut out = Vec::with_capacity(positions.len());
        for chunk in positions.chunks(CACHED_MLA_STAGE_CHUNK) {
            // (a) Launch the whole chunk's cached-row reads on the compute stream.
            // The cached-MLA read goes through the ownership gate, so a foreign
            // request is refused by name before the launch.
            let mut raw_dev = Vec::with_capacity(chunk.len());
            for &p in chunk {
                let mut pass =
                    self.r3_temp(stream, &format!("history-pass-{p}"), geom.pass_bytes.max(4) as usize)?;
                let mut scale =
                    self.r3_temp(stream, &format!("history-scale-{p}"), geom.scale_bytes.max(4) as usize)?;
                let mut rot = self.r3_temp(stream, &format!("history-rot-{p}"), geom.rot_bytes.max(4) as usize)?;
                self.owned_device_kv()?
                    .read_mla(stream, self.attention_request(), layer as u32, p, &mut pass, &mut scale, &mut rot)
                    .map_err(|e| Error::new(e.to_string()))?;
                raw_dev.push((pass, scale, rot));
            }
            // One fence for the whole chunk: every launch above is on `stream` and
            // the host readbacks below run on the per-thread default stream.
            let fence = Event::new_disable_timing().map_err(host_error)?;
            fence_kernel_writes(stream, &fence, "cached MLA latent")?;
            // (b) Host readback of the chunk (DMA, on the calling thread).
            let mut raw_host: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::with_capacity(chunk.len());
            for (pass, scale, rot) in &raw_dev {
                let mut pbytes = vec![0u8; geom.pass_bytes as usize];
                pass.read(0, &mut pbytes).map_err(|e| {
                    Error::new(format!(
                        "forward-device: cached MLA latent readback failed: {e}"
                    ))
                })?;
                let mut sbytes = vec![0u8; geom.scale_bytes as usize];
                if layout == CachedMlaLayout::Fp8E4M3 {
                    scale.read(0, &mut sbytes).map_err(|e| {
                        Error::new(format!(
                            "forward-device: cached MLA scale readback failed: {e}"
                        ))
                    })?;
                }
                let mut rbytes = vec![0u8; geom.rot_bytes as usize];
                rot.read(0, &mut rbytes).map_err(|e| {
                    Error::new(format!(
                        "forward-device: cached MLA rope readback failed: {e}"
                    ))
                })?;
                raw_host.push((pbytes, sbytes, rbytes));
            }
            // (c) The host widen, over the chunk's positions, in parallel.
            let rows: Vec<CachedMlaRaw<'_>> = raw_host
                .iter()
                .map(|(pass, scale, rot)| CachedMlaRaw {
                    layout,
                    pass,
                    scale,
                    rot,
                    kv_lora,
                    qk_rope,
                })
                .collect();
            let widened = parallel_widen_cached_mla_rows(&rows, threads)?;
            // (d) Upload the widened f32 rows in request order.
            for (&pos, (latent, roped)) in chunk.iter().zip(widened) {
                out.push((self.r3_upload(stream, &format!("history-latent-{pos}"), &latent)?,
                    self.r3_upload(stream, &format!("history-roped-{pos}"), &roped)?));
            }
        }
        Ok(out)
    }

    /// A non-owning device view of one **streamed** slot of the layer currently in the
    /// arena window (`transfer_layer` registered the window-shifted slots just before the
    /// layer body runs, so the name match and the shifted offsets are the arena's own).
    fn streamed_view(&self, layer: u16, suffix: &str) -> Result<DeviceBuf> {
        let slot = self
            .streamed
            .slots()
            .iter()
            .find(|s| s.name.ends_with(suffix))
            .cloned()
            .ok_or_else(|| {
                Error::new(format!(
                    "forward-device: layer {layer} has no streamed slot ending in {suffix}; the \
                     layer arena does not hold it"
                ))
            })?;
        self.streamed.check_slot(&slot)?;
        Ok(self.streamed.view(&slot))
    }

    /// One FP8 projection through the existing grouped GEMM (`Plain`, one expert group of
    /// `rows` rows), with the weight and its block scale as **streamed** arena views (the
    /// routed experts, which the residency plan streams per layer).
    #[allow(clippy::too_many_arguments)]
    fn fp8_linear_streamed_device(
        &self,
        stream: &Stream,
        layer: u16,
        suffix: &str,
        x: &DeviceBuf,
        rows: u32,
        out_dim: u32,
        in_dim: u32,
        out: &mut DeviceBuf,
    ) -> Result<()> {
        let weight = self.streamed_view(layer, suffix)?;
        let scale = self.streamed_view(layer, &format!("{suffix}{}", crate::weights::SCALE_SUFFIX))?;
        if weight.bytes() < out_dim as usize * in_dim as usize {
            return Err(Error::new(format!(
                "forward-device: layer {layer} streamed {suffix} is {} B, the [{out_dim}, \
                 {in_dim}] FP8 weight needs {} B",
                weight.bytes(),
                out_dim as usize * in_dim as usize
            )));
        }
        // The streamed leg (routed experts) takes the same switch-selected GEMM: the switch
        // names a dtype for the activation, not a weight arena, and leaving this wrapper
        // untouched would make `GLM53F_W8A8=1` a partial quantisation that no `w8a8_cover=`
        // row could describe honestly. Off (the default) hands the caller's own `x` to the
        // old scalar GEMM, exactly as before the w8a8 arms.
        self.fp8_linear_gemm(stream, &weight, &scale, x, rows, in_dim, out_dim, out)
    }

    /// The resident/streamed dispatch for one FP8 projection (`streamed` selects the layer
    /// arena window rather than the resident set; `Plain` grouped GEMM either way).
    #[allow(clippy::too_many_arguments)]
    fn fp8_linear_any_device(
        &self,
        stream: &Stream,
        layer: u16,
        suffix: &str,
        streamed: bool,
        x: &DeviceBuf,
        rows: u32,
        out_dim: u32,
        in_dim: u32,
        out: &mut DeviceBuf,
    ) -> Result<()> {
        if streamed {
            self.fp8_linear_streamed_device(stream, layer, suffix, x, rows, out_dim, in_dim, out)
        } else {
            self.fp8_linear_device(stream, layer, suffix, x, rows, out_dim, in_dim, out)
        }
    }

    /// `down(silu(gate(x)) * up(x))` for one FP8 projection prefix (dense MLP, shared
    /// expert or one routed expert -- the three share the shape and differ only in the
    /// intermediate width, which comes from the gate weight's own declared rows). The
    /// activation is the device `moe::swiglu_mul`, exactly the host twin's composition.
    #[allow(clippy::too_many_arguments)]
    fn swiglu_prefix_device<'s>(
        &self,
        stream: &'s Stream,
        layer: u16,
        prefix: &str,
        streamed: bool,
        x: &DeviceBuf,
        rows: u32,
        hidden: u32,
    ) -> Result<crate::r3_workspace::Buffer<'s>> {
        let gate_name = format!("{prefix}.gate_proj.weight");
        let gate_shape = self.shapes.get(&gate_name).ok_or_else(|| {
            Error::new(format!(
                "forward-device: the shape index has no {gate_name}; the MLP step cannot size \
                 its intermediate buffer"
            ))
        })?;
        if gate_shape.in_dim != hidden {
            return Err(Error::new(format!(
                "forward-device: {gate_name} in_dim {} does not match the hidden width {hidden}",
                gate_shape.in_dim
            )));
        }
        let mi = gate_shape.out_dim;
        if let Some(dense) = self.r5_native_dense.as_ref().filter(|dense| !streamed && dense.has_bf16_mlp()) {
            let mut output = self.r3_temp(stream, "mlp-y", (rows * hidden) as usize * 4)?;
            dense.project_bf16_mlp(stream, layer, rows, x, &mut output, false)?;
            return Ok(output);
        }
        let mut gate = self.r3_temp(stream, "mlp-gate", (rows * mi) as usize * 4)?;
        let mut up = self.r3_temp(stream, "mlp-up", (rows * mi) as usize * 4)?;
        if let Some(dense) = self.r5_native_dense.as_ref().filter(|_| !streamed) {
            dense.project(stream, layer, crate::r5_native_dense::Role::GateUp,
                rows, x, (&mut gate, Some(&mut up)))?;
        } else {
            self.fp8_linear_any_device(
                stream, layer, &gate_name, streamed, x, rows, mi, hidden, &mut gate,
            )?;
            self.fp8_linear_any_device(
                stream, layer, &format!("{prefix}.up_proj.weight"), streamed,
                x, rows, mi, hidden, &mut up,
            )?;
        }
        let mut act = self.r3_temp(stream, "mlp-act", (rows * mi) as usize * 4)?;
        moe::swiglu_mul(stream, &gate, &up, &mut act, (rows * mi) as usize).map_err(kernel)?;
        let mut y = self.r3_temp(stream, "mlp-y", (rows * hidden) as usize * 4)?;
        self.fp8_linear_any_device(
            stream,
            layer,
            &format!("{prefix}.down_proj.weight"),
            streamed,
            &act,
            rows,
            hidden,
            mi,
            &mut y,
        )?;
        #[cfg(all(test, target_os = "linux"))]
        if layer == 0 && rows == 1 && !streamed && prefix == "model.layers.0.mlp"
            && std::env::var("GLM53F_R4_DENSE_LAYER_QUALIFY").as_deref() == Ok("1")
        {
            let position = self.kv.as_ref().ok_or_else(|| Error::new("dense observation requires the original KV position"))?.position;
            for (name, buffer) in [("dense-normalized", x), ("dense-gate", &*gate), ("dense-up", &*up), ("dense-activation", &*act), ("dense-output", &*y)] {
                r4_prefill_qkv::r4_prefill_kv::attention::qualification::reference_dump(stream, &format!("position-{position}-{name}"), buffer, "f32")?;
            }
        }
        Ok(y)
    }

    /// The MLP half of one trunk layer (host `forward.rs::forward_layer_batch_host`'s
    /// `dense` branch / `moe_mlp`).
    ///
    /// A dense layer (`0..=2`) is the resident `mlp.{gate,up,down}_proj` SwiGLU. A sparse
    /// layer runs `moe::router_device`, reads the eight selected expert ids and their
    /// weights back (a host round trip, legal in the eager path: there is no capture
    /// window), evaluates each selected expert from its **streamed** sub-slots with
    /// `grouped_gemm` `Plain`, accumulates them in the router order, narrows once and adds
    /// the resident shared expert.
    fn mlp_device<'s>(
        &mut self,
        stream: &'s Stream,
        layer: u16,
        h3: &DeviceBuf,
        src: Option<&dyn HostBytes>,
        input_bf16: bool,
    ) -> Result<crate::r3_workspace::Buffer<'s>> {
        let hidden = TrunkDims::resolve(&self.shapes)?.hidden;
        let dense = self.plan_layer(layer)?.streamed.is_empty();
        if dense {
            if input_bf16 {
                let mut output = self.r3_temp(stream, "mlp-y", hidden as usize * 4)?;
                self.r5_native_dense.as_ref().expect("admitted BF16 MLP")
                    .project_bf16_mlp(stream, layer, 1, h3, &mut output, true)?;
                return Ok(output);
            }
            return self.swiglu_prefix_device(
                stream,
                layer,
                &format!("model.layers.{layer}.mlp"),
                false,
                h3,
                1,
                hidden,
            );
        }
        let gate_name = format!("model.layers.{layer}.mlp.gate.weight");
        let gate_shape = self.shapes.get(&gate_name).ok_or_else(|| {
            Error::new(format!(
                "forward-device: the shape index has no {gate_name}; the router cannot size its \
                 expert axis"
            ))
        })?;
        if gate_shape.in_dim != hidden {
            return Err(Error::new(format!(
                "forward-device: {gate_name} in_dim {} does not match the hidden width {hidden}",
                gate_shape.in_dim
            )));
        }
        let num_experts = gate_shape.out_dim;
        let top_k = self.cfg.top_k;
        let mut weights = self.r3_temp(stream, "router-weights", top_k as usize * 4)?;
        let mut indices = self.r3_temp(stream, "router-indices", top_k as usize * 4)?;
        if let Some(router) = self.r5_native_router.as_ref() {
            self.r5_route(router, stream, layer, h3, &mut weights, &mut indices, 1, input_bf16)?;
        } else {
            let gate = self.resident_bf16_f32(layer, "mlp.gate.weight", (num_experts * hidden) as usize)?;
            let bias = self.resident_view(layer, "mlp.gate.e_score_correction_bias")?;
            self.r4_router_device(
                stream, h3, &gate, &bias, &mut weights, &mut indices, 1,
                hidden, num_experts, top_k, self.cfg.norm_topk_prob, self.cfg.routed_scaling,
            )?;
        }

        if self.r5_native_moe.is_some() {
            if (hidden, num_experts, top_k) != (6144, 256, 8) {
                return Err(Error::new("native MoE requires the qualified router geometry"));
            }
            let mut routed = self.r3_temp(stream, "r5-native-routed", hidden as usize * 4)?;
            let mut shared = None;
            if let Some(dense) = self.r5_native_dense.as_ref().filter(|dense| dense.overlaps_shared()) {
                let mut output = self.r3_temp(stream, "mlp-y", hidden as usize * 4)?;
                dense.launch_shared(stream, layer, 1, h3, &mut output, input_bf16)?;
                shared = Some(output);
            }
            let collective = self.r5_native_moe.as_mut().expect("installed native MoE").run(
                stream, layer, Some(crate::r5_native_moe::Active {
                    input: h3, input_bf16, ids: &indices, weights: &weights,
                    output: crate::r5_native_moe::Output::F32(&mut routed),
                }));
            if let Some(shared) = shared {
                let joined = self.r5_native_dense.as_ref().expect("installed shared stream").join_shared(stream);
                collective?;
                joined?;
                self.r5_merge_experts(stream, &mut routed, &shared, hidden as usize)?;
                return Ok(routed);
            }
            collective?;
            return self.finish_sparse_mlp_device(stream, layer, h3, routed, hidden, input_bf16);
        }

        if self.dp8_moe.as_ref().is_some_and(|peer|peer.uses_device_route()) {
            if (hidden,num_experts,top_k)!=(6144,256,8) {
                return Err(Error::new("fixed device route requires the qualified GLM53F router geometry"));
            }
            let owner=self.dp8_moe.as_ref().expect("installed fixed peer").owner();
            let ordinal=self.ep8_layer_of(layer)?;
            if self.r4_route_producer.is_none() {
                self.r4_route_producer=Some(crate::r4_route_producer::Producer::new(owner)?);
            }
            let record=self.r4_route_producer.as_mut().expect("installed physical record producer")
                .stage(stream,h3,&indices,&weights,self.forward_id,ordinal,u32::from(layer))?;
            let round_started=self.r4_route_producer.as_ref().and_then(crate::r4_route_producer::Producer::start_host_observation);
            let routed=self.dp8_moe.as_mut().expect("installed fixed peer")
                .compute_device_record(self.forward_id,ordinal,u32::from(layer),record)?;
            if let Some(producer)=self.r4_route_producer.as_mut(){producer.observe_round(round_started);}
            // Readbacks here are optional body observations after computation.
            // They are never route inputs, counts, weights or CPU plan operands.
            if self.body_obs {
                let mut ib=[0u8;32];let mut wb=[0u8;32];
                indices.read(0,&mut ib).map_err(host_error)?;
                weights.read(0,&mut wb).map_err(host_error)?;
                let picked=ib.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().expect("complete id"))).collect();
                let wts=wb.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().expect("complete weight"))).collect();
                self.body_obs_routing=Some((picked,wts));
            }
            let tail_started=self.r4_route_producer.as_ref().and_then(crate::r4_route_producer::Producer::start_host_observation);
            let result=self.finish_sparse_mlp_device(stream,layer,h3,crate::r3_workspace::Buffer::owned(routed),hidden,false);
            if let Some(producer)=self.r4_route_producer.as_mut(){producer.observe_sparse_tail(tail_started);}
            return result;
        }

        // The selected experts' identities have to reach the host: `grouped_gemm` takes one
        // expert group per call, so the streamed sub-slot is selected by name. Eager mode is
        // not inside a capture window, so the readback is legal.
        //
        // The router ran on `stream`; `read` copies on the per-thread default stream, which
        // is not ordered with it, so fence first. Without the fence the copy races the
        // kernel and `picked` holds the buffer's pre-kernel bytes (lease 3 read a stale f32
        // pattern as id 3160661906).
        sync_kernel_writes(stream, &format!("layer {layer} router selection"))?;
        // Both outputs are `[rows=1, top_k]`; `rows * top_k == top_k` elements, ids u32.
        let mut ib = vec![0u8; top_k as usize * 4];
        indices
            .read(0, &mut ib)
            .map_err(|e| Error::new(format!("forward-device: router index readback failed: {e}")))?;
        let picked: Vec<u32> = ib
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut wb = vec![0u8; top_k as usize * 4];
        weights.read(0, &mut wb).map_err(|e| {
            Error::new(format!("forward-device: router weight readback failed: {e}"))
        })?;
        let wts: Vec<f32> = wb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Never fabricate an expert: an out-of-range id or a wrong count is a named refusal
        // here, before any `...experts.<id>` name is built.
        let n_experts = u16::try_from(num_experts).map_err(|_| {
            Error::new(format!(
                "forward-device: layer {layer} router expert count {num_experts} does not fit \
                 the u16 selection contract"
            ))
        })?;
        let top_k_u16 = u16::try_from(top_k).map_err(|_| {
            Error::new(format!(
                "forward-device: layer {layer} router top_k {top_k} does not fit the u16 \
                 selection contract"
            ))
        })?;
        if let Err(refusal) = check_router_selection(layer, &picked, &wts, n_experts, top_k_u16) {
            // The refusal is terminal, so the diagnosis can afford a few lookups and two
            // readbacks. The witness answers the one question that separates the remaining
            // causes without another lease: is the *gate row* non-finite, or is the router's
            // *input row* non-finite? It prints the slot and its arena extent, the dtype and
            // element count the plan declared for it, the host-side non-finite count of the
            // arena bytes, and the host-side non-finite count of the router input row. The
            // loader has already scanned every full-precision role for non-finite values when
            // it read the checkpoint (`Model::check_row_finiteness`), so a non-finite
            // checkpoint row is refused there by name -- an arena row that is non-finite here
            // therefore means the bytes in the slot are not the checkpoint's bytes, and an
            // input row that is non-finite means the NaN arrives from the layer input and
            // every router slot inherits it.
            if wts.iter().any(|w| !w.is_finite()) {
                let slot = self.resident_slot(layer, "mlp.gate.weight")?;
                let plan_dtype = self
                    .shapes
                    .dtype(&slot.name)
                    .cloned()
                    .unwrap_or(Dtype::BF16);
                let gate_values = gate_shape
                    .out_dim
                    .saturating_mul(gate_shape.in_dim) as usize;
                let gate_view = self.resident.view(&slot);
                let gate_host = Self::non_finite_witness(&gate_view, &plan_dtype, gate_values);
                let input_host = Self::non_finite_witness(h3, &Dtype::F32, hidden as usize);
                // The window the expert kernels read is a *different* source from the
                // resident gate row, and the resident row's non-finite count says nothing
                // about it. Comparing the arena's first streamed slot against the digest of
                // the bytes the copy was handed separates "the checkpoint row is bad" from
                // "the streamed window did not hold the plan's bytes" (a staging defect).
                let window_stage = self.stage_integrity_witness(layer, stream);
                return Err(Error::new(format!(
                    "{refusal}; witness: slot='{}' arena_off={} arena_len={} plan_dtype={plan_dtype} \
                     plan_values={gate_values} host_non_finite={gate_host} \
                     router_input_non_finite={input_host} (count and first element index) \
                     window_stage={window_stage}. A non-finite checkpoint row is refused at load \
                     time by name, so host_non_finite=0 with a non-finite router weight means the \
                     arena did not hold the checkpoint row (staging/window defect -- read \
                     window_stage: a MISMATCH there is that defect), host_non_finite>0 means the \
                     arena slot itself is corrupt, and router_input_non_finite>0 means the NaN is \
                     in the router's input row (the post-attention norm), which every selection \
                     slot inherits -- that is why slot 0 is named first, and it also means the \
                     NaN entered upstream of this layer's MLP half",
                    slot.name, slot.off, slot.len
                )));
            }
            return Err(refusal);
        }
        // The body-face sub-observation's `routing` component: the exact selection the
        // kernels below consume (ids in selection order and the normalised, scaled weights
        // paired with them). This is the carry the witness compares exactly (ids) and
        // numerically (weights), so a bias-order or normalisation difference inside the
        // router names `routing` instead of only "moe".
        if self.body_obs {
            self.body_obs_routing = Some((picked.clone(), wts.clone()));
        }

        // Stage only the router's selection, reusing the cross-step cache. A
        // resident expert is read from the layer arena without a checkpoint read; a miss
        // goes through the pass's own host and ring entrances. The sharded arm has its
        // own expert source (the owned cells), so it keeps that single path.
        if self.expert_cache.is_some() && self.moe_shard.is_none() && self.dp8_moe.is_none() {
            self.ensure_lazy_experts(layer, &picked, src, stream)?;
        }

        // The routed-expert half. With the eight-card sharded step installed the
        // cells are computed by their owner cards and re-accumulated on the home
        // card through `ep8_moe`; without it the single-card local walk below runs
        // unchanged (the reference path, bit for bit).
        let routed = if self.moe_shard.is_some() || self.dp8_moe.is_some() {
            self.moe_shard_routed_device(stream, layer, h3, &picked, &wts)?
        } else {
            let mut acc = DeviceBuf::alloc(hidden as usize * 8).map_err(host_error)?;
            acc.write(0, &vec![0u8; hidden as usize * 8]).map_err(|e| {
                Error::new(format!("forward-device: the MoE accumulator zero fill failed: {e}"))
            })?;
            for slot in 0..top_k as usize {
                let expert = picked[slot];
                let y = self.swiglu_prefix_device(
                    stream,
                    layer,
                    &format!("model.layers.{layer}.mlp.experts.{expert}"),
                    true,
                    h3,
                    1,
                    hidden,
                )?;
                elementwise::accumulate_scaled_device(
                    stream,
                    &mut acc,
                    &y,
                    wts[slot] as f64,
                    hidden as usize,
                )
                .map_err(kernel)?;
            }
            let mut local = DeviceBuf::alloc(hidden as usize * 4).map_err(host_error)?;
            elementwise::narrow_f64_f32_device(stream, &acc, &mut local, hidden as usize)
                .map_err(kernel)?;
            local
        };
        self.finish_sparse_mlp_device(stream,layer,h3,crate::r3_workspace::Buffer::owned(routed),hidden,false)
    }

    fn finish_sparse_mlp_device<'s>(&mut self,stream:&'s Stream,layer:u16,h3:&DeviceBuf,
        mut routed:crate::r3_workspace::Buffer<'s>,hidden:u32,input_bf16:bool)->Result<crate::r3_workspace::Buffer<'s>> {
        routed.bind_return_frame_reader(stream).map_err(host_error)?;
        if self.r4_graph_deferred_tail(layer) {return Ok(routed);}
        // The routed contribution alone, read back before the shared expert is folded in
        // (the same ordering rule as every other mid-body readback). Observation only.
        if self.body_obs {
            sync_kernel_writes(stream, "the layer-body routed-expert sub-observation")?;
            self.body_obs_routed =
                Some(self.read_f32_row(&routed, hidden, "layer-body routed-expert sub-observation")?);
        }
        let shared = if input_bf16 {
            let mut output = self.r3_temp(stream, "mlp-y", hidden as usize * 4)?;
            self.r5_native_dense.as_ref().expect("admitted BF16 shared expert")
                .project_bf16_mlp(stream, layer, 1, h3, &mut output, true)?;
            output
        } else {
            self.swiglu_prefix_device(
                stream, layer, &format!("model.layers.{layer}.mlp.shared_experts"),
                false, h3, 1, hidden,
            )?
        };
        // The shared expert's own output, exactly once, read back before the add so an
        // omitted or doubled shared expert is visible as its own component.
        if self.body_obs {
            sync_kernel_writes(stream, "the layer-body shared-expert sub-observation")?;
            self.body_obs_shared =
                Some(self.read_f32_row(&shared, hidden, "layer-body shared-expert sub-observation")?);
        }
        self.r5_merge_experts(stream, &mut routed, &shared, hidden as usize)?;
        Ok(routed)
    }

    /// Fill the cross-step expert cache with the router's selection.
    ///
    /// A resident `(layer, expert)` hits without a read and without an upload; a miss
    /// reads through the pass's `HostBytes::bytes_for_many` and stages through the same
    /// [`UploadRing`] (and [`StageLease`]) the whole-window path uses. The cache set is
    /// overwritten only after the compute stream has finished reading the set it evicts
    /// (the per-set `done` event), so an eviction cannot race a kernel.
    fn ensure_lazy_experts(
        &mut self,
        layer: u16,
        selected: &[u32],
        src: Option<&dyn HostBytes>,
        stream: &Stream,
    ) -> Result<()> {
        if self.expert_cache.is_none() || self.moe_shard.is_some() || self.dp8_moe.is_some() {
            return Ok(());
        }
        let Some(src) = src else {
            return Err(Error::new(format!(
                "forward-device: layer {layer}'s cross-step expert cache has no host byte \
                 source; the pass must hand its HostBytes to the layer body"
            )));
        };
        let mut picked = Vec::with_capacity(selected.len());
        for &expert in selected {
            picked.push(u16::try_from(expert).map_err(|_| {
                Error::new(format!(
                    "forward-device: layer {layer} selected expert id {expert} does not fit \
                     the u16 expert contract"
                ))
            })?);
        }
        let mut cache = self
            .expert_cache
            .take()
            .expect("the caller checked the cache is installed");
        let clock = self.phase.start();
        let result = {
            let ring = &mut self.ring;
            let streamed = &mut self.streamed;
            let events = &mut self.lazy_events;
            let ledger = &mut self.ledger;
            let lazy_bytes = &mut self.lazy_layer_bytes;
            let lazy_experts = &mut self.lazy_layer_experts;
            cache.ensure_selected(
                layer,
                &picked,
                |reqs| src.bytes_for_many(reqs),
                |location, bytes| {
                    let set = location.set;
                    // The set this miss overwrites may still be read by an earlier layer's
                    // kernels. Record an event after them on the compute stream and make
                    // the copy stream wait for it before the host refill.
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        events.entry(set)
                    {
                        entry.insert(Event::new_disable_timing().map_err(host_error)?);
                    }
                    let event = events.get(&set).expect("the set event was just inserted");
                    event.record(stream).map_err(host_error)?;
                    ring.copy_stream().wait(event).map_err(host_error)?;
                    let ring_slot = ring.next_slot()?;
                    for (tensor, (slot, raw)) in location.slots.iter().zip(bytes.iter()).enumerate()
                    {
                        let mut view = streamed.view(slot);
                        ring.submit(
                            ring_slot,
                            &mut view,
                            raw,
                            StageCopy {
                                layer,
                                tensor: tensor as u32,
                            },
                        )?;
                    }
                    ring.wait_for_data(ring_slot, stream)?;
                    let total: u64 = bytes.iter().map(|raw| raw.len() as u64).sum();
                    // The lazy upload is held and released around the layer body: the
                    // conservation identity stays `uploaded == released + held`.
                    ledger.record_upload(layer, total);
                    ledger.record_release(total);
                    *lazy_bytes.entry(layer).or_insert(0) += total;
                    *lazy_experts.entry(layer).or_insert(0) += 1;
                    Ok(())
                },
            )
        };
        self.phase.stop(clock, Phase::Host);
        let registered = cache.registered_slots();
        self.expert_cache = Some(cache);
        result?;
        self.streamed.register(registered?)?;
        Ok(())
    }

    /// The device entry body of one trunk layer.
    ///
    /// **This revision runs the full twenty-step chain.** The body mirrors
    /// `forward.rs::forward_layer_batch_host`'s order for the
    /// single decode row (`S = 1`): `input_layernorm` -> `q_a_proj` -> `q_a_layernorm` ->
    /// `kv_a_proj_with_mqa` -> `kv_a_layernorm` -> MLA key RoPE -> the packed KV write ->
    /// `q_b_proj` -> MLA query RoPE -> the DSA indexer chain (`prepare` -> `rope` ->
    /// `k_encode_write` -> `scores` -> `causal_mask_topk`) -> the cached-latent `expand_kv`
    /// -> sparse MLA -> `o_proj` residual -> `post_attention_layernorm` -> the
    /// routed/dense MLP -> the MLP residual. Every step is a real device entry over
    /// resident/streamed arena views; nothing here is a
    /// structural stand-in (G-P5A1-8). A **shared** layer does not own an
    /// indexer: it reuses the carry the preceding full layer published in this same forward
    /// (the device twin of `graph.rs::TopkChain`), and a missing or stale carry is a named
    /// refusal.
    ///
    /// The 20 step markers below are the checked wiring table: a sandbox test reads this
    /// region and asserts that, for every wired step, [`TRUNK_STEP_OPS`]' entry appears
    /// between that step's marker and the next one.
    fn compute_layer(&mut self, layer: u16, stream: &Stream) -> Result<()> {
        self.compute_layer_with_source(layer, stream, None)
    }

    /// [`Self::compute_layer`] with the pass's host byte source, so a sparse layer can
    /// stage its router's selection on demand. The MTP path and the host twin
    /// call the source-less wrapper; only the eager pass's lazy cache passes `Some`.
    fn compute_layer_with_source(
        &mut self,
        layer: u16,
        stream: &Stream,
        src: Option<&dyn HostBytes>,
    ) -> Result<()> {
        if self.r4_layer_graph_config.is_some() && layer>=4 {return self.compute_r4_graph_layer(layer,stream,src);}
        // The attention half's ownership gate, at the stage boundary: a request
        // that belongs to another rank is the named refusal before any kernel,
        // any branch and any scratch. Position 0 has no cached read, so this is
        // the only place that refusal can be unconditional.
        self.owned_attention_stage()?;
        // The hand-off witness's write epoch: the ordinal of this layer body in this pass.
        // A witnessed row whose epoch is this layer's turn was written by this layer.
        self.layer_epoch += 1;
        let dims = TrunkDims::resolve(&self.shapes)?;
        let hidden = dims.hidden;
        let hidden_in = self.hidden_view()?;
        // The hand-off witness covers the witness layer and its predecessor: the pair
        // separates "the row arrived non-finite from the previous layer" (the layer's `in`
        // row) from "this layer's own attention/post-attention path broke it" (its
        // `attn_out` and `post_attention_norm` rows).
        let handoff_here = self
            .handoff_witness
            .is_some_and(|w| layer == w || layer.wrapping_add(1) == w);
        if handoff_here {
            let fields =
                self.handoff_row_witness(&hidden_in, hidden, stream, "", "the hand-off input row");
            let fence = self.window_wait_witness(layer);
            self.handoff_lines.push(format!(
                "glm53f-e2e-l4 detail layer={layer} role=in width={hidden} epoch={} {fields} \
                 {fence} judge=none",
                self.layer_epoch
            ));
        }
        // The decode position travels with the installed arena's parameter slot; without an
        // arena the pass has no decode position and no place to write the packed row, so it
        // refuses by name before launching anything.
        let pos = self
            .kv
            .as_ref()
            .map(|k| k.position)
            .ok_or_else(|| kv_arena_missing(layer))?;

        // step 1: input_layernorm
        let mut h1 = self.r3_temp(stream, "h1", hidden as usize * 4)?;
        let bf16_residual = self.r5_bf16_residual().is_some();
        let direct_input = if let Some(norm) = self.r5_bf16_residual() {
            if self.body_obs || self.handoff_witness.is_some() {
                return Err(Error::new("native BF16 residual uses its dedicated layer observation"));
            }
            if self.r5_bf16_direct {
                Some(norm.before_layer_bf16(stream, layer, 1, &hidden_in)?)
            } else {
                norm.before_layer(stream, layer, 1, &hidden_in, &mut h1)?;
                None
            }
        } else {
            let w = self.norm_weight_f32(layer, "input_layernorm.weight", hidden)?;
            norm::rms_norm_device(stream, &hidden_in, &w, &mut h1, 1, hidden, self.cfg.eps)
                .map_err(kernel)?;
            None
        };

        // step 2: q_a_proj
        // The native bank contains the merged q_a and kv_a projection.
        let mut qa = self.r3_temp(stream, "qa", dims.q_lora as usize * 4)?;
        let mut kva = self.r3_temp(stream, "kva", dims.kv_lora_rope as usize * 4)?;
        let packed_qkv = if let Some(dense) = self.r5_native_dense.as_ref() {
            Some(if let Some(input) = direct_input.as_ref() {
                if self.r7_bf16_rope_chain {
                    if self.r7_fused_rope_frame {
                        let persistent = DeviceBuf::from_dev_ptr(qa.ptr().cast_mut(), 2624 * 2);
                        dense.project_qkv_persistent_bf16_to(stream, layer, input, &persistent)?;
                        persistent
                    } else { dense.project_qkv_packed_from_bf16(stream, layer, input)? }
                } else {
                    dense.project_qkv_from_bf16(stream, layer, 1, input, &mut qa, &mut kva)?
                }
            } else {
                dense.project_qkv(stream, layer, 1, &h1, &mut qa, &mut kva)?
            })
        } else {
            self.fp8_linear_device(
                stream, layer, "self_attn.q_a_proj.weight", &h1, 1, dims.q_lora, hidden, &mut qa,
            )?;
            None
        };

        // step 3: q_a_layernorm
        let mut q_resid = self.r3_temp(stream, "q-resid", dims.q_lora as usize * 4)?;
        if self.r5_native_qkv_norm.is_none() {
            let w = self.norm_weight_f32(layer, "self_attn.q_a_layernorm.weight", dims.q_lora)?;
            norm::rms_norm_device(
                stream,
                &qa,
                &w,
                &mut q_resid,
                1,
                dims.q_lora,
                self.r5_qkv_norm_eps(),
            )
            .map_err(kernel)?;
        }

        // step 4: kv_a_proj_with_mqa
        if self.r5_native_dense.is_none() {
            self.fp8_linear_device(
                stream, layer, "self_attn.kv_a_proj_with_mqa.weight", &h1, 1,
                dims.kv_lora_rope, hidden, &mut kva,
            )?;
        }

        // step 5: kv_a_layernorm (strided: the first `kv_lora` of each `kv_lora + rope` row)
        let mut kpass = self.r3_temp(stream, "kpass", dims.kv_lora as usize * 4)?;
        if let Some(native_norm) = self.r5_native_qkv_norm.as_ref() {
            let packed = packed_qkv.as_ref().expect("cold native dense norm owner");
            if self.r6_bf16_qkv_input {
                let mut query = DeviceBuf::from_dev_ptr(q_resid.ptr().cast_mut(), dims.q_lora as usize * 2);
                let mut key = DeviceBuf::from_dev_ptr(kpass.ptr().cast_mut(), dims.kv_lora as usize * 2);
                native_norm.qkv(stream, layer, 1, packed, &mut query, &mut key, true)?;
            } else {
                native_norm.qkv(stream, layer, 1, packed, &mut q_resid, &mut kpass, false)?;
            }
        } else {
            let w = self.norm_weight_f32(layer, "self_attn.kv_a_layernorm.weight", dims.kv_lora)?;
            norm::rms_norm_device(
                stream,
                &kva,
                &w,
                &mut kpass,
                1,
                dims.kv_lora,
                self.r5_qkv_norm_eps(),
            )
            .map_err(kernel)?;
        }

        #[cfg(all(test, target_os = "linux"))]
        r4_prefill_qkv_qualification::reference_dump(stream, pos,
            &[("hidden", &hidden_in), ("h1", &h1), ("qa", &qa), ("q-resid", &q_resid),
              ("kva", &kva), ("kpass", &kpass)])?;

        // step 6: mla_kv_rope (the 64-wide rope slice is rotated in place, `MlaRopeLast`)
        let device_rope = self.r5_native_mla.as_ref().is_some_and(|mla| mla.device_rope);
        let live_mla = self.r5_native_mla.as_ref().is_some_and(|mla| mla.uses_live_decode_frame());
        let early_rot_bf16 = if self.r7_bf16_rope_chain {
            let mut output = self.r3_temp(stream, "rot-bf16", dims.qk_rope as usize * 2)?;
            let arena = self.kv.as_ref().ok_or_else(|| kv_arena_missing(layer))?;
            let frame = crate::r7_bf16_chain::Frame {
                cos: self.rope.cos(), sin: self.rope.sin(), live: &arena.params, positions: arena.max_tokens,
            };
            if !self.r7_fused_rope_frame {
            self.r5_native_mla.as_ref().and_then(|mla| mla.bf16_rope.as_ref())
                .ok_or_else(|| Error::new("BF16 key RoPE lost its cold owner"))?
                .key(stream, frame, packed_qkv.as_ref().expect("sealed QKV output"), &mut output)?;
            }
            Some(output)
        } else { None };
        if self.r7_bf16_rope_chain {
            // The rotated BF16 key is already retained outside the reused dense scratch.
        } else if device_rope {
            self.rotate_r5_rope(stream, &mut kva, 1, dims.kv_lora_rope, RopeLayout::MlaRopeLast)?;
        } else {
            let (cos, sin) = self.rope_row(pos)?;
            rope::apply_rope_interleaved(
                stream, &mut kva, &cos, &sin, 1, dims.kv_lora_rope, RopeLayout::MlaRopeLast,
            ).map_err(kernel)?;
        }

        #[cfg(all(test, target_os = "linux"))]
        r4_prefill_qkv::r4_prefill_kv::qualification::reference_dump(
            stream, &format!("position-{pos}-kva-rotated"), &kva)?;

        // step 7: kv_write (the packed MLA row through the paged arena)
        let arena = self.kv.as_mut().ok_or_else(|| kv_arena_missing(layer))?;
        let mut payload = Self::r3_temp_pool(&self.r3_workspace, stream, "payload", match arena.dtype {
            KvDtype::Bf16 => dims.kv_lora as usize * 2,
            KvDtype::Fp8E4M3 => dims.kv_lora as usize,
        })?;
        let mut scale = Self::r3_temp_pool(&self.r3_workspace, stream, "scale", 16)?;
        // The rope slice `kva` just rotated is f32; the arena's `k_rot` segment is BF16
        // (`KvGeometry::rot_bytes == qk_rope * 2`) in **both** dtypes, exactly as the E4
        // captured step narrows it (`device_step.rs:602-607`, `:642-647`). Writing the f32
        // view straight into the segment copies the low bytes of the first half of the
        // values, so the cached rope comes back corrupt once the norm fix lets the chain
        // reach this step.
        let rot = DeviceBuf::from_dev_ptr(
            kva.ptr_at(dims.kv_lora as usize * 4).cast_mut(),
            dims.qk_rope as usize * 4,
        );
        let rot_bf16 = if let Some(output) = early_rot_bf16 {
            output
        } else {
            let mut rot_bf16 = Self::r3_temp_pool(
                &self.r3_workspace, stream, "rot-bf16", dims.qk_rope as usize * 2,
            )?;
            elementwise::narrow_f32_bf16_device(stream, &rot, &mut rot_bf16, dims.qk_rope as usize)
                .map_err(kernel)?;
            rot_bf16
        };
        match arena.dtype {
            KvDtype::Bf16 => {
                if !self.r6_bf16_qkv_input {
                    elementwise::narrow_f32_bf16_device(stream, &kpass, &mut payload, dims.kv_lora as usize)
                        .map_err(kernel)?;
                }
            }
            KvDtype::Fp8E4M3 => {
                let mut bf16 = Self::r3_temp_pool(&self.r3_workspace, stream, "kv-bf16", dims.kv_lora as usize * 2)?;
                elementwise::narrow_f32_bf16_device(stream, &kpass, &mut bf16, dims.kv_lora as usize)
                    .map_err(kernel)?;
                let groups = (dims.kv_lora / 128).max(1);
                let mut s = DeviceBuf::from_dev_ptr(scale.ptr_mut(), groups as usize * 4);
                act_quant::act_quant_dynamic(
                    stream,
                    &bf16,
                    &mut payload,
                    &mut s,
                    1,
                    dims.kv_lora,
                    Fp8ScaleFmt::F32,
                )
                .map_err(kernel)?;
            }
        }
        let normalized_key = self.r6_bf16_qkv_input.then(|| DeviceBuf::from_dev_ptr(
            kpass.ptr().cast_mut(), dims.kv_lora as usize * 2,
        ));
        let payload_input = normalized_key.as_ref().unwrap_or(&payload);
        if !live_mla {
            let write = |dev: &mut KvDevice| dev.write_mla_params(
                stream, &arena.params, layer as u32, payload_input, &scale, &rot_bf16,
            );
            match &mut arena.dev {
                KvBacking::Plain(dev) => write(dev).map_err(kernel)?,
                KvBacking::Ranked(rank) => rank.submit_trunk_write(
                    arena.request, &self.ownership, arena.position, false, write,
                ).map_err(|e| Error::new(e.to_string()))?,
            }
        }

        // step 8: q_b_proj
        let mut q = self.r3_temp(stream, "q", (dims.num_heads * dims.qk_head) as usize * 4)?;
        if self.r6_bf16_qkv_input {
            let input = DeviceBuf::from_dev_ptr(q_resid.ptr().cast_mut(), dims.q_lora as usize * 2);
            let dense = self.r5_native_dense.as_ref().expect("cold native QKV owner");
            if self.r7_bf16_rope_chain {
                let output = DeviceBuf::from_dev_ptr(q.ptr().cast_mut(), (dims.num_heads * dims.qk_head) as usize * 2);
                dense.project_query_b_bf16_to(stream, layer, &input, &output)?;
            } else {
                dense.project_query_b_from_bf16(stream, layer, &input, &mut q)?;
            }
        } else {
        self.fp8_linear_device(
            stream,
            layer,
            "self_attn.q_b_proj.weight",
            &q_resid,
            1,
            dims.num_heads * dims.qk_head,
            dims.q_lora,
            &mut q,
        )?;
        }

        #[cfg(all(test, target_os = "linux"))]
        r4_prefill_qkv_qualification::reference_dump(stream, pos, &[("q", &q)])?;

        // step 9: mla_q_rope (every head's last 64 dims, so `num_heads` table rows)
        // Two independent bindings retain the original off-path Drop order and scope.
        let (cos_heads,sin_heads)=if !device_rope && self.r4_attention_rope_frame.is_none() {
            let (cos,sin)=self.rope_broadcast(stream,pos,dims.num_heads,"mla-rope")?;
            (Some(cos),Some(sin))
        }else{(None,None)};
        if self.r7_bf16_rope_chain {
            let mut query = DeviceBuf::from_dev_ptr(q.ptr().cast_mut(), (dims.num_heads * dims.qk_head) as usize * 2);
            let arena = self.kv.as_ref().ok_or_else(|| kv_arena_missing(layer))?;
            let frame = crate::r7_bf16_chain::Frame {
                cos: self.rope.cos(), sin: self.rope.sin(), live: &arena.params, positions: arena.max_tokens,
            };
            if self.r7_fused_rope_frame {
                let table = if CaptureGuard::active() {
                    &self.r5_graph_io.as_ref().ok_or_else(|| Error::new("fused frame has no bound KV table"))?.kv_table
                } else {
                    let (_, table) = unsafe { arena.dev.layer_graph_backing() }.map_err(kernel)?;
                    table
                };
                self.r5_native_mla.as_mut().expect("cold fused MLA owner")
                    .prepare_fused_frame(stream, layer, frame, table,
                        packed_qkv.as_ref().expect("persistent QKV owner"), payload_input, &rot_bf16, &query)?;
            } else {
            self.r5_native_mla.as_ref().and_then(|mla| mla.bf16_rope.as_ref())
                .ok_or_else(|| Error::new("BF16 query RoPE lost its cold owner"))?
                .query(stream, frame, &mut query)?;
            }
        } else if device_rope {
            self.rotate_r5_rope(stream, &mut q, dims.num_heads, dims.qk_head, RopeLayout::MlaRopeLast)?;
        } else {
            let mut rotate=|cos:&DeviceBuf,sin:&DeviceBuf| {
        rope::apply_rope_interleaved(
            stream,
            &mut q,
            cos,
            sin,
            dims.num_heads,
            dims.qk_head,
            RopeLayout::MlaRopeLast,
        )
        .map_err(kernel)
            };
            if let Some(frame)=self.r4_attention_rope_frame.as_ref() {
                if !self.r4_device_history_enabled() || !self.r4_dense_ready || !self.r4_decode_param_view {
                    return Err(Error::new("RoPE frame lost its qualified prepared owner"));
                }
                // Original q and every other GPU owner stay outside the callback;
                // the only readers are queued on this actual retained compute stream.
                unsafe{frame.with_rope(stream,i32::from(self.my_rank),self.forward_id,pos,layer,&mut rotate)}?;
            }else{
                rotate(cos_heads.as_ref().expect("original cos owner"),sin_heads.as_ref().expect("original sin owner"))?;
            }
        }

        #[cfg(all(test, target_os = "linux"))]
        r4_prefill_qkv::r4_prefill_kv::attention::qualification::reference_dump(stream, &format!("position-{pos}-q-rotated"), &q, "f32")?;

        // ---- DSA indexer: full layers compute, shared layers reuse (same forward) ----
        // The branch predicate is the **trunk** predicate,
        // `trunk_index_carry_role(full_layers, layer)`: the checkpoint's `indexer_types`
        // membership and nothing else. The forced `Publish` for the MTP head layer 78
        // is the head path's predicate (`crate::mtp78_device`); the trunk body must not
        // call it, because the transfer plan stages the head layer whenever `mtp_head`
        // is set and the forced `Publish` arm would then look for a full-layer index 78
        // does not have and refuse the whole eager forward (2026-09-29 lease). It is
        // never the MLP branch and never the streamed-window predicate.
        //
        // The one exception is the pin `compute_layer_with_indexer_cache` installs for the
        // single layer-78 call: a pin naming this layer carries the head's already-derived
        // slot (the head predicate ran there), so this body reads `Publish` and that slot. It
        // never evaluates the head predicate itself, and `trunk_index_carry_role` remains
        // the branch predicate for every unpinned layer.
        let pin = self.indexer_cache_pin.filter(|pin| pin.layer == layer);
        let (indexer_dtype, carry_role, pinned_slot) = {
            let arena = self.kv.as_ref().ok_or_else(|| kv_arena_missing(layer))?;
            let role = match pin {
                Some(_) => IndexCarryRole::Publish,
                None => trunk_index_carry_role(&arena.full_layers, layer)?,
            };
            (arena.dtype, role, pin.map(|p| p.slot))
        };
        let key_len = pos + 1;
        let k_sel = carry_width(self.cfg.index_topk, key_len)?;
        match carry_role {
            IndexCarryRole::Publish => {
                // A pinned layer (the MTP head) already carries its derived address; every
                // trunk layer resolves its own position in the installed full-layer set.
                let full_index = match pinned_slot {
                    Some(slot) => slot,
                    None => self.full_layer_index(layer)?.ok_or_else(|| {
                        Error::new(format!(
                            "forward-device: trunk layer {layer} is full in the carry table but \
                             the installed full-layer set has no index for it"
                        ))
                    })?,
                };
                let skip_scores = crate::r4_prefill_state::short_indexer_admitted(
                    self.r4_short_indexer_enabled,
                    self.all_selected_order == indexer::AllSelectedOrder::Ascending,
                    pin.is_some(), key_len, self.cfg.index_topk,
                );
                let native_static_index = live_mla && skip_scores;
                let static_index = native_static_index
                    || self.r4_attention_rope_frame.as_ref().is_some_and(|frame| frame.static_index_enabled());
                if static_index && !skip_scores {return Err(Error::new("immutable index refuses a non-all-selected indexer"));}
                let idx_topk = if let Some(cache) = self.r5_sglang_indexer_k.as_ref() {
                    if !native_static_index || pin.is_some() || self.r5_native_indexer.is_some() {
                        return Err(Error::new("SGLang indexer K cannot mix with a legacy cache reader"));
                    }
                    if let Some(input) = direct_input.as_ref() {
                        cache.store_decode_bf16(stream, full_index, input)?;
                    } else {
                        cache.store_decode(stream, full_index, &h1)?;
                    }
                    self.r5_native_mla.as_ref().expect("native live index owner").ascending_index_view(k_sel)?
                } else {
                // step 10: dsa_indexer_prepare
                // `indexer_prepare_device` consumes f32 weights (the host twin dequantizes
                // `wk`/`wq_b` and widens `k_norm`/`weights_proj`); the arena holds them FP8/BF16,
                // so the f32 staging is built from the arena's own bytes (resident_*_f32).
                let wk = self.resident_fp8_f32(
                    layer,
                    "self_attn.indexer.wk.weight",
                    INDEXER_HEAD_DIM,
                    hidden,
                )?;
                let wq_b = if skip_scores { None } else { Some(self.resident_fp8_f32(
                    layer,
                    "self_attn.indexer.wq_b.weight",
                    INDEXER_HEADS * INDEXER_HEAD_DIM,
                    dims.q_lora,
                )?) };
                let k_norm_w = self.resident_bf16_f32(
                    layer,
                    "self_attn.indexer.k_norm.weight",
                    INDEXER_HEAD_DIM as usize,
                )?;
                let k_norm_b = self.resident_bf16_f32(
                    layer,
                    "self_attn.indexer.k_norm.bias",
                    INDEXER_HEAD_DIM as usize,
                )?;
                let weights_proj = if skip_scores { None } else { Some(self.resident_bf16_f32(
                    layer,
                    "self_attn.indexer.weights_proj.weight",
                    (INDEXER_HEADS * hidden) as usize,
                )?) };
                let mut idx_q = if skip_scores { None } else { Some(
                    self.r3_temp(stream, "idx-q", (INDEXER_HEADS * INDEXER_HEAD_DIM) as usize * 4)?) };
                let mut idx_k = self.r3_temp(stream, "idx-k", INDEXER_HEAD_DIM as usize * 4)?;
                if let Some(query) = idx_q.as_mut() {
                indexer::indexer_prepare_device(
                    stream,
                    &h1,
                    &q_resid,
                    wq_b.as_ref().expect("full indexer owns WQ"),
                    &wk,
                    &k_norm_w,
                    &k_norm_b,
                    query,
                    &mut idx_k,
                    1,
                    1,
                    hidden,
                    dims.q_lora,
                )
                .map_err(kernel)?;
                } else if CaptureGuard::active() {
                    // The cold-admitted graph owns all workspaces and sealed weight views.
                    unsafe { indexer::indexer_prepare_k_captured(stream, &h1, &wk, &k_norm_w,
                        &k_norm_b, &mut idx_k, 1, hidden) }.map_err(kernel)?;
                } else {
                    indexer::indexer_prepare_k_device(stream, &h1, &wk, &k_norm_w,
                        &k_norm_b, &mut idx_k, 1, hidden).map_err(kernel)?;
                }

                #[cfg(all(test, target_os = "linux"))]
        r4_prefill_qkv::r4_prefill_kv::attention::qualification::indexer_reference_dump(stream, pos, "indexer-k-before-rope", &idx_k, "f32")?;

                // step 11: dsa_indexer_rope
                // The query rotation must cover every indexer head's first 64 dims, so the
                // resident position row is broadcast over the head axis (the existing
                // `rope_broadcast`, reused from `mla_q_rope`); the key row rotates once.
                if let Some(query) = idx_q.as_mut() {
                    if device_rope {
                        self.rotate_r5_rope(stream, query, INDEXER_HEADS, INDEXER_HEAD_DIM,
                            RopeLayout::IndexerRopeFirst)?;
                    } else {
                        let (cos_idx, sin_idx) = self.rope_broadcast(stream, pos, INDEXER_HEADS, "idx-rope")?;
                        rope::apply_rope_interleaved(
                            stream, query, &cos_idx, &sin_idx, INDEXER_HEADS, INDEXER_HEAD_DIM,
                            RopeLayout::IndexerRopeFirst,
                        ).map_err(kernel)?;
                    }
                }
                if device_rope {
                    self.rotate_r5_rope(stream, &mut idx_k, 1, INDEXER_HEAD_DIM, RopeLayout::IndexerRopeFirst)?;
                } else {
                    let (cos_idx_k, sin_idx_k) = self.rope_row(pos)?;
                    rope::apply_rope_interleaved(
                        stream, &mut idx_k, &cos_idx_k, &sin_idx_k, 1, INDEXER_HEAD_DIM,
                        RopeLayout::IndexerRopeFirst,
                    ).map_err(kernel)?;
                }

                #[cfg(all(test, target_os = "linux"))]
        r4_prefill_qkv::r4_prefill_kv::attention::qualification::indexer_reference_dump(stream, pos, "indexer-k-after-rope", &idx_k, "f32")?;

                // step 12: dsa_indexer_k_encode_write
                // The post-rope row is encoded (BF16 unit scale or FP8 ue8m0) and written at
                // `(request, position)` through the paged indexer cache, addressed by the
                // **full-layer** position.
                let row_kind = match indexer_dtype {
                    KvDtype::Bf16 => IndexerKRow::Bf16UnitScale,
                    KvDtype::Fp8E4M3 => IndexerKRow::Fp8E4m3Ue8m0,
                };
                let mut idx_row = self.r3_temp(stream, "idx-row", row_kind.row_bytes())?;
                let mut idx_bf16 =
                    self.r3_temp(stream, "idx-bf16", INDEXER_HEAD_DIM as usize * 2)?;
                indexer_k::encode_row_device(stream, &idx_k, &mut idx_row, &mut idx_bf16, row_kind)
                    .map_err(kernel)?;
                #[cfg(all(test, target_os = "linux"))]
        r4_prefill_qkv::r4_prefill_kv::attention::qualification::indexer_reference_dump(stream, pos, "indexer-encoded", &idx_row, "u8")?;
                {
                    let arena = self.kv.as_mut().ok_or_else(|| kv_arena_missing(layer))?;
                    let write = |dev: &mut KvDevice| dev.write_indexer_k_params(
                        stream, &arena.params, full_index, &idx_row,
                    );
                    match &mut arena.dev {
                        KvBacking::Plain(dev) => write(dev).map_err(kernel)?,
                        KvBacking::Ranked(rank) => rank.submit_trunk_write(
                            arena.request, &self.ownership, arena.position, true, write,
                        ).map_err(|e| Error::new(e.to_string()))?,
                    }
                }

                if let Some(indexer) = self.r5_native_indexer.as_mut() {
                    let arena = self.kv.as_ref().ok_or_else(|| kv_arena_missing(layer))?;
                    let KvBacking::Plain(kv) = &arena.dev else {
                        return Err(Error::new("native device indexer lost its plain rank cache"));
                    };
                    indexer.select(stream, kv, &arena.params, full_index, &h1, hidden,
                        weights_proj.as_ref().ok_or_else(|| Error::new("native device indexer lacks projection weights"))?,
                        idx_q.as_ref().ok_or_else(|| Error::new("native device indexer lacks its query"))?, &idx_k)?
                } else {
                    // step 13: dsa_indexer_scores
                    // The score entry reads f32 key rows for the whole visible axis: the current
                    // position comes from the f32 scratch, the earlier ones are widened on the host
                    // from the paged cache (no bf16/fp8->f32 device entry exists).
                    let idx_k_rows = if skip_scores { None } else { Some(
                        self.indexer_k_score_rows(stream, full_index, key_len, pos, &idx_k)?) };
                    let mut idx_scores = if static_index {None} else {Some(
                        self.r3_temp(stream, "idx-scores", key_len as usize * 4)?)};
                    if let Some(query) = idx_q.as_ref() {
                    indexer::indexer_scores_only_device(
                        stream,
                        &h1,
                        weights_proj.as_ref().expect("full indexer owns projection"),
                        query,
                        idx_k_rows.as_ref().expect("full indexer owns history"),
                        idx_scores.as_mut().expect("original score owner"),
                        1,
                        key_len,
                        hidden,
                    )
                    .map_err(kernel)?;

                    }

                    // step 14: dsa_causal_mask_topk
                    // The causal mask (query offset = position) plus the fixed-width top-k whose
                    // `valid_len` travels in the parameter slot. `topk` is `min(index_topk, T)`, the
                    // D6 fixed width, never a fitted constant.
                    let mut idx_mask = if static_index {None} else {Some(self.r3_temp(stream, "idx-mask", key_len as usize)?)};
                    if !skip_scores {
                        indexer::causal_mask_device(stream, idx_mask.as_mut().expect("original mask owner"), 1, key_len, pos)
                            .map_err(kernel)?;
                    }
                    // The original ascending kernel returns before reading scores/mask
                    // when params.valid_len <= topk. Both ABI buffers remain live.

                    if native_static_index {
                        self.r5_native_mla.as_ref().expect("native live index owner").ascending_index_view(k_sel)?
                    } else if static_index {
                        let arena=self.kv.as_ref().ok_or_else(||kv_arena_missing(layer))?;
                        // The carry is consumed only as read-only indices on this exact
                        // stream; the original TopkStamp checks remain below.
                        unsafe{self.r4_attention_rope_frame.as_ref().expect("actual immutable source owner")
                            .static_index_view(stream,i32::from(self.my_rank),self.forward_id,pos,layer,k_sel,
                                skip_scores,self.all_selected_order==indexer::AllSelectedOrder::Ascending,
                                self.r4_decode_param_view&&arena.max_tokens==128&&arena.position==pos)}?
                    }else{
                        let mut idx_topk = DeviceBuf::alloc(k_sel as usize * 4).map_err(host_error)?;
                    {
                        let arena = self.kv.as_ref().ok_or_else(|| kv_arena_missing(layer))?;
                        indexer::topk_indices_params_with_order(
                            stream,
                            idx_scores.as_ref().expect("original topk score owner"),
                            idx_mask.as_ref().expect("original topk mask owner"),
                            &arena.params,
                            &mut idx_topk,
                            1,
                            key_len,
                            k_sel,
                            self.all_selected_order,
                        )
                        .map_err(kernel)?;
                    }
                        idx_topk
                    }
                }
                };
                if skip_scores {
                    self.r4_short_indexer_calls = self.r4_short_indexer_calls.checked_add(1)
                        .ok_or_else(|| Error::new("short indexer counter overflow"))?;
                }
                // Publish the set for the shared layers that follow in this forward.
                self.index_carry = Some((layer, idx_topk));
                // Stamp it with this forward and **this process's** rank, so a
                // consumer on another rank or in another forward is refused by name
                // (the product-path half of the DP-attention provenance rule). The rank is
                // `my_rank`, the one process that computed the set, not the owner of
                // whatever request slot the trunk happens to walk.
                self.index_carry_stamp = Some(TopkStamp {
                    forward_id: self.forward_id,
                    owner_rank: self.my_rank,
                });
            }
            IndexCarryRole::Reuse { from } => {
                // A shared layer never recomputes: it reuses the set the preceding full
                // layer published in this same forward. A missing or stale carry is named,
                // never a silent recompute or zero fill (graph.rs::TopkChain's rule).
                //
                // The live set's provenance stamp is checked first: a set published
                // on another rank or in another forward is refused with the two
                // exact `dp_attn` messages, not reused. The consumer's rank is this
                // process's `my_rank`, the same source the publish used.
                if let Some(live) = self.index_carry_stamp {
                    check_stamp(
                        live,
                        TopkStamp { forward_id: self.forward_id, owner_rank: self.my_rank },
                        0,
                    )
                    .map_err(|e| Error::new(e.to_string()))?;
                }
                match self.index_carry.as_ref() {
                    Some((carried, _)) if *carried == from => {}
                    Some((carried, _)) => {
                        return Err(Error::new(format!(
                            "forward-device: trunk layer {layer} must reuse the index set of full \
                             layer {from} but the live carry is from layer {carried}"
                        )));
                    }
                    None => {
                        return Err(Error::new(format!(
                            "forward-device: shared trunk layer {layer} has no index set in this \
                             forward (reuse from full layer {from}); refusing to recompute or \
                             zero it"
                        )));
                    }
                }
            }
        }

        let value_direct = self.r5_bf16_value_direct;
        let attn = if self.r5_native_mla.is_some() {
            let value_width = if value_direct { 2 } else { 4 };
            let mut out = self.r3_temp(stream, "attn", (dims.num_heads * dims.v_head) as usize * value_width)?;
            let arena = self.kv.as_ref().ok_or_else(|| kv_arena_missing(layer))?;
            let logical_indices = &self.index_carry.as_ref().ok_or_else(|| Error::new("native MLA requires a live index set"))?.1;
            // The ownership gate at layer entry covers this actual arena and request.
            let table = if CaptureGuard::active() {
                &self.r5_graph_io.as_ref().ok_or_else(|| Error::new("native graph lacks the cold-bound KV table"))?.kv_table
            } else {
                let (_, table) = unsafe { arena.dev.layer_graph_backing() }.map_err(kernel)?;
                table
            };
            let position = crate::r5_native_mla::Position {
                table, live: &arena.params, request: arena.request, token: pos, logical_indices, count: k_sel,
            };
            let query_view = self.r7_bf16_rope_chain.then(|| DeviceBuf::from_dev_ptr(
                q.ptr().cast_mut(), (dims.num_heads * dims.qk_head) as usize * 2,
            ));
            let mut output_view = self.r7_bf16_value_chain.then(|| DeviceBuf::from_dev_ptr(
                out.ptr().cast_mut(), (dims.num_heads * dims.v_head) as usize * 2,
            ));
            self.r5_native_mla.as_mut().expect("installed native MLA")
                .run(stream, layer, position, payload_input, &rot_bf16,
                     query_view.as_ref().unwrap_or(&q), output_view.as_mut().unwrap_or(&mut out),
                     value_direct || self.r7_bf16_value_chain)?;
            out
        } else {
            // step 15: expand_kv
            // Each visible position's cached latent is expanded by `kv_b_proj` and its row is
            // assembled as `cat(k_nope, k_rot)` plus the value half. The current position uses
            // the f32 latent/rope this layer just produced; the earlier ones are read back from
            // the paged arena and widened (the no-bf16->f32-device-entry route).
            let heads = dims.num_heads;
            let per_head = dims.qk_nope + dims.v_head;
            let (keys, values, earlier) = if self.r2_history_budget != 0 {
                let (mut views, missing) = self.r2_history_begin(crate::r2_history::Slot::Mla(layer), pos, key_len)?;
                let keys = views.remove(0);
                let values = views.remove(0);
                (crate::r3_workspace::Buffer::owned(keys), crate::r3_workspace::Buffer::owned(values), missing)
            } else {
                let keys = self.r3_temp(stream, "keys", key_len as usize * (heads * dims.qk_head) as usize * 4)?;
                let values = self.r3_temp(stream, "values", key_len as usize * (heads * dims.v_head) as usize * 4)?;
                (keys, values, (0..key_len).filter(|p| *p != pos).collect::<Vec<u32>>())
            };
            // The earlier positions are one host batch: their readbacks and widens are
            // staged together and the widen runs in parallel (rule:
            // ep8_moe::MULTI_CARD_HOST_RULE). The batch is empty for a single visible
            // position, which is the state that must not touch the arena here.
            let staged = self.cached_mla_rows_f32(stream, layer, &earlier)?;
            let mut staged_i = 0usize;
            for p in 0..key_len {
                if self.r2_history_budget != 0 && p != pos && !earlier.contains(&p) { continue; }
                let (latent, roped): (&DeviceBuf, DeviceBuf) = if p == pos {
                    (
                        &kpass,
                        DeviceBuf::from_dev_ptr(
                            kva.ptr_at(dims.kv_lora as usize * 4).cast_mut(),
                            dims.qk_rope as usize * 4,
                        ),
                    )
                } else {
                    let cached_row = &staged[staged_i];
                    staged_i += 1;
                    (
                        &cached_row.0,
                        DeviceBuf::from_dev_ptr(cached_row.1.ptr().cast_mut(), dims.qk_rope as usize * 4),
                    )
                };
                let mut expanded =
                    self.r3_temp(stream, "expanded", (heads * per_head) as usize * 4)?;
                self.fp8_linear_device(
                    stream,
                    layer,
                    "self_attn.kv_b_proj.weight",
                    latent,
                    1,
                    heads * per_head,
                    dims.kv_lora,
                    &mut expanded,
                )?;
                #[cfg(all(test, target_os = "linux"))]
                r4_prefill_qkv::r4_prefill_kv::qualification::reference_dump(
                    stream, &format!("query-{pos}-expanded-visible-{p}"), &expanded)?;
                let key_off = p as usize * (heads * dims.qk_head) as usize * 4;
                let val_off = p as usize * (heads * dims.v_head) as usize * 4;
                let mut key_row = DeviceBuf::from_dev_ptr(
                    keys.ptr_at(key_off).cast_mut(),
                    (heads * dims.qk_head) as usize * 4,
                );
                let mut val_row = DeviceBuf::from_dev_ptr(
                    values.ptr_at(val_off).cast_mut(),
                    (heads * dims.v_head) as usize * 4,
                );
                elementwise::concat_k_nope_rot_device(
                    stream,
                    &expanded,
                    &roped,
                    &mut key_row,
                    &mut val_row,
                    1,
                    heads,
                    dims.qk_nope,
                    dims.qk_rope,
                    dims.v_head,
                )
                .map_err(kernel)?;
            }

            if self.r2_history_budget != 0 {
                self.r2_history_commit(stream, crate::r2_history::Slot::Mla(layer), &earlier)?;
            }

            // step 16: sparse_mla_attention
            // The allowed set is the index carry of this forward (computed by this full layer or
            // reused from the preceding one); for a single decode row every fixed-width slot is
            // a real selection, so `valid = min(index_topk, T)`.
            let idx_sel = self
                .index_carry
                .as_ref()
                .map(|(_, b)| b)
                .ok_or_else(|| {
                    Error::new(
                        "forward-device: the sparse attention step has no index set; every layer \
                         must have published or reused one before attending",
                    )
                })?;
            // Preserve the old owned temporary and its scope when the new path is off.
            let valid_owned=if self.r4_decode_param_view {None}else{Some(upload_u32(&[k_sel])?)};
            let mut attn = self.r3_temp(stream, "attn", (heads * dims.v_head) as usize * 4)?;
            #[cfg(all(test, target_os = "linux"))]
            {
                r4_prefill_qkv::r4_prefill_kv::attention::qualification::reference_dump(stream, &format!("position-{pos}-keys"), &keys, "f32")?;
                r4_prefill_qkv::r4_prefill_kv::attention::qualification::reference_dump(stream, &format!("position-{pos}-values"), &values, "f32")?;
                r4_prefill_qkv::r4_prefill_kv::attention::qualification::reference_dump(stream, &format!("position-{pos}-indices"), idx_sel, "u32")?;
            }
            {
                let mut attend=|valid:&DeviceBuf| {
                    sparse::sparse_mla_attention(
                stream,
                &q,
                &keys,
                &values,
                idx_sel,
                valid,
                &mut attn,
                1,
                key_len,
                k_sel,
                heads,
                dims.qk_head,
                dims.v_head,
            )
            .map_err(kernel)
                };
                if self.r4_decode_param_view {
                    if !self.r4_dense_ready || !self.r4_device_history_enabled() || self.r4_return_compute_stream.is_none() {
                        return Err(Error::new("metadata views lost their qualified prepared owner"));
                    }
                    let next=self.r4_decode_param_view_calls.checked_add(1)
                        .ok_or_else(||Error::new("metadata view counter overflow"))?;
                    let arena=self.kv.as_ref().ok_or_else(||kv_arena_missing(layer))?;
                    crate::r4_decode_param_view::with_valid(&arena.params,i32::from(self.my_rank),pos,key_len,k_sel,&mut attend)?;
                    self.r4_decode_param_view_calls=next;
                } else {
                    attend(valid_owned.as_ref().expect("original owned valid-length temporary"))?;
                }
            }

            attn
        };

        let heads = dims.num_heads;
        let attention_view = self.r7_bf16_value_chain.then(|| DeviceBuf::from_dev_ptr(
            attn.ptr().cast_mut(), (dims.num_heads * dims.v_head) as usize * 2,
        ));
        let attention_input = attention_view.as_ref().unwrap_or(&attn);
        let output_is_bf16 = value_direct || self.r7_bf16_value_chain;
        #[cfg(all(test, target_os = "linux"))]
        if output_is_bf16 && std::env::var_os("GLM53F_R4_ATTENTION_REFERENCE_OUTPUT").is_some() {
            let values = (dims.num_heads * dims.v_head) as usize;
            let mut original = DeviceBuf::alloc(values * 4).map_err(host_error)?;
            r5_widen_on_decode_stream(stream, attention_input, &mut original, values).map_err(host_error)?;
            r4_prefill_qkv::r4_prefill_kv::attention::qualification::reference_dump(
                stream, &format!("position-{pos}-attention"), &original, "f32",
            )?;
        } else {
            r4_prefill_qkv::r4_prefill_kv::attention::qualification::reference_dump(
                stream, &format!("position-{pos}-attention"), &attn, "f32",
            )?;
        }

        // step 17: o_proj_residual
        // `o_proj` maps the head output back to the hidden width and the result is added
        // **in place** to the running hidden state (the layer input), so the residual is
        // the same buffer the next layer reads.
        let mut oa = self.r3_temp(stream, "oa", hidden as usize * 4)?;
        if self.r5_bf16_direct {
            let norm = self.r5_bf16_residual().expect("admitted BF16 residual");
            let contribution = norm.contribution_bf16(stream, 1)?;
            self.r5_native_dense.as_ref().expect("admitted BF16 output projection")
                .project_attention_contribution(stream, layer, 1, attention_input, &contribution, output_is_bf16)?;
        } else {
            self.fp8_linear_device(
                stream,
                layer,
                "self_attn.o_proj.weight",
                &attn,
                1,
                hidden,
                heads * dims.v_head,
                &mut oa,
            )?;
        }
        #[cfg(all(test, target_os = "linux"))]
        r4_prefill_qkv::r4_prefill_kv::attention::qualification::reference_dump(stream, &format!("position-{pos}-output-projection"), &oa, "f32")?;
        // The MoE-input witness's first component: the `o_proj` row **before** the residual
        // add. Read back behind the projection kernel (the copy runs on another stream) so
        // the row is the projection's own output, not a pre-launch sentinel.
        if self.body_obs {
            sync_kernel_writes(stream, "the layer-body attention-projection sub-observation")?;
            self.body_obs_attention_proj = Some(self.read_f32_row(
                &oa,
                hidden,
                "layer-body attention-projection sub-observation",
            )?);
        }
        if !bf16_residual {
            let h2 = self.hidden.as_mut().ok_or_else(|| {
                Error::new(
                    "forward-device: the o_proj residual add has no running hidden state",
                )
            })?;
            elementwise::add_in_place_device(stream, h2, &oa, hidden as usize).map_err(kernel)?;
        }
        #[cfg(all(test, target_os = "linux"))]
        r4_prefill_qkv::r4_prefill_kv::attention::qualification::reference_dump(stream, &format!("position-{pos}-hidden-after-attention"), &self.hidden_view()?, "f32")?;
        // The body-face sub-observation (layer-78 MTP witness only; off by default): the
        // running hidden after the `o_proj` residual add is the attention op's output
        // including its residual. The copy runs on the calling thread's per-thread default
        // stream while the add ran on `stream`, so it must be ordered behind that kernel
        // first, or the row read back can be the pre-add contents (the stale-read
        // lesson, and the enorm probe's `fence_order=pre_readback` rule).
        if self.body_obs {
            sync_kernel_writes(stream, "the layer-body attention sub-observation")?;
            self.body_obs_attention = Some(self.read_hidden_row()?);
        }

        // The hand-off witness's attention row: the running hidden after the `o_proj`
        // residual add is this layer's attention output *including* its residual, so a
        // non-finite row here means the attention half (or the row that arrived) already
        // carried it, and a finite row here with a non-finite normed row next pins the
        // post-attention norm itself.
        if handoff_here {
            let h2 = self.hidden_view()?;
            let fields =
                self.handoff_row_witness(&h2, hidden, stream, "", "the hand-off attention row");
            let fence = self.window_wait_witness(layer);
            self.handoff_lines.push(format!(
                "glm53f-e2e-l4 detail layer={layer} role=attn_out width={hidden} epoch={} \
                 {fields} {fence} judge=none",
                self.layer_epoch
            ));
        }

        // step 18: post_attention_layernorm
        let mut h3 = self.r3_temp(stream, "h3", hidden as usize * 4)?;
        let mut h3_bf16 = None;
        // The write sentinel: the row the router consumes is fresh device memory, and the
        // difference between "the norm wrote garbage" and "the norm never wrote it" is
        // invisible in the values alone (both read as arbitrary bits). A finite sentinel
        // fill before the kernel makes that difference observable, and it cannot fake a
        // numeric failure because it is finite.
        let mut sentinel_filled = false;
        if handoff_here
            && elementwise::fill_f32_device(stream, &mut h3, HANDOFF_SENTINEL, hidden as usize)
                .is_ok()
        {
            sentinel_filled = true;
        }
        let w = self.norm_weight_f32(layer, "post_attention_layernorm.weight", hidden)?;
        let h2 = self.hidden_view()?;
        if let Some(norm) = self.r5_bf16_residual() {
            if self.r6_bf16_mlp_input {
                h3_bf16 = Some(norm.after_attention_bf16(stream, layer, 1)?);
            } else if self.r5_bf16_direct {
                norm.after_attention_direct(stream, layer, 1, &mut h3)?;
            } else {
                norm.after_attention(stream, layer, 1, &oa, &mut h3)?;
            }
        } else {
            norm::rms_norm_device(stream, &h2, &w, &mut h3, 1, hidden, self.cfg.eps).map_err(kernel)?;
        }
        // The operand witness: digest the widened f32 weight bytes the kernel just read.
        // The host leg widens the same checkpoint row; a dtype/widening mismatch names
        // itself here instead of surfacing as an unexplained `moe_input` residue. The read
        // is after the launch on purpose: it keeps the weight binding adjacent to the call
        // site (the source-scan gate) and the input buffer is not written by the kernel.
        if self.body_obs {
            let mut raw = vec![0u8; hidden as usize * 4];
            w.read(0, &mut raw).map_err(|e| {
                Error::new(format!(
                    "forward-device: the post-attention norm weight readback failed: {e}"
                ))
            })?;
            self.body_obs_norm_weight = Some(
                raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            );
        }

        // The hand-off witness's decisive row: the post-attention normed row is the exact
        // row the router reads, so its non-finite count is the router's input defect, and
        // `written=yes` says this layer's own norm kernel produced it. The row also carries
        // the window fence the stage took and -- for the witness layer -- whether the
        // streamed window still holds the bytes the copy was handed.
        if handoff_here {
            let fields = self.handoff_row_witness(
                &h3,
                hidden,
                stream,
                "",
                "the hand-off post-attention normed row",
            );
            let weight = self.handoff_row_witness(
                &w,
                hidden,
                stream,
                "norm_weight_",
                "the hand-off post-attention norm weight",
            );
            let written = if !sentinel_filled {
                "unchecked".to_string()
            } else {
                let mut raw = vec![0u8; hidden as usize * 4];
                match h3.read(0, &mut raw) {
                    Ok(()) => {
                        let left = raw
                            .chunks_exact(4)
                            .filter(|c| {
                                f32::from_le_bytes([c[0], c[1], c[2], c[3]]) == HANDOFF_SENTINEL
                            })
                            .count();
                        if left == 0 {
                            "yes".to_string()
                        } else {
                            format!("no(sentinel_left={left})")
                        }
                    }
                    Err(e) => format!("unchecked(read-failed: {e})"),
                }
            };
            let fence = self.window_wait_witness(layer);
            let stage = self.stage_integrity_witness(layer, stream);
            self.handoff_lines.push(format!(
                "glm53f-e2e-l4 detail layer={layer} role=post_attention_norm width={hidden} \
                 epoch={} {fields} written={written} {weight} {fence} {stage} judge=none",
                self.layer_epoch
            ));
        }

        // The body-face sub-observation's MoE input: the post-attention RMSNorm's output is
        // the exact row the router and both expert families consume, so the MoE bisect can
        // tell "the wrong input reached the MLP half" from "the MLP half's own arithmetic
        // is wrong". Read back behind the norm kernel (same ordering rule as every other
        // mid-body readback: the copy is on another stream).
        if self.body_obs {
            sync_kernel_writes(stream, "the layer-body MoE input sub-observation")?;
            self.body_obs_moe_input =
                Some(self.read_f32_row(&h3, hidden, "layer-body MoE input sub-observation")?);
        }

        // step 19: mlp_routed_or_dense
        // A dense layer runs the resident SwiGLU; a sparse layer routes, reads the selected
        // expert ids/weights back, evaluates them from the streamed layer arena and adds the
        // shared expert (the host twin's `moe_mlp`).

        if self.r4_layer_graph_config.is_some() && layer==3 {
            self.prepare_r4_layer_graph(stream)?;
            self.r4_layer_graph.as_ref().expect("actual prepared graph owner").begin(stream,pos,&h3)?;
        }
        let mlp_output = if self.r6_mlp_output.is_some() && layer >= 3
            && self.r5_native_moe.as_ref().is_some_and(|moe| !moe.expects_extend()) {
            self.r6_mlp_contribution(
                stream, layer, h3_bf16.as_ref()
                    .ok_or_else(|| Error::new("BF16 MLP output requires BF16 norm input"))?,
            )?;
            None
        } else {
            let y = self.mlp_device(stream, layer, h3_bf16.as_ref().unwrap_or(&h3), src, h3_bf16.is_some())?;
            if self.r4_graph_deferred_tail(layer) {
                self.r4_graph_copy_routed(stream,&y)?;
                return self.r4_graph_retire_return(stream,layer,y);
            }


            // The body-face sub-observation, second half: the MLP half's own output before its
            // residual add, read back behind the kernel that wrote it (same ordering rule as
            // the attention row above).
            if self.body_obs {
                sync_kernel_writes(stream, "the layer-body MLP sub-observation")?;
                let mut raw = vec![0u8; hidden as usize * 4];
                y.read(0, &mut raw).map_err(|e| {
                    Error::new(format!(
                        "forward-device: the layer-body MLP sub-observation readback failed: {e}"
                    ))
                })?;
                self.body_obs_moe = Some(
                    raw.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                );
            }

            // step 20: mlp_residual
            // The layer output is `h2 + y`, written back into the running hidden state so the
            // next layer reads it as its input.
            if bf16_residual {
                let norm = self.r5_native_qkv_norm.as_ref().expect("cold BF16 residual owner");
                norm.save_contribution(stream, 1, &y)?;
                if self.per_layer_observation() {
                    let mut retained = self.hidden_view()?;
                    norm.materialize(stream, 1, &mut retained, &mut h1)?;
                }
            } else {
                    let h4 = self.hidden.as_mut().ok_or_else(|| {
                        Error::new("forward-device: the MLP residual add has no running hidden state")
                    })?;
                    elementwise::add_in_place_device(stream, h4, &y, hidden as usize).map_err(kernel)?;
            }

            Some(y)
        };

        // The body-face sub-observation, third piece: the indexer's published top-k row.
        // The set travels in the forward's carry buffer, so it is read from exactly the
        // buffer the sparse attention step consumed, behind an ordering fence, and is the
        // fixed width `k_sel` (`min(index_topk, key_len)`, the D6 constant), never a
        // host-guessed length.
        if self.body_obs {
            if let Some((_, carry)) = self.index_carry.as_ref() {
                sync_kernel_writes(stream, "the layer-body index sub-observation")?;
                let mut raw = vec![0u8; k_sel as usize * 4];
                carry.read(0, &mut raw).map_err(|e| {
                    Error::new(format!(
                        "forward-device: the layer-body index sub-observation readback failed: {e}"
                    ))
                })?;
                self.body_obs_index = Some(
                    raw.chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                );
            }
        }

        if let Some(output) = mlp_output {
            self.r4_graph_retire_return(stream,layer,output)?;
        }
        // All twenty steps ran for this layer. The trunk chain is complete, so there is no
        // refusal here; the caller's per-layer drift observation is what localises a
        // numerical divergence once the pass reaches the head.
        Ok(())
    }

    /// The wired head chain of the eager pass: the last prompt token's
    /// embedding row (BF16, from the resident `model.embed_tokens.weight` arena view) ->
    /// the final `model.norm` RMSNorm -> `lm_head` BF16 GEMV -> the retained device logits
    /// buffer.
    ///
    /// The head input is the embedding-derived hidden state (the trunk's residual, once the
    /// trunk chain is complete). The trunk body refuses by name at its first unwired step
    /// ([`EagerForwardDevice::compute_layer`]), so a full `ComputeMode::Device` pass cannot
    /// print a `top1`; `ComputeMode::HeadOnly` reaches this function with the trunk skipped
    /// and the skip declared in its reason.
    fn compute_head(&mut self, stream: &Stream) -> Result<()> {
        let head_started=self.r4_route_producer.as_ref().and_then(crate::r4_route_producer::Producer::start_host_observation);
        if glm53f_kernels::is_stub_build() {
            return Err(requires_cuda("the device head chain"));
        }
        self.ensure_hidden(stream)?;
        let width = head_hidden_width(&self.shapes)?;
        let hidden = self.hidden_view()?;
        let global = self
            .plan
            .layers
            .iter()
            .find(|l| l.layer == GLOBAL_LAYER)
            .cloned()
            .ok_or_else(|| {
                Error::new(
                    "forward-device: the plan has no global layer entry, so the embedding / \
                     model.norm / lm_head resident slots are missing",
                )
            })?;
        let final_norm = self
            .find_slot(&global, "model.norm.weight")
            .cloned()
            .ok_or_else(|| {
                Error::new(
                    "forward-device: model.norm.weight is not in the resident set; the final norm \
                     step has no device source",
                )
            })?;
        let lm = self
            .find_slot(&global, "lm_head.weight")
            .cloned()
            .ok_or_else(|| {
                Error::new(
                    "forward-device: lm_head.weight is not in the resident set; the head step has \
                     no device source",
                )
            })?;
        let lm_shape = self.shapes.get(&lm.name).ok_or_else(|| {
            Error::new(format!("forward-device: no shape for {}", lm.name))
        })?;
        if lm_shape.in_dim != width {
            return Err(Error::new(format!(
                "forward-device: lm_head in_dim {} does not match the hidden width {width}",
                lm_shape.in_dim
            )));
        }

        // 1. Final `model.norm` RMSNorm on the device. The checkpoint stores the norm
        // weight BF16; the entry needs `width` f32 values, so the arena bytes are widened
        // on the host (the same route as the trunk norms, cached by slot name).
        let mut normed = self.fixed_head_or_original_alloc(stream,crate::r4_attention_rope_frame::fixed_head::Field::Norm,width as usize*4)?;
        if let Some(norm) = self.r5_bf16_residual() {
            let mut retained = hidden;
            norm.materialize(stream, 1, &mut retained, &mut normed)?;
            norm.final_norm(stream, 1)?;
            norm.final_row(stream, 1, 0, &mut normed)?;
        } else {
            let norm_w = self.cached_norm_weight_f32(final_norm, width)?;
            norm::rms_norm_device(stream, &hidden, &norm_w, &mut normed, 1, width, self.cfg.eps)
                .map_err(kernel)?;
        }

        // 2. `lm_head` BF16 GEMV -> the device logits buffer the E8 line fingerprints.
        let head_w = self.resident.view(&lm);
        let fixed_head=self.r4_attention_rope_frame.as_ref().is_some_and(|f|f.fixed_head_enabled());
        if fixed_head {drop(self.logits.take());}
        let mut out = self.fixed_head_or_original_alloc(stream,crate::r4_attention_rope_frame::fixed_head::Field::Logits,lm_shape.out_dim as usize*4)?;
        self.r5_head_matmul(stream, &head_w, &normed, &mut out, (lm_shape.in_dim, lm_shape.out_dim))?;

        self.launch_r5_device_greedy(stream, &out, lm_shape.out_dim)?;
        self.logits = Some(out);
        self.logits_rows = lm_shape.out_dim;
        // Preserve the original final local retirement before recording wall time.
        drop(normed);
        if let Some(producer)=self.r4_route_producer.as_mut(){producer.observe_head(head_started);}
        Ok(())
    }

    fn fixed_head_or_original_alloc(&self,stream:&Stream,field:crate::r4_attention_rope_frame::fixed_head::Field,bytes:usize)->Result<DeviceBuf> {
        if CaptureGuard::active() {
            use crate::r4_attention_rope_frame::fixed_head::Field;
            let io = self.r5_graph_io.as_ref().ok_or_else(|| Error::new("native graph head requires fixed I/O"))?;
            let buffer = match field {
                Field::Norm => &io.norm,
                Field::Logits => &io.logits,
                _ => return Err(Error::new("native graph head requested an unsupported I/O role")),
            };
            if buffer.bytes() != bytes {
                return Err(Error::new("native graph head changed its fixed I/O extent"));
            }
            return Ok(DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), bytes));
        }
        if let Some(frame)=self.r4_attention_rope_frame.as_ref().filter(|f|f.fixed_head_enabled()) {
            let position=self.kv.as_ref().ok_or_else(||Error::new("fixed head lost its actual KV owner"))?.position;
            // This engine retains Frame while the caller holds its actual stream guard.
            // All readers remain on the original pass stream and the owned exit drains it.
            unsafe{frame.fixed_head_view(stream,field,self.forward_id,position,bytes)}
        } else {DeviceBuf::alloc(bytes).map_err(host_error)}
    }

    /// Build the running hidden state from the last prompt token's embedding row, once.
    ///
    /// The embedding row is BF16 in the resident table; it is read as one row, widened to
    /// f32 on the host (`dequant::bf16_to_f32`, the scalar twin, not a device entry) and
    /// uploaded into the hidden buffer the trunk then reads and writes layer by layer. The
    /// embedding is the trunk's true input, so this is not a "fresh buffer" stand-in.
    fn ensure_hidden(&mut self, stream: &Stream) -> Result<()> {
        if glm53f_kernels::is_stub_build() {
            return Err(requires_cuda("the device embedding step"));
        }
        if self.r5_feedback_step {
            if self.hidden.is_some() {
                return Ok(());
            }
            let width = head_hidden_width(&self.shapes)?;
            let table = self.resident_view(GLOBAL_LAYER, "embed_tokens.weight")?;
            let mut hidden = if CaptureGuard::active() {
                let io = self.r5_graph_io.as_ref().ok_or_else(|| Error::new("native graph feedback requires fixed I/O"))?;
                if io.hidden.bytes() != width as usize * 4 {
                    return Err(Error::new("native graph feedback changed its fixed I/O extent"));
                }
                DeviceBuf::from_dev_ptr(io.hidden.ptr().cast_mut(), io.hidden.bytes())
            } else {
                DeviceBuf::alloc(width as usize * 4).map_err(host_error)?
            };
            self.r5_greedy.as_ref().expect("admitted device feedback workspace")
                .embed(stream, &table, &mut hidden, width).map_err(kernel)?;
            self.hidden = Some(hidden);
            self.embedded_token = None;
            return Ok(());
        }
        // The staged token wins over the configured prompt: a multi-token prompt walks one
        // staged decode step per position (`stage_prompt_position`), and each step embeds
        // its own token. Only a pass with no staged token falls back to the last
        // `cfg.prompt_ids` entry (the single-step default).
        let token = match self.pending_token {
            Some(token) => token,
            None => *self.cfg.prompt_ids.last().ok_or_else(|| {
                Error::new(
                    "forward-device: the head chain has no prompt token (cfg.prompt_ids is empty); \
                     refusing rather than embedding token 0",
                )
            })?,
        };
        if self.hidden.is_some() && self.embedded_token == Some(token) {
            return Ok(());
        }
        let width = head_hidden_width(&self.shapes)?;
        let global = self
            .plan
            .layers
            .iter()
            .find(|l| l.layer == GLOBAL_LAYER)
            .cloned()
            .ok_or_else(|| {
                Error::new(
                    "forward-device: the plan has no global layer entry, so the embedding / \
                     model.norm / lm_head resident slots are missing",
                )
            })?;
        let embed = self
            .find_slot(&global, "embed_tokens.weight")
            .cloned()
            .ok_or_else(|| {
                Error::new(
                    "forward-device: model.embed_tokens.weight is not in the resident set; the \
                     embedding step has no device source",
                )
            })?;
        let table = self.resident.view(&embed);
        let row_bytes = width as usize * 2;
        let off = token as usize * row_bytes;
        if off + row_bytes > table.bytes() {
            return Err(Error::new(format!(
                "forward-device: prompt token {token} is outside the resident embedding table \
                 ({} bytes / {row_bytes} per row)",
                table.bytes()
            )));
        }
        let mut raw = vec![0u8; row_bytes];
        table.read(off, &mut raw).map_err(|e| {
            Error::new(format!(
                "forward-device: the embedding row read failed: {e}"
            ))
        })?;
        let mut hidden = self.fixed_head_or_original_alloc(stream,crate::r4_attention_rope_frame::fixed_head::Field::Hidden,width as usize*4)?;
        let row: Vec<u8> = raw
            .chunks_exact(2)
            .flat_map(|c| dequant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).to_le_bytes())
            .collect();
        hidden.write(0, &row).map_err(|e| {
            if self.r4_attention_rope_frame.as_ref().is_some_and(|f|f.fixed_head_enabled()) {
                eprintln!("fixed hidden original PTDS upload completion unknown: {e}; abort with row and actual owners alive");
                std::process::abort();
            }
            Error::new(format!(
                "forward-device: the embedding row upload failed: {e}"
            ))
        })?;
        self.hidden = Some(hidden);
        self.embedded_token = Some(token);
        Ok(())
    }

    /// The cached head-chain hidden state (`None` until the embedding step ran).
    pub fn hidden(&self) -> Option<&DeviceBuf> {
        self.hidden.as_ref()
    }

    /// Record one layer-drift observation (observation only; no threshold is applied).
    pub fn record_layer_drift(&mut self, drift: LayerDrift) {
        self.drifts.push(drift);
    }

    /// The per-layer drift lines recorded by the last pass, in layer order.
    pub fn drift_lines(&self) -> Vec<String> {
        self.drifts.iter().map(LayerDrift::line).collect()
    }

    /// The per-layer drift observations recorded this pass (observation only).
    pub fn drifts(&self) -> &[LayerDrift] {
        &self.drifts
    }

    /// Record the device-only magnitude line for a layer whose host twin row is not
    /// available in this process.
    pub fn record_layer_amax(&mut self, layer: u16, device_amax: f32, host_amax: Option<f32>) {
        self.amax_lines
            .push(layer_amax_line(layer, device_amax, host_amax));
    }

    /// The device-only magnitude observation lines of the last pass.
    pub fn amax_lines(&self) -> &[String] {
        &self.amax_lines
    }

    /// The per-layer upload breakdown (the sibling
    /// passed does not mean 1 block passes" lesson): one compact line per trunk layer plus
    /// an explicit total, so a single layer's bytes can never hide inside a sum. `window_bytes`
    /// is that layer's streamed (expert) upload, `resident_bytes` its non-expert share of the
    /// resident set, `accounting_bytes` the plan's total for the layer.
    pub fn layer_upload_lines(&self) -> Vec<String> {
        let resident_of = |layer: u16| -> u64 {
            self.plan
                .layers
                .iter()
                .find(|l| l.layer == layer)
                .map(|l| l.resident.iter().map(|s| s.len as u64).sum())
                .unwrap_or(0)
        };
        let mut out: Vec<String> = self
            .trace
            .iter()
            .map(|t| {
                format!(
                    "glm53f-layer-upload detail layer={} slots={} window_bytes={} \
                     resident_bytes={} accounting_bytes={} judge=none",
                    t.layer,
                    t.slots,
                    t.window_bytes,
                    resident_of(t.layer),
                    t.accounting_bytes,
                )
            })
            .collect();
        let window_total: u64 = self.trace.iter().map(|t| t.window_bytes).sum();
        let resident_total: u64 = self.trace.iter().map(|t| resident_of(t.layer)).sum();
        out.push(format!(
            "glm53f-layer-upload total layers={} window_bytes={} resident_bytes={} judge=none",
            self.trace.len(),
            window_total,
            resident_total,
        ));
        out
    }

    fn find_slot<'a>(&self, layer: &'a LayerPlan, needle: &str) -> Option<&'a TensorSlot> {
        layer.resident.iter().find(|s| s.name.ends_with(needle))
    }
}

/// The largest single transfer, which sets the staging ring slot size.
fn ring_slot_bytes(transfer: &ForwardTransferPlan) -> usize {
    transfer
        .layers
        .iter()
        .flat_map(|l| l.slots.iter())
        .map(|s| s.len)
        .max()
        .unwrap_or(SLOT_ALIGN)
        .max(SLOT_ALIGN)
}

// ---------------------------------------------------------------------------
// Sanity checks on the reuse surface
// ---------------------------------------------------------------------------

/// The reuse-surface self-check: exactly ten device entries, the grouped GEMM kind
/// is `Plain`, and the ring depth is the structural four.
pub fn check_reuse_surface() -> Result<()> {
    if DEVICE_ENTRIES.len() != 10 {
        return Err(Error::new(format!(
            "forward-device: the reuse surface must be the ten device entries, got {}",
            DEVICE_ENTRIES.len()
        )));
    }
    if GROUPED_GEMM_KIND != GroupedGemmKind::Plain {
        return Err(Error::new(
            "forward-device: the expert arena is laid out for the Plain grouped GEMM; the fused \
             layout is a Phase 6 change",
        ));
    }
    if COPY_RING_DEPTH != 4 {
        return Err(Error::new(
            "forward-device: the staging ring depth is structural (four pinned slots)",
        ));
    }
    Ok(())
}

/// The EP8 routed-expert plan layer index of `layer`, or a named refusal.
///
/// `schedule` is the trunk's `(layer, carries_routed_experts)` pairs, ascending
/// and without the global ([`GLOBAL_LAYER`]) entry. A layer that is absent from
/// the schedule, or present with no routed expert, is a named refusal: the
/// sharded step must never run there, so no `model.layers.<l>.mlp.experts.*`
/// tensor name is ever built for it. The index of a routed layer is the count of
/// routed layers strictly below it -- the sparse-layer ordinal the owner/wire
/// plan expects. (The ordinal indexes the `EP8_LAYERS`-long owner table; the
/// checkpoint's own trunk layer id is a different number and is what the
/// owned-only compute uses for tensor names.)
pub fn ep8_layer_index(schedule: &[(u16, bool)], layer: u16) -> Result<u32> {
    let carries = schedule
        .iter()
        .find(|(l, _)| *l == layer)
        .map(|(_, routed)| *routed)
        .ok_or_else(|| {
            Error::new(format!(
                "forward-device: layer {layer} is not in the trunk schedule, so it has no EP8 plan \
                 layer and the sharded step must not run there"
            ))
        })?;
    if !carries {
        return Err(Error::new(format!(
            "forward-device: layer {layer} is dense and carries no routed expert, so it has no \
             EP8 plan layer"
        )));
    }
    let idx = schedule
        .iter()
        .filter(|(l, routed)| *l < layer && *routed)
        .count() as u32;
    if idx >= EP8_LAYERS {
        return Err(Error::new(format!(
            "forward-device: trunk layer {layer} maps to EP8 plan layer {idx}, outside the plan's \
             {EP8_LAYERS} routed-expert layers"
        )));
    }
    Ok(idx)
}

#[cfg(test)]
mod r4_observation_tests {
    use super::validate_r4_observation_policy;
    #[test]
    fn omission_never_hides_an_explicit_numeric_diagnostic() {
        validate_r4_observation_policy(false, true, true, true, true).unwrap();
        validate_r4_observation_policy(true, false, false, false, false).unwrap();
        for flags in [[true, false, false, false], [false, true, false, false],
                      [false, false, true, false], [false, false, false, true]] {
            assert!(validate_r4_observation_policy(true, flags[0], flags[1], flags[2], flags[3]).is_err());
        }
    }
}

// The first matrix component precedes the separately gated KV and MoE consumer.
#[allow(dead_code)]
#[path = "r4_prefill_qkv.rs"]
mod r4_prefill_qkv;

#[cfg(all(test, glm53f_internal))]
#[path = "r4_dense_device_qualification.rs"]
mod r4_dense_device_qualification;

#[cfg(all(test, glm53f_internal))]
#[path = "r4_dense_layer_qualification.rs"]
mod r4_dense_layer_qualification;

#[cfg(all(test, target_os = "linux"))]
#[path = "r4_dense3_device_qualification.rs"]
mod r4_dense3_device_qualification;

#[cfg(all(test, target_os = "linux"))]
#[path = "r4_prefill_qkv_qualification.rs"]
mod r4_prefill_qkv_qualification;

#[path = "r4_device_history.rs"]
mod r4_device_history;

#[path = "r4_prefill_trunk.rs"]
mod r4_prefill_trunk;
pub use r4_prefill_trunk::Output as R4PrefillOutput;

#[path="r4_layer_graph_integration.rs"]
mod r4_layer_graph_integration;

#[path="r4_layer_graph_kv_observation.rs"]
mod r4_layer_graph_kv_observation;
