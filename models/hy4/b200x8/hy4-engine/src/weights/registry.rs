//! The Hy4 checkpoint key registry.
//!
//! Maps a tensor name to the role the loader must give it. The authority is the
//! tensor name plus the presence of a `.weight_scale` sibling (Hy4's config has no
//! `modules_to_not_convert` table; its quantization targets and ignore list are pinned
//! with the config's sha256 by `crate::hy4_contract`).
//!
//! Shape of the checkpoint, from the official `model.safetensors.index.json`
//! (121 030 entries; 120 251 of the text model = 60 961 weights + 59 290 block scales;
//! 649 `vit.*` and 130 `model.dfly_layers.*` entries are skipped families):
//!
//! | role | checkpoint | served | count |
//! | -- | -- | -- | --: |
//! | routed experts (`mlp.experts.N.{gate,up,down}_proj`, layers 1..=77) | FP8 + scale | FP8 | 59 136 |
//! | `self_attn.{o_proj,linear_gate}`, layers 1..=77 | FP8 + scale | FP8 | 154 |
//! | `q_a`, `q_b`, `kv_a` (all layers), layer 0's `o_proj` and `linear_gate`, dense MLP (layer 0) | BF16 | FP8 cast at load, or BF16 by the revert table | 239 |
//! | `mlp.shared_experts.*` (layers 1..=77) | BF16 | FP8 cast at load, or BF16 by the revert table | 231 |
//! | indexer `wq_b`, `wk` (21 layers) | BF16 | FP8 cast at load, or BF16 by the revert table | 42 |
//! | `kv_b_proj` | BF16 | BF16 (absorbed bmm) | 78 |
//! | norms, router weight and bias, indexer `weights_proj`, embedding, LM head | BF16 / F32 | as stored | 533 |
//! | iHC `hc_{attn,mlp}_layer.hc_pre.*` (468), `model.hc_head.*` (3), sinks (78) | F32 | F32 | 549 |
//!
//! The cast is decided here ([`TensorRole::cast_at_load`]) and performed by
//! `weights::cast`. The revert table [`BF16_REVERT`] names the BF16 linears served at the
//! checkpoint's BF16 instead ([`TensorRole::Bf16Linear`], [`TensorRole::Bf16Indexer`],
//! [`TensorRole::Bf16SharedExpert`]): the capacity path runs those projections through DeepGEMM's
//! BF16 GEMM, so neither the weight nor the activation is rounded to FP8. As shipped, the table
//! holds the shared experts' 231 (gate, up and down on layers 1 to 77): 281 casts remain.
//!
//! A process serves one of two compiled-in tables ([`RevertSet`]): [`BF16_REVERT`] by default, or
//! [`BF16_REVERT_ATTENTION_INPUTS`] (hy4-serve `[scheduler] bf16_attention_inputs = true`: layer 0's
//! ten BF16 linears and its indexer, and q_a, kv_a and q_b on every layer besides the shared
//! experts; 472 served at BF16, 40 casts). A worker picks it once at start-up, before its first
//! tensor is classified ([`select_revert_set`]); [`classify`], [`served_bf16`], [`reverted`] and the
//! dense owner's BF16 banks read the process's set ([`active_revert_set`]). Every number derived
//! from a table is a compile-time constant per set (the `_in` functions and [`RevertSet`]'s
//! methods); the launcher sizes a launch from the set its configuration names, never from the
//! process's.

use super::safetensors::Dtype;

/// Which projection of a dense attention or MLP block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearProj {
    QA,
    QB,
    KvA,
    KvB,
    O,
    /// `self_attn.linear_gate`: the attention output gate (6144 -> 16384).
    Gate,
    /// Dense (layer 0) MLP.
    DenseMlpGate,
    DenseMlpUp,
    DenseMlpDown,
}

/// Which projection of the DSA (lightning) indexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexerProj {
    /// FP8, and *not* fused with `weights_proj` in this engine.
    Wk,
    /// FP8.
    WqB,
}

/// Which projection of a routed or shared expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertProj {
    Gate,
    Up,
    Down,
}

/// Which normalization a BF16 norm weight (or bias) belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    Input,
    PostAttention,
    Qa,
    Kva,
    IndexerKNorm,
    /// `model.norm.weight`, applied before the LM head.
    Final,
}

/// The four MTP-only tensors of layer 78.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpKind {
    EhProj,
    Enorm,
    Hnorm,
    SharedHeadNorm,
}

/// Which iHC pre set of a layer (`hc_attn_layer` before attention, `hc_mlp_layer`
/// before the MLP).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IhcPart {
    Attn,
    Mlp,
}

/// Which tensor of an iHC set (`hc_fn`, `hc_base`, `hc_scale`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IhcField {
    Fn,
    Base,
    Scale,
}

/// What the loader must do with one tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorRole {
    /// Block-FP8 dense/attention projection (kept FP8 on the device).
    Fp8Linear { layer: u16, proj: LinearProj },
    /// Block-FP8 indexer projection.
    Fp8Indexer { layer: u16, proj: IndexerProj },
    /// A dense/attention projection the checkpoint ships in BF16 and the revert table
    /// ([`BF16_REVERT`]) serves at that BF16 (no cast, no block scale): `q_a`, `kv_a`, `q_b`, layer
    /// 0's `o_proj` and `linear_gate`, the dense MLP's `gate`, `up` and `down`. `kv_b_proj` keeps
    /// [`TensorRole::Fp8Linear`]'s BF16 rule.
    Bf16Linear { layer: u16, proj: LinearProj },
    /// An indexer projection (`wq_b`, `wk`) the revert table serves at the checkpoint's BF16 (no cast,
    /// no block scale), in the RoPE-permuted layout every indexer projection has.
    Bf16Indexer { layer: u16, proj: IndexerProj },
    /// A shared-expert projection the revert table serves at the checkpoint's BF16 (no cast, no
    /// block scale).
    Bf16SharedExpert { layer: u16, proj: ExpertProj },
    /// Block-FP8 routed expert projection.
    Fp8Expert {
        layer: u16,
        expert: u16,
        proj: ExpertProj,
    },
    /// Block-FP8 shared-expert projection.
    Fp8SharedExpert { layer: u16, proj: ExpertProj },
    /// BF16 normalization (optionally a bias).
    Bf16Norm {
        layer: Option<u16>,
        kind: NormKind,
    },
    /// BF16 `indexer.weights_proj`; stays high precision (the checkpoint stores
    /// BF16, the indexer widens it).
    Bf16IndexerWeightsProj { layer: u16 },
    /// BF16 router weight (`mlp.gate.weight`).
    Bf16RouterWeight { layer: u16 },
    /// F32 router correction bias (`mlp.gate.e_score_correction_bias`).
    Fp32RouterBias { layer: u16 },
    /// One of the four MTP artifacts (the derived line's; Hy4's checkpoint has none,
    /// the rule stays for the P5 reference).
    Bf16MtpArtifact { kind: MtpKind },
    /// F32 iHC pre-set tensor of one layer.
    Fp32Ihc {
        layer: u16,
        part: IhcPart,
        field: IhcField,
    },
    /// F32 `model.hc_head.*` tensor (the iHC head before the final norm).
    Fp32IhcHead { field: IhcField },
    /// F32 `self_attn.learnable_sink_param` (the attention sinks).
    Fp32AttentionSink { layer: u16 },
    Embedding,
    LmHead,
    /// A name no rule covers; the loader refuses it unless explicitly allowed.
    Unknown(String),
}

impl TensorRole {
    /// True for every role the device consumes as block FP8: the checkpoint's FP8
    /// weights and the BF16 ones cast at load ([`Self::cast_at_load`]). `kv_b_proj`
    /// is BF16 in Hy4's checkpoint and stays BF16 (the absorbed bmm).
    pub fn is_fp8(&self) -> bool {
        match self {
            TensorRole::Fp8Linear { proj, .. } => *proj != LinearProj::KvB,
            TensorRole::Fp8Indexer { .. }
            | TensorRole::Fp8Expert { .. }
            | TensorRole::Fp8SharedExpert { .. } => true,
            _ => false,
        }
    }

    /// True for every role that carries a `.weight_scale` sibling in the checkpoint
    /// (its checkpoint dtype is F8E4M3).
    pub fn carries_block_scale(&self) -> bool {
        self.expected_dtype() == Some(Dtype::F8E4M3)
    }

    /// True for a role the device consumes as FP8 that Hy4's checkpoint stores in BF16:
    /// the loader casts it at load (gate 2's decision table).
    pub fn cast_at_load(&self) -> bool {
        self.is_fp8() && !self.carries_block_scale()
    }

    /// True for the one role that is streamed layer by layer instead of staying
    /// resident: the routed experts.
    ///
    /// This is the **single** source of truth for the resident/streamed axis
    /// (review finding F8): [`crate::Model::budget_with_capacity`] and
    /// [`crate::resident::ResidencyPlan`] both call it. A second hand-written
    /// rule would let the two drift apart in bytes while every count still looked
    /// plausible - exactly the failure mode the independent review rejected.
    pub fn is_streamed(&self) -> bool {
        matches!(self, TensorRole::Fp8Expert { .. })
    }

    /// The layer this tensor belongs to (`None` for globals).
    pub fn layer(&self) -> Option<u16> {
        match self {
            TensorRole::Fp8Linear { layer, .. }
            | TensorRole::Fp8Indexer { layer, .. }
            | TensorRole::Bf16Linear { layer, .. }
            | TensorRole::Bf16Indexer { layer, .. }
            | TensorRole::Bf16SharedExpert { layer, .. }
            | TensorRole::Fp8Expert { layer, .. }
            | TensorRole::Fp8SharedExpert { layer, .. }
            | TensorRole::Bf16IndexerWeightsProj { layer }
            | TensorRole::Bf16RouterWeight { layer }
            | TensorRole::Fp32RouterBias { layer }
            | TensorRole::Fp32Ihc { layer, .. }
            | TensorRole::Fp32AttentionSink { layer } => Some(*layer),
            TensorRole::Bf16Norm { layer, .. } => *layer,
            _ => None,
        }
    }

    /// Short stable label used in plan summaries and lane logs.
    pub fn label(&self) -> &'static str {
        match self {
            TensorRole::Fp8Linear { proj: LinearProj::KvB, .. } => "bf16.kv_b",
            TensorRole::Fp8Linear { .. } => "fp8.linear",
            TensorRole::Fp8Indexer { .. } => "fp8.indexer",
            TensorRole::Bf16Linear { .. } => "bf16.linear",
            TensorRole::Bf16Indexer { .. } => "bf16.indexer",
            TensorRole::Bf16SharedExpert { .. } => "bf16.shared_expert",
            TensorRole::Fp8Expert { .. } => "fp8.expert",
            TensorRole::Fp8SharedExpert { .. } => "fp8.shared_expert",
            TensorRole::Bf16Norm { .. } => "bf16.norm",
            TensorRole::Bf16IndexerWeightsProj { .. } => "bf16.indexer.weights_proj",
            TensorRole::Bf16RouterWeight { .. } => "bf16.router",
            TensorRole::Fp32RouterBias { .. } => "f32.router_bias",
            TensorRole::Bf16MtpArtifact { .. } => "bf16.mtp",
            TensorRole::Fp32Ihc { .. } => "f32.hc",
            TensorRole::Fp32IhcHead { .. } => "f32.hc_head",
            TensorRole::Fp32AttentionSink { .. } => "f32.sink",
            TensorRole::Embedding => "bf16.embed",
            TensorRole::LmHead => "bf16.lm_head",
            TensorRole::Unknown(_) => "unknown",
        }
    }

    /// The dtype Hy4's checkpoint declares for this role, or `None` for a name no rule
    /// covers. A role cast at load ([`Self::cast_at_load`]) is declared BF16 and served
    /// as FP8; the plan entry records both.
    ///
    /// The role is decided from the tensor **name** plus the presence of a block
    /// scale, so the checkpoint's own declared dtype has to agree with it. The
    /// disagreement is not a rounding difference: the widening path reads the
    /// declared bytes at the role's element width, so a full-precision (`F32`)
    /// router row read as BF16 pairs the two halves of every f32 value, and those
    /// pairs land on BF16 NaN patterns. That is exactly the "gate weight is NaN"
    /// refusal at use time, which is why [`crate::weights::plan::build_plan`]
    /// refuses the mismatch by name before a single byte is read: nothing here
    /// reinterprets a declared dtype.
    pub fn expected_dtype(&self) -> Option<Dtype> {
        match self {
            // Hy4 quantizes self_attn.{o_proj, linear_gate} on layers 1..=77 and the routed
            // experts; the config's ignore list keeps layer 0's self_attn in BF16.
            TensorRole::Fp8Linear {
                layer,
                proj: LinearProj::O | LinearProj::Gate,
            } if *layer != crate::hy4_contract::UNQUANTIZED_ATTENTION_LAYER => Some(Dtype::F8E4M3),
            TensorRole::Fp8Expert { .. } => Some(Dtype::F8E4M3),
            TensorRole::Fp8Linear { .. }
            | TensorRole::Fp8Indexer { .. }
            | TensorRole::Fp8SharedExpert { .. } => Some(Dtype::BF16),
            TensorRole::Fp32Ihc { .. }
            | TensorRole::Fp32IhcHead { .. }
            | TensorRole::Fp32AttentionSink { .. } => Some(Dtype::F32),
            TensorRole::Bf16Norm { .. }
            | TensorRole::Bf16Linear { .. }
            | TensorRole::Bf16Indexer { .. }
            | TensorRole::Bf16SharedExpert { .. }
            | TensorRole::Bf16IndexerWeightsProj { .. }
            | TensorRole::Bf16RouterWeight { .. }
            | TensorRole::Bf16MtpArtifact { .. }
            | TensorRole::Embedding
            | TensorRole::LmHead => Some(Dtype::BF16),
            TensorRole::Fp32RouterBias { .. } => Some(Dtype::F32),
            TensorRole::Unknown(_) => None,
        }
    }

    /// Whether the checkpoint's declared dtype is one this role can actually consume.
    ///
    /// [`Self::expected_dtype`] is what the official checkpoint declares and what the
    /// plan will report; this predicate is the admission rule. The two differ in
    /// exactly one place: a norm weight may be stored at full precision, because
    /// `forward_device::cached_norm_weight_f32` has an explicit f32 branch (it checks
    /// the slot length and either widens the BF16 bytes or takes the arena view as the
    /// f32 weight). Every other role's consumer reads one fixed element width -- the
    /// router gate and the indexer `weights_proj` widen BF16, the router bias is read
    /// as F32, the FP8 projections are consumed as e4m3 -- so for those roles the
    /// declared dtype must be the planned one.
    pub fn accepts_declared_dtype(&self, declared: &Dtype) -> bool {
        if let Some(want) = self.expected_dtype() {
            if declared == &want {
                return true;
            }
        }
        matches!(self, TensorRole::Bf16Norm { .. }) && *declared == Dtype::F32
    }

    /// True for the small, full-precision roles the loader scans for non-finite
    /// values when it reads them.
    ///
    /// A non-finite router row (or norm weight) is a checkpoint finding, not a
    /// rounding difference: it is refused at load time with the tensor name and
    /// the element index, so the device leg can never be the first place it shows
    /// up as a NaN gate. The embedding and `lm_head` tensors are excluded on
    /// purpose -- they are ~1.9 GiB each and are not a router operand -- so the
    /// scan stays a few hundred MiB per cold start instead of a second full pass
    /// over the checkpoint.
    pub fn scans_row_finiteness(&self) -> bool {
        matches!(
            self,
            TensorRole::Bf16RouterWeight { .. }
                | TensorRole::Fp32RouterBias { .. }
                | TensorRole::Bf16Norm { .. }
                | TensorRole::Bf16IndexerWeightsProj { .. }
                | TensorRole::Fp32Ihc { .. }
                | TensorRole::Fp32IhcHead { .. }
                | TensorRole::Fp32AttentionSink { .. }
        )
    }
}

/// What a block-scale tensor's name adds to its weight's name: the Hy4 checkpoint
/// (compressed-tensors) names the scale of `X.weight` `X.weight_scale`. Build a scale
/// name only from a weight name (`{weight}{SCALE_SUFFIX}`); never recognise one by
/// this suffix alone, because 157 non-scale tensors end in `_scale` too
/// (`hc_pre.hc_scale` on every layer's two iHC sets, `model.hc_head.hc_head_scale`).
pub const SCALE_SUFFIX: &str = "_scale";

/// The full ending of a block-scale tensor's name, the only form recognised.
const SCALE_ENDING: &str = ".weight_scale";

/// True when `name` is a block-scale tensor (`X.weight_scale`) rather than a weight.
pub fn is_scale_name(name: &str) -> bool {
    name.ends_with(SCALE_ENDING)
}

/// The weight name a scale tensor belongs to (`X.weight_scale` -> `X.weight`); `None`
/// for any other name, including the iHC `hc_scale` tensors.
pub fn scale_base_name(scale_name: &str) -> Option<&str> {
    if is_scale_name(scale_name) {
        scale_name.strip_suffix(SCALE_SUFFIX)
    } else {
        None
    }
}

fn proj_from_suffix(suffix: &str) -> Option<ExpertProj> {
    match suffix {
        "gate_proj.weight" => Some(ExpertProj::Gate),
        "up_proj.weight" => Some(ExpertProj::Up),
        "down_proj.weight" => Some(ExpertProj::Down),
        _ => None,
    }
}

fn linear_from_suffix(tail: &str) -> Option<LinearProj> {
    match tail {
        "self_attn.q_a_proj.weight" => Some(LinearProj::QA),
        "self_attn.q_b_proj.weight" => Some(LinearProj::QB),
        "self_attn.kv_a_proj_with_mqa.weight" => Some(LinearProj::KvA),
        "self_attn.kv_b_proj.weight" => Some(LinearProj::KvB),
        "self_attn.o_proj.weight" => Some(LinearProj::O),
        "self_attn.linear_gate.weight" => Some(LinearProj::Gate),
        "mlp.gate_proj.weight" => Some(LinearProj::DenseMlpGate),
        "mlp.up_proj.weight" => Some(LinearProj::DenseMlpUp),
        "mlp.down_proj.weight" => Some(LinearProj::DenseMlpDown),
        _ => None,
    }
}

fn norm_from_tail(tail: &str) -> Option<NormKind> {
    match tail {
        "input_layernorm.weight" => Some(NormKind::Input),
        "post_attention_layernorm.weight" => Some(NormKind::PostAttention),
        "self_attn.q_a_layernorm.weight" => Some(NormKind::Qa),
        "self_attn.kv_a_layernorm.weight" => Some(NormKind::Kva),
        "self_attn.indexer.k_norm.weight" | "self_attn.indexer.k_norm.bias" => {
            Some(NormKind::IndexerKNorm)
        }
        _ => None,
    }
}

fn ihc_from_tail(tail: &str) -> Option<(IhcPart, IhcField)> {
    let (part, field) = tail.split_once(".hc_pre.")?;
    let part = match part {
        "hc_attn_layer" => IhcPart::Attn,
        "hc_mlp_layer" => IhcPart::Mlp,
        _ => return None,
    };
    let field = match field {
        "hc_fn" => IhcField::Fn,
        "hc_base" => IhcField::Base,
        "hc_scale" => IhcField::Scale,
        _ => return None,
    };
    Some((part, field))
}

fn classify_layer(table: &[Bf16Revert], layer: u16, tail: &str, full: &str) -> TensorRole {
    let reverted = |layer, family| reverted_in(table, layer, family);
    if let Some(proj) = linear_from_suffix(tail) {
        let fp8 = TensorRole::Fp8Linear { layer, proj };
        if fp8.cast_at_load() && linear_family(proj).is_some_and(|family| reverted(layer, family)) {
            return TensorRole::Bf16Linear { layer, proj };
        }
        return fp8;
    }
    if let Some(kind) = norm_from_tail(tail) {
        return TensorRole::Bf16Norm {
            layer: Some(layer),
            kind,
        };
    }
    let indexer = |proj| {
        if reverted(layer, Bf16Family::Indexer) {
            TensorRole::Bf16Indexer { layer, proj }
        } else {
            TensorRole::Fp8Indexer { layer, proj }
        }
    };
    match tail {
        "self_attn.indexer.wk.weight" => indexer(IndexerProj::Wk),
        "self_attn.indexer.wq_b.weight" => indexer(IndexerProj::WqB),
        "self_attn.indexer.weights_proj.weight" => {
            TensorRole::Bf16IndexerWeightsProj { layer }
        }
        "mlp.gate.weight" => TensorRole::Bf16RouterWeight { layer },
        "self_attn.learnable_sink_param" => TensorRole::Fp32AttentionSink { layer },
        "mlp.gate.e_score_correction_bias" => TensorRole::Fp32RouterBias { layer },
        "eh_proj.weight" => TensorRole::Bf16MtpArtifact {
            kind: MtpKind::EhProj,
        },
        "enorm.weight" => TensorRole::Bf16MtpArtifact {
            kind: MtpKind::Enorm,
        },
        "hnorm.weight" => TensorRole::Bf16MtpArtifact {
            kind: MtpKind::Hnorm,
        },
        "shared_head.norm.weight" => TensorRole::Bf16MtpArtifact {
            kind: MtpKind::SharedHeadNorm,
        },
        _ => {
            if let Some((part, field)) = ihc_from_tail(tail) {
                return TensorRole::Fp32Ihc { layer, part, field };
            }
            if let Some(rest) = tail.strip_prefix("mlp.experts.") {
                if let Some((expert, suffix)) = rest.split_once('.') {
                    if let (Ok(expert), Some(proj)) = (expert.parse::<u16>(), proj_from_suffix(suffix))
                    {
                        return TensorRole::Fp8Expert {
                            layer,
                            expert,
                            proj,
                        };
                    }
                }
            }
            if let Some(rest) = tail.strip_prefix("mlp.shared_experts.") {
                if let Some(proj) = proj_from_suffix(rest) {
                    if reverted(layer, Bf16Family::SharedExperts) {
                        return TensorRole::Bf16SharedExpert { layer, proj };
                    }
                    return TensorRole::Fp8SharedExpert { layer, proj };
                }
            }
            TensorRole::Unknown(full.to_string())
        }
    }
}

/// Classify one weight name (pass the weight's name, not its `.weight_scale` sibling's) under the
/// process's revert table ([`active_revert_set`]).
pub fn classify(name: &str) -> TensorRole {
    classify_in(active_revert_set(), name)
}

/// [`classify`] under the revert table of `set`.
pub fn classify_in(set: RevertSet, name: &str) -> TensorRole {
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((layer, tail)) = rest.split_once('.') {
            if let Ok(layer) = layer.parse::<u16>() {
                return classify_layer(set.table(), layer, tail, name);
            }
        }
        return TensorRole::Unknown(name.to_string());
    }
    match name {
        "model.embed_tokens.weight" => TensorRole::Embedding,
        "model.norm.weight" => TensorRole::Bf16Norm {
            layer: None,
            kind: NormKind::Final,
        },
        "lm_head.weight" => TensorRole::LmHead,
        "model.hc_head.hc_head_fn" => TensorRole::Fp32IhcHead { field: IhcField::Fn },
        "model.hc_head.hc_head_base" => TensorRole::Fp32IhcHead { field: IhcField::Base },
        "model.hc_head.hc_head_scale" => TensorRole::Fp32IhcHead { field: IhcField::Scale },
        _ => TensorRole::Unknown(name.to_string()),
    }
}

/// True for a tensor of a family the text model does not load: the vision tower
/// (`vit.*`) and the DFly speculation layers (`model.dfly_layers.*`, P5's). Exact
/// prefixes only: any other name still has to match a rule.
pub fn skipped_family(name: &str) -> bool {
    name.starts_with("vit.") || name.starts_with("model.dfly_layers.")
}

/// Entries of the official `model.safetensors.index.json` (the text model's plus the
/// skipped families').
pub const EXPECTED_INDEX_ENTRIES: usize = 121_030;
/// Entries of the skipped families: 649 `vit.*` and 130 `model.dfly_layers.*`.
pub const EXPECTED_SKIPPED_ENTRIES: usize = 779;
/// The text model's index entries: weights plus their checkpoint block scales.
pub const EXPECTED_TOTAL_TENSORS: usize = 120_251;
/// The text model's weights (every entry that is not a `.weight_scale`).
pub const EXPECTED_WEIGHTS: usize = 60_961;
/// Block scales in the checkpoint (one per checkpoint-FP8 weight).
pub const EXPECTED_CHECKPOINT_SCALES: usize = 59_290;
/// A family of the checkpoint's BF16 linears that the revert table ([`BF16_REVERT`]) can serve at
/// the checkpoint's BF16 instead of casting them to FP8 at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bf16Family {
    /// `q_a` and `kv_a` (one fused projection on the device).
    QkvA,
    /// `q_b`.
    QueryB,
    /// `o_proj` and `linear_gate`: BF16 in the checkpoint on layer 0 only (FP8 on every other layer,
    /// which no table row changes).
    OutGate,
    /// The dense MLP's `gate`, `up` and `down` (the layers below `FIRST_DENSE`).
    DenseMlp,
    /// The DSA indexer's `wq_b` and `wk` (the full-indexer layers).
    Indexer,
    /// The shared experts' `gate`, `up` and `down` (the MoE layers).
    SharedExperts,
}

impl Bf16Family {
    pub const ALL: [Bf16Family; 6] = [
        Bf16Family::QkvA,
        Bf16Family::QueryB,
        Bf16Family::OutGate,
        Bf16Family::DenseMlp,
        Bf16Family::Indexer,
        Bf16Family::SharedExperts,
    ];

    /// The tensors of this family the checkpoint ships in BF16 on `layer` (0 where it has none).
    pub const fn tensors(self, layer: u16) -> usize {
        use crate::hy4_contract as c;
        if layer as u32 >= c::LAYERS {
            return 0;
        }
        match self {
            Bf16Family::QkvA => 2,
            Bf16Family::QueryB => 1,
            Bf16Family::OutGate => if layer == c::UNQUANTIZED_ATTENTION_LAYER { 2 } else { 0 },
            Bf16Family::DenseMlp => if layer < c::FIRST_DENSE { 3 } else { 0 },
            Bf16Family::Indexer => if full_indexer_layer(layer) { 2 } else { 0 },
            Bf16Family::SharedExperts => if layer >= c::FIRST_DENSE { 3 } else { 0 },
        }
    }

    /// The shapes `[n, k]` of this family's tensors, in checkpoint order (q_a then kv_a; o_proj then
    /// linear_gate; gate, up, down; wq_b then wk).
    pub const fn shapes(self) -> &'static [(u64, u64)] {
        use crate::hy4_contract as c;
        const H: u64 = c::HIDDEN as u64;
        const Q: u64 = c::Q_LORA_RANK as u64;
        const QKV_A: [(u64, u64); 2] = [(Q, H), ((c::KV_LORA_RANK + c::ROPE_DIM) as u64, H)];
        const QUERY_B: [(u64, u64); 1] = [((c::ATTENTION_HEADS * (c::QK_NOPE_DIM + c::ROPE_DIM)) as u64, Q)];
        const OUT_GATE: [(u64, u64); 2] = [(H, c::OUTPUT_GATE_WIDTH as u64), (c::OUTPUT_GATE_WIDTH as u64, H)];
        const D: u64 = c::DENSE_INTERMEDIATE as u64;
        const DENSE: [(u64, u64); 3] = [(D, H), (D, H), (H, D)];
        const INDEXER: [(u64, u64); 2] =
            [((c::INDEX_HEADS * c::INDEX_HEAD_DIM) as u64, Q), (c::INDEX_HEAD_DIM as u64, H)];
        const M: u64 = c::MOE_INTERMEDIATE as u64;
        const SHARED: [(u64, u64); 3] = [(M, H), (M, H), (H, M)];
        match self {
            Bf16Family::QkvA => &QKV_A,
            Bf16Family::QueryB => &QUERY_B,
            Bf16Family::OutGate => &OUT_GATE,
            Bf16Family::DenseMlp => &DENSE,
            Bf16Family::Indexer => &INDEXER,
            Bf16Family::SharedExperts => &SHARED,
        }
    }
}

/// One row of the revert table: on the layers `first..=last`, the checkpoint's BF16 linears of
/// `families` are served at BF16 instead of cast to FP8 at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16Revert {
    pub first: u16,
    pub last: u16,
    pub families: &'static [Bf16Family],
}

/// The revert table: the checkpoint's BF16 linears served at that BF16 (everything else the
/// checkpoint ships in BF16 is cast to FP8 at load). As shipped: the shared experts of layers 1 to
/// 77. Other sets are rows here,
/// for example every layer's q_a, kv_a and q_b (`Bf16Revert { first: 0, last: 77, families:
/// &[QkvA, QueryB] }`), the shared experts (`first: 1, last: 77, families: &[SharedExperts]`) or
/// the first k layers (`first: 0, last: k - 1, families: &Bf16Family::ALL`). The loader's roles, the
/// counts below, the dense owner's BF16 banks and bank budget, the served byte total and the KV
/// pool's default all follow from it; the BF16-out GEMM takes every family's shapes.
pub const BF16_REVERT: &[Bf16Revert] = &[Bf16Revert { first: 1, last: 77, families: &[Bf16Family::SharedExperts] }];
/// The revert table of `[scheduler] bf16_attention_inputs = true` ([`RevertSet::AttentionInputs`]):
/// every BF16 linear of layer 0 (its q_a, kv_a, q_b, o_proj, linear_gate, dense MLP and indexer), and
/// on layers 1 to 77 the attention's input projections q_a, kv_a and q_b besides the shared experts.
/// 472 tensors at BF16 (239 dense/attention projections, layer 0's indexer pair, the shared experts'
/// 231), 40 casts left (the indexer's wq_b and wk on the other 20 full-indexer layers).
pub const BF16_REVERT_ATTENTION_INPUTS: &[Bf16Revert] = &[
    Bf16Revert { first: 0, last: 0, families: &Bf16Family::ALL },
    Bf16Revert { first: 1, last: 77, families: &[Bf16Family::QkvA, Bf16Family::QueryB, Bf16Family::SharedExperts] },
];
const fn table_rows_ok(table: &[Bf16Revert]) -> bool {
    let mut i = 0;
    while i < table.len() {
        if table[i].first > table[i].last || table[i].last as u32 >= crate::hy4_contract::LAYERS {
            return false;
        }
        i += 1;
    }
    true
}
const _: () = assert!(table_rows_ok(BF16_REVERT) && table_rows_ok(BF16_REVERT_ATTENTION_INPUTS));

/// The revert tables a process can serve: a worker chooses one at start-up ([`select_revert_set`]),
/// and every decision of the process between FP8 and BF16 for a weight reads it
/// ([`active_revert_set`]). Every number derived from a table is computed at compile time for both
/// sets; the launcher takes the set its configuration names (`serve_launch::revert_set`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RevertSet {
    /// [`BF16_REVERT`]: the release default, `[scheduler] bf16_attention_inputs = false`.
    #[default]
    Shipped,
    /// [`BF16_REVERT_ATTENTION_INPUTS`]: `[scheduler] bf16_attention_inputs = true`.
    AttentionInputs,
}

impl RevertSet {
    pub const ALL: [RevertSet; 2] = [RevertSet::Shipped, RevertSet::AttentionInputs];

    /// The set of the switch `bf16_attention_inputs` (hy4-serve `[scheduler]`, the rank
    /// configuration's `bf16_attention_inputs`).
    pub const fn of(bf16_attention_inputs: bool) -> Self {
        if bf16_attention_inputs { RevertSet::AttentionInputs } else { RevertSet::Shipped }
    }

    /// Whether this is the set of `bf16_attention_inputs = true`.
    pub const fn bf16_attention_inputs(self) -> bool {
        matches!(self, RevertSet::AttentionInputs)
    }

    /// The set's table.
    pub const fn table(self) -> &'static [Bf16Revert] {
        match self {
            RevertSet::Shipped => BF16_REVERT,
            RevertSet::AttentionInputs => BF16_REVERT_ATTENTION_INPUTS,
        }
    }

    /// The set's position in per-set constant arrays.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The set's name in log lines.
    pub const fn name(self) -> &'static str {
        match self {
            RevertSet::Shipped => "shipped",
            RevertSet::AttentionInputs => "attention_inputs",
        }
    }

    /// What the set serves at BF16, counted at compile time ([`RevertCounts::of`]).
    pub const fn counts(self) -> RevertCounts {
        REVERT_COUNTS[self.index()]
    }

    /// [`reverted_extra_bytes_in`] of the set's table, computed at compile time.
    pub const fn extra_bytes(self) -> u64 {
        REVERT_EXTRA_BYTES[self.index()]
    }
}

/// The tensors a revert table serves at the checkpoint's BF16, by role kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RevertCounts {
    /// Dense/attention projections ([`TensorRole::Bf16Linear`]).
    pub linear: usize,
    /// Indexer projections ([`TensorRole::Bf16Indexer`]).
    pub indexer: usize,
    /// Shared-expert projections ([`TensorRole::Bf16SharedExpert`]).
    pub shared: usize,
}

impl RevertCounts {
    /// The counts of `table`.
    pub const fn of(table: &[Bf16Revert]) -> Self {
        RevertCounts {
            linear: reverted_weights_in(table, Bf16Family::QkvA)
                + reverted_weights_in(table, Bf16Family::QueryB)
                + reverted_weights_in(table, Bf16Family::OutGate)
                + reverted_weights_in(table, Bf16Family::DenseMlp),
            indexer: reverted_weights_in(table, Bf16Family::Indexer),
            shared: reverted_weights_in(table, Bf16Family::SharedExperts),
        }
    }

    /// Every BF16 linear served without a cast.
    pub const fn reverted(self) -> usize {
        self.linear + self.indexer + self.shared
    }

    /// The checkpoint's BF16 linears cast to FP8 at load.
    pub const fn cast(self) -> usize {
        CHECKPOINT_BF16_LINEARS - self.reverted()
    }

    /// Weights served as FP8: the checkpoint's FP8 weights plus the cast ones.
    pub const fn quantized(self) -> usize {
        EXPECTED_CHECKPOINT_SCALES + self.cast()
    }

    /// Weights served at high precision (BF16 or F32).
    pub const fn unquantized(self) -> usize {
        EXPECTED_WEIGHTS - self.quantized()
    }
}

const REVERT_COUNTS: [RevertCounts; 2] = [RevertCounts::of(BF16_REVERT), RevertCounts::of(BF16_REVERT_ATTENTION_INPUTS)];
const REVERT_EXTRA_BYTES: [u64; 2] =
    [reverted_extra_bytes_in(BF16_REVERT), reverted_extra_bytes_in(BF16_REVERT_ATTENTION_INPUTS)];
const _: () = {
    let mut i = 0;
    while i < RevertSet::ALL.len() {
        assert!(RevertSet::ALL[i].index() == i);
        i += 1;
    }
};

/// The process's revert set, once chosen: [`select_revert_set`], or [`RevertSet::Shipped`] fixed by
/// the first read before any choice.
static ACTIVE_REVERT_SET: std::sync::OnceLock<RevertSet> = std::sync::OnceLock::new();

/// The revert set this process serves: what [`select_revert_set`] chose, or [`RevertSet::Shipped`]
/// when nothing chose one (every process but a worker whose configuration turns
/// `bf16_attention_inputs` on). The first read fixes it: a later choice of another set is refused.
pub fn active_revert_set() -> RevertSet {
    *ACTIVE_REVERT_SET.get_or_init(RevertSet::default)
}

/// Chooses the process's revert set, once, before its first tensor is classified (a worker right
/// after it parses its configuration). Choosing the set already fixed is a no-op; any other set
/// after the first choice or read is refused by name, never applied to half of the weights.
pub fn select_revert_set(set: RevertSet) -> crate::Result<()> {
    let fixed = *ACTIVE_REVERT_SET.get_or_init(|| set);
    if fixed != set {
        return Err(crate::Error::new(format!(
            "the revert set is already fixed to {} in this process; {} cannot be chosen after the first \
             tensor was classified",
            fixed.name(),
            set.name()
        )));
    }
    Ok(())
}

/// Whether `layer` owns an indexer K cache (`hy4_contract::FULL_LAYERS`).
pub const fn full_indexer_layer(layer: u16) -> bool {
    let full = crate::hy4_contract::FULL_LAYERS;
    let mut i = 0;
    while i < full.len() {
        if full[i] == layer {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether the process's revert table ([`active_revert_set`]) names `family` on `layer`.
pub fn served_bf16(layer: u16, family: Bf16Family) -> bool {
    served_bf16_in(active_revert_set().table(), layer, family)
}

/// [`served_bf16`] for another `table` (what a candidate set would serve).
pub const fn served_bf16_in(table: &[Bf16Revert], layer: u16, family: Bf16Family) -> bool {
    let mut row = 0;
    while row < table.len() {
        let r = table[row];
        if r.first <= layer && layer <= r.last {
            let mut i = 0;
            while i < r.families.len() {
                if r.families[i] as u8 == family as u8 {
                    return true;
                }
                i += 1;
            }
        }
        row += 1;
    }
    false
}

/// Whether `family`'s tensors on `layer` are served at the checkpoint's BF16: the process's table
/// ([`active_revert_set`]) names them and the checkpoint ships them in BF16 there.
pub fn reverted(layer: u16, family: Bf16Family) -> bool {
    reverted_in(active_revert_set().table(), layer, family)
}

/// [`reverted`] for another `table`.
pub const fn reverted_in(table: &[Bf16Revert], layer: u16, family: Bf16Family) -> bool {
    served_bf16_in(table, layer, family) && family.tensors(layer) > 0
}

/// The family of a dense/attention projection (`None` for `kv_b_proj`, which is BF16 either way).
pub const fn linear_family(proj: LinearProj) -> Option<Bf16Family> {
    match proj {
        LinearProj::QA | LinearProj::KvA => Some(Bf16Family::QkvA),
        LinearProj::QB => Some(Bf16Family::QueryB),
        LinearProj::O | LinearProj::Gate => Some(Bf16Family::OutGate),
        LinearProj::DenseMlpGate | LinearProj::DenseMlpUp | LinearProj::DenseMlpDown => Some(Bf16Family::DenseMlp),
        LinearProj::KvB => None,
    }
}

/// The tensors of `family` the process's revert table serves at BF16, over every layer.
pub fn reverted_weights(family: Bf16Family) -> usize {
    reverted_weights_in(active_revert_set().table(), family)
}

/// [`reverted_weights`] for another `table`.
pub const fn reverted_weights_in(table: &[Bf16Revert], family: Bf16Family) -> usize {
    let mut total = 0;
    let mut layer = 0u16;
    while (layer as u32) < crate::hy4_contract::LAYERS {
        if reverted_in(table, layer, family) {
            total += family.tensors(layer);
        }
        layer += 1;
    }
    total
}

/// What serving the revert table's tensors at BF16 adds to the served bytes: per tensor `[n, k]`,
/// its BF16 bytes `2 n k` less the cast's FP8 weight `n k` and F32 block-scale grid
/// `4 ceil(n / 128) ceil(k / 128)`. The process's table ([`active_revert_set`]).
pub fn reverted_extra_bytes() -> u64 {
    active_revert_set().extra_bytes()
}

/// [`reverted_extra_bytes`] for another `table`.
pub const fn reverted_extra_bytes_in(table: &[Bf16Revert]) -> u64 {
    let mut total = 0u64;
    let mut layer = 0u16;
    while (layer as u32) < crate::hy4_contract::LAYERS {
        let mut f = 0;
        while f < Bf16Family::ALL.len() {
            let family = Bf16Family::ALL[f];
            if reverted_in(table, layer, family) {
                let shapes = family.shapes();
                let mut i = 0;
                while i < shapes.len() {
                    let (n, k) = shapes[i];
                    total += 2 * n * k - (n * k + 4 * n.div_ceil(128) * k.div_ceil(128));
                    i += 1;
                }
            }
            f += 1;
        }
        layer += 1;
    }
    total
}

// The `EXPECTED_*` counts below are the shipped table's ([`RevertSet::Shipped`]); another set's are
// [`RevertSet::counts`].
/// The shipped revert table's dense/attention projections ([`TensorRole::Bf16Linear`]).
pub const EXPECTED_BF16_LINEAR_WEIGHTS: usize = RevertSet::Shipped.counts().linear;
/// The shipped revert table's indexer projections ([`TensorRole::Bf16Indexer`]).
pub const EXPECTED_BF16_INDEXER_WEIGHTS: usize = RevertSet::Shipped.counts().indexer;
/// The shipped revert table's shared-expert projections ([`TensorRole::Bf16SharedExpert`]).
pub const EXPECTED_BF16_SHARED_WEIGHTS: usize = RevertSet::Shipped.counts().shared;
/// Every BF16 linear the shipped revert table serves without a cast.
pub const EXPECTED_BF16_REVERT_WEIGHTS: usize = RevertSet::Shipped.counts().reverted();
/// The checkpoint's BF16 linears: the 512 the loader would cast without a revert table.
pub const CHECKPOINT_BF16_LINEARS: usize = 512;
/// BF16 weights cast to FP8 at load ([`TensorRole::cast_at_load`]) with the shipped table.
pub const EXPECTED_CAST_WEIGHTS: usize = RevertSet::Shipped.counts().cast();
/// Weights served as FP8 with the shipped table: the checkpoint's FP8 weights plus the cast ones.
pub const EXPECTED_QUANTIZED_WEIGHTS: usize = RevertSet::Shipped.counts().quantized();
/// Weights served at high precision (BF16 or F32) with the shipped table.
pub const EXPECTED_UNQUANTIZED_WEIGHTS: usize = RevertSet::Shipped.counts().unquantized();

#[cfg(test)]
mod bf16_revert_tests {
    use super::*;

    const LINEARS: [(&str, LinearProj); 8] = [
        ("self_attn.q_a_proj.weight", LinearProj::QA),
        ("self_attn.kv_a_proj_with_mqa.weight", LinearProj::KvA),
        ("self_attn.q_b_proj.weight", LinearProj::QB),
        ("self_attn.o_proj.weight", LinearProj::O),
        ("self_attn.linear_gate.weight", LinearProj::Gate),
        ("mlp.gate_proj.weight", LinearProj::DenseMlpGate),
        ("mlp.up_proj.weight", LinearProj::DenseMlpUp),
        ("mlp.down_proj.weight", LinearProj::DenseMlpDown),
    ];
    const INDEXER: [(&str, IndexerProj); 2] =
        [("self_attn.indexer.wq_b.weight", IndexerProj::WqB), ("self_attn.indexer.wk.weight", IndexerProj::Wk)];
    const SHARED: [(&str, ExpertProj); 3] = [
        ("mlp.shared_experts.gate_proj.weight", ExpertProj::Gate),
        ("mlp.shared_experts.up_proj.weight", ExpertProj::Up),
        ("mlp.shared_experts.down_proj.weight", ExpertProj::Down),
    ];

    fn served_bf16_role(role: &TensorRole) -> bool {
        !role.is_fp8()
            && !role.cast_at_load()
            && !role.carries_block_scale()
            && role.expected_dtype() == Some(Dtype::BF16)
            && role.accepts_declared_dtype(&Dtype::BF16)
            && !role.accepts_declared_dtype(&Dtype::F8E4M3)
            && !role.is_streamed()
    }

    /// Every BF16 linear of every layer, under each set's table: served at BF16 exactly where the
    /// table reverts its family (and the checkpoint ships it in BF16), cast to FP8 everywhere else;
    /// the counts follow. [`classify`] is the process's set's (the shipped one in a test process).
    #[test]
    fn every_bf16_linear_follows_the_revert_table() {
        for set in RevertSet::ALL {
            let table = set.table();
            let reverted = |layer, family| reverted_in(table, layer, family);
            let mut counted = [0usize; 3];
            for layer in 0..crate::hy4_contract::LAYERS as u16 {
                for (tail, proj) in LINEARS {
                    let name = format!("model.layers.{layer}.{tail}");
                    if tail.starts_with("mlp.") && layer >= crate::hy4_contract::FIRST_DENSE {
                        continue;
                    }
                    let family = linear_family(proj).unwrap();
                    let role = classify_in(set, &name);
                    if reverted(layer, family) {
                        assert_eq!(role, TensorRole::Bf16Linear { layer, proj }, "{set:?} {name}");
                        assert!(served_bf16_role(&role) && role.label() == "bf16.linear", "{set:?} {name}");
                        counted[0] += 1;
                    } else {
                        assert_eq!(role, TensorRole::Fp8Linear { layer, proj }, "{set:?} {name}");
                        assert!(role.is_fp8(), "{set:?} {name}");
                    }
                }
                for (tail, proj) in INDEXER {
                    if !full_indexer_layer(layer) {
                        continue;
                    }
                    let name = format!("model.layers.{layer}.{tail}");
                    let role = classify_in(set, &name);
                    if reverted(layer, Bf16Family::Indexer) {
                        assert_eq!(role, TensorRole::Bf16Indexer { layer, proj }, "{set:?} {name}");
                        assert!(served_bf16_role(&role) && role.label() == "bf16.indexer", "{set:?} {name}");
                        counted[1] += 1;
                    } else {
                        assert_eq!(role, TensorRole::Fp8Indexer { layer, proj }, "{set:?} {name}");
                        assert!(role.cast_at_load(), "{set:?} {name}");
                    }
                }
                for (tail, proj) in SHARED {
                    if layer < crate::hy4_contract::FIRST_DENSE {
                        continue;
                    }
                    let name = format!("model.layers.{layer}.{tail}");
                    let role = classify_in(set, &name);
                    if reverted(layer, Bf16Family::SharedExperts) {
                        assert_eq!(role, TensorRole::Bf16SharedExpert { layer, proj }, "{set:?} {name}");
                        assert!(served_bf16_role(&role) && role.label() == "bf16.shared_expert", "{set:?} {name}");
                        counted[2] += 1;
                    } else {
                        assert_eq!(role, TensorRole::Fp8SharedExpert { layer, proj }, "{set:?} {name}");
                        assert!(role.cast_at_load(), "{set:?} {name}");
                    }
                }
            }
            let counts = set.counts();
            assert_eq!(counted, [counts.linear, counts.indexer, counts.shared], "{set:?}");
            // kv_b_proj keeps its own BF16 rule (the absorbed bmm) on every layer.
            let kv_b = classify_in(set, "model.layers.0.self_attn.kv_b_proj.weight");
            assert_eq!(kv_b, TensorRole::Fp8Linear { layer: 0, proj: LinearProj::KvB });
            assert_eq!((kv_b.label(), kv_b.is_fp8(), kv_b.cast_at_load()), ("bf16.kv_b", false, false));
            // The checkpoint's FP8 o_proj and linear_gate (layers 1 to 77) are never served at BF16.
            for layer in [1u16, 77] {
                assert!(classify_in(set, &format!("model.layers.{layer}.self_attn.o_proj.weight")).carries_block_scale());
                assert!(classify_in(set, &format!("model.layers.{layer}.self_attn.linear_gate.weight")).carries_block_scale());
            }
        }
        // A test process chooses no set: the process's is the shipped one.
        assert_eq!(active_revert_set(), RevertSet::Shipped);
        for name in ["model.layers.0.self_attn.q_a_proj.weight", "model.layers.5.mlp.shared_experts.up_proj.weight"] {
            assert_eq!(classify(name), classify_in(RevertSet::Shipped, name), "{name}");
        }
    }

    /// The table as shipped: the shared experts' 231, 281 casts left, 2,905,943,040 B more served;
    /// layer 0's ten BF16 linears are cast like every other layer's.
    #[test]
    fn the_shipped_table_is_the_shared_experts() {
        assert_eq!(BF16_REVERT, &[Bf16Revert { first: 1, last: 77, families: &[Bf16Family::SharedExperts] }]);
        assert_eq!(
            (EXPECTED_BF16_LINEAR_WEIGHTS, EXPECTED_BF16_INDEXER_WEIGHTS, EXPECTED_BF16_SHARED_WEIGHTS),
            (0, 0, 231)
        );
        assert_eq!((EXPECTED_BF16_REVERT_WEIGHTS, EXPECTED_CAST_WEIGHTS), (231, 281));
        assert_eq!(EXPECTED_QUANTIZED_WEIGHTS, 59_571);
        assert_eq!(EXPECTED_UNQUANTIZED_WEIGHTS, 1_390);
        assert_eq!(reverted_extra_bytes(), 2_905_943_040);
        for (name, role) in [
            ("model.layers.0.self_attn.q_a_proj.weight", TensorRole::Fp8Linear { layer: 0, proj: LinearProj::QA }),
            ("model.layers.0.mlp.down_proj.weight", TensorRole::Fp8Linear { layer: 0, proj: LinearProj::DenseMlpDown }),
            ("model.layers.0.self_attn.indexer.wk.weight", TensorRole::Fp8Indexer { layer: 0, proj: IndexerProj::Wk }),
            ("model.layers.1.self_attn.q_a_proj.weight", TensorRole::Fp8Linear { layer: 1, proj: LinearProj::QA }),
            ("model.layers.1.self_attn.indexer.wq_b.weight", TensorRole::Fp8Indexer { layer: 1, proj: IndexerProj::WqB }),
            ("model.layers.1.mlp.shared_experts.gate_proj.weight", TensorRole::Bf16SharedExpert { layer: 1, proj: ExpertProj::Gate }),
            ("model.layers.77.mlp.shared_experts.down_proj.weight", TensorRole::Bf16SharedExpert { layer: 77, proj: ExpertProj::Down }),
            ("model.layers.5.mlp.experts.3.up_proj.weight", TensorRole::Fp8Expert { layer: 5, expert: 3, proj: ExpertProj::Up }),
        ] {
            assert_eq!(classify(name), role, "{name}");
        }
    }

    /// `[scheduler] bf16_attention_inputs = true`: layer 0's ten BF16 linears and its indexer pair,
    /// q_a, kv_a and q_b on layers 1 to 77 and the shared experts: 472 at BF16, 40 casts left (the
    /// indexer of the other 20 full-indexer layers), 7,329,845,952 B more served than with every
    /// linear cast (4,423,902,912 B more than the shipped table).
    #[test]
    fn the_attention_inputs_table_reverts_layer_0_and_every_attention_input() {
        use Bf16Family::*;
        let set = RevertSet::AttentionInputs;
        assert_eq!((RevertSet::of(true), RevertSet::of(false)), (set, RevertSet::Shipped));
        assert!(set.bf16_attention_inputs() && !RevertSet::Shipped.bf16_attention_inputs());
        assert_eq!(
            set.table(),
            &[
                Bf16Revert { first: 0, last: 0, families: &Bf16Family::ALL },
                Bf16Revert { first: 1, last: 77, families: &[QkvA, QueryB, SharedExperts] },
            ]
        );
        let counts = set.counts();
        assert_eq!((counts.linear, counts.indexer, counts.shared), (239, 2, 231));
        assert_eq!((counts.reverted(), counts.cast()), (472, 40));
        assert_eq!((counts.quantized(), counts.unquantized()), (59_330, 1_631));
        assert_eq!(counts.quantized() + counts.unquantized(), EXPECTED_WEIGHTS);
        assert_eq!(set.extra_bytes(), 7_329_845_952);
        assert_eq!(set.extra_bytes(), reverted_extra_bytes_in(set.table()));
        assert_eq!(set.extra_bytes() - RevertSet::Shipped.extra_bytes(), 4_423_902_912);
        // The shipped set's counts are the EXPECTED_* constants.
        let shipped = RevertSet::Shipped.counts();
        assert_eq!(
            (shipped.linear, shipped.indexer, shipped.shared, shipped.reverted(), shipped.cast()),
            (EXPECTED_BF16_LINEAR_WEIGHTS, EXPECTED_BF16_INDEXER_WEIGHTS, EXPECTED_BF16_SHARED_WEIGHTS, 231, 281)
        );
        assert_eq!(RevertSet::Shipped.extra_bytes(), 2_905_943_040);
        for (name, role) in [
            ("model.layers.0.self_attn.q_a_proj.weight", TensorRole::Bf16Linear { layer: 0, proj: LinearProj::QA }),
            ("model.layers.0.self_attn.o_proj.weight", TensorRole::Bf16Linear { layer: 0, proj: LinearProj::O }),
            ("model.layers.0.mlp.down_proj.weight", TensorRole::Bf16Linear { layer: 0, proj: LinearProj::DenseMlpDown }),
            ("model.layers.0.self_attn.indexer.wk.weight", TensorRole::Bf16Indexer { layer: 0, proj: IndexerProj::Wk }),
            ("model.layers.1.self_attn.kv_a_proj_with_mqa.weight", TensorRole::Bf16Linear { layer: 1, proj: LinearProj::KvA }),
            ("model.layers.77.self_attn.q_b_proj.weight", TensorRole::Bf16Linear { layer: 77, proj: LinearProj::QB }),
            ("model.layers.1.self_attn.indexer.wq_b.weight", TensorRole::Fp8Indexer { layer: 1, proj: IndexerProj::WqB }),
            ("model.layers.1.self_attn.linear_gate.weight", TensorRole::Fp8Linear { layer: 1, proj: LinearProj::Gate }),
            ("model.layers.1.mlp.shared_experts.gate_proj.weight", TensorRole::Bf16SharedExpert { layer: 1, proj: ExpertProj::Gate }),
            ("model.layers.5.mlp.experts.3.up_proj.weight", TensorRole::Fp8Expert { layer: 5, expert: 3, proj: ExpertProj::Up }),
        ] {
            assert_eq!(classify_in(set, name), role, "{name}");
        }
    }

    /// The process's set: chosen once; choosing the fixed set again is a no-op, another is refused.
    /// A test process reads the shipped set (nothing chooses another), so only that is chosen here.
    #[test]
    fn the_process_revert_set_is_fixed_once() {
        assert_eq!(active_revert_set(), RevertSet::Shipped);
        select_revert_set(RevertSet::Shipped).unwrap();
        let refused = select_revert_set(RevertSet::AttentionInputs).unwrap_err().to_string();
        assert!(refused.contains("already fixed to shipped"), "{refused}");
        assert_eq!(active_revert_set(), RevertSet::Shipped);
    }

    /// Candidate tables, counted with the same functions: every layer's q_a, kv_a and q_b on top of
    /// layer 0 (239 linears and layer 0's indexer, 4,423,902,912 B more served), the shared experts
    /// on top of layer 0 (231 more tensors) and the first four layers.
    #[test]
    fn candidate_tables_count_with_the_same_rules() {
        use Bf16Family::*;
        let all_qkv: &[Bf16Revert] = &[
            Bf16Revert { first: 0, last: 0, families: &Bf16Family::ALL },
            Bf16Revert { first: 0, last: 77, families: &[QkvA, QueryB] },
        ];
        let linears: usize = [QkvA, QueryB, OutGate, DenseMlp].iter().map(|&f| reverted_weights_in(all_qkv, f)).sum();
        assert_eq!((linears, reverted_weights_in(all_qkv, Indexer), reverted_weights_in(all_qkv, SharedExperts)), (239, 2, 0));
        assert_eq!(reverted_extra_bytes_in(all_qkv), 4_423_902_912);
        let with_shared: &[Bf16Revert] = &[
            Bf16Revert { first: 0, last: 0, families: &Bf16Family::ALL },
            Bf16Revert { first: 1, last: 77, families: &[SharedExperts] },
        ];
        assert_eq!(reverted_weights_in(with_shared, SharedExperts), 231);
        let first_four: &[Bf16Revert] = &[Bf16Revert { first: 0, last: 3, families: &Bf16Family::ALL }];
        // q_a, kv_a, q_b on four layers, layer 0's o_proj, linear_gate and dense MLP, the indexer on
        // layers 0 and 1, the shared experts on layers 1 to 3.
        let total: usize = Bf16Family::ALL.iter().map(|&f| reverted_weights_in(first_four, f)).sum();
        assert_eq!(total, 12 + 2 + 3 + 4 + 9);
        // A row over a layer whose o_proj is the checkpoint's FP8 reverts nothing there.
        assert!(!reverted_in(first_four, 2, OutGate) && reverted_in(first_four, 0, OutGate));
    }
}
