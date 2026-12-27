//! The Hy4f checkpoint key registry.
//!
//! Maps a tensor name to the role the loader must give it. The authority is the
//! tensor name plus the presence of a `.weight_scale` sibling (Hy4f's config has no
//! `modules_to_not_convert` table; its quantization targets and ignore list are pinned
//! with the config's sha256 by `crate::hy4f_contract`).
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
    /// Hy4f LatentMoE down projection (`3072 -> 1536`, BF16).
    RoutedDown,
    /// Hy4f LatentMoE up projection (`1536 -> 3072`, BF16).
    RoutedUp,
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
    /// Hy4f sandwich norm after `self_attn.o_proj` (`post_proj_norm`, all 42 layers).
    PostProj,
    /// Hy4f sandwich norm after LatentMoE combine + shared (`combine_output_norm`, layers 1..41).
    CombineOutput,
    /// Hy4f sandwich norm after dense L0 MLP (`post_fc2_norm`, layer 0).
    PostFc2,
    /// Hy4f compressed indexer token key RMSNorm (`token_key_norm`, BF16 `[128]`).
    IndexTokenKeyNorm,
    /// Hy4f compressed indexer pooled key RMSNorm (`key_norm`, F32 `[128]`).
    IndexKeyNorm,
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
    /// Hy4f 3D packed FP8 routed experts (`mlp.experts.gate_up_proj` `[512,3072,1536]` or `down_proj` `[512,1536,1536]`).
    Fp8PackedExpert {
        layer: u16,
        is_down: bool,
    },
    /// Hy4f Compressed Indexer FP32/BF16 pooling & projection weights (12 DSA layers).
    CompressedIndexer {
        layer: u16,
    },
    /// Hy4f Engram layer weights (`model.layers.{1,11,21,31}.engram_layer.*`).
    EngramTensor {
        layer: u16,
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
    /// One of the four MTP artifacts (the derived line's; Hy4f's checkpoint has none,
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
    /// is BF16 in Hy4f's checkpoint and stays BF16 (the absorbed bmm).
    pub fn is_fp8(&self) -> bool {
        match self {
            TensorRole::Fp8Linear { proj, .. } => *proj != LinearProj::KvB,
            TensorRole::Fp8Indexer { .. }
            | TensorRole::Fp8Expert { .. }
            | TensorRole::Fp8PackedExpert { .. }
            | TensorRole::Fp8SharedExpert { .. } => true,
            _ => false,
        }
    }

    /// True for every role that carries a `.weight_scale` sibling in the checkpoint
    /// (its checkpoint dtype is F8E4M3).
    pub fn carries_block_scale(&self) -> bool {
        self.expected_dtype() == Some(Dtype::F8E4M3)
    }

    /// True for a role the device consumes as FP8 that Hy4f's checkpoint stores in BF16:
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
        matches!(self, TensorRole::Fp8Expert { .. } | TensorRole::Fp8PackedExpert { .. })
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
            | TensorRole::Fp8PackedExpert { layer, .. }
            | TensorRole::CompressedIndexer { layer }
            | TensorRole::EngramTensor { layer }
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
            TensorRole::Fp8PackedExpert { .. } => "fp8.packed_expert",
            TensorRole::CompressedIndexer { .. } => "hy4f.compressed_indexer",
            TensorRole::EngramTensor { .. } => "hy4f.engram",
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

    /// The dtype Hy4f's checkpoint declares for this role, or `None` for a name no rule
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
            // Hy4f quantizes self_attn.{q_b_proj, o_proj, linear_gate} on layers 1..=41 and the
            // 3D packed routed experts; layer 0's self_attn and dense MLP stay BF16.
            TensorRole::Fp8Linear {
                layer,
                proj: LinearProj::QB | LinearProj::O | LinearProj::Gate,
            } if *layer != crate::hy4f_contract::UNQUANTIZED_ATTENTION_LAYER => Some(Dtype::F8E4M3),
            TensorRole::Fp8Expert { .. } | TensorRole::Fp8PackedExpert { .. } => Some(Dtype::F8E4M3),
            TensorRole::CompressedIndexer { .. } | TensorRole::EngramTensor { .. } => None,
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
        if matches!(self, TensorRole::CompressedIndexer { .. }) {
            return matches!(declared, Dtype::BF16 | Dtype::F32);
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

/// Scale suffix for Hy4f (`_scale_inv`, BF16) with legacy `.weight_scale` compatibility.
pub const SCALE_SUFFIX: &str = "_scale_inv";

const SCALE_ENDING_INV: &str = "_scale_inv";
const SCALE_ENDING_LEGACY: &str = ".weight_scale";

/// True when `name` is a block-scale tensor (`*_scale_inv` or `*.weight_scale`).
pub fn is_scale_name(name: &str) -> bool {
    name.ends_with(SCALE_ENDING_INV) || name.ends_with(SCALE_ENDING_LEGACY)
}

/// The weight name a scale tensor belongs to (`X_scale_inv` / `X.weight_scale` -> `X`).
pub fn scale_base_name(scale_name: &str) -> Option<&str> {
    if let Some(base) = scale_name.strip_suffix(SCALE_ENDING_INV) {
        Some(base)
    } else if scale_name.ends_with(SCALE_ENDING_LEGACY) {
        scale_name.strip_suffix("_scale")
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
        "mlp.routed_expert_down_proj.weight" => Some(LinearProj::RoutedDown),
        "mlp.routed_expert_up_proj.weight" => Some(LinearProj::RoutedUp),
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
        "self_attn.post_proj_norm.weight" => Some(NormKind::PostProj),
        "mlp.combine_output_norm.weight" => Some(NormKind::CombineOutput),
        "mlp.post_fc2_norm.weight" => Some(NormKind::PostFc2),
        "self_attn.compressed_indexer.token_key_norm.weight" => Some(NormKind::IndexTokenKeyNorm),
        "self_attn.compressed_indexer.key_norm.weight" => Some(NormKind::IndexKeyNorm),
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

fn classify_layer(layer: u16, tail: &str, full: &str) -> TensorRole {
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
            if tail == "mlp.experts.gate_up_proj" {
                return TensorRole::Fp8PackedExpert { layer, is_down: false };
            }
            if tail == "mlp.experts.down_proj" {
                return TensorRole::Fp8PackedExpert { layer, is_down: true };
            }
            if tail.starts_with("self_attn.compressed_indexer.") {
                return TensorRole::CompressedIndexer { layer };
            }
            if tail.starts_with("engram_layer.") {
                return TensorRole::EngramTensor { layer };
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

/// Classify one weight name (pass the weight's name, not its `.weight_scale` sibling's).
pub fn classify(name: &str) -> TensorRole {
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((layer, tail)) = rest.split_once('.') {
            if let Ok(layer) = layer.parse::<u16>() {
                return classify_layer(layer, tail, name);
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

/// True for a tensor of a family the resident text arena does not load: the vision tower
/// (`vit.*`), DFly2 draft layers (`model.dfly_layers.*`), Engram tables/weights (owned by
/// `EngramRuntime` with host-mmapped tables), and 3D packed MoE experts (loaded per-rank by
/// `r5_native_moe`). Exact patterns only: any other name still has to match a rule.
pub fn skipped_family(name: &str) -> bool {
    name.starts_with("vit.")
        || name.starts_with("model.dfly_layers.")
        || name.contains(".engram_layer.")
        || name.ends_with(".mlp.experts.gate_up_proj")
        || name.ends_with(".mlp.experts.gate_up_proj_scale_inv")
        || name.ends_with(".mlp.experts.down_proj")
        || name.ends_with(".mlp.experts.down_proj_scale_inv")
}

/// Entries of the official Hy4f `model.safetensors.index.json` (2199 total).
pub const EXPECTED_INDEX_ENTRIES: usize = 2199;
/// Entries of the skipped families: 441 `vit.*` and 117 `model.dfly_layers.*`.
pub const EXPECTED_SKIPPED_ENTRIES: usize = 558;
/// The text model's index entries: trunk weights plus their checkpoint block scales.
pub const EXPECTED_TOTAL_TENSORS: usize = 1641;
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
    /// Hy4f LatentMoE `routed_expert_down_proj` and `routed_expert_up_proj` (the MoE layers).
    LatentMoE,
}

impl Bf16Family {
    pub const ALL: [Bf16Family; 7] = [
        Bf16Family::QkvA,
        Bf16Family::QueryB,
        Bf16Family::OutGate,
        Bf16Family::DenseMlp,
        Bf16Family::Indexer,
        Bf16Family::SharedExperts,
        Bf16Family::LatentMoE,
    ];

    /// The tensors of this family the checkpoint ships in BF16 on `layer` (0 where it has none).
    pub const fn tensors(self, layer: u16) -> usize {
        use crate::hy4f_contract as c;
        if layer as u32 >= c::LAYERS {
            return 0;
        }
        match self {
            Bf16Family::QkvA => 2,
            Bf16Family::QueryB => if layer == c::UNQUANTIZED_ATTENTION_LAYER { 1 } else { 0 },
            Bf16Family::OutGate => if layer == c::UNQUANTIZED_ATTENTION_LAYER { 2 } else { 0 },
            Bf16Family::DenseMlp => if layer < c::FIRST_DENSE { 3 } else { 0 },
            Bf16Family::Indexer => if full_indexer_layer(layer) { 2 } else { 0 },
            Bf16Family::SharedExperts => if layer >= c::FIRST_DENSE { 3 } else { 0 },
            Bf16Family::LatentMoE => if layer >= c::FIRST_DENSE { 2 } else { 0 },
        }
    }

    /// The shapes `[n, k]` of this family's tensors, in checkpoint order (q_a then kv_a; o_proj then
    /// linear_gate; gate, up, down; wq_b then wk; routed_down then routed_up).
    pub const fn shapes(self) -> &'static [(u64, u64)] {
        use crate::hy4f_contract as c;
        const H: u64 = c::HIDDEN as u64;
        const Q: u64 = c::Q_LORA_RANK as u64;
        const QKV_A: [(u64, u64); 2] = [(Q, H), ((c::KV_LORA_RANK + c::ROPE_DIM) as u64, H)];
        const QUERY_B: [(u64, u64); 1] = [((c::DSA_HEADS * (c::QK_NOPE_DIM + c::ROPE_DIM)) as u64, Q)];
        const OUT_GATE: [(u64, u64); 2] = [(H, (c::DSA_HEADS * c::V_HEAD_DIM) as u64), ((c::DSA_HEADS * c::V_HEAD_DIM) as u64, H)];
        const D: u64 = c::DENSE_INTERMEDIATE as u64;
        const DENSE: [(u64, u64); 3] = [(D, H), (D, H), (H, D)];
        const INDEXER: [(u64, u64); 2] =
            [((c::INDEX_HEADS * c::INDEX_HEAD_DIM) as u64, Q), (c::INDEX_HEAD_DIM as u64, H)];
        const M: u64 = c::MOE_INTERMEDIATE as u64;
        const SHARED: [(u64, u64); 3] = [(M, H), (M, H), (H, M)];
        const R: u64 = c::ROUTED_EXPERT_HIDDEN as u64;
        const LATENT_MOE: [(u64, u64); 2] = [(R, H), (H, R)];
        match self {
            Bf16Family::QkvA => &QKV_A,
            Bf16Family::QueryB => &QUERY_B,
            Bf16Family::OutGate => &OUT_GATE,
            Bf16Family::DenseMlp => &DENSE,
            Bf16Family::Indexer => &INDEXER,
            Bf16Family::SharedExperts => &SHARED,
            Bf16Family::LatentMoE => &LATENT_MOE,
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
pub const BF16_REVERT: &[Bf16Revert] = &[Bf16Revert { first: 0, last: 41, families: &Bf16Family::ALL }];
const _: () = {
    let mut i = 0;
    while i < BF16_REVERT.len() {
        assert!(BF16_REVERT[i].first <= BF16_REVERT[i].last && (BF16_REVERT[i].last as u32) < crate::hy4f_contract::LAYERS);
        i += 1;
    }
};

/// Whether `layer` owns an indexer K cache (`hy4f_contract::FULL_LAYERS`).
pub const fn full_indexer_layer(layer: u16) -> bool {
    let full = crate::hy4f_contract::FULL_LAYERS;
    let mut i = 0;
    while i < full.len() {
        if full[i] == layer {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether the revert table names `family` on `layer`.
pub const fn served_bf16(layer: u16, family: Bf16Family) -> bool {
    served_bf16_in(BF16_REVERT, layer, family)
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

/// Whether `family`'s tensors on `layer` are served at the checkpoint's BF16: the table names them
/// and the checkpoint ships them in BF16 there.
pub const fn reverted(layer: u16, family: Bf16Family) -> bool {
    reverted_in(BF16_REVERT, layer, family)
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
        LinearProj::RoutedDown | LinearProj::RoutedUp => Some(Bf16Family::LatentMoE),
        LinearProj::KvB => None,
    }
}

/// The tensors of `family` the revert table serves at BF16, over every layer.
pub const fn reverted_weights(family: Bf16Family) -> usize {
    reverted_weights_in(BF16_REVERT, family)
}

/// [`reverted_weights`] for another `table`.
pub const fn reverted_weights_in(table: &[Bf16Revert], family: Bf16Family) -> usize {
    let mut total = 0;
    let mut layer = 0u16;
    while (layer as u32) < crate::hy4f_contract::LAYERS {
        if reverted_in(table, layer, family) {
            total += family.tensors(layer);
        }
        layer += 1;
    }
    total
}

/// What serving the revert table's tensors at BF16 adds to the served bytes: per tensor `[n, k]`,
/// its BF16 bytes `2 n k` less the cast's FP8 weight `n k` and F32 block-scale grid
/// `4 ceil(n / 128) ceil(k / 128)`.
pub const fn reverted_extra_bytes() -> u64 {
    reverted_extra_bytes_in(BF16_REVERT)
}

/// [`reverted_extra_bytes`] for another `table`.
pub const fn reverted_extra_bytes_in(table: &[Bf16Revert]) -> u64 {
    let mut total = 0u64;
    let mut layer = 0u16;
    while (layer as u32) < crate::hy4f_contract::LAYERS {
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

/// The revert table's dense/attention projections ([`TensorRole::Bf16Linear`]).
pub const EXPECTED_BF16_LINEAR_WEIGHTS: usize = reverted_weights(Bf16Family::QkvA)
    + reverted_weights(Bf16Family::QueryB)
    + reverted_weights(Bf16Family::OutGate)
    + reverted_weights(Bf16Family::DenseMlp)
    + reverted_weights(Bf16Family::LatentMoE);
/// The revert table's indexer projections ([`TensorRole::Bf16Indexer`]).
pub const EXPECTED_BF16_INDEXER_WEIGHTS: usize = reverted_weights(Bf16Family::Indexer);
/// The revert table's shared-expert projections ([`TensorRole::Bf16SharedExpert`]).
pub const EXPECTED_BF16_SHARED_WEIGHTS: usize = reverted_weights(Bf16Family::SharedExperts);
/// Every BF16 linear the revert table serves without a cast.
pub const EXPECTED_BF16_REVERT_WEIGHTS: usize =
    EXPECTED_BF16_LINEAR_WEIGHTS + EXPECTED_BF16_INDEXER_WEIGHTS + EXPECTED_BF16_SHARED_WEIGHTS;
/// All checkpoint-BF16 trunk linears in Hy4f (none cast when `BF16_REVERT` covers all families).
pub const CHECKPOINT_BF16_LINEARS: usize = {
    let all = &[Bf16Revert { first: 0, last: (crate::hy4f_contract::LAYERS - 1) as u16, families: &Bf16Family::ALL }];
    let mut sum = 0;
    let mut i = 0;
    while i < Bf16Family::ALL.len() {
        sum += reverted_weights_in(all, Bf16Family::ALL[i]);
        i += 1;
    }
    sum
};
/// BF16 weights cast to FP8 at load ([`TensorRole::cast_at_load`]).
pub const EXPECTED_CAST_WEIGHTS: usize = CHECKPOINT_BF16_LINEARS - EXPECTED_BF16_REVERT_WEIGHTS;
/// Weights served as FP8: the checkpoint's FP8 weights plus the cast ones.
pub const EXPECTED_QUANTIZED_WEIGHTS: usize = EXPECTED_CHECKPOINT_SCALES + EXPECTED_CAST_WEIGHTS;
/// Weights served at high precision (BF16 or F32).
pub const EXPECTED_UNQUANTIZED_WEIGHTS: usize = EXPECTED_WEIGHTS - EXPECTED_QUANTIZED_WEIGHTS;

#[cfg(test)]
mod bf16_revert_tests {
    use super::*;

    const LINEARS: [(&str, LinearProj); 10] = [
        ("self_attn.q_a_proj.weight", LinearProj::QA),
        ("self_attn.kv_a_proj_with_mqa.weight", LinearProj::KvA),
        ("self_attn.q_b_proj.weight", LinearProj::QB),
        ("self_attn.o_proj.weight", LinearProj::O),
        ("self_attn.linear_gate.weight", LinearProj::Gate),
        ("mlp.gate_proj.weight", LinearProj::DenseMlpGate),
        ("mlp.up_proj.weight", LinearProj::DenseMlpUp),
        ("mlp.down_proj.weight", LinearProj::DenseMlpDown),
        ("mlp.routed_expert_down_proj.weight", LinearProj::RoutedDown),
        ("mlp.routed_expert_up_proj.weight", LinearProj::RoutedUp),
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

    /// Every BF16 linear of every layer: served at BF16 exactly where the table reverts its family
    /// (and the checkpoint ships it in BF16), cast to FP8 everywhere else; the counts follow.
    #[test]
    fn every_bf16_linear_follows_the_revert_table() {
        let mut counted = [0usize; 3];
        for layer in 0..crate::hy4f_contract::LAYERS as u16 {
            for (tail, proj) in LINEARS {
                let name = format!("model.layers.{layer}.{tail}");
                let is_dense_mlp = matches!(
                    proj,
                    LinearProj::DenseMlpGate | LinearProj::DenseMlpUp | LinearProj::DenseMlpDown
                );
                let is_latent_moe = matches!(proj, LinearProj::RoutedDown | LinearProj::RoutedUp);
                if (is_dense_mlp && layer >= crate::hy4f_contract::FIRST_DENSE)
                    || (is_latent_moe && layer < crate::hy4f_contract::FIRST_DENSE)
                {
                    continue;
                }
                let family = linear_family(proj).unwrap();
                let role = classify(&name);
                if reverted(layer, family) {
                    assert_eq!(role, TensorRole::Bf16Linear { layer, proj }, "{name}");
                    assert!(served_bf16_role(&role) && role.label() == "bf16.linear", "{name}");
                    counted[0] += 1;
                } else {
                    assert_eq!(role, TensorRole::Fp8Linear { layer, proj }, "{name}");
                    assert!(role.is_fp8(), "{name}");
                }
            }
            for (tail, proj) in INDEXER {
                if !full_indexer_layer(layer) {
                    continue;
                }
                let name = format!("model.layers.{layer}.{tail}");
                let role = classify(&name);
                if reverted(layer, Bf16Family::Indexer) {
                    assert_eq!(role, TensorRole::Bf16Indexer { layer, proj }, "{name}");
                    assert!(served_bf16_role(&role) && role.label() == "bf16.indexer", "{name}");
                    counted[1] += 1;
                } else {
                    assert_eq!(role, TensorRole::Fp8Indexer { layer, proj }, "{name}");
                    assert!(role.cast_at_load(), "{name}");
                }
            }
            for (tail, proj) in SHARED {
                if layer < crate::hy4f_contract::FIRST_DENSE {
                    continue;
                }
                let name = format!("model.layers.{layer}.{tail}");
                let role = classify(&name);
                if reverted(layer, Bf16Family::SharedExperts) {
                    assert_eq!(role, TensorRole::Bf16SharedExpert { layer, proj }, "{name}");
                    assert!(served_bf16_role(&role) && role.label() == "bf16.shared_expert", "{name}");
                    counted[2] += 1;
                } else {
                    assert_eq!(role, TensorRole::Fp8SharedExpert { layer, proj }, "{name}");
                    assert!(role.cast_at_load(), "{name}");
                }
            }
        }
        assert_eq!(
            counted,
            [EXPECTED_BF16_LINEAR_WEIGHTS, EXPECTED_BF16_INDEXER_WEIGHTS, EXPECTED_BF16_SHARED_WEIGHTS]
        );
        // kv_b_proj keeps its own BF16 rule (the absorbed bmm) on every layer.
        let kv_b = classify("model.layers.0.self_attn.kv_b_proj.weight");
        assert_eq!(kv_b, TensorRole::Fp8Linear { layer: 0, proj: LinearProj::KvB });
        assert_eq!((kv_b.label(), kv_b.is_fp8(), kv_b.cast_at_load()), ("bf16.kv_b", false, false));
        // The checkpoint's FP8 o_proj and linear_gate (layers 1 to 41) are never served at BF16.
        for layer in [1u16, 41] {
            assert!(classify(&format!("model.layers.{layer}.self_attn.o_proj.weight")).carries_block_scale());
        }
    }

    /// The table as shipped: Hy4f keeps all checkpoint-BF16 trunk linears in exact BF16 (0 casts).
    #[test]
    fn the_shipped_table_is_the_shared_experts() {
        assert_eq!(
            BF16_REVERT,
            &[Bf16Revert { first: 0, last: 41, families: &Bf16Family::ALL }]
        );
        assert_eq!(EXPECTED_CAST_WEIGHTS, 0);
        assert_eq!(EXPECTED_BF16_SHARED_WEIGHTS, 123);
        for (name, role) in [
            ("model.layers.0.self_attn.q_a_proj.weight", TensorRole::Bf16Linear { layer: 0, proj: LinearProj::QA }),
            ("model.layers.0.mlp.down_proj.weight", TensorRole::Bf16Linear { layer: 0, proj: LinearProj::DenseMlpDown }),
            ("model.layers.1.self_attn.q_a_proj.weight", TensorRole::Bf16Linear { layer: 1, proj: LinearProj::QA }),
            ("model.layers.1.self_attn.o_proj.weight", TensorRole::Fp8Linear { layer: 1, proj: LinearProj::O }),
            ("model.layers.1.mlp.shared_experts.gate_proj.weight", TensorRole::Bf16SharedExpert { layer: 1, proj: ExpertProj::Gate }),
            ("model.layers.41.mlp.shared_experts.down_proj.weight", TensorRole::Bf16SharedExpert { layer: 41, proj: ExpertProj::Down }),
        ] {
            assert_eq!(classify(name), role, "{name}");
        }
    }

    #[test]
    fn candidate_tables_count_with_the_same_rules() {
        use Bf16Family::*;
        let all_qkv: &[Bf16Revert] = &[
            Bf16Revert { first: 0, last: 0, families: &Bf16Family::ALL },
            Bf16Revert { first: 0, last: 41, families: &[QkvA, QueryB] },
        ];
        let linears: usize = [QkvA, QueryB, OutGate, DenseMlp].iter().map(|&f| reverted_weights_in(all_qkv, f)).sum();
        assert_eq!((linears, reverted_weights_in(all_qkv, Indexer), reverted_weights_in(all_qkv, SharedExperts)), (90, 2, 0));
        let with_shared: &[Bf16Revert] = &[
            Bf16Revert { first: 0, last: 0, families: &Bf16Family::ALL },
            Bf16Revert { first: 1, last: 41, families: &[SharedExperts] },
        ];
        assert_eq!(reverted_weights_in(with_shared, SharedExperts), 123);
        let first_four: &[Bf16Revert] = &[Bf16Revert { first: 0, last: 3, families: &Bf16Family::ALL }];
        assert!(!reverted_in(first_four, 2, OutGate) && reverted_in(first_four, 0, OutGate));
    }
}
