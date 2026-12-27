//! The GLM-5.3 checkpoint key registry.
//!
//! Maps a tensor name to the role the loader must give it. The authority is the
//! tensor name plus the presence of a `weight_scale_inv` sibling -- **not**
//! `quantization_config.modules_to_not_convert`, which in the official config
//! carries 22 dead `indexers_proj` entries and misses the 22 real unquantized
//! `indexer.weights_proj` tensors (measured). That table is used only as a redundant
//! cross-check, see [`crate::weights::plan::cross_check_not_convert`].
//!
//! Shape of the checkpoint, from the official `model.safetensors.index.json`
//! (118 629 entries = 59 585 weights + 59 044 scales):
//!
//! | role | count |
//! | -- | --: |
//! | routed experts (`mlp.experts.N.{gate,up,down}_proj`) | 19 456 = 256 x 76 |
//! | attention projections / norms (layers 0..=78) | 79 each |
//! | `mlp.gate` + `e_score_correction_bias` + `shared_experts.*` (layers 3..=78) | 76 each |
//! | indexer `{wk, wq_b, weights_proj, k_norm}` (21 full layers + layer 78) | 22 each |
//! | dense MLP (`mlp.{gate,up,down}_proj`, layers 0..=2) | 3 each, also FP8 |
//! | `embed_tokens` / `norm` / `lm_head` | 1 each |
//! | MTP artifacts `eh_proj` / `enorm` / `hnorm` / `shared_head.norm` | 1 each |

use super::safetensors::Dtype;

/// Which projection of a dense attention or MLP block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearProj {
    QA,
    QB,
    KvA,
    KvB,
    O,
    /// Dense (layers 0..=2) MLP.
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

/// What the loader must do with one tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorRole {
    /// Block-FP8 dense/attention projection (kept FP8 on the device).
    Fp8Linear { layer: u16, proj: LinearProj },
    /// Unquantized BF16 attention projection (e.g. GLM-5.3-Flash `kv_b_proj`).
    Bf16Linear { layer: u16, proj: LinearProj },
    /// Block-FP8 indexer projection.
    Fp8Indexer { layer: u16, proj: IndexerProj },
    /// Unquantized BF16 compressed-indexer projection or kpool tensor (`wk`, `wq_b`, `compress_gate`, `compress_ape`).
    Bf16Indexer { layer: u16 },
    /// Unquantized BF16 KDA linear-attention tensor (`q/k/v/b/f_a/f_b/g_a/g_b/o_proj`, conv1d, o_norm).
    Bf16Kda { layer: u16 },
    /// FP32 KDA linear-attention parameter (`A_log`, `dt_bias`).
    Fp32Kda { layer: u16 },
    /// BF16 4-stream mHC projection (`hc_{attn,ffn}_fn`).
    Bf16Mhc { layer: u16 },
    /// FP32 4-stream mHC parameters (`hc_{attn,ffn}_{base,scale}`).
    Fp32Mhc { layer: u16 },
    /// Vision tower tensor (`model.visual.*`, loaded by `glm53f-vit`).
    Vision,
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
    /// BF16 `indexer.weights_proj` -- the tensor `modules_to_not_convert`
    /// fails to cover; must stay high precision (transformers pins it in fp32
    /// for the forward, the checkpoint stores BF16).
    Bf16IndexerWeightsProj { layer: u16 },
    /// BF16 router weight (`mlp.gate.weight`).
    Bf16RouterWeight { layer: u16 },
    /// F32 router correction bias (`mlp.gate.e_score_correction_bias`).
    Fp32RouterBias { layer: u16 },
    /// One of the four MTP artifacts.
    Bf16MtpArtifact { kind: MtpKind },
    Embedding,
    LmHead,
    /// A name no rule covers; the loader refuses it unless explicitly allowed.
    Unknown(String),
}

impl TensorRole {
    /// True for every role that carries a `weight_scale_inv` sibling.
    pub fn is_fp8(&self) -> bool {
        matches!(
            self,
            TensorRole::Fp8Linear { .. }
                | TensorRole::Fp8Indexer { .. }
                | TensorRole::Fp8Expert { .. }
                | TensorRole::Fp8SharedExpert { .. }
        )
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
            | TensorRole::Bf16Linear { layer, .. }
            | TensorRole::Fp8Indexer { layer, .. }
            | TensorRole::Bf16Indexer { layer }
            | TensorRole::Bf16Kda { layer }
            | TensorRole::Fp32Kda { layer }
            | TensorRole::Bf16Mhc { layer }
            | TensorRole::Fp32Mhc { layer }
            | TensorRole::Fp8Expert { layer, .. }
            | TensorRole::Fp8SharedExpert { layer, .. }
            | TensorRole::Bf16IndexerWeightsProj { layer }
            | TensorRole::Bf16RouterWeight { layer }
            | TensorRole::Fp32RouterBias { layer } => Some(*layer),
            TensorRole::Bf16Norm { layer, .. } => *layer,
            _ => None,
        }
    }

    /// Short stable label used in plan summaries and lane logs.
    pub fn label(&self) -> &'static str {
        match self {
            TensorRole::Fp8Linear { .. } => "fp8.linear",
            TensorRole::Bf16Linear { .. } => "bf16.linear",
            TensorRole::Fp8Indexer { .. } => "fp8.indexer",
            TensorRole::Bf16Indexer { .. } => "bf16.indexer",
            TensorRole::Bf16Kda { .. } => "bf16.kda",
            TensorRole::Fp32Kda { .. } => "f32.kda",
            TensorRole::Bf16Mhc { .. } => "bf16.mhc",
            TensorRole::Fp32Mhc { .. } => "f32.mhc",
            TensorRole::Vision => "bf16.vision",
            TensorRole::Fp8Expert { .. } => "fp8.expert",
            TensorRole::Fp8SharedExpert { .. } => "fp8.shared_expert",
            TensorRole::Bf16Norm { .. } => "bf16.norm",
            TensorRole::Bf16IndexerWeightsProj { .. } => "bf16.indexer.weights_proj",
            TensorRole::Bf16RouterWeight { .. } => "bf16.router",
            TensorRole::Fp32RouterBias { .. } => "f32.router_bias",
            TensorRole::Bf16MtpArtifact { .. } => "bf16.mtp",
            TensorRole::Embedding => "bf16.embed",
            TensorRole::LmHead => "bf16.lm_head",
            TensorRole::Unknown(_) => "unknown",
        }
    }

    /// The dtype the plan loads this role as, or `None` for a name no rule covers.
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
            TensorRole::Fp8Linear { .. }
            | TensorRole::Fp8Indexer { .. }
            | TensorRole::Fp8Expert { .. }
            | TensorRole::Fp8SharedExpert { .. } => Some(Dtype::F8E4M3),
            TensorRole::Bf16Linear { .. }
            | TensorRole::Bf16Indexer { .. }
            | TensorRole::Bf16Kda { .. }
            | TensorRole::Bf16Mhc { .. }
            | TensorRole::Vision
            | TensorRole::Bf16Norm { .. }
            | TensorRole::Bf16IndexerWeightsProj { .. }
            | TensorRole::Bf16RouterWeight { .. }
            | TensorRole::Bf16MtpArtifact { .. }
            | TensorRole::Embedding
            | TensorRole::LmHead => Some(Dtype::BF16),
            TensorRole::Fp32RouterBias { .. }
            | TensorRole::Fp32Kda { .. }
            | TensorRole::Fp32Mhc { .. } => Some(Dtype::F32),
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
        )
    }
}

/// Suffix that marks a block-scale tensor (the name is upstream's, kept as is).
pub const SCALE_SUFFIX: &str = "_scale_inv";

/// True when `name` is a block-scale tensor rather than a weight.
pub fn is_scale_name(name: &str) -> bool {
    name.ends_with(SCALE_SUFFIX)
}

/// The weight name a scale tensor belongs to.
pub fn scale_base_name(scale_name: &str) -> Option<&str> {
    scale_name.strip_suffix(SCALE_SUFFIX)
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

fn classify_layer(layer: u16, tail: &str, full: &str, is_flash: bool) -> TensorRole {
    // GLM-5.3-Flash KDA layers have BF16 self_attn.o_proj.weight (whereas DSA layers have FP8).
    if is_flash && tail == "self_attn.o_proj.weight" && crate::flash_contract::is_kda_layer(layer as usize) {
        return TensorRole::Bf16Kda { layer };
    }
    if is_flash && tail == "self_attn.kv_b_proj.weight" {
        return TensorRole::Bf16Linear { layer, proj: LinearProj::KvB };
    }
    if let Some(proj) = linear_from_suffix(tail) {
        return TensorRole::Fp8Linear { layer, proj };
    }
    if let Some(kind) = norm_from_tail(tail) {
        return TensorRole::Bf16Norm {
            layer: Some(layer),
            kind,
        };
    }
    match tail {
        "self_attn.indexer.wk.weight" => {
            if is_flash {
                TensorRole::Bf16Indexer { layer }
            } else {
                TensorRole::Fp8Indexer { layer, proj: IndexerProj::Wk }
            }
        }
        "self_attn.indexer.wq_b.weight" => {
            if is_flash {
                TensorRole::Bf16Indexer { layer }
            } else {
                TensorRole::Fp8Indexer { layer, proj: IndexerProj::WqB }
            }
        }
        "self_attn.indexer.index_kpool_compress_gate"
        | "self_attn.indexer.index_kpool_compress_ape" => TensorRole::Bf16Indexer { layer },
        "self_attn.indexer.weights_proj.weight" => {
            TensorRole::Bf16IndexerWeightsProj { layer }
        }
        "self_attn.q_proj.weight"
        | "self_attn.k_proj.weight"
        | "self_attn.v_proj.weight"
        | "self_attn.b_proj.weight"
        | "self_attn.f_a_proj.weight"
        | "self_attn.f_b_proj.weight"
        | "self_attn.g_a_proj.weight"
        | "self_attn.g_b_proj.weight"
        | "self_attn.q_conv1d.weight"
        | "self_attn.k_conv1d.weight"
        | "self_attn.v_conv1d.weight"
        | "self_attn.o_norm.weight" => TensorRole::Bf16Kda { layer },
        "self_attn.A_log" | "self_attn.dt_bias" => TensorRole::Fp32Kda { layer },
        "hc_attn_fn" | "hc_ffn_fn" => TensorRole::Bf16Mhc { layer },
        "hc_attn_base" | "hc_attn_scale" | "hc_ffn_base" | "hc_ffn_scale" => {
            TensorRole::Fp32Mhc { layer }
        }
        "mlp.gate.weight" => TensorRole::Bf16RouterWeight { layer },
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
                    return TensorRole::Fp8SharedExpert { layer, proj };
                }
            }
            TensorRole::Unknown(full.to_string())
        }
    }
}

/// Classify one weight name (pass the name *without* the `_scale_inv` suffix).
pub fn classify(name: &str) -> TensorRole {
    if name.starts_with("model.visual.") {
        return TensorRole::Vision;
    }
    if let Some(rest) = name.strip_prefix("model.language_model.layers.") {
        if let Some((layer, tail)) = rest.split_once('.') {
            if let Ok(layer) = layer.parse::<u16>() {
                return classify_layer(layer, tail, name, true);
            }
        }
        return TensorRole::Unknown(name.to_string());
    }
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((layer, tail)) = rest.split_once('.') {
            if let Ok(layer) = layer.parse::<u16>() {
                return classify_layer(layer, tail, name, false);
            }
        }
        return TensorRole::Unknown(name.to_string());
    }
    match name {
        "model.embed_tokens.weight" | "model.language_model.embed_tokens.weight" => {
            TensorRole::Embedding
        }
        "model.norm.weight" | "model.language_model.norm.weight" => TensorRole::Bf16Norm {
            layer: None,
            kind: NormKind::Final,
        },
        "lm_head.weight" => TensorRole::LmHead,
        _ => TensorRole::Unknown(name.to_string()),
    }
}

/// Expected total (weights + scales) from the official index, for the loader's
/// completeness equation. Kept here so the test and the runtime check share one
/// source.
pub const EXPECTED_TOTAL_TENSORS: usize = 118_629;
/// Weights excluding every `_scale_inv` entry.
pub const EXPECTED_WEIGHTS: usize = 59_585;
/// Weights carrying a `weight_scale_inv` sibling.
pub const EXPECTED_QUANTIZED_WEIGHTS: usize = 59_044;
/// Weights stored at high precision (541 tensors).
pub const EXPECTED_UNQUANTIZED_WEIGHTS: usize = 541;
/// `indexer.weights_proj` tensors that `modules_to_not_convert` fails to cover.
pub const EXPECTED_NOT_CONVERT_GAP: usize = 22;
