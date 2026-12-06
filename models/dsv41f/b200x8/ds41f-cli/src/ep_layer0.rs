//! The layer-0 exercise: text layer 0 through the EP path, on the file-mapped host
//! transport.
//!
//! The first step of the 8-GPU port: text layer 0 through expert parallelism, gated against
//! DeepInfer's layer 0 on the same inputs.
//!
//! What runs
//! ---------
//! One text layer, in two paths over the same inputs and the same weights:
//!
//! * **Single-rank** — attention on each source rank's token block, the gate,
//!   then the routed mixture accumulated per expert in ascending global expert
//!   id (the order the existing O0 reference's MoE loop uses), the shared expert
//!   added once, then the tail. No transport at all.
//! * **EP** — eight ranks of the file-mapped transport
//!   ([`ds41f_shim::ep`], [`Mode::Host`]). Each rank computes attention for its
//!   own tokens, its own gate rows, dispatches them into the ranks that own
//!   their top-k experts, runs a grouped expert stage over **its own 48
//!   experts** with the router weight applied there, combines the per-(token,
//!   rank) partials in ascending rank order with the shared expert as bias added
//!   once, and applies the tail to its own tokens.
//!
//! The exercise is deliberately host-only and f32. The question it answers is
//! whether the routing, ownership, offset and summation-order wiring is right,
//! and those are element-type independent; the cudaIpc body and its kernels are
//! the device transport's compile-checked artefact, not this module's.
//!
//! The checkpoint is synthetic
//! ---------------------------
//! The real 475 GiB checkpoint lives on the GPU node, so this module generates a
//! safetensors checkpoint with layer 0's tensor graph at reduced widths
//! (`hidden` 64, `inter` 16) and the checkpoint's real expert geometry (384
//! routed experts, top-k 6, EP8 => 48 per rank). The rank shard plan is
//! [`ds41f_weights::ep_shard`]'s, built from that checkpoint, and each rank
//! reads only the tensors that plan says it owns — so "rank r has the weights
//! of experts [48r, 48r+48)" is checked against the same code the real loader
//! uses, not restated here.
//!
//! Three implementations, and which pair each test compares
//! -------------------------------------------------------
//! There are three MoE implementations in this tree: the single-rank path
//! (this module), the EP path (this module + the transport), and the host reference's
//! [`ds41f_ops::ep_dispatch::moe_reference`]. They differ only in association
//! order:
//!
//! * single-rank: per expert ascending, terms of one token added in expert order;
//! * the host reference: per slot, terms added in the gate's slot order;
//! * EP: per (token, rank) partial (local expert ascending, which is global
//!   expert ascending inside a rank), then partials in ascending rank order.
//!
//! The EP and single-rank orders coincide whenever no rank owns two of a
//! token's experts, and differ otherwise; that is why the equality is
//! toleranced, never bitwise. Every test names the two implementations it
//! compares in its own doc comment.
//!
//! Tolerance
//! ---------
//! The host reference's tolerances, reused rather than redefined: [`IDENTITY_ABS_TOL`] (1e-6) plus
//! [`IDENTITY_REL_TOL`] (1e-6) against `max(|got|, |want|)`. The tests print the
//! observed `max_abs` and `max_rel`.
//!
//! Typed values, not ambient switches
//! ----------------------------------
//! [`Fault`] is a value the caller passes, not an environment variable; the
//! transport body is the typed [`Mode`] that this module refuses to run unless
//! it is [`Mode::Host`]; and the red proof's sabotage is a match arm in the
//! dispatch input, not an edit to the delivered dispatch.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void, CString};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::OnceLock;

use serde_json::{json, Value};

use ds41f_ops::ep_dispatch as reference;
use ds41f_ops::ep_dispatch::{IDENTITY_ABS_TOL, IDENTITY_REL_TOL};
use ds41f_shim::ep::{self, Geometry, Layout, Mode, PeerConfig, MAX_RANKS};
use ds41f_shim::Tensor;
use ds41f_sys::abi::dtype;
use ds41f_weights::ep_shard::{self, Block, EpGeometry, ExpertFamily, RankShard};
use ds41f_weights::plan::{self, Spec};

use crate::ref_layer0::gate_decision;
use crate::tapio::{bf16_round, bf16_to_f32, f32_to_bf16, sha256_hex};

/// Router scale of the V4.1 checkpoint (`routed_scaling_factor`).
const ROUTED_SCALE: f32 = 2.5;
/// The checkpoint's `norm_topk_prob`: the selected weights are renormalised.
const NORM_TOPK: bool = true;
/// SwiGLU clamp of the V4.1 recipe (`activation_clamp`).
const SWIGLU_CLAMP: f32 = 10.0;
/// RMSNorm epsilon of the V4.1 recipe.
const EPS: f32 = 1e-20;
/// Text-layer routed experts of the checkpoint.
const N_ROUTED: usize = 384;
/// Text-layer MTP routed experts; only `EpGeometry` needs them.
const N_ROUTED_MTP: usize = 128;

/// Text layer 1, the Engram layer. The layer-1 exercise lives in
/// its own file (a submodule of this one, so a child module can use this
/// module's helpers without widening their visibility for the whole crate):
/// the Engram tables are the one large structure that is not replicated, and
/// their row remap needs more room to be stated than this module should carry.
mod layer1;

/// The four-layer walk: layers 0..3, including the first consumer layer, through both
/// paths. A sibling submodule for the same reason as `layer1`: the cross-layer
/// cache and its producer/consumer stages are more room than this module should
/// carry, and a child module can use its helpers without widening them.
mod walk;

/// The `Geo` the walk's delivered entries take (rope, epsilon, window). Built
/// from the fixture's reduced widths and the checkpoint's rope constants.
use crate::layer0::Geo;


// ---------------------------------------------------------------------------
// geometry
// ---------------------------------------------------------------------------

/// The layer-0 shape this exercise runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Hidden width of one token row.
    pub hidden: usize,
    /// Routed-expert intermediate width.
    pub inter: usize,
    /// Routed experts of the text layer (the checkpoint's 384).
    pub n_routed: usize,
    /// Experts selected per token (the checkpoint's 6).
    pub topk: usize,
    /// EP world size.
    pub ranks: usize,
    /// Tokens each source rank contributes; ragged, and the length is `ranks`.
    pub tokens_per_rank: Vec<usize>,
    /// Per-expert row alignment; 128 is DeepGEMM's contiguous-layout value.
    pub expert_alignment: usize,
    /// Seed of the deterministic weight/input generator.
    pub seed: u32,
}

impl Shape {
    /// The shape the tests run: the real expert geometry, reduced widths.
    ///
    /// Ragged token counts are deliberate: `src_token_global = src_rank *
    /// max_tokens_per_rank + src_local` leaves a hole in the index space when a
    /// rank has fewer tokens than the maximum, and the row order test depends on
    /// that hole being part of the contract rather than slack.
    pub fn small() -> Self {
        Self {
            hidden: 64,
            inter: 16,
            n_routed: N_ROUTED,
            topk: 6,
            ranks: 8,
            tokens_per_rank: vec![13, 16, 11, 15, 14, 12, 16, 10],
            expert_alignment: 128,
            seed: 0x41f0_0031,
        }
    }

    /// A shape with `tokens` tokens on every rank.
    pub fn uniform(ranks: usize, tokens: usize, seed: u32) -> Self {
        let mut shape = Self::small();
        shape.ranks = ranks;
        shape.tokens_per_rank = vec![tokens; ranks];
        shape.seed = seed;
        shape
    }

    pub fn tokens(&self) -> usize {
        self.tokens_per_rank.iter().sum()
    }

    pub fn max_tokens_per_rank(&self) -> usize {
        self.tokens_per_rank.iter().copied().max().unwrap_or(0)
    }

    pub fn experts_per_rank(&self) -> usize {
        self.n_routed / self.ranks
    }

    /// Reject a shape the layer or the transport cannot express.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden == 0 || self.inter == 0 {
            return Err("shape: hidden and inter must be positive".to_string());
        }
        if self.tokens_per_rank.len() != self.ranks {
            return Err(format!(
                "shape: {} token counts for {} ranks",
                self.tokens_per_rank.len(),
                self.ranks
            ));
        }
        if self.tokens_per_rank.iter().any(|count| *count == 0) {
            return Err("shape: every rank needs at least one token".to_string());
        }
        if self.ranks == 0 || self.ranks > MAX_RANKS {
            return Err(format!("shape: {} ranks outside 1..={MAX_RANKS}", self.ranks));
        }
        if self.n_routed % self.ranks != 0 {
            return Err(format!(
                "shape: {} experts do not split over {} ranks",
                self.n_routed, self.ranks
            ));
        }
        if self.topk == 0 || self.topk > self.n_routed {
            return Err(format!("shape: topk {} outside 1..={}", self.topk, self.n_routed));
        }
        if self.expert_alignment == 0 {
            return Err("shape: expert_alignment must be positive".to_string());
        }
        Ok(())
    }

    /// The transport geometry; every rank passes byte-identical values.
    pub fn geometry(&self) -> Geometry {
        Geometry::new(
            self.ranks as i32,
            self.n_routed as i32,
            self.topk as i32,
            self.hidden as i32,
            self.max_tokens_per_rank() as i32,
            self.expert_alignment as i32,
        )
    }

    /// The stage-2.1 layout of the same geometry, for `moe_reference`.
    pub fn reference_layout(&self) -> Result<reference::EPLayout, String> {
        reference::EPLayout::new(
            self.n_routed,
            self.ranks,
            self.topk,
            self.hidden,
            self.expert_alignment,
            self.max_tokens_per_rank(),
        )
    }

    /// Global index of the first token of `rank` (the token array is the
    /// concatenation of the source ranks' buffers in rank order).
    pub fn token_base(&self, rank: usize) -> usize {
        self.tokens_per_rank[..rank].iter().sum()
    }
}

// ---------------------------------------------------------------------------
// deterministic numerics
// ---------------------------------------------------------------------------

/// A deterministic LCG (the Numerical Recipes constants), so the fixture is the
/// same on every host and a digest is comparable.
struct Lcg(u32);

impl Lcg {
    fn new(seed: u32) -> Self {
        Self(seed)
    }

    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 >> 8) as f32) / 16_777_216.0
    }

    fn symmetric(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }

    /// One bf16-representable value in `[-scale, scale)`.
    fn scaled(&mut self, scale: f32) -> f32 {
        bf16_round(self.symmetric() * scale)
    }

    fn vector(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.scaled(scale)).collect()
    }
}

/// Left-to-right f32 dot product of two equal-length slices.
///
/// The loop order is part of the contract: both paths call this function, so a
/// given (expert, token) pair produces the same bits on both sides and the only
/// difference the equality test can see is the association of the *sum* of a
/// token's expert terms.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot: length mismatch");
    let mut acc = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// `y[o] = W[o, :] . x`, contiguous row-major `W`.
fn project(weights: &[f32], out_cols: usize, in_cols: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(weights.len(), out_cols * in_cols);
    debug_assert_eq!(x.len(), in_cols);
    (0..out_cols)
        .map(|row| dot(&weights[row * in_cols..(row + 1) * in_cols], x))
        .collect()
}

/// RMSNorm of one row: `x * (1/sqrt(mean(x^2) + eps)) * weight`.
fn rms_norm_row(x: &[f32], weight: &[f32]) -> Vec<f32> {
    debug_assert_eq!(x.len(), weight.len(), "rms_norm_row: length mismatch");
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + EPS).sqrt();
    x.iter()
        .zip(weight)
        .map(|(v, w)| *v * scale * w)
        .collect()
}

/// RMSNorm of `[tokens, hidden]`.
fn rms_norm_tokens(x: &[f32], weight: &[f32], hidden: usize) -> Vec<f32> {
    x.chunks_exact(hidden)
        .flat_map(|row| rms_norm_row(row, weight))
        .collect()
}

// ---------------------------------------------------------------------------
// weights
// ---------------------------------------------------------------------------

/// One routed or shared expert: `w1`/`w3` are `[inter, hidden]`, `w2` is
/// `[hidden, inter]`, all row-major f32.
#[derive(Clone, Debug)]
pub struct ExpertW {
    pub w1: Vec<f32>,
    pub w3: Vec<f32>,
    pub w2: Vec<f32>,
}

impl ExpertW {
    /// Gate, up, SwiGLU with the recipe's clamp, then down. Pure and identical
    /// on both paths.
    fn forward(&self, x: &[f32], shape: &Shape) -> Vec<f32> {
        let mut act = vec![0.0f32; shape.inter];
        for i in 0..shape.inter {
            let gate = project_gate(&self.w1, i, shape, x).clamp(-SWIGLU_CLAMP, SWIGLU_CLAMP);
            let up = project_gate(&self.w3, i, shape, x).clamp(-SWIGLU_CLAMP, SWIGLU_CLAMP);
            let silu = gate / (1.0 + (-gate).exp());
            act[i] = silu * up;
        }
        let mut y = vec![0.0f32; shape.hidden];
        for h in 0..shape.hidden {
            y[h] = dot(&self.w2[h * shape.inter..(h + 1) * shape.inter], &act);
        }
        y
    }
}

/// One row of a `[inter, hidden]` projection for `x` of `[hidden]`.
fn project_gate(weights: &[f32], row: usize, shape: &Shape, x: &[f32]) -> f32 {
    dot(&weights[row * shape.hidden..(row + 1) * shape.hidden], x)
}

/// The replicated attention projections. The names in the synthetic checkpoint
/// are the checkpoint's attention names; at these widths they are plain
/// `[hidden, hidden]` maps.
#[derive(Clone, Debug)]
pub struct AttnW {
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
}

/// Everything one rank's plan says it needs, loaded from the checkpoint.
pub struct RankWeights {
    /// The ordinary attention maps. `None` on a consumer layer: its attention is
    /// the cross-layer one, and the checkpoint has no `[hidden, hidden]`
    /// `attn.wkv` on such a layer to load (it carries the 512-wide store).
    pub attn: Option<AttnW>,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub out_norm: Vec<f32>,
    pub gate_w: Vec<f32>,
    pub gate_bias: Vec<f32>,
    pub shared: ExpertW,
    /// Keyed by global expert id; the EP path holds its own slice, the
    /// single-rank path holds all of them.
    pub experts: BTreeMap<usize, ExpertW>,
    /// On an Engram layer, this rank's Engram residency: its own slice of each
    /// table, the hook's replicated tensors, and the file handle a peer row is
    /// fetched through. `None` on the layers that do not mount the hook.
    pub engram: Option<layer1::RankEngram>,
    /// On the cross-layer layers, the producer's or the consumer's tensors: what
    /// this rank reads to publish or to attend the shared rows.
    pub cross: Option<walk::OwnedCross>,
}

/// The full checkpoint image the single-rank path reads.
#[derive(Clone, Debug)]
pub struct Weights {
    pub attn: AttnW,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub out_norm: Vec<f32>,
    pub gate_w: Vec<f32>,
    pub gate_bias: Vec<f32>,
    pub shared: ExpertW,
    pub experts: BTreeMap<usize, ExpertW>,
}

impl Weights {
    /// Deterministic bf16-representable weights at O(1) magnitudes.
    fn generate(shape: &Shape, rng: &mut Lcg) -> Weights {
        let h = shape.hidden;
        let i = shape.inter;
        let inv_h = 1.0 / (h as f32).sqrt();
        let inv_i = 1.0 / (i as f32).sqrt();
        let attn = AttnW {
            wq: rng.vector(h * h, 0.9 * inv_h),
            wk: rng.vector(h * h, 0.9 * inv_h),
            wv: rng.vector(h * h, 0.9 * inv_h),
            wo: rng.vector(h * h, 0.9 * inv_h),
        };
        let mut experts = BTreeMap::new();
        for expert in 0..shape.n_routed {
            experts.insert(
                expert,
                ExpertW {
                    w1: rng.vector(i * h, 1.1 * inv_h),
                    w3: rng.vector(i * h, 1.1 * inv_h),
                    w2: rng.vector(h * i, 1.4 * inv_i),
                },
            );
        }
        Weights {
            attn,
            attn_norm: rng.vector(h, 0.15).iter().map(|v| bf16_round(1.0 + *v)).collect(),
            ffn_norm: rng.vector(h, 0.15).iter().map(|v| bf16_round(1.0 + *v)).collect(),
            out_norm: rng.vector(h, 0.15).iter().map(|v| bf16_round(1.0 + *v)).collect(),
            gate_w: rng.vector(shape.n_routed * h, 1.0 * inv_h),
            gate_bias: rng.vector(shape.n_routed, 0.05),
            shared: ExpertW {
                w1: rng.vector(i * h, 0.8 * inv_h),
                w3: rng.vector(i * h, 0.8 * inv_h),
                w2: rng.vector(h * i, 1.0 * inv_i),
            },
            experts,
        }
    }
}

// ---------------------------------------------------------------------------
// the synthetic checkpoint
// ---------------------------------------------------------------------------

/// One tensor the fixture writes.
struct FixtureTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// The checkpoint plus the in-memory image the single-rank path uses.
pub struct Fixture {
    pub dir: PathBuf,
    pub shape: Shape,
    /// Text layer 0's dense tensors.
    pub weights: Weights,
    /// `[shape.tokens(), hidden]`, bf16-representable.
    pub x: Vec<f32>,
    pub plan: plan::Plan,
    /// Text layer 1's dense tensors and the Engram hook's tensors.
    pub layer1: layer1::Layer1,
    /// Text layers 2 and 3's dense tensors (`[0]` is layer 2). The four-layer walk: layer
    /// 2 is the first producer and layer 3 the first consumer, so the walk needs
    /// both.
    pub cross_weights: Vec<Weights>,
    /// The cross-layer tensors: layer 2's compressor and indexer, layer 3's own
    /// KV store, and the second forward's input.
    pub cross: walk::CrossTensors,
    /// The compressed token ids the Engram hash reads, one per token, in the
    /// same order as `x`.
    pub ids: Vec<usize>,
}

impl Fixture {
    /// The dense weights of one text layer: layers 0..3.
    ///
    /// The layers are separate tensor sets in the checkpoint, so this is a
    /// selection and not a copy: a path that asked for layer 1 and got layer
    /// 0's weights would still produce numbers.
    pub fn text(&self, layer: usize) -> Result<&Weights, String> {
        match layer {
            0 => Ok(&self.weights),
            1 => Ok(&self.layer1.weights),
            2 => self.cross_weights.first().ok_or_else(|| "fixture: layer 2 is absent".to_string()),
            3 => self.cross_weights.get(1).ok_or_else(|| "fixture: layer 3 is absent".to_string()),
            other => Err(format!("fixture: text layer {other} is not generated")),
        }
    }

    /// Layer `layer`'s producer tensors, if it is a producer.
    pub fn producer(&self, layer: usize) -> Option<&walk::ProducerW> {
        if walk::role(layer) == walk::Role::Producer {
            Some(&self.cross.producer)
        } else {
            None
        }
    }

    /// Layer `layer`'s consumer tensors, if it is a consumer.
    pub fn consumer(&self, layer: usize) -> Option<&walk::ConsumerW> {
        if walk::role(layer) == walk::Role::Consumer {
            Some(&self.cross.consumer)
        } else {
            None
        }
    }
}

impl Fixture {
    /// Generates the synthetic checkpoint under a fresh temporary directory.
    pub fn generate(shape: &Shape) -> Result<Fixture, String> {
        shape.validate()?;
        static COUNTER: OnceLock<std::sync::atomic::AtomicU32> = OnceLock::new();
        let counter = COUNTER.get_or_init(|| std::sync::atomic::AtomicU32::new(0));
        let unique = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = scratch::create(std::env::temp_dir().join(format!(
            "dsv41f-stage3-{}-{unique}",
            std::process::id()
        )))?;

        let mut rng = Lcg::new(shape.seed);
        let weights = Weights::generate(shape, &mut rng);
        let x = rng.vector(shape.tokens() * shape.hidden, 1.0);
        // Layer 1 is generated after `x`, from its own streams, so layer 0's
        // weights and inputs are bit-for-bit what they were before the layer-1 exercise was added;
        // that is what lets the pinned single-rank digest still mean "today".
        let layer1 = layer1::Layer1::generate(shape, &weights.out_norm);
        let ids = layer1::generate_ids(shape);
        // Layers 2 and 3 come after every layer-0/1 stream, so neither a layer-0
        // nor a layer-1 byte moves when the walk's layers are added. Their tail
        // norm is the checkpoint's single `norm.weight`, for the reason the layer-1 exercise
        // copies it in: a per-layer tail vector would make the single-rank path
        // normalise by one vector and the EP path by another.
        let mut cross_weights = Vec::with_capacity(2);
        for _ in 2..walk::WALK_LAYERS {
            let mut layer = Weights::generate(shape, &mut rng);
            layer.out_norm = weights.out_norm.clone();
            cross_weights.push(layer);
        }
        let cross = walk::CrossTensors::generate(shape, &mut rng);
        let tensors = fixture_tensors(shape, &weights, &layer1, &cross_weights, &cross);
        write_safetensors(
            &dir.join("model.safetensors"),
            &tensors,
            layer1::TRAILING_ZERO_BYTES,
        )?;
        let plan = plan::build_plan(&dir, &Spec::for_layout(1, 0))?;
        Ok(Fixture { dir, shape: shape.clone(), weights, x, plan, layer1, cross_weights, cross, ids })
    }

    /// The stage-2.3 shard plan of `rank`, built by the delivered code.
    pub fn shard(&self, rank: usize) -> Result<RankShard, String> {
        shard_of(&self.plan, &self.geometry(), rank)
    }

    /// The fixture's own bytes for one expert tensor family; what an owner's
    /// slice of the checkpoint must equal byte for byte.
    pub fn expert_bytes(&self, expert: usize, family: ExpertFamily) -> Vec<u8> {
        let shape = &self.shape;
        let weights = self.weights.experts.get(&expert).expect("fixture expert");
        let values = match family {
            ExpertFamily::W1Weight => weights.w1.as_slice(),
            ExpertFamily::W3Weight => weights.w3.as_slice(),
            ExpertFamily::W2Weight => weights.w2.as_slice(),
            ExpertFamily::W1Scale | ExpertFamily::W3Scale => return vec![UE8M0_ONE; shape.inter],
            ExpertFamily::W2Scale => return vec![UE8M0_ONE; shape.hidden],
        };
        bf16_bytes(values)
    }

    fn geometry(&self) -> EpGeometry {
        EpGeometry::new(self.shape.ranks, N_ROUTED, N_ROUTED_MTP, 0, 0)
            .expect("fixture geometry divides")
    }
}

/// `2^0` as the UE8M0 byte the checkpoint's scale tensors carry.
const UE8M0_ONE: u8 = 127;

fn shard_of(plan: &plan::Plan, geometry: &EpGeometry, rank: usize) -> Result<RankShard, String> {
    ep_shard::build(plan, geometry, rank)
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for value in values {
        out.extend_from_slice(&f32_to_bf16(*value).to_le_bytes());
    }
    out
}

/// One dense text layer's tensors, under `layers.{layer}.`.
///
/// The same function emits every layer, so a name that is misspelled for one
/// layer is misspelled for all of them and the shard plan fails on all of them,
/// instead of one layer quietly reading another's tensor.
///
/// `attention` is false on a layer whose attention operands are the cross-layer
/// consumer's: those layers declare `attn.wkv` at the 512-wide KV store's shape
/// instead of the fixture's `[hidden, hidden]` stand-in, so both cannot exist
/// under one name. The body (norms, gate, shared experts, routed experts) is the
/// same either way.
fn push_text_layer(
    out: &mut Vec<FixtureTensor>,
    layer: usize,
    weights: &Weights,
    shape: &Shape,
    attention: bool,
) {
    let h = shape.hidden;
    let i = shape.inter;
    let prefix = format!("layers.{layer}");
    push_bf16(out, format!("{prefix}.attn_norm.weight"), vec![h], &weights.attn_norm);
    push_bf16(out, format!("{prefix}.ffn_norm.weight"), vec![h], &weights.ffn_norm);
    if attention {
        push_bf16(out, format!("{prefix}.attn.wq_a.weight"), vec![h, h], &weights.attn.wq);
        push_bf16(out, format!("{prefix}.attn.wkv.weight"), vec![h, h], &weights.attn.wk);
        push_bf16(out, format!("{prefix}.attn.wq_b.weight"), vec![h, h], &weights.attn.wv);
        push_bf16(out, format!("{prefix}.attn.wo_a.weight"), vec![h, h], &weights.attn.wo);
    }
    push_bf16(out, format!("{prefix}.ffn.gate.weight"), vec![shape.n_routed, h], &weights.gate_w);
    push_bf16(out, format!("{prefix}.ffn.gate.bias"), vec![shape.n_routed], &weights.gate_bias);
    push_bf16(
        out,
        format!("{prefix}.ffn.shared_experts.w1.weight"),
        vec![i, h],
        &weights.shared.w1,
    );
    push_bf16(
        out,
        format!("{prefix}.ffn.shared_experts.w3.weight"),
        vec![i, h],
        &weights.shared.w3,
    );
    push_bf16(
        out,
        format!("{prefix}.ffn.shared_experts.w2.weight"),
        vec![h, i],
        &weights.shared.w2,
    );
    push_scale(out, format!("{prefix}.ffn.shared_experts.w1.scale"), i);
    push_scale(out, format!("{prefix}.ffn.shared_experts.w3.scale"), i);
    push_scale(out, format!("{prefix}.ffn.shared_experts.w2.scale"), h);
    for expert in 0..shape.n_routed {
        let e = &weights.experts[&expert];
        let at = format!("{prefix}.ffn.experts.{expert}");
        push_bf16(out, format!("{at}.w1.weight"), vec![i, h], &e.w1);
        push_bf16(out, format!("{at}.w2.weight"), vec![h, i], &e.w2);
        push_bf16(out, format!("{at}.w3.weight"), vec![i, h], &e.w3);
        push_scale(out, format!("{at}.w1.scale"), i);
        push_scale(out, format!("{at}.w2.scale"), h);
        push_scale(out, format!("{at}.w3.scale"), i);
    }
}

fn push_bf16(out: &mut Vec<FixtureTensor>, name: String, dims: Vec<usize>, values: &[f32]) {
    out.push(FixtureTensor { name, dtype: "BF16", shape: dims, bytes: bf16_bytes(values) });
}

fn push_scale(out: &mut Vec<FixtureTensor>, name: String, rows: usize) {
    out.push(FixtureTensor {
        name,
        dtype: "F8_E8M0",
        shape: vec![rows, 1],
        bytes: vec![UE8M0_ONE; rows],
    });
}

/// Every tensor of the synthetic checkpoint, in payload order.
///
/// The two Engram tables come last, in an order the red proof depends on: the
/// scale tensor of layer 1, then its weight tensor, then zero padding to the end
/// of the file. A wrong-row read that runs off the weight tensor therefore reads
/// zeros instead of a neighbouring tensor's bytes, so the red proof's magnitude
/// is the defect's and not an artefact of what happened to follow the table.
/// (The delivered read never leaves the table: `place` refuses anything past the
/// last real row.)
fn fixture_tensors(
    shape: &Shape,
    weights: &Weights,
    layer1: &layer1::Layer1,
    cross_weights: &[Weights],
    cross: &walk::CrossTensors,
) -> Vec<FixtureTensor> {
    let h = shape.hidden;
    let mut out = Vec::new();
    push_text_layer(&mut out, 0, weights, shape, true);
    push_text_layer(&mut out, 1, &layer1.weights, shape, true);
    // The two cross-layer layers: layer 2 keeps the ordinary attention maps (it
    // is a producer, and a producer still attends its own block), layer 3 does
    // not -- its attention is the shared-KV one, whose operands are the 512-wide
    // rows below.
    push_text_layer(&mut out, 2, &cross_weights[0], shape, true);
    push_text_layer(&mut out, 3, &cross_weights[1], shape, false);
    cross.push_tensors(&mut out, shape);
    // The Engram hook's replicated tensors: the fused KV projection and the two
    // per-dimension gate weights (`ReplicatedLinear`s in the reference, so every
    // rank holds them).
    let kv_cols = crate::engram_tables::ENTRIES_PER_TOKEN * crate::engram_tables::ROW_DIM;
    push_bf16(
        &mut out,
        "layers.1.engram.wkv.weight".into(),
        vec![h * (layer1::ENGRAM_HC + 1), kv_cols],
        &layer1.hook.wkv,
    );
    push_bf16(
        &mut out,
        "layers.1.engram.q_weight".into(),
        vec![layer1::ENGRAM_HC, h],
        &layer1.hook.wh,
    );
    push_bf16(
        &mut out,
        "layers.1.engram.k_weight".into(),
        vec![layer1::ENGRAM_HC, h],
        &layer1.hook.we,
    );
    push_bf16(&mut out, "norm.weight".into(), vec![h], &weights.out_norm);
    // Two globals of the real checkpoint, so the plan has its global class; the
    // layer does not read them.
    push_bf16(&mut out, "embed.weight".into(), vec![32, h], &vec![0.0f32; 32 * h]);
    push_bf16(&mut out, "head.weight".into(), vec![32, h], &vec![0.0f32; 32 * h]);
    // The Engram tables. Layer 14's table is in the checkpoint because the
    // reference's per-rank residency covers both tables; layer 1's forward never
    // reads it.
    for table in layer1.tables.iter().rev() {
        if table.layer == 14 {
            push_engram_table(&mut out, table);
        }
    }
    for table in layer1.tables.iter() {
        if table.layer == 1 {
            push_engram_scale(&mut out, table);
            push_engram_weight(&mut out, table);
        }
    }
    out
}

fn push_engram_table(out: &mut Vec<FixtureTensor>, table: &layer1::EngramTableBytes) {
    push_engram_scale(out, table);
    push_engram_weight(out, table);
}

/// The weight tensor: `[master_rows, 256]` F8_E4M3, one 256-byte row per master
/// row. A separate tensor from the scale below, at its own file offset.
fn push_engram_weight(out: &mut Vec<FixtureTensor>, table: &layer1::EngramTableBytes) {
    out.push(FixtureTensor {
        name: format!("layers.{}.engram.embed.weight", table.layer),
        dtype: "F8_E4M3",
        shape: vec![table.master_rows, layer1::ENGRAM_ROW_WEIGHT_BYTES],
        bytes: table.weight.clone(),
    });
}

/// The scale tensor: `[master_rows, 8]` F8_E8M0, one 8-byte row per master row.
/// 256 values with one scale per 32 of them is eight scale bytes, and they live
/// in this tensor rather than after the weight bytes of the same row.
fn push_engram_scale(out: &mut Vec<FixtureTensor>, table: &layer1::EngramTableBytes) {
    out.push(FixtureTensor {
        name: format!("layers.{}.engram.embed.scale", table.layer),
        dtype: "F8_E8M0",
        shape: vec![table.master_rows, layer1::ENGRAM_ROW_SCALE_BYTES],
        bytes: table.scale.clone(),
    });
}

/// Writes a single-shard safetensors file: 8-byte header length, JSON header,
/// then the payloads in order, then `trailing` zero bytes.
///
/// The trailing zeros are outside the header's declared ranges, i.e. not a
/// tensor: they exist so a deliberately wrong row address in the red proof reads
/// zeros rather than the next tensor's bytes, which would make the reported
/// magnitude a property of the fixture's layout instead of the defect's.
fn write_safetensors(
    path: &Path,
    tensors: &[FixtureTensor],
    trailing: usize,
) -> Result<(), String> {
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (index, tensor) in tensors.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        let dims: Vec<String> = tensor.shape.iter().map(|v| v.to_string()).collect();
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            tensor.name,
            tensor.dtype,
            dims.join(","),
            offset,
            offset + tensor.bytes.len()
        ));
        offset += tensor.bytes.len();
    }
    header.push('}');

    let mut file_bytes = Vec::with_capacity(8 + header.len() + offset + trailing);
    file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header.as_bytes());
    for tensor in tensors {
        file_bytes.extend_from_slice(&tensor.bytes);
    }
    file_bytes.resize(8 + header.len() + offset + trailing, 0);
    std::fs::write(path, &file_bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// attention, gate, tail: the shared per-token stages
// ---------------------------------------------------------------------------

/// Causal multi-head attention over one source rank's token block.
///
/// Data parallel in this sense: the function takes one rank's
/// own tokens and its own causal mask. Both paths call it on the same block with
/// the same replicated weights, which is why the per-token output is asserted
/// bitwise identical.
fn attention_block(
    weights: &AttnW,
    x: &[f32],
    tokens: usize,
    shape: &Shape,
) -> Result<Vec<f32>, String> {
    let hidden = shape.hidden;
    if x.len() != tokens * hidden {
        return Err(format!("attention: {} floats for {tokens} x {hidden}", x.len()));
    }
    if hidden % 4 != 0 {
        return Err(format!("attention: hidden {hidden} is not a multiple of four heads"));
    }
    let heads = 4usize;
    let head_dim = hidden / heads;
    let mut q = vec![0.0f32; tokens * hidden];
    let mut k = vec![0.0f32; tokens * hidden];
    let mut v = vec![0.0f32; tokens * hidden];
    for t in 0..tokens {
        let row = &x[t * hidden..(t + 1) * hidden];
        q[t * hidden..(t + 1) * hidden].copy_from_slice(&project(&weights.wq, hidden, hidden, row));
        k[t * hidden..(t + 1) * hidden].copy_from_slice(&project(&weights.wk, hidden, hidden, row));
        v[t * hidden..(t + 1) * hidden].copy_from_slice(&project(&weights.wv, hidden, hidden, row));
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attended = vec![0.0f32; tokens * hidden];
    let mut scores = vec![0.0f32; tokens];
    for head in 0..heads {
        let base = head * head_dim;
        for t in 0..tokens {
            let mut max = f32::NEG_INFINITY;
            for j in 0..=t {
                let score = dot(
                    &q[t * hidden + base..t * hidden + base + head_dim],
                    &k[j * hidden + base..j * hidden + base + head_dim],
                ) * scale;
                scores[j] = score;
                if score > max {
                    max = score;
                }
            }
            let mut sum = 0.0f32;
            for j in 0..=t {
                scores[j] = (scores[j] - max).exp();
                sum += scores[j];
            }
            for j in 0..=t {
                let p = scores[j] / sum;
                for d in 0..head_dim {
                    attended[t * hidden + base + d] += p * v[j * hidden + base + d];
                }
            }
        }
    }
    let mut out = vec![0.0f32; tokens * hidden];
    for t in 0..tokens {
        out[t * hidden..(t + 1) * hidden].copy_from_slice(&project(
            &weights.wo,
            hidden,
            hidden,
            &attended[t * hidden..(t + 1) * hidden],
        ));
    }
    Ok(out)
}

/// One gate decision per token, from `ffn_in` rows.
fn gate_tokens(
    gate_w: &[f32],
    gate_bias: &[f32],
    ffn_in: &[f32],
    shape: &Shape,
) -> Vec<(Vec<i64>, Vec<f32>)> {
    let hidden = shape.hidden;
    let tokens = ffn_in.len() / hidden;
    let mut topk_idx = vec![0i64; tokens * shape.topk];
    let mut topk_weights = vec![0.0f32; tokens * shape.topk];
    for t in 0..tokens {
        let row = &ffn_in[t * hidden..(t + 1) * hidden];
        let mut logits = vec![0.0f32; shape.n_routed];
        for expert in 0..shape.n_routed {
            logits[expert] = dot(&gate_w[expert * hidden..(expert + 1) * hidden], row);
        }
        let decision = gate_decision(
            &logits,
            gate_bias,
            shape.topk,
            ROUTED_SCALE,
            NORM_TOPK,
        );
        for (slot, (expert, weight)) in decision
            .selected
            .iter()
            .zip(&decision.weights)
            .enumerate()
        {
            topk_idx[t * shape.topk + slot] = *expert as i64;
            topk_weights[t * shape.topk + slot] = *weight;
        }
    }
    let mut out = Vec::with_capacity(tokens);
    for t in 0..tokens {
        out.push((
            topk_idx[t * shape.topk..(t + 1) * shape.topk].to_vec(),
            topk_weights[t * shape.topk..(t + 1) * shape.topk].to_vec(),
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// the single-rank path
// ---------------------------------------------------------------------------

/// Everything the single-rank path produces, for the comparisons.
pub struct SingleRank {
    /// `[tokens, hidden]` attention projection output (before the residual).
    pub attn: Vec<f32>,
    /// `[tokens, hidden]` MoE input, i.e. the FFN norm applied to `h`.
    pub ffn_in: Vec<f32>,
    /// `[tokens, topk]` gate output, slot order.
    pub topk_idx: Vec<i64>,
    pub topk_weights: Vec<f32>,
    /// `[tokens, hidden]` routed sum + shared expert, no tail.
    pub moe: Vec<f32>,
    /// `[tokens, hidden]` shared expert output alone (the EP path's bias).
    pub shared: Vec<f32>,
    /// `[tokens, hidden]` layer output after the tail norm.
    pub layer: Vec<f32>,
    /// `[tokens, hidden]` residual after the Engram hook, on the layers that
    /// mount it. `None` on layer 0.
    pub engram: Option<Vec<f32>>,
    /// Every Engram row the single-rank path read, in block order. The single
    /// rank holds the whole padded table, so these are the reads that must stay
    /// real-row reads even though its slot ends in alignment rows.
    pub engram_reads: Vec<layer1::EngramRead>,
}

/// Runs one text layer on one rank: attention per source block, the gate, the
/// routed mixture accumulated **per expert in ascending global expert id** (the
/// order the existing O0 reference's MoE loop uses), the shared expert once, the
/// tail. On an Engram layer the hook runs after attention and before the FFN
/// norm, per source block, on the same token ids the EP path uses.
///
/// The input is the fixture's model input, i.e. the stage-3.1/3.2 entry point.
pub fn single_rank_layer(fixture: &Fixture, layer: usize) -> Result<SingleRank, String> {
    Ok(single_rank_layer_on(fixture, layer, &fixture.x, None)?.0)
}

/// The same layer on an arbitrary input: the walk chains each layer's output
/// into the next, so the input cannot be the fixture's model input.
///
/// `cache` is where a consumer reads its source's rows; a producer returns what
/// it published and lets the caller insert it (one publish per key per forward,
/// so the cache is the driver's to mutate, not the layer's).
pub fn single_rank_layer_on(
    fixture: &Fixture,
    layer: usize,
    input: &[f32],
    cache: Option<&walk::CrossLayerCache>,
) -> Result<(SingleRank, Vec<walk::ProduceFacts>, Vec<walk::ConsumeFacts>), String> {
    let shape = &fixture.shape;
    let hidden = shape.hidden;
    let tokens = shape.tokens();
    let weights = fixture.text(layer)?;
    let role = walk::role(layer);
    if input.len() != tokens * hidden {
        return Err(format!(
            "single-rank layer {layer}: {} values for {tokens} x {hidden}",
            input.len()
        ));
    }
    let geo = walk::fixture_geo(shape);

    let mut attn = vec![0.0f32; tokens * hidden];
    let mut h = input.to_vec();
    let mut produced: Vec<walk::ProduceFacts> = Vec::new();
    let mut consumed: Vec<walk::ConsumeFacts> = Vec::new();
    for rank in 0..shape.ranks {
        let base = shape.token_base(rank) * hidden;
        let count = shape.tokens_per_rank[rank];
        let x_block = &input[base..base + count * hidden];
        let attn_in = rms_norm_tokens(x_block, &weights.attn_norm, hidden);
        let block = match role {
            // A consumer's attention is the shared-KV one: the SWA state prefix,
            // its own window rows and its source's compressed rows, through the
            // reference's operand builder. The block index is the shard key,
            // exactly as the rank is on the EP path.
            walk::Role::Consumer => {
                let cache = cache.ok_or_else(|| {
                    format!("single-rank layer {layer}: a consumer needs the cross-layer cache")
                })?;
                let consumer = fixture.consumer(layer).ok_or_else(|| {
                    format!("single-rank layer {layer}: the fixture has no consumer tensors")
                })?;
                let (block, facts) = walk::consumer_attention(
                    layer,
                    rank,
                    count,
                    &attn_in,
                    consumer,
                    shape,
                    &geo,
                    cache,
                    walk::CacheRule::OwnerShard,
                )?;
                consumed.push(facts);
                block
            }
            _ => {
                let attn_w = &weights.attn;
                attention_block(attn_w, &attn_in, count, shape)?
            }
        };
        if role == walk::Role::Producer {
            let producer = fixture.producer(layer).ok_or_else(|| {
                format!("single-rank layer {layer}: the fixture has no producer tensors")
            })?;
            produced.push(walk::produce(layer, rank, count, &attn_in, producer, shape, &geo)?);
        }
        attn[base..base + count * hidden].copy_from_slice(&block);
        for (value, add) in h[base..base + count * hidden].iter_mut().zip(&block) {
            *value += add;
        }
    }

    // The Engram hook: on the layers the checkpoint's `engram_layer_ids` name,
    // applied per source block because that is the token granularity every
    // other per-token stage of this layer runs at. The single-rank path holds
    // the whole table (enp 1, rank 0), so every row is local and the address is
    // the master row itself -- which is exactly the pre-remap expression.
    let mut engram = None;
    let mut engram_reads = Vec::new();
    if layer1::is_engram_layer(layer) {
        let mut state = layer1::EngramState::from_plan(&fixture.plan, 1, 0, layer)?;
        let mut out = h.clone();
        for rank in 0..shape.ranks {
            let base = shape.token_base(rank);
            let count = shape.tokens_per_rank[rank];
            let facts = layer1::hook_block(
                &mut out[base * hidden..(base + count) * hidden],
                count,
                &fixture.ids[base..base + count],
                &fixture.layer1.hook,
                &mut state,
                0,
                layer1::GatherRule::Remapped,
            )?;
            engram_reads.extend(facts.reads);
        }
        engram = Some(out.clone());
        h = out;
    }

    let ffn_in = rms_norm_tokens(&h, &weights.ffn_norm, hidden);

    let per_token = gate_tokens(&weights.gate_w, &weights.gate_bias, &ffn_in, shape);
    let mut topk_idx = Vec::with_capacity(tokens * shape.topk);
    let mut topk_weights = Vec::with_capacity(tokens * shape.topk);
    for (idx, weights) in &per_token {
        topk_idx.extend_from_slice(idx);
        topk_weights.extend_from_slice(weights);
    }

    // Routed mixture: per expert ascending, then per token, then per slot --
    // the accumulation order `ref_layer0`'s S17 loop uses.
    let mut moe = vec![0.0f32; tokens * hidden];
    let mut selected: Vec<usize> = topk_idx.iter().map(|e| *e as usize).collect();
    selected.sort_unstable();
    selected.dedup();
    for expert in selected {
        let weights = weights
            .experts
            .get(&expert)
            .ok_or_else(|| format!("single-rank: no weights for expert {expert}"))?;
        for t in 0..tokens {
            let mut output: Option<Vec<f32>> = None;
            for slot in 0..shape.topk {
                if topk_idx[t * shape.topk + slot] as usize != expert {
                    continue;
                }
                let values = match &output {
                    Some(values) => values,
                    None => {
                        let row = &ffn_in[t * hidden..(t + 1) * hidden];
                        output = Some(weights.forward(row, shape));
                        output.as_ref().expect("just computed")
                    }
                };
                let weight = topk_weights[t * shape.topk + slot];
                for hh in 0..hidden {
                    moe[t * hidden + hh] += weight * values[hh];
                }
            }
        }
    }

    // Shared expert: replicated, always on, added once.
    let mut shared = vec![0.0f32; tokens * hidden];
    for t in 0..tokens {
        let row = &ffn_in[t * hidden..(t + 1) * hidden];
        let values = weights.shared.forward(row, shape);
        shared[t * hidden..(t + 1) * hidden].copy_from_slice(&values);
        for hh in 0..hidden {
            moe[t * hidden + hh] += values[hh];
        }
    }

    let mut pre_tail = h.clone();
    for (value, add) in pre_tail.iter_mut().zip(&moe) {
        *value += add;
    }
    let layer_out = rms_norm_tokens(&pre_tail, &weights.out_norm, hidden);

    Ok((
        SingleRank {
            attn,
            ffn_in,
            topk_idx,
            topk_weights,
            moe,
            shared,
            layer: layer_out,
            engram,
            engram_reads,
        },
        produced,
        consumed,
    ))
}

/// Text layer 0's single-rank path: the instantiation the pinned digest covers.
pub fn single_rank(fixture: &Fixture) -> Result<SingleRank, String> {
    single_rank_layer(fixture, 0)
}

// ---------------------------------------------------------------------------
// the EP path
// ---------------------------------------------------------------------------

/// A deliberate defect, passed as a value. [`Fault::None`] is the delivered
/// behaviour; the red proof uses [`Fault::DropToken`] to show the equality
/// comparison is not vacuous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    /// The dispatch input for this global token selects no expert, so the token
    /// produces no rows anywhere.
    DropToken(usize),
}

/// One expanded row as read back through the transport's pointer array.
#[derive(Clone, Debug)]
pub struct ObservedRow {
    pub row: usize,
    pub local_expert: usize,
    pub token: usize,
    pub slot: usize,
    pub expert: usize,
    pub weight_bits: u32,
    pub src_token_global: usize,
    pub meta_words: [i32; 8],
    pub data_offset_used: i64,
    pub meta_offset_used: i64,
    pub values: Vec<f32>,
}

/// One rank's facts after one dispatch/combine round.
#[derive(Clone, Debug)]
pub struct RankFacts {
    pub rank: usize,
    pub token_base: usize,
    pub tokens: usize,
    /// `num_expanded_rows` the dispatch entry published.
    pub rows: usize,
    /// The counts/offsets the dispatch published in the segment.
    pub counts: Vec<i32>,
    pub offsets: Vec<i32>,
    pub observed: Vec<ObservedRow>,
    pub padding_rows: usize,
    pub padding_touched: usize,
    /// `ptrs[rank] == base`, and the eight entries are pairwise distinct.
    pub ptrs_self_is_base: bool,
    pub ptrs_distinct: bool,
    pub attn: Vec<f32>,
    /// `[tokens, hidden]` this rank's MoE input (the FFN norm of its residual).
    pub ffn_in: Vec<f32>,
    pub topk_idx: Vec<i64>,
    pub topk_weights: Vec<f32>,
    /// The shared expert's output alone (combine's bias), per rank.
    pub shared: Vec<f32>,
    /// Combine output: routed partials + the shared expert, no tail.
    pub moe: Vec<f32>,
    /// Layer output after the tail norm.
    pub layer: Vec<f32>,
    /// The Engram hook's facts on an Engram layer: residency, reads, sources.
    pub engram: Option<layer1::EngramFacts>,
    /// `[tokens, hidden]` residual after the Engram hook, on Engram layers.
    pub engram_out: Option<Vec<f32>>,
    /// On a producer layer, what this rank published (the driver inserts it).
    pub produced: Option<walk::ProduceFacts>,
    /// On a consumer layer, which shard this rank read and who wrote it.
    pub consumed: Option<walk::ConsumeFacts>,
}

/// The eight ranks' facts plus the globally reassembled tensors.
pub struct EpRun {
    pub facts: Vec<RankFacts>,
    /// `num_expanded_rows`: valid rows plus alignment padding between experts.
    pub rows: usize,
    /// Valid rows only, i.e. one per (token, selected local expert). This is the
    /// count a dropped term changes by exactly `topk`; `rows` also moves with the
    /// padding the new counts imply.
    pub valid_rows: usize,
    pub attn: Vec<f32>,
    /// `[tokens, hidden]` MoE input, i.e. the FFN norm applied to `h`. The walk
    /// needs it on the EP side too: the stage-2.1 reference has to be evaluated
    /// on **this** path's own inputs, not the other path's.
    pub ffn_in: Vec<f32>,
    pub topk_idx: Vec<i64>,
    pub topk_weights: Vec<f32>,
    /// `[tokens, hidden]` the shared expert's output alone (combine's bias).
    pub shared: Vec<f32>,
    pub moe: Vec<f32>,
    pub layer: Vec<f32>,
    /// `[tokens, hidden]` residual after the Engram hook, on Engram layers.
    pub engram: Option<Vec<f32>>,
}

/// The transport body this exercise is allowed to run on.
///
/// A value, and the only body that may execute a host row loop: a device build
/// offers [`Mode::CudaIpc`] and a build with no transport offers [`Mode::None`].
/// Both are refused by name rather than silently run.
fn require_host_transport(mode: Mode) -> Result<(), String> {
    match mode {
        Mode::Host => Ok(()),
        Mode::CudaIpc => Err(
            "ep-layer0: this build links the cudaIpc transport; the stage-3.1 host exercise must \
             not run a host row loop behind a device ABI"
                .to_string(),
        ),
        Mode::None => Err(
            "ep-layer0: this build links no EP transport (Mode::None), so there is nothing to \
             dispatch through"
                .to_string(),
        ),
    }
}

/// One rank's script: attention, the Engram hook on Engram layers, gate,
/// dispatch, grouped expert stage, combine, tail -- in that order, so every
/// later stage reads what the earlier one published.
#[allow(clippy::too_many_arguments)]
fn run_rank(
    rank: usize,
    text_layer: usize,
    fixture: Arc<Fixture>,
    shard: Arc<RankShard>,
    geometry: Geometry,
    layout: Layout,
    rendezvous: PathBuf,
    tag: String,
    fault: Fault,
    rule: layer1::GatherRule,
    block: Vec<f32>,
    cache: Option<Arc<walk::CrossLayerCache>>,
    cache_rule: walk::CacheRule,
    geo: Geo,
) -> Result<RankFacts, String> {
    let shape = &fixture.shape;
    let hidden = shape.hidden;
    let tokens = shape.tokens_per_rank[rank];
    let token_base = shape.token_base(rank);
    if block.len() != tokens * hidden {
        return Err(format!(
            "rank {rank}: {} input values for {tokens} x {hidden}",
            block.len()
        ));
    }

    // The rank loads only what its shard plan names. Experts outside its slice
    // are absent from the map, not silently swapped for another expert's.
    let mut weights = read_rank_weights(&fixture, &shard, text_layer)?;
    if weights.experts.len() != shape.experts_per_rank() {
        return Err(format!(
            "rank {rank}: loaded {} experts, the shard plan says {}",
            weights.experts.len(),
            shape.experts_per_rank()
        ));
    }

    // 1. Attention on this rank's own tokens. On a consumer layer the attention
    //    is the shared-KV one: the SWA state prefix, its own window rows and the
    //    source's compressed rows, read from the shard this rank's lookup names.
    let x = block;
    let attn_in = rms_norm_tokens(&x, &weights.attn_norm, hidden);
    let role = walk::role(text_layer);
    let mut produced = None;
    let mut consumed = None;
    let attn = match role {
        walk::Role::Consumer => {
            let cache = cache.ok_or_else(|| {
                format!("rank {rank}: text layer {text_layer} is a consumer but no cache was passed")
            })?;
            let consumer = weights
                .cross
                .as_ref()
                .and_then(walk::OwnedCross::consumer)
                .ok_or_else(|| format!("rank {rank}: the shard brought no consumer tensors"))?;
            let (block, facts) = walk::consumer_attention(
                text_layer,
                rank,
                tokens,
                &attn_in,
                consumer,
                shape,
                &geo,
                &cache,
                cache_rule,
            )?;
            consumed = Some(facts);
            block
        }
        _ => {
            let attn_w = weights.attn.as_ref().ok_or_else(|| {
                format!("rank {rank}: text layer {text_layer} has no attention maps")
            })?;
            attention_block(attn_w, &attn_in, tokens, shape)?
        }
    };
    let mut h = x.clone();
    for (value, add) in h.iter_mut().zip(&attn) {
        *value += add;
    }
    // 1a. The producer stages, on a KV source: the compressor publishes its rows
    //     and the indexer its selection, both keyed by this rank.
    if role == walk::Role::Producer {
        let producer = weights
            .cross
            .as_ref()
            .and_then(walk::OwnedCross::producer)
            .ok_or_else(|| format!("rank {rank}: the shard brought no producer tensors"))?;
        produced = Some(walk::produce(text_layer, rank, tokens, &attn_in, producer, shape, &geo)?);
    }

    // 1b. The Engram hook, on the layers the checkpoint's `engram_layer_ids`
    // name. This rank holds only its own Engram rows (its `row_start` slice of
    // each table); a row another rank owns is fetched from that owner's slice,
    // which is the `row_start(owner) + local` address the remap produces.
    let mut engram_facts = None;
    let mut engram_out = None;
    if layer1::is_engram_layer(text_layer) {
        let engram = weights.engram.as_mut().ok_or_else(|| {
            format!("rank {rank}: text layer {text_layer} mounts Engram but its shard brought no state")
        })?;
        let facts = layer1::hook_block(
            &mut h,
            tokens,
            &fixture.ids[token_base..token_base + tokens],
            &engram.hook,
            &mut engram.state,
            rank,
            rule,
        )?;
        engram_facts = Some(facts);
        engram_out = Some(h.clone());
    }

    let ffn_in = rms_norm_tokens(&h, &weights.ffn_norm, hidden);

    // 2. The routing table comes from the gate, unchanged.
    let per_token = gate_tokens(&weights.gate_w, &weights.gate_bias, &ffn_in, shape);
    let mut topk_idx = Vec::with_capacity(tokens * shape.topk);
    let mut topk_weights = Vec::with_capacity(tokens * shape.topk);
    for (idx, weights) in &per_token {
        topk_idx.extend_from_slice(idx);
        topk_weights.extend_from_slice(weights);
    }
    if let Fault::DropToken(target) = fault {
        for local in 0..tokens {
            if token_base + local != target {
                continue;
            }
            // A genuine dispatch-level drop: the source rank sends no expert for
            // the token, so no rank produces a row for it and combine has
            // nothing to gather.
            for slot in 0..shape.topk {
                topk_idx[local * shape.topk + slot] = ep::MASKED_SLOT;
            }
        }
    }

    // 3. The transport session for this rank.
    let dir_c = CString::new(rendezvous.to_string_lossy().as_bytes())
        .map_err(|_| "rendezvous path contains a NUL".to_string())?;
    let tag_c = CString::new(tag.as_str()).map_err(|_| "session tag contains a NUL".to_string())?;
    let config = PeerConfig {
        rendezvous_dir: dir_c.as_ptr() as *const c_char,
        session_tag: tag_c.as_ptr() as *const c_char,
        geometry,
        rank: rank as i32,
        // The host body has no device to select; a positive value is refused.
        device: -1,
        timeout_ms: 120_000,
        reserved: 0,
    };
    let mut set = ep::peer_create(&config)?;
    if set.mode != Mode::Host as i32 {
        return Err(format!(
            "rank {rank}: the session reports mode {} but this exercise needs the host body",
            set.mode
        ));
    }
    let ptrs_self_is_base = set.ptrs[rank] == set.base;
    let mut ptrs_distinct = true;
    for a in 0..shape.ranks {
        for b in a + 1..shape.ranks {
            if set.ptrs[a] == set.ptrs[b] {
                ptrs_distinct = false;
            }
        }
    }
    if !ptrs_self_is_base || !ptrs_distinct {
        return Err(format!(
            "rank {rank}: the pointer array is not the symmetric-buffer array \
             (ptrs[rank] == base: {ptrs_self_is_base}, distinct: {ptrs_distinct})"
        ));
    }

    // Pre-fill this rank's row region with a sentinel so "padding was never
    // written" is checked rather than assumed: the segment starts zeroed, so a
    // zero-filling dispatch would be indistinguishable from no write at all.
    const SENTINEL: u32 = 0x7f7f_7f7f;
    let capacity = layout.capacity_rows as usize;
    let stride = layout.row_stride as usize;
    if stride != hidden * 4 {
        return Err(format!(
            "rank {rank}: row stride {stride} is not hidden {hidden} x 4 bytes"
        ));
    }
    let base = set.ptrs[rank] as usize;
    // SAFETY: the data region is inside this rank's segment, which the transport
    // mapped for the whole session, and `capacity * hidden` floats fit by the
    // layout's own construction.
    unsafe {
        let rows = std::slice::from_raw_parts_mut(
            (base + layout.data_offset as usize) as *mut f32,
            capacity * hidden,
        );
        for value in rows.iter_mut() {
            *value = f32::from_bits(SENTINEL);
        }
    }
    ep::peer_barrier(&mut set, "stage3.prefill")?;

    // 4. Dispatch. The rows carry the MoE *input* -- the FFN norm applied to the
    // attention sublayer output -- because that is the activation the routed
    // experts consume; scattering the raw residual would feed the experts a
    // tensor the single-rank path never sees.
    let x_tensor = Tensor::contiguous_2d(
        ffn_in.as_ptr() as *mut c_void,
        tokens as i64,
        hidden as i64,
        dtype::F32,
    );
    let idx_tensor = Tensor::contiguous_2d(
        topk_idx.as_ptr() as *mut c_void,
        tokens as i64,
        shape.topk as i64,
        ep::DTYPE_I64,
    );
    let weight_tensor = Tensor::contiguous_2d(
        topk_weights.as_ptr() as *mut c_void,
        tokens as i64,
        shape.topk as i64,
        dtype::F32,
    );
    let outcome = ep::dispatch(
        &mut set,
        &x_tensor,
        &idx_tensor,
        &weight_tensor,
        tokens as i32,
    )?;
    let rows = outcome.num_expanded_rows as usize;
    if rows > capacity {
        return Err(format!("rank {rank}: {rows} expanded rows above capacity {capacity}"));
    }

    // 5. Read the published plan and run the grouped expert stage over this
    // rank's own experts, applying the router weight here (combine must not).
    let counts = read_i32_array(base, layout.counts_offset, shape.experts_per_rank())?;
    let offsets = read_i32_array(base, layout.offsets_offset, shape.experts_per_rank())?;
    let mut observed = Vec::with_capacity(rows);
    let mut expert_out = vec![0.0f32; rows * hidden];
    for local_expert in 0..shape.experts_per_rank() {
        let start = offsets[local_expert];
        let count = counts[local_expert];
        if start < 0 || count < 0 {
            return Err(format!("rank {rank}: negative offset/count for expert {local_expert}"));
        }
        for row in start as usize..start as usize + count as usize {
            if row >= rows {
                return Err(format!(
                    "rank {rank}: expert {local_expert} claims row {row}, but the dispatch \
                     published {rows} rows"
                ));
            }
            let meta = read_meta(base, &layout, row);
            let expert = meta[3] as usize;
            let local = expert - rank * shape.experts_per_rank();
            if local != local_expert {
                return Err(format!(
                    "rank {rank} row {row}: expert {expert} is local expert {local}, but the row \
                     sits in expert {local_expert}'s interval"
                ));
            }
            let values = read_row(base, &layout, row, hidden);
            let weights = weights.experts.get(&expert).ok_or_else(|| {
                format!("rank {rank}: expert {expert} is not in this rank's shard")
            })?;
            let y = weights.forward(&values, shape);
            let weight = f32::from_bits(meta[4] as u32);
            for hh in 0..hidden {
                expert_out[row * hidden + hh] = weight * y[hh];
            }
            observed.push(ObservedRow {
                row,
                local_expert,
                token: meta[1] as usize,
                slot: meta[2] as usize,
                expert,
                weight_bits: meta[4] as u32,
                src_token_global: meta[5] as usize,
                meta_words: meta,
                data_offset_used: layout.row_offset(row),
                meta_offset_used: layout.meta_offset_of(row),
                values,
            });
        }
    }

    // 6. Combine: the rank partials in ascending rank order, then the shared
    // expert's output as bias, exactly once.
    let mut shared = vec![0.0f32; tokens * hidden];
    for t in 0..tokens {
        let row = &ffn_in[t * hidden..(t + 1) * hidden];
        let values = weights.shared.forward(row, shape);
        shared[t * hidden..(t + 1) * hidden].copy_from_slice(&values);
    }
    let expert_tensor = Tensor::contiguous_2d(
        expert_out.as_mut_ptr() as *mut c_void,
        rows as i64,
        hidden as i64,
        dtype::F32,
    );
    let bias_tensor = Tensor::contiguous_2d(
        shared.as_mut_ptr() as *mut c_void,
        tokens as i64,
        hidden as i64,
        dtype::F32,
    );
    let mut moe = vec![0.0f32; tokens * hidden];
    let mut y_tensor = Tensor::contiguous_2d(
        moe.as_mut_ptr() as *mut c_void,
        tokens as i64,
        hidden as i64,
        dtype::F32,
    );
    ep::combine(
        &mut set,
        Some(&expert_tensor),
        Some(&bias_tensor),
        &mut y_tensor,
        tokens as i32,
    )?;

    // 7. Tail, on this rank's own tokens.
    let mut pre_tail = h.clone();
    for (value, add) in pre_tail.iter_mut().zip(&moe) {
        *value += add;
    }
    let layer_out = rms_norm_tokens(&pre_tail, &weights.out_norm, hidden);

    // 8. Padding: every row outside a local expert's valid interval must still
    // hold the sentinel. Rows after the last expert are checked too, which is
    // how "no trailing padding is written" is observed rather than assumed.
    let mut padding_rows = 0usize;
    let mut padding_touched = 0usize;
    let mut valid = vec![false; capacity];
    for local_expert in 0..shape.experts_per_rank() {
        let start = offsets[local_expert] as usize;
        let end = start + counts[local_expert] as usize;
        for row in start..end.min(capacity) {
            valid[row] = true;
        }
    }
    for row in 0..capacity {
        if valid[row] {
            continue;
        }
        padding_rows += 1;
        // SAFETY: as the pre-fill above; the row is inside the segment.
        let first = unsafe {
            *((base + layout.data_offset as usize + row * stride) as *const f32)
        };
        if first.to_bits() != SENTINEL {
            padding_touched += 1;
        }
    }

    ep::peer_destroy(&mut set)?;
    Ok(RankFacts {
        rank,
        token_base,
        tokens,
        rows,
        counts,
        offsets,
        observed,
        padding_rows,
        padding_touched,
        ptrs_self_is_base,
        ptrs_distinct,
        attn,
        ffn_in,
        topk_idx,
        topk_weights,
        shared,
        moe,
        layer: layer_out,
        engram: engram_facts,
        engram_out,
        produced,
        consumed,
    })
}

fn read_i32_array(base: usize, offset: i64, len: usize) -> Result<Vec<i32>, String> {
    // SAFETY: `offset` is a published region offset of the segment and `len` is
    // the region's documented length (`num_local_experts` words).
    let slice = unsafe { std::slice::from_raw_parts((base + offset as usize) as *const i32, len) };
    Ok(slice.to_vec())
}

/// The eight metadata words of one expanded row, in `d41f_ep_row_meta` order:
/// src_rank, token, slot, expert, weight (as f32 bits), src_token_global,
/// reserved0, reserved1.
fn read_meta(base: usize, layout: &Layout, row: usize) -> [i32; 8] {
    // SAFETY: the metadata row is inside the segment and 32 bytes long.
    let slice = unsafe {
        std::slice::from_raw_parts(
            (base + layout.meta_offset_of(row) as usize) as *const i32,
            8,
        )
    };
    let mut words = [0i32; 8];
    words.copy_from_slice(slice);
    words
}

fn read_row(base: usize, layout: &Layout, row: usize, hidden: usize) -> Vec<f32> {
    // SAFETY: the row is inside the segment's data region and `hidden` floats
    // are exactly `row_stride` bytes at this element width.
    let slice = unsafe {
        std::slice::from_raw_parts((base + layout.row_offset(row) as usize) as *const f32, hidden)
    };
    slice.to_vec()
}

fn read_bf16(
    shard: &RankShard,
    entry: &ep_shard::ShardEntry,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    let data = shard.read(entry.hf_name())?;
    if data.shape != vec![rows, cols] {
        return Err(format!(
            "{}: shape {:?} is not [{rows}, {cols}]",
            entry.hf_name(),
            data.shape
        ));
    }
    if data.bytes.len() % 2 != 0 {
        return Err(format!("{}: odd bf16 byte count", entry.hf_name()));
    }
    Ok(data
        .bytes
        .chunks_exact(2)
        .map(|pair| bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]])))
        .collect())
}

fn read_bf16_1d(
    shard: &RankShard,
    entry: &ep_shard::ShardEntry,
    len: usize,
) -> Result<Vec<f32>, String> {
    let data = shard.read(entry.hf_name())?;
    if data.shape != vec![len] {
        return Err(format!(
            "{}: shape {:?} is not [{len}]",
            entry.hf_name(),
            data.shape
        ));
    }
    if data.bytes.len() % 2 != 0 {
        return Err(format!("{}: odd bf16 byte count", entry.hf_name()));
    }
    Ok(data
        .bytes
        .chunks_exact(2)
        .map(|pair| bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]])))
        .collect())
}

/// Loads everything `rank`'s plan names, from the checkpoint, through the shard
/// plan. Routed experts outside the rank's slice are deliberately absent.
fn read_rank_weights(
    fixture: &Fixture,
    shard: &RankShard,
    text_layer: usize,
) -> Result<RankWeights, String> {
    let shape = &fixture.shape;
    let h = shape.hidden;
    let i = shape.inter;
    let prefix = format!("layers.{text_layer}");
    let read = |name: String, rows: usize, cols: usize| -> Result<Vec<f32>, String> {
        let entry = shard.entry(&name).ok_or_else(|| {
            format!(
                "rank {}: {name} is not in the shard plan, so the rank cannot load what it uses",
                shard.rank()
            )
        })?;
        read_bf16(shard, entry, rows, cols)
    };
    let read1 = |name: String, len: usize| -> Result<Vec<f32>, String> {
        let entry = shard.entry(&name).ok_or_else(|| {
            format!(
                "rank {}: {name} is not in the shard plan, so the rank cannot load what it uses",
                shard.rank()
            )
        })?;
        read_bf16_1d(shard, entry, len)
    };
    let at = |suffix: &str| format!("{prefix}.{suffix}");
    // A consumer layer has no `[hidden, hidden]` attention maps in this
    // checkpoint: its `attn.wkv` is the 512-wide KV store the cross-layer
    // attention reads. Loading them anyway would fail on the shape, which is the
    // right failure but at the wrong place.
    let attn = match walk::role(text_layer) {
        walk::Role::Consumer => None,
        _ => Some(AttnW {
            wq: read(at("attn.wq_a.weight"), h, h)?,
            wk: read(at("attn.wkv.weight"), h, h)?,
            wv: read(at("attn.wq_b.weight"), h, h)?,
            wo: read(at("attn.wo_a.weight"), h, h)?,
        }),
    };
    let mut experts = BTreeMap::new();
    for slot in shard.block_slots(Block::Text(text_layer))? {
        let w1 = read_bf16(shard, slot.entry(ExpertFamily::W1Weight)?, i, h)?;
        let w3 = read_bf16(shard, slot.entry(ExpertFamily::W3Weight)?, i, h)?;
        let w2 = read_bf16(shard, slot.entry(ExpertFamily::W2Weight)?, h, i)?;
        experts.insert(slot.local.logical, ExpertW { w1, w3, w2 });
    }
    // The Engram hook's replicated tensors and this rank's own table slice, on
    // the layers that mount it. The residency is built from the shard plan's
    // own entries, i.e. the same `EngramTableSpec` the accounting uses, so the
    // rows a rank holds cannot be one number here and another in the plan.
    let engram = if layer1::is_engram_layer(text_layer) {
        let fetched_cols = crate::engram_tables::ENTRIES_PER_TOKEN * crate::engram_tables::ROW_DIM;
        let hook = layer1::EngramW {
            wkv: read(at("engram.wkv.weight"), h * (layer1::ENGRAM_HC + 1), fetched_cols)?,
            wh: read(at("engram.q_weight"), layer1::ENGRAM_HC, h)?,
            we: read(at("engram.k_weight"), layer1::ENGRAM_HC, h)?,
        };
        let state = layer1::EngramState::from_shard(shard, shape.ranks, text_layer)?;
        Some(layer1::RankEngram { hook, state })
    } else {
        None
    };
    // The cross-layer tensors of a producer or a consumer layer, read through the
    // same shard plan as every other tensor: a rank that could not read its own
    // slice fails here, not inside the forward.
    let dim = crate::model40::COMPRESS_WIDTH;
    let cross = match walk::role(text_layer) {
        walk::Role::Producer => Some(walk::OwnedCross::Producer(walk::ProducerW {
            wgate: read(at("attn.compressor.wgate.weight"), dim, h)?,
            wkv: read(at("attn.compressor.wkv.weight"), dim, h)?,
            norm: read1(at("attn.compressor.norm.weight"), dim)?,
            idx_wk: read(
                at("attn.indexer.wk.weight"),
                walk::INDEX_HEAD_DIM,
                dim,
            )?,
            idx_k_norm: read1(at("attn.indexer.k_norm.weight"), walk::INDEX_HEAD_DIM)?,
            idx_qb: read(
                at("attn.indexer.wq_b.weight"),
                walk::INDEX_HEADS * walk::INDEX_HEAD_DIM,
                h,
            )?,
            idx_wproj: read(at("attn.indexer.weights_proj.weight"), walk::INDEX_HEADS, h)?,
        })),
        walk::Role::Consumer => Some(walk::OwnedCross::Consumer(walk::ConsumerW {
            wkv: read(at("attn.wkv.weight"), dim, h)?,
            kv_norm: read1(at("attn.kv_norm.weight"), dim)?,
            wq: read(at("attn.wq_a.weight"), dim, h)?,
            wo: read(at("attn.wo_a.weight"), h, dim)?,
        })),
        walk::Role::Plain => None,
    };
    let weights = RankWeights {
        attn,
        attn_norm: read1(at("attn_norm.weight"), h)?,
        ffn_norm: read1(at("ffn_norm.weight"), h)?,
        out_norm: read1("norm.weight".to_string(), h)?,
        gate_w: read(at("ffn.gate.weight"), shape.n_routed, h)?,
        gate_bias: read1(at("ffn.gate.bias"), shape.n_routed)?,
        shared: ExpertW {
            w1: read(at("ffn.shared_experts.w1.weight"), i, h)?,
            w3: read(at("ffn.shared_experts.w3.weight"), i, h)?,
            w2: read(at("ffn.shared_experts.w2.weight"), h, i)?,
        },
        experts,
        engram,
        cross,
    };
    Ok(weights)
}

impl Drop for Fixture {
    fn drop(&mut self) {
        scratch::remove(&self.dir);
    }
}

/// The temporary directories of the fixtures and the transport sessions, removed by
/// their owner and in any case when the process exits. The tests keep their
/// fixtures in statics, which are never dropped, and a failed EP run returns
/// before it removes its session (its other ranks may still be running), so
/// without the exit hook every test run left the checkpoints behind in the
/// caller's TMPDIR. The hook is libc's `atexit`: it runs when a test binary
/// returns or exits, failed and panicking tests included (the harness catches
/// the panic); only a killed process leaves its directories.
mod scratch {
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, Once};

    static DIRS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    static HOOK: Once = Once::new();

    extern "C" {
        fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
    }

    /// Runs inside `exit`: never blocks (a thread still holding the list at exit
    /// leaves the directories rather than hang the process) and never panics.
    extern "C" fn remove_all() {
        let dirs = match DIRS.try_lock() {
            Ok(mut dirs) => std::mem::take(&mut *dirs),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => std::mem::take(&mut *poisoned.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        for dir in dirs {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    fn dirs() -> std::sync::MutexGuard<'static, Vec<PathBuf>> {
        DIRS.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Creates `dir`, to be removed by `remove` or at process exit.
    pub(super) fn create(dir: PathBuf) -> Result<PathBuf, String> {
        HOOK.call_once(|| {
            // SAFETY: `remove_all` takes no argument, does not unwind and touches
            // only statics, which outlive every exit handler.
            unsafe { atexit(remove_all) };
        });
        std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        dirs().push(dir.clone());
        Ok(dir)
    }

    /// Removes `dir` now.
    pub(super) fn remove(dir: &Path) {
        let _ = std::fs::remove_dir_all(dir);
        dirs().retain(|kept| kept != dir);
    }

    #[cfg(test)]
    pub(super) fn listed(dir: &Path) -> bool {
        dirs().iter().any(|kept| kept == dir)
    }
}

/// A fresh rendezvous directory and session tag. The transport refuses a session
/// directory that already exists, which is the only stale-state check it can
/// make before any data moves.
fn fresh_session(shape: &Shape) -> Result<(PathBuf, String), String> {
    static COUNTER: OnceLock<std::sync::atomic::AtomicU32> = OnceLock::new();
    let counter = COUNTER.get_or_init(|| std::sync::atomic::AtomicU32::new(0));
    let unique = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir = scratch::create(std::env::temp_dir().join(format!(
        "dsv41f-stage3-session-{}-{unique}",
        std::process::id()
    )))?;
    Ok((dir, format!("stage31-{unique}-{}", shape.ranks)))
}

/// Runs the EP path: eight rank threads on one file-mapped transport session,
/// on the fixture's model input (the stage-3.1/3.2 entry point).
///
/// `text_layer` selects which layer's tensor names and weights the rank reads;
/// `rule` is the Engram gather rule, a value, so the red proof does not have to
/// edit the delivered gather to run a wrong one. `rule` is unused on the layers
/// that do not mount Engram.
pub fn ep_run_layer(
    fixture: &Arc<Fixture>,
    text_layer: usize,
    fault: Fault,
    rule: layer1::GatherRule,
) -> Result<EpRun, String> {
    let geo = walk::fixture_geo(&fixture.shape);
    Ok(ep_run_layer_on(fixture, text_layer, &fixture.x, fault, rule, None, walk::CacheRule::OwnerShard, &geo)?.0)
}

/// The same run on an arbitrary input, with the cross-layer cache a consumer or
/// a producer needs. `cache_rule` is a value, so the wrong-shard red proof runs
/// the delivered code with one different argument.
///
/// Returns the run and, on a producer layer, what each rank published (one entry
/// per rank; the driver inserts them so a key is published once and the layer
/// never mutates shared state).
#[allow(clippy::too_many_arguments)]
pub fn ep_run_layer_on(
    fixture: &Arc<Fixture>,
    text_layer: usize,
    input: &[f32],
    fault: Fault,
    rule: layer1::GatherRule,
    cache: Option<Arc<walk::CrossLayerCache>>,
    cache_rule: walk::CacheRule,
    geo: &Geo,
) -> Result<(EpRun, Vec<walk::ProduceFacts>), String> {
    require_host_transport(ep::mode())?;
    let shape = &fixture.shape;
    let hidden = shape.hidden;
    if input.len() != shape.tokens() * hidden {
        return Err(format!(
            "EP layer {text_layer}: {} input values for {} x {hidden}",
            input.len(),
            shape.tokens()
        ));
    }
    let geometry = shape.geometry();
    let layout = ep::segment_layout(&geometry)?;
    let (dir, tag) = fresh_session(shape)?;

    // The shard plans are built once, by the delivered code, from the delivered
    // checkpoint. Each thread still *reads* only its own rank's entries.
    let mut shards = Vec::with_capacity(shape.ranks);
    for rank in 0..shape.ranks {
        shards.push(Arc::new(fixture.shard(rank)?));
    }

    let mut handles = Vec::with_capacity(shape.ranks);
    for rank in 0..shape.ranks {
        let fixture = Arc::clone(fixture);
        let shard = Arc::clone(&shards[rank]);
        let dir = dir.clone();
        let tag = tag.clone();
        let geometry = geometry;
        let layout = layout;
        let base = shape.token_base(rank) * hidden;
        let count = shape.tokens_per_rank[rank];
        let block = input[base..base + count * hidden].to_vec();
        let cache = cache.clone();
        let geo = geo.clone();
        handles.push(std::thread::spawn(move || {
            run_rank(
                rank,
                text_layer,
                fixture,
                shard,
                geometry,
                layout,
                dir,
                tag,
                fault,
                rule,
                block,
                cache,
                cache_rule,
                geo,
            )
        }));
    }
    let mut facts = Vec::with_capacity(shape.ranks);
    for (rank, handle) in handles.into_iter().enumerate() {
        match handle.join() {
            Ok(Ok(rank_facts)) => facts.push(rank_facts),
            Ok(Err(error)) => return Err(format!("rank {rank}: {error}")),
            Err(_) => return Err(format!("rank {rank} panicked")),
        }
    }
    scratch::remove(&dir);

    let mut produced = Vec::new();
    for rank_facts in &mut facts {
        if let Some(facts) = rank_facts.produced.take() {
            produced.push(facts);
        }
    }
    let tokens = shape.tokens();
    let mut attn = vec![0.0f32; tokens * hidden];
    let mut ffn_in = vec![0.0f32; tokens * hidden];
    let mut shared = vec![0.0f32; tokens * hidden];
    let mut moe = vec![0.0f32; tokens * hidden];
    let mut layer = vec![0.0f32; tokens * hidden];
    let mut topk_idx = vec![0i64; tokens * shape.topk];
    let mut topk_weights = vec![0.0f32; tokens * shape.topk];
    let mut engram = if layer1::is_engram_layer(text_layer) {
        Some(vec![0.0f32; tokens * hidden])
    } else {
        None
    };
    let mut rows = 0usize;
    let mut valid_rows = 0usize;
    for rank in &facts {
        rows += rank.rows;
        valid_rows += rank.observed.len();
        let base = rank.token_base * hidden;
        attn[base..base + rank.attn.len()].copy_from_slice(&rank.attn);
        ffn_in[base..base + rank.ffn_in.len()].copy_from_slice(&rank.ffn_in);
        shared[base..base + rank.shared.len()].copy_from_slice(&rank.shared);
        moe[base..base + rank.moe.len()].copy_from_slice(&rank.moe);
        layer[base..base + rank.layer.len()].copy_from_slice(&rank.layer);
        if let (Some(global), Some(block)) = (engram.as_mut(), rank.engram_out.as_ref()) {
            global[base..base + block.len()].copy_from_slice(block);
        }
        let idx_base = rank.token_base * shape.topk;
        topk_idx[idx_base..idx_base + rank.topk_idx.len()].copy_from_slice(&rank.topk_idx);
        topk_weights[idx_base..idx_base + rank.topk_weights.len()]
            .copy_from_slice(&rank.topk_weights);
    }
    Ok((
        EpRun { facts, rows, valid_rows, attn, ffn_in, topk_idx, topk_weights, shared, moe, layer, engram },
        produced,
    ))
}

/// Text layer 0's EP path: the instantiation the stage-3.1 contract covers.
pub fn ep_run(fixture: &Arc<Fixture>, fault: Fault) -> Result<EpRun, String> {
    ep_run_layer(fixture, 0, fault, layer1::GatherRule::Remapped)
}

// ---------------------------------------------------------------------------
// comparisons
// ---------------------------------------------------------------------------

/// Observed `max |a - b|` and `max |a - b| / max(|a|, |b|)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Diff {
    pub max_abs: f32,
    pub max_rel: f32,
}

impl Diff {
    pub fn to_json(self) -> Value {
        json!({"max_abs": self.max_abs, "max_rel": self.max_rel})
    }
}

/// Elementwise difference of two equal-length f32 tensors.
pub fn diff(got: &[f32], want: &[f32]) -> Result<Diff, String> {
    if got.len() != want.len() {
        return Err(format!(
            "diff: lengths differ ({} vs {})",
            got.len(),
            want.len()
        ));
    }
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (a, b) in got.iter().zip(want) {
        let absolute = (a - b).abs();
        if absolute > max_abs {
            max_abs = absolute;
        }
        let scale = a.abs().max(b.abs());
        if scale > 0.0 {
            let relative = absolute / scale;
            if relative > max_rel {
                max_rel = relative;
            }
        }
    }
    Ok(Diff { max_abs, max_rel })
}

fn tolerance_error(got: &[f32], want: &[f32], what: &str) -> Result<(), String> {
    reference::close_enough(got, want, IDENTITY_ABS_TOL, IDENTITY_REL_TOL)
        .map_err(|error| format!("{what}: {error}"))
}

/// What one full comparison observed.
#[derive(Clone, Debug)]
pub struct Stats {
    /// EP path vs single-rank path, whole layer output.
    pub ep_vs_single: Diff,
    /// EP path's combine output (routed + shared) vs the host reference, same inputs.
    pub ep_moe_vs_reference: Diff,
    /// Single-rank path's MoE vs the host reference, same inputs.
    pub single_moe_vs_reference: Diff,
    pub per_rank_rows: Vec<usize>,
    pub padding_rows: usize,
    pub padding_touched: usize,
    /// The eight ranks' rows, one entry per (token, slot), counted once each.
    pub covered_slots: usize,
    pub expected_slots: usize,
}

/// One full exercise: the single-rank path, the EP path, and the checks that
/// compare them and the stage-2.1 reference.
pub struct Comparison {
    pub single: SingleRank,
    pub ep: EpRun,
    pub stats: Stats,
    /// `moe_reference` on the same `ffn_in`, routing table and shared bias.
    pub reference_moe: Vec<f32>,
}

/// Runs both paths and verifies the contract. This is the function the
/// subcommand and the tests share.
pub fn compare(fixture: &Arc<Fixture>, fault: Fault) -> Result<Comparison, String> {
    let single = single_rank(fixture)?;
    let ep = ep_run(fixture, fault)?;
    let stats = verify(fixture, &single, &ep, 0)?;
    let reference_moe = stage_2_1_reference(fixture, &single, 0)?;
    Ok(Comparison { single, ep, stats, reference_moe })
}

/// One path's per-layer tensors, as the comparison reads them.
///
/// The walk chains its layers, so at layer `L > 0` the two paths no longer read
/// the same input: the EP path's layer input is the single-rank path's plus the
/// previous layer's re-association. A comparison that used one path's `ffn_in`
/// for both would be measuring the input difference as if it were the
/// transport's. Everything the checks need is therefore taken per path.
pub struct PathView<'a> {
    pub attn: &'a [f32],
    pub ffn_in: &'a [f32],
    pub topk_idx: &'a [i64],
    pub topk_weights: &'a [f32],
    pub shared: &'a [f32],
    pub moe: &'a [f32],
    pub layer: &'a [f32],
}

impl<'a> PathView<'a> {
    pub fn of_single(single: &'a SingleRank) -> Self {
        Self {
            attn: &single.attn,
            ffn_in: &single.ffn_in,
            topk_idx: &single.topk_idx,
            topk_weights: &single.topk_weights,
            shared: &single.shared,
            moe: &single.moe,
            layer: &single.layer,
        }
    }

    pub fn of_ep(ep: &'a EpRun) -> Self {
        Self {
            attn: &ep.attn,
            ffn_in: &ep.ffn_in,
            topk_idx: &ep.topk_idx,
            topk_weights: &ep.topk_weights,
            shared: &ep.shared,
            moe: &ep.moe,
            layer: &ep.layer,
        }
    }
}

/// The host reference on one path's own inputs: `moe_reference` with the expert function
/// both paths use and the shared expert as bias.
pub fn reference_for(
    fixture: &Fixture,
    view: &PathView,
    text_layer: usize,
) -> Result<Vec<f32>, String> {
    let shape = &fixture.shape;
    let layout = shape.reference_layout()?;
    let weights = fixture.text(text_layer)?;
    let expert = |expert: usize, row: &[f32]| -> Vec<f32> {
        weights
            .experts
            .get(&expert)
            .expect("reference expert")
            .forward(row, shape)
    };
    reference::moe_reference(view.ffn_in, view.topk_idx, view.topk_weights, &layout, expert, Some(view.shared))
}

/// The host reference on the single-rank path's inputs. Kept as its own entry point
/// because the layer-0 exercise's tests and report call it by this name.
pub fn stage_2_1_reference(
    fixture: &Fixture,
    single: &SingleRank,
    text_layer: usize,
) -> Result<Vec<f32>, String> {
    reference_for(fixture, &PathView::of_single(single), text_layer)
}

/// Verifies the ordering contract on one run: attention and routing bitwise
/// unchanged, every (token, slot) dispatched exactly once, offsets and metadata
/// exact, padding untouched, and the three toleranced comparisons.
fn verify(
    fixture: &Fixture,
    single: &SingleRank,
    ep: &EpRun,
    text_layer: usize,
) -> Result<Stats, String> {
    verify_paths(
        fixture,
        ep,
        text_layer,
        &PathView::of_ep(ep),
        &PathView::of_single(single),
        Checks::Strict,
    )
}

/// How much of the contract a comparison enforces.
///
/// A red proof must be able to run the delivered code with one wrong argument and
/// still *report* the resulting difference: enforcing the equality there would
/// turn the proof's evidence into an `Err` before the magnitude is printed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checks {
    /// Every check: attention/routing bitwise, the transport's internals, and the
    /// toleranced equality.
    Strict,
    /// The transport's internal consistency and the measured diffs, without the
    /// cross-path equality assertions. For red proofs only.
    Measure,
}

/// The same checks, with the two paths' views passed explicitly.
///
/// `bitwise` gates the attention and routing comparisons: they are statements
/// about the transport and are only meaningful when both paths consumed the same
/// input, i.e. on the walk's first layer. Beyond that the two paths are separated
/// by the previous layer's re-associated sum, so the comparisons that remain are
/// the transport's internal consistency (against **this** path's own routing
/// table and MoE input), the two stage-2.1 references, and the layer-output
/// equality.
fn verify_paths(
    fixture: &Fixture,
    ep: &EpRun,
    text_layer: usize,
    ep_view: &PathView,
    single: &PathView,
    checks: Checks,
) -> Result<Stats, String> {
    let bitwise = checks == Checks::Strict;
    let shape = &fixture.shape;
    let hidden = shape.hidden;
    let tokens = shape.tokens();

    // The first two properties: attention and the routing table do not
    // change when the MoE goes through the transport. Only checkable when both
    // paths were handed the same input (the walk's first layer).
    if bitwise {
        for (index, (a, b)) in single.attn.iter().zip(ep_view.attn).enumerate() {
            if a.to_bits() != b.to_bits() {
                return Err(format!(
                    "layer {text_layer} attention: element {index} is {a:e} on the single-rank                      path and {b:e} on the EP path"
                ));
            }
        }
        if single.topk_idx != ep_view.topk_idx {
            return Err(format!(
                "layer {text_layer}: the EP path's top-k indices differ from the gate's"
            ));
        }
        for (index, (a, b)) in single.topk_weights.iter().zip(ep_view.topk_weights).enumerate() {
            if a.to_bits() != b.to_bits() {
                return Err(format!(
                    "layer {text_layer} routing: weight {index} is {a:e} on the single-rank path                      and {b:e} on the EP path"
                ));
            }
        }
    }

    // Item 3: every selected (token, local expert) pair has exactly one row
    // somewhere, at the address the rank's own plan published.
    let expected_slots = tokens * shape.topk;
    let mut seen = vec![0u32; expected_slots];
    let mut covered_slots = 0usize;
    let mut per_rank_rows = Vec::with_capacity(shape.ranks);
    let mut padding_rows = 0usize;
    let mut padding_touched = 0usize;
    // The send-count matrix is indexed [src][dst][local expert], so it is built
    // by walking each source rank's own token block and routing table.
    let mut counts = vec![0i32; shape.ranks * shape.ranks * shape.experts_per_rank()];
    for src in 0..shape.ranks {
        let base = shape.token_base(src);
        for t in 0..shape.tokens_per_rank[src] {
            for slot in 0..shape.topk {
                let expert = ep_view.topk_idx[(base + t) * shape.topk + slot];
                if expert < 0 {
                    continue;
                }
                let dst = expert as usize / shape.experts_per_rank();
                let local = expert as usize % shape.experts_per_rank();
                counts[(src * shape.ranks + dst) * shape.experts_per_rank() + local] += 1;
            }
        }
    }
    for facts in &ep.facts {
        per_rank_rows.push(facts.rows);
        padding_rows += facts.padding_rows;
        padding_touched += facts.padding_touched;
        if !facts.ptrs_self_is_base || !facts.ptrs_distinct {
            return Err(format!("rank {}: the pointer array is not symmetric", facts.rank));
        }
        if facts.counts.len() != shape.experts_per_rank() {
            return Err(format!("rank {}: {} counts", facts.rank, facts.counts.len()));
        }
        if facts.tokens != shape.tokens_per_rank[facts.rank]
            || facts.attn.len() != facts.tokens * hidden
            || facts.topk_idx.len() != facts.tokens * shape.topk
        {
            return Err(format!(
                "rank {}: {} tokens but attention {} / routing {} floats",
                facts.rank,
                facts.tokens,
                facts.attn.len(),
                facts.topk_idx.len()
            ));
        }
        // Grouping: local expert ascending, then src_token_global ascending.
        let mut previous: Option<(usize, usize)> = None;
        for row in &facts.observed {
            let key = (row.local_expert, row.src_token_global);
            if let Some(last) = previous {
                if key < last {
                    return Err(format!(
                        "rank {}: row {} is {key:?}, before the previous {last:?}; expanded order \
                         must be local expert ascending then src_token_global ascending",
                        facts.rank, row.row
                    ));
                }
            }
            previous = Some(key);
            let source_rank = row.meta_words[0] as usize;
            let global = shape.token_base(source_rank) + row.token;
            seen[global * shape.topk + row.slot] += 1;
            covered_slots += 1;
            if row.expert as i64 != ep_view.topk_idx[global * shape.topk + row.slot] {
                return Err(format!(
                    "rank {} row {}: expert {} is not the gate's {} for token {global} slot {}",
                    facts.rank,
                    row.row,
                    row.expert,
                    ep_view.topk_idx[global * shape.topk + row.slot],
                    row.slot
                ));
            }
            if row.weight_bits != ep_view.topk_weights[global * shape.topk + row.slot].to_bits() {
                return Err(format!(
                    "rank {} row {}: the router weight is not the gate's",
                    facts.rank, row.row
                ));
            }
            if row.meta_words[1] as usize != row.token
                || row.meta_words[2] as usize != row.slot
                || row.meta_words[3] as usize != row.expert
                || row.meta_words[5] as usize != row.src_token_global
                || row.meta_words[6] != 0
                || row.meta_words[7] != 0
            {
                return Err(format!(
                    "rank {} row {}: metadata {:?} disagrees with the row identity",
                    facts.rank, row.row, row.meta_words
                ));
            }
            if row.src_token_global != source_rank * shape.max_tokens_per_rank() + row.token {
                return Err(format!(
                    "rank {} row {}: src_token_global {} is not rank*{} + token",
                    facts.rank,
                    row.row,
                    row.src_token_global,
                    shape.max_tokens_per_rank()
                ));
            }
            // The data is the source token's MoE input, bit for bit.
            let want = &ep_view.ffn_in[global * hidden..(global + 1) * hidden];
            if row.values.len() != hidden {
                return Err(format!("rank {} row {}: {} values", facts.rank, row.row, row.values.len()));
            }
            for (index, (got, want)) in row.values.iter().zip(want).enumerate() {
                if got.to_bits() != want.to_bits() {
                    return Err(format!(
                        "rank {} row {} element {index}: dispatched {got:e}, source token says {want:e}",
                        facts.rank, row.row
                    ));
                }
            }
        }
    }
    // `rows` counts alignment padding too; `covered_slots` is one per valid row
    // and must equal the number of unmasked (token, slot) pairs.
    if covered_slots != expected_slots {
        return Err(format!(
            "dispatch: {covered_slots} rows for {expected_slots} (token, slot) pairs; every pair \
             must appear exactly once"
        ));
    }
    if let Some((index, count)) = seen
        .iter()
        .enumerate()
        .find(|(_, count)| **count != 1)
    {
        return Err(format!(
            "dispatch: (token, slot) {index} appears {count} times across the eight ranks"
        ));
    }

    // The plan each rank published must be the plan an independent derivation
    // from the global routing table produces.
    let geometry = shape.geometry();
    let layout = ep::segment_layout(&geometry)?;
    for facts in &ep.facts {
        let plan = ep::plan_compute(&geometry, facts.rank, &counts)?;
        if facts.counts != plan.counts.iter().map(|v| *v as i32).collect::<Vec<_>>() {
            return Err(format!(
                "rank {}: the published counts {:?} are not the plan's {:?}",
                facts.rank, facts.counts, plan.counts
            ));
        }
        if facts.offsets != plan.offsets.iter().map(|v| *v as i32).collect::<Vec<_>>() {
            return Err(format!(
                "rank {}: the published offsets {:?} are not the plan's {:?}",
                facts.rank, facts.offsets, plan.offsets
            ));
        }
        if facts.rows != plan.total_rows {
            return Err(format!(
                "rank {}: {} expanded rows, the plan says {}",
                facts.rank, facts.rows, plan.total_rows
            ));
        }
        for row in &facts.observed {
            let start = plan.offsets[row.local_expert];
            let end = start + plan.counts[row.local_expert];
            if !(start..end).contains(&row.row) {
                return Err(format!(
                    "rank {} row {} is outside expert {}'s interval {start}..{end}",
                    facts.rank, row.row, row.local_expert
                ));
            }
            // The addresses are the published layout's, not an independently
            // chosen expression: an offset that is a few bytes wrong reads a
            // value that is only *nearly* right, which a value comparison alone
            // would not name.
            if row.data_offset_used != layout.row_offset(row.row) {
                return Err(format!(
                    "rank {} row {}: data offset {} is not the layout's {}",
                    facts.rank,
                    row.row,
                    row.data_offset_used,
                    layout.row_offset(row.row)
                ));
            }
            if row.meta_offset_used != layout.meta_offset_of(row.row) {
                return Err(format!(
                    "rank {} row {}: metadata offset {} is not the layout's {}",
                    facts.rank,
                    row.row,
                    row.meta_offset_used,
                    layout.meta_offset_of(row.row)
                ));
            }
        }
    }

    let ep_vs_single = diff(ep_view.layer, single.layer)?;
    if checks == Checks::Strict {
        tolerance_error(ep_view.layer, single.layer, "EP path vs single-rank path")?;
    }
    // Each path against the host reference on **its own** inputs: the reference is the
    // third party, and holding its inputs to one path's would attribute the
    // input difference to the transport. This holds under a cache fault too --
    // the EP path's MoE does not read the cache, so a fault must leave it alone,
    // which is what makes the fault attributable to the consumer stage.
    let ep_reference = reference_for(fixture, ep_view, text_layer)?;
    let ep_moe_vs_reference = diff(ep_view.moe, &ep_reference)?;
    tolerance_error(ep_view.moe, &ep_reference, "EP path vs the host reference reference")?;
    let single_reference = reference_for(fixture, single, text_layer)?;
    let single_moe_vs_reference = diff(single.moe, &single_reference)?;
    tolerance_error(single.moe, &single_reference, "single-rank path vs the host reference reference")?;

    Ok(Stats {
        ep_vs_single,
        ep_moe_vs_reference,
        single_moe_vs_reference,
        per_rank_rows,
        padding_rows,
        padding_touched,
        covered_slots,
        expected_slots,
    })
}

// ---------------------------------------------------------------------------
// the digest the single-rank path is pinned to
// ---------------------------------------------------------------------------

/// A position-sensitive digest of an f32 tensor.
fn sha256_f32(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    sha256_hex(&bytes)
}

/// A digest of every routed expert's checkpoint bytes, in the fixture's own
/// order: the "same checkpoint" fingerprint the ownership test compares against.
fn checkpoint_expert_digest(fixture: &Fixture) -> String {
    let mut bytes = Vec::new();
    for expert in 0..fixture.shape.n_routed {
        for family in ExpertFamily::ALL {
            let payload = fixture.expert_bytes(expert, family);
            bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&payload);
        }
    }
    sha256_hex(&bytes)
}

/// A position-sensitive digest of the single-rank path's whole output: the
/// attention projection, the routing table, the MoE output (routed + shared) and
/// the layer output. Reordering any of them changes the digest; the pinned
/// constant in the test is "today".
pub fn single_rank_digest(single: &SingleRank) -> String {
    let mut bytes = Vec::new();
    for (name, values) in [
        ("attn", &single.attn),
        ("moe", &single.moe),
        ("layer", &single.layer),
    ] {
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes.extend_from_slice(b"topk_idx");
    bytes.extend_from_slice(&(single.topk_idx.len() as u64).to_le_bytes());
    for index in &single.topk_idx {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    bytes.extend_from_slice(b"topk_weights");
    bytes.extend_from_slice(&(single.topk_weights.len() as u64).to_le_bytes());
    for weight in &single.topk_weights {
        bytes.extend_from_slice(&weight.to_le_bytes());
    }
    sha256_hex(&bytes)
}

// ---------------------------------------------------------------------------
// subcommand
// ---------------------------------------------------------------------------

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|at| args.get(at + 1)).cloned()
}

fn number<T: std::str::FromStr>(text: &str, what: &str) -> Result<T, String> {
    text.parse::<T>().map_err(|_| format!("{what} expects a number, got {text:?}"))
}

/// `ep-layer0`: run the host exercise and write its report.
///
/// `--walk` runs the four-layer walk (layers 0..3, both paths, per-layer
/// figures and the cross-layer cache facts) instead of the layer-0 exercise's single layer.
pub fn run(args: &[String]) -> ExitCode {
    match run_inner(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("ep-layer0: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run_inner(args: &[String]) -> Result<(), String> {
    let mut shape = Shape::small();
    if let Some(text) = flag(args, "--ranks") {
        let ranks: usize = number(&text, "--ranks")?;
        shape = Shape::uniform(ranks, 8, shape.seed);
        shape.tokens_per_rank = (0..ranks).map(|rank| 10 + (rank * 3) % 7).collect();
    }
    if let Some(text) = flag(args, "--tokens") {
        let tokens: usize = number(&text, "--tokens")?;
        shape.tokens_per_rank = vec![tokens; shape.ranks];
    }
    if let Some(text) = flag(args, "--seed") {
        shape.seed = number(&text, "--seed")?;
    }
    if let Some(text) = flag(args, "--hidden") {
        shape.hidden = number(&text, "--hidden")?;
    }
    if let Some(text) = flag(args, "--inter") {
        shape.inter = number(&text, "--inter")?;
    }
    shape.validate()?;

    let red_proof = args.iter().any(|arg| arg == "--red-proof");
    let fixture = Arc::new(Fixture::generate(&shape)?);
    // `--walk` is the stage-3.3 four-layer exercise. It is an explicit switch and
    // the default path is untouched, so every stage-3.1 figure still measures
    // what it measured before the walk existed.
    if args.iter().any(|arg| arg == "--walk") {
        let json_out = flag(args, "--json").map(PathBuf::from);
        return walk::report(&fixture, json_out.as_deref());
    }
    let comparison = compare(&fixture, Fault::None)?;

    let mut report = json!({
        "producer": "ig-cli-v41f ep-layer0 (host transport)",
        "transport": format!("{:?}", ep::mode()),
        "geometry": {
            "ranks": shape.ranks,
            "hidden": shape.hidden,
            "inter": shape.inter,
            "n_routed": shape.n_routed,
            "topk": shape.topk,
            "tokens_per_rank": shape.tokens_per_rank,
            "max_tokens_per_rank": shape.max_tokens_per_rank(),
            "experts_per_rank": shape.experts_per_rank(),
            "expert_alignment": shape.expert_alignment,
            "capacity_rows": ep::segment_layout(&shape.geometry())?.capacity_rows,
            "seed": shape.seed,
        },
        "paths": {
            "single_rank": "per-expert ascending accumulation (the O0 S17 order), no transport",
            "ep": "dispatch + per-rank grouped expert stage + combine (ds41f-shim file transport)",
            "reference": "ds41f_ops::ep_dispatch::moe_reference",
        },
        "tolerance": {
            "abs": IDENTITY_ABS_TOL,
            "rel": IDENTITY_REL_TOL,
            "criterion": "ds41f_ops::ep_dispatch::IDENTITY_ABS_TOL / IDENTITY_REL_TOL",
            "form": "|got - want| <= 1e-6 + 1e-6 * max(|got|, |want|), elementwise",
        },
        "ep_vs_single_rank": comparison.stats.ep_vs_single.to_json(),
        "ep_moe_vs_stage_2_1": comparison.stats.ep_moe_vs_reference.to_json(),
        "single_rank_moe_vs_stage_2_1": comparison.stats.single_moe_vs_reference.to_json(),
        "fixture": fixture.dir.display().to_string(),
        "rows": {
            "dispatched": comparison.ep.rows,
            "valid_rows": comparison.ep.valid_rows,
            "expected_slots": comparison.stats.expected_slots,
            "covered_slots": comparison.stats.covered_slots,
            "per_rank": comparison.stats.per_rank_rows,
            "padding_rows": comparison.stats.padding_rows,
            "padding_touched": comparison.stats.padding_touched,
        },
        "single_rank_sha256": single_rank_digest(&comparison.single),
        "stage_2_1_reference_sha256": sha256_f32(&comparison.reference_moe),
        "checkpoint_expert_payload_sha256": checkpoint_expert_digest(&fixture),
        "verdict": "pass",
    });

    if red_proof {
        // The sabotaged run deliberately violates the routing contract, so it is
        // compared on the output only: `compare` (which enforces coverage and the
        // routing table) is the clean path's check, not the fault's.
        let target = 3usize;
        let sabotaged = ep_run(&fixture, Fault::DropToken(target))?;
        let broken = diff(&sabotaged.layer, &comparison.single.layer)?;
        let failed = reference::close_enough(
            &sabotaged.layer,
            &comparison.single.layer,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        );
        if failed.is_ok() {
            return Err(format!(
                "red proof: dropping token {target}'s rows still passed the equality check (max_abs {:e})",
                broken.max_abs
            ));
        }
        if sabotaged.valid_rows + shape.topk != comparison.ep.valid_rows {
            return Err(format!(
                "red proof: dropping token {target} changed the valid-row count by {}, expected {}; \
                 the expanded count also moves with alignment padding, so it is not compared",
                comparison.ep.valid_rows as i64 - sabotaged.valid_rows as i64,
                shape.topk
            ));
        }
        let restored = ep_run(&fixture, Fault::None)?;
        reference::close_enough(
            &restored.layer,
            &comparison.single.layer,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .map_err(|error| {
            format!("red proof: restoring the token did not heal the equality: {error}")
        })?;
        report["red_proof"] = json!({
            "dropped_token": target,
            "expanded_rows_before": comparison.ep.rows,
            "expanded_rows_after_drop": sabotaged.rows,
            "valid_rows_before": comparison.ep.valid_rows,
            "valid_rows_after_drop": sabotaged.valid_rows,
            "dropped_max_abs": broken.max_abs,
            "equality_after_drop": "failed",
            "equality_after_restore": "passed",
        });
    }

    println!(
        "EP-LAYER0 OK ranks={} rows={} ep_vs_single max_abs={:e} max_rel={:e} \
         ep_vs_reference max_abs={:e} single_vs_reference max_abs={:e}",
        shape.ranks,
        comparison.ep.valid_rows,
        comparison.stats.ep_vs_single.max_abs,
        comparison.stats.ep_vs_single.max_rel,
        comparison.stats.ep_moe_vs_reference.max_abs,
        comparison.stats.single_moe_vs_reference.max_abs,
    );

    let text = serde_json::to_string_pretty(&report)
        .map_err(|error| format!("serialise report: {error}"))?;
    match flag(args, "--json") {
        Some(path) => {
            let path = PathBuf::from(path);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
            }
            std::fs::write(&path, &text).map_err(|e| format!("write {}: {e}", path.display()))?;
            println!("EP-LAYER0 report {}", path.display());
        }
        None => println!("{text}"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_weights::ep_shard::Block;
    use ds41f_weights::moe_layout::{self, GATE_UP_INTERLEAVE};

    /// The single-rank path's pinned digest: the bytes of "today". If an edit
    /// changes the single-rank path's association order, its gate, its attention
    /// or its tail, this fails before any EP comparison can be read as a win.
    pub(crate) const SINGLE_RANK_DIGEST: &str =
        "f58ba367e2a4b7b701b90b88ca9fde08bfc3f24978a53663169a0ab76bcb3e1b";

    pub(crate) fn fixture() -> Arc<Fixture> {
        static FIXTURE: OnceLock<Arc<Fixture>> = OnceLock::new();
        Arc::clone(FIXTURE.get_or_init(|| {
            Arc::new(Fixture::generate(&Shape::small()).expect("generate the layer-0 fixture"))
        }))
    }

    /// A fixture's checkpoint directory goes with the fixture, and a removed directory
    /// leaves the exit hook's list (the statics' fixtures and failed runs' sessions
    /// stay on it until the process exits).
    #[test]
    fn a_dropped_fixture_removes_its_directory() {
        let fixture = Fixture::generate(&Shape::small()).expect("generate a fixture");
        let dir = fixture.dir.clone();
        assert!(dir.join("model.safetensors").is_file(), "{} holds the checkpoint", dir.display());
        assert!(scratch::listed(&dir));
        drop(fixture);
        assert!(!dir.exists(), "{} is removed with its fixture", dir.display());
        assert!(!scratch::listed(&dir));

        let (session, _) = fresh_session(&Shape::small()).expect("a session directory");
        assert!(session.is_dir() && scratch::listed(&session));
        scratch::remove(&session);
        assert!(!session.exists() && !scratch::listed(&session));
    }

    fn comparison() -> Arc<Comparison> {
        static COMPARISON: OnceLock<Arc<Comparison>> = OnceLock::new();
        Arc::clone(COMPARISON.get_or_init(|| {
            Arc::new(compare(&fixture(), Fault::None).expect("stage-3.1 comparison"))
        }))
    }

    fn print_diff(label: &str, diff: Diff) {
        eprintln!(
            "[{label}] max_abs={:e} max_rel={:e} (tolerance abs {:e} + rel {:e} against max(|got|,|want|))",
            diff.max_abs, diff.max_rel, IDENTITY_ABS_TOL, IDENTITY_REL_TOL
        );
    }

    /// Pairs the **EP path** with the **single-rank path**: the two must agree
    /// on the whole layer output within the host reference's tolerance. They re-associate
    /// at most `topk` f32 additions (the EP path's two-level reduction versus
    /// the single-rank path's flat per-expert accumulation), so this is
    /// toleranced, not bitwise.
    #[test]
    fn ep_layer0_matches_the_single_rank_path() {
        let comparison = comparison();
        print_diff("EP vs single-rank", comparison.stats.ep_vs_single);
        reference::close_enough(
            &comparison.ep.layer,
            &comparison.single.layer,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .expect("EP path and single-rank path must agree to the host reference's tolerance");
        assert!(
            comparison.stats.ep_vs_single.max_abs > 0.0,
            "the two paths produced identical bytes, so this fixture never re-associates and the \
             tolerance is not being exercised"
        );
        assert_eq!(comparison.ep.valid_rows, comparison.stats.expected_slots);
    }

    /// Pairs the **EP path**'s combine output with **the host reference**
    /// (`moe_reference`): the transport path must reproduce the semantics
    /// contract on the same `ffn_in`, routing table, expert function and shared
    /// bias.
    #[test]
    fn ep_moe_matches_the_stage_2_1_reference() {
        let comparison = comparison();
        print_diff("EP vs the host reference", comparison.stats.ep_moe_vs_reference);
        reference::close_enough(
            &comparison.ep.moe,
            &comparison.reference_moe,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .expect("the EP path must reproduce moe_reference");
    }

    /// Pairs the **single-rank path** with **the host reference**: the two are different
    /// association orders (per-expert versus per-slot), so the single-rank
    /// path's own bytes are pinned by a digest rather than required to equal
    /// the reference bitwise -- but they must describe the same function.
    #[test]
    fn single_rank_moe_matches_the_stage_2_1_reference() {
        let comparison = comparison();
        print_diff(
            "single-rank vs the host reference",
            comparison.stats.single_moe_vs_reference,
        );
        reference::close_enough(
            &comparison.single.moe,
            &comparison.reference_moe,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .expect("the single-rank path and moe_reference must describe the same function");
    }

    /// The single-rank path is byte-identical to today: its whole output hashes
    /// to the digest pinned by this commit, and a second run of the same function
    /// produces the same bytes.
    #[test]
    fn the_single_rank_path_is_byte_identical_to_today() {
        let fixture = fixture();
        let single = single_rank(&fixture).expect("single-rank path");
        let digest = single_rank_digest(&single);
        eprintln!("single-rank sha256 = {digest}");
        assert_eq!(
            digest, SINGLE_RANK_DIGEST,
            "the single-rank path's bytes changed; if that was deliberate, update the pinned \
             digest in this test and say why in the commit"
        );
        let again = single_rank(&fixture).expect("single-rank path, second run");
        assert_eq!(
            single_rank_digest(&again),
            digest,
            "the single-rank path is not deterministic"
        );
    }

    /// The task's disjointness test: the eight ranks' rows, read back through the
    /// transport's own pointer array, are disjoint and cover every (token,
    /// expert) pair exactly once. The expected routes come from the gate's
    /// table, not from the dispatch's own plan.
    #[test]
    fn dispatched_rows_are_disjoint_and_cover_every_slot_once() {
        let fixture = fixture();
        let comparison = comparison();
        let shape = &fixture.shape;
        let tokens = shape.tokens();
        let mut seen = vec![0u32; tokens * shape.topk];
        for facts in &comparison.ep.facts {
            for row in &facts.observed {
                let source_rank = row.meta_words[0] as usize;
                let global = shape.token_base(source_rank) + row.token;
                seen[global * shape.topk + row.slot] += 1;
                // The owning rank must be the rank the expert's contiguous block
                // is on; a row on another rank is a misroute even if the multiset
                // is right.
                assert_eq!(
                    row.expert / shape.experts_per_rank(),
                    facts.rank,
                    "row {} carries expert {} on rank {}",
                    row.row,
                    row.expert,
                    facts.rank
                );
            }
        }
        assert_eq!(
            seen.iter().filter(|count| **count == 1).count(),
            tokens * shape.topk,
            "every (token, slot) must land on exactly one rank"
        );
        assert!(
            seen.iter().all(|count| *count == 1),
            "a (token, slot) pair was dropped or dispatched twice"
        );
        assert_eq!(comparison.ep.valid_rows, tokens * shape.topk);
        eprintln!(
            "disjoint rows: {} valid of {} expanded across {:?} (padding rows {} untouched {})",
            comparison.ep.valid_rows,
            comparison.ep.rows,
            comparison.stats.per_rank_rows,
            comparison.stats.padding_rows,
            comparison.stats.padding_touched
        );
    }

    /// Pins offsets as well as values: every expanded row sits at the address the
    /// published layout says, its 32-byte metadata row is exact (all eight
    /// words), it lies in its local expert's aligned interval, padding between
    /// experts is untouched, and there is no row after the last expert.
    #[test]
    fn the_expanded_rows_are_at_the_offsets_the_layout_publishes() {
        let fixture = fixture();
        let comparison = comparison();
        let shape = &fixture.shape;
        let geometry = shape.geometry();
        let layout = ep::segment_layout(&geometry).expect("layout");
        let hidden = shape.hidden;
        let local = shape.experts_per_rank();
        assert_eq!(layout.row_stride, (hidden * 4) as i64);
        for facts in &comparison.ep.facts {
            // No trailing padding: the buffer ends at the last expert's last row.
            let last = local - 1;
            assert_eq!(
                facts.rows,
                facts.offsets[last] as usize + facts.counts[last] as usize,
                "rank {}: the row region does not end at the last expert's last row",
                facts.rank
            );
            for row in &facts.observed {
                assert_eq!(
                    row.data_offset_used,
                    layout.data_offset + row.row as i64 * layout.row_stride,
                    "rank {} row {}: data offset",
                    facts.rank,
                    row.row
                );
                assert_eq!(
                    row.meta_offset_used,
                    layout.meta_offset + row.row as i64 * layout.meta_stride,
                    "rank {} row {}: metadata offset",
                    facts.rank,
                    row.row
                );
                let start = facts.offsets[row.local_expert] as usize;
                let end = start + facts.counts[row.local_expert] as usize;
                assert!(
                    (start..end).contains(&row.row),
                    "rank {} row {} is outside expert {}'s interval {start}..{end}",
                    facts.rank,
                    row.row,
                    row.local_expert
                );
                assert_eq!(row.expert, facts.rank * local + row.local_expert);
                let source_rank = row.meta_words[0] as usize;
                let source = shape.token_base(source_rank) + row.token;
                assert_eq!(
                    row.values,
                    comparison.single.ffn_in[source * hidden..(source + 1) * hidden],
                    "rank {} row {} does not carry token {source}'s MoE input",
                    facts.rank,
                    row.row
                );
            }
            // Padding exists only between experts: the gaps plus the unused tail
            // of the segment account for every row that is not valid.
            let mut gaps = 0usize;
            for expert in 0..local - 1 {
                let end = facts.offsets[expert] as usize + facts.counts[expert] as usize;
                let next = facts.offsets[expert + 1] as usize;
                assert!(next >= end, "rank {}: expert {expert}'s interval overlaps", facts.rank);
                assert_eq!(
                    next % shape.expert_alignment,
                    0,
                    "rank {}: expert {} starts at {next}, not on the alignment",
                    facts.rank,
                    expert + 1
                );
                gaps += next - end;
            }
            let tail = layout.capacity_rows as usize - facts.rows;
            assert_eq!(
                gaps + tail,
                facts.padding_rows,
                "rank {}: the padding rows are not exactly the between-expert gaps plus the tail",
                facts.rank
            );
        }
        assert_eq!(
            comparison.stats.padding_touched, 0,
            "padding rows were written; the transport must write valid rows only"
        );
    }

    /// Rank r's expert weights are exactly the slice `ep_shard` says it owns,
    /// byte for byte, and stacking `[w1 || w3]` of one local expert still feeds
    /// the vendor's gate/up interleave (stage 2's test pins the shard's order; this
    /// one pins that the shard is what the EP path loads and that it packs).
    #[test]
    fn rank_experts_are_exactly_the_slice_ep_shard_owns() {
        let fixture = fixture();
        let shape = &fixture.shape;
        let geometry = fixture.geometry();
        let local = shape.experts_per_rank();
        for rank in 0..shape.ranks {
            let shard = fixture.shard(rank).expect("shard plan");
            let slots = shard.block_slots(Block::Text(0)).expect("layer 0 slots");
            assert_eq!(slots.len(), local);
            let ids: Vec<usize> = slots.iter().map(|slot| slot.local.logical).collect();
            assert_eq!(
                ids,
                geometry.local_logical_ids(Block::Text(0), rank).expect("local ids"),
                "rank {rank}: the loaded experts are not the geometry's slice"
            );
            assert_eq!(
                ids,
                (rank * local..(rank + 1) * local).collect::<Vec<_>>(),
                "rank {rank}: the contiguous block assignment"
            );
            let weights = read_rank_weights(&fixture, &shard, 0).expect("rank weights");
            assert_eq!(weights.experts.keys().copied().collect::<Vec<_>>(), ids);
            for slot in &slots {
                for family in ExpertFamily::ALL {
                    let entry = slot.entry(family).expect("family entry");
                    let got = shard.read(entry.hf_name()).expect("read");
                    let want = fixture.expert_bytes(slot.local.logical, family);
                    assert_eq!(
                        got.bytes, want,
                        "rank {rank} expert {} {family:?}: the shard's bytes are not the \
                         checkpoint's slice",
                        slot.local.logical
                    );
                }
            }
            // A routed expert on another rank is absent, with a named owner.
            let remote = (rank + 1) % shape.ranks * local;
            let error = shard
                .read(&format!("layers.0.ffn.experts.{remote}.w1.weight"))
                .expect_err("a remote expert must not be readable");
            assert!(
                error.contains("not local to rank"),
                "rank {rank}: reading expert {remote} did not name the owners: {error}"
            );
        }

        // The vendor interleave still consumes the shard's bytes in checkpoint
        // order: [w1 || w3] on dim 0, then the gran-8 gate/up pair map.
        let shard = fixture.shard(3).expect("shard");
        let slots = shard.block_slots(Block::Text(0)).expect("slots");
        let slot = &slots[0];
        let w1 = shard
            .read(slot.entry(ExpertFamily::W1Weight).expect("w1").hf_name())
            .expect("read w1")
            .bytes;
        let w3 = shard
            .read(slot.entry(ExpertFamily::W3Weight).expect("w3").hf_name())
            .expect("read w3")
            .bytes;
        let mut stacked = w1.clone();
        stacked.extend_from_slice(&w3);
        let row_bytes = shape.hidden * 2;
        let packed = moe_layout::interleave_gate_up_bytes(2 * shape.inter, row_bytes, &stacked)
            .expect("the interleave accepts the shard's slab");
        for pair in 0..shape.inter {
            let (gate_row, up_row) =
                moe_layout::gate_up_rows_of_pair(2 * shape.inter, GATE_UP_INTERLEAVE, pair)
                    .expect("pair map");
            assert_eq!(
                &packed[gate_row * row_bytes..(gate_row + 1) * row_bytes],
                &w1[pair * row_bytes..(pair + 1) * row_bytes],
                "packed gate row {gate_row} is not w1 row {pair}"
            );
            assert_eq!(
                &packed[up_row * row_bytes..(up_row + 1) * row_bytes],
                &w3[pair * row_bytes..(pair + 1) * row_bytes],
                "packed up row {up_row} is not w3 row {pair}"
            );
        }
    }

    /// The segment's region offsets for the layer-0 geometry, pinned as literals
    /// derived from the ABI header's documented formula (not from the layout
    /// function's output): header 80 bytes; `counts`/`offsets` 64-byte aligned,
    /// 48 i32 each; `plan_dst`/`plan_row` 256-byte aligned, 16*6 i32 each;
    /// `meta` 256-byte aligned, `capacity_rows * 32`; `data` 256-byte aligned,
    /// `capacity_rows * hidden * 4`; `combine` `16*8*hidden*4`; `flags` `16*8*4`.
    ///
    /// A row address is `ptrs[rank] + data_offset + row * row_stride`; a few
    /// bytes of error there reads a plausible number from the wrong place, which
    /// a value comparison alone would not name. `capacity_rows` is
    /// `8*16 + (48-1)*(128-1)`, the worst case for routing that selects an expert
    /// at most once per token.
    #[test]
    fn the_segment_offsets_are_pinned_for_the_layer0_geometry() {
        let fixture = fixture();
        let shape = &fixture.shape;
        let layout = ep::segment_layout(&shape.geometry()).expect("layout");
        assert_eq!(layout.capacity_rows, 8 * 16 + 47 * 127);
        assert_eq!(layout.num_local_experts, 48);
        assert_eq!(layout.num_ranks, 8);
        assert_eq!(layout.hidden, 64);
        assert_eq!(layout.header_offset, 0);
        assert_eq!(layout.counts_offset, 128);
        assert_eq!(layout.offsets_offset, 320);
        assert_eq!(layout.plan_dst_offset, 512);
        assert_eq!(layout.plan_row_offset, 1024);
        assert_eq!(layout.meta_offset, 1536);
        assert_eq!(layout.meta_stride, 32);
        assert_eq!(layout.data_offset, 196_864);
        assert_eq!(layout.row_stride, 256, "hidden 64 x f32");
        assert_eq!(layout.combine_offset, 1_757_696);
        assert_eq!(layout.combine_flags_offset, 1_790_464);
        assert_eq!(layout.segment_bytes, 1_790_976);
        assert_eq!(layout.segment_bytes % 256, 0);
        // Every observed row's address is that expression, and the segment the
        // rank wrote is the one `ptrs[rank]` names.
        let comparison = comparison();
        for facts in &comparison.ep.facts {
            for row in &facts.observed {
                assert_eq!(
                    row.data_offset_used,
                    layout.data_offset + row.row as i64 * layout.row_stride,
                    "rank {} row {}",
                    facts.rank,
                    row.row
                );
                assert_eq!(
                    row.meta_offset_used,
                    layout.meta_offset + row.row as i64 * layout.meta_stride
                );
            }
        }
    }

    /// The red proof, as a typed value rather than an edit: with
    /// [`Fault::DropToken`] the dispatch really drops one token's six rows (the
    /// published row count falls by `topk`), the equality comparison fails by an
    /// O(term) amount, and restoring the input heals it. If either direction
    /// stopped working this test would be green for the wrong reason, so both are
    /// asserted on the same fixture.
    #[test]
    fn dropping_one_tokens_rows_breaks_the_equality_and_restoring_heals_it() {
        let fixture = fixture();
        let shape = &fixture.shape;
        let single = single_rank(&fixture).expect("single-rank path");
        let committed = ep_run(&fixture, Fault::None).expect("clean run");
        let target = 3usize;
        let dropped = ep_run(&fixture, Fault::DropToken(target)).expect("sabotaged run");
        assert_eq!(
            committed.valid_rows - dropped.valid_rows,
            shape.topk,
            "the drop did not remove one token's {} valid rows from the transport",
            shape.topk
        );
        eprintln!(
            "red proof: expanded rows (padding included) {} -> {}; valid rows {} -> {}",
            committed.rows, dropped.rows, committed.valid_rows, dropped.valid_rows
        );
        let broken = diff(&dropped.layer, &single.layer).expect("diff");
        eprintln!(
            "red proof: dropping token {target} gives max_abs={:e} (tolerance {:e})",
            broken.max_abs, IDENTITY_ABS_TOL
        );
        assert!(
            reference::close_enough(
                &dropped.layer,
                &single.layer,
                IDENTITY_ABS_TOL,
                IDENTITY_REL_TOL
            )
            .is_err(),
            "a dropped token's rows passed the equality comparison, so the comparison is vacuous"
        );
        let restored = ep_run(&fixture, Fault::None).expect("restored run");
        reference::close_enough(
            &restored.layer,
            &single.layer,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .expect("restoring the input must heal the equality");
        assert_eq!(restored.rows, committed.rows);
        assert_eq!(restored.valid_rows, committed.valid_rows);
        // The token really is the one that changed: its row differs by O(term)
        // and every other token is back to the single-rank numbers.
        let hidden = shape.hidden;
        let base = target * hidden;
        assert!(
            broken.max_abs > IDENTITY_ABS_TOL,
            "the dropped term is below the tolerance, so this fixture cannot prove the red direction"
        );
        assert_eq!(
            &restored.layer[base..base + hidden],
            &committed.layer[base..base + hidden]
        );
    }

    /// The transport body is a value and the runner refuses every body but the
    /// file-mapped host one. Exercising all three values here is the host-side
    /// half; the ABI half is the device transport's `ep::mode_tests`.
    #[test]
    fn the_runner_refuses_every_transport_but_the_host_file_body() {
        assert_eq!(
            ep::mode(),
            Mode::Host,
            "the mock build must link the file-mounted host transport"
        );
        assert!(require_host_transport(Mode::Host).is_ok());
        let device = require_host_transport(Mode::CudaIpc).expect_err("a device body must be refused");
        assert!(device.contains("cudaIpc"), "{device}");
        let none = require_host_transport(Mode::None).expect_err("no transport must be refused");
        assert!(none.contains("no EP transport"), "{none}");
    }
}
