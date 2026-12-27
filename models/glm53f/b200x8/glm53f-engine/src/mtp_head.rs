//! The layer-78 MTP forward: the **host twin** (oracle) of the device draft step and
//! the data-path faces the frozen seam could not carry (plan tensors, layer-78 indexer).
//!
//! # What this module is
//!
//! The product-side host oracle for the layer-78 draft step. It ports the eight-operator
//! chain of [`crate::mtp_device::MTP_DRAFT_CHAIN`] in the upstream order
//! (`hnorm > enorm > eh_proj > attention > indexer > moe > shared_head.norm > lm_head`)
//! with the three settled design decisions:
//!
//! * **O3**: the `eh_proj` input layout is `cat([enorm(e), hnorm(h)])`, `e` first, and the
//!   order is an explicit [`ConcatOrder`] parameter -- never a comment. The production
//!   constructor refuses [`ConcatOrder::HNormThenENorm`] by name.
//! * **O2**: the position-0 mask belongs to the `Enorm` operator and runs **before** the
//!   RMSNorm (`e_raw[position == 0] = 0`).
//! * **O1**: the residual is fused **inside** `shared_head.norm`
//!   (`normed = norm(moe_out + eh_proj_out)`). The chain's `moe` op carries `moe_out`
//!   **without** the `eh_proj` base (`body_output - layer_input`), exactly the derivation the
//!   device leg runs; the norm's input is the body's own post-residual output. Adding the
//!   `eh_proj` output to a value that already includes it is a doubled residual, and the
//!   body-face witness (`glm53f-p5a2-mtp78-body-face`) names it.
//!
//! The step's recycled hidden is the **post-norm** value (`normed`), never `mlp_out` and
//! never `layer_input` (the pre-norm `glm4_moe_mtp.py` variant is a different
//! model family and is not used here).
//!
//! # Weight source
//!
//! The oracle reads its tensors through [`Mtp78Tensors`]. The production provider
//! ([`ArenaMtp78Weights`]) materialises f32 values **only** from a
//! [`crate::resident::ResidencyPlan`] + [`crate::resident::WeightArena`] pair (via
//! [`crate::mtp_device::DeviceDraftWeights`]), so the oracle and the device leg share one
//! weight source; only the execution location differs. The shared trunk `embed_tokens` row
//! is the one exception, and it is read through the same [`crate::forward::embedding_row`]
//! entrance the trunk step uses.
//!
//! # What is sandbox-judged and what is not
//!
//! The operator control flow (order, concat, masks, residual position, recycle, the
//! per-step token/hidden consumption and the named refusals) is judged without a GPU by
//! `tests/p5a2_mtp78.rs`. The **device-vs-host bitwise digest equality** is the lease
//! criterion (G-P5A2-10) and is not claimed here.

use std::collections::BTreeMap;

use glm53f_kernels::dequant;

use crate::forward::QKV_A_LAYERNORM_EPS;
use crate::mtp::{mtp_plan, MtpConfig, MtpDtype, MtpTensor, MTP78_EPS, MTP_LAYER};
use crate::mtp78_device::Mtp78StagedWindow;
use crate::mtp_device::{DeviceDraftWeights, DraftChainOp, LM_HEAD_NAME};
use crate::resident::{TensorSlot, WeightArena};
use crate::{Error, Result};

// ---------------------------------------------------------------------------
// Digests (no crypto dependency: a self-contained SHA-256)
// ---------------------------------------------------------------------------

/// A single SHA-256 round constant table (the standard K values).
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

/// Incremental SHA-256 hasher (FIPS 180-4) supporting O(1) state snapshotting via
/// [`Sha256Hasher::finalize_hex`] at multiple prefix boundaries in a single forward pass.
#[derive(Clone)]
pub struct Sha256Hasher {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    pub fn update(&mut self, mut bytes: &[u8]) {
        self.total_len = self.total_len.wrapping_add(bytes.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(bytes.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&bytes[..take]);
            self.buf_len += take;
            bytes = &bytes[take..];
            if self.buf_len == 64 {
                Self::compress(&mut self.h, &self.buf);
                self.buf_len = 0;
            }
        }
        while bytes.len() >= 64 {
            let block: &[u8; 64] = bytes[..64].try_into().expect("64-byte SHA-256 block");
            Self::compress(&mut self.h, block);
            bytes = &bytes[64..];
        }
        if !bytes.is_empty() {
            self.buf[..bytes.len()].copy_from_slice(bytes);
            self.buf_len = bytes.len();
        }
    }

    /// Snapshot the current digest without mutating the running hasher state.
    pub fn finalize_hex(&self) -> String {
        let mut h = self.h;
        let mut buf = self.buf;
        let mut len = self.buf_len;
        let bit_len = self.total_len.wrapping_mul(8);
        buf[len] = 0x80;
        len += 1;
        if len > 56 {
            buf[len..64].fill(0);
            Self::compress(&mut h, &buf);
            buf = [0u8; 64];
            len = 0;
        }
        buf[len..56].fill(0);
        buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress(&mut h, &buf);
        h.iter().map(|v| format!("{v:08x}")).collect()
    }
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

/// SHA-256 of `bytes`, lowercase hex. Self-contained so the engine adds no crypto
/// dependency; the digest is over bytes, which is what "bitwise" means for the lease.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(bytes);
    hasher.finalize_hex()
}

/// The bitwise digest of an f32 vector: the SHA-256 of its little-endian bit pattern.
///
/// The lease criterion is `digest(device) == digest(host)` **bit for bit**; a f32
/// round-trip through bf16 or any tolerance comparison changes bytes and therefore the
/// digest, which is exactly what makes the equality meaningful.
pub fn digest_f32(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    sha256_hex(&bytes)
}

/// The bitwise digest of a u32 vector (the indexer's top-k set): the SHA-256 of its
/// little-endian bit pattern. An index set has no numeric tolerance: two sets either name
/// the same keys or they do not, so this digest is compared exactly.
pub fn digest_u32(values: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    sha256_hex(&bytes)
}

/// The **16-hex** identity fingerprint of an f32 vector: FNV-1a 64 over its little-endian
/// bit patterns, rendered lowercase and zero-padded (`{:016x}`).
///
/// This is the same primitive `logits_sha` / `device_row_sha` use on the other witness
/// lines, and it is the **only** rendering of the `normed` face's digests
/// (`normed_dev_sha` / `normed_ref_sha` and the host twin). The judge requires exactly 16
/// lowercase hex, and the bitwise verdict is the equality of this rendered value, so the
/// printed digest and the compared digest must come from one call: rendering the full
/// SHA-256 ([`digest_f32`]) or truncating it to 16 characters would either fail the width
/// or let two different 256-bit digests compare equal as 64-bit prefixes.
pub fn digest16_f32(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    format!("{:016x}", crate::forward_device::fnv1a64_bytes(&bytes))
}

/// Whether `value` is exactly the 16 lowercase hex characters [`digest16_f32`] renders.
///
/// Upper case is not accepted: the producer renders with `{:016x}`, so an upper-case field
/// did not come from it, and the judge applies the same lowercase-only rule to both
/// `normed_dev_sha` and `normed_ref_sha`.
pub fn is_digest16(value: &str) -> bool {
    value.len() == 16 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

// ---------------------------------------------------------------------------
// The arithmetic order of the host leg
// ---------------------------------------------------------------------------

/// The arithmetic order a host leg runs an operator in.
///
/// The judged bitwise comparison is only meaningful against a host leg whose
/// arithmetic order matches the device kernels'. The landed host twin accumulated the
/// GEMV in f64 and the norm as "reciprocal then multiply", which is a different order
/// from `glm53f_lm_head.cu` (f32 `fmaf`, 32-lane stride, warp-shuffle tree) and
/// `glm53f_norm.cu` (256-slot f32 tree, `__fdiv_rn`). Two such legs can never produce
/// equal digests, so the f64 twin is the **retired** comparison arm, kept only so a gate
/// can inject it and watch the device-order requirement bite.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArithOrder {
    /// The device kernels' own order (the mirror this module lands).
    DeviceOrder,
    /// The retired host twin: f64 sequential GEMV, reciprocal-multiply norm.
    F64Twin,
}

impl ArithOrder {
    /// The order's name, as a gate or evidence line spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::DeviceOrder => "device_order",
            Self::F64Twin => "f64_twin",
        }
    }
}

/// How far one chain op's device arithmetic can be reproduced on the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OrderClass {
    /// The host mirror reproduces the device kernel's arithmetic order **bit for bit**
    /// (the norm and GEMV entries).
    DeviceOrderExact,
    /// The op runs the `compute_layer` half (sparse MLA, the DSA indexer, the router and
    /// the FP8 grouped GEMM / SiLU suite). Re-porting that whole kernel suite's order on
    /// the host is out of scope, so the op is judged by a documented MATH-EQ tolerance.
    MathEq,
}

impl OrderClass {
    /// The class name, as the evidence line spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::DeviceOrderExact => "exact",
            Self::MathEq => "math_eq",
        }
    }
}

/// The order class of each of the eight frozen chain ops.
///
/// This is the **single** place the split lives; the device step and the evidence check
/// both read it. The five exact ops are exactly those whose arithmetic is the RMSNorm
/// entry or the lm_head GEMV entry; the three MATH-EQ ops are the `compute_layer` half.
pub fn op_order_class(op: DraftChainOp) -> OrderClass {
    match op {
        DraftChainOp::Hnorm
        | DraftChainOp::Enorm
        | DraftChainOp::EhProj
        | DraftChainOp::SharedHeadNorm
        | DraftChainOp::DraftHead => OrderClass::DeviceOrderExact,
        DraftChainOp::Attention | DraftChainOp::Indexer | DraftChainOp::Moe => OrderClass::MathEq,
    }
}

/// The eight ops' order classes, in the frozen chain order: five exact, then the
/// `compute_layer` triple as MATH-EQ. A gate pins this literal against
/// [`crate::mtp_device::MTP_DRAFT_CHAIN`].
pub const MTP78_ORDER_CLASSES: [OrderClass; 8] = [
    OrderClass::DeviceOrderExact,
    OrderClass::DeviceOrderExact,
    OrderClass::DeviceOrderExact,
    OrderClass::MathEq,
    OrderClass::MathEq,
    OrderClass::MathEq,
    OrderClass::DeviceOrderExact,
    OrderClass::DeviceOrderExact,
];

/// The documented, reviewed MATH-EQ tolerance for the body face's numeric witnesses.
///
/// The two arms accumulate the same f32 quantities in a different order, so the result
/// differs by a few ULPs of the largest partial. `2e-5` is the base band a reviewed spec
/// amendment fixes (gate G-MTP78-12); it is **not** a silent default:
/// the evidence line carries it, and a pair whose deviation exceeds it is a named
/// refusal.
///
/// This constant stays the band for `attention` / `moe_input` / `routing` / `routed` /
/// `shared` / `moe_out` / `residual` / `norm_input`. The aggregated `normed` face does
/// **not** use it: since the exact-math rebuild that face is judged bitwise against a
/// same-flag device reference and carries **no band at all**.
pub const MTP78_MATH_EQ_TOL: f32 = 2.0e-5;

// Since the exact-math rebuild (2026-10-21) the `normed` face has **no band** any more.
//
// Two constants used to be declared here and are REMOVED (not retired to a value, not
// renamed): the `normed` face's `5.0e-5` fast-math tolerance and its `pending-review`
// review-status string (printed on every judged line as `normed_band=`). Their history
// lives in the review ledger, never in this crate: the
// identifiers are gone, and a lane line that prints `fastmath_band=`, `normed_band=` or
// `normed_tol=` is red by syntax (`scripts/glm53f/e5-accept.sh`, I-10).
//
// The cause of that band (the two approximate translation units `glm53f_swiglu.cu` /
// `glm53f_router.cu` built with `--use_fast_math`) is gone: they are now built without the
// flag and pins the arithmetic with `__fdiv_rn` / `__fadd_rn` / exact `expf`. What is
// left is not a band but a judgement: `normed` is compared **device against a same-flag
// device reference** byte for byte (`normed_dev_sha` / `normed_ref_sha` /
// `normed_bitwise=`), and the host leg's residue is a reported number only
// (`normed_host_rel_err=`), with no threshold and no influence on the verdict.
//
// The eight numeric body witnesses keep [`MTP78_MATH_EQ_TOL`]. The judge's classification is
// unchanged: a `normed` pair that is not bitwise is `GLM53F-E5_TOLERANCE`, never `OK`.

/// The MATH-EQ predicate: `|a - b| <= tol * max(1, |a|, |b|)`.
///
/// The `max(1, ...)` floor keeps the band absolute near zero, where a relative test is
/// meaningless. Equal bit patterns are equal by definition (so `-0.0 == 0.0` is not
/// accidentally green: the bitwise branch returns false and the tolerance then decides).
pub fn math_eq(a: f32, b: f32, tol: f32) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

/// The largest relative deviation between two equal-length f32 vectors: the witness the
/// MATH-EQ criterion is checked on.
///
/// A length mismatch is a named refusal (a truncated witness must not look small).
pub fn max_rel_err(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(Error::new(format!(
            "mtp78: the MATH-EQ witness has {} value(s) on one side and {} on the other",
            a.len(),
            b.len()
        )));
    }
    let mut worst = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::new(
                "mtp78: the MATH-EQ witness carries a non-finite value",
            ));
        }
        let denom = x.abs().max(y.abs()).max(1.0);
        let rel = (x - y).abs() / denom;
        if rel > worst {
            worst = rel;
        }
    }
    Ok(worst)
}

// ---------------------------------------------------------------------------
// The concat order: an explicit parameter, never a comment
// ---------------------------------------------------------------------------

/// The `eh_proj` input layout.
///
/// Production allows only [`ConcatOrder::ENormThenHNorm`]; [`ConcatOrder::HNormThenENorm`]
/// exists so a gate can inject the wrong layout and watch the named refusal fire, and so
/// the two layouts have two distinguishable literal goldens (spec G-MTP78-1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConcatOrder {
    /// `[enorm(e), hnorm(h)]` -- the upstream layout.
    ENormThenHNorm,
    /// `[hnorm(h), enorm(e)]` -- the h-first layout the frozen chain's first comment
    /// claimed; refused on the production path.
    HNormThenENorm,
}

impl ConcatOrder {
    /// The layout's name, as it appears in the evidence line (`cat=e,h`).
    pub fn name(self) -> &'static str {
        match self {
            Self::ENormThenHNorm => "e,h",
            Self::HNormThenENorm => "h,e",
        }
    }
}

/// Build the `eh_proj` input vector for either layout.
///
/// This function is deliberately total: `HNormThenENorm` must be constructible so the gate
/// can pin its distinct golden and so the production refusal lives at the head constructor
/// rather than inside the arithmetic.
pub fn eh_proj_input(order: ConcatOrder, e_norm: &[f32], h_norm: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(e_norm.len() + h_norm.len());
    match order {
        ConcatOrder::ENormThenHNorm => {
            out.extend_from_slice(e_norm);
            out.extend_from_slice(h_norm);
        }
        ConcatOrder::HNormThenENorm => {
            out.extend_from_slice(h_norm);
            out.extend_from_slice(e_norm);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------

/// The layer-78 operator geometry.
///
/// [`Mtp78Shape::checkpoint`] carries the official config's numbers; [`Mtp78Shape::micro`]
/// is the `H = 4` synthetic configuration the literal goldens are pinned on.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mtp78Shape {
    pub hidden: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    pub heads: usize,
    pub index_dim: usize,
    pub index_heads: usize,
    pub index_topk: usize,
    pub moe_inter: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub vocab: usize,
    pub routed_scaling: f32,
    pub norm_topk_prob: bool,
}

impl Mtp78Shape {
    /// The official checkpoint geometry, read from the checkpoint's own `config.json`
    /// and the layer-78 shard header (`model-00138-of-00141.safetensors`).
    ///
    /// The head/nope/v numbers are GLM-5.3's, **not** DeepSeek-V3's: `num_attention_heads
    /// = 64`, `qk_nope_head_dim = 192`, `qk_rope_head_dim = 64`, `v_head_dim = 256`,
    /// `qk_head_dim = 256`. The derived widths are therefore `q_b_proj` `[64 * 256, 2048]
    /// = [16384, 2048]` and `kv_b_proj` `[64 * (192 + 256), 512] = [28672, 512]`, exactly
    /// what `mtp_plan` measured in the shard header. A V3-shaped head count (`heads = 128`,
    /// `qk_nope = 128`) derives a 24576-wide `q_b_proj`, which is 1.5x the staged FP8
    /// buffer and used to surface as the kernel's `weight buffer shorter than [out, in]`;
    /// [`Self::expected_geometry`] now refuses that by name before any dequant.
    pub fn checkpoint() -> Self {
        Self {
            hidden: 6144,
            q_lora: 2048,
            kv_lora: 512,
            qk_nope: 192,
            qk_rope: 64,
            v_head: 256,
            heads: 64,
            index_dim: 128,
            index_heads: 32,
            index_topk: 2048,
            moe_inter: 2048,
            n_experts: 256,
            top_k: 8,
            vocab: 154_880,
            routed_scaling: 2.5,
            norm_topk_prob: true,
        }
    }

    /// The micro configuration the gates use (`H = 4`, `eh_proj` 4x8).
    ///
    /// Small but structurally complete: two q heads, a two-wide latent, a four-expert
    /// routed family and a shared expert, so the routing / projection paths run the same
    /// code as the checkpoint shape.
    pub fn micro() -> Self {
        Self {
            hidden: 4,
            q_lora: 2,
            kv_lora: 2,
            qk_nope: 2,
            qk_rope: 2,
            v_head: 2,
            heads: 2,
            index_dim: 2,
            index_heads: 1,
            index_topk: 2,
            moe_inter: 3,
            n_experts: 4,
            top_k: 2,
            vocab: 8,
            routed_scaling: 1.0,
            norm_topk_prob: true,
        }
    }

    /// `heads * (qk_nope + qk_rope)`: the `q_b_proj` output width.
    pub fn q_width(&self) -> usize {
        self.heads * (self.qk_nope + self.qk_rope)
    }

    /// `heads * (qk_nope + v_head)`: the `kv_b_proj` output width.
    pub fn kv_b_width(&self) -> usize {
        self.heads * (self.qk_nope + self.v_head)
    }

    /// `kv_lora + qk_rope`: the `kv_a_proj_with_mqa` output width.
    pub fn kv_a_width(&self) -> usize {
        self.kv_lora + self.qk_rope
    }

    /// The config-derived dtype and shape of one layer-78 tensor: what this geometry
    /// **expects** the checkpoint to hold.
    ///
    /// This is the expectation half of [`check_mtp78_before_dequant`]. The declared half
    /// is `mtp_plan`'s shard-header entry (plus the checkpoint's own plan entry for the
    /// routed experts and the trunk head), so the two are compared before any byte is
    /// read. A name outside the layer-78 surface is a named refusal; `lm_head.weight` is
    /// the one **trunk** tensor the head consumes (the checkpoint has no
    /// `shared_head.head`), so its geometry is the trunk head's `[vocab, hidden]` BF16.
    pub fn expected_geometry(&self, name: &str) -> Result<Mtp78Expected> {
        let s = self;
        let hidden = s.hidden as u32;
        let bf16 = |shape: Vec<u32>| Mtp78Expected {
            dtype: MtpDtype::Bf16,
            shape,
        };
        let fp8 = |out: usize, inn: usize| Mtp78Expected {
            dtype: MtpDtype::Fp8E4M3,
            shape: vec![out as u32, inn as u32],
        };
        // The trunk head: `shared_head.head` is absent from the checkpoint, so step 8 runs
        // the trunk `lm_head.weight`. It is BF16 (the registry's
        // unquantized 541 carry `lm_head`), `[vocab, hidden]`.
        if name == "lm_head.weight" {
            return Ok(bf16(vec![s.vocab as u32, hidden]));
        }
        let short = name
            .strip_prefix(&format!("model.layers.{MTP_LAYER}."))
            .ok_or_else(|| {
                Error::new(format!(
                    "mtp78: {name} is not a layer-{MTP_LAYER} tensor, so the host leg has no \
                     config-derived geometry to check it against"
                ))
            })?;
        let expected = match short {
            "hnorm.weight"
            | "enorm.weight"
            | "shared_head.norm.weight"
            | "input_layernorm.weight"
            | "post_attention_layernorm.weight" => bf16(vec![hidden]),
            "eh_proj.weight" => bf16(vec![hidden, 2 * hidden]),
            "self_attn.q_a_proj.weight" => fp8(s.q_lora, s.hidden),
            "self_attn.q_a_layernorm.weight" => bf16(vec![s.q_lora as u32]),
            "self_attn.q_b_proj.weight" => fp8(s.q_width(), s.q_lora),
            "self_attn.kv_a_proj_with_mqa.weight" => fp8(s.kv_a_width(), s.hidden),
            "self_attn.kv_a_layernorm.weight" => bf16(vec![s.kv_lora as u32]),
            "self_attn.kv_b_proj.weight" => fp8(s.kv_b_width(), s.kv_lora),
            "self_attn.o_proj.weight" => fp8(s.hidden, s.heads * s.v_head),
            "self_attn.indexer.wk.weight" => fp8(s.index_dim, s.hidden),
            "self_attn.indexer.wq_b.weight" => fp8(s.index_heads * s.index_dim, s.q_lora),
            "self_attn.indexer.weights_proj.weight" => {
                bf16(vec![s.index_heads as u32, hidden])
            }
            "self_attn.indexer.k_norm.weight" | "self_attn.indexer.k_norm.bias" => {
                bf16(vec![s.index_dim as u32])
            }
            "mlp.gate.weight" => bf16(vec![s.n_experts as u32, hidden]),
            "mlp.gate.e_score_correction_bias" => Mtp78Expected {
                dtype: MtpDtype::F32,
                shape: vec![s.n_experts as u32],
            },
            "mlp.shared_experts.gate_proj.weight" | "mlp.shared_experts.up_proj.weight" => {
                fp8(s.moe_inter, s.hidden)
            }
            "mlp.shared_experts.down_proj.weight" => fp8(s.hidden, s.moe_inter),
            _ => {
                // The block-scale sibling of any FP8 weight: its grid follows the weight.
                if let Some(base) = short.strip_suffix("_scale_inv") {
                    let weight_name = format!("model.layers.{MTP_LAYER}.{base}");
                    let weight = self.expected_geometry(&weight_name)?;
                    let (out, inn) = two_dims(&weight.shape, &weight_name)?;
                    let (rows, cols) = dequant::weight_scale_shape(out, inn);
                    Mtp78Expected {
                        dtype: MtpDtype::F32,
                        shape: vec![rows, cols],
                    }
                } else if let Some(leaf) = routed_expert_leaf(short) {
                    let (out, inn) = match leaf {
                        "gate_proj" | "up_proj" => (s.moe_inter, s.hidden),
                        "down_proj" => (s.hidden, s.moe_inter),
                        _ => unreachable!("routed_expert_leaf is total over its leaves"),
                    };
                    fp8(out, inn)
                } else {
                    return Err(Error::new(format!(
                        "mtp78: no config-derived geometry is recorded for {name}; the host leg \
                         refuses to dequant a layer-78 tensor it cannot check"
                    )));
                }
            }
        };
        Ok(expected)
    }
}

/// One layer-78 tensor's config-derived dtype and shape
/// ([`Mtp78Shape::expected_geometry`]).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78Expected {
    pub dtype: MtpDtype,
    pub shape: Vec<u32>,
}

/// The name of a dtype for refusal messages.
fn mtp78_dtype_name(dtype: MtpDtype) -> &'static str {
    match dtype {
        MtpDtype::Fp8E4M3 => "F8_E4M3",
        MtpDtype::Bf16 => "BF16",
        MtpDtype::F32 => "F32",
    }
}

/// The byte length `dtype x shape` declares.
pub fn mtp78_dtype_bytes(dtype: MtpDtype, shape: &[u32]) -> usize {
    let elements: u64 = shape.iter().map(|&d| d as u64).product();
    let per_element: u64 = match dtype {
        MtpDtype::Fp8E4M3 => 1,
        MtpDtype::Bf16 => 2,
        MtpDtype::F32 => 4,
    };
    (elements * per_element) as usize
}

/// `(out, in)` of a 2-D declared shape, or a named refusal.
fn two_dims(shape: &[u32], name: &str) -> Result<(u32, u32)> {
    match shape {
        [out, inn] => Ok((*out, *inn)),
        _ => Err(Error::new(format!(
            "mtp78: {name} is not a 2-D tensor (shape {shape:?}); the FP8 block geometry \
             needs an [out, in] pair"
        ))),
    }
}

/// The projection leaf of a routed-expert layer-78 name
/// (`mlp.experts.{e}.{gate,up,down}_proj.weight`), or `None`.
fn routed_expert_leaf(short: &str) -> Option<&'static str> {
    let rest = short.strip_prefix("mlp.experts.")?;
    let (_expert, tail) = rest.split_once('.')?;
    let (leaf, kind) = tail.split_once('.')?;
    if kind != "weight" {
        return None;
    }
    match leaf {
        "gate_proj" => Some("gate_proj"),
        "up_proj" => Some("up_proj"),
        "down_proj" => Some("down_proj"),
        _ => None,
    }
}

/// Refuse a host-leg tensor whose config-derived geometry disagrees with the checkpoint's
/// own declaration (the shard header `mtp_plan` recorded) or whose staged slot is not the
/// declared size -- **before** any byte is read and long before the FP8 kernel would report
/// its shape-free `weight buffer shorter than [out, in]`.
///
/// The message names the tensor and both dtype/shape/byte pairs, so a wrong layer-78
/// geometry (for example a V3 head count) is a diagnosis, not a kernel error.
pub fn check_mtp78_before_dequant(
    name: &str,
    expected: &Mtp78Expected,
    declared: &MtpTensor,
    slot_len: usize,
) -> Result<()> {
    let expected_bytes = mtp78_dtype_bytes(expected.dtype, &expected.shape);
    let declared_bytes = mtp78_dtype_bytes(declared.dtype, &declared.shape);
    if expected.dtype != declared.dtype || expected.shape != declared.shape {
        return Err(Error::new(format!(
            "mtp78: {name} geometry mismatch before dequant: the layer-{MTP_LAYER} config implies \
             {} {:?} ({expected_bytes} B), but the checkpoint declares {} {:?} ({declared_bytes} B); \
             refusing instead of dequantising with a shape the checkpoint does not have",
            mtp78_dtype_name(expected.dtype),
            expected.shape,
            mtp78_dtype_name(declared.dtype),
            declared.shape,
        )));
    }
    if slot_len != declared_bytes {
        return Err(Error::new(format!(
            "mtp78: {name} staged slot is {slot_len} B, but the checkpoint declares {} {:?} = \
             {declared_bytes} B; refusing before dequant",
            mtp78_dtype_name(declared.dtype),
            declared.shape,
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The tensor provider
// ---------------------------------------------------------------------------

/// The f32 tensors one layer-78 forward needs.
///
/// Names are the full checkpoint names (`model.layers.78.*`). The provider returns f32,
/// so the arithmetic never sees FP8 block scales; materialising f32 from the arena bytes is
/// the provider's job, and doing it in one place is what keeps the oracle and the device
/// leg on the same weights.
pub trait Mtp78Tensors {
    /// One tensor by its full checkpoint name.
    fn get(&self, name: &str) -> Result<Vec<f32>>;
    /// One `embed_tokens` row (the shared trunk embedding).
    fn embedding_row(&self, token: u32) -> Result<Vec<f32>>;
    /// True when the tensor exists (used for the named indexer / plan-tensor refusals).
    fn has(&self, name: &str) -> bool;
    /// How [`Self::get`] materialised `name`: the source dtype the f32 values came from
    /// (`bf16-widened`, `f32`, ...). The `enorm` operand witness compares it between the
    /// legs, so the historical "norm weight BF16 vs f32" class surfaces as a named
    /// `enorm_dtype` difference instead of only as a numeric one. A provider whose values
    /// are genuinely f32 (the gate fixtures) keeps the default.
    fn weight_source(&self, _name: &str) -> &'static str {
        "f32"
    }
    /// The raw FP8 operand pair of a quantised tensor (`None` for a provider whose tensors
    /// are already f32/bf16, e.g. the gate fixtures).
    ///
    /// The five MLA projections run the FP8 block GEMM on the device, which reads the
    /// arena's e4m3 bytes and F32 block scales directly. A provider that can hand those
    /// bytes over lets [`fp8_matvec_device_order_f32`] mirror that kernel on its own
    /// operands instead of on a pre-dequantised f32 table; the default keeps every
    /// existing provider on the f32 path.
    fn fp8_parts(&self, _name: &str) -> Result<Option<Fp8WeightParts>> {
        Ok(None)
    }
}

/// The `enorm` position-0 zero mask, shared by the host leg and the device
/// entry table so the two cannot drift: at position 0 every value is zeroed *before* the
/// norm, at any other position the row is returned unchanged.
pub fn enorm_mask(row: &[f32], position: u32) -> Vec<f32> {
    let mut masked = row.to_vec();
    if position == 0 {
        for v in masked.iter_mut() {
            *v = 0.0;
        }
    }
    masked
}

/// The full checkpoint name of a layer-78 tensor.
pub fn layer78(name: &str) -> String {
    format!("model.layers.{MTP_LAYER}.{name}")
}

/// The short evidence name of one of the five MLA projections (`q_a_proj`, `o_proj`, ...),
/// so the witness line names the projection without repeating the checkpoint prefix.
pub fn projection_short_name(name: &str) -> String {
    let base = name
        .strip_prefix(&format!("model.layers.{MTP_LAYER}.self_attn."))
        .unwrap_or(name);
    base.strip_suffix(".weight").unwrap_or(base).to_string()
}

/// A synthetic f32 provider: the gate fixtures' weight table.
#[derive(Clone, Debug, Default)]
pub struct Mtp78F32Weights {
    tensors: BTreeMap<String, Vec<f32>>,
    embeddings: Vec<f32>,
    vocab: usize,
    hidden: usize,
}

impl Mtp78F32Weights {
    /// A provider with a zeroed embedding table of `vocab x hidden`.
    pub fn new(vocab: usize, hidden: usize) -> Self {
        Self {
            tensors: BTreeMap::new(),
            embeddings: vec![0.0; vocab * hidden],
            vocab,
            hidden,
        }
    }

    /// Insert one layer-78 tensor by its short name (`hnorm.weight`).
    pub fn insert(&mut self, short_name: &str, values: Vec<f32>) {
        self.tensors.insert(layer78(short_name), values);
    }

    /// Insert a tensor by its full global name (`lm_head.weight`), which is a trunk tensor
    /// the MTP head consumes but does not own.
    pub fn insert_global(&mut self, name: &str, values: Vec<f32>) {
        self.tensors.insert(name.to_string(), values);
    }

    /// Set one embedding row.
    pub fn set_embedding_row(&mut self, token: u32, values: &[f32]) {
        let start = token as usize * self.hidden;
        self.embeddings[start..start + self.hidden].copy_from_slice(values);
    }

    /// The number of stored tensors (the router experts included).
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// True when nothing was inserted.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

impl Mtp78Tensors for Mtp78F32Weights {
    fn get(&self, name: &str) -> Result<Vec<f32>> {
        self.tensors.get(name).cloned().ok_or_else(|| {
            Error::new(format!(
                "mtp78: the host oracle's weight table has no tensor {name}"
            ))
        })
    }

    fn embedding_row(&self, token: u32) -> Result<Vec<f32>> {
        if (token as usize) >= self.vocab {
            return Err(Error::new(format!(
                "mtp78: embedding row {token} is outside the {}-row table",
                self.vocab
            )));
        }
        let start = token as usize * self.hidden;
        Ok(self.embeddings[start..start + self.hidden].to_vec())
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}

/// The production provider: f32 materialised from the **one** weight source,
/// [`DeviceDraftWeights`] (which is built from a `ResidencyPlan` + `WeightArena`).
///
/// Only the arena's registered slots are read; a tensor the plan does not hold is a named
/// refusal. The layer-78 indexer is checked first: a missing indexer weight is a named
/// refusal, never a dense-MLA fallback.
pub struct ArenaMtp78Weights<'a> {
    weights: &'a DeviceDraftWeights,
    arena: &'a WeightArena,
    /// The staged layer-78 **streamed window** (the routed-expert family plus the rebased
    /// trunk head), when the caller staged it. `None` keeps the resident-only reading: a
    /// streamed slot then goes to the resident arena and keeps the arena's own "not
    /// registered" refusal (upgraded to the actionable window refusal when the arena really
    /// cannot serve it). See [`crate::mtp78_device::Mtp78StagedWindow`].
    window: Option<&'a Mtp78StagedWindow>,
    shape: Mtp78Shape,
    /// The checkpoint's **own** declaration for every layer-78 tensor (dtype and shape
    /// from the shard headers, `mtp_plan`): the declared half of the pre-dequant check.
    declared: BTreeMap<String, MtpTensor>,
    /// The shared trunk embedding table (`vocab x hidden`), supplied by the trunk loader.
    /// The arena holds layer-78 weights only, so the embedding is the one input the caller
    /// must add; without it the oracle refuses by name rather than inventing rows.
    ///
    /// [`Self::with_embedding_row`] fills this field with **one** token's row and sets
    /// [`Self::embedding_token`], so an on-demand caller never materialises `vocab * hidden`.
    embeddings: Option<Vec<f32>>,
    /// The one token [`Self::embeddings`] carries when it is a single staged row
    /// (`None` = the whole table).
    embedding_token: Option<u32>,
}

impl<'a> ArenaMtp78Weights<'a> {
    /// Bind the oracle to the device leg's weight source and check the indexer surface.
    pub fn from_draft_weights(
        weights: &'a DeviceDraftWeights,
        arena: &'a WeightArena,
        shape: Mtp78Shape,
    ) -> Result<Self> {
        for name in [
            "self_attn.indexer.wk.weight",
            "self_attn.indexer.wq_b.weight",
            "self_attn.indexer.weights_proj.weight",
            "self_attn.indexer.k_norm.weight",
        ] {
            if weights.slot_for(&layer78(name)).is_err() {
                return Err(Error::new(format!(
                    "mtp78: layer {MTP_LAYER} needs its own DSA indexer; a dense-MLA fallback \
                     is not permitted (missing {})",
                    layer78(name)
                )));
            }
        }
        let mut declared: BTreeMap<String, MtpTensor> = mtp_plan(&MtpConfig::model())?
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect();
        // The MTP weight view now carries two families `mtp_plan` deliberately does not
        // enumerate: the 1536-name layer-78 routed-expert family (streamed) and
        // the trunk `lm_head.weight` (step 8, `shared_head.head` absent). Their dtype and
        // shape are the measured uniform layer-78 geometry, so the pre-dequant check
        // still holds their staged slot to the declared byte length by name. A slot the
        // view does not carry contributes nothing, so the older fixtures stay untouched.
        for slot in weights.expert_slots() {
            let expected = shape.expected_geometry(&slot.name)?;
            declared.insert(
                slot.name.clone(),
                MtpTensor {
                    name: slot.name.clone(),
                    dtype: expected.dtype,
                    shape: expected.shape,
                },
            );
        }
        if let Ok(head) = weights.trunk_head_slot() {
            let expected = shape.expected_geometry(&head.name)?;
            declared.insert(
                head.name.clone(),
                MtpTensor {
                    name: head.name.clone(),
                    dtype: expected.dtype,
                    shape: expected.shape,
                },
            );
        }
        Ok(Self {
            weights,
            arena,
            window: None,
            shape,
            declared,
            embeddings: None,
            embedding_token: None,
        })
    }

    /// Attach the staged layer-78 streamed window
    /// ([`crate::mtp78_device::Mtp78StagedWindow`]).
    ///
    /// With a window attached, the layer-78 **routed-expert family** and the trunk
    /// `lm_head.weight` are read out of the window's arena (the routed experts keep their
    /// layer-local window offsets and the head is rebased into that arena's tail). The
    /// resident arena stays the source of the 33 non-routed layer-78 tensors, so the two
    /// address spaces `ResidencyPlan` declares are kept apart. The window is built from this
    /// same [`DeviceDraftWeights`], so it is still one weight source and not a private path.
    pub fn with_streamed_window(mut self, window: &'a Mtp78StagedWindow) -> Self {
        self.window = Some(window);
        self
    }

    /// Attach the shared trunk embedding table (`vocab x hidden`), read through the trunk
    /// loader so the oracle and the trunk step look up the same row.
    pub fn with_embeddings(mut self, table: Vec<f32>) -> Result<Self> {
        let want = self.shape.vocab * self.shape.hidden;
        if table.len() != want {
            return Err(Error::new(format!(
                "mtp78: the embedding table has {} values, expected vocab*hidden = {want}",
                table.len()
            )));
        }
        self.embeddings = Some(table);
        self.embedding_token = None;
        Ok(self)
    }

    /// Attach **one** token's embedding row, read on demand (the MTP draft step's staging
    /// path). The full `vocab * hidden` table is never materialised: the row is the only
    /// embedding value this provider can answer, and a lookup of any other token refuses by
    /// name rather than silently reading table bytes that were never staged.
    pub fn with_embedding_row(mut self, token: u32, row: Vec<f32>) -> Result<Self> {
        if (token as usize) >= self.shape.vocab {
            return Err(Error::new(format!(
                "mtp78: embedding token {token} is outside the {}-row table",
                self.shape.vocab
            )));
        }
        if row.len() != self.shape.hidden {
            return Err(Error::new(format!(
                "mtp78: the staged embedding row for token {token} has {} value(s), hidden is {}",
                row.len(),
                self.shape.hidden
            )));
        }
        self.embeddings = Some(row);
        self.embedding_token = Some(token);
        Ok(self)
    }

    /// The shape the provider was built with (used by the caller to size the head).
    pub fn shape(&self) -> Mtp78Shape {
        self.shape
    }
}

impl Mtp78Tensors for ArenaMtp78Weights<'_> {
    fn get(&self, name: &str) -> Result<Vec<f32>> {
        let route = self.route(name)?;
        // The dtype/shape come from the checkpoint's own declaration, never from a name
        // heuristic, and the expectation is checked before a single byte is read, so a
        // wrong layer-78 geometry can never reach the FP8 kernel's cryptic "buffer shorter
        // than [out, in]".
        let declared = self.declared_for(name)?;
        let expected = self.shape.expected_geometry(name)?;
        check_mtp78_before_dequant(name, &expected, declared, route.len())?;
        let raw = self.read_route(name, route)?;
        match declared.dtype {
            MtpDtype::F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            MtpDtype::Bf16 => Ok(raw
                .chunks_exact(2)
                .map(|c| dequant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            MtpDtype::Fp8E4M3 => {
                let (out_dim, in_dim) = two_dims(&declared.shape, name)?;
                let scale_name = format!("{name}_scale_inv");
                let scale_route = self.route(&scale_name).map_err(|e| {
                    Error::new(format!(
                        "mtp78: FP8 tensor {name} has no block scale: {e}"
                    ))
                })?;
                let scale_declared = self.declared_for(&scale_name)?;
                let scale_expected = self.shape.expected_geometry(&scale_name)?;
                check_mtp78_before_dequant(
                    &scale_name,
                    &scale_expected,
                    scale_declared,
                    scale_route.len(),
                )?;
                let scales_raw = self.read_route(&scale_name, scale_route)?;
                let scales: Vec<f32> = scales_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let mut out = vec![0.0f32; out_dim as usize * in_dim as usize];
                dequant::dequant_block_f32_host(
                    &raw,
                    &scales,
                    out_dim,
                    in_dim,
                    dequant::weight_scale_shape(out_dim, in_dim),
                    &mut out,
                )
                .map_err(|e| Error::new(format!("mtp78: dequant of {name} failed: {e}")))?;
                Ok(out)
            }
        }
    }

    /// The raw FP8 operand pair, validated exactly like [`Self::get`]'s FP8 branch: the
    /// same declared dtype/geometry checks run before a byte is read, and a non-FP8 tensor
    /// answers `None` so the caller keeps the f32 path.
    fn fp8_parts(&self, name: &str) -> Result<Option<Fp8WeightParts>> {
        let route = self.route(name)?;
        let declared = self.declared_for(name)?;
        let expected = self.shape.expected_geometry(name)?;
        check_mtp78_before_dequant(name, &expected, declared, route.len())?;
        if declared.dtype != MtpDtype::Fp8E4M3 {
            return Ok(None);
        }
        let (out_dim, in_dim) = two_dims(&declared.shape, name)?;
        let scale_name = format!("{name}_scale_inv");
        let scale_route = self.route(&scale_name).map_err(|e| {
            Error::new(format!(
                "mtp78: FP8 tensor {name} has no block scale: {e}"
            ))
        })?;
        let scale_declared = self.declared_for(&scale_name)?;
        let scale_expected = self.shape.expected_geometry(&scale_name)?;
        check_mtp78_before_dequant(&scale_name, &scale_expected, scale_declared, scale_route.len())?;
        let raw = self.read_route(name, route)?;
        let scales_raw = self.read_route(&scale_name, scale_route)?;
        let scales: Vec<f32> = scales_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(Some(Fp8WeightParts {
            raw,
            scales,
            out_dim,
            in_dim,
            scale_dims: dequant::weight_scale_shape(out_dim, in_dim),
        }))
    }

    fn embedding_row(&self, token: u32) -> Result<Vec<f32>> {
        match (&self.embeddings, self.embedding_token) {
            (Some(row), Some(only)) if only == token => Ok(row.clone()),
            (Some(_), Some(only)) => Err(Error::new(format!(
                "mtp78: this provider staged only token {only}'s embedding row (on demand); \
                 token {token} has no row, so attach the full table or stage that token's row"
            ))),
            (Some(table), None) => {
                if (token as usize) >= self.shape.vocab {
                    return Err(Error::new(format!(
                        "mtp78: embedding row {token} is outside the {}-row table",
                        self.shape.vocab
                    )));
                }
                let start = token as usize * self.shape.hidden;
                Ok(table[start..start + self.shape.hidden].to_vec())
            }
            (None, _) => Err(Error::new(
                "mtp78: the arena provider carries layer-78 weights only; attach the shared \
                 trunk embedding table with with_embeddings (forward::embedding_row)",
            )),
        }
    }

    fn has(&self, name: &str) -> bool {
        self.weights.slot_for(name).is_ok()
    }

    /// The declared dtype [`Self::get`] widened `name` from. A tensor the checkpoint plan
    /// does not declare reports `unreported` rather than a guessed dtype.
    fn weight_source(&self, name: &str) -> &'static str {
        match self.declared_for(name) {
            Ok(tensor) => match tensor.dtype {
                MtpDtype::Bf16 => "bf16-widened",
                MtpDtype::F32 => "f32",
                MtpDtype::Fp8E4M3 => "fp8-dequant",
            },
            Err(_) => "unreported",
        }
    }
}

impl ArenaMtp78Weights<'_> {
    /// The checkpoint's declared dtype and shape for `name`: the shard-header entry
    /// `mtp_plan` recorded, or -- for the routed-expert family and the trunk `lm_head.weight`
    /// -- the uniform layer-78 geometry the MTP weight view carries. A tensor neither source
    /// declares is a named refusal rather than an unvalidated dequant.
    fn declared_for(&self, name: &str) -> Result<&MtpTensor> {
        self.declared.get(name).ok_or_else(|| {
            Error::new(format!(
                "mtp78: {name} is not in the layer-{MTP_LAYER} checkpoint plan, so the host leg \
                 has no declared dtype/shape to check it against"
            ))
        })
    }

    /// Resolve one tensor to the register that holds its **registered** slot: the staged
    /// streamed window for the layer-78 routed-expert family and the trunk head, the
    /// resident arena for every other layer-78 tensor.
    ///
    /// A streamed name with **no** window attached falls through to the resident arena and
    /// keeps the arena's own "not registered" refusal -- and gains the actionable window
    /// refusal instead when the resident arena really cannot serve it. A streamed name or
    /// the trunk head that the attached window did **not** stage is refused too, so a
    /// partially staged window cannot silently fall back to the resident arena's stale
    /// bytes. A name the weight view does not carry keeps the view's own refusal.
    ///
    /// The window route carries only the plan slot's **length** (metadata): the bytes are read
    /// by [`Self::read_route`] through [`crate::mtp78_device::Mtp78StagedWindow::read_name`],
    /// which stages the expert set on demand in the routed-on-demand mode and reads
    /// the already-staged slot in the whole-window mode. Both modes therefore check the
    /// declared geometry before a byte is read and read through one byte entrance.
    fn route(&self, name: &str) -> Result<Route<'_>> {
        if let Some(window) = self.window {
            if let Some(slot) = window.slot(name) {
                return Ok(Route::Window { len: slot.len });
            }
            if self.weights.is_streamed_slot(name) || name == LM_HEAD_NAME {
                return Err(Error::new(format!(
                    "mtp78: the staged layer-{MTP_LAYER} streamed window does not hold {name}; the \
                     window is the draft step's only source for the routed-expert family and the \
                     trunk {LM_HEAD_NAME}, so a missing slot is refused rather than read from the \
                     resident arena"
                )));
            }
        }
        let slot = self.weights.slot_for(name).map_err(|e| {
            Error::new(format!(
                "mtp: the draft chain op needs tensor {name}, but {e}"
            ))
        })?;
        if self.window.is_none()
            && self.weights.is_streamed_slot(name)
            && self.arena.check_slot(slot).is_err()
        {
            return Err(Error::new(format!(
                "mtp78: {name} is a layer-{MTP_LAYER} streamed routed-expert slot, but this provider \
                 has no staged streamed window and the resident arena does not hold it; the resident \
                 arena cannot serve a streamed slot -- stage the window (Mtp78StagedWindow) and \
                 attach it with ArenaMtp78Weights::with_streamed_window"
            )));
        }
        Ok(Route::Arena {
            len: slot.len,
            arena: self.arena,
            slot,
        })
    }

    /// Read the bytes of a resolved tensor. The window route goes through the window's one byte
    /// entrance (which stages on demand in the routed-on-demand mode), the arena route through
    /// the resident arena's.
    fn read_route(&self, name: &str, route: Route<'_>) -> Result<Vec<u8>> {
        match route {
            Route::Window { .. } => self
                .window
                .ok_or_else(|| Error::new("mtp78: a window route has no window"))?
                .read_name(name),
            Route::Arena { arena, slot, .. } => arena.read_slot_bytes(slot),
        }
    }
}

/// Where one layer-78 tensor's bytes come from: the staged window (the routed-expert family and
/// the trunk head) or the resident arena.
enum Route<'a> {
    /// The staged window holds the slot; `len` is the plan slot's declared byte length.
    Window { len: usize },
    /// The resident arena holds the slot.
    Arena {
        len: usize,
        arena: &'a WeightArena,
        slot: &'a TensorSlot,
    },
}

impl Route<'_> {
    /// The plan slot's byte length, checked before any read.
    fn len(&self) -> usize {
        match self {
            Route::Window { len } | Route::Arena { len, .. } => *len,
        }
    }
}

// ---------------------------------------------------------------------------
// The step's observable surface
// ---------------------------------------------------------------------------

/// One layer-78 draft step's activations, one name per
/// [`crate::mtp_device::DraftChainOp::output`].
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78Step {
    /// The accepted token's raw embedding row (`enorm`'s input before the position-0
    /// zero mask). Carried so the input face's first component can be digested on both
    /// legs; a different token/position/row shows up here before any arithmetic runs.
    pub embedding_row: Vec<f32>,
    /// The `enorm` input after the position-0 zero mask (the mask is inside
    /// `Enorm`, before the norm). The exact vector the norm was handed.
    pub enorm_input: Vec<f32>,
    /// The `[e_norm, h_norm]` concatenation the `eh_proj` GEMV consumed (the input face
    /// of the judged `layer_input`), in the production order (`e` first).
    pub eh_proj_cat: Vec<f32>,
    pub h_norm: Vec<f32>,
    pub e_norm: Vec<f32>,
    pub layer_input: Vec<f32>,
    /// The `attention` op's output **before** its residual add: the `o_proj` projection
    /// alone (the device's `oa` row). The MoE-input witness compares it against the device
    /// row and, only when it agrees, attributes a post-residual difference to the residual
    /// add itself.
    pub attention_proj: Vec<f32>,
    /// The five MLA projections' per-stage operand records (one representative row each),
    /// in run order (`q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`).
    /// Each record separates the e4m3 decode, the block-scale application, the product, the
    /// accumulation sequence and the stored f32 value, so a future mismatch names the
    /// operator class ([`projection_stage_class`]) instead of only "the row differs".
    /// Empty for a provider that hands out no raw FP8 operands.
    pub attention_stages: Vec<(String, Fp8ProjectionStages)>,
    /// The `attention` op's output: the post-attention residual stream
    /// (`layer_input + o_proj(attn)`). This is the running hidden the `moe` op consumes.
    pub attention_out: Vec<f32>,
    pub index_topk: Vec<u32>,
    /// The `moe` op's output per O1: the post-MLP residual stream **minus** the `eh_proj`
    /// residual base, so `mlp_out + layer_input` is the body's own output. This is the
    /// same derivation the device leg performs
    /// (`mtp78_device::Mtp78EntryTable::launch_compute_layer`: `body_output - layer_input`);
    /// the two legs must agree on it or the body-face witness compares two quantities.
    pub mlp_out: Vec<f32>,
    /// The MLP half's own output: the routed experts plus the shared expert, **before**
    /// the MLP residual add (`moe_out` of the body-face witness).
    pub moe_out: Vec<f32>,
    /// The MoE half's internal surface, one level below [`Self::moe_out`]: the normed
    /// post-attention input, the router's selection and weights, and the routed and shared
    /// contributions kept apart. The body-face witness bisects the MLP half into these, so
    /// a lease names the wrong side inside the MoE rather than only "moe".
    pub moe_trace: Mtp78MoeTrace,
    /// The body's residual sum: `attention_out + moe_out`, the hidden the layer-78 body
    /// returns (the device leg reads it back with `read_hidden_row`).
    pub residual_sum: Vec<f32>,
    /// The exact vector handed to `shared_head.norm`: O1's `moe_out + residual` with
    /// `residual = layer_input`, i.e. the body's post-residual hidden.
    pub norm_input: Vec<f32>,
    pub normed: Vec<f32>,
    pub draft_logits: Vec<f32>,
    pub draft_token: u32,
    /// The `previous_hidden_states` this step **consumed** (the caller's `hidden`). The
    /// value the *next* step must be given is [`Layer78Head::recycled`], the post-norm
    /// output: the two are equal only when the recycle convention is post-norm.
    pub previous_hidden: Vec<f32>,
    /// The operands `enorm` actually consumed, digitised one level finer than `e_norm`.
    /// Captured here because this is the only point that holds both the exact input row and
    /// the widened weight the norm ran over; the input-face witness reads it back.
    pub enorm_operands: Mtp78EnormOperands,
}

/// The layer-78 MoE half's internal surface, one level below
/// [`Mtp78Step::moe_out`].
///
/// The body-face witness's `moe_out` component is a single digest, so it can only say
/// *that* the MLP half and its device twin disagree. These five values are the pieces the MoE
/// bisect needs, in the order the router runs them:
///
/// * `input` -- the post-attention RMSNorm's output, i.e. the one row the router and both
///   expert families consume;
/// * `indices` / `weights` -- the router's selection (compared exactly) and the weights it
///   paired with that selection (compared numerically). The selection scores are
///   `sigmoid(gate . x) + e_score_correction_bias`, the weights are the **unbiased**
///   `sigmoid(gate . x)` of the selected experts, normalised and scaled -- the kernel's
///   `scores`/`choice` split, never a biased logit;
/// * `routed` -- the top-k experts' weighted sum alone;
/// * `shared` -- the shared expert alone (exactly once);
/// * `moe_out` -- `routed + shared`, the MLP half's own output before the residual.
///
/// `residual_sum` is carried beside them so the witness's `residual` component stays the
/// host leg's own quantity.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78MoeTrace {
    pub input: Vec<f32>,
    /// The f32 **widened** post-attention norm weight this `moe` call consumed. Carried so
    /// the MoE-input witness can digest the operand (the dtype/widening class) on both legs
    /// instead of inferring it from the norm output.
    pub norm_weight: Vec<f32>,
    pub indices: Vec<u32>,
    pub weights: Vec<f32>,
    pub routed: Vec<f32>,
    pub shared: Vec<f32>,
    pub moe_out: Vec<f32>,
    pub residual_sum: Vec<f32>,
}

/// The operands one `enorm`/`hnorm` call consumed, per leg: the operand-level witness one
/// level finer than the norm output digest.
///
/// `enorm_out` differing while `masked` is bitwise equal means "the same input produced a
/// different output", which leaves the norm operator or one of its operands. These fields
/// name which: the input row, the f32 weight values as consumed, the element count and the
/// source dtype the bytes were read as (the historical norm-weight `BF16`-vs-`f32` class),
/// the eps the call passed, the width the mean divided by, and the pre-sqrt sum of squares
/// (the single most diagnostic scalar, in the kernel's own 256-slot reduction order). The
/// two legs are built by the same constructor, so the comparison cannot drift.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78EnormOperands {
    /// The exact row the norm was handed (the same quantity as the `masked` digest).
    pub input_sha: String,
    /// The f32 weight values the norm consumed, digested.
    pub weight_sha: String,
    /// How many f32 values the weight had as consumed (the row width candidate).
    pub weight_elems: usize,
    /// How the weight bytes were interpreted: `bf16-widened` or `f32`.
    pub weight_source: &'static str,
    /// The eps passed to the call, as its exact f32 bit pattern.
    pub eps_bits: u32,
    /// The width the mean divided by (the element count, never the byte count).
    pub width: usize,
    /// The pre-sqrt sum of squares, in the kernel's 256-slot f32 reduction order, as its
    /// exact f32 bit pattern.
    pub sum_squares_bits: u32,
    /// `sum_squares / width`, before eps is added, as its exact f32 bit pattern.
    pub mean_bits: u32,
}

impl Mtp78EnormOperands {
    /// Digitise one norm call's operands. `x` is the exact row the norm was handed and `w`
    /// the exact f32 weight values it consumed (already widened when the slot was BF16).
    ///
    /// The scalars are stored as bit patterns so the witness comparison is bitwise and the
    /// type stays `Eq` (an f32 `NaN` would make a derived `PartialEq` non-reflexive).
    pub fn new(
        x: &[f32],
        w: &[f32],
        width: usize,
        eps: f32,
        weight_source: &'static str,
    ) -> Result<Self> {
        if x.len() != width || w.len() != width {
            return Err(Error::new(format!(
                "mtp78: the enorm operand witness needs x, w and width to agree: x={}, w={}, \
                 width={width}",
                x.len(),
                w.len()
            )));
        }
        let sum_squares = norm_sum_squares_device_order(x, width)?;
        Ok(Self {
            input_sha: digest_f32(x),
            weight_sha: digest_f32(w),
            weight_elems: w.len(),
            weight_source,
            eps_bits: eps.to_bits(),
            width,
            sum_squares_bits: sum_squares.to_bits(),
            mean_bits: (sum_squares / width as f32).to_bits(),
        })
    }

    /// The eps the call passed.
    pub fn eps(&self) -> f32 {
        f32::from_bits(self.eps_bits)
    }

    /// The pre-sqrt sum of squares the kernel's reduction order produces for the row.
    pub fn sum_squares(&self) -> f32 {
        f32::from_bits(self.sum_squares_bits)
    }

    /// `sum_squares / width`, before eps.
    pub fn mean(&self) -> f32 {
        f32::from_bits(self.mean_bits)
    }
}

// ---------------------------------------------------------------------------
// The head
// ---------------------------------------------------------------------------

/// The new data-path face: one draft step takes the accepted token and
/// the target step's **post-final-norm** hidden explicitly.
///
/// The frozen [`crate::mtp::DraftSource`] has neither input; this trait is the additive
/// seam (`DraftSource` itself is not changed) so the lease's device/host legs can be driven
/// with the two values a real draft step needs.
pub trait MtpHead {
    /// Advance one draft step and return the step's `normed` (the post-norm value that is
    /// also the next step's `previous_hidden`).
    fn advance(&mut self, accepted_token: u32, hidden: &[f32]) -> Result<&[f32]>;
}

/// The layer-78 host twin: the eight-operator chain over one [`Mtp78Tensors`] provider.
#[derive(Debug)]
pub struct Layer78Head<W: Mtp78Tensors> {
    weights: W,
    shape: Mtp78Shape,
    order: ConcatOrder,
    /// The arithmetic order the leg runs. The judged leg is
    /// [`ArithOrder::DeviceOrder`]; [`ArithOrder::F64Twin`] is the retired arm.
    arith: ArithOrder,
    /// The absolute position of the next step (drives the `Enorm` pos-0 mask).
    position: u32,
    /// The live index set shared across the iteration (`index_share`).
    live_index: Option<Vec<u32>>,
    /// Attention KV rows accumulated by this head's own cache.
    kv_cache: Vec<(Vec<f32>, Vec<f32>)>,
    /// The last step's full observable surface.
    last: Option<Mtp78Step>,
    /// The post-norm value of the last step: exactly what the **next** step's
    /// `previous_hidden_states` must be. The head records it so the recycle
    /// contract is a value, not a convention.
    recycled: Option<Vec<f32>>,
    /// The five MLA projections' per-stage operand records for the current step (one
    /// representative row each), filled by [`Self::fp8_gemm_into`] and published through
    /// [`Mtp78Step::attention_stages`]. Empty when the provider hands out no raw FP8
    /// operands (the f32 fixtures), never invented.
    projection_stages: Vec<(String, Fp8ProjectionStages)>,
}

impl<W: Mtp78Tensors> Layer78Head<W> {
    /// The production constructor: `eh_proj` input layout `[enorm(e), hnorm(h)]` over the
    /// **device-order-exact** arithmetic.
    pub fn new(weights: W, shape: Mtp78Shape) -> Result<Self> {
        Self::with_order(weights, shape, ConcatOrder::ENormThenHNorm, ArithOrder::DeviceOrder)
    }

    /// The retired f64 twin: the landed comparison arm, kept so a gate can inject it and
    /// watch the device-order requirement refuse the resulting digest pair.
    pub fn new_f64_twin(weights: W, shape: Mtp78Shape) -> Result<Self> {
        Self::with_order(weights, shape, ConcatOrder::ENormThenHNorm, ArithOrder::F64Twin)
    }

    /// The parameterised constructor. **Production allows only
    /// [`ConcatOrder::ENormThenHNorm`]**: the h-first layout is refused by name, so a
    /// caller cannot silently run the layout the frozen chain's old comment described.
    pub fn with_concat_order(
        weights: W,
        shape: Mtp78Shape,
        order: ConcatOrder,
    ) -> Result<Self> {
        Self::with_order(weights, shape, order, ArithOrder::DeviceOrder)
    }

    /// The full parameterisation: concat layout and arithmetic order.
    pub fn with_order(
        weights: W,
        shape: Mtp78Shape,
        order: ConcatOrder,
        arith: ArithOrder,
    ) -> Result<Self> {
        if order != ConcatOrder::ENormThenHNorm {
            return Err(Error::new(format!(
                "mtp78: concat order {} is the h-first layout; the upstream layout is \
                 [enorm(e), hnorm(h)]",
                order.name()
            )));
        }
        Ok(Self {
            weights,
            shape,
            order,
            arith,
            position: 0,
            live_index: None,
            kv_cache: Vec::new(),
            last: None,
            recycled: None,
            projection_stages: Vec::new(),
        })
    }

    /// The production layout the head was built with.
    pub fn concat_order(&self) -> ConcatOrder {
        self.order
    }

    /// The arithmetic order the head was built with.
    pub fn arith_order(&self) -> ArithOrder {
        self.arith
    }

    /// The RMSNorm entry this leg runs: the device-order mirror for
    /// [`ArithOrder::DeviceOrder`], the landed twin otherwise.
    fn norm_into(
        &self,
        x: &[f32],
        w: &[f32],
        width: usize,
        eps: f32,
        out: &mut [f32],
    ) -> Result<()> {
        match self.arith {
            ArithOrder::DeviceOrder => rms_norm_device_order(x, w, width, eps, out),
            ArithOrder::F64Twin => rms_norm(x, w, width, eps, out),
        }
    }

    /// The GEMV entry this leg runs: the device-order mirror for
    /// [`ArithOrder::DeviceOrder`], the landed twin otherwise.
    fn gemv_into(&self, w: &[f32], x: &[f32], out: usize, input: usize, y: &mut [f32]) -> Result<()> {
        match self.arith {
            ArithOrder::DeviceOrder => gemv_device_order_f32(w, x, out, input, y),
            ArithOrder::F64Twin => gemv(w, x, out, input, y),
        }
    }

    /// The MLP half's projection entry: the same dispatch, but the `DeviceOrder` arm is
    /// the **grouped-GEMM** scalar order rather than the lm_head warp order.
    ///
    /// The two are not interchangeable. `eh_proj` and the draft head run
    /// `cuda/glm53f_lm_head.cu` (one warp per output, `fmaf` per lane, `__shfl_down_sync`
    /// tree), which is what [`gemv_device_order_f32`] mirrors. Every projection of the MoE
    /// half -- the router logits, each expert's gate/up/down, the shared expert -- runs
    /// `cuda/glm53f_grouped_gemm.cu:56-63` (one thread per output element, sequential over
    /// `in_dim`, `__fadd_rn(acc, __fmul_rn(x, w * s))`, i.e. a **separate** f32 multiply
    /// and add, never a fused one) or `cuda/glm53f_router.cu:41-46` (the same scalar
    /// shape). Mirroring the wrong one of the two leaves a 7.6e-6-class residue on
    /// `routed`/`shared` that the final norm amplifies past the base 2e-5 band; that
    /// amplification is what the `normed` face reports; that face is now judged
    /// bitwise against a same-flag device reference and carries no band.
    fn gemm_into(&self, w: &[f32], x: &[f32], out: usize, input: usize, y: &mut [f32]) -> Result<()> {
        match self.arith {
            ArithOrder::DeviceOrder => gemv_grouped_gemm_device_order_f32(w, x, out, input, y),
            ArithOrder::F64Twin => gemv(w, x, out, input, y),
        }
    }

    /// One MLA projection: the **raw FP8** mirror when the provider hands over the arena's
    /// byte pair, the pre-dequantised f32 mirror otherwise.
    ///
    /// Both arms run the same kernel arithmetic (`cuda/glm53f_grouped_gemm.cu:49-56`, one
    /// thread per output element, `acc = __fadd_rn(acc, __fmul_rn(x, e4m3_to_f32(w) * s))`,
    /// sequential over `in_dim`, no FMA); the raw arm just takes the operands the device
    /// kernel actually reads, so no host-side dequantisation can sit between them. The
    /// `F64Twin` arm keeps the retired f64 reference dispatch of [`Self::gemm_into`].
    fn fp8_gemm_into(
        &mut self,
        name: &str,
        x: &[f32],
        out: usize,
        input: usize,
        y: &mut [f32],
    ) -> Result<()> {
        if self.arith == ArithOrder::DeviceOrder {
            if let Some(parts) = self.weights.fp8_parts(name)? {
                if parts.out_dim as usize != out || parts.in_dim as usize != input {
                    return Err(Error::new(format!(
                        "mtp78: {name} is a [{}, {}] FP8 projection but the step asked for \
                         [{out}, {input}]",
                        parts.out_dim, parts.in_dim
                    )));
                }
                fp8_matvec_device_order_f32(&parts, x, y)?;
                // The stage witness is one representative row (row 0) per projection: the
                // e4m3 decode, the block-scale application, the product, the whole
                // partial-sum sequence and the stored f32 value.
                let stages = fp8_projection_row_stages(&parts, x, 0)?;
                self.projection_stages
                    .push((projection_short_name(name), stages));
                return Ok(());
            }
        }
        let w = self.weights.get(name)?;
        self.gemm_into(&w, x, out, input, y)
    }

    /// The shape.
    pub fn shape(&self) -> Mtp78Shape {
        self.shape
    }

    /// The last step, if any.
    pub fn last(&self) -> Option<&Mtp78Step> {
        self.last.as_ref()
    }

    /// The post-norm value the next step's `previous_hidden_states` must be.
    pub fn recycled(&self) -> Option<&[f32]> {
        self.recycled.as_deref()
    }

    /// The live index set of this step's indexer.
    pub fn live_index(&self) -> Option<&[u32]> {
        self.live_index.as_deref()
    }

    /// The provider (so a caller can keep the weight source alive).
    pub fn weights(&self) -> &W {
        &self.weights
    }

    /// The `enorm` input pair of one token: the raw embedding row (before masking) and
    /// the row after the position-0 zero mask, which is the exact vector the norm is
    /// handed (the mask is inside `Enorm`, before the norm).
    ///
    /// Both are returned so the input face's components can be digested independently on
    /// each leg: a different token or a wrongly applied mask is visible in the raw or
    /// masked half before any norm arithmetic is compared.
    pub fn enorm_input_pair(&self, token: u32, position: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let h = self.shape.hidden;
        let e_raw = self.weights.embedding_row(token)?;
        if e_raw.len() != h {
            return Err(Error::new(format!(
                "mtp78: embedding row {token} has {} values, hidden is {h}",
                e_raw.len()
            )));
        }
        let masked = enorm_mask(&e_raw, position);
        Ok((e_raw, masked))
    }

    /// `enorm` over `n` rows: the shared trunk embedding for each token, the position-0
    /// zero mask **before** the RMSNorm, then the norm.
    ///
    /// Returns `n * hidden` values, row-major. This is public so the gate can exercise the
    /// mask at positions `[0, 1, 2]` on its own, which a single one-token step cannot show.
    pub fn enorm_rows(&self, tokens: &[u32], positions: &[u32]) -> Result<Vec<f32>> {
        if tokens.len() != positions.len() {
            return Err(Error::new(format!(
                "mtp78: enorm got {} token(s) but {} position(s)",
                tokens.len(),
                positions.len()
            )));
        }
        let h = self.shape.hidden;
        let w = self.weights.get(&layer78("enorm.weight"))?;
        let mut out = vec![0.0f32; tokens.len() * h];
        for (row, (&token, &pos)) in tokens.iter().zip(positions).enumerate() {
            // O2: the mask is inside `Enorm` and before the norm.
            let (_raw, e_raw) = self.enorm_input_pair(token, pos)?;
            let mut normed = vec![0.0f32; h];
            self.norm_into(&e_raw, &w, h, MTP78_EPS, &mut normed)?;
            out[row * h..(row + 1) * h].copy_from_slice(&normed);
        }
        Ok(out)
    }

    /// One draft step: the accepted token plus the target step's **post-final-norm** hidden
    /// as inputs. This is the [`MtpHead`] implementation.
    ///
    /// Returns the step's `normed` value; the full surface is available through
    /// [`Layer78Head::last`].
    fn advance_step(&mut self, accepted_token: u32, hidden: &[f32]) -> Result<&[f32]> {
        let step = self.step_once(accepted_token, hidden, self.position)?;
        self.position += 1;
        self.last = Some(step);
        Ok(&self.last.as_ref().expect("just stored").normed)
    }

    /// The step at an explicit position (used by the gates to run position 0).
    pub fn advance_at(
        &mut self,
        accepted_token: u32,
        hidden: &[f32],
        position: u32,
    ) -> Result<&[f32]> {
        let step = self.step_once(accepted_token, hidden, position)?;
        self.position = position + 1;
        self.last = Some(step);
        Ok(&self.last.as_ref().expect("just stored").normed)
    }

    fn step_once(&mut self, accepted_token: u32, hidden: &[f32], position: u32) -> Result<Mtp78Step> {
        let s = self.shape;
        if hidden.len() != s.hidden {
            return Err(Error::new(format!(
                "mtp78: the post-final-norm hidden is not available (call order or length); \
                 got {} values, hidden_size is {}",
                hidden.len(),
                s.hidden
            )));
        }
        // 1. hnorm
        let w_hnorm = self.weights.get(&layer78("hnorm.weight"))?;
        let mut h_norm = vec![0.0f32; s.hidden];
        self.norm_into(hidden, &w_hnorm, s.hidden, MTP78_EPS, &mut h_norm)?;

        // 2. enorm (pos-0 mask inside, before the norm)
        let (embedding_row, enorm_input) = self.enorm_input_pair(accepted_token, position)?;
        let w_enorm = self.weights.get(&layer78("enorm.weight"))?;
        let mut e_norm = vec![0.0f32; s.hidden];
        self.norm_into(&enorm_input, &w_enorm, s.hidden, MTP78_EPS, &mut e_norm)?;
        // The operand-level witness: the exact row, the widened weight values, the width,
        // the eps and the kernel-order sum of squares this call consumed.
        let enorm_operands = Mtp78EnormOperands::new(
            &enorm_input,
            &w_enorm,
            s.hidden,
            MTP78_EPS,
            self.weights.weight_source(&layer78("enorm.weight")),
        )?;

        // 3. eh_proj: the explicit order decides the layout.
        let w_eh = self.weights.get(&layer78("eh_proj.weight"))?;
        let concat = eh_proj_input(self.order, &e_norm, &h_norm);
        let mut layer_input = vec![0.0f32; s.hidden];
        self.gemv_into(&w_eh, &concat, s.hidden, 2 * s.hidden, &mut layer_input)?;

        // 4. attention: input_layernorm -> MLA -> + residual
        let (attention_proj, attention_out) = self.attention(&layer_input, position)?;

        // 5. indexer: the head's own DSA top-k (step 0 publishes; later steps reuse)
        let index_topk = if let Some(live) = &self.live_index {
            live.clone()
        } else {
            let idx = self.indexer(&layer_input)?;
            self.live_index = Some(idx.clone());
            idx
        };

        // 6. moe: post_attention_layernorm -> routed + shared experts -> + residual
        //
        // `moe` returns the MLP half's own output (`y`, shared expert included) and the
        // post-MLP residual stream (`attention_out + y`). The frozen chain's `moe` op
        // carries that stream **minus** the `eh_proj` residual base, exactly the device
        // leg's `mlp_out = body_output - layer_input`
        // (`mtp78_device::Mtp78EntryTable::launch_compute_layer`). The two legs must run
        // the same derivation: the residual fused into `shared_head.norm` (O1) is that
        // base, so the norm's input is the body's own post-residual output.
        let trace = self.moe(&attention_out)?;
        let moe_out = trace.moe_out.clone();
        let residual_sum = trace.residual_sum.clone();
        let mlp_out: Vec<f32> = residual_sum
            .iter()
            .zip(layer_input.iter())
            .map(|(out, inp)| out - inp)
            .collect();

        // 7. shared_head.norm with the residual (the eh_proj output) fused inside (O1)
        //    `normed = shared_head.norm(moe_out + residual)` with `moe_out` the chain's
        //    post-residual-minus-base value, so `fused` is the body's own output. Adding
        //    `layer_input` a second time here would double the residual base: the body
        //    already applied it, and the norm would then consume `body + layer_input`.
        let mut fused = mlp_out.clone();
        for (f, r) in fused.iter_mut().zip(layer_input.iter()) {
            *f += *r;
        }
        let w_norm = self.weights.get(&layer78("shared_head.norm.weight"))?;
        let mut normed = vec![0.0f32; s.hidden];
        self.norm_into(&fused, &w_norm, s.hidden, MTP78_EPS, &mut normed)?;

        // 8. the trunk lm_head on the full `normed`, then greedy argmax
        let w_lm = self.weights.get("lm_head.weight")?;
        let mut draft_logits = vec![0.0f32; s.vocab];
        self.gemv_into(&w_lm, &normed, s.vocab, s.hidden, &mut draft_logits)?;
        let draft_token = argmax(&draft_logits)?;

        self.recycled = Some(normed.clone());
        Ok(Mtp78Step {
            embedding_row,
            enorm_input,
            eh_proj_cat: concat,
            h_norm,
            e_norm,
            layer_input: layer_input.clone(),
            attention_proj,
            attention_stages: std::mem::take(&mut self.projection_stages),
            attention_out,
            index_topk,
            mlp_out,
            moe_out,
            moe_trace: trace,
            residual_sum,
            norm_input: fused,
            // The consumed `previous_hidden_states`; the post-norm recycle value is
            // `recycled` (O13).
            previous_hidden: hidden.to_vec(),
            enorm_operands,
            normed,
            draft_logits,
            draft_token,
        })
    }

    /// The MLA block of layer 78 (single query position, this head's own KV cache).
    /// The MLA body **and** the pre-residual `o_proj` row it produces.
    ///
    /// The five FP8 projections (`q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`,
    /// `kv_b_proj`, `o_proj`) run `cuda/glm53f_grouped_gemm.cu` on the device
    /// (`forward_device::EagerForwardDevice::fp8_linear_device` -> `grouped_gemm_device`),
    /// i.e. the **scalar** per-output reduction, not the lm_head warp/`fmaf` tree. They
    /// therefore go through [`Self::fp8_gemm_into`], which runs the kernel's own sequence
    /// over the raw e4m3 bytes and block scales
    /// ([`fp8_matvec_device_order_f32`]) -- exactly the operand pair the device kernel reads,
    /// not a host-side dequantised table -- and fall back to [`Self::gemm_into`] for a
    /// provider without raw FP8 parts. [`Self::gemv_into`] (the warp mirror) is only for
    /// `eh_proj` and the draft head, which really do run `glm53f_lm_head.cu`. Mirroring a
    /// `grouped_gemm` projection with the warp order leaves a 1e-6-class residue on the
    /// attention row that the post-attention norm carries into `moe_input`, so the body face
    /// would see a non-bitwise `moe_input` while every MLP-half bitwise verdict still passed
    /// (the FP8 expert quantisation absorbs it).
    ///
    /// The two `qkv_a` norms use `QKV_A_LAYERNORM_EPS`, the trunk's constant: at the lane's
    /// position 0 the single visible key makes the body `out = v` exactly and rope the
    /// identity, so with those eps values the whole attention chain is one arithmetic
    /// sequence on both legs. At a later position the host body is **not** a bitwise mirror
    /// (it applies no rope and uses a libm `exp` where the kernel's `--use_fast_math` builds
    /// `__expf`), which is a separately named boundary, not a projection-order one.
    ///
    /// The returned pair is `(o_proj_out, layer_input + o_proj_out)`: the first names the
    /// attention output before the residual add, the second is the exact row the
    /// post-attention norm consumes. The body-face / MoE-input witness compares the two
    /// separately so a divergence is assigned to the projection or to the residual add.
    fn attention(&mut self, x: &[f32], _position: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let s = self.shape;
        let h = s.hidden;
        self.projection_stages.clear();
        let w_ln = self.weights.get(&layer78("input_layernorm.weight"))?;
        let mut n = vec![0.0f32; h];
        self.norm_into(x, &w_ln, h, MTP78_EPS, &mut n)?;

        let w_qa_name = layer78("self_attn.q_a_proj.weight");
        let mut q_resid = vec![0.0f32; s.q_lora];
        self.fp8_gemm_into(&w_qa_name, &n, s.q_lora, h, &mut q_resid)?;
        let w_qan = self.weights.get(&layer78("self_attn.q_a_layernorm.weight"))?;
        let mut q_normed = vec![0.0f32; s.q_lora];
        // `q_a_layernorm` / `kv_a_layernorm` are the only two norms of layer 78 that do not
        // read `MTP78_EPS`: the device body runs the trunk's `compute_layer`, whose two
        // call sites pass `QKV_A_LAYERNORM_EPS` (the upstream module default 1e-6;
        // `forward_device.rs:7201` / `:7228`, `glm53f_norm.cu:1-10`, `forward.rs:206`).
        // Feeding 1e-5 here changes every downstream projection's input row, and the
        // resulting `attention_proj` mismatch is indistinguishable from a GEMV-order defect.
        self.norm_into(&q_resid, &w_qan, s.q_lora, QKV_A_LAYERNORM_EPS, &mut q_normed)?;
        let w_qb_name = layer78("self_attn.q_b_proj.weight");
        let mut q = vec![0.0f32; s.q_width()];
        self.fp8_gemm_into(&w_qb_name, &q_normed, s.q_width(), s.q_lora, &mut q)?;

        let w_kva_name = layer78("self_attn.kv_a_proj_with_mqa.weight");
        let mut kv_a = vec![0.0f32; s.kv_a_width()];
        self.fp8_gemm_into(&w_kva_name, &n, s.kv_a_width(), h, &mut kv_a)?;
        let (latent, k_rope) = kv_a.split_at(s.kv_lora);
        let w_kvan = self.weights.get(&layer78("self_attn.kv_a_layernorm.weight"))?;
        let mut latent_normed = vec![0.0f32; s.kv_lora];
        self.norm_into(latent, &w_kvan, s.kv_lora, QKV_A_LAYERNORM_EPS, &mut latent_normed)?;
        let w_kvb_name = layer78("self_attn.kv_b_proj.weight");
        let mut kv_b = vec![0.0f32; s.kv_b_width()];
        self.fp8_gemm_into(&w_kvb_name, &latent_normed, s.kv_b_width(), s.kv_lora, &mut kv_b)?;

        // Per-head k (nope || rope) and v.
        let mut k_full = Vec::with_capacity(s.heads * (s.qk_nope + s.qk_rope));
        let mut v_full = Vec::with_capacity(s.heads * s.v_head);
        for head in 0..s.heads {
            let base = head * (s.qk_nope + s.v_head);
            k_full.extend_from_slice(&kv_b[base..base + s.qk_nope]);
            k_full.extend_from_slice(k_rope);
            v_full.extend_from_slice(&kv_b[base + s.qk_nope..base + s.qk_nope + s.v_head]);
        }
        self.kv_cache.push((k_full.clone(), v_full.clone()));

        // Single-query attention over the cached keys (position order).
        let t = self.kv_cache.len();
        let mut out = vec![0.0f32; s.heads * s.v_head];
        let scale = 1.0f32 / ((s.qk_nope + s.qk_rope) as f32).sqrt();
        for head in 0..s.heads {
            let qb = head * (s.qk_nope + s.qk_rope);
            let mut scores = vec![0.0f32; t];
            for (i, (k, _)) in self.kv_cache.iter().enumerate() {
                let kb = head * (s.qk_nope + s.qk_rope);
                let mut acc = 0.0f32;
                for d in 0..(s.qk_nope + s.qk_rope) {
                    acc += q[qb + d] * k[kb + d];
                }
                scores[i] = acc * scale;
            }
            softmax(&mut scores);
            let ob = head * s.v_head;
            for (i, (_, v)) in self.kv_cache.iter().enumerate() {
                let vb = head * s.v_head;
                for d in 0..s.v_head {
                    out[ob + d] += scores[i] * v[vb + d];
                }
            }
        }
        let w_o_name = layer78("self_attn.o_proj.weight");
        let mut attn = vec![0.0f32; h];
        self.fp8_gemm_into(&w_o_name, &out, h, s.heads * s.v_head, &mut attn)?;
        // The pre-residual attention row: the `o_proj` projection alone. The device's
        // `fp8_linear_device` produces the same value in its own `oa` buffer before the
        // in-place residual add, so the witness can compare the two projection rows (and
        // then the residual add) separately.
        let attention_proj = attn.clone();
        // Residual stream: layer input + attention output.
        for (a, r) in attn.iter_mut().zip(x.iter()) {
            *a += *r;
        }
        Ok((attention_proj, attn))
    }

    /// Layer 78's own DSA indexer: the head computes its top-k from its own weights.
    fn indexer(&self, x: &[f32]) -> Result<Vec<u32>> {
        let s = self.shape;
        // The indexer keys are projected from the layer input; the query reuses the q_lora
        // residual the attention path produced. A single query position has exactly one
        // visible key, so `min(index_topk, key_len)` is `1` and the set is well defined.
        let w_wk = self.weights.get(&layer78("self_attn.indexer.wk.weight"))?;
        let w_kn = self.weights.get(&layer78("self_attn.indexer.k_norm.weight"))?;
        let b_kn = self.weights.get(&layer78("self_attn.indexer.k_norm.bias"))?;
        let mut k = vec![0.0f32; s.index_dim];
        self.gemv_into(&w_wk, x, s.index_dim, s.hidden, &mut k)?;
        for (kv, (w, b)) in k.iter_mut().zip(w_kn.iter().zip(b_kn.iter())) {
            *kv = *kv * w + b;
        }
        // A single query position has one visible key, so the fixed-width set is
        // `min(index_topk, 1)` entries starting at 0.
        let mut idx: Vec<u32> = (0..s.index_topk.min(1)).map(|i| i as u32).collect();
        if idx.is_empty() {
            idx.push(0);
        }
        Ok(idx)
    }

    /// Layer 78's MoE: post-attention norm, routed top-k over the 256 experts plus the
    /// shared expert, and the MLP residual.
    ///
    /// Returns [`Mtp78MoeTrace`]: the MLP half's own output (routed + shared expert,
    /// before the residual add), the post-MLP residual stream (`x + moe_out`), and the
    /// five internal pieces the body-face witness bisects. The `moe_out` component is
    /// **pre-residual** on both legs (the device leg reads `EagerForwardDevice::mlp_device`
    /// before its own residual add), so the witness never compares a pre-residual value
    /// against a post-residual one.
    fn moe(&self, x: &[f32]) -> Result<Mtp78MoeTrace> {
        let s = self.shape;
        let h = s.hidden;
        let w_ln = self
            .weights
            .get(&layer78("post_attention_layernorm.weight"))?;
        let mut n = vec![0.0f32; h];
        self.norm_into(x, &w_ln, h, MTP78_EPS, &mut n)?;

        let w_gate = self.weights.get(&layer78("mlp.gate.weight"))?;
        let b_gate = self
            .weights
            .get(&layer78("mlp.gate.e_score_correction_bias"))?;
        let mut logits = vec![0.0f32; s.n_experts];
        // `cuda/glm53f_router.cu:41-46`: one thread per expert walks the hidden width
        // sequentially with `acc = __fadd_rn(acc, __fmul_rn(hidden[c], gate_w[c]))` -- the
        // scalar f32 order, **not** the lm_head warp/`fmaf` tree `gemv_into` mirrors. The
        // device entry the body actually launches is `moe::router_device`, so the router
        // logits come from the same accumulator shape as the experts' GEMMs below.
        self.gemm_into(&w_gate, &n, s.n_experts, h, &mut logits)?;
        // The kernel's `scores`/`choice` split (`cuda/glm53f_router.cu`): the weights come
        // from the **unbiased** `sigmoid(gate . x)`, and the `e_score_correction_bias` is
        // added to that score for the top-k selection only. Adding the bias to the logit
        // instead -- the defect this mirror used to carry -- selects a different expert set
        // (sigmoid squashes the range, so `logit + bias` and `sigmoid(logit) + bias` do not
        // order the experts the same way) and scales the selected weights by up to
        // `exp(bias)`. The device leg runs `moe::router_device`, so this leg must too.
        let scores: Vec<f32> = logits.iter().map(|&z| sigmoid(z)).collect();
        let choice: Vec<f32> = scores
            .iter()
            .zip(b_gate.iter())
            .map(|(&score, &bias)| score + bias)
            .collect();
        let selected = top_k_indices(&choice, s.top_k);
        let mut weights: Vec<f32> = selected.iter().map(|&e| scores[e]).collect();
        // `cuda/glm53f_router.cu:68-83`: one f32 accumulator over the selected slots in
        // selection order, a `+ 1e-20f` floor on the denominator, then
        // `__fmul_rn(w / denom, routed_scaling)` -- divide **then** multiply, each its own
        // rounding. `scale-at-end` (a single product of the unnormalised score) and
        // `sum-then-scale` are different associations and change the bits.
        if s.norm_topk_prob {
            let mut sum = 0.0f32;
            for w in weights.iter() {
                sum += *w;
            }
            let denom = sum + 1e-20f32;
            for w in weights.iter_mut() {
                *w = (*w / denom) * s.routed_scaling;
            }
        } else {
            for w in weights.iter_mut() {
                *w *= s.routed_scaling;
            }
        }

        // The routed half, in the kernel's own order: per expert (slot order == the
        // router's selection order), `down(act(gate(x)) * up(x))` from the scalar-order
        // GEMMs, then `acc[i] = __dadd_rn(acc[i], __dmul_rn(w, d[i]))` in an **f64**
        // accumulator (`cuda/glm53f_elementwise.cu:31-40`, the entry
        // `elementwise::accumulate_scaled_device`), narrowed to f32 **once** after the
        // last expert (`glm53f_elementwise.cu:42-49`). The pre-fix mirror accumulated in
        // f32 with the product rounded before the add, which is a different sum by a few
        // ULPs of the largest partial -- the 7.6e-6 `shared`/`routed` residue.
        let mut acc = vec![0.0f64; h];
        for (&expert, &weight) in selected.iter().zip(weights.iter()) {
            let e = expert as u32;
            let gate = self.weights.get(&layer78(&format!("mlp.experts.{e}.gate_proj.weight")))?;
            let up = self.weights.get(&layer78(&format!("mlp.experts.{e}.up_proj.weight")))?;
            let down = self.weights.get(&layer78(&format!("mlp.experts.{e}.down_proj.weight")))?;
            let mut g = vec![0.0f32; s.moe_inter];
            self.gemm_into(&gate, &n, s.moe_inter, h, &mut g)?;
            let mut u = vec![0.0f32; s.moe_inter];
            self.gemm_into(&up, &n, s.moe_inter, h, &mut u)?;
            let mut act = vec![0.0f32; s.moe_inter];
            swiglu_mul_device_order_f32(&g, &u, &mut act)?;
            let mut d = vec![0.0f32; h];
            self.gemm_into(&down, &act, h, s.moe_inter, &mut d)?;
            accumulate_scaled_f64_device_order(&mut acc, &d, weight)?;
        }
        let mut routed = vec![0.0f32; h];
        narrow_f64_f32_device_order(&acc, &mut routed)?;

        // The shared expert: the block's MLP includes `shared_experts.*`, exactly
        // once. `shared` is kept as its own vector so the witness can tell "omitted" and
        // "added twice" apart from a routed-expert difference. It is a separate
        // `swiglu_prefix_device` call on the device, i.e. its own f32 projection chain,
        // never folded into the routed accumulator.
        let sg = self.weights.get(&layer78("mlp.shared_experts.gate_proj.weight"))?;
        let su = self.weights.get(&layer78("mlp.shared_experts.up_proj.weight"))?;
        let sd = self.weights.get(&layer78("mlp.shared_experts.down_proj.weight"))?;
        let mut sgv = vec![0.0f32; s.moe_inter];
        self.gemm_into(&sg, &n, s.moe_inter, h, &mut sgv)?;
        let mut suv = vec![0.0f32; s.moe_inter];
        self.gemm_into(&su, &n, s.moe_inter, h, &mut suv)?;
        let mut sact = vec![0.0f32; s.moe_inter];
        swiglu_mul_device_order_f32(&sgv, &suv, &mut sact)?;
        let mut shared = vec![0.0f32; h];
        self.gemm_into(&sd, &sact, h, s.moe_inter, &mut shared)?;

        // `cuda/glm53f_elementwise.cu:20-28`: the shared expert is folded into the routed
        // buffer in place, one f32 add per element -- `routed + shared`, in that order.
        let mut moe_out = routed.clone();
        for (a, v) in moe_out.iter_mut().zip(shared.iter()) {
            *a += v;
        }

        // MLP residual: the post-attention value.
        let mut residual_sum = moe_out.clone();
        for (a, r) in residual_sum.iter_mut().zip(x.iter()) {
            *a += *r;
        }
        Ok(Mtp78MoeTrace {
            input: n,
            norm_weight: w_ln,
            indices: selected.iter().map(|&e| e as u32).collect(),
            weights,
            routed,
            shared,
            moe_out,
            residual_sum,
        })
    }
}

impl<W: Mtp78Tensors> MtpHead for Layer78Head<W> {
    fn advance(&mut self, accepted_token: u32, hidden: &[f32]) -> Result<&[f32]> {
        self.advance_step(accepted_token, hidden)
    }
}

// ---------------------------------------------------------------------------
// Small numeric kernels (host-side twins of the device entries)
// ---------------------------------------------------------------------------

/// `y = W x` with `W` row-major `[out, in]`, accumulated in f64 like
/// `forward::lm_head_logits`.
pub fn gemv(w: &[f32], x: &[f32], out: usize, input: usize, y: &mut [f32]) -> Result<()> {
    if w.len() != out * input {
        return Err(Error::new(format!(
            "mtp78: gemv weight is {} values, expected {out}x{input}",
            w.len()
        )));
    }
    if x.len() != input || y.len() != out {
        return Err(Error::new(format!(
            "mtp78: gemv shape mismatch: x={}, y={out}, in={input}",
            x.len()
        )));
    }
    for o in 0..out {
        let row = &w[o * input..(o + 1) * input];
        let mut acc = 0.0f64;
        for (a, b) in row.iter().zip(x.iter()) {
            acc += *a as f64 * *b as f64;
        }
        y[o] = acc as f32;
    }
    Ok(())
}

/// The RMSNorm twin of `glm53f_kernels::norm::rms_norm_device`: `mean` in f32, the reciprocal
/// square root in f32, scale in f32 (the host decode path uses the same shape).
pub fn rms_norm(x: &[f32], w: &[f32], hidden: usize, eps: f32, out: &mut [f32]) -> Result<()> {
    if x.len() != hidden || w.len() != hidden || out.len() != hidden {
        return Err(Error::new(format!(
            "mtp78: rms_norm shape mismatch: x={}, w={}, out={}, hidden={hidden}",
            x.len(),
            w.len(),
            out.len()
        )));
    }
    let mut acc = 0.0f32;
    for v in x.iter() {
        acc += *v * *v;
    }
    let mean = acc / hidden as f32;
    let inv = 1.0f32 / (mean + eps).sqrt();
    for i in 0..hidden {
        out[i] = x[i] * inv * w[i];
    }
    Ok(())
}

/// The **device-order-exact** GEMV mirror of `glm53f_lm_head.cu` over f32 weights.
///
/// The kernel runs one warp per output column, each lane striding the row by 32 and
/// accumulating with `fmaf`, then reduces with `sum += __shfl_down_sync(sum, off)` for
/// `off = 16, 8, 4, 2, 1`; only lane 0 is written. `f32::mul_add` is the same single-
/// rounding fused multiply-add, so the lane partials and the tree match the kernel.
///
/// The weight is passed already widened to f32. That is exact when the value came from
/// the arena's bf16 bytes (`bf16_to_f32` is lossless), which is the device leg's weight
/// source; for the FP8 tensors of the `compute_layer` half the device order is not
/// mirrorable and those ops are judged MATH-EQ, per component under
/// [`MTP78_MATH_EQ_TOL`]; the `normed` face carries no band (it is judged bitwise).
pub fn gemv_device_order_f32(
    w: &[f32],
    x: &[f32],
    out: usize,
    input: usize,
    y: &mut [f32],
) -> Result<()> {
    if w.len() != out * input {
        return Err(Error::new(format!(
            "mtp78: device-order gemv weight is {} values, expected {out}x{input}",
            w.len()
        )));
    }
    if x.len() != input || y.len() != out {
        return Err(Error::new(format!(
            "mtp78: device-order gemv shape mismatch: x={}, y={out}, in={input}",
            x.len()
        )));
    }
    for col in 0..out {
        let row = &w[col * input..(col + 1) * input];
        let mut lanes = [0.0f32; 32];
        for (lane, slot) in lanes.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let mut i = lane;
            while i < input {
                sum = row[i].mul_add(x[i], sum);
                i += 32;
            }
            *slot = sum;
        }
        let mut off = 16usize;
        while off > 0 {
            for lane in 0..32 {
                let from = lane + off;
                if from < 32 {
                    lanes[lane] += lanes[from];
                }
            }
            off >>= 1;
        }
        y[col] = lanes[0];
    }
    Ok(())
}

/// The **device-order-exact** GEMV mirror of `cuda/glm53f_grouped_gemm.cu` (kind 0, the
/// plain projection every MoE-half projection runs).
///
/// The kernel gives one thread to each `(row, output)` element and walks the reduction
/// sequentially:
///
/// ```text
/// float acc = 0.0f;
/// for (c = 0; c < in_dim; ++c)
///     acc = __fadd_rn(acc, __fmul_rn(input[c], e4m3_to_f32(weight[o * in_dim + c]) * s));
/// out[o] = acc;
/// ```
///
/// (`glm53f_grouped_gemm.cu:56-63`; the router's logit loop at `glm53f_router.cu:41-46` has
/// the same shape over an already-f32 gate weight.) The weight is handed to this mirror
/// already dequantised to f32: the host provider's `dequant_block_f32_host` computes the
/// same `e4m3 * scale` single f32 multiply the kernel performs inline, so the operand is
/// bitwise identical before the reduction starts.
///
/// Rust's `*` and `+` on `f32` are one IEEE-754 round-to-nearest op each and rustc does
/// not contract them into an FMA (no `contract` fast-math flag is emitted), so
/// `acc = acc + x[c] * w[c]` is exactly the kernel's `__fadd_rn(acc, __fmul_rn(...))`.
/// What this mirror deliberately does **not** reproduce is the kernel's activation and
/// router transcendental steps (`expf`, `/`), which `--use_fast_math`
/// (`glm53f-kernels/build.rs:111`) lowers to `__expf`/`div.approx`; see
/// [`swiglu_mul_device_order_f32`].
pub fn gemv_grouped_gemm_device_order_f32(
    w: &[f32],
    x: &[f32],
    out: usize,
    input: usize,
    y: &mut [f32],
) -> Result<()> {
    if w.len() != out * input {
        return Err(Error::new(format!(
            "mtp78: grouped-gemm device-order gemv weight is {} values, expected {out}x{input}",
            w.len()
        )));
    }
    if x.len() != input || y.len() != out {
        return Err(Error::new(format!(
            "mtp78: grouped-gemm device-order gemv shape mismatch: x={}, y={out}, in={input}",
            x.len()
        )));
    }
    for o in 0..out {
        let row = &w[o * input..(o + 1) * input];
        let mut acc = 0.0f32;
        for c in 0..input {
            // One f32 multiply and one f32 add, each rounded: `+=` on f32 is the same single
            // IEEE-754 add, and rustc never contracts the pair into an FMA.
            acc += x[c] * row[c];
        }
        y[o] = acc;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The FP8 projection mirror: the kernel's own operand sequence
// ---------------------------------------------------------------------------

/// One FP8 projection's operands **as the resident arena holds them**: the e4m3 weight
/// bytes and the F32 block scales, before any dequantisation.
///
/// This is the pair `forward_device::EagerForwardDevice::fp8_linear_device` hands to
/// `grouped_gemm::grouped_gemm_device`, so a mirror built on it runs on the same bits the
/// device kernel reads. The `f32` path ([`gemv_grouped_gemm_device_order_f32`] over
/// `dequant_block_f32_host`'s output) is only equivalent because that host dequantiser
/// also computes `e4m3_to_f32(byte) * scale` with one f32 multiply; carrying the raw pair
/// makes the equivalence structural instead of a comment.
#[derive(Clone, PartialEq, Debug)]
pub struct Fp8WeightParts {
    /// e4m3 bytes, row-major `[out_dim, in_dim]`.
    pub raw: Vec<u8>,
    /// `[ceil(out_dim/128), ceil(in_dim/128)]` F32 block scales (the FP8 block-128 layout).
    pub scales: Vec<f32>,
    pub out_dim: u32,
    pub in_dim: u32,
    /// The scale grid the checkpoint declares; checked against `ceil(dim/128)`.
    pub scale_dims: (u32, u32),
}

impl Fp8WeightParts {
    /// The plan's shape contract, checked before a byte is read.
    fn validate(&self) -> Result<()> {
        if self.out_dim == 0 || self.in_dim == 0 {
            return Err(Error::new("mtp78: an FP8 projection needs a non-empty [out, in]"));
        }
        let want = dequant::weight_scale_shape(self.out_dim, self.in_dim);
        if self.scale_dims != want {
            return Err(Error::new(format!(
                "mtp78: FP8 projection scale grid {:?} is not the block grid {:?} of \
                 [{}, {}]",
                self.scale_dims, want, self.out_dim, self.in_dim
            )));
        }
        let out = self.out_dim as usize;
        let input = self.in_dim as usize;
        if self.raw.len() < out * input {
            return Err(Error::new(format!(
                "mtp78: FP8 projection weight holds {} byte(s), the [{out}, {input}] grid \
                 needs {}",
                self.raw.len(),
                out * input
            )));
        }
        if self.scales.len() < want.0 as usize * want.1 as usize {
            return Err(Error::new(format!(
                "mtp78: FP8 projection carries {} scale(s), the block grid needs {}",
                self.scales.len(),
                want.0 as usize * want.1 as usize
            )));
        }
        Ok(())
    }

    /// The block scale covering `(o, c)` -- the kernel's `scale[(o >> 7) * scale_cols +
    /// (c >> 7)]` (`glm53f_grouped_gemm.cu:52`).
    #[inline]
    fn scale_at(&self, o: usize, c: usize) -> f32 {
        let cols = self.scale_dims.1 as usize;
        self.scales[(o >> 7) * cols + (c >> 7)]
    }
}

/// The per-stage digests of **one representative row** of one FP8 projection, in the
/// canonical order of the device kernel's operators.
///
/// The kernel (`cuda/glm53f_grouped_gemm.cu:49-56`) computes, per output element `o`:
///
/// ```text
/// float acc = 0.0f;
/// for (c = 0; c < in_dim; ++c) {
///     const float s = scale[(o >> 7) * scale_cols + (c >> 7)];
///     acc = __fadd_rn(acc, __fmul_rn(input[r * in_dim + c],
///                                    glm53f_e4m3_to_f32(weight[o * in_dim + c]) * s));
/// }
/// out[i] = acc;
/// ```
///
/// so the five stages (and the only five ways a host mirror can differ) are:
///
/// * `dequant_sha` -- the e4m3 decode alone (`glm53f_e4m3_to_f32`, an exact bit-field
///   decode; no rounding happens here at all);
/// * `scaled_weight_sha` -- the block scale applied to it, `w * s`: **one** f32 multiply,
///   at **use time**, not hoisted and not pre-multiplied at staging;
/// * `product_sha` -- `x * (w * s)`: one f32 multiply, the scale inside the product (the
///   association `(x * s) * w` rounds differently);
/// * `acc_sha` -- the whole partial-sum sequence `acc_0..acc_in_dim`; it is the reduction
///   order (sequential `c = 0..in_dim`, one `__fadd_rn` per term, no FMA, no tree), so a
///   reordered or fused reduction changes this digest even when `product_sha` does not;
/// * `out_sha` -- the stored f32 value (`out[i] = acc`, no bf16 narrowing, no reciprocal
///   rescale).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Fp8ProjectionStages {
    pub dequant_sha: String,
    pub scaled_weight_sha: String,
    pub product_sha: String,
    pub acc_sha: String,
    pub out_sha: String,
}

/// The class of the **first** stage at which two stage records differ, in the kernel's
/// operator order, or `"none"` when every stage agrees bit for bit.
///
/// A mismatch therefore names the operator class instead of only "the projection row
/// differs": `"conversion"` (the e4m3 decode), `"scale"` (the block-scale application or a
/// weight pre-scaled at staging), `"product"` (the product's rounding / association),
/// `"accumulation"` (the reduction's order or an FMA contraction) and `"narrowing"` (the
/// output's store/narrowing).
pub fn projection_stage_class(
    reference: &Fp8ProjectionStages,
    candidate: &Fp8ProjectionStages,
) -> &'static str {
    if reference.dequant_sha != candidate.dequant_sha {
        "conversion"
    } else if reference.scaled_weight_sha != candidate.scaled_weight_sha {
        "scale"
    } else if reference.product_sha != candidate.product_sha {
        "product"
    } else if reference.acc_sha != candidate.acc_sha {
        "accumulation"
    } else if reference.out_sha != candidate.out_sha {
        "narrowing"
    } else {
        "none"
    }
}

/// The **kernel-transcribed** per-stage record of row `o_rep` of one FP8 projection.
///
/// Every value is produced by the kernel's own operation sequence (see
/// [`Fp8ProjectionStages`]), so this function is the reference a production mirror is
/// compared against; it is one IEEE op per operator and never an FMA (`rustc` emits no
/// `contract` flag, and `*`/`+` on `f32` are single round-to-nearest ops).
pub fn fp8_projection_row_stages(
    parts: &Fp8WeightParts,
    x: &[f32],
    o_rep: usize,
) -> Result<Fp8ProjectionStages> {
    parts.validate()?;
    let out = parts.out_dim as usize;
    let input = parts.in_dim as usize;
    if o_rep >= out {
        return Err(Error::new(format!(
            "mtp78: the FP8 stage witness row {o_rep} is outside the {out}-row projection"
        )));
    }
    if x.len() != input {
        return Err(Error::new(format!(
            "mtp78: the FP8 stage witness activation has {} value(s), the row needs {input}",
            x.len()
        )));
    }
    let mut dequant = Vec::with_capacity(input);
    let mut scaled = Vec::with_capacity(input);
    let mut product = Vec::with_capacity(input);
    let mut accs = Vec::with_capacity(input);
    let mut acc = 0.0f32;
    for (c, &xv) in x.iter().enumerate() {
        let w = dequant::e4m3_to_f32(parts.raw[o_rep * input + c]);
        let s = parts.scale_at(o_rep, c);
        let ws = w * s;
        let p = xv * ws;
        dequant.push(w);
        scaled.push(ws);
        product.push(p);
        acc += p;
        accs.push(acc);
    }
    Ok(Fp8ProjectionStages {
        dequant_sha: digest_f32(&dequant),
        scaled_weight_sha: digest_f32(&scaled),
        product_sha: digest_f32(&product),
        acc_sha: digest_f32(&accs),
        out_sha: digest_f32(&[acc]),
    })
}

/// The **bit-exact FP8 projection mirror**: the kernel's `Plain` grouped-GEMM arithmetic
/// (`cuda/glm53f_grouped_gemm.cu:49-56`) run over the raw e4m3 weight and the F32 block
/// scales, one IEEE operation per operator.
///
/// This replaces the "pre-dequantise, then a plain GEMV" shape for the five MLA
/// projections. The value is the same (the host dequantiser computes the same single
/// `w * s` multiply), but the *operand* is now the arena's byte pair, so the mirror cannot
/// silently inherit a differently rounded weight table. `out[o] = acc` writes f32 exactly
/// like the kernel: the projection row is **not** narrowed to bf16, and the scale is never
/// hoisted out of the product.
pub fn fp8_matvec_device_order_f32(
    parts: &Fp8WeightParts,
    x: &[f32],
    y: &mut [f32],
) -> Result<()> {
    parts.validate()?;
    let out = parts.out_dim as usize;
    let input = parts.in_dim as usize;
    if x.len() != input {
        return Err(Error::new(format!(
            "mtp78: the FP8 projection activation has {} value(s), the row needs {input}",
            x.len()
        )));
    }
    if y.len() != out {
        return Err(Error::new(format!(
            "mtp78: the FP8 projection output has {} slot(s), the projection needs {out}",
            y.len()
        )));
    }
    for (o, slot) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (c, &xv) in x.iter().enumerate() {
            // `w * s` then `x * (...)`: the kernel's `__fmul_rn(x, e4m3_to_f32(w) * s)`.
            // Two separate multiplies and one separate add per term -- never an FMA.
            acc += xv * (dequant::e4m3_to_f32(parts.raw[o * input + c]) * parts.scale_at(o, c));
        }
        *slot = acc;
    }
    Ok(())
}

/// The **device-order** `silu(gate) * up` mirror of `cuda/glm53f_swiglu.cu:9-12`:
///
/// ```text
/// const float g = gate[i];
/// out[i] = __fmul_rn(g / (1.0f + expf(-g)), up[i]);
/// ```
///
/// Two things are mirrored: the **division** (`g / (1 + exp(-g))`, not
/// `g * (1 / (1 + exp(-g)))` -- a reciprocal-multiply is a different association and a
/// different 1-ULP value) and the single multiply by `up`.
///
/// Two things cannot be mirrored: `expf` and `/`. `glm53f-kernels/build.rs:111` compiles
/// every kernel with `--use_fast_math`, which remaps `expf` to `__expf` (`ex2.approx.f32`,
/// a hardware table approximation) and `/` to `div.approx.f32`; neither has a
/// bit-reproducible host equivalent. That is the reproducibility boundary of the MLP
/// half, and it is why the body-face witness carries `shared_bitwise` / `moe_out_bitwise`
/// / `norm_input_bitwise` per lease: the accumulation order below is exact by
/// construction, the activation is exact only up to those two approximate instructions.
/// Pinning them (`__expf` -> an exactly-rounded double `exp`, `/` -> `__fdiv_rn`) is a
/// **device** change that moves the device's numbers and therefore the anchors, so it is
/// a reviewed spec decision, not a host-mirror one.
pub fn swiglu_mul_device_order_f32(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
    if gate.len() != up.len() || gate.len() != out.len() {
        return Err(Error::new(format!(
            "mtp78: swiglu device-order shape mismatch: gate={}, up={}, out={}",
            gate.len(),
            up.len(),
            out.len()
        )));
    }
    for i in 0..gate.len() {
        let g = gate[i];
        out[i] = (g / (1.0f32 + (-g).exp())) * up[i];
    }
    Ok(())
}

/// The **device-order-exact** scaled accumulation of one expert into the routed sum, the
/// mirror of `cuda/glm53f_elementwise.cu:31-40`:
///
/// ```text
/// acc[i] = __dadd_rn(acc[i], __dmul_rn(weight, (double)src[i]));
/// ```
///
/// The kernel accumulates in **f64** and narrows **once** after the last expert
/// ([`narrow_f64_f32_device_order`], `glm53f_elementwise.cu:42-49`). The f32 accumulator
/// this mirror replaced rounded the product *and* every partial sum, which is a different
/// sum by a few ULPs of the largest partial -- the observed `routed`/`shared` residue.
/// `weight` is the f32 router weight widened to f64, exactly the `(double)weight` the
/// kernel's `double weight` parameter carries.
pub fn accumulate_scaled_f64_device_order(acc: &mut [f64], src: &[f32], weight: f32) -> Result<()> {
    if acc.len() != src.len() {
        return Err(Error::new(format!(
            "mtp78: scaled-accumulate shape mismatch: acc={}, src={}",
            acc.len(),
            src.len()
        )));
    }
    let w = weight as f64;
    for i in 0..acc.len() {
        // `+=` on f64 is one IEEE-754 round-to-nearest add; `w * (src as f64)` is one
        // rounded multiply, so the pair is the kernel's `__dadd_rn(acc, __dmul_rn(w, src))`
        // (never a fused multiply-add).
        acc[i] += w * (src[i] as f64);
    }
    Ok(())
}

/// The **device-order-exact** f64 -> f32 narrow, the mirror of
/// `cuda/glm53f_elementwise.cu:42-49`: the C cast is round-to-nearest-even, the same rule as
/// the Rust `as` cast. It runs exactly once, after the last expert.
pub fn narrow_f64_f32_device_order(acc: &[f64], out: &mut [f32]) -> Result<()> {
    if acc.len() != out.len() {
        return Err(Error::new(format!(
            "mtp78: f64 narrow shape mismatch: acc={}, out={}",
            acc.len(),
            out.len()
        )));
    }
    for i in 0..acc.len() {
        out[i] = acc[i] as f32;
    }
    Ok(())
}

/// The **device-order-exact** RMSNorm mirror of `glm53f_norm.cu`.
///
/// The kernel runs 256 threads; each strides the row by 256 with
/// `__fadd_rn(local, __fmul_rn(v, v))`, then reduces with a 256-slot halving tree, then
/// `mean = __fdiv_rn(sum, width)`, `denom = __fsqrt_rn(mean + eps)` and
/// `out[i] = __fmul_rn(__fdiv_rn(x[i], denom), w[i])`. Rust's `+`, `*`, `/` and `sqrt`
/// on f32 are each one IEEE-754 round-to-nearest op, so the mirror reproduces that order
/// bit for bit. (The kernel build's `-ftz=true` flushes f32 subnormals; the equality
/// therefore holds over the non-subnormal range, the kernel's own recorded caveat.)
pub const MTP78_NORM_THREADS: usize = 256;

/// The kernel's pre-sqrt sum of squares: 256 lanes stride the row by 256 with
/// `__fadd_rn(local, __fmul_rn(v, v))`, then the 256-slot halving tree sums them.
///
/// Factored out of [`rms_norm_device_order`] so the operand witness reports the reduction
/// the norm itself runs rather than a second copy that could drift from it.
pub fn norm_sum_squares_device_order(x: &[f32], width: usize) -> Result<f32> {
    if width == 0 || x.len() != width {
        return Err(Error::new(format!(
            "mtp78: the device-order rms_norm sum of squares needs x.len() == width: x={}, \
             width={width}",
            x.len()
        )));
    }
    let mut reduction = [0.0f32; MTP78_NORM_THREADS];
    for (lane, slot) in reduction.iter_mut().enumerate() {
        let mut local = 0.0f32;
        let mut i = lane;
        while i < width {
            local += x[i] * x[i];
            i += MTP78_NORM_THREADS;
        }
        *slot = local;
    }
    let mut off = MTP78_NORM_THREADS / 2;
    while off > 0 {
        for t in 0..off {
            reduction[t] += reduction[t + off];
        }
        off >>= 1;
    }
    Ok(reduction[0])
}

pub fn rms_norm_device_order(
    x: &[f32],
    w: &[f32],
    hidden: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<()> {
    if x.len() != hidden || w.len() != hidden || out.len() != hidden {
        return Err(Error::new(format!(
            "mtp78: device-order rms_norm shape mismatch: x={}, w={}, out={}, hidden={hidden}",
            x.len(),
            w.len(),
            out.len()
        )));
    }
    let reduction = norm_sum_squares_device_order(x, hidden)?;
    let mean = reduction / hidden as f32;
    let denom = (mean + eps).sqrt();
    for i in 0..hidden {
        out[i] = (x[i] / denom) * w[i];
    }
    Ok(())
}

/// Greedy argmax, refusing an empty vector (like `sampling::argmax`).
pub fn argmax(values: &[f32]) -> Result<u32> {
    if values.is_empty() {
        return Err(Error::new("mtp78: argmax of an empty logits vector"));
    }
    let mut best = 0usize;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

/// In-place softmax over a score vector.
pub fn softmax(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in values.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in values.iter_mut() {
            *v /= sum;
        }
    }
}

/// The `top_k` expert indices by descending logit, ties broken by index.
pub fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(k.min(logits.len()));
    order
}

/// The logistic sigmoid the router uses for expert scores.
pub fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

/// The SiLU activation `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

// ---------------------------------------------------------------------------
// The device leg's hidden outlet
// ---------------------------------------------------------------------------

/// The device leg's post-final-norm hidden staging.
///
/// The device step must write the hidden into a device buffer and read it back through
/// [`read_draft_hidden_device`]; reading a host buffer is not a device leg. The writer is
/// explicit so "the device step produced a hidden" is a recorded fact, and a read before a
/// write is the staged-hidden refusal, never an empty vector.
#[derive(Clone, Debug, Default)]
pub struct DeviceDraftHidden {
    hidden: Option<(u32, Vec<f32>)>,
    hidden_size: usize,
}

impl DeviceDraftHidden {
    /// An empty staging for `hidden_size`-wide rows.
    pub fn new(hidden_size: usize) -> Self {
        Self {
            hidden: None,
            hidden_size,
        }
    }

    /// Record the hidden the device step produced for `req`.
    pub fn write(&mut self, req: u32, hidden: &[f32]) -> Result<()> {
        if hidden.len() != self.hidden_size {
            return Err(Error::new(format!(
                "mtp78-device: the post-final-norm hidden was written with {} values, \
                 hidden_size is {}",
                hidden.len(),
                self.hidden_size
            )));
        }
        self.hidden = Some((req, hidden.to_vec()));
        Ok(())
    }

    /// Read the hidden back (the device read entry's host twin).
    pub fn read(&self, req: u32) -> Result<Vec<f32>> {
        match &self.hidden {
            Some((owner, hidden)) if *owner == req && hidden.len() == self.hidden_size => {
                Ok(hidden.clone())
            }
            _ => Err(Error::new(
                "mtp78-device: the post-final-norm hidden was not produced by this step",
            )),
        }
    }
}

/// The device leg's hidden read entry: the same signature shape as `read_mla` /
/// `read_indexer_k` (a raw read-back guarded by a bare refusal).
///
/// A device step that did not stage its hidden cannot fabricate one: the read is the
/// staged-hidden named refusal.
pub fn read_draft_hidden_device(
    staging: &DeviceDraftHidden,
    req: u32,
) -> Result<Vec<f32>> {
    staging.read(req)
}
