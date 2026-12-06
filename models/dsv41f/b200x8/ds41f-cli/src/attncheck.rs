//! `layer0 --attn-check`: the prefill attention entry's own arithmetic, recomputed in
//! float64 from one side's taps and compared with that side's own context tap.
//!
//! Two-way comparison cannot say which side is wrong, so this tool recomputes each side
//! from **that side's own** `t08_q_b` and `t06_kv_swa_normed_roped`, and prints the ratio
//! against **that side's own** `t09_context`. A side that does not reproduce its own tap is
//! the side whose attention arithmetic is not the one written down here.
//!
//! Two conventions are implemented, both read from source rather than from a textbook:
//!
//! * `impl` — the vendor entry
//!   `vendor/FlashMLA/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp` and the kernel it
//!   launches, `cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/
//!   core_attn/kernel.cuh` (line numbers below are that file unless prefixed):
//!   - the score is a dot product of the full `d_qk = 512` q and k rows, and the scale is
//!     applied to the **output of the MMA**, together with a per-head RMS normalisation of
//!     the q row: `score_multiplier = sm_scale_div_log2 * rsqrtf(q_sqr_sum / D_QK + eps)`
//!     (`:909-917`), where `sm_scale_div_log2 = sm_scale * log2(e)` (entry `:143`). The sum
//!     of squares is taken from the **pre-rope** bf16 q (`:600-620`; the rope tile adds its
//!     own sum before rotating).
//!   - RoPE on q covers the **last 64 dims** (`D_QK - D_ROPE = 448..511`, `:604-613`), is
//!     interleaved (pairs `(2i, 2i+1)`), and reads cos from the first half of the cache row
//!     and sin from the second (`:561-562`), so `apply_rope` (`:27-33`) rotates forward.
//!     The rotated q is rounded back to bf16 (`:609`) before the MMA.
//!   - the sink is a **denominator-only** term at the output scale,
//!     `output_scale = 1/(li + exp2(sink * log2e - mi))` (`:675-676`), i.e. a virtual extra
//!     column whose logit is `sink` and whose value is zero. It does not enter `lse`
//!     (`:670-672`), and `mi` is the max over the real scores only.
//!   - the mask is **not** causal inside the kernel: it walks `indices[..., 0..topk]` and
//!     masks a slot when `pos >= topk_length` or `index < 0` or `index >= s_kv`
//!     (`:1236-1244`). For this layer the driver builds a sliding-window table,
//!     `slot = t - (topk-1) + j` with `topk = min(window, n)` (driver `s11_attention`),
//!     which for `n <= window` is exactly the causal range `0..=t`. The window is expressed
//!     as that index table, not as a bitmask.
//!   - the value tensor is the **same** kv row, all 512 dims (`:1645-1655` builds one tensor
//!     map `{D_QK, s_kv}` that both the QK and the SV gemm read).
//!   - the output is **not** the raw `P @ V`: the last 64 dims go through the **conjugate**
//!     rotation (`:731-753`, with `cached_sin[0] = -cached_sin[1]` at `:539-543`) before the
//!     fp8 cast (`:764-793`). That de-rotation is what makes the roped V basis equivalent
//!     to the unroped one, i.e. the kernel's answer is `P @ kv_unroped`.
//!   - the softmax weights that reach the SV MMA are rounded to bf16 (`get_s_from_p`,
//!     `common_subroutine.h:205-222`), while `li` sums the unrounded f32 values
//!     (`:974-978`). Both facts are modelled.
//!   - the kv row is read as bf16, exactly as the tap holds it: the prefill entry takes
//!     `kv` in bf16 (entry `:130`), so no further quantisation happens on this side.
//!
//! * `reference` — the project's O0 reference, `ref_layer0.rs` `S9/S12` (`:962-1015`):
//!   - rope on q (same offset and interleave), score `= dot * (1/sqrt(d))`, **no** per-head
//!     RMS normalisation of q, and no `log2(e)` domain change.
//!   - the sink enters as `maxv = max(sink, scores)` and `denom += exp(sink - maxv)`, which
//!     is algebraically the same denominator-only column as the kernel's.
//!   - the weights are not bf16-rounded; the accumulated context is bf16-rounded per
//!     element (`:1013-1015`) before it is quantised.
//!   - **no** output de-rotation: the reference's context keeps the roped basis in the last
//!     64 dims.
//!   - the kv it attends over is the dequantised e4m3 round trip of the same row
//!     (`:931-933`: `quant_mxfp8(kv_roped).deq`), so on this side `t06` is pre-quantisation.
//!
//! The two sides also spell the `out_sf` word order differently, and the dequantiser below
//! reproduces each: the kernel stores one scale byte per 32 dims with the head index minor
//! and the dim block major (`sf_block_idx = head_in_group + (dim/32) * wv_group_size`,
//! `:791-793`), while the reference packs four consecutive value-order blocks into a word
//! (`ref_layer0.rs:224-246`).
//!
//! All inputs are files, so this runs on a host with no device.

use std::path::Path;

use crate::ref_layer0;

// ---------------------------------------------------------------------------
// small numeric helpers
// ---------------------------------------------------------------------------

const E4M3_MAX: f64 = 448.0;
const QBLOCK: usize = 32;

fn bf16(x: f64) -> f64 {
    f64::from(crate::tapio::bf16_round(x as f32))
}

/// e4m3 with the *fn* convention: 0x7f/0xff are NaN, the other exponent-15 codes are finite.
fn e4m3(code: u8) -> f64 {
    f64::from(ref_layer0::fp8_e4m3_to_f32(code))
}

fn e4m3_code(x: f64) -> u8 {
    ref_layer0::f32_to_fp8_e4m3(x as f32)
}

fn ue8m0_scale(byte: u8) -> f64 {
    f64::from(ref_layer0::ue8m0_to_f32(byte))
}

/// The power-of-two scale exponent both quantisers use: `ceil(log2(amax/448))`.
fn block_exp(amax: f64) -> i32 {
    if amax == 0.0 { 0 } else { (amax / E4M3_MAX).log2().ceil() as i32 }
}

// ---------------------------------------------------------------------------
// rope
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct RopeSpec {
    pub dim: usize,
    pub offset: usize,
    /// The layer's embedding: its base and schedule together
    /// (`ref_layer0::RopeVariant`). The checker examines layer 0, whose
    /// `compress_ratios[0] == 0` builds the plain embedding at the main theta even
    /// though the checkpoint carries a YaRN block.
    pub variant: ref_layer0::RopeVariant,
}

impl RopeSpec {
    /// The same table the driver hands the entry (`layer0::rope_cache_rows`), built from the
    /// reference's own `rope_inv_freq` / `cos_sin_cache` so the two cannot drift.
    pub fn table(&self, n: usize) -> Vec<Vec<(f64, f64)>> {
        let inv = ref_layer0::rope_inv_freq(self.dim, self.variant);
        let positions: Vec<usize> = (0..n).collect();
        let flat = ref_layer0::cos_sin_cache(&inv, &positions, 1.0);
        let half = self.dim / 2;
        (0..n)
            .map(|t| {
                (0..half)
                    .map(|j| {
                        let (c, s) = flat[t * half + j];
                        (f64::from(c), f64::from(s))
                    })
                    .collect()
            })
            .collect()
    }

    /// Interleaved rotation of `dim` values starting at `offset` of each head row: the same
    /// operation as `ref_layer0::apply_rope_interleaved` and as `apply_rope` (`:27-33`).
    fn rotate_row(&self, row: &mut [f64], heads: usize, head_dim: usize, cos_sin: &[(f64, f64)], conjugate: bool) {
        let half = self.dim / 2;
        for h in 0..heads {
            let base = h * head_dim + self.offset;
            for i in 0..half {
                let (cos, sin) = cos_sin[i];
                let sin = if conjugate { -sin } else { sin };
                let a = row[base + 2 * i];
                let b = row[base + 2 * i + 1];
                row[base + 2 * i] = a * cos - b * sin;
                row[base + 2 * i + 1] = a * sin + b * cos;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// the two conventions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Convention {
    /// The vendor entry: q RMS folded into the score, bf16 P, conjugate output rope.
    Impl,
    /// The project's O0 reference **as it was before 2026-10-22**: plain scale, f32
    /// weights, no output rope, a bf16-rounded context. `ref_layer0::attention` no longer
    /// computes this; the variant is kept as the baseline that produced the 2.85e-1
    /// cross-ratio, so the fix can be measured rather than asserted.
    Reference,
    // The four variants below exist to CALIBRATE the model itself, after this checker
    // reported l2_rel = 2.64e-1 for the implementation and 2.66e-1 for the reference on a
    // job whose two sides are 1e-3 apart (gate-n1024-b). A checker whose gap to each side
    // is two orders of magnitude larger than the sides' gap to each other is describing
    // itself, so each variant flips exactly one switch the model hard-codes. Each is named
    // after the source line it models, so a disagreement can be quoted rather than argued.
    //
    // CALIBRATION CRITERION (hold the tool to this before letting its ratio convict a
    // side): on a known-equivalent pair the reported ratio must land within a small
    // multiple of the quantiser floor for BOTH sides, and the two sides' recomputed
    // contexts must be far closer to each other than either is to its own tap. A variant
    // that cannot get there is a documented limit, not a measurement.
    /// Vendor entry minus the conjugate output de-rotation (`kernel.cuh:731-753`).
    ImplNoDerope,
    /// Vendor entry with f32 softmax weights instead of bf16
    /// (`common_subroutine.h:205-222`).
    ImplF32P,
    /// Vendor entry minus the per-head q RMS fold (`kernel.cuh:909-917`).
    ImplNoQnormFold,
    /// Vendor entry with the rotated q kept in f32 instead of rounded back to bf16
    /// (`kernel.cuh:609`).
    ImplNoQRopeBf16,
}

impl Convention {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "impl" | "kernel" => Ok(Convention::Impl),
            "reference" | "ref" => Ok(Convention::Reference),
            "impl-no-derope" | "no-derope" | "kernel.cuh:731" => Ok(Convention::ImplNoDerope),
            "impl-f32p" | "f32p" | "common_subroutine.h:205" => Ok(Convention::ImplF32P),
            "impl-no-qfold" | "no-qfold" | "kernel.cuh:909" => Ok(Convention::ImplNoQnormFold),
            "impl-no-qrope-bf16" | "no-qrope-bf16" | "kernel.cuh:609" => Ok(Convention::ImplNoQRopeBf16),
            other => Err(format!(
                "unknown convention {other:?}: expected impl, reference, impl-no-derope, \
                 impl-f32p, impl-no-qfold or impl-no-qrope-bf16"
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Convention::Impl => "impl",
            Convention::Reference => "reference",
            Convention::ImplNoDerope => "impl-no-derope (kernel.cuh:731-753)",
            Convention::ImplF32P => "impl-f32p (common_subroutine.h:205-222)",
            Convention::ImplNoQnormFold => "impl-no-qfold (kernel.cuh:909-917)",
            Convention::ImplNoQRopeBf16 => "impl-no-qrope-bf16 (kernel.cuh:609)",
        }
    }

    /// The q sum of squares is folded into the score multiplier, from the pre-rope q.
    fn qnorm_fold(self) -> bool {
        matches!(
            self,
            Convention::Impl
                | Convention::ImplNoDerope
                | Convention::ImplF32P
                | Convention::ImplNoQRopeBf16
        )
    }
    /// The rotated q is rounded back to bf16 before the MMA.
    fn q_rope_bf16(self) -> bool {
        matches!(
            self,
            Convention::Impl
                | Convention::ImplNoDerope
                | Convention::ImplF32P
                | Convention::ImplNoQnormFold
        )
    }
    /// The probabilities that reach the SV MMA are bf16.
    fn bf16_p(self) -> bool {
        matches!(
            self,
            Convention::Impl
                | Convention::ImplNoDerope
                | Convention::ImplNoQnormFold
                | Convention::ImplNoQRopeBf16
        )
    }
    /// The accumulated context is bf16-rounded per element.
    fn bf16_out(self) -> bool {
        self == Convention::Reference
    }
    /// The last `rope_dim` dims of the output are rotated back (conjugate).
    fn derope_output(self) -> bool {
        matches!(
            self,
            Convention::Impl
                | Convention::ImplF32P
                | Convention::ImplNoQnormFold
                | Convention::ImplNoQRopeBf16
        )
    }
    /// The kv row is the dequantised e4m3 round trip of the tap, not the tap itself.
    fn kv_requantise(self) -> bool {
        self == Convention::Reference
    }
    fn switches(self) -> String {
        format!(
            "qnorm_fold={} q_rope_bf16={} bf16_p={} bf16_out={} derope_output={} kv_requantise={}",
            self.qnorm_fold(),
            self.q_rope_bf16(),
            self.bf16_p(),
            self.bf16_out(),
            self.derope_output(),
            self.kv_requantise(),
        )
    }
}

// ---------------------------------------------------------------------------
// geometry and inputs
// ---------------------------------------------------------------------------

/// How the `t09_context_sf` tap orders its one ue8m0 byte per 32 dims.
///
/// Independent of which arithmetic produced the tap: the reference's *formula* changed on
/// 2026-10-22 but its tap word order changed in a separate commit, so a reader has to be
/// able to say which order a directory is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SfLayout {
    /// `kernel.cuh:791-793`: `sf_block_idx = head_in_group + (dim/32) * wv_group_size`, so
    /// one row is `[group][dim/32][head]` with the head minor. This is the ABI's `out_sf`
    /// and what both sides' taps carry since 2026-10-22.
    Abi,
    /// Value order `[head][dim/32]`: what the reference packed before 2026-10-22. Kept so
    /// old tap directories stay readable; a tap in this order cannot be compared
    /// byte-wise with the implementation's.
    ValueOrder,
}

impl SfLayout {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "abi" | "impl" | "dim-major" => Ok(SfLayout::Abi),
            "value-order" | "value" | "reference" => Ok(SfLayout::ValueOrder),
            other => Err(format!("unknown sf layout {other:?}: expected abi or value-order")),
        }
    }

    fn name(self) -> &'static str {
        match self {
            SfLayout::Abi => "abi [group][dim/32][head]",
            SfLayout::ValueOrder => "value-order [head][dim/32]",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub n: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub o_groups: usize,
    pub window: usize,
    pub eps: f64,
    pub sm_scale: f64,
}

impl Geometry {
    fn wv_group_size(&self) -> usize {
        self.heads / self.o_groups.max(1)
    }
    fn group_dim(&self) -> usize {
        self.wv_group_size() * self.head_dim
    }
    /// Words of four scale bytes per token.
    fn sf_words(&self) -> usize {
        self.o_groups * self.group_dim() / 128
    }
    fn elements(&self) -> usize {
        self.n * self.heads * self.head_dim
    }
}

pub struct Taps {
    pub q: Vec<f32>,
    pub kv: Vec<f32>,
    pub fp8: Vec<u8>,
    pub sf_bytes: Vec<u8>,
    pub sf_encoding: &'static str,
}

fn read_f32(dir: &Path, name: &str) -> Result<Vec<f32>, String> {
    let path = dir.join("taps").join(format!("{name}.bin"));
    let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{}: {} bytes is not a whole number of f32", path.display(), bytes.len()));
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

pub fn read_taps(dir: &Path, geo: &Geometry) -> Result<Taps, String> {
    let q = read_f32(dir, "t08_q_b")?;
    let kv = read_f32(dir, "t06_kv_swa_normed_roped")?;
    let fp8_path = dir.join("taps").join("t09_context.bin");
    let fp8 = std::fs::read(&fp8_path).map_err(|e| format!("read {}: {e}", fp8_path.display()))?;
    let sf_path = dir.join("taps").join("t09_context_sf.bin");
    let sf_bytes = std::fs::read(&sf_path).map_err(|e| format!("read {}: {e}", sf_path.display()))?;
    let words = geo.sf_words();
    // The scale tap is canonical as packed i32 words (four ue8m0 bytes each), but a producer
    // may write the u8 form. The byte count decides, and the choice is printed rather than
    // assumed: reading the u8 form as words is how this tool once returned 0 for everything.
    let sf_encoding = if sf_bytes.len() == geo.n * words * 4 {
        "i32 words (4 ue8m0 bytes each)"
    } else if sf_bytes.len() == geo.n * geo.heads * geo.head_dim / 32 {
        "u8 per 32 values (expanded)"
    } else {
        return Err(format!(
            "{}: {} bytes is neither n*words*4 = {} (packed ue8m0 words) nor n*heads*head_dim/32 = {} (one u8 per 32 values)",
            sf_path.display(),
            sf_bytes.len(),
            geo.n * words * 4,
            geo.n * geo.heads * geo.head_dim / 32
        ));
    };
    if q.len() != geo.elements() {
        return Err(format!("t08_q_b is {} values, expected n*heads*head_dim = {}", q.len(), geo.elements()));
    }
    if kv.len() != geo.n * geo.head_dim {
        return Err(format!(
            "t06_kv_swa_normed_roped is {} values, expected n*head_dim = {}",
            kv.len(),
            geo.n * geo.head_dim
        ));
    }
    if fp8.len() != geo.elements() {
        return Err(format!("t09_context is {} bytes, expected n*heads*head_dim = {}", fp8.len(), geo.elements()));
    }
    Ok(Taps { q, kv, fp8, sf_bytes, sf_encoding })
}

/// Position of `(head, dim)` inside one token of the context tap's flat payload.
///
/// The two sides spell this differently and both from source:
/// * the kernel stores a 32-byte tile at
///   `head_in_group*32 + head_dim_idx*WV_GROUP_SIZE` of the group's block
///   (`kernel.cuh:789-793`), i.e. the payload is `[group][dim/32][head_in_group][32
///   dims]`, one 32-value chunk per (dim block, head) pair, each chunk carrying one scale;
/// * the reference quantises its `[n, heads, head_dim]` row-major context
///   (`ref_layer0.rs:1017-1030`), i.e. `[head][dim]`.
///
/// In both cases the *scale* chunk is the same 32-value chunk, so the scale index is the
/// chunk index and only its word spelling differs.
fn value_index(geo: &Geometry, layout: SfLayout, head: usize, dim: usize) -> usize {
    if layout == SfLayout::Abi {
        let group = head / geo.wv_group_size();
        let head_in_group = head % geo.wv_group_size();
        group * geo.group_dim()
            + (dim / QBLOCK) * (geo.wv_group_size() * QBLOCK)
            + head_in_group * QBLOCK
            + dim % QBLOCK
    } else {
        head * geo.head_dim + dim
    }
}

/// The scale chunk index of `(head, dim)`, and the word/byte that hold it in the token's
/// `out_sf` slice.
fn scale_slot(geo: &Geometry, layout: SfLayout, head: usize, dim: usize) -> (usize, usize) {
    if layout == SfLayout::Abi {
        // kernel.cuh:791-793: sf_block_idx = head_in_group + (dim/32) * wv_group_size,
        // stored as byte sf%4 of word sf/4 inside the token's group slice.
        let group = head / geo.wv_group_size();
        let head_in_group = head % geo.wv_group_size();
        let sf_idx = head_in_group + (dim / QBLOCK) * geo.wv_group_size();
        (group * (geo.group_dim() / 128) + sf_idx / 4, sf_idx % 4)
    } else {
        // ref_layer0.rs:224-246: four consecutive value-order chunks per word, over the
        // flat head-major row of the token.
        let sf_idx = (head * geo.head_dim + dim) / QBLOCK;
        (sf_idx / 4, sf_idx % 4)
    }
}

/// Dequantise the context tap into the canonical `[n, heads, head_dim]` order.
pub fn dequantise_context(
    fp8: &[u8],
    sf_bytes: &[u8],
    sf_encoding: &str,
    geo: &Geometry,
    layout: SfLayout,
) -> Result<Vec<f64>, String> {
    let ct = geo.heads * geo.head_dim;
    let words_per_token = geo.sf_words();
    let u8_form = sf_encoding.starts_with("u8");
    let mut out = vec![0f64; geo.n * ct];
    for t in 0..geo.n {
        for head in 0..geo.heads {
            for dim in 0..geo.head_dim {
                let v = value_index(geo, layout, head, dim);
                let (word, byte) = scale_slot(geo, layout, head, dim);
                let code = if u8_form {
                    sf_bytes[t * (ct / QBLOCK) + v / QBLOCK]
                } else {
                    let at = (t * words_per_token + word) * 4 + byte;
                    *sf_bytes.get(at).ok_or_else(|| {
                        format!("scale byte {at} is past the end of the {} byte scale file", sf_bytes.len())
                    })?
                };
                if code == 0xff {
                    return Err(format!("context scale for token {t} head {head} dim {dim} is the NaN code 0xff"));
                }
                let v_code = fp8[t * ct + v];
                if v_code == 0x7f || v_code == 0xff {
                    return Err(format!("context byte {} is the e4m3 NaN code 0x{v_code:02x}", t * ct + v));
                }
                out[t * ct + head * geo.head_dim + dim] = e4m3(v_code) * ue8m0_scale(code);
            }
        }
    }
    Ok(out)
}
// ---------------------------------------------------------------------------
// the recomputation
// ---------------------------------------------------------------------------

pub struct Setup {
    pub geo: Geometry,
    pub rope: RopeSpec,
    pub sink: Vec<f64>,
}

pub struct Recomputed {
    /// `[n, heads, head_dim]`, normalised, in the convention's output basis.
    pub context: Vec<f64>,
    /// Number of exp() terms summed over real kv slots (the sink is not counted).
    pub slot_count: usize,
    /// max over the real scores of each (token, head), in natural log units.
    pub max_score: Vec<f64>,
    /// For each (token, head): the sink term as a fraction of the real sum.
    pub sink_fraction: Vec<f64>,
}

/// The q rows, already roped (and bf16-rounded where the convention says so).
fn q_rows(q: &[f32], geo: &Geometry, rope: &RopeSpec, convention: Convention) -> Vec<f64> {
    let table = rope.table(geo.n);
    let ct = geo.heads * geo.head_dim;
    let mut out = vec![0f64; geo.elements()];
    for t in 0..geo.n {
        let mut row: Vec<f64> = (0..ct).map(|i| bf16(f64::from(q[t * ct + i]))).collect();
        rope.rotate_row(&mut row, geo.heads, geo.head_dim, &table[t], false);
        if convention.q_rope_bf16() {
            for v in row.iter_mut() {
                *v = bf16(*v);
            }
        }
        out[t * ct..(t + 1) * ct].copy_from_slice(&row);
    }
    out
}

fn kv_rows(kv: &[f32], geo: &Geometry, convention: Convention) -> Vec<f64> {
    let raw: Vec<f64> = kv.iter().map(|v| f64::from(*v)).collect();
    if !convention.kv_requantise() {
        // The prefill entry takes bf16 kv (entry `:130`), so the tap is exactly what the
        // kernel reads.
        return raw;
    }
    // ref_layer0.rs:931-933: `quant_mxfp8(&kv_roped, n, head_dim, true)`, then attend over
    // `.deq`, i.e. the e4m3 round trip with one ue8m0 scale per 32 values.
    let mut out = vec![0f64; raw.len()];
    for t in 0..geo.n {
        for b in 0..geo.head_dim / QBLOCK {
            let lo = t * geo.head_dim + b * QBLOCK;
            let hi = lo + QBLOCK;
            let amax = raw[lo..hi].iter().fold(0f64, |m, v| m.max(v.abs()));
            let scale = 2f64.powi(block_exp(amax));
            let inv = 1.0 / scale;
            for i in lo..hi {
                out[i] = e4m3(e4m3_code(raw[i] * inv)) * scale;
            }
        }
    }
    out
}

/// The whole prefill attention for one side, in f64, following `convention`.
pub fn recompute(taps: &Taps, setup: &Setup, convention: Convention) -> Result<Recomputed, String> {
    let geo = &setup.geo;
    let rope = &setup.rope;
    if setup.sink.len() != geo.heads {
        return Err(format!("sink is {} values, expected heads = {}", setup.sink.len(), geo.heads));
    }
    let q = q_rows(&taps.q, geo, rope, convention);
    let kv = kv_rows(&taps.kv, geo, convention);
    let table = rope.table(geo.n);
    let topk = geo.window.min(geo.n.max(1));
    let mut context = vec![0f64; geo.elements()];
    let mut slot_count = 0usize;
    let mut max_score = vec![0f64; geo.n * geo.heads];
    let mut sink_fraction = vec![0f64; geo.n * geo.heads];
    for t in 0..geo.n {
        let lo = t.saturating_sub(topk.saturating_sub(1));
        let slots = t - lo + 1;
        slot_count += slots * geo.heads;
        for h in 0..geo.heads {
            let qr = &q[(t * geo.heads + h) * geo.head_dim..(t * geo.heads + h + 1) * geo.head_dim];
            // The kernel's q RMS normalisation: the sum of squares over the *pre-rope* q of
            // this head, divided by d_qk, with the config epsilon (kernel.cuh:909-917).
            let multiplier = if convention.qnorm_fold() {
                let sqr_sum: f64 = (0..geo.head_dim)
                    .map(|d| {
                        let v = f64::from(taps.q[(t * geo.heads + h) * geo.head_dim + d]);
                        v * v
                    })
                    .sum();
                geo.sm_scale * (sqr_sum / geo.head_dim as f64 + geo.eps).sqrt().recip()
            } else {
                geo.sm_scale
            };
            let mut scores = Vec::with_capacity(slots);
            for j in lo..=t {
                let kvv = &kv[j * geo.head_dim..(j + 1) * geo.head_dim];
                let dot: f64 = qr.iter().zip(kvv).map(|(a, b)| a * b).sum();
                scores.push(dot * multiplier);
            }
            let mi = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sink = setup.sink[h];
            // Weights: exp(score - m) with m the max over the scores and the sink (the
            // reference's form, ref_layer0.rs:986-1001). The kernel computes
            // 1/(li + exp2(sink*log2e - mi)) over the same weights (kernel.cuh:675-676);
            // the two are algebraically identical, so the weights are shared here.
            let m = mi.max(sink);
            let mut w = Vec::with_capacity(slots);
            let sink_term = (sink - m).exp();
            let mut denom = sink_term;
            for s in &scores {
                let e = (s - m).exp();
                denom += e;
                w.push(e);
            }
            let real: f64 = w.iter().sum();
            max_score[t * geo.heads + h] = mi;
            sink_fraction[t * geo.heads + h] = if real > 0.0 { sink_term / real } else { f64::INFINITY };
            let acc = &mut context[(t * geo.heads + h) * geo.head_dim..(t * geo.heads + h + 1) * geo.head_dim];
            if convention.bf16_p() {
                // The probabilities that reach the MMA are bf16; the denominator is not.
                let li: f64 = w.iter().sum();
                let output_scale = 1.0 / (li + sink_term);
                for (idx, j) in (lo..=t).enumerate() {
                    let pb = bf16(w[idx]);
                    let kvv = &kv[j * geo.head_dim..(j + 1) * geo.head_dim];
                    for c in 0..geo.head_dim {
                        acc[c] += pb * kvv[c];
                    }
                }
                for c in acc.iter_mut() {
                    *c *= output_scale;
                }
            } else {
                for (idx, j) in (lo..=t).enumerate() {
                    let p = w[idx] / denom;
                    let kvv = &kv[j * geo.head_dim..(j + 1) * geo.head_dim];
                    for c in 0..geo.head_dim {
                        acc[c] += p * kvv[c];
                    }
                }
                if convention.bf16_out() {
                    for c in acc.iter_mut() {
                        *c = bf16(*c);
                    }
                }
            }
            if convention.derope_output() {
                rope.rotate_row(acc, 1, geo.head_dim, &table[t], true);
            }
        }
    }
    Ok(Recomputed { context, slot_count, max_score, sink_fraction })
}

// ---------------------------------------------------------------------------
// the quantiser: only the noise floor and the test fixture need it
// ---------------------------------------------------------------------------

/// Quantise a `[n, heads*head_dim]` row-major tensor the way both sides do (one ue8m0 scale
/// per 32 values rounded up to a power of two, e4m3 RNE) and return the dequantised values.
/// The kernel's epilogue (`kernel.cuh:764-793`) and the reference's `quant_mxfp8`
/// (`ref_layer0.rs:247-276`) agree on this apart from the kernel's 1e-4 absmax clamp, which
/// cannot bite at these magnitudes.
pub fn quantise_dequantise(x: &[f64], geo: &Geometry) -> Vec<f64> {
    let ct = geo.heads * geo.head_dim;
    let mut out = vec![0f64; x.len()];
    for t in 0..geo.n {
        for b in 0..ct / QBLOCK {
            let lo = t * ct + b * QBLOCK;
            let hi = lo + QBLOCK;
            let amax = x[lo..hi].iter().fold(0f64, |m, v| m.max(v.abs()));
            let scale = 2f64.powi(block_exp(amax));
            let inv = 1.0 / scale;
            for i in lo..hi {
                out[i] = e4m3(e4m3_code(x[i] * inv)) * scale;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// comparison
// ---------------------------------------------------------------------------

pub fn l2_rel(a: &[f64], b: &[f64]) -> Result<f64, String> {
    if a.is_empty() || a.len() != b.len() {
        return Err(format!("no comparison: {} vs {} values", a.len(), b.len()));
    }
    let mut num = 0f64;
    let mut den = 0f64;
    for (x, y) in a.iter().zip(b) {
        num += (x - y) * (x - y);
        den += y * y;
    }
    if !(den > 0.0) {
        return Err(format!(
            "the tap side is all zeros or non-finite (norm^2 = {den}); a ratio would be meaningless"
        ));
    }
    Ok((num / den).sqrt())
}

fn first(values: &[f64], k: usize) -> String {
    values.iter().take(k).map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(", ")
}

pub struct Options {
    pub n: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub o_groups: Option<usize>,
    pub window: Option<usize>,
    pub eps: Option<f64>,
    pub sm_scale: Option<f64>,
    pub rope_dim: Option<usize>,
    pub config: Option<std::path::PathBuf>,
    pub sink: Option<std::path::PathBuf>,
    /// Add this many e4m3 quanta to `t09_context[0]` before comparing (the negative test).
    pub perturb: Option<i32>,
    /// The arithmetic to recompute with.
    pub convention: Convention,
    /// The word order of the tap's `t09_context_sf` (default: `abi`, which both sides
    /// write since 2026-10-22). Independent of `convention`: a tap directory from before
    /// that fix needs `value-order`.
    pub tap_layout: Option<SfLayout>,
    /// Write the convention's recomputed context here as raw f32, so the calibration
    /// criterion ("the two sides' recomputed contexts are far closer to each other than
    /// either is to its own tap") can be measured instead of asserted.
    pub dump: Option<std::path::PathBuf>,
}

struct ConfigFacts {
    heads: Option<usize>,
    head_dim: Option<usize>,
    rope_dim: Option<usize>,
    o_groups: Option<usize>,
    window: Option<usize>,
    eps: Option<f64>,
    /// Layer 0's embedding: the checker's tap set is the layer-0 attention, and layer 0's
    /// `compress_ratios[0] == 0` builds the plain embedding
    /// (`ref_layer0::RopeVariant::for_layer`), not the checkpoint's YaRN block.
    variant: ref_layer0::RopeVariant,
}

fn read_config(path: &Path) -> Result<ConfigFacts, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let root: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let t = root
        .get("text_config")
        .ok_or_else(|| format!("{} has no text_config", path.display()))?;
    let usize_of = |key: &str| t.get(key).and_then(serde_json::Value::as_u64).map(|v| v as usize);
    let f64_of = |key: &str| t.get(key).and_then(serde_json::Value::as_f64);
    let theta = f64_of("rope_theta").unwrap_or(10000.0) as f32;
    let compress_theta = f64_of("compress_rope_theta").unwrap_or(160_000.0) as f32;
    let yarn = t.get("rope_scaling").map(|s| ref_layer0::YarnParams {
        factor: s.get("factor").and_then(serde_json::Value::as_f64).unwrap_or(16.0) as f32,
        beta_fast: s.get("beta_fast").and_then(serde_json::Value::as_f64).unwrap_or(32.0) as f32,
        beta_slow: s.get("beta_slow").and_then(serde_json::Value::as_f64).unwrap_or(1.0) as f32,
        orig_max: s
            .get("original_max_position_embeddings")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(65536.0) as f32,
    });
    let compress_ratios: Vec<usize> = t
        .get("compress_ratios")
        .and_then(serde_json::Value::as_array)
        .map(|a| a.iter().filter_map(serde_json::Value::as_u64).map(|v| v as usize).collect())
        .unwrap_or_default();
    let facts = ConfigFacts {
        heads: usize_of("num_attention_heads"),
        head_dim: usize_of("head_dim"),
        rope_dim: usize_of("qk_rope_head_dim"),
        o_groups: usize_of("o_groups"),
        window: usize_of("sliding_window"),
        eps: f64_of("rms_norm_eps"),
        variant: ref_layer0::RopeVariant::for_layer(
            &compress_ratios,
            0,
            theta,
            compress_theta,
            yarn,
        ),
    };
    Ok(facts)
}

fn read_sink(path: Option<&std::path::PathBuf>, heads: usize) -> Result<(Vec<f64>, String), String> {
    match path {
        None => Ok((vec![0f64; heads], "zeros (no --sink given)".to_string())),
        Some(path) => {
            let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            if bytes.len() != heads * 4 {
                return Err(format!(
                    "{}: {} bytes is not heads*4 = {} f32",
                    path.display(),
                    bytes.len(),
                    heads * 4
                ));
            }
            let sink: Vec<f64> = bytes
                .chunks_exact(4)
                .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect();
            Ok((sink.clone(), format!("{} ({} values)", path.display(), sink.len())))
        }
    }
}

fn setup_from(opts: &Options, cfg: Option<&ConfigFacts>, sink: Vec<f64>) -> Result<Setup, String> {
    let geo = Geometry {
        n: opts.n,
        heads: opts.heads,
        head_dim: opts.head_dim,
        o_groups: opts.o_groups.or_else(|| cfg.and_then(|c| c.o_groups)).unwrap_or(1),
        window: opts.window.or_else(|| cfg.and_then(|c| c.window)).unwrap_or(opts.n),
        eps: opts.eps.or_else(|| cfg.and_then(|c| c.eps)).unwrap_or(1e-20),
        sm_scale: opts.sm_scale.unwrap_or(1.0 / (opts.head_dim as f64).sqrt()),
    };
    if geo.heads % geo.o_groups != 0 {
        return Err(format!("heads {} is not divisible by o_groups {}", geo.heads, geo.o_groups));
    }
    let rope_dim = opts.rope_dim.or_else(|| cfg.and_then(|c| c.rope_dim)).unwrap_or(64);
    if rope_dim > geo.head_dim {
        return Err(format!("rope_dim {rope_dim} exceeds head_dim {}", geo.head_dim));
    }
    let rope = RopeSpec {
        dim: rope_dim,
        offset: geo.head_dim - rope_dim,
        variant: cfg.map_or(ref_layer0::RopeVariant::plain(10000.0), |c| c.variant),
    };
    Ok(Setup { geo, rope, sink })
}

pub fn run(dir: &Path, opts: &Options) -> Result<String, String> {
    let cfg = match &opts.config {
        Some(path) => Some(read_config(path)?),
        None => None,
    };
    if let Some(c) = &cfg {
        if let (Some(h), Some(d)) = (c.heads, c.head_dim) {
            if h != opts.heads || d != opts.head_dim {
                return Err(format!(
                    "the config says heads={h} head_dim={d}, the flags say {} and {}; refusing to mix them",
                    opts.heads, opts.head_dim
                ));
            }
        }
    }
    let (sink, sink_source) = read_sink(opts.sink.as_ref(), opts.heads)?;
    let setup = setup_from(opts, cfg.as_ref(), sink)?;
    let geo = setup.geo;
    let mut taps = read_taps(dir, &geo)?;
    let tap_layout = opts.tap_layout.unwrap_or(SfLayout::Abi);
    let tap_orig = dequantise_context(&taps.fp8, &taps.sf_bytes, taps.sf_encoding, &geo, tap_layout)?;
    let mut tap = tap_orig.clone();
    let mut perturbed_from = None;
    if let Some(delta) = opts.perturb {
        // One quantum of the first code: a checker whose number does not move when the tap
        // moves is not a checker.
        // One quantum in magnitude: the sign bit stays, the magnitude walks by `delta` and
        // turns around at the ends of the finite e4m3 range (0x7f is NaN).
        let code = taps.fp8[0];
        let sign = code & 0x80;
        let magnitude = (code & 0x7f) as i32;
        let mut next = magnitude + delta;
        if next <= 0 || next >= 0x7f {
            next = magnitude - delta;
        }
        next = next.clamp(0, 0x7e);
        taps.fp8[0] = sign | next as u8;
        perturbed_from = Some(code);
        tap = dequantise_context(&taps.fp8, &taps.sf_bytes, taps.sf_encoding, &geo, tap_layout)?;
    }

    let got_impl = recompute(&taps, &setup, Convention::Impl)?;
    let got_ref = recompute(&taps, &setup, Convention::Reference)?;
    // The calibration variants add a third recomputation ONLY when one was selected, so the
    // baseline numbers below stay reproducible and the usual run costs what it did.
    let variant = !matches!(opts.convention, Convention::Impl | Convention::Reference);
    let got_sel = if variant {
        Some(recompute(&taps, &setup, opts.convention)?)
    } else {
        None
    };
    let expected = geo.elements();
    for got in [Some(&got_impl), Some(&got_ref), got_sel.as_ref()].into_iter().flatten() {
        if got.context.len() != expected {
            return Err(format!(
                "coverage: recomputed {} elements, expected n*heads*head_dim = {expected}",
                got.context.len()
            ));
        }
    }
    if tap.len() != expected {
        return Err(format!("coverage: tap has {} elements, expected {expected}", tap.len()));
    }

    let mut out = String::new();
    out.push_str(&format!("attn-check dir={} convention={}\n", dir.display(), opts.convention.name()));
    out.push_str(&format!(
        "  n={} heads={} head_dim={} o_groups={} wv_group_size={} topk={} (window {}) rope_dim={} rope_offset={} eps={:.3e} sm_scale={:.9}\n",
        geo.n,
        geo.heads,
        geo.head_dim,
        geo.o_groups,
        geo.wv_group_size(),
        geo.window.min(geo.n),
        geo.window,
        setup.rope.dim,
        setup.rope.offset,
        geo.eps,
        geo.sm_scale
    ));
    out.push_str(&format!(
        "  rope: base={} variant={:?}; cos in the first half of the row, sin in the second\n",
        setup.rope.variant.base, setup.rope.variant.schedule
    ));
    out.push_str(&format!(
        "  switches: {}; tap t09_context_sf order: {}\n",
        opts.convention.switches(),
        tap_layout.name()
    ));
    out.push_str(&format!("  sink: {sink_source}; first 4 = [{}]\n", first(&setup.sink, 4)));
    out.push_str(&format!(
        "  tensors: t08_q_b shape [{}] values {} | t06_kv_swa_normed_roped shape [{}] values {} | t09_context shape [{}] bytes {} | t09_context_sf {} bytes, {}\n",
        format!("{}, {}, {}", geo.n, geo.heads, geo.head_dim),
        taps.q.len(),
        format!("{}, {}", geo.n, geo.head_dim),
        taps.kv.len(),
        format!("{}, {}, {}", geo.n, geo.o_groups, geo.group_dim()),
        taps.fp8.len(),
        taps.sf_bytes.len(),
        taps.sf_encoding
    ));
    out.push_str(&format!(
        "  first values: q=[{}] kv=[{}] context(tap, dequantised)=[{}]\n",
        first(&taps.q.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(), 4),
        first(&taps.kv.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(), 4),
        first(&tap_orig, 4)
    ));
    out.push_str(&format!(
        "  first values: context(recomputed, impl)=[{}] context(recomputed, reference)=[{}]\n",
        first(&got_impl.context, 4),
        first(&got_ref.context, 4)
    ));
    out.push_str(&format!(
        "  compared {} elements (n*heads*head_dim = {expected}), {} kv slots per token, {} in total\n",
        tap.len(),
        geo.window.min(geo.n),
        got_impl.slot_count
    ));

    if let Some(path) = &opts.dump {
        let values = match (&got_sel, opts.convention == Convention::Reference) {
            (Some(got), _) => &got.context,
            (None, true) => &got_ref.context,
            (None, false) => &got_impl.context,
        };
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&(*value as f32).to_le_bytes());
        }
        std::fs::write(path, &bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
        out.push_str(&format!(
            "  dumped the recomputed context ({}, {} f32) to {}\n",
            opts.convention.name(),
            values.len(),
            path.display()
        ));
    }

    let report = |name: &str, got: &Recomputed, tap: &[f64]| -> Result<String, String> {
        let rel = l2_rel(&got.context, tap)?;
        let floor = l2_rel(&quantise_dequantise(&got.context, &geo), &got.context)?;
        let quant = quantise_dequantise(&got.context, &geo);
        let differing = tap.iter().zip(&quant).filter(|(a, b)| a != b).count();
        Ok(format!(
            "  convention {name:<9} own tap vs f64 recomputation  l2_rel = {rel:.4e}   (quantiser floor {floor:.4e}, {} of {} elements differ from the quantised recomputation)",
            differing, tap.len()
        ))
    };
    out.push_str(&format!("{}\n", report("impl", &got_impl, &tap)?));
    out.push_str(&format!("{}\n", report("reference", &got_ref, &tap)?));
    if let Some(got) = &got_sel {
        out.push_str(&format!("{}\n", report(opts.convention.name(), got, &tap)?));
    }
    if let Some(delta) = opts.perturb {
        let (from, to) = (perturbed_from.unwrap_or(0), taps.fp8[0]);
        out.push_str(&format!(
            "  NEGATIVE TEST: t09_context[0] moved by {delta:+} quantum (code 0x{from:02x} -> 0x{to:02x}); the ratios above are the moved tap\n"
        ));
    }
    // The factor the reference omits: the kernel folds rsqrt(mean(q^2)+eps) of the
    // pre-rope q of each head into the score (kernel.cuh:909-917).
    let mut folds: Vec<f64> = Vec::with_capacity(geo.n * geo.heads);
    for t in 0..geo.n {
        for h in 0..geo.heads {
            let sum: f64 = (0..geo.head_dim)
                .map(|d| {
                    let v = f64::from(taps.q[(t * geo.heads + h) * geo.head_dim + d]);
                    v * v
                })
                .sum();
            folds.push((sum / geo.head_dim as f64 + geo.eps).sqrt().recip());
        }
    }
    folds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    out.push_str(&format!(
        "  q rms fold rsqrt(mean(q^2)+eps) per (token, head): [{:.4}, {:.4}], median {:.4} (the reference omits this factor)\n",
        folds.first().copied().unwrap_or(f64::NAN),
        folds.last().copied().unwrap_or(f64::NAN),
        folds.get(folds.len() / 2).copied().unwrap_or(f64::NAN)
    ));
    let (mi_lo, mi_hi) = recomputed_mi(&got_impl);
    let (sf_lo, sf_hi) = got_impl.sink_bounds();
    out.push_str(&format!(
        "  score max per (token, head) in [{mi_lo:.4}, {mi_hi:.4}] natural; sink term as a fraction of the real sum in [{sf_lo:.3e}, {sf_hi:.3e}]\n"
    ));
    let non_finite = tap.iter().chain(tap_orig.iter()).filter(|v| !v.is_finite()).count();
    out.push_str(&format!("  non-finite values in the tap: {non_finite}\n"));
    out.push_str(
        "  read: the convention whose ratio lands on the quantiser floor is the arithmetic that\n  \
         side actually ran; a ratio far above the floor is that side disagreeing with itself.\n",
    );
    out.push_str(
        "  calibration: before this ratio convicts a side, run the same convention on a pair whose\n  \
         two sides are known to agree (gate-n1024-b: impl, o0_a, o0_b). The ratio must be within a\n  \
         small multiple of the floor for BOTH sides, and with --dump-recomputed the two sides'\n  \
         recomputed contexts must be far closer to each other than either is to its own tap. A\n  \
         checker that reports the same ten-times-floor gap for two implementations a thousandth\n  \
         apart is describing itself.\n",
    );
    Ok(out)
}

fn recomputed_mi(got: &Recomputed) -> (f64, f64) {
    (
        got.max_score.iter().cloned().fold(f64::INFINITY, f64::min),
        got.max_score.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    )
}

impl Recomputed {
    fn sink_bounds(&self) -> (f64, f64) {
        (
            self.sink_fraction.iter().cloned().fold(f64::INFINITY, f64::min),
            self.sink_fraction.iter().cloned().fold(0f64, f64::max),
        )
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic, bf16-exact pseudo-random row.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((self.0 >> 40) as i64 - (1 << 23)) as f64 / (1 << 23) as f64;
            bf16(v * 0.5)
        }
    }

    struct Fixture {
        n: usize,
        heads: usize,
        head_dim: usize,
        o_groups: usize,
        rope_dim: usize,
        window: usize,
    }

    fn geo_of(f: &Fixture) -> Geometry {
        Geometry {
            n: f.n,
            heads: f.heads,
            head_dim: f.head_dim,
            o_groups: f.o_groups,
            window: f.window,
            eps: 1e-20,
            sm_scale: 1.0 / (f.head_dim as f64).sqrt(),
        }
    }

    fn rope_of(f: &Fixture) -> RopeSpec {
        RopeSpec {
            dim: f.rope_dim,
            offset: f.head_dim - f.rope_dim,
            variant: ref_layer0::RopeVariant::plain(10000.0),
        }
    }

    /// Write one side's taps so that the tool's own recomputation reproduces them: the
    /// context is quantised in value order (blocks of 32 dims of one head) and the scale
    /// words are packed in the convention's own order.
    fn write_fixture(root: &Path, f: &Fixture, convention: Convention) -> Taps {
        let geo = geo_of(f);
        let rope = rope_of(f);
        let mut rng = Lcg(0x5eed_1234);
        let cc = |rng: &mut Lcg, k: usize| -> Vec<f32> {
            (0..k).map(|_| rng.next() as f32).collect()
        };
        let q = cc(&mut rng, geo.elements());
        let kv = cc(&mut rng, geo.n * geo.head_dim);
        // f32-exact, so the sink file round trip is lossless and the fixture cannot
        // disagree with the tool about the weights.
        let sink: Vec<f64> = (0..geo.heads).map(|_| f64::from(rng.next() as f32)).collect();
        let setup = Setup { geo, rope, sink };
        let taps = Taps {
            q: q.clone(),
            kv: kv.clone(),
            fp8: vec![0u8; geo.elements()],
            sf_bytes: vec![0u8; geo.n * geo.sf_words() * 4],
            sf_encoding: "i32 words (4 ue8m0 bytes each)",
        };
        let got = recompute(&taps, &setup, convention).expect("recompute");
        // value order blocks of 32 dims, one head at a time
        let ct = geo.heads * geo.head_dim;
        let mut fp8 = vec![0u8; geo.elements()];
        let mut sf_bytes = vec![0u8; geo.n * geo.sf_words() * 4];
        for t in 0..geo.n {
            for h in 0..geo.heads {
                for b in 0..geo.head_dim / QBLOCK {
                    let canon = t * ct + h * geo.head_dim + b * QBLOCK;
                    let amax = got.context[canon..canon + QBLOCK].iter().fold(0f64, |m, v| m.max(v.abs()));
                    let exp = block_exp(amax);
                    let scale = 2f64.powi(exp);
                    let inv = 1.0 / scale;
                    let (word, byte) = scale_slot(&geo, SfLayout::Abi, h, b * QBLOCK);
                    let at = (t * geo.sf_words() + word) * 4 + byte;
                    sf_bytes[at] = (exp + 127) as u8;
                    for i in 0..QBLOCK {
                        // Multiply by the reciprocal, exactly as `quantise_dequantise` does, so
                        // the fixture and the tool cannot disagree on a rounding tie.
                        let v = value_index(&geo, SfLayout::Abi, h, b * QBLOCK + i);
                        fp8[t * ct + v] = e4m3_code(got.context[canon + i] * inv);
                    }
                }
            }
        }
        std::fs::create_dir_all(root.join("taps")).unwrap();
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(root.join("taps").join("t08_q_b.bin"), f32b(&q)).unwrap();
        std::fs::write(root.join("taps").join("t06_kv_swa_normed_roped.bin"), f32b(&kv)).unwrap();
        std::fs::write(root.join("taps").join("t09_context.bin"), &fp8).unwrap();
        std::fs::write(root.join("taps").join("t09_context_sf.bin"), &sf_bytes).unwrap();
        let cfg = format!(
            "{{\"text_config\":{{\"num_attention_heads\":{},\"head_dim\":{},\"qk_rope_head_dim\":{},\"o_groups\":{},\"sliding_window\":{},\"rms_norm_eps\":1e-20,\"rope_theta\":10000}}}}",
            geo.heads, geo.head_dim, rope_dim_of(f), geo.o_groups, geo.window
        );
        std::fs::write(root.join("config.json"), cfg).unwrap();
        let sink_bytes: Vec<u8> = setup.sink.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        std::fs::write(root.join("sink.bin"), sink_bytes).unwrap();
        Taps { q, kv, fp8, sf_bytes, sf_encoding: "i32 words (4 ue8m0 bytes each)" }
    }

    fn rope_dim_of(f: &Fixture) -> usize {
        f.rope_dim
    }

    fn options(root: &Path, f: &Fixture, convention: Convention, perturb: Option<i32>) -> Options {
        Options {
            n: f.n,
            heads: f.heads,
            head_dim: f.head_dim,
            o_groups: Some(f.o_groups),
            window: Some(f.window),
            eps: None,
            sm_scale: None,
            rope_dim: Some(f.rope_dim),
            config: Some(root.join("config.json")),
            sink: Some(root.join("sink.bin")),
            perturb,
            convention,
            dump: None,
            tap_layout: None,
        }
    }

    fn ratio_of(text: &str, name: &str) -> f64 {
        text.lines()
            .find(|l| l.contains("own tap vs f64 recomputation") && l.contains(&format!("convention {name}")))
            .and_then(|l| l.split("l2_rel =").nth(1))
            .and_then(|v| v.split_whitespace().next())
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or_else(|| panic!("no ratio for {name} in:\n{text}"))
    }

    fn floor_of(text: &str, name: &str) -> f64 {
        text.lines()
            .find(|l| l.contains("own tap vs f64 recomputation") && l.contains(&format!("convention {name}")))
            .and_then(|l| l.split("quantiser floor").nth(1))
            .and_then(|v| v.trim_start().split([',', ')']).next())
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or_else(|| panic!("no quantiser floor for {name} in:\n{text}"))
    }

    fn fixture_root(name: &str) -> std::path::PathBuf {
        let root = std::path::Path::new("target").join("attncheck").join(name);
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    /// A tap produced by the tool's own convention must be reproduced down to the fp8
    /// quantiser's own noise floor, and the comparison must cover every element.
    #[test]
    fn the_own_convention_reproduces_the_tap_and_covers_every_element() {
        for convention in [Convention::Impl, Convention::Reference] {
            let f = Fixture { n: 2, heads: 8, head_dim: 128, o_groups: 1, rope_dim: 32, window: 128 };
            let root = fixture_root(&format!("own-{}", convention.name()));
            write_fixture(&root, &f, convention);
            let text = run(&root, &options(&root, &f, convention, None)).expect("run");
            assert!(
                text.contains("compared 2048 elements (n*heads*head_dim = 2048)"),
                "the comparison must cover n*heads*head_dim:\n{text}"
            );
            let rel = ratio_of(&text, convention.name());
            let floor = floor_of(&text, convention.name());
            assert!(floor > 1e-3, "the floor must itself be a real quantiser floor: {floor}");
            // The two ratios divide by different norms (the tap's and the recomputation's),
            // which differ by the quantiser's own noise; 2% absorbs that, a wrong convention
            // is 5x the floor.
            assert!(
                rel <= floor * 1.02,
                "a fixture built from this convention must be reproduced to the floor: {rel} vs {floor}\n{text}"
            );
        }
    }

    /// The tool can fail: one e4m3 quantum on one code byte must move the ratio.
    #[test]
    fn one_quantum_of_the_context_moves_the_ratio() {
        let f = Fixture { n: 2, heads: 8, head_dim: 128, o_groups: 1, rope_dim: 32, window: 128 };
        let root = fixture_root("perturb");
        write_fixture(&root, &f, Convention::Impl);
        let base = run(&root, &options(&root, &f, Convention::Impl, None)).expect("run");
        let base_rel = ratio_of(&base, "impl");
        let moved = run(&root, &options(&root, &f, Convention::Impl, Some(1))).expect("run");
        assert!(
            moved.contains("NEGATIVE TEST: t09_context[0] moved by +1 quantum"),
            "the perturbation must be announced:\n{moved}"
        );
        let moved_rel = ratio_of(&moved, "impl");
        assert!(moved_rel > base_rel, "the ratio must move: {base_rel} -> {moved_rel}\n{moved}");
    }

    /// The convention is measurable: a tap built with one convention must not be
    /// reproduced by the other. This is the property that makes the two ratios evidence.
    #[test]
    fn the_wrong_convention_does_not_reproduce_the_tap() {
        let f = Fixture { n: 2, heads: 8, head_dim: 128, o_groups: 1, rope_dim: 32, window: 128 };
        let root = fixture_root("cross");
        write_fixture(&root, &f, Convention::Impl);
        let text = run(&root, &options(&root, &f, Convention::Impl, None)).expect("run");
        let own = ratio_of(&text, "impl");
        let own_floor = floor_of(&text, "impl");
        let other = ratio_of(&text, "reference");
        assert!(own <= own_floor * 1.02, "own convention: {own} vs floor {own_floor}");
        assert!(
            other > own_floor * 3.0,
            "the reference convention must not reproduce a kernel-convention tap: {other} vs floor {own_floor}\n{text}"
        );
    }

    /// The fixture's tap must be bit-for-bit the quantiser's output for the recomputation;
    /// otherwise a residual ratio is the fixture's arithmetic, not the entry's.
    #[test]
    fn the_fixture_tap_is_the_quantiser_bit_for_bit() {
        for convention in [Convention::Impl, Convention::Reference] {
            let f = Fixture { n: 2, heads: 8, head_dim: 128, o_groups: 1, rope_dim: 32, window: 128 };
            let root = fixture_root(&format!("bitwise-{}", convention.name()));
            write_fixture(&root, &f, convention);
            let geo = geo_of(&f);
            let taps = read_taps(&root, &geo).expect("taps");
            let sink_bytes = std::fs::read(root.join("sink.bin")).unwrap();
            let sink: Vec<f64> = sink_bytes
                .chunks_exact(4)
                .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect();
            let setup = Setup { geo, rope: rope_of(&f), sink };
            let got = recompute(&taps, &setup, convention).unwrap();
            let tap = dequantise_context(&taps.fp8, &taps.sf_bytes, taps.sf_encoding, &geo, SfLayout::Abi).unwrap();
            let quant = quantise_dequantise(&got.context, &geo);
            let mut bad = 0usize;
            for i in 0..tap.len() {
                if tap[i] != quant[i] {
                    if bad < 4 {
                        println!(
                            "[{}] mismatch at {i}: tap={:e} quant={:e} ctx={:e}",
                            convention.name(),
                            tap[i],
                            quant[i],
                            got.context[i]
                        );
                    }
                    bad += 1;
                }
            }
            assert_eq!(bad, 0, "[{}] the fixture must be the quantiser's own output", convention.name());
        }
    }
}
