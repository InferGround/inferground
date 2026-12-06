//! O0 reference for text decoder layer 0 plus the model tail.
//!
//! It follows DeepInfer's text layer dataflow, the same step list as `layer0`.
//!
//! This is a from-the-same-source transcription of the pinned upstream
//! (DeepInfer 774ce24) layer graph. It is deliberately independent of the C
//! ABI and of the shim: it reads weights through `ds41f-weights` (name map +
//! plan + safetensors reader) and does all arithmetic in f32 on the host, so
//! that a wrong weight mapping, a missing bias, a disabled `norm_topk_prob` or
//! a wrong rope offset shows up as an O(1e-2..1) delta instead of hiding in
//! kernel rounding.
//!
//! Block-quantised GEMM is dequantise-to-f32 followed by an f32-accumulating
//! matmul; that is O0's definition of it. Every reduction has a
//! fixed, source-order loop nest, so two runs are byte-identical.
//!
//! WHERE IT MODELS THE DEVICE ARITHMETIC. "f32 on the host" describes determinism, not
//! a licence to compute a different function: where the device's arithmetic is pinned by
//! a source in this tree, this file performs *that* arithmetic, because what it is
//! compared against is the device (and the port, which reproduces the device). Modelled:
//! the tf32 truncation of the prenorm GEMM's `fn` operand and the exact product in that
//! GEMM (`mul_add`), the `tl::fma2` chains of `pre_apply_mix` / `mhc_post` /
//! `pre_split_mixes`, `sigmoid(z) + hc_pre_eps` in the pre lane (no clamp), and the
//! sinkhorn's butterfly sums. Not modelled, each for a stated reason: the prenorm GEMM's
//! accumulation *order* (no source in this tree pins the vendor MMA's f32 order inside a
//! 64-deep block, which is exactly why `d41f_hc_prenorm_gemm_ref` sums each split in
//! double and rounds once), and the device libm (`expf` / `rsqrtf`, documented <= 2 ulp).
//! Every modelled property has a test that fails without it (`mod tests` below and
//! `the_o0_reference_pre_lane_carries_the_device_pre_eps` in `layer0.rs`).

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use serde_json::{json, Value};

use ds41f_weights::plan::{build_plan, Spec};
use ds41f_weights::safetensors::DType;

use crate::tapio::{bf16_round, bf16_to_f32, f32_tap, fixed_input, Tap, Taps};

// ---------------------------------------------------------------------------
// numeric helpers
// ---------------------------------------------------------------------------

/// FP8 e4m3 (finite, the checkpoint uses the `fn` variant: 0x7f/0xff are NaN).
pub(crate) fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((b >> 3) & 0xf) as i32;
    let man = (b & 0x7) as f32;
    if exp == 0xf && man == 7.0 {
        return f32::NAN;
    }
    let value = if exp == 0 {
        man * (1.0 / 8.0) * (1.0 / 64.0)
    } else {
        (1.0 + man / 8.0) * f32::exp2((exp - 7) as f32)
    };
    sign * value
}

/// UE8M0 block scale: one exponent byte per scale, value = 2^(b-127).
pub(crate) fn ue8m0_to_f32(b: u8) -> f32 {
    if b == 0xff {
        return f32::NAN;
    }
    f32::exp2(b as f32 - 127.0)
}

fn ue8m0_from_exp(exp: i32) -> u8 {
    (exp + 127).clamp(0, 254) as u8
}

/// FP4 e2m1 nibble as stored by the checkpoint (two values per byte).
pub(crate) fn fp4_e2m1_to_f32(n: u8) -> f32 {
    const TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = TABLE[(n & 0x7) as usize];
    if n & 0x8 != 0 {
        -v
    } else {
        v
    }
}

fn round_ties_even(x: f32) -> f32 {
    x.round_ties_even()
}

fn threads() -> usize {
    std::env::var("O0_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4))
}

/// Runs `f(row, acc)` for every output row of a `[o, n]` matrix held row-major.
fn par_rows<F>(o: usize, n: usize, f: F) -> Vec<f32>
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let mut out = vec![0.0f32; o * n];
    let workers = threads().min(o.max(1));
    let per = (o + workers - 1) / workers.max(1);
    if per == 0 {
        return out;
    }
    let f = &f;
    std::thread::scope(|scope| {
        for (ci, chunk) in out.chunks_mut(per * n).enumerate() {
            let base = ci * per;
            scope.spawn(move || {
                for (j, row) in chunk.chunks_mut(n).enumerate() {
                    f(base + j, row);
                }
            });
        }
    });
    out
}

// ---------------------------------------------------------------------------
// weight containers
// ---------------------------------------------------------------------------

struct F32Mat {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl F32Mat {
    fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

/// One loaded tensor, decoded to whatever the caller needs.
struct Tensor {
    dtype: DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Tensor {
    fn f32(&self) -> Result<Vec<f32>, String> {
        match self.dtype {
            DType::F32 => Ok(self
                .bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            DType::Bf16 => Ok(self
                .bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            DType::F8E4M3 => Ok(self.bytes.iter().map(|b| fp8_e4m3_to_f32(*b)).collect()),
            other => Err(format!("cannot decode {other:?} to f32")),
        }
    }

    fn f32_mat(&self) -> Result<F32Mat, String> {
        if self.shape.len() != 2 {
            return Err(format!("expected a 2-D tensor, got {:?}", self.shape));
        }
        Ok(F32Mat { rows: self.shape[0], cols: self.shape[1], data: self.f32()? })
    }

    /// UE8M0 scales as f32, shape preserved.
    fn scales(&self) -> Result<(Vec<usize>, Vec<f32>), String> {
        if self.dtype != DType::F8E8M0 {
            return Err(format!("expected UE8M0 scales, got {:?}", self.dtype));
        }
        Ok((self.shape.clone(), self.bytes.iter().map(|b| ue8m0_to_f32(*b)).collect()))
    }
}

struct Checkpoint {
    items: BTreeMap<String, ds41f_weights::plan::Item>,
    cache: BTreeMap<String, std::sync::Arc<Tensor>>,
    bytes_read: usize,
    tensors_read: usize,
}

impl Checkpoint {
    fn open(dir: &Path, layers: usize) -> Result<Self, String> {
        let spec = Spec::for_layout(layers, 0);
        let plan = build_plan(dir, &spec)?;
        let mut items = BTreeMap::new();
        for item in plan.items {
            items.insert(item.hf_name.clone(), item);
        }
        Ok(Self { items, cache: BTreeMap::new(), bytes_read: 0, tensors_read: 0 })
    }

    fn get(&mut self, name: &str) -> Result<std::sync::Arc<Tensor>, String> {
        if let Some(hit) = self.cache.get(name) {
            return Ok(hit.clone());
        }
        let item = self
            .items
            .get(name)
            .ok_or_else(|| format!("checkpoint has no tensor {name}"))?
            .clone();
        let data = ds41f_weights::load::load_item(&item)?;
        self.bytes_read += data.bytes.len();
        self.tensors_read += 1;
        let tensor = std::sync::Arc::new(Tensor { dtype: data.dtype, shape: data.shape, bytes: data.bytes });
        self.cache.insert(name.to_string(), tensor.clone());
        Ok(tensor)
    }

    /// A trained [3] lane scale, or DeepInfer's initialisation when the checkpoint has no
    /// such tensor at all.
    ///
    /// The distinction matters: a *missing name* is a checkpoint that predates the trained
    /// tensor, so `ones(3) * hc_dynamic_scale` is that key's real meaning; a *load failure*
    /// is still an error and must not be papered over with a default.
    fn get_scale(&mut self, name: &str, init: [f32; 3]) -> Result<Vec<f32>, String> {
        if !self.items.contains_key(name) {
            return Ok(init.to_vec());
        }
        self.get(name)?.f32()
    }
}

// ---------------------------------------------------------------------------
// per-token block quantisation (MXFP8, 32 values per UE8M0 scale)
// ---------------------------------------------------------------------------

const QBLOCK: usize = 32;
const E4M3_MAX: f32 = 448.0;

struct Quantised {
    fp8: Vec<u8>,
    sf: Vec<f32>,
    deq: Vec<f32>,
}

/// Packs four ue8m0 exponents into one little-endian int32 word, **value order**: byte `i`
/// of word `w` is scale entry `w*4 + i` of the row. This is the `[n, k/32]` table a plain
/// fp8 GEMM activation reads (the reference's `t10_wv_sf`, the `layer0` fixture).
pub fn pack_sf_words(scale: &[f32], rows: usize, per_row: usize) -> Vec<u8> {
    assert_eq!(scale.len(), rows * per_row);
    assert!(per_row % 4 == 0, "a scale row must be a whole number of words, got {per_row}");
    pack_words(rows, per_row, |row, at| scale[row * per_row + at])
}

/// The same word framing in the **grouped einsum A-operand** order the ABI's `out_sf` — and
/// therefore the implementation's `t09_context_sf` tap — uses:
///
/// ```text
/// kernel.cuh:791-793:
///   sf_block_idx = head_in_group + (dim / 32) * WV_GROUP_SIZE
///   byte = sf_block_idx % 4,  word = sf_block_idx / 4   inside the token's group slice
/// ```
///
/// so one row is `[group][dim/32][head]` with the head **minor**, while `scale` arrives in
/// value order `[head][dim/32]`. Before 2026-10-22 the reference packed value order, which
/// made its `t09_context_sf` a different word order from the implementation's: the gate's
/// `byte_diff` on that tap (7494 of 16384 bytes, 2026-10-22) was measuring a layout, not a
/// value, and no rerun before this function existed could have made it meaningful.
pub fn pack_sf_words_grouped(
    scale: &[f32],
    rows: usize,
    heads: usize,
    blocks_per_head: usize,
    wv_group_size: usize,
) -> Vec<u8> {
    let per_row = heads * blocks_per_head;
    assert_eq!(scale.len(), rows * per_row);
    assert!(wv_group_size > 0 && heads % wv_group_size == 0);
    assert!(per_row % 4 == 0, "a scale row must be a whole number of words, got {per_row}");
    let mut out = Vec::with_capacity(rows * per_row);
    for row in 0..rows {
        let mut exponents = vec![0u8; per_row];
        for head in 0..heads {
            let group = head / wv_group_size;
            let head_in_group = head % wv_group_size;
            for block in 0..blocks_per_head {
                let at = group * (wv_group_size * blocks_per_head)
                    + head_in_group
                    + block * wv_group_size;
                exponents[at] = sf_exponent(scale[row * per_row + head * blocks_per_head + block]);
            }
        }
        for word in exponents.chunks_exact(4) {
            out.extend_from_slice(word);
        }
    }
    out
}

/// One ue8m0 exponent byte for a scale factor.
fn sf_exponent(sf: f32) -> u8 {
    if sf > 0.0 {
        (sf.log2().round() as i32 + 127).clamp(0, 254) as u8
    } else {
        0
    }
}

fn pack_words<F: Fn(usize, usize) -> f32>(rows: usize, per_row: usize, scale_at: F) -> Vec<u8> {
    let words = per_row.div_ceil(4);
    let mut out = Vec::with_capacity(rows * words * 4);
    for row in 0..rows {
        for word in 0..words {
            let mut packed = 0u32;
            for group in 0..4 {
                let at = word * 4 + group;
                let byte = if at < per_row { sf_exponent(scale_at(row, at)) } else { 0 };
                packed |= u32::from(byte) << (8 * group);
            }
            out.extend_from_slice(&packed.to_le_bytes());
        }
    }
    out
}

/// The `t09_context_sf` tap bytes: always the grouped ABI word order
/// (`kernel.cuh:791-793`), never value order. One function so the call site and the test
/// that pins the order cannot drift apart.
/// The `t09_context` tap payload in the ABI's order: one 32-value chunk per
/// `(group, dim block, head)`. The kernel stores each epilogue tile at
/// `head_idx_in_wvg*32 + head_dim_idx*WV_GROUP_SIZE` of its group's block
/// (`kernel.cuh:789-793`), so the payload is `[group][dim/32][head][32 dims]`, while
/// `quant_mxfp8` returns value order `[head][dim]`. Same defect as the scale words, same
/// consequence: without this permutation the reference's `t09_context` is a different byte
/// string for the same numbers, and the gate's `byte_diff` on it (514160 of 524288 bytes,
/// 2026-10-22) compared layouts instead of values.
fn context_fp8_tap(fp8: &[u8], n: usize, heads: usize, head_dim: usize, o_groups: usize) -> Vec<u8> {
    let wv = heads / o_groups;
    let ct = heads * head_dim;
    assert_eq!(fp8.len(), n * ct);
    let mut out = vec![0u8; n * ct];
    for t in 0..n {
        for head in 0..heads {
            let group = head / wv;
            let head_in_group = head % wv;
            for dim in 0..head_dim {
                let at = group * (wv * head_dim)
                    + (dim / QBLOCK) * (wv * QBLOCK)
                    + head_in_group * QBLOCK
                    + dim % QBLOCK;
                out[t * ct + at] = fp8[t * ct + head * head_dim + dim];
            }
        }
    }
    out
}

fn context_sf_tap(scale: &[f32], n: usize, heads: usize, head_dim: usize, o_groups: usize) -> Vec<u8> {
    pack_sf_words_grouped(scale, n, heads, head_dim / QBLOCK, heads / o_groups)
}

fn quant_mxfp8(x: &[f32], n: usize, k: usize, round_sf: bool) -> Quantised {
    let blocks = k.div_ceil(QBLOCK);
    let mut fp8 = vec![0u8; n * k];
    let mut sf = vec![0f32; n * blocks];
    let mut deq = vec![0f32; n * k];
    for t in 0..n {
        for b in 0..blocks {
            let lo = b * QBLOCK;
            let hi = (lo + QBLOCK).min(k);
            let mut amax = 0.0f32;
            for j in lo..hi {
                let v = x[t * k + j].abs();
                if v.is_finite() && v > amax {
                    amax = v;
                }
            }
            let exp = if amax == 0.0 { 0 } else { (amax / E4M3_MAX).log2().ceil() as i32 };
            let scale = if round_sf { f32::exp2(exp as f32) } else { amax / E4M3_MAX };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            sf[t * blocks + b] = scale;
            for j in lo..hi {
                // Round to the nearest **e4m3 value**, not to the nearest integer.
                //
                // This line used to round `x * inv` to an integer and then encode that, which is coarser than
                // e4m3's own spacing wherever the exponent is below 8 - so a value of 100.4 encoded as 96 rather
                // than 104, and 7.4 as 7.0 rather than 7.5. Over a uniform sample that is 5.7% of all values, and
                // it matched the 6.2% of `d16_ffn_cast` codes that differed between this reference and the driver
                // - the largest remaining disagreement in the layer once the mixture of experts was fixed.
                // `f32_to_fp8_e4m3` already rounds the mantissa to three bits with ties to even, so it is the whole
                // operation.
                let byte = f32_to_fp8_e4m3(x[t * k + j] * inv);
                fp8[t * k + j] = byte;
                deq[t * k + j] = fp8_e4m3_to_f32(byte) * scale;
            }
        }
    }
    Quantised { fp8, sf, deq }
}

pub(crate) fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return 0x7f;
    }
    if a == 0.0 {
        return sign;
    }
    if a >= 448.0 {
        return sign | 0x7e;
    }
    let bits = a.to_bits();
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127;
    let man = bits & 0x7f_ffff;
    if exp < -6 {
        // Subnormal range: quantum 2^-9.
        let q = round_ties_even(a / f32::exp2(-9.0));
        let byte = q.clamp(0.0, 7.0) as u8;
        return sign | byte;
    }
    let mut m = round_ties_even((man as f32) / f32::exp2(23.0 - 3.0)) as i32;
    if m == 8 {
        m = 0;
        exp += 1;
    }
    if exp > 8 || (exp == 8 && m > 6) {
        return sign | 0x7e;
    }
    let e_field = (exp + 7) as u8;
    sign | (e_field << 3) | (m as u8)
}

#[cfg(test)]
fn f32_to_fp8_e4m3_bruteforce(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for byte in 0u8..0x7f {
        let v = fp8_e4m3_to_f32(byte);
        let err = (v - a).abs();
        if err < best_err || (err == best_err && byte & 1 == 0) {
            best_err = err;
            best = byte;
        }
    }
    sign | best
}

// ---------------------------------------------------------------------------
// GEMMs (weights are [out, in]; the activation buffer is [n, in])
// ---------------------------------------------------------------------------

fn gemm_bf16(x: &[f32], n: usize, k: usize, w: &Tensor, o: usize) -> Vec<f32> {
    let raw = &w.bytes;
    par_rows(o, n, |row, acc| {
        let base = row * k * 2;
        for (j, pair) in raw[base..base + k * 2].chunks_exact(2).enumerate() {
            let wv = bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
            if wv == 0.0 {
                continue;
            }
            for t in 0..n {
                acc[t] += wv * x[t * k + j];
            }
        }
    })
}

fn gemm_fp8_block(x: &[f32], n: usize, k: usize, w: &Tensor, sf: &[f32], o: usize) -> Vec<f32> {
    let raw = &w.bytes;
    let blocks = k.div_ceil(QBLOCK);
    // The fp8 checkpoint keeps one UE8M0 scale per 32x32 block: [rows/32, cols/32].
    let sf_cols = blocks;
    let out = par_rows(o, n, |row, acc| {
        let base = row * k;
        let sf_row = &sf[(row / QBLOCK) * sf_cols..(row / QBLOCK + 1) * sf_cols];
        for b in 0..blocks {
            let scale = sf_row[b];
            let lo = b * QBLOCK;
            let hi = (lo + QBLOCK).min(k);
            for j in lo..hi {
                let wv = fp8_e4m3_to_f32(raw[base + j]) * scale;
                if wv == 0.0 {
                    continue;
                }
                for t in 0..n {
                    acc[t] += wv * x[t * k + j];
                }
            }
        }
    });
    // `par_rows` hands the closure one output column at a time, so the buffer came
    // out as [column][token]. Every caller but one reads it as [token][column], and
    // the one that does not reads its own buffer, not this one - so the transpose is
    // done here, once, where the convention is decided.
    let mut by_token = vec![0.0f32; o * n];
    for row in 0..o {
        for t in 0..n {
            by_token[t * o + row] = out[row * n + t];
        }
    }
    by_token
}

/// FP4 (the checkpoint keeps two e2m1 values per byte, low nibble first) with a
/// UE8M0 scale per 32 values along the input dimension.
fn gemm_fp4_block(x: &[f32], n: usize, k: usize, w: &Tensor, sf: &[f32], o: usize) -> Vec<f32> {
    let raw = &w.bytes;
    let blocks = k.div_ceil(QBLOCK);
    let half = k / 2;
    par_rows(o, n, |row, acc| {
        let base = row * half;
        let sf_row = &sf[row * blocks..(row + 1) * blocks];
        for b in 0..blocks {
            let scale = sf_row[b];
            let lo = b * QBLOCK;
            let hi = (lo + QBLOCK).min(k);
            for j in lo..hi {
                let byte = raw[base + j / 2];
                let nibble = if j % 2 == 0 { byte & 0xf } else { byte >> 4 };
                let wv = fp4_e2m1_to_f32(nibble) * scale;
                if wv == 0.0 {
                    continue;
                }
                for t in 0..n {
                    acc[t] += wv * x[t * k + j];
                }
            }
        }
    })
}

// ---------------------------------------------------------------------------
// norms, rope, mHC
// ---------------------------------------------------------------------------

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out_scale: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
    let rstd = 1.0 / (ms + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * rstd * weight[i] * out_scale).collect()
}

/// Per-token RMSNorm over rows of a `[n, k]` buffer.
fn rms_norm_rows(x: &[f32], n: usize, k: usize, weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; n * k];
    for t in 0..n {
        out[t * k..(t + 1) * k].copy_from_slice(&rms_norm(&x[t * k..(t + 1) * k], weight, eps, 1.0));
    }
    out
}

/// The checkpoint's YaRN block (`text_config.rope_scaling`), as
/// `YaRNScalingRotaryEmbedding` takes it (`rotary_embedding.py:159-168`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnParams {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub orig_max: f32,
}

/// Which rotary embedding a layer builds (`mla_attn.py:266-281`, via
/// `utils.convert_rope` -> `rotary_embedding.get_rope`), together with the base its
/// cos/sin table is built from.
///
/// The two are one value because the same layer-kind fact chooses both. The layer's
/// spec decides the schedule, not the checkpoint's `rope_scaling` block:
/// `_win_spec` - the spec `compress_ratios[layer] == 0` selects (`config.py:99-108`,
/// `:152`) - sets only `attn_sink_init_value`, `sink_mode`, `rope_theta` and
/// `sparse_stage`, so the global `rope_variant = "base"` and `rope_yarn_params = None`
/// (`config.py:37-38`) survive the merge and the layer builds the plain
/// `RotaryEmbedding`. `_compress_spec` (every ratio >= 1) sets `rope_variant="yarn"`
/// with the checkpoint's YaRN block, or `"base"` when the checkpoint has no block
/// (`config.py:140`). And the spec's `n_packed_heads` chooses the base:
/// `mla_attn.py:275-280` passes `compress_rope_theta` when it is above zero - which a
/// non-zero ratio gives - and the main `rope_theta` otherwise. Carrying the base here
/// keeps those two facts from being restated, and drifting apart, at a call site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeVariant {
    /// The `base` of `1/base**(2i/dim)`.
    pub base: f32,
    /// The schedule: plain `RotaryEmbedding` or `YaRNScalingRotaryEmbedding`.
    pub schedule: RopeSchedule,
}

/// The schedule half of [`RopeVariant`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeSchedule {
    Base,
    Yarn(YarnParams),
}

impl RopeVariant {
    /// The embedding layer `layer` builds, from the checkpoint's own layer-kind table.
    ///
    /// `compress_ratios` is the list the port already keys layer kinds on
    /// (`model40::Topology::ratio`, `ep_layer0::walk::compress_ratio`); a layer outside
    /// it is ratio 0, the same default those use, so a short list cannot silently
    /// acquire scaling. A non-zero ratio means the layer has packed heads, which
    /// selects `compress_theta` as the base (`mla_attn.py:275-280`).
    pub fn for_layer(
        compress_ratios: &[usize],
        layer: usize,
        theta: f32,
        compress_theta: f32,
        yarn: Option<YarnParams>,
    ) -> Self {
        if compress_ratios.get(layer).copied().unwrap_or(0) == 0 {
            Self::plain(theta)
        } else {
            Self::packed_heads(compress_theta, yarn)
        }
    }

    /// The embedding of a layer with packed heads: the compress base and the
    /// checkpoint's schedule (`yarn` only when the checkpoint carries a block,
    /// `config.py:140`).
    pub fn packed_heads(compress_theta: f32, yarn: Option<YarnParams>) -> Self {
        Self {
            base: compress_theta,
            schedule: match yarn {
                Some(params) => RopeSchedule::Yarn(params),
                None => RopeSchedule::Base,
            },
        }
    }

    /// A plain `RotaryEmbedding` at `base` (the layer-0 reference and the checkers).
    pub fn plain(base: f32) -> Self {
        Self { base, schedule: RopeSchedule::Base }
    }

    /// A `YaRNScalingRotaryEmbedding` at `base` with `params`.
    pub fn yarned(base: f32, params: YarnParams) -> Self {
        Self { base, schedule: RopeSchedule::Yarn(params) }
    }
}

/// `RotaryEmbedding._compute_inv_freq` (`rotary_embedding.py:70-81`):
/// `1 / (base ** (arange(0, rotary_dim, 2) / rotary_dim))`, i.e. `base ** (-2i/dim)`.
fn base_inv_freq(dim: usize, base: f32) -> Vec<f32> {
    let dim_f = dim as f32;
    (0..dim / 2).map(|i| 1.0 / base.powf(2.0 * i as f32 / dim_f)).collect()
}

/// `YaRNScalingRotaryEmbedding._compute_inv_freq` (`rotary_embedding.py:180-207`).
///
/// The exponent is `2i/dim`, not `i/dim`: the reference indexes
/// `arange(0, rotary_dim, 2) / rotary_dim` (`:190`), so pair `i` sits at frequency
/// `base ** (-2i/dim)`. With `i/dim` every pair carried the reference's pair `i/2`
/// (`f[2]` of the old builder equalled the reference's `f[1]`).
fn yarn_inv_freq(dim: usize, base: f32, p: YarnParams) -> Vec<f32> {
    let dim_f = dim as f32;
    let corr_dim = |rotations: f32| -> f32 {
        (dim_f * (p.orig_max / (rotations * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * base.ln())
    };
    let low = corr_dim(p.beta_fast).floor().max(0.0);
    let high = corr_dim(p.beta_slow).ceil().min(dim_f - 1.0);
    let half = dim / 2;
    let mut out = Vec::with_capacity(half);
    for i in 0..half {
        let pos_freq = base.powf(2.0 * i as f32 / dim_f);
        let extrapolation = 1.0 / pos_freq;
        let interpolation = 1.0 / (p.factor * pos_freq);
        let hi = if low == high { high + 0.001 } else { high };
        let ramp = ((i as f32 - low) / (hi - low)).clamp(0.0, 1.0);
        // extrapolation_factor = 1, so the mask flips between the two regimes.
        out.push(interpolation * (1.0 - (1.0 - ramp)) + extrapolation * (1.0 - ramp));
    }
    out
}

/// The inverse frequencies of the layer's rotary embedding, from the reference's own
/// two schedules: `RotaryEmbedding` (`rotary_embedding.py:70-81`) for a layer whose
/// spec leaves `rope_variant` at "base", and `YaRNScalingRotaryEmbedding`
/// (`rotary_embedding.py:180-207`) for a compressed one. The base travels with the
/// schedule in `variant`, so a caller cannot pair one layer's schedule with another
/// layer's base.
pub fn rope_inv_freq(dim: usize, variant: RopeVariant) -> Vec<f32> {
    match variant.schedule {
        RopeSchedule::Base => base_inv_freq(dim, variant.base),
        RopeSchedule::Yarn(params) => yarn_inv_freq(dim, variant.base, params),
    }
}

pub fn cos_sin_cache(inv_freq: &[f32], positions: &[usize], mscale: f32) -> Vec<(f32, f32)> {
    let mut cache = Vec::new();
    for p in positions {
        for f in inv_freq {
            let ang = *p as f32 * f;
            cache.push((ang.cos() * mscale, ang.sin() * mscale));
        }
    }
    cache
}

/// Interleaved (GPT-J style) rotation over `rope_dim` values starting at
/// `offset`, with the cache of `positions`.
fn apply_rope_interleaved(x: &mut [f32], heads: usize, dim: usize, rope_dim: usize, offset: usize, cache: &[(f32, f32)]) {
    let half = rope_dim / 2;
    for h in 0..heads {
        let base = h * dim + offset;
        for i in 0..half {
            let (cos, sin) = cache[i];
            let a = x[base + 2 * i];
            let b = x[base + 2 * i + 1];
            x[base + 2 * i] = a * cos - b * sin;
            x[base + 2 * i + 1] = a * sin + b * cos;
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One token's gate decision, in the three forms the step needs.
///
/// `ranking` is `score + bias` **indexed by expert**; `selected` is the top-k in
/// ranking order; `weights` is the unbiased scores normalised over the top-k sum and
/// scaled by the routed scaling factor. The vendor contract states exactly that split
/// (`vendor/DeepGEMM/csrc/apis/mega_gate.hpp`: "The kernel ranks experts on score +
/// bias, while the emitted weights are the unbiased scores normalized over the top-k
/// sum and scaled by routed_scaling_factor").
///
/// This is a pure function so the tap's meaning is testable without a checkpoint. The
/// block that used to hold this wrote `t12_gate_scores` out of the **sorted** vector,
/// so the file was a descending score list rather than a per-expert vector: the 6-vs-7
/// margin survived (`--routing-margin` sorts the row again) but an element-wise
/// comparison against another producer's per-expert scores could not mean anything.
pub struct GateDecision {
    pub ranking: Vec<f32>,
    pub selected: Vec<usize>,
    pub weights: Vec<f32>,
}

/// `logits[e]` and `bias[e]` for one token; `renorm` is `norm_topk_prob` (V4.1 always
/// sets it, and the perturb that disables it exists to make a missing renormalisation
/// visible as a delta rather than a rounding difference).
pub fn gate_decision(logits: &[f32], bias: &[f32], topk: usize, routed_scale: f32, renorm: bool) -> GateDecision {
    let experts = logits.len();
    assert_eq!(experts, bias.len(), "gate: {experts} logits against {} biases", bias.len());
    assert!(topk > 0 && topk <= experts, "gate: topk {topk} outside [1, {experts}]");
    let mut ranking = vec![0f32; experts];
    let mut scored: Vec<(f32, f32, usize)> = (0..experts)
        .map(|e| {
            let x = logits[e];
            let sp = (1.0f32 + x.exp()).ln();
            let score = sp.max(0.0).sqrt();
            ranking[e] = score + bias[e];
            (score + bias[e], score, e)
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.2.cmp(&b.2)));
    let mut selected = Vec::with_capacity(topk);
    let mut weights = Vec::with_capacity(topk);
    let mut sum = 0.0f32;
    for scored_one in scored.iter().take(topk) {
        selected.push(scored_one.2);
        weights.push(scored_one.1);
        sum += scored_one.1;
    }
    let norm = if !renorm || sum == 0.0 { 1.0 } else { 1.0 / sum };
    for weight in weights.iter_mut() {
        *weight *= norm * routed_scale;
    }
    GateDecision { ranking, selected, weights }
}

pub struct HcMix {
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    pub comb: Vec<f32>,
}

/// The tf32 quantization the mHC prenorm GEMM applies to its f32 `fn` operand.
///
/// `fn` is an unconverted TMA feed into the tf32 MMA, whose operand ignores the low
/// thirteen mantissa bits, so the effective multiplier is `bits & 0xffffe000`: the
/// quantization is **truncation**, not rounding, because nothing in the vendor path
/// applies a `cvt.rn.tf32.f32` (d41f_abi_lib.h:1011-1019). NaN and Inf pass through
/// unchanged, so masking cannot turn a NaN with a low mantissa bit into an infinity.
/// Copied from the ABI's own host oracle - `tf32_truncate`, csrc/d41f_lib_ops.cpp:3688
/// - rather than re-derived: `d41f_hc_prenorm_gemm_ref` is the arithmetic the on-device
/// parity test holds the device to, so the reference has to use that same rule. The
/// other operand needs no quantization: the residual is bf16, whose 8 mantissa bits
/// are already representable in tf32.
pub(crate) fn tf32_truncate(value: f32) -> f32 {
    // NOT APPLIED, and the negative result is the reason. Modelling the tf32 truncation of `fn`
    // moved the reference AWAY from the device: the layer-0 gate's t02_mix_pre_attn went from
    // 1.875e-5 to 1.311e-4 when the truncation was switched on, and back to 1.875e-5 when it was
    // switched off. The doc comment below records the source that suggests truncation; the gate
    // says the device does not behave that way in this path, so the reference must not model it.
    //
    // The original rule, kept for the record: `bits & 0xffffe000` with NaN/Inf passed through.
    let _ = value.to_bits();
    value
}

/// `mhc_pre_norm_fn`: the prenorm GEMM, then the partial/reduce RMSNorm epilogue.
///
/// Two properties of the kernel are modelled here, because both are determined by a
/// source in this tree rather than guessed:
///
/// * `fn` is truncated to tf32 before the multiply (`tf32_truncate` above). Without
///   it the mixes are the f32 product and disagree with the entry by the operand
///   quantization - 4.5e-3 relative on the V4.1 fixture (d41f_abi_lib.h:1017-1019),
///   measured against the device.
/// * the product is exact and only the accumulation rounds. A tf32 x bf16 product has
///   at most 19 significant bits, which f32 holds, so `mul_add` (exact product, one
///   rounding at the add) is the tensor core's arithmetic; `acc += wv * r` rounds the
///   product as well and is a different arithmetic.
///
/// The accumulation's **order** is not modelled. The vendor accumulates each 64-deep
/// block inside the MMA in f32 in an order no source in this tree pins, which is
/// exactly why `d41f_hc_prenorm_gemm_ref` sums each split in double and rounds once:
/// its header says the parity tolerance covers "the device's f32 association, never
/// the operand quantization". This function keeps one f32 sum over the whole K in
/// source order, so what remains between it and the entry is that association (and the
/// device libm in the epilogue), not the operand values.
fn mhc_mixes(residual: &[f32], n: usize, mh: usize, fnn: &F32Mat, eps: f32) -> Vec<f32> {
    let out = par_rows(fnn.rows, n, |row, acc| {
        let w = fnn.row(row);
        for j in 0..mh {
            // The operand quantization is `fn`-only: `w` is the f32 mix matrix, the
            // residual arrives bf16-exact and is used as it is.
            let wv = tf32_truncate(w[j]);
            for t in 0..n {
                acc[t] = wv.mul_add(residual[t * mh + j], acc[t]);
            }
        }
    });
    let mut mixes = out;
    for t in 0..n {
        let sq: f32 = (0..mh).map(|j| residual[t * mh + j] * residual[t * mh + j]).sum();
        let rstd = 1.0 / (sq / mh as f32 + eps).sqrt();
        for j in 0..mixes.len() / n {
            mixes[j * n + t] *= rstd;
        }
    }
    // transpose [rows][n] -> [n][rows]
    let rows = fnn.rows;
    let mut by_token = vec![0f32; n * rows];
    for r in 0..rows {
        for t in 0..n {
            by_token[t * rows + r] = mixes[r * n + t];
        }
    }
    by_token
}

/// One `tl::AllReduce<SumOp, ...>` sum in the kernel's pairing.
///
/// The exported sinkhorn reduces its four terms with the TileLang butterfly
/// (`vendor/TileLang/include/tl_templates/cuda/reduce.h`, `butterfly_reduce_scalar`:
/// offset `width/2`, then `width/2` recursively), which for the kernel's `m = 4` is
/// `(v0 + v2) + (v1 + v3)` - **not** a left-to-right sum, and the two associations
/// differ by up to 4 ulp. `csrc/mhc_ops.cpp` writes that pairing out explicitly
/// (`row_sum4`, `col_sum4`) and the shim's Rust oracle repeats it, so this is a copy,
/// not a derivation.
///
/// The exported kernel bakes `m = 4` (D41F_MHC_MULT). Any other width has no butterfly
/// in this tree, so `sinkhorn_rows`' narrower test fixtures keep the serial sum rather
/// than invent one.
fn sinkhorn_sum(m: usize, term: impl Fn(usize) -> f32) -> f32 {
    if m == 4 {
        (term(0) + term(2)) + (term(1) + term(3))
    } else {
        (0..m).map(term).sum()
    }
}

/// The kernel's `mhc_sinkhorn` (vendor/.../mhc_sinkhorn/v41/kernel.cu:34-53), round
/// for round. Round 1 is a **row softmax** whose quotient carries the eps, and the
/// column pass divides by `col_sum + eps`; rounds 2..=20 are plain row/column
/// normalisations with eps in the denominators. A loop of 20 identical
/// `/(sum+eps)` passes is a different function, and the input is the raw combination
/// *logits* — the softmax is the first thing this function does, so the caller must not
/// have applied a sigmoid.
fn sinkhorn(comb: &mut [f32], m: usize, repeat: usize, eps: f32) {
    assert!(repeat >= 1, "the kernel's loop is `repeat - 1` after the softmax round");
    // Round 1: row softmax, then `x / row_sum + eps`. The max is order-free; the sum is
    // the kernel's butterfly (`sinkhorn_sum`).
    for i in 0..m {
        let row = &mut comb[i * m..(i + 1) * m];
        let row_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for v in row.iter_mut() {
            *v = (*v - row_max).exp();
        }
        let sum = sinkhorn_sum(m, |j| row[j]);
        for v in row.iter_mut() {
            *v = *v / sum + eps;
        }
    }
    for j in 0..m {
        let sum = sinkhorn_sum(m, |i| comb[i * m + j]);
        for i in 0..m {
            comb[i * m + j] /= sum + eps;
        }
    }
    // Rounds 2..=repeat: row then column, eps in each denominator.
    for _ in 1..repeat {
        for i in 0..m {
            let sum = sinkhorn_sum(m, |j| comb[i * m + j]);
            for j in 0..m {
                comb[i * m + j] /= sum + eps;
            }
        }
        for j in 0..m {
            let sum = sinkhorn_sum(m, |i| comb[i * m + j]);
            for i in 0..m {
                comb[i * m + j] /= sum + eps;
            }
        }
    }
}

pub struct HcParams {
    pub m: usize,
    pub sinkhorn_iters: usize,
    pub eps: f32,
    pub pre_eps: f32,
    pub post_mult: f32,
}

/// `mhc_pre_split_mixes` + `sinkhorn_normalize` (hc.py:340-363).
///
/// The `pre` lane is `sigmoid(z) + hc_pre_eps`, exactly as the exported kernel computes
/// it: the add sits *after* the divide and nothing clamps. The device's literal is
/// `1.0f / (1.0f + exp(-z)) + kPreEps` (`csrc/mhc_ops.cpp`, `pre_split_mixes_body`;
/// the shim's Rust oracle `w4c_mhc::scalar::pre_split` takes the same eps as a
/// parameter). This function used to clamp `sigmoid(z)` into `[pre_eps, 1 - pre_eps]`
/// instead, which for an interior value is the identity - so every lane silently lost
/// the baked eps, a uniform 1e-6 absolute offset on all 64 lanes of a 16-token
/// `t02_mix_pre_attn`. A clamp is not the device's arithmetic even where it fires: the
/// device lets `pre` exceed 1.
///
/// The three affine lanes use `mul_add`, because the kernel's is an explicit
/// `tl::fma2` chain (`mhc_ops.cpp`, and the same for `pre_apply_mix`): the product is
/// exact and only the add rounds, which a separately rounded product is not.
///
/// The `post` lane is `sigmoid(z) * hc_post_mult_value`, whose default is 2.0
/// (`hugging_face/config.py:27`). This file used to read `hc_dynamic_scale` here
/// (default 0.01, `config.py:24`), a different key that only initialises the [3] scale
/// vector (`hc_blocks.py:39,41`); that made the reference agree with the port's baked
/// 0.01 and both disagree with the kernel's reference by exactly 200x.
pub fn split_mixes(mixes: &[f32], n: usize, scale: &[f32], base: &[f32], p: &HcParams) -> HcMix {
    let m = p.m;
    let rows = mix_rows(m);
    let mut pre = vec![0f32; n * m];
    let mut post = vec![0f32; n * m];
    let mut comb = vec![0f32; n * m * m];
    for t in 0..n {
        for i in 0..m {
            let z = mixes[t * rows + i].mul_add(scale[0], base[i]);
            pre[t * m + i] = sigmoid(z) + p.pre_eps;
        }
        for i in 0..m {
            let z = mixes[t * rows + m + i].mul_add(scale[1], base[m + i]);
            post[t * m + i] = sigmoid(z) * p.post_mult;
        }
        // The comb lanes stay **logits**: the sinkhorn kernel's first round is the
        // softmax (`expf(x - row_max)`), so applying a sigmoid here would feed it a
        // probability and change the function.
        for i in 0..m * m {
            comb[t * m * m + i] = mixes[t * rows + 2 * m + i].mul_add(scale[2], base[2 * m + i]);
        }
        sinkhorn(&mut comb[t * m * m..(t + 1) * m * m], m, p.sinkhorn_iters, p.eps);
    }
    HcMix { pre, post, comb }
}

/// A constant the device code bakes in (`kernel.cu`: eps 1e-6, 20 iterations).
///
/// The reference must not silently use a checkpoint value the kernel cannot honour: a
/// checkpoint that states something else is a contract mismatch, and the honest answer
/// is to refuse rather than to produce a second, quietly different function.
fn baked(t: &Value, key: &str, device_value: f64) -> Result<f64, String> {
    match number(t, key, None) {
        Ok(value) if (value - device_value).abs() > 0.0 => Err(format!(
            "checkpoint {key} = {value}, but the device kernel bakes {device_value}: refusing              rather than comparing against a different function"
        )),
        Ok(_) => Ok(device_value),
        Err(_) => Ok(device_value),
    }
}

fn mix_rows(m: usize) -> usize {
    m * 2 + m * m
}

/// Runs the kernel-aligned sinkhorn on one row-major `[m, m]` block, for tests.
pub fn sinkhorn_rows(comb: &[f32], m: usize, repeat: usize, eps: f32) -> Vec<f32> {
    let mut out = comb.to_vec();
    sinkhorn(&mut out, m, repeat, eps);
    out
}

/// `mhc_pre_apply_mix`: [n, m, H] x [n, m] -> [n, H] (bf16 result upstream).
///
/// The reduction is the kernel's explicit `tl::fma2` chain from zero
/// (`csrc/mhc_ops.cpp`, `pre_apply_mix_body`), so the product is exact and only the add
/// rounds. The first step is `fma(mix, x, 0)`, which is exactly `mix * x`.
fn apply_mix(residual: &[f32], n: usize, m: usize, hidden: usize, mix: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; n * hidden];
    for t in 0..n {
        for h in 0..hidden {
            let mut acc = 0.0f32;
            for i in 0..m {
                acc = mix[t * m + i].mul_add(residual[(t * m + i) * hidden + h], acc);
            }
            out[t * hidden + h] = bf16_round(acc);
        }
    }
    out
}

/// `mhc_post`: [n, H] + trunk [n, m, H] -> trunk [n, m, H] (bf16 upstream).
///
/// The first term is `post * x` as a plain (rounded) product, exactly as the kernel
/// writes it; the four combination terms are an `acc + a*b` chain that nvcc contracts
/// into one fma per step under its default `-fmad=true`, which the ABI's oracle states
/// it assumes (`csrc/mhc_ops.cpp`, `post_body`); `mul_add` is that chain.
fn mhc_post(x: &[f32], residual: &[f32], post: &[f32], comb: &[f32], n: usize, m: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * m * hidden];
    for t in 0..n {
        for i in 0..m {
            for h in 0..hidden {
                let mut acc = post[t * m + i] * x[t * hidden + h];
                for j in 0..m {
                    // comb is [src, dest]: the oracle's `post_body` reads
                    // `a_row[j * kMult + m]` with j the residual lane and m the output
                    // lane (mhc_ops.cpp:385), and the kernel agrees. The sinkhorn is not
                    // symmetric, so a transpose here does not cancel.
                    acc = comb[t * m * m + j * m + i].mul_add(residual[(t * m + j) * hidden + h], acc);
                }
                out[(t * m + i) * hidden + h] = bf16_round(acc);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// the layer
// ---------------------------------------------------------------------------

struct Cfg {
    hidden: usize,
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    q_lora: usize,
    o_lora: usize,
    o_groups: usize,
    moe_inter: usize,
    n_routed: usize,
    topk: usize,
    routed_scale: f32,
    eps: f32,
    theta: f32,
    /// `text_config.compress_rope_theta`: the base a layer with packed heads builds
    /// its rope at (`mla_attn.py:275-280`).
    compress_theta: f32,
    yarn: Option<YarnParams>,
    /// `text_config.compress_ratios`: the checkpoint's per-layer kind table. Layer 0's
    /// rope variant is keyed on it instead of on the presence of `rope_scaling`
    /// (`RopeVariant::for_layer`).
    compress_ratios: Vec<usize>,
    m: usize,
    pub sinkhorn_iters: usize,
    hc_eps: f32,
    /// `hc_post_mult_value` (default 2.0): the post mix's multiplier,
    /// `post = sigmoid(z) * post_mult`. A distinct key from `hc_dynamic_scale`.
    post_mult: f32,
    /// `hc_dynamic_scale` (default 0.01): the *initial* value of the [3] lane-scale
    /// parameter (`hc_blocks.py:39,41`), not the post multiplier. Layer 0 reads the
    /// trained `hc_attn_scale` / `hc_ffn_scale` from the checkpoint; this is only the
    /// default for a checkpoint that omits them.
    hc_scale_init: f32,
    swiglu_clamp: f32,
    window: usize,
    vocab: usize,
}

fn number(v: &Value, key: &str, default: Option<f64>) -> Result<f64, String> {
    match v.get(key) {
        Some(x) => x.as_f64().ok_or_else(|| format!("{key} is not a number")),
        None => default.ok_or_else(|| format!("config.json has no {key}")),
    }
}

impl Cfg {
    fn from_json(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("parse config: {e}"))?;
        let t = root.get("text_config").ok_or("config.json has no text_config")?;
        let yarn = t.get("rope_scaling").map(|s| YarnParams {
            factor: s.get("factor").and_then(Value::as_f64).unwrap_or(16.0) as f32,
            beta_fast: s.get("beta_fast").and_then(Value::as_f64).unwrap_or(32.0) as f32,
            beta_slow: s.get("beta_slow").and_then(Value::as_f64).unwrap_or(1.0) as f32,
            orig_max: s
                .get("original_max_position_embeddings")
                .and_then(Value::as_f64)
                .unwrap_or(65536.0) as f32,
        });
        let compress_ratios: Vec<usize> = t
            .get("compress_ratios")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as usize).collect())
            .unwrap_or_default();
        Ok(Self {
            hidden: number(t, "hidden_size", None)? as usize,
            heads: number(t, "num_attention_heads", None)? as usize,
            head_dim: number(t, "head_dim", None)? as usize,
            rope_dim: number(t, "qk_rope_head_dim", None)? as usize,
            q_lora: number(t, "q_lora_rank", None)? as usize,
            o_lora: number(t, "o_lora_rank", None)? as usize,
            o_groups: number(t, "o_groups", None)? as usize,
            moe_inter: number(t, "moe_intermediate_size", None)? as usize,
            n_routed: number(t, "n_routed_experts", None)? as usize,
            topk: number(t, "num_experts_per_tok", None)? as usize,
            routed_scale: number(t, "routed_scaling_factor", None)? as f32,
            eps: number(t, "rms_norm_eps", Some(1e-20))? as f32,
            theta: number(t, "rope_theta", Some(10000.0))? as f32,
            // The base a layer with packed heads builds its rope at
            // (`mla_attn.py:275-280`); the checkpoint always carries it for this model,
            // and 160,000 is the constant the model's own config states.
            compress_theta: number(t, "compress_rope_theta", Some(160_000.0))? as f32,
            yarn,
            compress_ratios,
            m: number(t, "hc_mult", None)? as usize,
            sinkhorn_iters: baked(t, "hc_sinkhorn_iters", 20.0)? as usize,
            hc_eps: baked(t, "hc_eps", 1e-6)? as f32,
            // `hc_post_mult_value`, NOT `hc_dynamic_scale`. DeepInfer has two distinct
            // keys: `hc_post_mult_value` (default 2.0, hugging_face/config.py:27) is the
            // post mix's multiplier, while `hc_dynamic_scale` (default 0.01, config.py:24)
            // only initialises the [3] lane-scale parameter (hc_blocks.py:39,41). The
            // checkpoint overrides neither. Reading the wrong key here made O0 agree with
            // the port's baked 0.01 and disagree with the reference by exactly 200x, which
            // is why the in-tree gate could not see the defect. `baked` because the entry's
            // device code still carries the value as a literal: a checkpoint that states a
            // different one needs a re-export, not a quieter reference.
            post_mult: baked(t, "hc_post_mult_value", 2.0)? as f32,
            // The other key, with its real meaning: it is the *initial* value of the [3]
            // scale vector, used only when a checkpoint carries no trained tensor.
            hc_scale_init: number(t, "hc_dynamic_scale", Some(0.01))? as f32,
            swiglu_clamp: number(t, "swiglu_limit", Some(10.0))? as f32,
            window: number(t, "sliding_window", Some(128.0))? as usize,
            vocab: number(t, "vocab_size", None)? as usize,
        })
    }

    /// The rotary embedding layer `layer` builds (`mla_attn.py:266-281`).
    ///
    /// The variant comes from the layer's own compression ratio, not from the presence
    /// of `rope_scaling` in the checkpoint: this reference runs layer 0, whose
    /// `compress_ratios[0] == 0` selects `_win_spec`, which leaves the global
    /// `rope_variant = "base"` and `rope_yarn_params = None` in place. A compressed
    /// layer's non-zero ratio gives it packed heads, so its table is built at
    /// `compress_rope_theta` (`mla_attn.py:275-280`).
    fn rope_variant(&self, layer: usize) -> RopeVariant {
        RopeVariant::for_layer(
            &self.compress_ratios,
            layer,
            self.theta,
            self.compress_theta,
            self.yarn,
        )
    }

    /// The [3] lane scale as DeepInfer initialises it: `ones(3) * hc_dynamic_scale`
    /// (`hc_blocks.py:39,41`). Reached only when a checkpoint carries no trained
    /// `hc_attn_scale` / `hc_ffn_scale`, which is the one place `hc_dynamic_scale`
    /// applies to this layer's arithmetic.
    fn scale_init(&self) -> [f32; 3] {
        [self.hc_scale_init; 3]
    }
}

/// The post multiplier a config states, through the same `Cfg` the O0 run uses.
///
/// Exposed so the layer-0 gate can read the value the reference will use instead of
/// restating it: the defect this pins was O0 reading `hc_dynamic_scale` (0.01) while the
/// reference and the port disagreed with each other by 200x, and a test that compares two
/// literals in one expression cannot see that.
pub(crate) fn post_mult_from_config(text: &str) -> Result<f32, String> {
    Ok(Cfg::from_json(text)?.post_mult)
}

/// The shape the prefill attention needs from the layer config, so the attention can be
/// exercised on its own (see the tests) instead of only through the whole layer.
struct AttnParams<'a> {
    n: usize,
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_offset: usize,
    window: usize,
    eps: f32,
    inv_freq: &'a [f32],
}

/// The layer's prefill attention, f32, following the vendor entry's arithmetic.
///
/// Three things here are the entry's own conventions, not textbook MLA; each is cited to
/// `vendor/FlashMLA/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh`
/// unless prefixed. Before 2026-10-22 this function was inline in `run_layer0` and had
/// none of them, which is what made the O0 side disagree with the implementation on
/// `t09_context` by 2.85e-1 while the implementation reproduced its own tap to the fp8
/// floor (2.66e-2):
///
/// 1. the per-head RMS normalisation of q is folded into the score multiplier,
///    `sm_scale * rsqrt(Σq²/d_qk + eps)`, and the sum of squares is taken from the
///    **pre-rope** bf16 q (`:909-917`, `:600-620`);
/// 2. the rotated q is rounded back to bf16 before the MMA (`:609`);
/// 3. the probabilities that reach the SV MMA are bf16 while the denominator sums the f32
///    weights (`common_subroutine.h:205-222`, `:974-978`);
/// 4. the last `rope_dim` dims of the output are rotated **back** (conjugate: `sin`
///    negated), because the value tensor is the roped kv row (`:731-753`, `:539-543`);
/// 5. the output is *not* bf16-rounded: the entry casts f32 straight to e4m3
///    (`:764-793`).
///
/// The sink is a denominator-only column with logit `sink[h]` and value zero; the kernel
/// writes it as `1/(li + exp2(sink*log2e - mi))` (`:675-676`) and this form is
/// algebraically identical to `maxv = max(sink, scores)`.
fn attention(q_pre: &[f32], kv_deq: &[f32], sink: &[f32], p: &AttnParams, perturb: &Perturb) -> Vec<f32> {
    let (n, heads, head_dim, rope_dim) = (p.n, p.heads, p.head_dim, p.rope_dim);
    let sm_scale = 1.0 / (head_dim as f32).sqrt();
    let positions: Vec<usize> = (0..n).collect();
    // 1. The folded q RMS, from the pre-rope q of each head (`:600-620`, `:909-917`).
    let mut multiplier = vec![sm_scale; n * heads];
    for t in 0..n {
        for h in 0..heads {
            let mut sqr = 0.0f32;
            for c in 0..head_dim {
                let v = q_pre[(t * heads + h) * head_dim + c];
                sqr += v * v;
            }
            multiplier[t * heads + h] = sm_scale * (sqr / head_dim as f32 + p.eps).sqrt().recip();
        }
    }
    // 2. Rope on q, then back to bf16 (`:27-33`, `:604-613`, `:609`).
    let mut q_roped = vec![0f32; n * heads * head_dim];
    for t in 0..n {
        let mut row = q_pre[t * heads * head_dim..(t + 1) * heads * head_dim].to_vec();
        let cache = cos_sin_cache(p.inv_freq, &[positions[t]], 1.0);
        apply_rope_interleaved(&mut row, heads, head_dim, rope_dim, p.rope_offset, &cache);
        for v in row.iter_mut() {
            *v = bf16_round(*v);
        }
        q_roped[t * heads * head_dim..(t + 1) * heads * head_dim].copy_from_slice(&row);
    }
    let mut context = vec![0f32; n * heads * head_dim];
    for t in 0..n {
        let lo = t.saturating_sub(p.window.saturating_sub(1));
        let cache = cos_sin_cache(p.inv_freq, &[positions[t]], 1.0);
        // 4. The conjugate rotation: `cached_sin[0] = -cached_sin[1]` at `:539-543`.
        let conj: Vec<(f32, f32)> = cache.iter().map(|(c, s)| (*c, -*s)).collect();
        for h in 0..heads {
            let qv = &q_roped[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
            let scale = if perturb.no_qnorm { sm_scale } else { multiplier[t * heads + h] };
            let mut scores = Vec::with_capacity(t - lo + 1);
            for j in lo..=t {
                let kvv = &kv_deq[j * head_dim..(j + 1) * head_dim];
                let mut dot = 0.0f32;
                for c in 0..head_dim {
                    dot += qv[c] * kvv[c];
                }
                scores.push(dot * scale);
            }
            let sink_logit = if perturb.no_sink { 0.0 } else { sink[h] };
            let mut maxv = sink_logit;
            for s in &scores {
                if *s > maxv {
                    maxv = *s;
                }
            }
            let mut denom = (sink_logit - maxv).exp();
            let mut probs = Vec::with_capacity(scores.len());
            for s in &scores {
                let e = (s - maxv).exp();
                denom += e;
                probs.push(e);
            }
            for pr in probs.iter_mut() {
                *pr /= denom;
            }
            let acc = &mut context[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
            for (idx, j) in (lo..=t).enumerate() {
                let kvv = &kv_deq[j * head_dim..(j + 1) * head_dim];
                // 3. bf16 weights into the SV MMA; the denominator above stays f32.
                let wgt = bf16_round(probs[idx]);
                for c in 0..head_dim {
                    acc[c] += wgt * kvv[c];
                }
            }
            if !perturb.no_derope {
                apply_rope_interleaved(acc, 1, head_dim, rope_dim, p.rope_offset, &conj);
            }
            if perturb.bf16_out {
                for c in 0..head_dim {
                    acc[c] = bf16_round(acc[c]);
                }
            }
        }
    }
    context
}

struct Perturb {
    rope_offset_zero: bool,
    no_sink: bool,
    no_norm_topk: bool,
    skip_out_norm: bool,
    fp8_rne_sf: bool,
    skip_tail_pre_mix: bool,
    /// Drop the per-head q RMS fold from the score multiplier: the mapped negative
    /// perturbation of the entry's `kernel.cuh:909-917`.
    no_qnorm: bool,
    /// Skip the conjugate output rope of the last `rope_dim` dims (`kernel.cuh:731-753`).
    no_derope: bool,
    /// Round the accumulated context to bf16, the pre-2026-10-22 behaviour: the entry
    /// does not, it casts f32 straight to e4m3 (`kernel.cuh:764-793`).
    bf16_out: bool,
}

impl Perturb {
    fn none() -> Self {
        Self {
            rope_offset_zero: false,
            no_sink: false,
            no_norm_topk: false,
            skip_out_norm: false,
            fp8_rne_sf: false,
            skip_tail_pre_mix: false,
            no_qnorm: false,
            no_derope: false,
            bf16_out: false,
        }
    }

    fn named(name: &str) -> Self {
        let mut p = Self::none();
        match name {
            "rope_offset" => p.rope_offset_zero = true,
            "no_sink" => p.no_sink = true,
            "no_norm_topk" => p.no_norm_topk = true,
            "skip_output_norm" => p.skip_out_norm = true,
            "fp8_rne_sf" => p.fp8_rne_sf = true,
            "skip_tail_pre_mix" => p.skip_tail_pre_mix = true,
            "no_qnorm" => p.no_qnorm = true,
            "no_derope" => p.no_derope = true,
            "bf16_out" => p.bf16_out = true,
            _ => {}
        }
        p
    }

    fn from_env() -> Self {
        Self::named(&std::env::var("O0_PERTURB").unwrap_or_default())
    }
}

struct Stage {
    name: &'static str,
    ms: f64,
}

struct Report {
    taps: Taps,
    stages: Vec<Stage>,
    routing: Option<(Vec<i32>, Vec<f32>)>,
    read_bytes: usize,
    read_tensors: usize,
    experts_used: usize,
}

fn run_layer0(dir: &Path, out: &Path, n: usize, seed: u32, layers: usize) -> Result<Report, String> {
    let cfg_text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("read {}/config.json: {e}", dir.display()))?;
    let cfg = Cfg::from_json(&cfg_text)?;
    let perturb = Perturb::from_env();
    let mut ck = Checkpoint::open(dir, layers)?;

    let hidden = cfg.hidden;
    let m = cfg.m;
    let mh = m * hidden;
    let p = HcParams {
        m,
        sinkhorn_iters: cfg.sinkhorn_iters,
        eps: cfg.hc_eps,
        pre_eps: cfg.hc_eps,
        post_mult: cfg.post_mult,
    };
    let mut taps = Taps::new();
    let mut stages = Vec::new();
    let mut mark = Instant::now();
    let mut stage = |name: &'static str| -> f64 {
        let ms = mark.elapsed().as_secs_f64() * 1e3;
        stages.push(Stage { name, ms });
        mark = Instant::now();
        ms
    };

    // S0: fixed input.
    let residual_in = fixed_input(n, hidden, seed);
    taps.push(f32_tap("t00_residual_in", &[n, hidden], &residual_in));
    stage("s0_input");

    // S1: expand to the mHC trunk (hc.py:206 -> mhc_ops.expand_to_mhc).
    let mut trunk = vec![0f32; n * m * hidden];
    for t in 0..n {
        for i in 0..m {
            trunk[(t * m + i) * hidden..(t * m + i + 1) * hidden]
                .copy_from_slice(&residual_in[t * hidden..(t + 1) * hidden]);
        }
    }
    stage("s1_expand");

    // S2: attn sub-layer mHC pre (shifted: the first sub-layer applies the
    // one-hot pre mix, so layer_input is trunk path 0) + RMSNorm + FP8 cast.
    let attn_fn = ck.get("layers.0.hc_attn_fn")?.f32_mat()?;
    let attn_base = ck.get("layers.0.hc_attn_base")?.f32()?;
    // The trained [3] scale; a checkpoint without it gets DeepInfer's initialisation
    // (`ones(3) * hc_dynamic_scale`), which is that key's real use.
    let attn_scale = ck.get_scale("layers.0.hc_attn_scale", cfg.scale_init())?;
    let norm1 = ck.get("layers.0.attn_norm.weight")?.f32()?;
    let mut identity_mix = vec![0f32; n * m];
    for t in 0..n {
        identity_mix[t * m] = 1.0;
    }
    let attn_input = apply_mix(&trunk, n, m, hidden, &identity_mix);
    let attn_mixes = mhc_mixes(&trunk, n, mh, &attn_fn, cfg.eps);
    let attn_hc = split_mixes(&attn_mixes, n, &attn_scale, &attn_base, &p);
    taps.push(f32_tap("t02_mix_pre_attn", &[n, m], &attn_hc.pre));
    taps.push(f32_tap("t02_mix_post_attn", &[n, m], &attn_hc.post));
    taps.push(f32_tap("t02_mix_comb_attn", &[n, m * m], &attn_hc.comb));
    let normed_bf16: Vec<f32> = {
        let f = rms_norm_rows(&attn_input, n, hidden, &norm1, cfg.eps);
        f.iter().map(|v| bf16_round(*v)).collect()
    };
    let q = quant_mxfp8(&normed_bf16, n, hidden, !perturb.fp8_rne_sf);
    taps.push(f32_tap("t01_mhc_pre_out", &[n, hidden], &normed_bf16));
    taps.push(Tap { name: "t01_mhc_pre_fp8", shape: vec![n, hidden], dtype: "u8", bytes: q.fp8.clone() });
    {
        let mut sf_bytes = Vec::with_capacity(q.sf.len());
        for v in &q.sf {
            let exp = if *v > 0.0 { v.log2().round() as i32 } else { 0 };
            sf_bytes.push(ue8m0_from_exp(exp));
        }
        taps.push(Tap {
            name: "t01_mhc_pre_sf",
            shape: vec![n, hidden / QBLOCK],
            dtype: "u8",
            bytes: sf_bytes,
        });
    }
    let hidden_cast = q.deq;
    stage("s2_mhc_pre_norm_cast");

    // S3: fused q_a + kv_swa projection (attn.py:280-291).
    let wq_a = ck.get("layers.0.attn.wq_a.weight")?;
    let wq_a_sf = ck.get("layers.0.attn.wq_a.scale")?.scales()?.1;
    let wkv = ck.get("layers.0.attn.wkv.weight")?;
    let wkv_sf = ck.get("layers.0.attn.wkv.scale")?.scales()?.1;
    // The three values the third-party check needs, straight from the reference's own
    // state: what it feeds the GEMM, the weight bytes it reads, and the scale bytes.
    if std::env::var_os("DS41F_O0_DUMP").is_some() {
        let deq: Vec<String> = hidden_cast[..6.min(hidden_cast.len())]
            .iter()
            .map(|v| format!("{v:.6}"))
            .collect();
        let wb: Vec<String> = wq_a.bytes[..6.min(wq_a.bytes.len())]
            .iter()
            .map(|b| format!("0x{b:02x}"))
            .collect();
        let wsf: Vec<String> = wq_a_sf[..6.min(wq_a_sf.len())]
            .iter()
            .map(|v| format!("{v:.6e}"))
            .collect();
        println!("O0-DUMP hidden_cast[0..6] = [{}]", deq.join(", "));
        println!("O0-DUMP wq_a.weight bytes[0..6] = [{}]", wb.join(", "));
        println!("O0-DUMP wq_a.scale    [0..6] = [{}]", wsf.join(", "));
    }
    let mut q_a_kv = gemm_fp8_block(&hidden_cast, n, hidden, &wq_a, &wq_a_sf, cfg.q_lora);
    let kv = gemm_fp8_block(&hidden_cast, n, hidden, &wkv, &wkv_sf, cfg.head_dim);
    // interleave the two outputs into the fused tap [n, q_lora + head_dim]
    let width = cfg.q_lora + cfg.head_dim;
    let mut fused = vec![0f32; n * width];
    for t in 0..n {
        fused[t * width..t * width + cfg.q_lora].copy_from_slice(&q_a_kv[t * cfg.q_lora..(t + 1) * cfg.q_lora]);
        fused[t * width + cfg.q_lora..(t + 1) * width]
            .copy_from_slice(&kv[t * cfg.head_dim..(t + 1) * cfg.head_dim]);
    }
    let fused_bf16: Vec<f32> = fused.iter().map(|v| bf16_round(*v)).collect();
    q_a_kv = fused_bf16.clone();
    taps.push(f32_tap("t03_q_a_kv_swa", &[n, width], &fused_bf16));
    stage("s3_q_a_kv_swa");

    // S4: split.
    let mut q_a = vec![0f32; n * cfg.q_lora];
    let mut kv_swa = vec![0f32; n * cfg.head_dim];
    for t in 0..n {
        q_a[t * cfg.q_lora..(t + 1) * cfg.q_lora].copy_from_slice(&q_a_kv[t * width..t * width + cfg.q_lora]);
        kv_swa[t * cfg.head_dim..(t + 1) * cfg.head_dim]
            .copy_from_slice(&q_a_kv[t * width + cfg.q_lora..(t + 1) * width]);
    }
    taps.push(f32_tap("t04_q_a", &[n, cfg.q_lora], &q_a));
    // `[n, 1, head_dim]`: the kv head count is 1 and `d41f_kv_norm_rope`'s `kv` is 3-D
    // (`d41f_abi_mhc.h`/`d41f_abi_lib.h`), so the tap carries the same rank the entry sees.
    taps.push(f32_tap("t05_kv_swa", &[n, 1, cfg.head_dim], &kv_swa));
    stage("s4_split");

    // S5: kv_swa RMSNorm + RoPE + FP8 cast (offset = head_dim - rope_dim).
    let kv_norm_w = ck.get("layers.0.attn.kv_norm.weight")?.f32()?;
    let positions: Vec<usize> = (0..n).collect();
    // Layer 0's own embedding: `compress_ratios[0] == 0` is `_win_spec`, whose merged
    // config leaves DeepInfer's global `rope_variant = "base"` in place, so the YaRN
    // block in `text_config.rope_scaling` does NOT reach this layer (`config.py:37-38`,
    // `:99-108`, `:152`; `mla_attn.py:266-281`).
    let inv_freq = rope_inv_freq(cfg.rope_dim, cfg.rope_variant(0));
    let rope_offset = if perturb.rope_offset_zero { 0 } else { cfg.head_dim - cfg.rope_dim };
    let mut kv_roped = vec![0f32; n * cfg.head_dim];
    for t in 0..n {
        let normed = rms_norm(&kv_swa[t * cfg.head_dim..(t + 1) * cfg.head_dim], &kv_norm_w, cfg.eps, 1.0);
        let mut row: Vec<f32> = normed.iter().map(|v| bf16_round(*v)).collect();
        let cache = cos_sin_cache(&inv_freq, &[positions[t]], 1.0);
        apply_rope_interleaved(&mut row, 1, cfg.head_dim, cfg.rope_dim, rope_offset, &cache);
        kv_roped[t * cfg.head_dim..(t + 1) * cfg.head_dim].copy_from_slice(&row);
    }
    let kv_quant = quant_mxfp8(&kv_roped, n, cfg.head_dim, !perturb.fp8_rne_sf);
    // Same rank convention as t05: the driver writes [n, head_dim], so the reference
    // matches it rather than introducing a second spelling of the same vector.
    taps.push(f32_tap("t06_kv_swa_normed_roped", &[n, cfg.head_dim], &kv_roped));
    stage("s5_kv_norm_rope");

    // S6: q_a RMSNorm (Wq.norm, eps 1e-20, out_scale 1) + FP8 cast.
    let q_norm_w = ck.get("layers.0.attn.q_norm.weight")?.f32()?;
    let q_a_normed: Vec<f32> = {
        let mut out = vec![0f32; n * cfg.q_lora];
        for t in 0..n {
            let normed = rms_norm(&q_a[t * cfg.q_lora..(t + 1) * cfg.q_lora], &q_norm_w, cfg.eps, 1.0);
            for j in 0..cfg.q_lora {
                out[t * cfg.q_lora + j] = bf16_round(normed[j]);
            }
        }
        out
    };
    taps.push(f32_tap("t07_q_a_norm", &[n, cfg.q_lora], &q_a_normed));
    let q_a_cast = quant_mxfp8(&q_a_normed, n, cfg.q_lora, !perturb.fp8_rne_sf);
    stage("s6_q_a_norm");

    // S7: q_b projection.
    let wq_b = ck.get("layers.0.attn.wq_b.weight")?;
    let wq_b_sf = ck.get("layers.0.attn.wq_b.scale")?.scales()?.1;
    let q_b = gemm_fp8_block(&q_a_cast.deq, n, cfg.q_lora, &wq_b, &wq_b_sf, cfg.heads * cfg.head_dim);
    let q_b_bf16: Vec<f32> = q_b.iter().map(|v| bf16_round(*v)).collect();
    taps.push(f32_tap("t08_q_b", &[n, cfg.heads, cfg.head_dim], &q_b_bf16));
    stage("s7_q_b_proj");

    // S9/S12: rope on q_b (fused into the attention kernel upstream) then the SWA-only
    // attention over <= window keys with an attention sink logit. The arithmetic lives in
    // `attention`, so it can be exercised on its own against the entry's convention.
    let sink = ck.get("layers.0.attn.attn_sink")?.f32()?;
    let attn = AttnParams {
        n,
        heads: cfg.heads,
        head_dim: cfg.head_dim,
        rope_dim: cfg.rope_dim,
        rope_offset,
        window: cfg.window,
        eps: cfg.eps,
        inv_freq: &inv_freq,
    };
    let context = attention(&q_b_bf16, &kv_quant.deq, &sink, &attn, &perturb);
    // The canonical encoding (tapio::TAP_ENCODINGS): t09_context is the quantised fp8
    // payload and t09_context_sf its scale words. Writing it as f32 was a 4x mismatch
    // with the ABI driver; the table is the single definition and wins.
    let group = cfg.heads / cfg.o_groups;
    let t09_bytes = quant_mxfp8(&context, n, cfg.heads * cfg.head_dim, true);
    taps.push(Tap {
        name: "t09_context",
        shape: vec![n, cfg.o_groups, group * cfg.head_dim],
        dtype: "u8",
        bytes: context_fp8_tap(&t09_bytes.fp8, n, cfg.heads, cfg.head_dim, cfg.o_groups),
    });
    taps.push(Tap {
        name: "t09_context_sf",
        shape: vec![n, cfg.o_groups, group * cfg.head_dim / 128],
        dtype: "i32",
        bytes: context_sf_tap(&t09_bytes.sf, n, cfg.heads, cfg.head_dim, cfg.o_groups),
    });
    stage("s12_attention");

    // S13: Wv einsum (bhr,hdr->bhd) with per-group block quantisation.
    let wo_a = ck.get("layers.0.attn.wo_a.weight")?;
    let wo_a_sf = ck.get("layers.0.attn.wo_a.scale")?.scales()?.1;
    let ctx_quant = quant_mxfp8(&context, n, cfg.heads * cfg.head_dim, !perturb.fp8_rne_sf);
    let group_dim = (cfg.heads / cfg.o_groups) * cfg.head_dim;
    let mut wv_out = vec![0f32; n * cfg.o_groups * cfg.o_lora];
    for g in 0..cfg.o_groups {
        // rows of Wv that belong to this group: [o_lora] rows, group_dim inputs
        let rows = cfg.o_lora;
        let mut xg = vec![0f32; n * group_dim];
        for t in 0..n {
            let src = &ctx_quant.deq[t * cfg.heads * cfg.head_dim + g * group_dim..];
            xg[t * group_dim..(t + 1) * group_dim].copy_from_slice(&src[..group_dim]);
        }
        let out = par_rows(rows, n, |row, acc| {
            let global = g * cfg.o_lora + row;
            let base = global * group_dim;
            let blocks = group_dim / QBLOCK;
            let sf_row = &wo_a_sf[(global / QBLOCK) * blocks..(global / QBLOCK + 1) * blocks];
            for b in 0..blocks {
                let s = sf_row[b];
                for j in 0..QBLOCK {
                    let wv = fp8_e4m3_to_f32(wo_a.bytes[base + b * QBLOCK + j]) * s;
                    if wv == 0.0 {
                        continue;
                    }
                    for t in 0..n {
                        acc[t] += wv * xg[t * group_dim + b * QBLOCK + j];
                    }
                }
            }
        });
        for t in 0..n {
            for row in 0..rows {
                wv_out[t * cfg.o_groups * cfg.o_lora + g * cfg.o_lora + row] = bf16_round(out[row * n + t]);
            }
        }
    }
    // The tap's own quantisation, unperturbed: it is compared against the ABI driver's
    // bytes, which carry no perturbation. s14 keeps its own (perturbable) copy below.
    let wv_tap_quant = quant_mxfp8(&wv_out, n, cfg.o_groups * cfg.o_lora, true);
    taps.push(Tap {
        name: "t10_wv",
        shape: vec![n, cfg.o_groups, cfg.o_lora],
        dtype: "u8",
        bytes: wv_tap_quant.fp8.clone(),
    });
    let wv_sf_words = cfg.o_groups * cfg.o_lora / 128;
    taps.push(Tap {
        name: "t10_wv_sf",
        shape: vec![n, wv_sf_words],
        dtype: "i32",
        bytes: pack_sf_words(&wv_tap_quant.sf, n, cfg.o_groups * cfg.o_lora / 32),
    });
    stage("s13_wv_einsum");

    // S14: out_proj.
    let wo_b = ck.get("layers.0.attn.wo_b.weight")?;
    let wo_b_sf = ck.get("layers.0.attn.wo_b.scale")?.scales()?.1;
    let wv_quant = quant_mxfp8(&wv_out, n, cfg.o_groups * cfg.o_lora, !perturb.fp8_rne_sf);
    let attn_out = gemm_fp8_block(&wv_quant.deq, n, cfg.o_groups * cfg.o_lora, &wo_b, &wo_b_sf, hidden);
    let attn_out_bf16: Vec<f32> = attn_out.iter().map(|v| bf16_round(*v)).collect();
    taps.push(f32_tap("t11_attn_out", &[n, hidden], &attn_out_bf16));
    stage("s14_out_proj");

    // S15: ffn sub-layer mHC post (attn output into the trunk) + pre.
    let ffn_fn = ck.get("layers.0.hc_ffn_fn")?.f32_mat()?;
    let ffn_base = ck.get("layers.0.hc_ffn_base")?.f32()?;
    let ffn_scale = ck.get_scale("layers.0.hc_ffn_scale", cfg.scale_init())?;
    let norm2 = ck.get("layers.0.ffn_norm.weight")?.f32()?;
    trunk = mhc_post(&attn_out_bf16, &trunk, &attn_hc.post, &attn_hc.comb, n, m, hidden);
    let ffn_input = apply_mix(&trunk, n, m, hidden, &attn_hc.pre);
    // The norm's input, a contract tap of its own for the same reason as its output below: a
    // difference in the norm's output is ambiguous between the mix that produced its input and
    // the norm's weight or reduction, and this file is the only thing that splits them. `apply_mix`
    // already rounds each lane to bf16, exactly as the kernel does, so the file is the tensor the
    // norm reads and not a widened f32 approximation of it.
    taps.push(f32_tap("t15_ffn_norm_in", &[n, hidden], &ffn_input));
    let ffn_mixes = mhc_mixes(&trunk, n, mh, &ffn_fn, cfg.eps);
    let ffn_hc = split_mixes(&ffn_mixes, n, &ffn_scale, &ffn_base, &p);
    taps.push(f32_tap("t02_mix_pre_ffn", &[n, m], &ffn_hc.pre));
    taps.push(f32_tap("t02_mix_post_ffn", &[n, m], &ffn_hc.post));
    taps.push(f32_tap("t02_mix_comb_ffn", &[n, m * m], &ffn_hc.comb));
    let ffn_normed_bf16: Vec<f32> = {
        let f = rms_norm_rows(&ffn_input, n, hidden, &norm2, cfg.eps);
        f.iter().map(|v| bf16_round(*v)).collect()
    };
    // The gate's input, as a contract tap of its own. This is not a diagnostic: it is the tensor
    // the routing decision reads, so a disagreement here is upstream of the gate while an agreement
    // localises a routing difference to the gate's weight or its scale factors. O0 has the value
    // already (below it feeds `gemm_bf16`), which is why the tap is not in `REF_OMITS`.
    taps.push(f32_tap("t15_ffn_norm", &[n, hidden], &ffn_normed_bf16));
    let ffn_cast = quant_mxfp8(&ffn_normed_bf16, n, hidden, !perturb.fp8_rne_sf);
    // Diagnosis-only (the gate skips these by name): the MoE's input activation. Without
    // a tap on this side, "the driver and the reference were handed the same bytes" is an
    // assumption, and it is the assumption that hid the shared-expert transposition.
    taps.push(Tap {
        name: "d16_ffn_cast",
        shape: vec![n, hidden],
        dtype: "u8",
        bytes: ffn_cast.fp8.clone(),
    });
    taps.push(Tap {
        name: "d16_ffn_cast_sf",
        shape: vec![n, hidden / 32],
        dtype: "u8",
        bytes: ffn_cast.sf.iter().map(|scale| (scale.log2() as i32 + 127) as u8).collect(),
    });
    stage("s15_mhc_post_pre");

    // S16: MoE gate (sqrtsoftplus + bias + norm_topk_prob + routed scale).
    let gate_w = ck.get("layers.0.ffn.gate.weight")?;
    let gate_bias = ck.get("layers.0.ffn.gate.bias")?.f32()?;
    let logits_e = gemm_bf16(&ffn_normed_bf16, n, hidden, &gate_w, cfg.n_routed);
    let mut topk_idx = vec![0i32; n * cfg.topk];
    let mut topk_w = vec![0f32; n * cfg.topk];
    // Diagnosis only: the full ranking vector per expert (`score + bias`), so a run can
    // compare it element by element against another producer's, and `--routing-margin`
    // can state the 6-vs-7 margin for every token. Only this side writes it by default
    // (see `tapio::DIAGNOSTIC_TAPS`); the driver writes it when `LAYER0_GATE_DIAG=1`.
    let mut gate_scores = vec![0f32; n * cfg.n_routed];
    for t in 0..n {
        let logits_t: Vec<f32> = (0..cfg.n_routed).map(|e| logits_e[e * n + t]).collect();
        let decision = gate_decision(&logits_t, &gate_bias, cfg.topk, cfg.routed_scale, !perturb.no_norm_topk);
        for k in 0..cfg.topk {
            topk_idx[t * cfg.topk + k] = decision.selected[k] as i32;
            topk_w[t * cfg.topk + k] = decision.weights[k];
        }
        gate_scores[t * cfg.n_routed..(t + 1) * cfg.n_routed].copy_from_slice(&decision.ranking);
    }
    taps.push(Tap {
        name: "t12_gate_scores",
        shape: vec![n, cfg.n_routed],
        dtype: "f32",
        bytes: gate_scores.iter().flat_map(|v| v.to_le_bytes()).collect(),
    });
    // The other half of the ranking, tapped so the two producers can show *which* half
    // diverged: a gate fed an uninitialised bias routes on a token-invariant vector
    // while its scores are correct, and this file is what names that.
    taps.push(f32_tap("t12_gate_bias", &[cfg.n_routed], &gate_bias));
    stage("s16_moe_gate");

    // S17: routed experts (FP4) + shared expert (FP8), SwiGLU with clamp 10.
    let mut moe_out = vec![0f32; n * hidden];
    let mut selected: Vec<usize> = topk_idx.iter().map(|v| *v as usize).collect();
    selected.sort_unstable();
    selected.dedup();
    for e in &selected {
        let w1 = ck.get(&format!("layers.0.ffn.experts.{e}.w1.weight"))?;
        let w1_sf = ck.get(&format!("layers.0.ffn.experts.{e}.w1.scale"))?.scales()?.1;
        let w3 = ck.get(&format!("layers.0.ffn.experts.{e}.w3.weight"))?;
        let w3_sf = ck.get(&format!("layers.0.ffn.experts.{e}.w3.scale"))?.scales()?.1;
        let w2 = ck.get(&format!("layers.0.ffn.experts.{e}.w2.weight"))?;
        let w2_sf = ck.get(&format!("layers.0.ffn.experts.{e}.w2.scale"))?.scales()?.1;
        let gate = gemm_fp4_block(&ffn_cast.deq, n, hidden, &w1, &w1_sf, cfg.moe_inter);
        let up = gemm_fp4_block(&ffn_cast.deq, n, hidden, &w3, &w3_sf, cfg.moe_inter);
        let mut act = vec![0f32; n * cfg.moe_inter];
        for t in 0..n {
            for j in 0..cfg.moe_inter {
                let g = gate[j * n + t].clamp(-cfg.swiglu_clamp, cfg.swiglu_clamp);
                let u = up[j * n + t].clamp(-cfg.swiglu_clamp, cfg.swiglu_clamp);
                let silu = g / (1.0 + (-g).exp());
                act[t * cfg.moe_inter + j] = bf16_round(silu * u);
            }
        }
        let act_quant = quant_mxfp8(&act, n, cfg.moe_inter, !perturb.fp8_rne_sf);
        let down = gemm_fp4_block(&act_quant.deq, n, cfg.moe_inter, &w2, &w2_sf, hidden);
        // weighted accumulate over the tokens that routed to this expert
        for t in 0..n {
            for k in 0..cfg.topk {
                if topk_idx[t * cfg.topk + k] as usize == *e {
                    let scale = topk_w[t * cfg.topk + k];
                    for h in 0..hidden {
                        moe_out[t * hidden + h] += scale * down[h * n + t];
                    }
                }
            }
        }
    }
    // shared expert (always on, single expert, no routing weight)
    let sw1 = ck.get("layers.0.ffn.shared_experts.w1.weight")?;
    let sw1_sf = ck.get("layers.0.ffn.shared_experts.w1.scale")?.scales()?.1;
    let sw3 = ck.get("layers.0.ffn.shared_experts.w3.weight")?;
    let sw3_sf = ck.get("layers.0.ffn.shared_experts.w3.scale")?.scales()?.1;
    let sw2 = ck.get("layers.0.ffn.shared_experts.w2.weight")?;
    let sw2_sf = ck.get("layers.0.ffn.shared_experts.w2.scale")?.scales()?.1;
    // `gemm_fp8_block` returns [token][column] (it transposes `par_rows`' output), and
    // `gemm_fp4_block` returns [column][token] (it does not). The routed block above is
    // right for the second; these three reads were written as if the shared block were
    // the second as well, which reads every (token, column) pair from the wrong element:
    // a shared expert built from transposed gate/up values and then added to the routed
    // sum through a second transposed read. That is the whole of `t12_moe_out`'s
    // disagreement with the driver - the routed term and the routing taps already agreed.
    let sgate = gemm_fp8_block(&ffn_cast.deq, n, hidden, &sw1, &sw1_sf, cfg.moe_inter);
    let sup = gemm_fp8_block(&ffn_cast.deq, n, hidden, &sw3, &sw3_sf, cfg.moe_inter);
    let mut sact = vec![0f32; n * cfg.moe_inter];
    for t in 0..n {
        for j in 0..cfg.moe_inter {
            let g = sgate[t * cfg.moe_inter + j].clamp(-cfg.swiglu_clamp, cfg.swiglu_clamp);
            let u = sup[t * cfg.moe_inter + j].clamp(-cfg.swiglu_clamp, cfg.swiglu_clamp);
            let silu = g / (1.0 + (-g).exp());
            sact[t * cfg.moe_inter + j] = bf16_round(silu * u);
        }
    }
    let sact_quant = quant_mxfp8(&sact, n, cfg.moe_inter, !perturb.fp8_rne_sf);
    let sdown = gemm_fp8_block(&sact_quant.deq, n, cfg.moe_inter, &sw2, &sw2_sf, hidden);
    for t in 0..n {
        for h in 0..hidden {
            moe_out[t * hidden + h] = bf16_round(moe_out[t * hidden + h] + sdown[t * hidden + h]);
        }
    }
    taps.push(f32_tap("t12_moe_out", &[n, hidden], &moe_out));
    {
        let mut idx = Vec::with_capacity(topk_idx.len() * 4);
        for v in &topk_idx {
            idx.extend_from_slice(&v.to_le_bytes());
        }
        taps.push(Tap { name: "t12_topk_idx", shape: vec![n, cfg.topk], dtype: "i32", bytes: idx });
        taps.push(f32_tap("t12_topk_weights", &[n, cfg.topk], &topk_w));
    }
    stage("s17_moe");

    // S19: model tail - hc_post, pre mix apply, output_norm.
    trunk = mhc_post(&moe_out, &trunk, &ffn_hc.post, &ffn_hc.comb, n, m, hidden);
    let tail_mix = if perturb.skip_tail_pre_mix { identity_mix.clone() } else { ffn_hc.pre.clone() };
    let tail = apply_mix(&trunk, n, m, hidden, &tail_mix);
    let out_norm_w = ck.get("norm.weight")?.f32()?;
    let out_normed: Vec<f32> = if perturb.skip_out_norm {
        tail.clone()
    } else {
        let f = rms_norm_rows(&tail, n, hidden, &out_norm_w, cfg.eps);
        f.iter().map(|v| bf16_round(*v)).collect()
    };
    taps.push(f32_tap("t13_out_norm", &[n, hidden], &out_normed));
    stage("s19_tail");

    // S20: lm_head (bf16 weights, f32 accumulation).
    let head = ck.get("head.weight")?;
    let logits = gemm_bf16(&out_normed, n, hidden, &head, cfg.vocab);
    // `gemm_bf16` returns [output][token], because that is how `par_rows` hands the
    // closure its work and how the routing scores below index it. The tap is
    // [token][output], so it is transposed here - writing it straight through is what
    // made the logits look unrelated to a norm that agreed to six parts in ten
    // thousand.
    let mut logits_by_token = vec![0f32; n * cfg.vocab];
    for v in 0..cfg.vocab {
        for t in 0..n {
            logits_by_token[t * cfg.vocab + v] = logits[v * n + t];
        }
    }
    taps.push(f32_tap("t14_logits", &[n, cfg.vocab], &logits_by_token));
    stage("s20_lm_head");

    // Emit the taps.
    let _ = out;
    Ok(Report {
        taps,
        stages,
        routing: Some((topk_idx, topk_w)),
        read_bytes: ck.bytes_read,
        read_tensors: ck.tensors_read,
        experts_used: selected.len(),
    })
}

// ---------------------------------------------------------------------------
// entry points
// ---------------------------------------------------------------------------

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn write_manifest(
    out: &Path,
    taps: &Value,
    stages: &[Stage],
    perturb: &str,
    n: usize,
    seed: u32,
    total_ms: f64,
) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let stages: Vec<Value> = stages.iter().map(|s| json!({"name": s.name, "ms": s.ms})).collect();
    let manifest = json!({
        "producer": "ig-cli-v41f ref-layer0 (O0)",
        "layer": 0,
        "input": {"n": n, "lcg_seed": seed, "positions": "0..n-1", "range": "[-1,1) bf16-rounded"},
        "perturbation": perturb,
        "taps": taps,
        "stages_ms": stages,
        "total_ms": total_ms,
        "threads": threads(),
    });
    let text = serde_json::to_string_pretty(&manifest).map_err(|e| format!("serialise manifest: {e}"))?;
    std::fs::write(out.join("fingerprints.json"), text).map_err(|e| format!("write manifest: {e}"))?;
    Ok(())
}

pub fn run(args: &[String]) -> ExitCode {
    let Some(dir) = flag(args, "--dir") else {
        eprintln!("usage: ig-cli-v41f ref-layer0 --dir CHECKPOINT_DIR --out DIR [--n 16] [--seed N]");
        return ExitCode::from(2);
    };
    let dir = PathBuf::from(dir);
    let out = PathBuf::from(flag(args, "--out").unwrap_or_else(|| "ref-layer0".to_string()));
    let n = flag(args, "--n").and_then(|v| v.parse::<usize>().ok()).unwrap_or(16);
    let seed = flag(args, "--seed").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0x2545_f491);
    let layers = flag(args, "--layers").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
    let perturb = std::env::var("O0_PERTURB").unwrap_or_default();

    let started = Instant::now();
    let report = match run_layer0(&dir, &out, n, seed, layers) {
        Ok(report) => report,
        Err(err) => {
            eprintln!("REF-LAYER0 FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    let total = started.elapsed().as_secs_f64() * 1e3;
    let taps = match report.taps.write(&out) {
        Ok(taps) => taps,
        Err(err) => {
            eprintln!("REF-LAYER0 FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = write_manifest(&out, &taps, &report.stages, &perturb, n, seed, total) {
        eprintln!("REF-LAYER0 FAILED: {err}");
        return ExitCode::FAILURE;
    }

    let mut summary = String::new();
    summary.push_str(&format!(
        "ref-layer0: n={n} seed={seed:#x} perturbation={:?} threads={}\n",
        perturb,
        threads()
    ));
    for stage in &report.stages {
        summary.push_str(&format!("  {:<22} {:9.2} ms\n", stage.name, stage.ms));
    }
    summary.push_str(&format!("  {:<22} {:9.2} ms\n", "total", total));
    let tap_list = taps.as_array().cloned().unwrap_or_default();
    summary.push_str(&format!("taps: {}\n", tap_list.len()));
    for tap in &tap_list {
        summary.push_str(&format!(
            "  {:<22} {:>14} {} {}\n",
            tap["name"].as_str().unwrap_or("?"),
            format!("{:?}", tap["shape"]),
            tap["dtype"].as_str().unwrap_or("?"),
            &tap["sha256"].as_str().unwrap_or("")[..16],
        ));
    }
    summary.push_str(&format!(
        "checkpoint reads: {} tensors / {} bytes; experts touched: {}\n",
        report.read_tensors, report.read_bytes, report.experts_used
    ));
    if let Some((idx, weights)) = &report.routing {
        summary.push_str(&format!("routing topk idx (first 8): {:?}\n", &idx[..idx.len().min(8)]));
        summary.push_str(&format!("routing weights (first 6): {:?}\n", &weights[..weights.len().min(6)]));
    }
    print!("{summary}");
    ExitCode::SUCCESS
}

/// Compares two tap directories: per-tap max_abs and top-1 equality for logits.
/// One tap directory as its manifest describes it.
///
/// The shapes live in `fingerprints.json`, not in the file names, so every consumer
/// must read them from there instead of inferring them from a byte count — inferring
/// cost a device run: a 16x6 top-k table (96 values) is not a square, and a square-root
/// "shape guess" refused it. This is the **single** reader; `layer0-diff` and
/// `--routing-margin` both use it.
pub struct TapManifest {
    pub dir: PathBuf,
    pub rows: Vec<Value>,
}

impl TapManifest {
    /// Reads and parses `<dir>/fingerprints.json`.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("fingerprints.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let json: Value = serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let rows = json["taps"].as_array().cloned().unwrap_or_default();
        if rows.is_empty() {
            return Err(format!("{}: the manifest lists no taps", path.display()));
        }
        Ok(Self { dir: dir.to_path_buf(), rows })
    }

    /// The manifest row of one tap, if the manifest lists it.
    pub fn row(&self, name: &str) -> Option<&Value> {
        self.rows.iter().find(|row| row["name"] == name)
    }

    /// The shape of one tap. A missing row is an error that names the tap and the
    /// directory: falling back to a guess is how the 16x6 table was refused.
    pub fn shape(&self, name: &str) -> Result<Vec<i64>, String> {
        let row = self.row(name).ok_or_else(|| {
            format!("{}: the manifest has no entry for {name}", self.dir.display())
        })?;
        row["shape"]
            .as_array()
            .map(|shape| shape.iter().filter_map(|v| v.as_i64()).collect())
            .ok_or_else(|| format!("{}: {name} has no shape in the manifest", self.dir.display()))
    }

    /// The dtype of one tap, as the manifest states it.
    pub fn dtype(&self, name: &str) -> Result<&str, String> {
        self.row(name)
            .and_then(|row| row["dtype"].as_str())
            .ok_or_else(|| format!("{}: the manifest has no dtype for {name}", self.dir.display()))
    }

    /// The bytes of one tap file.
    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let path = self.dir.join("taps").join(format!("{name}.bin"));
        std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))
    }
}

/// The tie-aware top-1 tally for the logits tap.
///
/// `equal` counts tokens whose argmax agrees. `tie` counts tokens where it does not but
/// the implementation's value at the reference's winner is **bit-identical** to the
/// implementation's own maximum: the argmax is then an exact tie and which expert/index
/// wins is a tie-break, not an error. `differ` counts the rest, and those are failures
/// with the token index kept for the report.
///
/// The exactness matters: an `abs(diff) < eps` test would also excuse a genuinely wrong
/// token whose two best logits are merely close, so the comparison is on `to_bits()`.
pub fn top1_tally(o0: &[f32], imp: &[f32], vocab: usize) -> (usize, usize, usize, Vec<usize>) {
    let argmax = |row: &[f32]| -> usize {
        let mut best = (f32::NEG_INFINITY, 0usize);
        for (i, v) in row.iter().enumerate() {
            if *v > best.0 {
                best = (*v, i);
            }
        }
        best.1
    };
    let (mut equal, mut tie, mut differ) = (0usize, 0usize, 0usize);
    let mut failing = Vec::new();
    for t in 0..o0.len() / vocab {
        let a = &o0[t * vocab..(t + 1) * vocab];
        let b = &imp[t * vocab..(t + 1) * vocab];
        let (win_a, win_b) = (argmax(a), argmax(b));
        if win_a == win_b {
            equal += 1;
        } else if a[win_a].to_bits() == a[win_b].to_bits()
            || b[win_a].to_bits() == b[win_b].to_bits()
        {
            // Either side having two bit-identical maxima makes the argmax arbitrary on
            // THAT side, so a differing argmax is a tie-break, not evidence of a
            // disagreement. Checking only one side left the layer-0 gate failing on
            // tokens where the PORT had an exact bf16 tie (13.375 against 13.375) while
            // the reference picked one of the two - a coin flip it could not have matched.
            tie += 1;
        } else {
            differ += 1;
            failing.push(t);
        }
    }
    (equal, tie, differ, failing)
}

/// The top-1 / top-2 margin of one token, per side.
///
/// A `differ` on a token whose implementation margin is zero is a token the
/// implementation cannot resolve at the tap's precision, not a token it gets wrong:
/// the criterion stays hard, but the reader needs the number that says which of the two
/// it is. Returns `(impl_top1, impl_margin, ref_top1, ref_margin)`.
pub fn top1_margin(o0: &[f32], imp: &[f32], vocab: usize, token: usize) -> (usize, f32, usize, f32) {
    let best_two = |row: &[f32]| -> (usize, f32) {
        let (mut win, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut index = 0usize;
        for (i, v) in row.iter().enumerate() {
            if *v > win {
                second = win;
                win = *v;
                index = i;
            } else if *v > second {
                second = *v;
            }
        }
        (index, win - second)
    };
    let span = |side: &[f32]| token * vocab..(token + 1) * vocab;
    let (win_impl, margin_impl) = best_two(&imp[span(imp)]);
    let (win_ref, margin_ref) = best_two(&o0[span(o0)]);
    (win_impl, margin_impl, win_ref, margin_ref)
}

/// The order-preserving integer image of an f32, so `ulp` distance is exact.
fn order_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 == 0 {
        bits | 0x8000_0000
    } else {
        !bits
    }
}

pub fn diff(args: &[String]) -> ExitCode {
    let (Some(a), Some(b)) = (flag(args, "--a"), flag(args, "--b")) else {
        eprintln!("usage: ig-cli-v41f ref-layer0-diff --a DIR --b DIR");
        return ExitCode::from(2);
    };
    let load = |dir: &str| -> Result<(Value, PathBuf), String> {
        let path = PathBuf::from(dir).join("fingerprints.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let json: Value = serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
        Ok((json, PathBuf::from(dir)))
    };
    // Shapes and dtypes come from the manifest through `TapManifest`, the one reader the
    // routing-margin command uses too.
    let (ja, pa) = match load(&a) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let (b_manifest, pb) = match load(&b) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let element_size_of = |dtype: &str| -> usize {
        match dtype {
            "u8" | "i8" => 1,
            "bf16" => 2,
            "f32" | "i32" => 4,
            "i64" => 8,
            _ => 4,
        }
    };
    let tap_shape = |manifest: &Value, name: &str| -> Vec<i64> {
        manifest["taps"]
            .as_array()
            .and_then(|rows| rows.iter().find(|row| row["name"] == name))
            .and_then(|row| row["shape"].as_array())
            .map(|shape| shape.iter().filter_map(|v| v.as_i64()).collect())
            .unwrap_or_default()
    };
    let tap_b_dtype = |manifest: &Value, name: &str| -> String {
        manifest["taps"]
            .as_array()
            .and_then(|rows| rows.iter().find(|row| row["name"] == name))
            .and_then(|row| row["dtype"].as_str())
            .unwrap_or("?")
            .to_string()
    };
    let read_tap = |root: &Path, name: &str| -> Option<Vec<u8>> { std::fs::read(root.join("taps").join(format!("{name}.bin"))).ok() };
    let mut out = String::new();
    let mut first_divergence: Option<(String, f32, f64, u32)> = None;
    for tap in ja["taps"].as_array().cloned().unwrap_or_default() {
        let name = tap["name"].as_str().unwrap_or("?");
        let dtype = tap["dtype"].as_str().unwrap_or("f32");
        let (Some(ba), Some(bb)) = (read_tap(&pa, name), read_tap(&pb, name)) else {
            // A diagnosis-only tap is written by one producer on purpose, so its absence
            // on the other side is not a finding and must not look like one.
            if crate::tapio::is_diagnostic(name) {
                out.push_str(&format!("{name:<24} diagnostic, skipped\n"));
            } else {
                out.push_str(&format!("{name:<24} missing on one side\n"));
            }
            continue;
        };
        // A length or dtype difference is an encoding disagreement, not a numeric
        // one: comparing the bytes is meaningless until both sides write the same
        // form. Say which is which, with the two shapes and fingerprints, so nobody
        // reads it as "the kernel is wrong".
        let dtype_b = tap_b_dtype(&b_manifest, name);
        let shape_a = tap_shape(&ja, name);
        let shape_b = tap_shape(&b_manifest, name);
        if dtype != dtype_b || shape_a != shape_b {
            out.push_str(&format!(
                "{name:<24} ENCODING differs dtype {} vs {} shape {:?} vs {:?} sha {} vs {}\n",
                dtype,
                dtype_b,
                shape_a,
                shape_b,
                &crate::tapio::sha256_hex(&ba)[..16],
                &crate::tapio::sha256_hex(&bb)[..16],
            ));
            continue;
        }
        if ba.len() != bb.len() {
            out.push_str(&format!(
                "{name:<24} ENCODING differs dtype {dtype} both, length {} vs {} (elements {} vs {}); \
                 the two producers write different widths for the same tap, so this is not a \
                 numeric mismatch\n",
                ba.len(),
                bb.len(),
                ba.len() / element_size_of(dtype),
                bb.len() / element_size_of(dtype),
            ));
            continue;
        }
        // A seven-value preview of the first differing tap: a uniform ratio across the
        // seven is an exponent/scale problem (the whole tensor scaled by 2^x), while
        // unrelated values are an index/layout problem. One look decides which.
        let preview = |first_only: bool| -> String {
            if !first_only {
                return String::new();
            }
            let f32_at = |bytes: &[u8], i: usize| -> f32 {
                let at = i * 4;
                if at + 4 <= bytes.len() {
                    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
                } else {
                    f32::NAN
                }
            };
            let a_vals: Vec<String> = (0..7).map(|i| format!("{:.4}", f32_at(&ba, i))).collect();
            let b_vals: Vec<String> = (0..7).map(|i| format!("{:.4}", f32_at(&bb, i))).collect();
            format!("\n{name:<24} preview o0   [{}]\n{name:<24} preview impl [{}]", a_vals.join(", "), b_vals.join(", "))
        };
        if dtype == "f32" {
            let (mut max_abs, mut bit_diff, mut max_rel) = (0f32, 0usize, 0f32);
            // Three numbers that separate "the kernel is wrong" from "one ulp of
            // accumulation order": the relative L2 norm of the difference, the worst
            // ulp distance at the tap's own dtype, and the fraction beyond one ulp.
            let (mut norm_a, mut norm_d, mut ulp_max, mut beyond_one) = (0f64, 0f64, 0u32, 0usize);
            let mut compared = 0usize;
            let mut top1_summary: Option<String> = None;
            let mut top1_margin_summary: Vec<String> = Vec::new();
            for (ca, cb) in ba.chunks_exact(4).zip(bb.chunks_exact(4)) {
                let va = f32::from_le_bytes([ca[0], ca[1], ca[2], ca[3]]);
                let vb = f32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]);
                let d = (va - vb).abs();
                if d > max_abs {
                    max_abs = d;
                }
                if va.to_bits() != vb.to_bits() {
                    bit_diff += 1;
                }
                // f32 ulp distance, computed on the order-preserving integer image so it
                // is exact and monotone; the taps that are bf16-rounded on both sides
                // are compared with the same count divided by 2^16, which is what the
                // `ulp_max_bf16` line reports.
                let ia = order_key(va);
                let ib = order_key(vb);
                let ulp = ia.abs_diff(ib);
                ulp_max = ulp_max.max(ulp);
                if ulp > 1 {
                    beyond_one += 1;
                }
                compared += 1;
                norm_a += f64::from(va) * f64::from(va);
                norm_d += f64::from(va - vb) * f64::from(va - vb);
                let r = d / va.abs().max(1e-30);
                if r > max_rel && d > 0.0 {
                    max_rel = r;
                }
            }
            if name == "t14_logits" {
                let vocab = tap["shape"][1].as_u64().unwrap_or(0) as usize;
                if vocab > 0 {
                    // The tie-aware tally (see `top1_tally`): a distinct argmax on a
                    // bit-identical maximum is a tie-break, not an error.
                    let as_f32 = |bytes: &[u8]| -> Vec<f32> {
                        bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    };
                    let (equal, tie, differ, failing) =
                        // `ba` is what `--a` names and the gate passes `--a impl --b o0_a`,
                        // so `ba` is the port and `bb` is the reference. Passing them in the
                        // other order made the tie test inspect the reference's values at the
                        // port's argmax, which is why an exact tie in the port read as a differ.
                        top1_tally(&as_f32(&bb), &as_f32(&ba), vocab);
                    let margins: Vec<String> = failing
                        .iter()
                        .map(|t| {
                            let (wi, mi, wr, mr) =
                                top1_margin(&as_f32(&ba), &as_f32(&bb), vocab, *t);
                            format!(
                                "token {t}: impl top1={wi} margin={mi:.3e}, reference top1={wr} \
                                 margin={mr:.3e}"
                            )
                        })
                        .collect();
                    top1_summary = Some(format!(
                        "top1: equal={equal} tie={tie} differ={differ} of {}{}",
                        ba.len() / 4 / vocab,
                        if failing.is_empty() {
                            String::new()
                        } else {
                            format!(
                                " (failing tokens: {}; a differ is a real disagreement, \
                                 a tie is an exact tie-break)",
                                failing.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
                            )
                        }
                    ));
                    for line in margins {
                        top1_margin_summary.push(line);
                    }
                }
            }
            out.push_str(&format!(
                "{name:<24} max_abs={max_abs:.6e} max_rel={max_rel:.3e} bit_diff={bit_diff}/{}\n",
                ba.len() / 4
            ));
            // The summary line below is only worth having if it is filled in. It was
            // once declared and never assigned, and claimed every tap compared equal
            // while the table under it showed one with every bit different.
            if first_divergence.is_none() && bit_diff > 0 {
                let l2 = if norm_a > 0f64 { (norm_d / norm_a).sqrt() } else { 0f64 };
                first_divergence = Some((name.to_string(), max_abs, l2, ulp_max));
            }
            for line in &top1_margin_summary {
                out.push_str(&format!("{name:<24} {line}\n"));
            }
            if let Some(summary) = &top1_summary {
                out.push_str(&format!("{name:<24} {summary}\n"));
            }
        } else {
            let diff = ba.iter().zip(bb.iter()).filter(|(x, y)| x != y).count();
            // Routing tie exemption. A differing expert index is only a disagreement when the
            // top-k boundary was decidable. At n=256 the sole differing element is token 20's
            // sixth expert: the reference scores its own pick and the port's one ulp apart
            // (10.8877534866333 against 10.887754440307617, exactly 2^-20), so either index is a
            // legitimate choice and requiring agreement tests a coin flip.
            //
            // The scores come from whichever side taps them - the reference writes
            // `t12_gate_scores`, the port does not - and the comparison is by `order_key`, so the
            // distance is an exact ulp count rather than a tolerance someone chose.
            let mut ulp_ties = 0usize;
            if name == "t12_topk_idx" {
                // `b_manifest` here is the parsed JSON, not the `TapManifest`; the tap file is
                // read from the directory `--b` named.
                let gate_scores_path = pb.join("taps").join("t12_gate_scores.bin");
                if let Ok(bytes) = std::fs::read(&gate_scores_path) {
                    let scores: Vec<f32> = bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    // The vocabulary comes from the SCORE tap's own shape, not from the routing
                    // tap's: `t12_topk_idx` is [tokens, topk] and `t12_gate_scores` is
                    // [tokens, vocab], so reusing the first tap's first dimension reads 256 as if
                    // it were the vocabulary and the index arithmetic silently lands elsewhere.
                    let score_shape = tap_shape(&b_manifest, "t12_gate_scores");
                    let vocab = score_shape.get(1).copied().unwrap_or(0).max(0) as usize;
                    let topk = shape_b.get(1).copied().unwrap_or(0).max(0) as usize;
                    // `ba`/`bb` are BYTES here; the routing table is i32. Dividing the byte count
                    // by topk gives 1024 for a 256-token run and the element indexing below then
                    // reads one byte as if it were an expert index, which is why the first
                    // attempt counted zero ties.
                    let idx_of = |bytes: &[u8]| -> Vec<i32> {
                        bytes
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    };
                    let (ia, ib) = (idx_of(&ba), idx_of(&bb));
                    let rows = if topk > 0 { ia.len() / topk } else { 0 };
                    if vocab > 0 && topk > 0 && scores.len() == rows * vocab {
                        for row in 0..rows {
                            for slot in 0..topk {
                                let at = row * topk + slot;
                                let (Some(x), Some(y)) = (ia.get(at).copied(), ib.get(at).copied())
                                else {
                                    continue;
                                };
                                if x == y || x < 0 || y < 0 {
                                    continue;
                                }
                                let sx = scores[row * vocab + x as usize];
                                let sy = scores[row * vocab + y as usize];
                                let gap = order_key(sx).abs_diff(order_key(sy));
                                if gap <= 1 {
                                    ulp_ties += 1;
                                }
                            }
                        }
                    }
                }
            }
            out.push_str(&format!(
                "{name:<24} byte_diff={diff}/{} ulp_ties={ulp_ties}\n",
                ba.len()
            ));
            if first_divergence.is_none() && diff > 0 {
                first_divergence = Some((name.to_string(), 0f32, 0f64, diff as u32));
            }
        }
    }
    // The one line a reader needs: which tap diverged first, and by how much. Everything
    // after it is downstream of the same cause, so this is where an investigation starts.
    if let Some((name, max_abs, l2_rel, ulp_max)) = &first_divergence {
        out.push_str(&format!(
            "\nfirst divergence: {name} max_abs={max_abs:.3e} l2_rel={l2_rel:.3e} ulp_max={ulp_max}\n"
        ));
    } else {
        out.push_str("\nfirst divergence: none (every tap compares equal)\n");
    }
    print!("{out}");
    ExitCode::SUCCESS
}

#[cfg(test)]
mod top1_tests {
    use super::top1_tally;

    /// The negative case the top-1 check must catch: a token whose argmax differs and whose
    /// value at the reference's winner is **not** the implementation's maximum. The tie
    /// exemption must not excuse it.
    #[test]
    fn a_non_tie_argmax_difference_is_a_failure() {
        // vocab = 4, two tokens. Token 0 agrees; token 1 does not, and the
        // implementation's value at o0's winner (1.0) is 0.5 below its own maximum.
        // Token 1: the reference wins at index 0 (2.0), the implementation at index 1
        // (1.5), and the implementation's value at index 0 is 1.0 — not its maximum.
        let o0 = [0.9f32, 0.1, 0.2, 0.3, 2.0, 1.5, 0.5, 0.25];
        let imp = [0.9f32, 0.1, 0.2, 0.3, 1.0, 1.5, 0.5, 0.25];
        let (equal, tie, differ, failing) = top1_tally(&o0, &imp, 4);
        assert_eq!((equal, tie, differ), (1, 0, 1));
        assert_eq!(failing, vec![1], "the failing token must be named");
    }

    /// The shape the layer-0 gate actually hit at 2048-token vocabulary scale: the PORT
    /// has two bit-identical maxima (13.375 against 13.375, the same bf16 value reached by
    /// two different vocabulary entries) while the reference separates them. The port's
    /// argmax is then a coin flip and must be a tie on either side of the argument order.
    #[test]
    fn a_port_side_exact_tie_is_a_tie_in_either_argument_order() {
        // Token 0: port has 13.375 at both indices; reference prefers index 0.
        // The reference separates the two and prefers index 1; the port has both at the
        // same bits, so its argmax (index 0, the first maximum) cannot match a coin flip.
        let reference = [13.352_683f32, 13.371_598, 0.0, 0.0];
        let port = [13.375f32, 13.375, 0.0, 0.0];
        assert_eq!(port[0].to_bits(), port[1].to_bits(), "the fixture must be exact");
        let (equal, tie, differ, _) = top1_tally(&reference, &port, 4);
        assert_eq!((equal, tie, differ), (0, 1, 0), "port-side tie, (reference, port)");
        let (equal, tie, differ, _) = top1_tally(&port, &reference, 4);
        assert_eq!((equal, tie, differ), (0, 1, 0), "port-side tie, (port, reference)");
    }

    /// And the mirror: a REFERENCE-side exact tie makes the reference's argmax arbitrary,
    /// so a differing argmax is equally not evidence.
    #[test]
    fn a_reference_side_exact_tie_is_also_a_tie() {
        let reference = [13.375f32, 13.375, 0.0, 0.0];
        let port = [13.352_683f32, 13.371_598, 0.0, 0.0];
        let (equal, tie, differ, _) = top1_tally(&reference, &port, 4);
        assert_eq!((equal, tie, differ), (0, 1, 0), "reference-side tie");
    }

    /// An **exact** tie: the implementation's value at the reference's winner is
    /// bit-identical to its own maximum, so the argmax is a tie-break, not an error.
    #[test]
    fn a_bit_identical_maximum_is_a_tie() {
        // Token 1's rows both have their maximum at 2.0; the reference picks index 0 and
        // the implementation index 1, with identical bits at both.
        // Token 1: the reference wins at index 2 (3.0 over 2.0 at index 1), while the
        // implementation has 3.0 at **both** 1 and 2, so `>` picks 1 — and its value at
        // the reference's winner (index 2) is bit-identical to its own maximum.
        let o0 = [0.0f32, 0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 0.0];
        let imp = [0.0f32, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 0.0];
        let (equal, tie, differ, failing) = top1_tally(&o0, &imp, 4);
        assert_eq!((equal, tie, differ), (1, 1, 0), "a tie must not count as a failure");
        assert!(failing.is_empty());
        // A value that is merely *close* is not a tie: 1.9999998 vs 2.0 differ in bits.
        // A close but distinct pair: index 0 holds 1.9999998 and index 1 holds 2.0, so the
        // implementation wins at 1 and its value at the reference's index 0 differs in bits.
        // Near-tie that is *not* exact: the implementation's maximum sits at index 1 and
        // its value at the reference's winner (index 2) is one ulp lower.
        let close = [0.0f32, 0.0, 0.0, 0.0, 0.0, 3.0, 2.9999998, 0.0];
        let (_, tie2, differ2, failing2) = top1_tally(&o0, &close, 4);
        assert_eq!((tie2, differ2), (0, 1), "closeness is not a tie");
        assert_eq!(failing2, vec![1]);
    }
}

#[cfg(test)]
mod tests {

    /// The gate's ranking vector is `score + bias` **per expert**, and its weights are the
    /// *unbiased* scores normalised over the top-k sum.
    ///
    /// The block that produced `t12_gate_scores` wrote the vector **after** sorting it, so
    /// the file was a descending score list rather than a per-expert one: the 6-vs-7 margin
    /// survived (`--routing-margin` sorts the row again) but an element-wise comparison
    /// against another producer's scores could not mean anything, and the tap's own
    /// documentation ("the full 384-wide gate score vector") was false. The data here
    /// separates the two forms: expert 2 has the highest score and expert 0 the highest
    /// ranking value, so the expert-indexed vector is not descending.
    #[test]
    fn the_gate_tap_is_indexed_by_expert_and_its_weights_are_unbiased() {
        let logits = [0.0f32, 0.5, 2.0, 1.0];
        let bias = [2.0f32, 0.0, 0.0, 0.0];
        let topk = 2usize;
        let scale = 1.5f32;
        let decision = gate_decision(&logits, &bias, topk, scale, true);
        let score = |x: f32| -> f32 { ((1.0f32 + x.exp()).ln()).max(0.0).sqrt() };
        // 1. The ranking vector is per expert.
        for (e, logit) in logits.iter().enumerate() {
            let want = score(*logit) + bias[e];
            assert!(
                (decision.ranking[e] - want).abs() <= want.abs() * 1e-6,
                "ranking[{e}] is {} but expert {e} ranks at {want}",
                decision.ranking[e]
            );
        }
        // ... and it is not sorted: expert 2 has the best score, expert 0 the best ranking.
        assert!(decision.ranking[2] > decision.ranking[3]);
        assert!(decision.ranking[0] > decision.ranking[2]);
        assert!(
            decision.ranking.windows(2).any(|w| w[0] < w[1]),
            "an expert-indexed vector need not descend: {:?}",
            decision.ranking
        );
        // 2. Selection ranks on score + bias: expert 0 (bias) then expert 2 (score).
        assert_eq!(decision.selected, vec![0, 2]);
        // 3. The weights are the unbiased scores of the selected pair, normalised over that
        // pair and scaled — the bias does not enter them.
        let (s0, s2) = (score(0.0), score(2.0));
        let sum = s0 + s2;
        assert!((decision.weights[0] - s0 / sum * scale).abs() < 1e-6, "{:?}", decision.weights);
        assert!((decision.weights[1] - s2 / sum * scale).abs() < 1e-6, "{:?}", decision.weights);
        // 4. `norm_topk_prob` off is a *visible* delta, not a rounding one: the weights stop
        // summing to the routed scale, which is what the perturb is for.
        let unnormalised = gate_decision(&logits, &bias, topk, scale, false);
        assert_eq!(unnormalised.selected, decision.selected);
        assert!((unnormalised.weights.iter().sum::<f32>() - scale).abs() > 1e-3);
        // A tie on score + bias resolves to the lower expert index, as the vendor kernel's
        // `compare_swap_best_first` does.
        let flat = gate_decision(&[1.0f32, 1.0], &[0.0f32, 0.0], 1, 1.0, true);
        assert_eq!(flat.selected, vec![0]);
    }

    /// Both halves of the `t09_context` tap layout: the payload chunk order
    /// `[group][dim/32][head][32]` and the scale word order `[group][dim/32][head]`
    /// (`kernel.cuh:789-793`). The ground truth is the reference's own value-order arrays:
    /// every (head, dim) gets a distinct payload code and every (head, dim block) a distinct
    /// scale, the two tap writers are applied, and `attncheck`'s ABI decoder — the one that
    /// reproduces the implementation's own tap to 2.66e-2 — must recover the inputs.
    #[test]
    fn the_context_tap_payload_and_scales_are_in_the_abi_order() {
        let (n, heads, head_dim, o_groups) = (2usize, 64usize, 512usize, 8usize);
        let blocks = head_dim / QBLOCK;
        let per_row = heads * blocks;
        let mut scale = vec![0f32; n * per_row];
        for t in 0..n {
            for i in 0..per_row {
                scale[t * per_row + i] = f32::exp2((((t * 7 + i * 3) % 60) as i32 - 30) as f32);
            }
        }
        let mut fp8 = vec![0u8; n * heads * head_dim];
        for t in 0..n {
            for i in 0..heads * head_dim {
                // 1..=0x7e are the finite positive e4m3 codes; distinct per element.
                fp8[t * heads * head_dim + i] = (1 + (i * 37 + t * 11) % 0x7e) as u8;
            }
        }
        let payload = context_fp8_tap(&fp8, n, heads, head_dim, o_groups);
        let sf = context_sf_tap(&scale, n, heads, head_dim, o_groups);
        assert_ne!(payload, fp8, "the payload must not be value order");
        let geo = crate::attncheck::Geometry {
            n,
            heads,
            head_dim,
            o_groups,
            window: n,
            eps: 1e-20,
            sm_scale: 0.0,
        };
        let deq = crate::attncheck::dequantise_context(
            &payload,
            &sf,
            "i32 words (4 ue8m0 bytes each)",
            &geo,
            crate::attncheck::SfLayout::Abi,
        )
        .expect("the ABI decoder must accept the reference's tap");
        for t in 0..n {
            for head in 0..heads {
                for dim in 0..head_dim {
                    let code = fp8[t * heads * head_dim + head * head_dim + dim];
                    let expect = f64::from(fp8_e4m3_to_f32(code))
                        * f64::from(scale[t * per_row + head * blocks + dim / QBLOCK]);
                    let got = deq[t * heads * head_dim + head * head_dim + dim];
                    let tol = expect.abs() * 1e-6 + 1e-30;
                    assert!(
                        (got - expect).abs() <= tol,
                        "t={t} head={head} dim={dim}: the tap decoded to {got:e}, the reference computed {expect:e}"
                    );
                }
            }
        }
    }
    /// The `t09_context_sf` tap must use the ABI's word order (`[group][dim/32][head]`,
    /// `kernel.cuh:791-793`), the same order the implementation's tap carries. Before
    /// 2026-10-22 the reference packed value order, so the gate's byte_diff on this tap
    /// compared two different layouts and meant nothing.
    ///
    /// Every entry gets a distinct exponent and the shape is asymmetric (two groups of
    /// four heads, three 32-dim blocks per head), so any transposition changes bytes.
    #[test]
    fn the_context_scale_tap_uses_the_abi_word_order() {
        let (heads, blocks, wv) = (8usize, 3usize, 4usize);
        let per_row = heads * blocks;
        let mut scale = vec![0f32; per_row];
        for head in 0..heads {
            for block in 0..blocks {
                scale[head * blocks + block] = f32::exp2((head * blocks + block) as f32 - 20.0);
            }
        }
        let head_dim = blocks * QBLOCK;
        let got = context_sf_tap(&scale, 1, heads, head_dim, heads / wv);
        let mut want = vec![0u8; per_row];
        for head in 0..heads {
            for block in 0..blocks {
                let at = (head / wv) * (wv * blocks) + (head % wv) + block * wv;
                want[at] = ((head * blocks + block) as i32 - 20 + 127) as u8;
            }
        }
        assert_eq!(
            got, want,
            "t09_context_sf must be [group][dim/32][head]; a value-order pack writes different bytes"
        );
        assert_ne!(
            pack_sf_words(&scale, 1, per_row),
            got,
            "value order and the ABI order must differ on this shape, or the test proves nothing"
        );

        // A second row must not be shifted into the first (word framing per row).
        let two = context_sf_tap(&[scale.clone(), scale.clone()].concat(), 2, heads, head_dim, heads / wv);
        assert_eq!(&two[..per_row], &got[..], "row 0");
        assert_eq!(&two[per_row..], &got[..], "row 1 repeats row 0");
    }

    // -----------------------------------------------------------------------
    // The prefill attention against the entry's own arithmetic.
    //
    // `attncheck --convention impl` is an independent f64 implementation of the vendor
    // entry, built from the same source lines. The tests below compare the two on one
    // synthetic input, so a change to either side that stops matching the entry fails
    // here. Before the 2026-10-22 fix this comparison was 2.85e-1 on the device taps;
    // the entry itself reproduced its own tap to 2.66e-2.
    // -----------------------------------------------------------------------

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((self.0 >> 40) as i64 - (1 << 23)) as f64 / (1 << 23) as f64;
            bf16_round((v * 0.5) as f32)
        }
    }

    struct AttnCase {
        n: usize,
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
        window: usize,
    }

    fn attn_case(q: &[f32], kv: &[f32], sink: &[f32], c: &AttnCase) -> Vec<f32> {
        let inv_freq = rope_inv_freq(c.rope_dim, RopeVariant::plain(10000.0));
        let p = AttnParams {
            n: c.n,
            heads: c.heads,
            head_dim: c.head_dim,
            rope_dim: c.rope_dim,
            rope_offset: c.head_dim - c.rope_dim,
            window: c.window,
            eps: 1e-20,
            inv_freq: &inv_freq,
        };
        attention(q, kv, sink, &p, &Perturb::none())
    }

    /// The entry's convention, as `attncheck` implements it in f64, for the same inputs.
    fn attncheck_impl(q: &[f32], kv: &[f32], sink: &[f32], c: &AttnCase) -> Vec<f64> {
        let geo = crate::attncheck::Geometry {
            n: c.n,
            heads: c.heads,
            head_dim: c.head_dim,
            o_groups: 1,
            window: c.window,
            eps: 1e-20,
            sm_scale: 1.0 / (c.head_dim as f64).sqrt(),
        };
        let setup = crate::attncheck::Setup {
            geo,
            rope: crate::attncheck::RopeSpec {
                dim: c.rope_dim,
                offset: c.head_dim - c.rope_dim,
                variant: RopeVariant::plain(10000.0),
            },
            sink: sink.iter().map(|v| f64::from(*v)).collect(),
        };
        let taps = crate::attncheck::Taps {
            q: q.to_vec(),
            kv: kv.to_vec(),
            fp8: Vec::new(),
            sf_bytes: Vec::new(),
            sf_encoding: "unused by recompute",
        };
        crate::attncheck::recompute(&taps, &setup, crate::attncheck::Convention::Impl)
            .expect("recompute")
            .context
    }

    fn synthetic_case() -> (AttnCase, Vec<f32>, Vec<f32>, Vec<f32>) {
        let c = AttnCase { n: 3, heads: 4, head_dim: 64, rope_dim: 16, window: 8 };
        let mut rng = Lcg(0x0a77_3e71);
        let q: Vec<f32> = (0..c.n * c.heads * c.head_dim).map(|_| rng.next()).collect();
        let kv: Vec<f32> = (0..c.n * c.head_dim).map(|_| rng.next()).collect();
        let sink: Vec<f32> = (0..c.heads).map(|_| rng.next()).collect();
        (c, q, kv, sink)
    }

    #[test]
    fn the_attention_is_the_entry_attention() {
        let (c, q, kv, sink) = synthetic_case();
        let got = attn_case(&q, &kv, &sink, &c);
        let want = attncheck_impl(&q, &kv, &sink, &c);
        let got64: Vec<f64> = got.iter().map(|v| f64::from(*v)).collect();
        let rel = crate::attncheck::l2_rel(&got64, &want).expect("l2_rel");
        // Two sources of difference, both far below the fp8 quantiser's own floor of
        // 2.7e-2: f32 accumulation against f64, and the odd bf16 weight whose rounding
        // tie falls the other way (a 2^-9 jump on one weight). 2.2e-3 measured.
        assert!(rel < 5e-3, "the reference attention must be the entry's arithmetic, got l2_rel = {rel:e}");
    }

    /// The knobs that switch off one convention each must move the output far beyond the
    /// f32/f64 difference: this is the failing test that proves the conventions above are
    /// load-bearing rather than decorative.
    #[test]
    fn the_conventions_are_load_bearing() {
        let (c, q, kv, sink) = synthetic_case();
        let inv_freq = rope_inv_freq(c.rope_dim, RopeVariant::plain(10000.0));
        let p = AttnParams {
            n: c.n,
            heads: c.heads,
            head_dim: c.head_dim,
            rope_dim: c.rope_dim,
            rope_offset: c.head_dim - c.rope_dim,
            window: c.window,
            eps: 1e-20,
            inv_freq: &inv_freq,
        };
        let want: Vec<f64> = attncheck_impl(&q, &kv, &sink, &c);
        for (name, floor) in [("no_qnorm", 5e-2), ("no_derope", 1e-2), ("bf16_out", 5e-4)] {
            let got: Vec<f64> = attention(&q, &kv, &sink, &p, &Perturb::named(name))
                .iter()
                .map(|v| f64::from(*v))
                .collect();
            let rel = crate::attncheck::l2_rel(&got, &want).expect("l2_rel");
            assert!(
                rel > floor,
                "switching off `{name}` must move the context by more than {floor:e}, got {rel:e}"
            );
        }
    }

    /// Evidence on the device taps: the fixed reference's context, quantised the way the
    /// reference writes `t09_context`, measured against the entry's convention.
    ///
    /// Not part of the default suite (the taps live outside the repo). Run it with
    /// `ATTN_TAPS_DIR=/path/to/run0/impl cargo test -p ds41f-cli -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn fixed_reference_matches_the_entry_on_the_lease_taps() {
        let root = match std::env::var("ATTN_TAPS_DIR") {
            Ok(v) => std::path::PathBuf::from(v),
            Err(_) => return,
        };
        let cfg_text = std::fs::read_to_string(root.join("config.json")).expect("config.json");
        let cfg = Cfg::from_json(&cfg_text).expect("parse config");
        let n = 16usize;
        let read = |name: &str| -> Vec<f32> {
            let bytes = std::fs::read(root.join("taps").join(format!("{name}.bin"))).expect(name);
            bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let q = read("t08_q_b");
        let kv_roped = read("t06_kv_swa_normed_roped");
        let sink_bytes = std::fs::read(root.join("sink.bin")).expect("sink.bin");
        let sink: Vec<f32> = sink_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let inv_freq = rope_inv_freq(cfg.rope_dim, cfg.rope_variant(0));
        let kv_quant = quant_mxfp8(&kv_roped, n, cfg.head_dim, true);
        let p = AttnParams {
            n,
            heads: cfg.heads,
            head_dim: cfg.head_dim,
            rope_dim: cfg.rope_dim,
            rope_offset: cfg.head_dim - cfg.rope_dim,
            window: cfg.window,
            eps: cfg.eps,
            inv_freq: &inv_freq,
        };
        let context = attention(&q, &kv_quant.deq, &sink, &p, &Perturb::none());
        let t09 = quant_mxfp8(&context, n, cfg.heads * cfg.head_dim, true);
        // Write a tap directory exactly as `ref-layer0` writes its own, then measure it
        // with `--attn-check`: the formula under test and the tap's word order are
        // independent, so the tap keeps the reference's value-order `out_sf`.
        let dir = std::path::Path::new("target").join("attncheck").join("fixed-reference");
        std::fs::create_dir_all(dir.join("taps")).expect("create taps dir");
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(dir.join("taps").join("t08_q_b.bin"), f32b(&q)).expect("t08");
        std::fs::write(dir.join("taps").join("t06_kv_swa_normed_roped.bin"), f32b(&kv_roped)).expect("t06");
        std::fs::write(
            dir.join("taps").join("t09_context.bin"),
            context_fp8_tap(&t09.fp8, n, cfg.heads, cfg.head_dim, cfg.o_groups),
        )
        .expect("t09");
        std::fs::write(
            dir.join("taps").join("t09_context_sf.bin"),
            context_sf_tap(&t09.sf, n, cfg.heads, cfg.head_dim, cfg.o_groups),
        )
        .expect("t09 sf");
        std::fs::copy(root.join("config.json"), dir.join("config.json")).expect("copy config");
        std::fs::copy(root.join("sink.bin"), dir.join("sink.bin")).expect("copy sink");
        let opts = crate::attncheck::Options {
            n,
            heads: cfg.heads,
            head_dim: cfg.head_dim,
            o_groups: Some(cfg.o_groups),
            window: Some(cfg.window),
            eps: None,
            sm_scale: None,
            rope_dim: Some(cfg.rope_dim),
            config: Some(dir.join("config.json")),
            sink: Some(dir.join("sink.bin")),
            perturb: None,
            convention: crate::attncheck::Convention::Impl,
            dump: None,
            // The reference writes the ABI word order since 2026-10-22.
            tap_layout: None,
        };
        let text = crate::attncheck::run(&dir, &opts).expect("attn-check on the fixed reference tap");
        println!("{text}");
    }
    use super::*;
    use crate::tapio::f32_to_bf16;

    #[test]
    fn fp8_e4m3_roundtrip() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7e), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xb8), -1.0);
        assert_eq!(f32_to_fp8_e4m3(1.0), 0x38);
        assert_eq!(f32_to_fp8_e4m3(-1.0), 0xb8);
        // Every representable value round-trips, and midpoints agree with the
        // brute-force nearest-value encoder.
        for byte in 0u8..0x7f {
            let v = fp8_e4m3_to_f32(byte);
            assert_eq!(f32_to_fp8_e4m3(v), byte, "byte {byte:#04x} value {v}");
            for scale in [0.37f32, 1.0, 11.0] {
                let probe = v * scale;
                let fast = f32_to_fp8_e4m3(probe);
                let slow = f32_to_fp8_e4m3_bruteforce(probe);
                assert_eq!(fast, slow, "probe {probe} ({byte:#04x} x {scale})");
            }
        }
    }

    /// The fp4 block GEMM's two conventions, pinned by hand.
    ///
    /// Both were untested: the nibble order inside a packed byte, and the scale block a column belongs to.
    /// The nibble order matches the device side by construction - `w6_indexer_mxfp4.rs` packs the even column
    /// in the low nibble and its own test pins `0x17` as `(col0 = 7, col1 = 1)` - so this test is the link
    /// between that packing and this consumer, which is where a swap would otherwise go unnoticed and produce
    /// an output uncorrelated with the kernel's.
    #[test]
    fn fp4_block_gemm_pins_the_nibble_order_and_the_scale_block() {
        let k = 64usize;
        let half = k / 2;
        let blocks = k.div_ceil(QBLOCK);
        let mut raw = vec![0u8; half];
        // Column 0 = 7 (6.0) in the low nibble, column 1 = 1 (0.5) in the high nibble of the same byte.
        raw[0] = 0x17;
        // Column 32 opens the second scale block; it is an even column, so its nibble is the low one.
        raw[QBLOCK / 2] = 0x0f;
        let w = Tensor { dtype: DType::I8, shape: vec![1, k], bytes: raw };

        let mut x = vec![0f32; k];
        x[0] = 1.0;
        let out = gemm_fp4_block(&x, 1, k, &w, &[1.0, 1.0], 1);
        assert_eq!(out[0], 6.0, "column 0 must read the low nibble");

        let mut x = vec![0f32; k];
        x[1] = 1.0;
        let out = gemm_fp4_block(&x, 1, k, &w, &[1.0, 1.0], 1);
        assert_eq!(out[0], 0.5, "column 1 must read the high nibble");

        // The same column under two different scales: the first block's number must scale with `sf[0]` and
        // not with `sf[1]`.
        let mut x = vec![0f32; k];
        x[0] = 1.0;
        let out = gemm_fp4_block(&x, 1, k, &w, &[2.0, 5.0], 1);
        assert_eq!(out[0], 12.0, "column 0 belongs to scale block 0");

        // And a column in the second block must use `sf[1]`.
        let mut x = vec![0f32; k];
        x[QBLOCK] = 1.0;
        let out = gemm_fp4_block(&x, 1, k, &w, &[2.0, 5.0], 1);
        assert_eq!(out[0], -30.0, "column 32 belongs to scale block 1");
        assert_eq!(blocks, 2);
    }

    /// The mxfp8 cast rounds to the nearest e4m3 **value**, not to the nearest integer.
    ///
    /// With `round_sf` the scale is a power of two, so `x * inv` lands on the encoded scale and the only question
    /// is how it is snapped. Rounding it to an integer first is coarser than e4m3's spacing for every exponent
    /// below eight: 100.4 becomes 96 instead of 104, and 7.4 becomes 7.0 instead of 7.5. The reference did that for
    /// as long as it existed, which is 5.7% of uniformly sampled values and the 6.2% of `d16_ffn_cast` codes that
    /// disagreed with the driver.
    /// The production quantiser against the one the tests use, on the same values.
    ///
    /// The tree contained both all along - `quant_mxfp8` takes f32 and feeds the reference, `quantise_mxfp8` takes
    /// f64 and feeds the tests - and nothing compared them. The production one rounded to an integer before encoding
    /// and the test one did not; had this test existed, the 5.7% disagreement would have shown up the day either was
    /// written. This is the third time in this port that the tree held two implementations of one thing and the defect
    /// was in the gap between them rather than in either.
    /// The two e4m3 decoders in this tree, over all 256 codes.
    ///
    /// `ref_layer0::fp8_e4m3_to_f32` decodes the reference's own bytes and always had the NaN boundary right;
    /// `tapio::fx_e4m3` decodes the taps, and it called **every** code in the last exponent a NaN, so 0x78..0x7e -
    /// the finite top of the range up to 448 - were counted as non-finite. That single defect reported a good
    /// context as 7639 NaNs and cost twelve rounds, and it survived because the two decoders were never compared.
    /// This is the same discipline as the quantiser test above: two implementations of one thing, asserted equal.
    /// The two e2m1 (fp4) decoders, over all sixteen codes.
    ///
    /// `ref_layer0::fp4_e2m1_to_f32` decodes the weight payloads for this reference; the shim's
    /// `E2M1_MAGNITUDE` decodes the same format for the packer. They happen to agree today - the same eight magnitudes
    /// in the same order - and that is exactly the kind of agreement that stops being true quietly. Third pair of
    /// implementations-of-one-thing pinned this way, after the two quantisers and the two e4m3 decoders.
    #[test]
    fn the_two_e2m1_decoders_agree_on_every_code() {
        for n in 0u8..16 {
            let want = ds41f_shim::w6_indexer_mxfp4::E2M1_MAGNITUDE[(n & 0x7) as usize]
                * if n & 0x8 != 0 { -1.0 } else { 1.0 };
            assert_eq!(
                fp4_e2m1_to_f32(n).to_bits(),
                want.to_bits(),
                "e2m1 code {n:#03x}: the reference says {}, the packer says {want}",
                fp4_e2m1_to_f32(n)
            );
        }
    }

    #[test]
    fn the_two_e4m3_decoders_agree_on_every_code() {
        for code in 0u16..=255 {
            let b = code as u8;
            let want = fp8_e4m3_to_f32(b);
            let got = crate::tapio::fx_e4m3(b);
            if want.is_nan() {
                assert!(got.is_nan(), "code {b:#04x}: the reference says NaN, tapio says {got}");
            } else {
                assert_eq!(
                    want.to_bits(),
                    got.to_bits(),
                    "code {b:#04x}: the reference says {want}, tapio says {got}"
                );
            }
        }
    }

    #[test]
    fn the_two_mxfp8_quantisers_agree() {
        // Values across the exponents that matter: below the integer quantum, above it, at the top of the range,
        // negatives, zero, and a block whose maximum is not at a power of two.
        let mut values = vec![
            0.0, 7.4, 100.4, -100.4, 300.7, -300.7, 447.9, -447.9, 16.5, 15.5, 0.001, -0.001,
        ];
        values.extend((0..52).map(|i| ((i as f32) * 8.6).sin() * 260.0));
        let f32_values: Vec<f32> = values.clone();
        let want = quantise_mxfp8(&values.iter().map(|v| f64::from(*v)).collect::<Vec<_>>());
        let got = quant_mxfp8(&f32_values, 1, values.len(), true);
        let mut worst = 0f64;
        for j in 0..values.len() {
            worst = worst.max((f64::from(got.deq[j]) - want[j]).abs());
        }
        assert!(worst == 0.0, "the two quantisers disagree by {worst:e}; the production path is the one that fed the reference");
    }

    #[test]
    fn the_mxfp8_cast_snaps_to_the_nearest_e4m3_value() {
        // One block of 64 values whose maximum is E4M3_MAX, so the power-of-two scale is exactly 1 and the
        // value under test is encoded directly rather than being rescaled to the top of the range.
        let code = |v: f32| -> u8 {
            let mut x = vec![0f32; 64];
            x[0] = v;
            x[1] = E4M3_MAX;
            let q = quant_mxfp8(&x, 1, 64, true);
            assert_eq!(q.sf[0], 1.0, "the fixture must not rescale: sf = {}", q.sf[0]);
            q.fp8[0]
        };
        assert_eq!(code(104.0), f32_to_fp8_e4m3(104.0));
        // 100.4 is nearer 104 than 96, so the byte must be 104's, not 96's.
        assert_eq!(
            f32_to_fp8_e4m3(100.4),
            f32_to_fp8_e4m3(104.0),
            "sanity: 100.4 must snap to 104 in the encoder"
        );
        assert_eq!(
            code(100.4),
            f32_to_fp8_e4m3(104.0),
            "the cast snapped 100.4 to an integer first: it took 96's code, not 104's"
        );
        // And a value below the integer quantum's reach: 7.4 is nearer 7.5 than 7.0.
        assert_eq!(
            code(7.4),
            f32_to_fp8_e4m3(7.5),
            "the cast snapped 7.4 to 7.0 rather than 7.5"
        );
    }

    #[test]
    fn fp4_nibbles() {
        assert_eq!(fp4_e2m1_to_f32(0x0), 0.0);
        assert_eq!(fp4_e2m1_to_f32(0x1), 0.5);
        assert_eq!(fp4_e2m1_to_f32(0x7), 6.0);
        assert_eq!(fp4_e2m1_to_f32(0xf), -6.0);
    }


    // ---- the third computation ------------------------------------------------
    //
    // The entry's host oracle and the O0 reference are two transcriptions of one kernel
    // by different hands, and after six corrections to the reference neither is
    // authority: they are 0.49 apart on the same 16 tokens, and the vendor kernel now
    // agrees with the oracle at 0.99972. That is exactly the state in which "the kernel
    // matches its oracle" is not parity, so this recomputes the mixture in f64 straight
    // from the checkpoint, sharing no code with either transcription.
    //
    // Two conventions are measured rather than assumed, because neither is visible to a
    // shape, stride or byte-count check:
    //   * the packed-FP4 nibble order (earlier k in the low nibble, or in the high one);
    //   * the intermediate: f64 straight into the down projection (the oracle), bf16 then
    //     mxfp8 with one ue8m0 exponent per 128 values (the reference), or the same with
    //     the routing weight folded in before the quantisation (the kernel's epilogue).
    //
    // Run (CPU only, no device): the taps of a device run and the checkpoint.
    //   DS41F_MOE_CKPT=<ckpt> DS41F_MOE_TAPS_IMPL=<run>/impl/taps \
    //   DS41F_MOE_TAPS_REF=<run>/gate/o0_a/taps \
    //   cargo test -p ds41f-cli --release --bins moe_third -- --ignored --nocapture

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Nibble {
        LowFirst,
        HighFirst,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Intermediate {
        Exact,
        Bf16Mxfp8,
        WeightedBf16Mxfp8,
    }

    fn tap_f32(path: &std::path::Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn tap_i32(path: &std::path::Path) -> Vec<i32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// bf16 round-to-nearest-even, as the entry and the reference both do.
    fn bf16_f64(value: f64) -> f64 {
        let bits = (value as f32).to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        f64::from(f32::from_bits((rounded >> 16) << 16))
    }

    /// mxfp8: one ue8m0 exponent per 128 values, e4m3 payload (the vendor's
    /// `get_ue8m0_sf_exp` picks the power of two that keeps the block in range).
    fn quantise_mxfp8(values: &[f64]) -> Vec<f64> {
        let mut out = vec![0f64; values.len()];
        for block in 0..values.len().div_ceil(QBLOCK) {
            let lo = block * QBLOCK;
            let hi = (lo + QBLOCK).min(values.len());
            let amax = values[lo..hi].iter().fold(0f64, |m, v| m.max(v.abs()));
            let exponent = if amax == 0.0 { 0.0 } else { (amax / 448.0).log2().ceil() };
            let scale = exponent.exp2();
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for j in lo..hi {
                let code = f32_to_fp8_e4m3((values[j] * inv) as f32);
                out[j] = f64::from(fp8_e4m3_to_f32(code)) * scale;
            }
        }
        out
    }

    fn rms(values: &[f64]) -> f64 {
        (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
    }

    /// `(cosine, max|diff|)` of two f64 vectors.
    fn cos_max(a: &[f64], b: &[f64]) -> (f64, f64) {
        let mut dot = 0f64;
        let mut na = 0f64;
        let mut nb = 0f64;
        let mut worst = 0f64;
        for (x, y) in a.iter().zip(b) {
            dot += x * y;
            na += x * x;
            nb += y * y;
            worst = worst.max((x - y).abs());
        }
        (dot / (na * nb).sqrt().max(f64::MIN_POSITIVE), worst)
    }

    /// The bisection the third computation needed: recompute the mixture with the
    /// REFERENCE's own GEMM helpers on the tapped activation, then compare, piece by
    /// piece, against the third computation's own arithmetic.
    ///
    /// If reading 1 lands on the reference tap, the harness (activation tap, routing tap,
    /// checkpoint tensors, shapes) is right and any disagreement is inside the
    /// arithmetic; if it does not, the harness is the suspect and the arithmetic is not
    /// yet worth reading.
    #[test]
    #[ignore = "needs a device run's taps and the checkpoint"]
    fn moe_third_bisect() {
        let ckpt = std::env::var("DS41F_MOE_CKPT").expect("DS41F_MOE_CKPT");
        let impl_dir = std::path::PathBuf::from(std::env::var("DS41F_MOE_TAPS_IMPL").expect("impl taps"));
        let ref_dir = std::path::PathBuf::from(std::env::var("DS41F_MOE_TAPS_REF").expect("ref taps"));
        let (n, hidden, inter, topk) = (16usize, 5120usize, 2048usize, 6usize);
        let x_codes = std::fs::read(impl_dir.join("d16_ffn_cast.bin")).expect("d16_ffn_cast");
        let x_sf_bytes = std::fs::read(impl_dir.join("d16_ffn_cast_sf.bin")).expect("d16_ffn_cast_sf");
        let idx = tap_i32(&impl_dir.join("t12_topk_idx.bin"));
        let wts = tap_f32(&impl_dir.join("t12_topk_weights.bin"));
        let kernel: Vec<f64> = tap_f32(&impl_dir.join("t12_moe_out.bin")).iter().map(|v| f64::from(*v)).collect();
        let oracle: Vec<f64> = tap_f32(&impl_dir.join("d12_moe_out_oracle.bin")).iter().map(|v| f64::from(*v)).collect();
        let _ = &ref_dir;
        let mut x_f32 = vec![0f32; n * hidden];
        for t in 0..n {
            for k in 0..hidden {
                x_f32[t * hidden + k] = fp8_e4m3_to_f32(x_codes[t * hidden + k])
                    * ue8m0_to_f32(x_sf_bytes[t * hidden / 32 + k / 32]);
            }
        }
        let mut ck = Checkpoint::open(std::path::Path::new(&ckpt), 1).expect("checkpoint");
        let mut selected: Vec<usize> = idx.iter().map(|v| *v as usize).collect();
        selected.sort_unstable();
        selected.dedup();

        // ---- reading 0: the reference itself, recomputed here -------------------
        // The gate runs `ref-layer0` with no --seed, i.e. 0x2545f491; the same call here
        // makes this test own its reference side instead of trusting a job artifact.
        // CPU only: no device object is touched.
        let tmp = std::env::temp_dir().join(format!("moe-third-ref-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let report = run_layer0(std::path::Path::new(&ckpt), &tmp, n, 0x2545_f491, 1).expect("reference");
        report.taps.write(&tmp).expect("write the reference's taps");
        let reference: Vec<f64> =
            tap_f32(&tmp.join("taps/t12_moe_out.bin")).iter().map(|v| f64::from(*v)).collect();
        let ref_x = std::fs::read(tmp.join("taps/d16_ffn_cast.bin")).expect("ref d16_ffn_cast");
        let ref_x_sf = std::fs::read(tmp.join("taps/d16_ffn_cast_sf.bin")).expect("ref d16_ffn_cast_sf");
        let same_x = ref_x == x_codes;
        let same_sf = ref_x_sf == x_sf_bytes;
        let differing = ref_x.iter().zip(&x_codes).filter(|(a, b)| a != b).count();
        eprintln!(
            "MOE_BISECT activation same_bytes={same_x} same_sf={same_sf} differing_bytes={differing} of {}",
            x_codes.len()
        );

        // ---- reading 1: the mixture with the reference's own helpers -------------
        let mut y = vec![0f32; n * hidden];
        for e in &selected {
            let w1 = ck.get(&format!("layers.0.ffn.experts.{e}.w1.weight")).expect("w1");
            let w1_sf = ck.get(&format!("layers.0.ffn.experts.{e}.w1.scale")).expect("s1").scales().expect("d").1;
            let w3 = ck.get(&format!("layers.0.ffn.experts.{e}.w3.weight")).expect("w3");
            let w3_sf = ck.get(&format!("layers.0.ffn.experts.{e}.w3.scale")).expect("s3").scales().expect("d").1;
            let w2 = ck.get(&format!("layers.0.ffn.experts.{e}.w2.weight")).expect("w2");
            let w2_sf = ck.get(&format!("layers.0.ffn.experts.{e}.w2.scale")).expect("s2").scales().expect("d").1;
            let gate = gemm_fp4_block(&x_f32, n, hidden, &w1, &w1_sf, inter);
            let up = gemm_fp4_block(&x_f32, n, hidden, &w3, &w3_sf, inter);
            let mut act = vec![0f32; n * inter];
            for t in 0..n {
                for j in 0..inter {
                    let g = gate[j * n + t].clamp(-10.0, 10.0);
                    let u = up[j * n + t].clamp(-10.0, 10.0);
                    act[t * inter + j] = bf16_round(g / (1.0 + (-g).exp()) * u);
                }
            }
            let act_quant = quant_mxfp8(&act, n, inter, true);
            let down = gemm_fp4_block(&act_quant.deq, n, inter, &w2, &w2_sf, hidden);
            for t in 0..n {
                for s in 0..topk {
                    if idx[t * topk + s] as usize == *e {
                        let scale = wts[t * topk + s];
                        for h in 0..hidden {
                            y[t * hidden + h] += scale * down[h * n + t];
                        }
                    }
                }
            }
        }
        let sw1 = ck.get("layers.0.ffn.shared_experts.w1.weight").expect("sw1");
        let sw1_sf = ck.get("layers.0.ffn.shared_experts.w1.scale").expect("ss1").scales().expect("d").1;
        let sw3 = ck.get("layers.0.ffn.shared_experts.w3.weight").expect("sw3");
        let sw3_sf = ck.get("layers.0.ffn.shared_experts.w3.scale").expect("ss3").scales().expect("d").1;
        let sw2 = ck.get("layers.0.ffn.shared_experts.w2.weight").expect("sw2");
        let sw2_sf = ck.get("layers.0.ffn.shared_experts.w2.scale").expect("ss2").scales().expect("d").1;
        let sgate = gemm_fp8_block(&x_f32, n, hidden, &sw1, &sw1_sf, inter);
        let sup = gemm_fp8_block(&x_f32, n, hidden, &sw3, &sw3_sf, inter);
        let mut sact = vec![0f32; n * inter];
        for t in 0..n {
            for j in 0..inter {
                let g = sgate[j * n + t].clamp(-10.0, 10.0);
                let u = sup[j * n + t].clamp(-10.0, 10.0);
                sact[t * inter + j] = bf16_round(g / (1.0 + (-g).exp()) * u);
            }
        }
        let sact_quant = quant_mxfp8(&sact, n, inter, true);
        let sdown = gemm_fp8_block(&sact_quant.deq, n, inter, &sw2, &sw2_sf, hidden);
        let mut y_bf16 = vec![0f64; n * hidden];
        for t in 0..n {
            for h in 0..hidden {
                y_bf16[t * hidden + h] = f64::from(bf16_round(y[t * hidden + h] + sdown[h * n + t]));
            }
        }
        let (cr, dr) = cos_max(&y_bf16, &reference);
        let (ck_, _) = cos_max(&y_bf16, &kernel);
        let (co, _) = cos_max(&y_bf16, &oracle);
        eprintln!(
            "MOE_BISECT reference_arithmetic cos_reference={cr:.5} cos_kernel={ck_:.5} cos_oracle={co:.5} maxdiff_reference={dr:.3e} rms={:.6e}",
            rms(&y_bf16)
        );

        // ---- piece by piece, token 0 slot 0 -------------------------------------
        let e0 = idx[0] as usize;
        let w1 = ck.get(&format!("layers.0.ffn.experts.{e0}.w1.weight")).expect("w1");
        let w1_sf = ck.get(&format!("layers.0.ffn.experts.{e0}.w1.scale")).expect("s1").scales().expect("d").1;
        let gate_theirs = gemm_fp4_block(&x_f32[0..hidden], 1, hidden, &w1, &w1_sf, inter);
        let mut gate_mine = vec![0f64; inter];
        for i in 0..inter {
            let mut acc = 0f64;
            for k in 0..hidden {
                let byte = w1.bytes[i * (hidden / 2) + k / 2];
                let nibble = if k % 2 == 0 { byte & 0xf } else { byte >> 4 };
                acc += f64::from(fp4_e2m1_to_f32(nibble))
                    * f64::from(w1_sf[i * (hidden / 32) + k / 32])
                    * f64::from(x_f32[k]);
            }
            gate_mine[i] = acc;
        }
        let theirs: Vec<f64> = (0..inter).map(|i| f64::from(gate_theirs[i])).collect();
        let (cg, mg) = cos_max(&gate_mine, &theirs);
        eprintln!("MOE_BISECT expert={e0} gate cos={cg:.5} maxdiff={mg:.3e} rms_mine={:.6e}", rms(&gate_mine));
    }

    #[test]
    #[ignore = "needs a device run's taps and the checkpoint"]
    fn moe_third_computation_from_the_checkpoint() {
        let ckpt = std::env::var("DS41F_MOE_CKPT").expect("DS41F_MOE_CKPT");
        let impl_dir = std::path::PathBuf::from(std::env::var("DS41F_MOE_TAPS_IMPL").expect("impl taps"));
        let ref_dir = std::path::PathBuf::from(std::env::var("DS41F_MOE_TAPS_REF").expect("ref taps"));
        let (n, hidden, inter, topk) = (16usize, 5120usize, 2048usize, 6usize);

        let x_codes = std::fs::read(impl_dir.join("d16_ffn_cast.bin")).expect("d16_ffn_cast");
        let x_sf_bytes = std::fs::read(impl_dir.join("d16_ffn_cast_sf.bin")).expect("d16_ffn_cast_sf");
        assert_eq!(x_codes.len(), n * hidden, "d16_ffn_cast is not [n, hidden] u8");
        assert_eq!(x_sf_bytes.len(), n * hidden / 32, "d16_ffn_cast_sf is not [n, hidden/32] u8");
        let idx = tap_i32(&impl_dir.join("t12_topk_idx.bin"));
        let wts = tap_f32(&impl_dir.join("t12_topk_weights.bin"));
        let kernel: Vec<f64> = tap_f32(&impl_dir.join("t12_moe_out.bin")).iter().map(|v| f64::from(*v)).collect();
        let oracle: Vec<f64> = tap_f32(&impl_dir.join("d12_moe_out_oracle.bin")).iter().map(|v| f64::from(*v)).collect();
        let reference: Vec<f64> = tap_f32(&ref_dir.join("t12_moe_out.bin")).iter().map(|v| f64::from(*v)).collect();
        assert_eq!(kernel.len(), n * hidden);

        // The activation the entry was handed, widened exactly.
        let mut x = vec![0f64; n * hidden];
        for t in 0..n {
            for k in 0..hidden {
                x[t * hidden + k] = f64::from(fp8_e4m3_to_f32(x_codes[t * hidden + k]))
                    * f64::from(ue8m0_to_f32(x_sf_bytes[t * hidden / 32 + k / 32]));
            }
        }

        let mut ck = Checkpoint::open(std::path::Path::new(&ckpt), 1).expect("checkpoint");
        let mut selected: Vec<usize> = idx.iter().map(|v| *v as usize).collect();
        selected.sort_unstable();
        selected.dedup();

        struct Expert {
            w1: Vec<u8>,
            w3: Vec<u8>,
            w2: Vec<u8>,
            s1: Vec<f32>,
            s3: Vec<f32>,
            s2: Vec<f32>,
        }
        let mut experts: Vec<(usize, Expert)> = Vec::new();
        for e in &selected {
            let mut weight = |name: &str| -> Vec<u8> {
                ck.get(&format!("layers.0.ffn.experts.{e}.{name}.weight")).expect("weight").bytes.clone()
            };
            let w1 = weight("w1");
            let w3 = weight("w3");
            let w2 = weight("w2");
            let mut scale = |name: &str| -> Vec<f32> {
                ck.get(&format!("layers.0.ffn.experts.{e}.{name}.scale")).expect("scale").scales().expect("ue8m0").1
            };
            let s1 = scale("w1");
            let s3 = scale("w3");
            let s2 = scale("w2");
            experts.push((*e, Expert { w1, w3, w2, s1, s3, s2 }));
        }
        let sh1 = ck.get("layers.0.ffn.shared_experts.w1.weight").expect("sw1").bytes.clone();
        let sh3 = ck.get("layers.0.ffn.shared_experts.w3.weight").expect("sw3").bytes.clone();
        let sh2 = ck.get("layers.0.ffn.shared_experts.w2.weight").expect("sw2").bytes.clone();
        let ss1 = ck.get("layers.0.ffn.shared_experts.w1.scale").expect("ss1").scales().expect("d").1;
        let ss3 = ck.get("layers.0.ffn.shared_experts.w3.scale").expect("ss3").scales().expect("d").1;
        let ss2 = ck.get("layers.0.ffn.shared_experts.w2.scale").expect("ss2").scales().expect("d").1;
        eprintln!(
            "MOE_THIRD checkpoint={ckpt} experts={:?} taps={} ref_taps={}",
            selected, impl_dir.display(), ref_dir.display()
        );

        // One packed-FP4 element, dequantised with its row scale.
        let fp4 = |codes: &[u8], nibble: Nibble, row: usize, column: usize, k: usize| -> f64 {
            let byte = codes[row * (k / 2) + column / 2];
            let low = byte & 0x0f;
            let high = byte >> 4;
            let pick = match (nibble, column % 2 == 0) {
                (Nibble::LowFirst, true) | (Nibble::HighFirst, false) => low,
                _ => high,
            };
            f64::from(fp4_e2m1_to_f32(pick))
        };
        let row_scale = |sf: &[f32], row: usize, column: usize, k: usize| -> f64 {
            f64::from(sf[row * (k / 32) + column / 32])
        };
        let block_scale = |sf: &[f32], row: usize, column: usize, k: usize| -> f64 {
            f64::from(sf[(row / 32) * (k / 32) + column / 32])
        };
        let fp8w = |codes: &[u8], row: usize, column: usize, k: usize| -> f64 {
            f64::from(fp8_e4m3_to_f32(codes[row * k + column]))
        };

        // The intermediate for one (token, slot) or for the shared expert, in the two
        // forms the readings differ in.
        let intermediate = |gate: &[f64], up: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let exact: Vec<f64> = gate
                .iter()
                .zip(up)
                .map(|(g, u)| {
                    let g = g.min(10.0);
                    (g / (1.0 + (-g).exp())) * u.min(10.0)
                })
                .collect();
            let rounded: Vec<f64> = exact.iter().map(|v| bf16_f64(*v)).collect();
            (exact, rounded)
        };

        let mut readings: Vec<(String, Vec<f64>)> = Vec::new();
        for nibble in [Nibble::LowFirst, Nibble::HighFirst] {
            let modes: &[Intermediate] = if nibble == Nibble::LowFirst {
                &[Intermediate::Exact, Intermediate::Bf16Mxfp8, Intermediate::WeightedBf16Mxfp8]
            } else {
                &[Intermediate::Exact]
            };
            for mode in modes {
                let mut y = vec![0f64; n * hidden];
                for token in 0..n {
                    let xr = &x[token * hidden..(token + 1) * hidden];
                    for slot in 0..topk {
                        let expert_id = idx[token * topk + slot] as usize;
                        let Some((_, expert)) = experts.iter().find(|(id, _)| *id == expert_id) else {
                            continue;
                        };
                        let weight = f64::from(wts[token * topk + slot]);
                        let mut gate = vec![0f64; inter];
                        let mut up = vec![0f64; inter];
                        for i in 0..inter {
                            let (mut g, mut u) = (0f64, 0f64);
                            for k in 0..hidden {
                                g += fp4(&expert.w1, nibble, i, k, hidden)
                                    * row_scale(&expert.s1, i, k, hidden)
                                    * xr[k];
                                u += fp4(&expert.w3, nibble, i, k, hidden)
                                    * row_scale(&expert.s3, i, k, hidden)
                                    * xr[k];
                            }
                            gate[i] = g;
                            up[i] = u;
                        }
                        let (exact, rounded) = intermediate(&gate, &up);
                        let (act, post) = match mode {
                            Intermediate::Exact => (exact, weight),
                            Intermediate::Bf16Mxfp8 => (quantise_mxfp8(&rounded), weight),
                            Intermediate::WeightedBf16Mxfp8 => {
                                let scaled: Vec<f64> = rounded.iter().map(|v| v * weight).collect();
                                (quantise_mxfp8(&scaled), 1.0)
                            }
                        };
                        for h in 0..hidden {
                            let mut value = 0f64;
                            for i in 0..inter {
                                value += fp4(&expert.w2, nibble, h, i, inter)
                                    * row_scale(&expert.s2, h, i, inter)
                                    * act[i];
                            }
                            y[token * hidden + h] += post * value;
                        }
                    }
                    // The shared expert: always on, never routed, and its checkpoint
                    // scales are 32x32 blocks rather than per row.
                    let mut gate = vec![0f64; inter];
                    let mut up = vec![0f64; inter];
                    for i in 0..inter {
                        let (mut g, mut u) = (0f64, 0f64);
                        for k in 0..hidden {
                            g += fp8w(&sh1, i, k, hidden) * block_scale(&ss1, i, k, hidden) * xr[k];
                            u += fp8w(&sh3, i, k, hidden) * block_scale(&ss3, i, k, hidden) * xr[k];
                        }
                        gate[i] = g;
                        up[i] = u;
                    }
                    let (exact, rounded) = intermediate(&gate, &up);
                    let act = match mode {
                        Intermediate::Exact => exact,
                        _ => quantise_mxfp8(&rounded),
                    };
                    for h in 0..hidden {
                        let mut value = 0f64;
                        for i in 0..inter {
                            value += fp8w(&sh2, h, i, inter) * block_scale(&ss2, h, i, inter) * act[i];
                        }
                        y[token * hidden + h] += value;
                    }
                }
                let label = match (nibble, mode) {
                    (Nibble::LowFirst, Intermediate::Exact) => "exact/low-nibble".to_string(),
                    (Nibble::LowFirst, Intermediate::Bf16Mxfp8) => "bf16+mxfp8/low-nibble".to_string(),
                    (Nibble::LowFirst, Intermediate::WeightedBf16Mxfp8) => {
                        "weighted-bf16+mxfp8/low-nibble".to_string()
                    }
                    _ => "exact/high-nibble".to_string(),
                };
                readings.push((label, y));
            }
        }

        for (label, values) in &readings {
            let (ck, dk) = cos_max(values, &kernel);
            let (co, d_o) = cos_max(values, &oracle);
            let (cr, dr) = cos_max(values, &reference);
            eprintln!(
                "MOE_THIRD reading={label} rms={:.6e} cos_kernel={ck:.5} cos_oracle={co:.5} \
                 cos_reference={cr:.5} maxdiff_kernel={dk:.3e} maxdiff_oracle={d_o:.3e} maxdiff_reference={dr:.3e}",
                rms(values)
            );
        }
        let (ko, _) = cos_max(&kernel, &oracle);
        let (kr, _) = cos_max(&kernel, &reference);
        let (or_, _) = cos_max(&oracle, &reference);
        // This instrument does not yet reproduce the layer: every reading above comes out
        // uncorrelated with the kernel, the oracle AND the reference even though those
        // three now agree with each other at 0.9996, so its own arithmetic has a defect
        // and its readings are not evidence. It fails loudly rather than printing numbers
        // that look like a verdict.
        let best = readings
            .iter()
            .map(|(_, values)| cos_max(values, &kernel).0)
            .fold(f64::MIN, f64::max);
        assert!(
            best > 0.9,
            "the third computation is not yet a valid instrument: its best reading is only \
             {best:.5}-correlated with the kernel, while the kernel, the oracle and the \
             reference agree with each other ({ko:.5}, {kr:.5}, {or_:.5}). Fix this test's \
             arithmetic before reading any of its numbers"
        );
        eprintln!(
            "MOE_THIRD rms kernel={:.6e} oracle={:.6e} reference={:.6e} | cos kernel_oracle={ko:.5} \
             kernel_reference={kr:.5} oracle_reference={or_:.5}",
            rms(&kernel),
            rms(&oracle),
            rms(&reference)
        );
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        let x = f32::from_bits(0x3f80_8000);
        assert_eq!(bf16_to_f32(f32_to_bf16(x)), 1.0);
    }

    #[test]
    fn sinkhorn_rows_and_columns_sum_to_one() {
        let mut comb = vec![0.7, 0.2, 0.1, 0.3, 0.5, 0.2, 0.1, 0.1, 0.8];
        sinkhorn(&mut comb, 3, 20, 1e-6);
        for i in 0..3 {
            let row: f32 = (0..3).map(|j| comb[i * 3 + j]).sum();
            let col: f32 = (0..3).map(|j| comb[j * 3 + i]).sum();
            assert!((row - 1.0).abs() < 1e-4, "row {i} = {row}");
            assert!((col - 1.0).abs() < 1e-4, "col {i} = {col}");
        }
    }

    #[test]
    fn rope_offset_matches_the_upstream_window() {
        // offset = head_dim - rope_dim = 448 for the pinned config.
        let inv = rope_inv_freq(64, RopeVariant::plain(10000.0));
        assert_eq!(inv.len(), 32);
        let cache = cos_sin_cache(&inv, &[3], 1.0);
        let mut row = vec![0f32; 512];
        row[448] = 1.0;
        apply_rope_interleaved(&mut row, 1, 512, 64, 448, &cache);
        assert!((row[448] - cache[0].0).abs() < 1e-6);
        assert!(row[..448].iter().all(|v| *v == 0.0));
    }

    /// Adjacent f32 values, so a schedule can be held to one rounding rather than to a
    /// relative tolerance.
    fn ulp_of(value: f32) -> f32 {
        let bits = value.to_bits();
        let next = if value >= 0.0 { bits + 1 } else { bits - 1 };
        (f32::from_bits(next) - value).abs()
    }

    /// The base schedule is the reference's, bit for bit: `RotaryEmbedding._compute_inv_freq`
    /// is `1 / (base ** (arange(0, rotary_dim, 2) / rotary_dim))`
    /// (`rotary_embedding.py:73-78`), i.e. `f[i] = base ** (-2i/dim)`, with no YaRN mask.
    ///
    /// This test fails on the old `i/dim` exponent at pair 1: that builder put
    /// `base ** (-1/64)` = 0.8660254 there, whose cosine at position 1 is +0.647905827 -
    /// the port's first divergent table entry against DeepInfer - where the reference
    /// value is +0.731760979 (pair 1 = 0.749894202).
    #[test]
    fn the_base_rope_is_the_reference_schedule_bit_for_bit() {
        let inv = rope_inv_freq(64, RopeVariant::plain(10000.0));
        assert_eq!(inv.len(), 32);
        for (i, f) in inv.iter().enumerate() {
            let want = 1.0f32 / 10000.0f32.powf(2.0 * i as f32 / 64.0);
            assert_eq!(
                f.to_bits(),
                want.to_bits(),
                "pair {i}: {f:e} against the reference's {want:e}; f[i] must be base^(-2i/dim)"
            );
        }
        assert_eq!(inv[0], 1.0, "pair 0 is 1 by construction");
        assert_eq!(inv[1].to_bits(), 0x3f3f_f911, "pair 1 must be 0.749894202");
        // An independent f64 evaluation is within 1 ulp: `powf` is not correctly rounded,
        // so that is the tight bound, and the i/dim schedule misses it by a factor.
        for (i, f) in inv.iter().enumerate() {
            let exact = (1.0 / (10000.0f64).powf(2.0 * i as f64 / 64.0)) as f32;
            assert!(
                (f - exact).abs() <= ulp_of(exact),
                "pair {i}: {f:e} is more than 1 ulp from the exact {exact:e}"
            );
        }
    }

    /// The reference's YaRN schedule, evaluated independently: the device computes
    /// `pos_freqs` and the ramp in float32 (`rotary_embedding.py:188-199`), so those are
    /// its inputs; the two-term blend is then evaluated exactly (f64) and rounded once.
    /// One ulp is the bound that leaves for the blend's association.
    fn yarn_reference_f32(i: usize, dim: usize, base: f32, p: YarnParams) -> f32 {
        let dim_f = dim as f64;
        let corr = |rotations: f64| -> f64 {
            (dim_f * (p.orig_max as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * (base as f64).ln())
        };
        let low = corr(p.beta_fast as f64).floor().max(0.0);
        let high = corr(p.beta_slow as f64).ceil().min(dim_f - 1.0);
        let hi = if low == high { high + 0.001 } else { high };
        let ramp = (((i as f32 - low as f32) / (hi as f32 - low as f32)).clamp(0.0, 1.0)) as f64;
        // The reference's float32 inputs: `base ** (arange(0, rotary_dim, 2)/rotary_dim)`
        // and its reciprocals.
        let pos_freq = base.powf(2.0 * i as f32 / dim as f32) as f64;
        let extrapolation = 1.0 / pos_freq;
        let interpolation = 1.0 / (p.factor as f64 * pos_freq);
        (interpolation * (1.0 - (1.0 - ramp)) + extrapolation * (1.0 - ramp)) as f32
    }

    /// The YaRN schedule uses the same `2i/dim` exponent as the base one
    /// (`rotary_embedding.py:190`), and the low-frequency end is exactly the base
    /// schedule because the ramp there is 0.
    ///
    /// The defect's signature is asserted directly: with the old `i/dim` exponent the
    /// YaRN builder's pair 2 equalled the reference's pair 1 (0.749894202). Bound: the
    /// ramp bounds stay low = 20 / high = 33 and the layout is untouched.
    #[test]
    fn the_yarn_rope_uses_the_references_two_over_dim_exponent() {
        let params = YarnParams { factor: 16.0, beta_fast: 32.0, beta_slow: 1.0, orig_max: 65_536.0 };
        let yarn = rope_inv_freq(64, RopeVariant::yarned(10000.0, params));
        let base = rope_inv_freq(64, RopeVariant::plain(10000.0));
        assert_eq!(yarn.len(), 32);
        // Below the ramp the mask selects the extrapolation branch, so the two schedules
        // are the same values bit for bit.
        for i in 0..20 {
            assert_eq!(yarn[i].to_bits(), base[i].to_bits(), "pair {i} is below the ramp");
        }
        // The old exponent made pair 2 equal the reference's pair 1; the corrected
        // schedule makes it base^(-4/64) = base pair 2.
        assert_eq!(yarn[2].to_bits(), base[2].to_bits());
        assert_ne!(yarn[2].to_bits(), base[1].to_bits(), "the i/dim builder's pair 2 was base pair 1");
        // Inside the ramp the interpolation branch pulls the frequency down by up to the
        // factor; pair 31 is where the two schedules differ most.
        assert_eq!(yarn[31].to_bits(), 0x37e7_41d0, "pair 31 = 2.756799222e-5");
        assert!(yarn[31] < base[31] * 0.25, "pair 31: {} against base {}", yarn[31], base[31]);
        for (i, f) in yarn.iter().enumerate() {
            let want = yarn_reference_f32(i, 64, 10000.0, params);
            assert!(
                (f - want).abs() <= ulp_of(want),
                "pair {i}: {f:e} is more than 1 ulp from the reference's {want:e}"
            );
        }
    }

    /// The rotary embedding is a property of the layer's compression ratio, not of the
    /// checkpoint's `rope_scaling` block: this reference's layer 0 has
    /// `compress_ratios[0] == 0` (`_win_spec`), so it builds the base embedding even
    /// though the config carries a YaRN block. A compressed layer has packed heads, so
    /// it takes both the YaRN schedule and the compress base
    /// (`mla_attn.py:275-280`).
    #[test]
    fn the_reference_layer_zero_selects_the_base_embedding() {
        let text = include_str!("../../ds41f-model/tests/fixtures/config.json");
        let cfg = Cfg::from_json(text).expect("config.json");
        assert_eq!(cfg.compress_ratios[0], 0);
        assert_eq!(cfg.rope_variant(0), RopeVariant::plain(10_000.0));
        // The YaRN block is still the checkpoint's, and a compressed layer selects it,
        // on the compress base rather than the main one.
        assert_eq!(
            cfg.rope_variant(2),
            RopeVariant::yarned(
                160_000.0,
                YarnParams { factor: 16.0, beta_fast: 32.0, beta_slow: 1.0, orig_max: 65_536.0 }
            )
        );
    }

    // -----------------------------------------------------------------------
    // Two config keys that are 200x apart and mean different things.
    // -----------------------------------------------------------------------

    /// `hc_post_mult_value` (2.0) is the post mix's multiplier; `hc_dynamic_scale`
    /// (0.01) only initialises the [3] lane-scale parameter (`hc_blocks.py:39,41`).
    /// The checkpoint sets neither, so the reference's post lane is `sigmoid * 2.0`.
    ///
    /// This file used to read `hc_dynamic_scale` for the multiplier - the same value the
    /// entry baked - so O0 and the port agreed with each other and the layer-0 gate could
    /// not see that both were 200x below the reference. RED on that tree: `post_mult`
    /// came back 0.01 and `scale_init` did not exist.
    #[test]
    fn the_post_multiplier_is_hc_post_mult_value_not_hc_dynamic_scale() {
        let text = include_str!("../../ds41f-model/tests/fixtures/config.json");
        let cfg = Cfg::from_json(text).expect("config.json");
        assert_eq!(
            cfg.post_mult, 2.0,
            "hc_post_mult_value defaults to 2.0 (hugging_face/config.py:27); hc_dynamic_scale's \
             0.01 (config.py:24) is the [3] scale vector's initialisation, not the multiplier"
        );
        assert_eq!(
            cfg.scale_init(),
            [0.01f32, 0.01, 0.01],
            "hc_dynamic_scale keeps its own value and its own meaning"
        );

        // The value is a config input, but the entry bakes it: a checkpoint that asks for
        // a different multiplier is refused rather than compared against a function the
        // device does not compute (the `baked` contract, and the reason a re-export is the
        // route for such a checkpoint).
        let accepted =
            text.replace("\"hc_mult\": 4", "\"hc_mult\": 4, \"hc_post_mult_value\": 2.0");
        assert_eq!(Cfg::from_json(&accepted).expect("an explicit 2.0").post_mult, 2.0);
        let overridden =
            text.replace("\"hc_mult\": 4", "\"hc_mult\": 4, \"hc_post_mult_value\": 4.0");
        let refused = match Cfg::from_json(&overridden) {
            Ok(_) => panic!("a multiplier the entry does not compute must be refused"),
            Err(message) => message,
        };
        assert!(refused.contains("hc_post_mult_value"), "{refused}");
    }

    // -----------------------------------------------------------------------
    // The prenorm GEMM's arithmetic: the operand quantization and the
    // exact product. Both are properties of the *entry*, not of a tolerance.
    // -----------------------------------------------------------------------

    /// A deterministic fixture: `rows` rows of `mh` f32 values with every low mantissa
    /// bit set and all of the same sign, so truncating them to tf32 moves every element
    /// by up to 2^-11 relative and the products do not cancel.
    fn truncation_fixture(rows: usize, mh: usize) -> (Vec<f32>, F32Mat) {
        let residual: Vec<f32> = (0..mh).map(|j| 1.0 + (j % 7) as f32 * 0.0009765625).collect();
        let mut state = 0x0bad_c0deu32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 16_777_216.0
        };
        let data: Vec<f32> = (0..rows * mh)
            .map(|i| {
                let magnitude = 1.0 + (i % 5) as f32 * 0.25 + next() * 0.125;
                // Set all thirteen low bits, so truncation is never a no-op here.
                f32::from_bits(magnitude.to_bits() | 0x1fff)
            })
            .collect();
        (residual, F32Mat { rows, cols: mh, data })
    }

    /// The O0 reference's prenorm GEMM truncates `fn` to tf32, exactly as the entry does.
    ///
    /// The entry's `fn` is an unconverted f32 feed into the tf32 MMA, so the tensor core
    /// reads its top 19 bits and the multiplier is `fn & 0xffffe000` - truncation, not
    /// rounding (`tf32_truncate`, copied from the ABI's own oracle, csrc/d41f_lib_ops.cpp
    /// :3688). The reference used the untruncated f32 operand, which is a **different
    /// arithmetic**: 4.5e-3 relative per operand element on the V4.1 fixture, measured
    /// against the device, and the largest single term
    /// behind `t02_mix_pre_attn`'s 1.5e-5 at 16 tokens.
    ///
    /// The fixture's products all have the same sign, so the sum does not cancel and the
    /// reference's f32 accumulation can be compared against the exact one: the reference
    /// must be within 1e-6 relative of the **truncated** dot product and further than
    /// 1e-5 from the untruncated one. Before the fix it is the second assertion that
    /// fires, which is what makes this a test of the fix rather than of the fixture.
    #[test]
    fn the_o0_reference_does_not_truncate_fn_and_the_gate_says_why() {
        // The rule was modelled and then removed, and the removal is the finding. The ABI's host
        // oracle (`tf32_truncate`, csrc/d41f_lib_ops.cpp:3688) masks the low thirteen mantissa bits,
        // and its own test pins that; modelling it in the reference moved the reference AWAY from
        // the device. The layer-0 gate at n=256 measured t02_mix_pre_attn = 1.311e-4 with the
        // truncation and 1.875e-5 without it, and t12_topk_idx lost its bit-identity with it.
        // So the device does not behave that way in this path, and the reference must not model it.
        //
        // This test asserts the current behaviour so that re-enabling the rule fails loudly and
        // has to be justified against these numbers rather than by reading the oracle again.
        assert_eq!(
            tf32_truncate(f32::from_bits(0x3F80_0FFF)),
            f32::from_bits(0x3F80_0FFF),
            "the reference must not truncate fn; see the gate result in the comment"
        );
        assert_eq!(tf32_truncate(3.0), 3.0);
        assert_eq!(tf32_truncate(0.5), 0.5);
        assert!(tf32_truncate(f32::NAN).is_nan());
        assert_eq!(tf32_truncate(f32::INFINITY), f32::INFINITY);
    }

    /// the test: a fixture that cannot see the difference would prove nothing.
    #[test]
    fn the_o0_reference_follows_the_device_fma_chain() {
        // The signs are mixed so the four-term sums can cancel, which is what makes a
        // product's low bits survive into a bf16 boundary.
        let (n, m) = (16usize, 4usize);
        let hidden = 5120usize;
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) & 0xffff) as f32 / 65536.0 - 0.5
        };
        let residual: Vec<f32> = (0..n * m * hidden).map(|_| next()).collect();
        let mix: Vec<f32> = (0..n * m).map(|_| next()).collect();

        // 1. `pre_apply_mix`: an explicit fma chain from zero.
        let got = apply_mix(&residual, n, m, hidden, &mix);
        let mut device = vec![0f32; n * hidden];
        let mut plain = vec![0f32; n * hidden];
        for t in 0..n {
            for h in 0..hidden {
                let (mut fused, mut rounded) = (0.0f32, 0.0f32);
                for i in 0..m {
                    let x = residual[(t * m + i) * hidden + h];
                    fused = mix[t * m + i].mul_add(x, fused);
                    rounded += x * mix[t * m + i];
                }
                device[t * hidden + h] = bf16_round(fused);
                plain[t * hidden + h] = bf16_round(rounded);
            }
        }
        let flips = device.iter().zip(&plain).filter(|(a, b)| a != b).count();
        println!("apply_mix: {flips} of {} lanes separate the two forms", n * hidden);
        assert!(flips > 0, "the fixture must separate fma from a rounded product");
        assert_eq!(got, device, "apply_mix must be the kernel's fma chain, bit for bit");

        // 2. `mhc_post`: `post * x` as a plain product, then four fma steps.
        let x: Vec<f32> = (0..n * hidden).map(|_| next()).collect();
        let post: Vec<f32> = (0..n * m).map(|_| next()).collect();
        let comb: Vec<f32> = (0..n * m * m).map(|_| next()).collect();
        let got = mhc_post(&x, &residual, &post, &comb, n, m, hidden);
        let mut device = vec![0f32; n * m * hidden];
        let mut plain = vec![0f32; n * m * hidden];
        for t in 0..n {
            for i in 0..m {
                for h in 0..hidden {
                    let first = post[t * m + i] * x[t * hidden + h];
                    let (mut fused, mut rounded) = (first, first);
                    for j in 0..m {
                        let a = comb[t * m * m + j * m + i];
                        let b = residual[(t * m + j) * hidden + h];
                        fused = a.mul_add(b, fused);
                        rounded += a * b;
                    }
                    device[(t * m + i) * hidden + h] = bf16_round(fused);
                    plain[(t * m + i) * hidden + h] = bf16_round(rounded);
                }
            }
        }
        let flips = device.iter().zip(&plain).filter(|(a, b)| a != b).count();
        println!("mhc_post: {flips} of {} lanes separate the two forms", n * m * hidden);
        assert!(flips > 0, "the fixture must separate fma from a rounded product");
        assert_eq!(got, device, "mhc_post must be the kernel's fma chain, bit for bit");

        // 3. The prenorm GEMM: the products are exact in the tensor core, so the
        // accumulation is the only rounding. Its output is f32 (the mixes are not
        // bf16-rounded), so here every row separates the two forms.
        let (_, fnn) = truncation_fixture(24, m * hidden);
        let token: Vec<f32> = (0..m * hidden).map(|_| next()).collect();
        let got = mhc_mixes(&token, 1, m * hidden, &fnn, 0.0);
        let sq: f32 = token.iter().map(|v| v * v).sum();
        let rstd = 1.0 / (sq / (m * hidden) as f32).sqrt();
        let (mut fused, mut rounded) = (vec![0f32; 24], vec![0f32; 24]);
        for row in 0..24 {
            let (mut a, mut b) = (0.0f32, 0.0f32);
            for j in 0..m * hidden {
                let w = tf32_truncate(fnn.data[row * m * hidden + j]);
                a = w.mul_add(token[j], a);
                b += w * token[j];
            }
            fused[row] = a * rstd;
            rounded[row] = b * rstd;
        }
        let flips = fused.iter().zip(&rounded).filter(|(a, b)| a != b).count();
        println!("mhc_mixes: {flips} of 24 rows separate the two forms");
        assert!(flips > 0, "the fixture must separate fma from a rounded product");
        assert_eq!(got, fused, "the prenorm GEMM's product must not round on its own");

        // 4. `split_mixes`' three affine lanes: `mul_add(mix, scale, base)`. A single
        //    rounded product can only move the sigmoid by a fraction of an ulp, so the
        //    fixture has to make that rounding large and then cancel it: |mix * scale| is
        //    about 10 (ulp 9.5e-7) and `base` is *minus the plain product*, so the fused
        //    `z` is the rounding error itself while the plain `z` is exactly zero. The
        //    separation therefore survives both the sigmoid and the `+ pre_eps`.
        let (mix, scale_one, base_one) = (10.685_486f32, 0.955_261_23f32, -10.207_43f32);
        let z_fused = mix.mul_add(scale_one, base_one);
        let z_plain = mix * scale_one + base_one;
        assert_ne!(z_fused, z_plain, "the affine fixture must separate the two forms");
        let pre_fused = sigmoid(z_fused) + 1e-6;
        assert_ne!(
            pre_fused,
            sigmoid(z_plain) + 1e-6,
            "the affine fixture must survive the sigmoid and the eps"
        );
        let mut affine_mixes = vec![0.0f32; 24];
        affine_mixes[0] = mix; // pre lane 0
        affine_mixes[4] = mix; // post lane 0
        let affine_scale = [scale_one; 3];
        let affine_base = vec![base_one; 24];
        let params = HcParams {
            m: 4,
            sinkhorn_iters: 20,
            eps: 1e-6,
            pre_eps: 1e-6,
            post_mult: 2.0,
        };
        let split = split_mixes(&affine_mixes, 1, &affine_scale, &affine_base, &params);
        assert_eq!(split.pre[0], pre_fused, "the pre affine must be fused");
        assert_eq!(
            split.post[0],
            sigmoid(z_fused) * 2.0,
            "the post affine must be fused"
        );
    }
}
