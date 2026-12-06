//! S1 W-B -- device-side native FP8/FP4 weight layout (host construction).
//!
//! W-A left dense FP8 as a host Q8_0 requant (W-A.7): the f16 block scale of
//! Q8_0 caps the W2 L-inf at 1.14 x 2^-8 (measured 0.00446). W-B instead keeps
//! the official bytes in a layout the SM100 tensor-core path can consume:
//!
//!   * dense linear  = E4M3 [out, in] bytes unchanged + packed UE8M0 scale
//!     factors (one E8M0 exponent per 128x128 tile, gran_mn = gran_k = 128);
//!   * routed expert = official packed E2M1 [out, in/2] bytes unchanged +
//!     packed UE8M0 scale factors (one per 32 packed elements, gran_k = 32).
//!
//! Packed-SF byte recipe (from
//! `deep_gemm::layout::transform_sf_into_required_layout` /
//! `get_mn_major_tma_aligned_packed_ue8m0_tensor`):
//!
//!   in  fp32 scale [mn, sf_k]  (gran_mn broadcast first)
//!   out int32      [mn, packed_sf_k], packed_sf_k = ceil(sf_k/4)
//!       stride = {1, tma_mn}, tma_mn = align(mn, 4)   (MN-major)
//!       ue8m0  = fp32_bits >> 23
//!       packed = v0 | v1<<8 | v2<<16 | v3<<24         (little-endian K runs)
//!
//! The official scale is already E8M0, so `fp32_bits >> 23` on the
//! equivalent fp32 value is the exponent byte itself; the packing above is the
//! exact byte-level result. Padding rows (mn -> align(mn,4)) and a K tail past
//! `sf_k` are zero-filled so they decode as 2^-127, never 0xFF (NaN).
//!
//! ## Default-off boundary
//!
//! Everything here is off the converted-file path: it is host
//! construction plus an explicit device upload entry point that the W-D
//! tensor-core GEMM wires in. It allocates each tensor through
//! `DeviceBuf::from_bytes`, i.e. the same weight-VRAM budget /
//! pinned-fallback path as every other weight, and it never rewrites an
//! existing `MatW`, staging, tier or EP arena contiguous layout. No
//! `crates/**` change is involved.

use super::{e4m3_to_f32, e8m0_to_f32, f32_to_bf16, NativeCheckpoint, Result};
use ig_kernels::DeviceBuf;
use std::path::Path;

/// Official dense FP8 block edge (E8M0 scale per 128x128 tile).
pub const FP8_GRAN: usize = 128;
/// Official MXFP4 expert K block (E8M0 scale per 32 packed elements).
pub const MXFP4_GRAN_K: usize = 32;

/// DeepGEMM int32 packed-SF TMA alignment (16 bytes / 4 bytes per word).
const TMA_ALIGN_WORDS: usize = 4;

/// Round `n` up to a multiple of `a`.
#[inline]
pub fn align_up(n: usize, a: usize) -> usize {
    debug_assert!(a > 0);
    n.div_ceil(a) * a
}

/// Pack a row-major E8M0 block scale `[ceil(mn/gran_mn), sf_k]` into the
/// DeepGEMM MN-major, TMA(4)-aligned int32 layout: `align(mn,4) * ceil(sf_k/4)`
/// words, word `p*tma_mn + m` holds the K-run `4p..4p+3` of row `m` in
/// bytes 0..3 (little-endian). Zero-fills the K tail and the MN padding.
pub fn pack_ue8m0_mn_major(
    sf: &[u8],
    mn: usize,
    sf_k: usize,
    gran_mn: usize,
) -> Result<Vec<u32>> {
    if gran_mn == 0 {
        return Err("pack_ue8m0_mn_major: gran_mn must be non-zero".to_string().into());
    }
    let mn_blk = mn.div_ceil(gran_mn);
    let want = mn_blk
        .checked_mul(sf_k)
        .ok_or_else(|| "pack_ue8m0_mn_major: mn_blk*sf_k overflows".to_string())?;
    if sf.len() != want {
        return Err(format!(
            "pack_ue8m0_mn_major: scale has {} bytes, expected ceil({mn}/{gran_mn})*{sf_k} = {want}",
            sf.len()
        )
        .into());
    }
    let tma_mn = align_up(mn, TMA_ALIGN_WORDS);
    let packed_sf_k = sf_k.div_ceil(4);
    let mut out = vec![0u32; tma_mn * packed_sf_k];
    for p in 0..packed_sf_k {
        let k0 = p * 4;
        for m in 0..mn {
            let base = (m / gran_mn) * sf_k;
            let mut w = 0u32;
            let mut j = 0usize;
            while j < 4 && k0 + j < sf_k {
                w |= (sf[base + k0 + j] as u32) << (8 * j);
                j += 1;
            }
            out[p * tma_mn + m] = w;
        }
    }
    Ok(out)
}

/// Inverse of `pack_ue8m0_mn_major`: recover the per-row E8M0 exponent
/// matrix `[mn, sf_k]` (the gran_mn-broadcast expansion). Used by the W2
/// dequant and by the truth cross-check.
pub fn unpack_ue8m0_mn_major(packed: &[u32], mn: usize, sf_k: usize) -> Result<Vec<u8>> {
    let tma_mn = align_up(mn, TMA_ALIGN_WORDS);
    let packed_sf_k = sf_k.div_ceil(4);
    let want = tma_mn
        .checked_mul(packed_sf_k)
        .ok_or_else(|| "unpack_ue8m0_mn_major: tma_mn*packed_sf_k overflows".to_string())?;
    if packed.len() < want {
        return Err(format!(
            "unpack_ue8m0_mn_major: has {} words, expected at least {want}",
            packed.len()
        )
        .into());
    }
    let mut out = vec![0u8; mn * sf_k];
    for p in 0..packed_sf_k {
        let k0 = p * 4;
        for m in 0..mn {
            let w = packed[p * tma_mn + m];
            let mut j = 0usize;
            while j < 4 && k0 + j < sf_k {
                out[m * sf_k + k0 + j] = ((w >> (8 * j)) & 0xFF) as u8;
                j += 1;
            }
        }
    }
    Ok(out)
}

/// Little-endian bytes of a packed int32 word vector (the exact device blob).
pub fn packed_sf_bytes(packed: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(packed.len() * 4);
    for w in packed {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Dequantize an E4M3 weight through the packed-SF path: element
/// `(r,c) = e4m3(w[r,c]) * e8m0(sf[r, c/gran_k])`, where `sf` is unpacked
/// from the MN-major packed words. This is the W2 path; a wrong packing (byte
/// order or K/MN transpose) changes the exponents and fails the gate.
pub fn dequant_fp8_from_packed_sf(
    weight: &[u8],
    packed: &[u32],
    rows: usize,
    cols: usize,
    gran_k: usize,
) -> Result<Vec<f32>> {
    if gran_k == 0 {
        return Err("dequant_fp8_from_packed_sf: gran_k must be non-zero".to_string().into());
    }
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| "dequant_fp8_from_packed_sf: rows*cols overflows".to_string())?;
    if weight.len() != n {
        return Err(format!(
            "dequant_fp8_from_packed_sf: weight has {} bytes, expected {n}",
            weight.len()
        )
        .into());
    }
    let sf_k = cols.div_ceil(gran_k);
    let sf = unpack_ue8m0_mn_major(packed, rows, sf_k)?;
    let mut out = vec![0f32; n];
    for r in 0..rows {
        for c in 0..cols {
            let s = e8m0_to_f32(sf[r * sf_k + c / gran_k]);
            out[r * cols + c] = e4m3_to_f32(weight[r * cols + c]) * s;
        }
    }
    Ok(out)
}

/// A dense native FP8 weight: unchanged official E4M3 bytes plus the packed
/// MN-major TMA-aligned UE8M0 scale factors. This is the host-side image of
/// the exact device blob W-D uploads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeFp8Layout {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub gran_mn: usize,
    pub gran_k: usize,
    pub sf_k: usize,
    pub tma_mn: usize,
    pub packed_sf_k: usize,
    /// `rows * cols` E4M3 bytes, official row-major order (unmodified).
    pub weight: Vec<u8>,
    /// `tma_mn * packed_sf_k` int32 words, MN-major.
    pub sf_packed: Vec<u32>,
}

impl NativeFp8Layout {
    /// Build the native layout for one official dense FP8 weight. Reads the
    /// weight and its `.scale` sibling straight from the checkpoint; the
    /// weight bytes are copied verbatim (no requant), the scale is packed.
    pub fn build(ckpt: &NativeCheckpoint, name: &str) -> Result<Self> {
        let shape = ckpt.shape(name)?;
        if shape.len() != 2 {
            return Err(format!("{name}: expected a 2-D dense weight, got {shape:?}").into());
        }
        let rows = shape[0] as usize;
        let cols = shape[1] as usize;
        let scale_name = super::weight_scale_sibling(name)
            .ok_or_else(|| format!("{name}: no .scale sibling"))?;
        let weight = ckpt.read(name)?;
        let scale = ckpt.read(&scale_name)?;
        let sf_k = cols.div_ceil(FP8_GRAN);
        let packed = pack_ue8m0_mn_major(&scale, rows, sf_k, FP8_GRAN)?;
        Ok(NativeFp8Layout {
            name: name.to_string(),
            rows,
            cols,
            gran_mn: FP8_GRAN,
            gran_k: FP8_GRAN,
            sf_k,
            tma_mn: align_up(rows, TMA_ALIGN_WORDS),
            packed_sf_k: sf_k.div_ceil(4),
            weight,
            sf_packed: packed,
        })
    }

    /// Bytes the device buffer needs for the packed SF.
    pub fn sf_bytes_len(&self) -> usize {
        self.sf_packed.len() * 4
    }

    /// W2: dequant through the packed layout.
    pub fn dequant(&self) -> Result<Vec<f32>> {
        dequant_fp8_from_packed_sf(&self.weight, &self.sf_packed, self.rows, self.cols, self.gran_k)
    }
}

/// An expert native MXFP4 weight: unchanged official packed E2M1 bytes plus
/// packed UE8M0 scale factors (gran_k = 32).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeMxfp4Layout {
    pub name: String,
    pub rows: usize,
    /// Packed E2M1 bytes per row (`in/2`).
    pub cols_packed: usize,
    pub gran_k: usize,
    pub sf_k: usize,
    pub tma_mn: usize,
    pub packed_sf_k: usize,
    /// `rows * cols_packed` official packed E2M1 bytes (unmodified).
    pub weight: Vec<u8>,
    pub sf_packed: Vec<u32>,
}

impl NativeMxfp4Layout {
    /// Build the native layout for one official routed-expert tensor.
    pub fn build(ckpt: &NativeCheckpoint, name: &str) -> Result<Self> {
        let shape = ckpt.shape(name)?;
        if shape.len() != 2 {
            return Err(format!("{name}: expected a 2-D expert weight, got {shape:?}").into());
        }
        let rows = shape[0] as usize;
        let cols_packed = shape[1] as usize;
        if cols_packed % 16 != 0 {
            return Err(format!(
                "{name}: packed columns {cols_packed} are not a multiple of 16 (in/32)"
            )
            .into());
        }
        let scale_name = super::weight_scale_sibling(name)
            .ok_or_else(|| format!("{name}: no .scale sibling"))?;
        let weight = ckpt.read(name)?;
        let scale = ckpt.read(&scale_name)?;
        let sf_k = cols_packed / 16; // in/32, with in = cols_packed*2
        let packed = pack_ue8m0_mn_major(&scale, rows, sf_k, 1)?;
        Ok(NativeMxfp4Layout {
            name: name.to_string(),
            rows,
            cols_packed,
            gran_k: MXFP4_GRAN_K,
            sf_k,
            tma_mn: align_up(rows, TMA_ALIGN_WORDS),
            packed_sf_k: sf_k.div_ceil(4),
            weight,
            sf_packed: packed,
        })
    }

    pub fn sf_bytes_len(&self) -> usize {
        self.sf_packed.len() * 4
    }
}

/// The uploaded form of a native layout: two device allocations on the weight
/// budget path (VRAM while it lasts, mapped-pinned host on overflow), exactly
/// like every other resident weight. Separate from the EP/staging arenas, so
/// no existing contiguous expert layout is disturbed.
pub struct DeviceNativeWeight {
    pub weight: DeviceBuf,
    pub sf: DeviceBuf,
}

impl DeviceNativeWeight {
    /// Upload the raw weight bytes and the packed-SF blob.
    pub fn upload(weight: &[u8], sf_packed: &[u32]) -> Result<Self> {
        let w = DeviceBuf::from_bytes(weight)?;
        let sf = DeviceBuf::from_bytes(&packed_sf_bytes(sf_packed))?;
        Ok(DeviceNativeWeight { weight: w, sf })
    }

    /// D2H the two buffers and compare bit for bit against the host image;
    /// fail-loud on any mismatch (layout/align regression on the device).
    pub fn verify(&self, weight: &[u8], sf_packed: &[u32]) -> Result<()> {
        let mut wb = vec![0u8; weight.len()];
        self.weight.read(0, &mut wb)?;
        if wb != weight {
            return Err(
                "device native layout: weight bytes differ after round-trip".to_string().into(),
            );
        }
        let want = packed_sf_bytes(sf_packed);
        let mut sb = vec![0u8; want.len()];
        self.sf.read(0, &mut sb)?;
        if sb != want {
            return Err(
                "device native layout: packed SF bytes differ after round-trip".to_string().into(),
            );
        }
        Ok(())
    }
}

/// Deterministic W-A.7 sample set: the five dense tensors the W2 gate used.
pub fn default_dense_samples() -> Vec<String> {
    [
        "layers.0.attn.wq_a.weight",
        "layers.0.attn.wq_b.weight",
        "layers.0.ffn.shared_experts.w3.weight",
        "layers.1.attn.wq_a.weight",
        "layers.20.ffn.shared_experts.w2.weight",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// Deterministic W-A.7 sample set: two routed-expert tensors.
pub fn default_expert_samples() -> Vec<String> {
    [
        "layers.0.ffn.experts.0.w1.weight",
        "layers.5.ffn.experts.3.w2.weight",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 0xF) as usize] as char);
    }
    out
}

/// Max / p99 / p999 |bf16(a)-bf16(b)| normalised by max|bf16(a)|, plus the
/// exact-bf16 match fraction. Mirrors the W-A.7 Python W2 statistic so the
/// dense number is directly comparable.
fn bf16_gap_stats(a: &[f32], b: &[f32]) -> (f32, f32, f32, f32) {
    let n = a.len().min(b.len());
    let mut amax = 0f32;
    for &x in a.iter().take(n) {
        amax = amax.max(x.abs());
    }
    let den = amax.max(1e-30);
    let mut rel = Vec::with_capacity(n);
    let mut equal = 0usize;
    let mut maxv = 0f32;
    for i in 0..n {
        let av = f32::from_bits((f32_to_bf16(a[i]) as u32) << 16);
        let bv = f32::from_bits((f32_to_bf16(b[i]) as u32) << 16);
        if av == bv {
            equal += 1;
        }
        let r = (av - bv).abs() / den;
        if r > maxv {
            maxv = r;
        }
        rel.push(r);
    }
    let mut quant = |q: f64| -> f32 {
        if rel.is_empty() {
            return 0.0;
        }
        let idx = ((rel.len() - 1) as f64 * q) as usize;
        let (_, v, _) = rel.select_nth_unstable_by(idx, |x, y| x.total_cmp(y));
        *v
    };
    let p99 = quant(0.99);
    let p999 = quant(0.999);
    (maxv, p99, p999, equal as f32 / n.max(1) as f32)
}

/// Build the native layouts for the requested samples, run the W2 dense /
/// expert checks, optionally upload each to the device and verify the
/// round-trip, and return a compact JSON report. The `packed_sf` array is
/// the byte-level dump the independent Python truth checker consumes.
pub fn native_layout_report(
    dir: &Path,
    dense_samples: &[String],
    expert_samples: &[String],
    with_device: bool,
) -> Result<serde_json::Value> {
    let (ckpt, census) = super::load_safetensors_dir(dir)?;
    let mut dense_json = Vec::new();
    let mut expert_json = Vec::new();
    let mut dump = Vec::new();
    let mut dense_all_ok = true;
    let mut expert_all_ok = true;

    for name in dense_samples {
        if ckpt.tensor(name).is_none() {
            dense_all_ok = false;
            dense_json.push(serde_json::json!({"name": name, "present": false, "ok": false}));
            continue;
        }
        let layout = NativeFp8Layout::build(&ckpt, name)?;
        let got = layout.dequant()?;
        let reference = super::dequant_official_dense(&ckpt, name)?;
        let (linf, p99, p999, equal_frac) = bf16_gap_stats(&reference, &got);
        let ok = linf <= 2.0f32.powi(-8);
        dense_all_ok &= ok;
        let device_ok = if with_device {
            let dev = DeviceNativeWeight::upload(&layout.weight, &layout.sf_packed)?;
            let v = dev.verify(&layout.weight, &layout.sf_packed).is_ok();
            dense_all_ok &= v;
            v
        } else {
            true
        };
        dense_json.push(serde_json::json!({
            "name": name,
            "present": true,
            "rows": layout.rows,
            "cols": layout.cols,
            "gran_mn": layout.gran_mn,
            "gran_k": layout.gran_k,
            "sf_k": layout.sf_k,
            "tma_mn": layout.tma_mn,
            "packed_sf_k": layout.packed_sf_k,
            "weight_bytes": layout.weight.len(),
            "sf_bytes": layout.sf_bytes_len(),
            "linf_rel": linf,
            "p99_rel": p99,
            "p999_rel": p999,
            "bf16_equal_frac": equal_frac,
            "device_roundtrip": device_ok,
            "ok": ok,
        }));
        dump.push(serde_json::json!({
            "name": name,
            "kind": "dense",
            "rows": layout.rows,
            "sf_k": layout.sf_k,
            "gran_mn": layout.gran_mn,
            "gran_k": layout.gran_k,
            "tma_mn": layout.tma_mn,
            "packed_sf_k": layout.packed_sf_k,
            "words_hex": hex(&packed_sf_bytes(&layout.sf_packed)),
        }));
    }

    for name in expert_samples {
        if ckpt.tensor(name).is_none() {
            expert_all_ok = false;
            expert_json.push(serde_json::json!({"name": name, "present": false, "ok": false}));
            continue;
        }
        let layout = NativeMxfp4Layout::build(&ckpt, name)?;
        let scale_name = super::weight_scale_sibling(name)
            .ok_or_else(|| format!("{name}: no .scale sibling"))?;
        let official_scale = ckpt.read(&scale_name)?;
        let unpacked = unpack_ue8m0_mn_major(&layout.sf_packed, layout.rows, layout.sf_k)?;
        let packed_exact = ckpt.read(name)? == layout.weight;
        let scale_exact = official_scale == unpacked;
        let device_ok = if with_device {
            let dev = DeviceNativeWeight::upload(&layout.weight, &layout.sf_packed)?;
            let v = dev.verify(&layout.weight, &layout.sf_packed).is_ok();
            expert_all_ok &= v;
            v
        } else {
            true
        };
        let ok = packed_exact && scale_exact;
        expert_all_ok &= ok;
        expert_json.push(serde_json::json!({
            "name": name,
            "present": true,
            "rows": layout.rows,
            "cols_packed": layout.cols_packed,
            "gran_k": layout.gran_k,
            "sf_k": layout.sf_k,
            "tma_mn": layout.tma_mn,
            "packed_sf_k": layout.packed_sf_k,
            "packed_bit_exact": packed_exact,
            "scale_bit_exact": scale_exact,
            "device_roundtrip": device_ok,
            "ok": ok,
        }));
        dump.push(serde_json::json!({
            "name": name,
            "kind": "expert",
            "rows": layout.rows,
            "sf_k": layout.sf_k,
            "gran_mn": 1,
            "gran_k": layout.gran_k,
            "tma_mn": layout.tma_mn,
            "packed_sf_k": layout.packed_sf_k,
            "words_hex": hex(&packed_sf_bytes(&layout.sf_packed)),
        }));
    }

    let verdict = if dense_all_ok && expert_all_ok { "PASS" } else { "FAIL" };
    Ok(serde_json::json!({
        "gate": "W-B native FP8/FP4 device layout",
        "max_rel_gate": 2.0f32.powi(-8),
        "w0": {
            "shards": census.shards,
            "tensors": census.tensors,
            "coverage": census.coverage,
            "mtp": census.mtp,
            "payload": census.data_bytes,
        },
        "dense": dense_json,
        "expert": expert_json,
        "packed_sf": dump,
        "verdict": verdict,
    }))
}

/// DeepGEMM SM100 1D1D activation block edge for the E4M3 A operand
/// (gran_a in deep_gemm_cabi.h): one E8M0 exponent per 128x128 (row, K) tile,
/// packed with the same MN-major recipe as the weight scale.
pub const FP8_ACT_GRAN: usize = 128;

/// Largest finite E4M3 magnitude (float8_e4m3fn).
pub const E4M3_MAX: f32 = 448.0;

/// Round x to the nearest OCP float8_e4m3fn code (ties go to the even code,
/// out-of-range saturates to the largest finite 0x7E, NaN keeps 0x7F). The
/// nearest-code scan is the unambiguous reference the device encoder must
/// match byte for byte; it keeps +0/-0 exact.
pub fn f32_to_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    if x.is_nan() {
        return sign | 0x7F;
    }
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    let mut best = 0u8;
    let mut best_d = f32::INFINITY;
    for code in 0u8..=0x7E {
        let d = (e4m3_to_f32(code) - a).abs();
        if d < best_d || (d == best_d && code & 1 == 0) {
            best_d = d;
            best = code;
        }
    }
    sign | best
}

/// S1 W-E (D-S1-WE-FP8-ACT): the DeepGEMM A-operand image of a host activation
/// tile: E4M3 bytes m x k plus the packed UE8M0 SF blob
/// (align(m,4) * ceil(sf_k/4) int32 words, sf_k = ceil(k/128)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fp8ActLayout {
    pub m: usize,
    pub k: usize,
    pub gran: usize,
    pub act: Vec<u8>,
    pub sf: Vec<u8>,
    pub sf_packed: Vec<u32>,
    pub tma_mn: usize,
    pub packed_sf_k: usize,
}

/// Quantise a row-major f32 activation tile m x k into the exact DeepGEMM A
/// layout with one E8M0 exponent per gran_mn x gran_k block. The historical
/// lane is (128, 128); A-double-prime is (1, 128) and the faithful MXFP8 grain
/// is (1, 32). A block gets the smallest power-of-two E8M0 scale with
/// scale >= block_amax / 448, so x / scale never leaves the E4M3 range.
pub fn quantize_fp8_act_gran(
    x: &[f32],
    m: usize,
    k: usize,
    gran_mn: usize,
    gran_k: usize,
) -> Result<Fp8ActLayout> {
    if m == 0 || k == 0 {
        return Err("quantize_fp8_act: m and k must be non-zero".to_string().into());
    }
    if x.len() != m * k {
        return Err(
            format!("quantize_fp8_act: input has {} values, expected {m}*{k}", x.len()).into(),
        );
    }
    if gran_mn == 0 || gran_k == 0 {
        return Err("quantize_fp8_act: gran_mn and gran_k must be non-zero".to_string().into());
    }
    let gran = gran_k;
    let sf_k = k.div_ceil(gran_k);
    let rows = m.div_ceil(gran_mn);
    let mut act = vec![0u8; m * k];
    let mut sf = vec![0u8; rows * sf_k];
    for rb in 0..rows {
        let r0 = rb * gran_mn;
        let r1 = (r0 + gran_mn).min(m);
        for cb in 0..sf_k {
            let c0 = cb * gran_k;
            let c1 = (c0 + gran_k).min(k);
            let mut amax = 0f32;
            for r in r0..r1 {
                for c in c0..c1 {
                    amax = amax.max(x[r * k + c].abs());
                }
            }
            let e = if amax == 0.0 {
                0i32
            } else {
                let target = amax / E4M3_MAX;
                let mut e = target.log2().ceil() as i32;
                while (2f32).powi(e) < target {
                    e += 1;
                }
                while e > -126 && (2f32).powi(e - 1) >= target {
                    e -= 1;
                }
                e
            };
            let byte = (e + 127).clamp(0, 254) as u8;
            sf[rb * sf_k + cb] = byte;
            let scale = e8m0_to_f32(byte);
            for r in r0..r1 {
                for c in c0..c1 {
                    act[r * k + c] = f32_to_e4m3(x[r * k + c] / scale);
                }
            }
        }
    }
    let sf_packed = pack_ue8m0_mn_major(&sf, m, sf_k, gran_mn)?;
    Ok(Fp8ActLayout {
        m,
        k,
        gran,
        act,
        sf,
        sf_packed,
        tma_mn: align_up(m, TMA_ALIGN_WORDS),
        packed_sf_k: sf_k.div_ceil(4),
    })
}

/// The historical 128x128 (row, K) tile granularity (bit-identical wrapper).
pub fn quantize_fp8_act_block128(x: &[f32], m: usize, k: usize) -> Result<Fp8ActLayout> {
    quantize_fp8_act_gran(x, m, k, FP8_ACT_GRAN, FP8_ACT_GRAN)
}

/// Inverse of quantize_fp8_act_gran (E4M3 times the E8M0 block scale).
pub fn dequant_fp8_act_gran(
    act: &[u8],
    sf: &[u8],
    m: usize,
    k: usize,
    gran_mn: usize,
    gran_k: usize,
) -> Result<Vec<f32>> {
    if gran_mn == 0 || gran_k == 0 {
        return Err("dequant_fp8_act: gran_mn and gran_k must be non-zero".to_string().into());
    }
    let sf_k = k.div_ceil(gran_k);
    let rows = m.div_ceil(gran_mn);
    if act.len() != m * k {
        return Err(
            format!("dequant_fp8_act: act has {} bytes, expected {m}*{k}", act.len()).into(),
        );
    }
    if sf.len() != rows * sf_k {
        return Err(
            format!("dequant_fp8_act: sf has {} bytes, expected {rows}*{sf_k}", sf.len()).into(),
        );
    }
    let mut out = vec![0f32; m * k];
    for r in 0..m {
        for c in 0..k {
            out[r * k + c] = e4m3_to_f32(act[r * k + c])
                * e8m0_to_f32(sf[(r / gran_mn) * sf_k + c / gran_k]);
        }
    }
    Ok(out)
}

/// Inverse of quantize_fp8_act_block128 (E4M3 times the E8M0 block scale).
pub fn dequant_fp8_act_block128(act: &[u8], sf: &[u8], m: usize, k: usize) -> Result<Vec<f32>> {
    dequant_fp8_act_gran(act, sf, m, k, FP8_ACT_GRAN, FP8_ACT_GRAN)
}

/// Stage-2 T3 A-double-prime L1 caliber: the E4M3
/// encoding statistics of one scale granularity on one activation tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fp8ActGranStats {
    pub gran_mn: usize,
    pub gran_k: usize,
    /// Fraction of non-zero inputs whose E4M3 code is subnormal (exponent
    /// field 0, non-zero mantissa: |v| < 2^-6 of the block scale).
    pub frac_subnormal: f64,
    /// Fraction of non-zero inputs that round to E4M3 zero (|v| < 2^-10 of the
    /// block scale).
    pub frac_flushed: f64,
    /// RMS of (dequantised - original) over the whole tile.
    pub rms_vs_fp32: f64,
    /// Counts behind the fractions: non-zero inputs, their subnormal codes and
    /// their rounded-to-zero codes. A fraction alone cannot separate a real
    /// rounding-to-zero boundary from a threshold-caliber artefact (P3 of the
    /// A-double-prime ticket): the counts plus the two ratios below do.
    pub n_nonzero: u64,
    pub n_subnormal: u64,
    pub n_flushed: u64,
    /// Largest |x| / block_scale over the inputs that rounded to E4M3 zero.
    /// Every such input must satisfy ratio < 2^-10 (round-to-nearest of the
    /// shared block scale); anything above 2^-10 would mean the zero came from
    /// something other than the E4M3 rounding boundary.
    pub flush_ratio_max: f64,
    /// Largest |x| / block_scale over the subnormal codes (must lie in
    /// [2^-10, 2^-6) by the same argument).
    pub subnormal_ratio_max: f64,
}

/// Evaluate one granularity on a row-major f32 tile: the encoded statistics
/// (P2/P3) plus the dequantised values (the caller takes cross-granularity
/// RMS differences, which must not be re-derived from a different code path).
pub fn fp8_act_gran_stats(
    x: &[f32],
    m: usize,
    k: usize,
    gran_mn: usize,
    gran_k: usize,
) -> Result<(Fp8ActGranStats, Vec<f32>)> {
    let q = quantize_fp8_act_gran(x, m, k, gran_mn, gran_k)?;
    let deq = dequant_fp8_act_gran(&q.act, &q.sf, m, k, gran_mn, gran_k)?;
    let n = m * k;
    let sf_k = k.div_ceil(gran_k);
    let mut nz = 0u64;
    let mut subnormal = 0u64;
    let mut flushed = 0u64;
    let mut flush_ratio_max = 0f64;
    let mut subnormal_ratio_max = 0f64;
    let mut se = 0f64;
    for i in 0..n {
        let v = x[i];
        let code = q.act[i] & 0x7F;
        if v != 0.0 {
            nz += 1;
            // The block scale the encoder actually applied to this element is
            // read back from the encoder's own SF blob (no second reduction).
            let scale = e8m0_to_f32(q.sf[(i / k) / gran_mn * sf_k + (i % k) / gran_k]) as f64;
            let ratio = if scale > 0.0 { (v as f64).abs() / scale } else { 0.0 };
            if (1..0x08).contains(&code) {
                subnormal += 1;
                subnormal_ratio_max = subnormal_ratio_max.max(ratio);
            }
            if code == 0 {
                flushed += 1;
                flush_ratio_max = flush_ratio_max.max(ratio);
            }
        }
        let d = deq[i] as f64 - v as f64;
        se += d * d;
    }
    let denom = nz.max(1) as f64;
    Ok((
        Fp8ActGranStats {
            gran_mn,
            gran_k,
            frac_subnormal: subnormal as f64 / denom,
            frac_flushed: flushed as f64 / denom,
            rms_vs_fp32: (se / n.max(1) as f64).sqrt(),
            n_nonzero: nz,
            n_subnormal: subnormal,
            n_flushed: flushed,
            flush_ratio_max,
            subnormal_ratio_max,
        },
        deq,
    ))
}

/// RMS of (a - b) over two equal-length vectors (the L1 cross-granularity
/// differences of P3/P4).
pub fn rms_diff(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut se = 0f64;
    for i in 0..n {
        let d = a[i] as f64 - b[i] as f64;
        se += d * d;
    }
    (se / n as f64).sqrt()
}

/// The deterministic BF16 activation tile the device gate quantises, returned
/// as the raw little-endian BF16 bytes and the exactly-representable f32 view
/// (a BF16 value widened to f32 is exact, so both sides see the same numbers).
/// Shared with the per-row reduction regression test so the host-side negative
/// case and the on-device gate speak about the same input.
pub fn fp8_act_gate_input(rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut xb = Vec::with_capacity(rows * cols * 2);
    let mut xf = Vec::with_capacity(rows * cols);
    for i in 0..rows * cols {
        let u = (i as u32).wrapping_mul(2654435761).wrapping_add(0x9E37_79B9);
        let mag = match (u >> 28) & 7 {
            0 => 0.0f32,
            1 => (u & 0xFFFF) as f32 * 1.0e-30,
            2 => (u & 0x7FF) as f32 * 1.0e-3,
            3 => (u & 0x3FF) as f32,
            4 => (u & 0xFFFF) as f32 * 0.5,
            5 => 1.0 + (u & 0x3FF) as f32,
            6 => 100.0 + (u & 0xFF) as f32,
            _ => 448.0,
        };
        let v = if u & 0x8000_0000 != 0 { -mag } else { mag };
        let b = f32_to_bf16(v);
        xb.extend_from_slice(&b.to_le_bytes());
        xf.push(f32::from_bits((b as u32) << 16));
    }
    (xb, xf)
}

/// S1 W-E (D-S1-WE-FP8-ACT) device gate: run the CUDA activation quantiser on
/// a deterministic BF16 tile and compare the E4M3 bytes and packed UE8M0 words
/// against the matching host reference, then re-run for determinism.
///
/// per_row = false compares against quantize_fp8_act_block128 (the historical
/// 128x128 tile scale); per_row = true compares against
/// quantize_fp8_act_gran(..., 1, 128) (A-double-prime). This is the byte-level
/// self-proof that the per-row reduction lands where the host reference says,
/// and that the two granularities actually differ on the same input.
#[cfg(ig_fp8_gemm)]
pub fn fp8_act_quant_device_gate(
    rows: usize,
    cols: usize,
    per_row: bool,
) -> Result<serde_json::Value> {
    use ig_kernels::deepgemm_abi as dg;
    if rows == 0 || cols == 0 || cols % 128 != 0 {
        return Err("fp8_act_quant_device_gate: rows>0, cols multiple of 128".to_string().into());
    }
    let (xb, xf) = fp8_act_gate_input(rows, cols);
    let reference = if per_row {
        quantize_fp8_act_gran(&xf, rows, cols, 1, FP8_ACT_GRAN)?
    } else {
        quantize_fp8_act_block128(&xf, rows, cols)?
    };
    let x_dev = DeviceBuf::from_bytes(&xb)?;
    let mut bounds = DeviceBuf::alloc(2 * 4)?;
    bounds.write(0, ig_kernels::as_bytes(&[0i32, rows as i32]))?;
    let mut a = DeviceBuf::alloc(rows * cols)?;
    let mut sfa = DeviceBuf::alloc(reference.sf_packed.len() * 4)?;
    dg::quant_masked(
        &x_dev, dg::ACT_DTYPE_BF16, cols as u32, None, &bounds, 1, rows as u32,
        &mut a, &mut sfa, per_row,
    )?;
    let mut a2 = DeviceBuf::alloc(rows * cols)?;
    let mut sfa2 = DeviceBuf::alloc(reference.sf_packed.len() * 4)?;
    dg::quant_masked(
        &x_dev, dg::ACT_DTYPE_BF16, cols as u32, None, &bounds, 1, rows as u32,
        &mut a2, &mut sfa2, per_row,
    )?;
    let mut got_a = vec![0u8; rows * cols];
    a.read(0, &mut got_a)?;
    let sf_ref_bytes = packed_sf_bytes(&reference.sf_packed);
    let mut got_sf = vec![0u8; sf_ref_bytes.len()];
    sfa.read(0, &mut got_sf)?;
    let mut got_a2 = vec![0u8; rows * cols];
    a2.read(0, &mut got_a2)?;
    let mut got_sf2 = vec![0u8; sf_ref_bytes.len()];
    sfa2.read(0, &mut got_sf2)?;
    let act_mismatch = got_a.iter().zip(reference.act.iter()).filter(|(x, y)| x != y).count();
    let sf_mismatch = got_sf.iter().zip(sf_ref_bytes.iter()).filter(|(x, y)| x != y).count();
    let deterministic = got_a == got_a2 && got_sf == got_sf2;
    let ok = act_mismatch == 0 && sf_mismatch == 0 && deterministic;
    Ok(serde_json::json!({
        "gate": "W-E device FP8 activation quantization",
        "rows": rows,
        "cols": cols,
        "per_row": per_row,
        "gran_mn": if per_row { 1 } else { FP8_ACT_GRAN },
        "gran_k": reference.gran,
        "act_bytes": rows * cols,
        "act_mismatch": act_mismatch,
        "sf_words": reference.sf_packed.len(),
        "sf_mismatch": sf_mismatch,
        "deterministic": deterministic,
        "verdict": if ok { "PASS" } else { "FAIL" },
    }))
}

/// Stage-2 T3 determinism-lane package: the same byte-level device gate as
/// fp8_act_quant_device_gate, but on the REAL activation tile of a run (the one
/// the L1 dump captured) instead of a synthetic one. This closes the "device vs
/// host reference on this very tile" half of the L1 caliber question: the
/// host-reference cross-granularity RMS says the two granularities agree (they
/// must: an E8M0 scale is a power of two, so the E4M3 grid is invariant), but
/// only the device gate can say whether the device wrote what the reference
/// says. ACT_DTYPE_F32 keeps the tile exactly as the lane saw it.
#[cfg(ig_fp8_gemm)]
pub fn fp8_act_quant_device_gate_tile(
    x: &[f32],
    rows: usize,
    cols: usize,
    per_row: bool,
) -> Result<serde_json::Value> {
    use ig_kernels::deepgemm_abi as dg;
    if rows == 0 || cols == 0 || cols % 128 != 0 || x.len() != rows * cols {
        return Err(format!(
            "fp8_act_quant_device_gate_tile: rows>0, cols%128==0, x.len()==rows*cols (got {} vs {}*{})",
            x.len(),
            rows,
            cols
        )
        .into());
    }
    let reference = if per_row {
        quantize_fp8_act_gran(x, rows, cols, 1, FP8_ACT_GRAN)?
    } else {
        quantize_fp8_act_block128(x, rows, cols)?
    };
    let x_dev = DeviceBuf::from_bytes(ig_kernels::as_bytes(x))?;
    let mut bounds = DeviceBuf::alloc(2 * 4)?;
    bounds.write(0, ig_kernels::as_bytes(&[0i32, rows as i32]))?;
    let mut a = DeviceBuf::alloc(rows * cols)?;
    let mut sfa = DeviceBuf::alloc(reference.sf_packed.len() * 4)?;
    dg::quant_masked(
        &x_dev,
        dg::ACT_DTYPE_F32,
        cols as u32,
        None,
        &bounds,
        1,
        rows as u32,
        &mut a,
        &mut sfa,
        per_row,
    )?;
    let mut got_a = vec![0u8; rows * cols];
    a.read(0, &mut got_a)?;
    let sf_ref_bytes = packed_sf_bytes(&reference.sf_packed);
    let mut got_sf = vec![0u8; sf_ref_bytes.len()];
    sfa.read(0, &mut got_sf)?;
    let act_mismatch = got_a.iter().zip(reference.act.iter()).filter(|(x, y)| x != y).count();
    let sf_mismatch = got_sf.iter().zip(sf_ref_bytes.iter()).filter(|(x, y)| x != y).count();
    Ok(serde_json::json!({
        "gate": "Stage-2 T3 det-lane: device activation quantization on the real tile",
        "rows": rows,
        "cols": cols,
        "per_row": per_row,
        "gran_mn": if per_row { 1 } else { FP8_ACT_GRAN },
        "gran_k": reference.gran,
        "act_mismatch": act_mismatch,
        "sf_words": reference.sf_packed.len(),
        "sf_mismatch": sf_mismatch,
        "verdict": if act_mismatch == 0 && sf_mismatch == 0 { "PASS" } else { "FAIL" },
    }))
}

/// S1 W-E: build one layer's native expert arena from the official checkpoint,
/// upload it, and verify the device round-trip byte for byte.
pub fn native_arena_roundtrip(
    dir: &Path,
    layer: usize,
    experts: &[usize],
) -> Result<serde_json::Value> {
    let (ckpt, _census) = super::load_safetensors_dir(dir)?;
    let host = NativeExpertArena::build_layer(&ckpt, layer, experts)?;
    let dev = host.upload()?;
    let gate_ok = dev.gate.verify(&host.gate, &host.gate_sf).is_ok();
    let up_ok = dev.up.verify(&host.up, &host.up_sf).is_ok();
    let down_ok = dev.down.verify(&host.down, &host.down_sf).is_ok();
    let ok = gate_ok && up_ok && down_ok;
    Ok(serde_json::json!({
        "gate": "W-E native expert arena device round-trip",
        "layer": layer,
        "n_local": host.n_local,
        "gate_bytes": host.gate.len(),
        "gate_sf_words": host.gate_sf.len(),
        "up_bytes": host.up.len(),
        "down_bytes": host.down.len(),
        "gate_ok": gate_ok,
        "up_ok": up_ok,
        "down_ok": down_ok,
        "verdict": if ok { "PASS" } else { "FAIL" },
    }))
}

/// S1 W-E (D-S1-WE-FP8-ARENA): a per-card contiguous native expert arena.
///
/// One slot per local expert, in the caller's local-expert order; each slot is
/// the W-B NativeMxfp4Layout image (official packed E2M1 bytes + packed UE8M0
/// SF). Every routed expert has the same shape, so the arena is exactly the
/// [n_local, n, k] operand the DeepGEMM masked m-grouped launcher wants:
/// expert g's weights start at g * n * (k/2) bytes and its SF at
/// g * tma_mn * packed_sf_k words. Separate from MatW/staging/tier/EP arenas;
/// it never rewrites their contiguous layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeExpertArena {
    pub n_local: usize,
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
    pub gate_sf: Vec<u32>,
    pub up_sf: Vec<u32>,
    pub down_sf: Vec<u32>,
    pub gate_rows: usize,
    pub gate_cols_packed: usize,
    pub gate_sf_k: usize,
    pub gate_packed_sf_k: usize,
    pub gate_tma_mn: usize,
    pub down_rows: usize,
    pub down_cols_packed: usize,
    pub down_sf_k: usize,
    pub down_packed_sf_k: usize,
    pub down_tma_mn: usize,
    /// Stage-2 P2w (DS_EXPERT_DG=1): the zero-copy gate|up adjacency image.
    ///
    /// The P2 chain runs gate|up as ONE masked GEMM with N = 2H, so the two
    /// role slabs must be adjacent per expert: expert g holds gate rows
    /// [0, H) then up rows [H, 2H). This vector is that image, built directly
    /// from the per-expert layouts (no second copy of the separate slabs).
    /// `None` on the default path, where `gate`/`up` own the separate images
    /// byte for byte as before.
    pub merged_gate_up: Option<Vec<u8>>,
    /// Packed-SF twin of `merged_gate_up` in the launcher's p-major layout:
    /// expert g word block p covers gate rows then up rows, i.e. the merged
    /// tensor's `mn` axis is 2H and its word stride is `2*gate_tma_mn`.
    pub merged_gate_up_sf: Option<Vec<u32>>,
}

/// Validate the per-role expert lists exactly as `NativeExpertArena` has
/// always done (all roles same count, every expert within a role same shape,
/// gate and up sharing the one shape the merged operand needs).
fn check_expert_layouts(
    gate: &[NativeMxfp4Layout],
    up: &[NativeMxfp4Layout],
    down: &[NativeMxfp4Layout],
) -> Result<()> {
    if gate.is_empty() {
        return Err("NativeExpertArena: empty gate".to_string().into());
    }
    if gate.len() != up.len() || gate.len() != down.len() {
        return Err(format!(
            "NativeExpertArena: gate/up/down counts differ ({} / {} / {})",
            gate.len(),
            up.len(),
            down.len()
        )
        .into());
    }
    let same = |a: &NativeMxfp4Layout, b: &NativeMxfp4Layout| {
        a.rows == b.rows
            && a.cols_packed == b.cols_packed
            && a.sf_k == b.sf_k
            && a.tma_mn == b.tma_mn
            && a.packed_sf_k == b.packed_sf_k
    };
    for l in gate {
        if !same(&gate[0], l) {
            return Err("NativeExpertArena: gate shape mismatch".to_string().into());
        }
    }
    for l in up {
        if !same(&gate[0], l) {
            return Err("NativeExpertArena: up shape mismatch".to_string().into());
        }
    }
    for l in down {
        if !same(&down[0], l) {
            return Err("NativeExpertArena: down shape mismatch".to_string().into());
        }
    }
    Ok(())
}

impl NativeExpertArena {
    /// Concatenate per-expert W-B layouts. Gate and up share a shape, and all
    /// experts within one role must share a shape.
    pub fn from_layouts(
        gate: &[NativeMxfp4Layout],
        up: &[NativeMxfp4Layout],
        down: &[NativeMxfp4Layout],
    ) -> Result<Self> {
        check_expert_layouts(gate, up, down)?;
        let mut arc = NativeExpertArena {
            n_local: gate.len(),
            gate: Vec::new(),
            up: Vec::new(),
            down: Vec::new(),
            gate_sf: Vec::new(),
            up_sf: Vec::new(),
            down_sf: Vec::new(),
            gate_rows: gate[0].rows,
            gate_cols_packed: gate[0].cols_packed,
            gate_sf_k: gate[0].sf_k,
            gate_packed_sf_k: gate[0].packed_sf_k,
            gate_tma_mn: gate[0].tma_mn,
            down_rows: down[0].rows,
            down_cols_packed: down[0].cols_packed,
            down_sf_k: down[0].sf_k,
            down_packed_sf_k: down[0].packed_sf_k,
            down_tma_mn: down[0].tma_mn,
            merged_gate_up: None,
            merged_gate_up_sf: None,
        };
        for ((g, u), d) in gate.iter().zip(up.iter()).zip(down.iter()) {
            arc.gate.extend_from_slice(&g.weight);
            arc.gate_sf.extend_from_slice(&g.sf_packed);
            arc.up.extend_from_slice(&u.weight);
            arc.up_sf.extend_from_slice(&u.sf_packed);
            arc.down.extend_from_slice(&d.weight);
            arc.down_sf.extend_from_slice(&d.sf_packed);
        }
        Ok(arc)
    }

    /// Stage-2 P2w adjacency (zero extra residency): the same per-expert
    /// layouts assembled as one interleaved gate|up image per expert instead
    /// of two separate role images. The byte count is identical (gate + up)
    /// and no second copy is built, so the device residency is unchanged; only
    /// the order inside the one allocation differs, which is exactly what the
    /// merged N=2H P2 GEMM reads.
    ///
    /// Weight image per expert: gate rows [0, H) then up rows [H, 2H), i.e.
    /// `[g.weight][u.weight]` (each row is `cols_packed` bytes).
    /// SF image per expert: the packed word block p of gate then of up, so the
    /// merged `[G, 2H, packed]` descriptor's word stride is `2*tma_mn`.
    pub fn from_layouts_merged(
        gate: &[NativeMxfp4Layout],
        up: &[NativeMxfp4Layout],
        down: &[NativeMxfp4Layout],
    ) -> Result<Self> {
        check_expert_layouts(gate, up, down)?;
        let tma = gate[0].tma_mn;
        let row_words = gate[0].packed_sf_k;
        let merged_tma = align_up(2 * gate[0].rows, 4);
        if merged_tma != 2 * tma {
            return Err(format!(
                "NativeExpertArena: merged gate|up SF needs align(2H,4) == 2*align(H,4) \
                 (H={} tma={tma} merged_tma={merged_tma})",
                gate[0].rows
            )
            .into());
        }
        let per_expert_w = gate[0].rows * gate[0].cols_packed;
        let per_expert_sf = tma * row_words;
        // Build the interleaved image directly, so the load peak never holds a
        // separate gate|up copy next to it.
        let mut weight = Vec::with_capacity(gate.len() * 2 * per_expert_w);
        let mut sf = Vec::with_capacity(gate.len() * 2 * per_expert_sf);
        let mut down_sf = Vec::with_capacity(down.len() * down[0].tma_mn * down[0].packed_sf_k);
        for (g, u) in gate.iter().zip(up.iter()) {
            weight.extend_from_slice(&g.weight);
            weight.extend_from_slice(&u.weight);
            for p in 0..row_words {
                sf.extend_from_slice(&g.sf_packed[p * tma..(p + 1) * tma]);
                sf.extend_from_slice(&u.sf_packed[p * tma..(p + 1) * tma]);
            }
        }
        let mut down_img = Vec::with_capacity(down.len() * down[0].rows * down[0].cols_packed);
        for d in down {
            down_img.extend_from_slice(&d.weight);
            down_sf.extend_from_slice(&d.sf_packed);
        }
        debug_assert_eq!(weight.len(), gate.len() * 2 * per_expert_w);
        debug_assert_eq!(sf.len(), gate.len() * 2 * per_expert_sf);
        Ok(NativeExpertArena {
            n_local: gate.len(),
            gate: Vec::new(),
            up: Vec::new(),
            down: down_img,
            gate_sf: Vec::new(),
            up_sf: Vec::new(),
            down_sf,
            gate_rows: gate[0].rows,
            gate_cols_packed: gate[0].cols_packed,
            gate_sf_k: gate[0].sf_k,
            gate_packed_sf_k: gate[0].packed_sf_k,
            gate_tma_mn: gate[0].tma_mn,
            down_rows: down[0].rows,
            down_cols_packed: down[0].cols_packed,
            down_sf_k: down[0].sf_k,
            down_packed_sf_k: down[0].packed_sf_k,
            down_tma_mn: down[0].tma_mn,
            merged_gate_up: Some(weight),
            merged_gate_up_sf: Some(sf),
        })
    }

    /// Build one layer's local experts from the official checkpoint:
    /// gate = w1, up = w3, down = w2.
    pub fn build_layer(ckpt: &NativeCheckpoint, layer: usize, experts: &[usize]) -> Result<Self> {
        if experts.is_empty() {
            return Err("NativeExpertArena: no local experts".to_string().into());
        }
        let mut gate = Vec::with_capacity(experts.len());
        let mut up = Vec::with_capacity(experts.len());
        let mut down = Vec::with_capacity(experts.len());
        for &e in experts {
            gate.push(NativeMxfp4Layout::build(
                ckpt,
                &format!("layers.{layer}.ffn.experts.{e}.w1.weight"),
            )?);
            down.push(NativeMxfp4Layout::build(
                ckpt,
                &format!("layers.{layer}.ffn.experts.{e}.w2.weight"),
            )?);
            up.push(NativeMxfp4Layout::build(
                ckpt,
                &format!("layers.{layer}.ffn.experts.{e}.w3.weight"),
            )?);
        }
        Self::from_layouts(&gate, &up, &down)
    }

    /// Stage-2 P2w sibling of [`Self::build_layer`] that emits the interleaved
    /// gate|up adjacency image the DS_EXPERT_DG masked chain needs.
    pub fn build_layer_merged(
        ckpt: &NativeCheckpoint,
        layer: usize,
        experts: &[usize],
    ) -> Result<Self> {
        Self::build_prefix_merged(ckpt, &format!("layers.{layer}."), experts)
    }

    /// [`Self::build_layer_merged`] for an explicit tensor prefix (R2 D: the
    /// DeepSeek-V4-Pro NextN block lives under `mtp.0.`).
    pub fn build_prefix_merged(
        ckpt: &NativeCheckpoint,
        prefix: &str,
        experts: &[usize],
    ) -> Result<Self> {
        if experts.is_empty() {
            return Err("NativeExpertArena: no local experts".to_string().into());
        }
        let mut gate = Vec::with_capacity(experts.len());
        let mut up = Vec::with_capacity(experts.len());
        let mut down = Vec::with_capacity(experts.len());
        for &e in experts {
            gate.push(NativeMxfp4Layout::build(
                ckpt,
                &format!("{prefix}ffn.experts.{e}.w1.weight"),
            )?);
            down.push(NativeMxfp4Layout::build(
                ckpt,
                &format!("{prefix}ffn.experts.{e}.w2.weight"),
            )?);
            up.push(NativeMxfp4Layout::build(
                ckpt,
                &format!("{prefix}ffn.experts.{e}.w3.weight"),
            )?);
        }
        Self::from_layouts_merged(&gate, &up, &down)
    }

    /// Upload each role as one contiguous device buffer pair (weight + SF) on
    /// the weight-VRAM budget path. Not a MatW variant and not an EP arena.
    ///
    /// With `merged_gate_up` set the gate|up pair is ONE interleaved upload
    /// (same total bytes as the two separate images) and `gate`/`up` become
    /// non-owning views into it, so the arena keeps both presentations without
    /// paying a second copy.
    pub fn upload(&self) -> Result<DeviceNativeExpertArena> {
        let (gate, up, merged) = if let Some(image) = &self.merged_gate_up {
            let sf = self
                .merged_gate_up_sf
                .as_ref()
                .ok_or("NativeExpertArena: merged weight image without merged SF")?;
            let owner = DeviceNativeWeight::upload(image, sf)?;
            let g_w = self.gate_rows * self.gate_cols_packed;
            let g_sf = self.gate_tma_mn * self.gate_packed_sf_k;
            let weight_view = |off: usize| {
                DeviceBuf::from_dev_ptr(
                    owner.weight.ptr_at(off) as *mut std::ffi::c_void,
                    (self.n_local - 1) * 2 * g_w + g_w,
                )
            };
            let sf_view = |off_words: usize| {
                DeviceBuf::from_dev_ptr(
                    owner.sf.ptr_at(off_words * 4) as *mut std::ffi::c_void,
                    ((self.n_local - 1) * 2 * g_sf + g_sf) * 4,
                )
            };
            let gate = DeviceNativeWeight { weight: weight_view(0), sf: sf_view(0) };
            let up = DeviceNativeWeight {
                weight: weight_view(g_w),
                sf: sf_view(g_sf),
            };
            (gate, up, Some(owner))
        } else {
            (
                DeviceNativeWeight::upload(&self.gate, &self.gate_sf)?,
                DeviceNativeWeight::upload(&self.up, &self.up_sf)?,
                None,
            )
        };
        Ok(DeviceNativeExpertArena {
            n_local: self.n_local,
            gate,
            up,
            down: DeviceNativeWeight::upload(&self.down, &self.down_sf)?,
            merged,
            gate_rows: self.gate_rows,
            gate_cols_packed: self.gate_cols_packed,
            gate_sf_k: self.gate_sf_k,
            gate_packed_sf_k: self.gate_packed_sf_k,
            gate_tma_mn: self.gate_tma_mn,
            down_rows: self.down_rows,
            down_cols_packed: self.down_cols_packed,
            down_sf_k: self.down_sf_k,
            down_packed_sf_k: self.down_packed_sf_k,
            down_tma_mn: self.down_tma_mn,
        })
    }
}

/// Device resident form of NativeExpertArena.
pub struct DeviceNativeExpertArena {
    pub n_local: usize,
    pub gate: DeviceNativeWeight,
    pub up: DeviceNativeWeight,
    pub down: DeviceNativeWeight,
    /// Owner of the interleaved gate|up image when the arena was uploaded in
    /// adjacency form (DS_EXPERT_DG=1). `gate`/`up` are views into it then.
    pub merged: Option<DeviceNativeWeight>,
    pub gate_rows: usize,
    pub gate_cols_packed: usize,
    pub gate_sf_k: usize,
    pub gate_packed_sf_k: usize,
    pub gate_tma_mn: usize,
    pub down_rows: usize,
    pub down_cols_packed: usize,
    pub down_sf_k: usize,
    pub down_packed_sf_k: usize,
    pub down_tma_mn: usize,
}

impl DeviceNativeExpertArena {
    /// The interleaved gate|up image, when this arena was built with stage-2
    /// P2w adjacency. `None` on the default path.
    pub fn merged_gate_up(&self) -> Option<&DeviceNativeWeight> {
        self.merged.as_ref()
    }

    /// Expert-axis stride (bytes) of a gate or up B operand `[G, n, k]` MXFP4
    /// slab. Adjacency form interleaves the two roles per expert, so the
    /// stride doubles; the default form keeps the historical `n*(k/2)`.
    pub fn gate_up_b_expert_stride(&self, n: usize, k: usize) -> i64 {
        gate_up_b_expert_stride(self.merged.is_some(), n, k)
    }

    /// Expert-axis stride (words) of a gate or up packed-SF operand
    /// `[G, n, packed]`; `per_expert_words = tma_mn * packed_sf_k` of one role.
    pub fn gate_up_sf_expert_stride(&self, per_expert_words: usize) -> i64 {
        gate_up_sf_expert_stride(self.merged.is_some(), per_expert_words)
    }
}

/// Expert-axis stride (bytes) of one role's `[G, n, k]` MXFP4 slab under the
/// two arena forms. Pure so the CPU-only tests can pin both branches.
pub fn gate_up_b_expert_stride(interleaved: bool, n: usize, k: usize) -> i64 {
    let one = (n * (k / 2)) as i64;
    if interleaved {
        2 * one
    } else {
        one
    }
}

/// Expert-axis stride (words) of one role's `[G, n, packed]` packed-SF slab.
pub fn gate_up_sf_expert_stride(interleaved: bool, per_expert_words: usize) -> i64 {
    let one = per_expert_words as i64;
    if interleaved {
        2 * one
    } else {
        one
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent byte-by-byte reference for the M0 recipe: expand gran_mn,
    /// then assemble each int32 from four explicit exponent bytes in a
    /// little-endian K run. Deliberately not shared with the production path.
    fn reference_pack(sf: &[u8], mn: usize, sf_k: usize, gran_mn: usize) -> Vec<u32> {
        let tma_mn = align_up(mn, 4);
        let packed_sf_k = sf_k.div_ceil(4);
        let mut out = vec![0u32; tma_mn * packed_sf_k];
        for p in 0..packed_sf_k {
            for m in 0..mn {
                let mut bytes = [0u8; 4];
                for (j, slot) in bytes.iter_mut().enumerate() {
                    let k = p * 4 + j;
                    if k < sf_k {
                        *slot = sf[(m / gran_mn) * sf_k + k];
                    }
                }
                out[p * tma_mn + m] = u32::from_le_bytes(bytes);
            }
        }
        out
    }

    #[test]
    fn pack_is_mn_major_tma_aligned() {
        // mn = 6, sf_k = 6, gran_mn = 2: rows 0/1 share block row 0.
        let sf: Vec<u8> = (0..3 * 6)
            .map(|i| (i as u8).wrapping_mul(3).wrapping_add(1))
            .collect();
        let out = pack_ue8m0_mn_major(&sf, 6, 6, 2).unwrap();
        assert_eq!(out.len(), align_up(6, 4) * 2);
        // Word [p=0, m=0] = bytes sf[0][0..4] = [1,4,7,10].
        assert_eq!(out[0], u32::from_le_bytes([1, 4, 7, 10]));
        // Word [p=0, m=1] = row 1 -> block row 0 (gran_mn=2).
        assert_eq!(out[1], u32::from_le_bytes([1, 4, 7, 10]));
        // Word [p=0, m=2] = block row 1 starts at sf[6..].
        assert_eq!(out[2], u32::from_le_bytes([sf[6], sf[7], sf[8], sf[9]]));
        // K tail: sf_k=6 -> p=1 covers k=4,5, then two zero bytes.
        assert_eq!(out[align_up(6, 4)], u32::from_le_bytes([sf[4], sf[5], 0, 0]));
        // MN padding rows 6,7 stay zero.
        assert_eq!(out[6], 0);
        assert_eq!(out[7], 0);
        assert_eq!(out[align_up(6, 4) + 6], 0);
    }

    #[test]
    fn pack_matches_independent_reference_and_round_trips() {
        for &(mn, sf_k, gran) in &[
            (1usize, 1usize, 1usize),
            (4, 4, 1),
            (5, 7, 1),
            (13, 9, 1),
            (128, 32, 128),
            (256, 8, 128),
            (3, 5, 2),
        ] {
            let n_blk = mn.div_ceil(gran);
            let sf: Vec<u8> = (0..n_blk * sf_k)
                .map(|i| ((i * 37 + 11) % 254 + 1) as u8)
                .collect();
            let got = pack_ue8m0_mn_major(&sf, mn, sf_k, gran).unwrap();
            let want = reference_pack(&sf, mn, sf_k, gran);
            assert_eq!(got, want, "pack mismatch mn={mn} sf_k={sf_k} gran={gran}");
            let back = unpack_ue8m0_mn_major(&got, mn, sf_k).unwrap();
            for m in 0..mn {
                for k in 0..sf_k {
                    assert_eq!(back[m * sf_k + k], sf[(m / gran) * sf_k + k]);
                }
            }
        }
    }

    #[test]
    fn pack_rejects_bad_shapes() {
        assert!(pack_ue8m0_mn_major(&[0u8; 3], 4, 4, 1).is_err());
        assert!(pack_ue8m0_mn_major(&[0u8; 4], 4, 4, 0).is_err());
        assert!(unpack_ue8m0_mn_major(&[0u32; 1], 8, 8).is_err());
    }

    #[test]
    fn dequant_uses_packed_scale_not_transposed() {
        // 4x128 weight with a single 128-block scale row: sf has one row.
        let rows = 4usize;
        let cols = 128usize;
        let weight: Vec<u8> = vec![0x38; rows * cols]; // e4m3 1.0
        // Block scale [ceil(4/128)=1, 1] = exponent for 2^1 = 128.
        let sf = vec![128u8];
        let packed = pack_ue8m0_mn_major(&sf, rows, 1, 128).unwrap();
        let out = dequant_fp8_from_packed_sf(&weight, &packed, rows, cols, 128).unwrap();
        for &v in &out {
            assert!((v - 2.0).abs() < 1e-6, "got {v}");
        }
    }
}


#[cfg(test)]
mod we_fp8_tests {
    use super::*;

    fn mxfp4_spec(rows: usize, cols_packed: usize, seed: u64) -> NativeMxfp4Layout {
        let sf_k = cols_packed / 16;
        let weight: Vec<u8> = (0..rows * cols_packed)
            .map(|i| ((i as u64 * 131 + seed) % 256) as u8)
            .collect();
        let scale: Vec<u8> = (0..rows * sf_k)
            .map(|i| (120 + ((i as u64 * 7 + seed) % 16)) as u8)
            .collect();
        let packed = pack_ue8m0_mn_major(&scale, rows, sf_k, 1).unwrap();
        NativeMxfp4Layout {
            name: format!("spec-{seed}"),
            rows,
            cols_packed,
            gran_k: MXFP4_GRAN_K,
            sf_k,
            tma_mn: align_up(rows, 4),
            packed_sf_k: sf_k.div_ceil(4),
            weight,
            sf_packed: packed,
        }
    }

    #[test]
    fn fp8_act_layout_is_packed_and_round_trips() {
        let m = 5usize;
        let k = 300usize;
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 37) % 97) as f32 - 48.0) / 7.0)
            .collect();
        let l = quantize_fp8_act_block128(&x, m, k).unwrap();
        let sf_k = k.div_ceil(FP8_ACT_GRAN);
        assert_eq!(l.sf.len(), m.div_ceil(FP8_ACT_GRAN) * sf_k);
        assert_eq!(l.tma_mn, align_up(m, 4));
        assert_eq!(l.packed_sf_k, sf_k.div_ceil(4));
        assert_eq!(l.sf_packed.len(), l.tma_mn * l.packed_sf_k);
        assert_eq!(
            l.sf_packed,
            pack_ue8m0_mn_major(&l.sf, m, sf_k, FP8_ACT_GRAN).unwrap()
        );
        // Deterministic replay (the same input yields the same bytes).
        let l2 = quantize_fp8_act_block128(&x, m, k).unwrap();
        assert_eq!(l, l2);
        // E4M3 3-bit mantissa: |x - dequant| <= 2^-4 * block amax (margin).
        let dq = dequant_fp8_act_block128(&l.act, &l.sf, m, k).unwrap();
        let amax = x.iter().fold(0f32, |a, b| a.max(b.abs()));
        let maxe = x.iter().zip(dq.iter()).fold(0f32, |a, (p, q)| a.max((p - q).abs()));
        assert!(maxe <= 0.07 * amax, "maxe={maxe} amax={amax}");
    }

    #[test]
    fn fp8_act_rejects_bad_shapes_and_handles_zero_tile() {
        assert!(quantize_fp8_act_block128(&[0.0; 3], 2, 2).is_err());
        assert!(dequant_fp8_act_block128(&[0u8; 3], &[0u8; 1], 2, 2).is_err());
        let z = quantize_fp8_act_block128(&[0f32; 256], 16, 16).unwrap();
        assert!(z.act.iter().all(|&b| b == 0));
    }

    #[test]
    fn expert_arena_concatenates_slots_contiguously() {
        let gate = vec![mxfp4_spec(8, 32, 1), mxfp4_spec(8, 32, 2)];
        let up = vec![mxfp4_spec(8, 32, 3), mxfp4_spec(8, 32, 4)];
        let down = vec![mxfp4_spec(4, 16, 5), mxfp4_spec(4, 16, 6)];
        let a = NativeExpertArena::from_layouts(&gate, &up, &down).unwrap();
        assert_eq!(a.n_local, 2);
        assert_eq!(a.gate.len(), 2 * 8 * 32);
        assert_eq!(a.up.len(), 2 * 8 * 32);
        assert_eq!(a.down.len(), 2 * 4 * 16);
        // Slot g starts at g * n * (k/2) bytes; slot SF at g * tma_mn * packed_sf_k.
        assert_eq!(&a.gate[8 * 32..], &gate[1].weight[..]);
        assert_eq!(&a.gate_sf[gate[0].sf_packed.len()..], &gate[1].sf_packed[..]);
        assert_eq!(&a.down[..4 * 16], &down[0].weight[..]);
        assert_eq!(a.gate_rows, 8);
        assert_eq!(a.gate_cols_packed, 32);
        assert_eq!(a.down_rows, 4);
    }

    #[test]
    fn expert_arena_rejects_shape_mismatch() {
        let gate = vec![mxfp4_spec(8, 32, 1), mxfp4_spec(16, 32, 2)];
        let up = vec![mxfp4_spec(8, 32, 3), mxfp4_spec(16, 32, 4)];
        let down = vec![mxfp4_spec(4, 16, 5), mxfp4_spec(4, 16, 6)];
        assert!(NativeExpertArena::from_layouts(&gate, &up, &down).is_err());
    }

    /// Stage-2 P2w: the adjacency image must be exactly the merged
    /// `[G, 2H, K]` operand -- per expert gate rows then up rows, and per
    /// packed word p the gate p-block then the up p-block. The total byte
    /// count equals the two separate role images (zero extra residency).
    #[test]
    fn merged_expert_arena_interleaves_rows_and_sf_p_blocks() {
        let gate = vec![mxfp4_spec(8, 32, 1), mxfp4_spec(8, 32, 2)];
        let up = vec![mxfp4_spec(8, 32, 3), mxfp4_spec(8, 32, 4)];
        let down = vec![mxfp4_spec(4, 16, 5), mxfp4_spec(4, 16, 6)];
        let plain = NativeExpertArena::from_layouts(&gate, &up, &down).unwrap();
        let merged = NativeExpertArena::from_layouts_merged(&gate, &up, &down).unwrap();
        let image = merged.merged_gate_up.as_ref().expect("merged weight image");
        let sf = merged.merged_gate_up_sf.as_ref().expect("merged SF image");
        // Same total bytes as the separate role images: +0 extra residency.
        assert_eq!(image.len(), plain.gate.len() + plain.up.len());
        assert_eq!(sf.len(), plain.gate_sf.len() + plain.up_sf.len());
        // Byte-identical to the contiguous-role image, only reordered: every
        // byte appears exactly once in each form.
        let mut a: Vec<u8> = plain.gate.clone();
        a.extend_from_slice(&plain.up);
        a.sort_unstable();
        let mut b = image.clone();
        b.sort_unstable();
        assert_eq!(a, b);
        let per_w = merged.gate_rows * merged.gate_cols_packed;
        let tma = merged.gate_tma_mn;
        let words = merged.gate_packed_sf_k;
        for g in 0..merged.n_local {
            let base = g * 2 * per_w;
            assert_eq!(&image[base..base + per_w], &gate[g].weight[..]);
            assert_eq!(&image[base + per_w..base + 2 * per_w], &up[g].weight[..]);
            let sbase = g * 2 * tma * words;
            for p in 0..words {
                assert_eq!(
                    &sf[sbase + p * 2 * tma..sbase + p * 2 * tma + tma],
                    &gate[g].sf_packed[p * tma..(p + 1) * tma],
                    "gate p-block g={g} p={p}"
                );
                assert_eq!(
                    &sf[sbase + p * 2 * tma + tma..sbase + (p + 1) * 2 * tma],
                    &up[g].sf_packed[p * tma..(p + 1) * tma],
                    "up p-block g={g} p={p}"
                );
            }
        }
        // The merged tensor's expert strides are the doubled ones; the plain
        // arena keeps the historical strides. Pure arithmetic, no device.
        assert_eq!(gate_up_b_expert_stride(false, 8, 32), 8 * 16);
        assert_eq!(gate_up_b_expert_stride(true, 8, 32), 2 * 8 * 16);
        assert_eq!(gate_up_sf_expert_stride(false, 8), 8);
        assert_eq!(gate_up_sf_expert_stride(true, 8), 16);
    }

    /// Stage-2 T3 A-double-prime: the per-row reference must give every row its
    /// own E8M0 exponent, while the historical 128x128 entry must give the whole
    /// tile one exponent. Both are computed from the same gran_mn/gran_k core,
    /// so this is the host-side half of the device byte-level self-proof.
    #[test]
    fn fp8_act_gran_row_vs_tile_scale() {
        // Rows 0/1/2 have very different maxima; the third row is padding-like.
        let k = 256usize;
        let m = 3usize;
        let mut x = vec![0f32; m * k];
        // Every row is non-zero in BOTH k tiles (a zero tile has amax 0 and
        // therefore the default exponent 127 by definition).
        x[0] = 1.0;              // row 0, k tile 0: amax 1.0
        x[128] = 1.0;            // row 0, k tile 1: amax 1.0 (same exponent)
        x[k] = 400.0;            // row 1, k tile 0: amax 400.0
        x[k + 128] = 200.0;      // row 1, k tile 1: amax 200.0
        x[2 * k] = 1e-4;         // row 2, k tile 0: amax 1e-4
        x[2 * k + 128] = 1e-4;   // row 2, k tile 1: amax 1e-4
        let perc = quantize_fp8_act_gran(&x, m, k, 1, FP8_ACT_GRAN).expect("per-row");
        assert_eq!(perc.sf.len(), m * (k / 128));
        // Per row (one exponent per row and k tile): rows with different amax
        // differ; a row whose two k tiles share an amax shares the exponent;
        // and the K axis is still 128, so row 1's two k tiles differ.
        assert_ne!(perc.sf[0], perc.sf[k / 128]);
        assert_eq!(perc.sf[0], perc.sf[1]);
        assert_ne!(perc.sf[k / 128], perc.sf[k / 128 + 1]);
        // Row 1 (amax 400) needs scale 1.0 -> byte 127; row 0 (amax 1) needs
        // 2^-8 -> byte 119; row 2 (amax 1e-4) needs 2^-22 -> byte 105.
        assert_eq!(perc.sf[0], 119);
        assert_eq!(perc.sf[k / 128], 127);
        assert_eq!(perc.sf[2 * (k / 128)], 105);
        let tile = quantize_fp8_act_block128(&x, m, k).expect("tile");
        // The historical entry still tile-shares: all three rows in the single
        // 128-row tile carry the tile exponent (byte 127 for k tile 0, whose
        // amax is row 1's 400; byte 126 for k tile 1, whose amax is 200).
        assert_eq!(tile.sf.len(), (k / 128));
        assert_eq!(tile.sf[0], 127);
        assert_eq!(tile.sf[1], 126);
        // And it is byte-identical to the explicit (128,128) call.
        let same = quantize_fp8_act_gran(&x, m, k, FP8_ACT_GRAN, FP8_ACT_GRAN).expect("tile2");
        assert_eq!(tile.act, same.act);
        assert_eq!(tile.sf_packed, same.sf_packed);
        // The L1 statistics see the flush the tile scale inflicts on row 2
        // (1e-4 / 2^0 rounds to E4M3 zero) and the per-row scale does not.
        let (tile_stats, _) = fp8_act_gran_stats(&x, m, k, FP8_ACT_GRAN, FP8_ACT_GRAN).unwrap();
        let (row_stats, _) = fp8_act_gran_stats(&x, m, k, 1, FP8_ACT_GRAN).unwrap();
        assert!(tile_stats.frac_flushed > 0.0);
        assert_eq!(row_stats.frac_flushed, 0.0);
    }

    /// Stage-2 T3 determinism-lane package (paradox 2a): an
    /// E8M0 block scale is a power of two, and scaling a binary FP value by a
    /// power of two is exact, so the E4M3 code an input receives is INVARIANT
    /// under any power-of-two change of the block scale. The 128x128 tile and
    /// the per-row granularities can therefore only differ where the larger
    /// scale flushes or subnormalises an input: the tiny L1 cross-granularity
    /// RMS is STRUCTURAL, not evidence that the two granularities compute the
    /// same device maths.
    #[test]
    fn fp8_act_scale_pow2_codes_are_boundary_only() {
        let k = 128usize;
        let m = 128usize;
        let mut x = vec![0f32; m * k];
        let mut s = 12345u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 11) as f64) / ((1u64 << 53) as f64)) as f32 * 2.0 - 1.0
        };
        for r in 0..m {
            // Row 0 dominates the tile; every other row sits one to three E8M0
            // binades below it, i.e. the two granularities really do pick
            // different scales.
            let amp = if r == 0 { 1.0 } else { 1.0 / (1.2 + 1.6 * (r as f32 / m as f32)) };
            for c in 0..k {
                x[r * k + c] = next() * amp * 0.3;
            }
        }
        x[0] = 1.0;
        let tile = quantize_fp8_act_gran(&x, m, k, 128, 128).expect("tile");
        let row = quantize_fp8_act_gran(&x, m, k, 1, 128).expect("row");
        // The CODES are not expected to match (a power-of-two scale step simply
        // shifts the E4M3 exponent field); the DEQUANTISED VALUE is what the
        // GEMM consumes, and that is what must be invariant.
        let (ts, tq) = fp8_act_gran_stats(&x, m, k, 128, 128).unwrap();
        let (rs, rq) = fp8_act_gran_stats(&x, m, k, 1, 128).unwrap();
        let mut differ = 0usize;
        let mut differ_nonboundary = 0usize;
        for i in 0..m * k {
            if tq[i] == rq[i] {
                continue;
            }
            differ += 1;
            // A difference is only allowed where one of the two encoders put
            // the input at the flush (0) or subnormal (1..8) boundary.
            let ct = tile.act[i] & 0x7F;
            let cr = row.act[i] & 0x7F;
            if ct >= 0x08 && cr >= 0x08 {
                differ_nonboundary += 1;
            }
        }
        assert!(differ > 0, "the construction must exercise the scale difference");
        assert_eq!(
            differ_nonboundary, 0,
            "{differ_nonboundary} dequantised values changed outside the flush/subnormal boundary"
        );
        assert!(differ * 100 < m * k, "boundary band stays a minority: {differ}");
        // Seen from the L1 caliber: the cross-granularity RMS is a flush-boundary
        // effect, orders of magnitude under the E4M3 quantisation error itself.
        let cross = rms_diff(&tq, &rq);
        assert!(
            cross < 1e-3 * ts.rms_vs_fp32,
            "cross {cross} vs fp32 rms {}",
            ts.rms_vs_fp32
        );
        // Every element that rounded to E4M3 zero sits below 2^-10 of its own
        // block scale: the flush is the rounding boundary, not a threshold
        // caliber artefact (P3 of the A-double-prime ticket).
        for st in [ts, rs] {
            assert!(
                st.n_flushed == 0 || st.flush_ratio_max < (1.0 / 1024.0) * 1.0001,
                "flush ratio {}",
                st.flush_ratio_max
            );
            assert!(
                st.n_subnormal == 0 || st.subnormal_ratio_max < (1.0 / 64.0) * 1.0001,
                "subnormal ratio {}",
                st.subnormal_ratio_max
            );
        }
    }

    /// The E8M0 byte the DEVICE branch computes for one row amax, mirroring
    /// fp8_scale_byte in ig_fp8_act_quant.cu (the host reference reaches the
    /// same byte through its own while-loop correction).
    fn dev_scale_byte(amax: f32) -> u8 {
        if !(amax > 0.0) {
            return 127;
        }
        let target = amax / E4M3_MAX;
        let mut e = target.log2().ceil() as i32;
        while (2f32).powi(e) < target {
            e += 1;
        }
        while e > -126 && (2f32).powi(e - 1) >= target {
            e -= 1;
        }
        (e + 127).clamp(0, 254) as u8
    }

    /// Replay the per-row shared-memory reduction of fp8_quant_masked_kernel /
    /// fp8_quant_contiguous_kernel on the host: thread tid owns row tid / tpr and
    /// column residue lane tid % tpr; the reducer for output row wl walks j = wl,
    /// wl + kBlock, ... (< blockDim.x). lane_major = false is the ROW-MAJOR store
    /// the kernels used before the Stage-2 T3 fix (redr[threadIdx.x]); true is
    /// the fixed redr[lane * kBlock + li]. Returns the per-row scale bytes.
    fn sim_per_row_scales(partial: &[[f32; 2]], rows: usize, lane_major: bool) -> Vec<u8> {
        const BLOCK: usize = 256;
        const KB: usize = 128;
        const TPR: usize = BLOCK / KB;
        let mut redr = [0f32; BLOCK];
        for tid in 0..BLOCK {
            let li = tid / TPR;
            let lane = tid - li * TPR;
            let am = if li < rows { partial[li][lane] } else { 0.0 };
            let idx = if lane_major { lane * KB + li } else { tid };
            redr[idx] = am;
        }
        (0..KB)
            .map(|wl| {
                let mut m2 = 0f32;
                let mut j = wl;
                while j < BLOCK {
                    m2 = m2.max(redr[j]);
                    j += KB;
                }
                dev_scale_byte(m2)
            })
            .collect()
    }

    /// Stage-2 T3 (paradox 2): pin the per-row reduction axis.
    ///
    /// The invariant the fix restores: on one 128-column k tile the DEVICE scale
    /// byte of row r is row r's own amax (the host reference
    /// quantize_fp8_act_gran(..., 1, 128) bytes), and the 128-row tile byte is
    /// the max over that tile's per-row bytes -- i.e. the per-row set is the
    /// row-wise refinement of the tile scale. The test runs the exact
    /// deterministic tile the on-device ig-fp8-act-gate quantises, so the
    /// host-side negative case (the pre-fix row-major store) and the device gate
    /// speak about the same input: a revert to redr[threadIdx.x] fails here.
    #[test]
    fn per_row_reduction_takes_each_row_own_amax() {
        const KB: usize = 128;
        const TPR: usize = 2;
        const ROWS: usize = 256;
        // The exact deterministic tile the on-device ig-fp8-act-gate quantises at
        // its default 256x256 shape: two 128-row tiles times two 128-column k
        // tiles, so both the row axis and the k edge are exercised.
        let cols = KB * 2;
        let sf_k = cols / KB;
        let (_, x) = fp8_act_gate_input(ROWS, cols);
        let row = quantize_fp8_act_gran(&x, ROWS, cols, 1, KB).expect("per-row reference");
        let tile = quantize_fp8_act_block128(&x, ROWS, cols).expect("tile reference");
        assert_eq!(row.sf.len(), ROWS * sf_k);
        let host = |r: usize, tc: usize| row.sf[r * sf_k + tc];
        let mut fixed = vec![0u8; ROWS * sf_k];
        let mut defect = vec![0u8; ROWS * sf_k];
        for tr in 0..(ROWS / KB) {
            let r0 = tr * KB;
            for tc in 0..sf_k {
                let c0 = tc * KB;
                // Per-(row, lane) partial amaxes exactly as the kernel computes
                // them: row li of the tile, columns lane, lane + tpr, ...
                let mut partial = [[0f32; TPR]; KB];
                for (li, prow) in partial.iter_mut().enumerate() {
                    for (lane, slot) in prow.iter_mut().enumerate() {
                        let mut am = 0f32;
                        let mut c = lane;
                        while c < KB {
                            am = am.max(x[(r0 + li) * cols + c0 + c].abs());
                            c += TPR;
                        }
                        *slot = am;
                    }
                }
                let fx = sim_per_row_scales(&partial, KB, true);
                let df = sim_per_row_scales(&partial, KB, false);
                for li in 0..KB {
                    fixed[(r0 + li) * sf_k + tc] = fx[li];
                    defect[(r0 + li) * sf_k + tc] = df[li];
                }
            }
        }
        let fixed_bad = (0..ROWS * sf_k).filter(|&i| fixed[i] != row.sf[i]).count();
        let defect_rows = (0..ROWS)
            .filter(|&r| (0..sf_k).any(|tc| defect[r * sf_k + tc] != host(r, tc)))
            .count();
        assert_eq!(
            fixed_bad, 0,
            "fixed lane-major store must reproduce the host reference on the whole gate tile"
        );
        // The defect is deterministic and loud on this tile (about 70% of the
        // rows take another row's scale): this is the constructed FAIL case.
        assert!(
            defect_rows > ROWS / 2,
            "the pre-fix row-major store must take another row's scale for most rows, got {defect_rows}"
        );
        // Row-wise refinement of the tile scale: within one 128x128 (row, K)
        // tile the shared exponent is the max over the tile's per-row bytes
        // (E8M0 is monotone in amax), so the two granularities can only differ
        // where the wider tile scale flushes or subnormalises an input.
        for tr in 0..(ROWS / KB) {
            for tc in 0..sf_k {
                let want = (0..KB)
                    .map(|li| host(tr * KB + li, tc))
                    .max()
                    .expect("row scales");
                assert_eq!(
                    tile.sf[tr * sf_k + tc], want,
                    "tile scale must be the max of the row scales it covers (tr={tr} tc={tc})"
                );
            }
        }
    }

    /// Source-level guard for the same defect: the simulation above pins the
    /// algebra, this pins the two kernels that implement it. Both per-row
    /// branches must store the partial amax lane-major (redr[lane * kBlock +
    /// li]) and must not fall back to the row-major redr[threadIdx.x] = am that
    /// made every row read another row's scale. The comment above the fixed
    /// store mentions the old expression, so the pattern includes the
    /// assignment.
    #[test]
    fn per_row_reduction_kernel_uses_lane_major_store() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ig-kernels/cuda/ig_fp8_act_quant.cu"
        );
        let src = std::fs::read_to_string(path).expect("kernel source");
        let fixed = src.matches("redr[lane * kBlock + li] = am;").count();
        let defect = src.matches("redr[threadIdx.x] = am").count();
        assert_eq!(
            fixed, 2,
            "both per-row branches (masked and contiguous) must store lane-major, found {fixed}"
        );
        assert_eq!(
            defect, 0,
            "the row-major per-row store is the report-section-90 defect and must not come back"
        );
    }
}
