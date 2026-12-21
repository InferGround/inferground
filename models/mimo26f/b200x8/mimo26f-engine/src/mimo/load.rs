//! Load-time weight transforms of MiMo-V2.6-Flash, bit for bit as SGLang 0.5.23 leaves them on a B200
//! rank (attention TP 1, dense FFN TP 1, routed experts EP 8 with the FlashInfer MXFP4 runner).
//!
//! Four transforms, each the competitor's own, re-implemented on the host:
//! - **UE8M0 requant for DeepGEMM** (every dense FP8 linear): dequantize the 128x128 block FP8 weight to
//!   bf16, requantize each block with a power-of-two scale `2^ceil(log2(max(amax, 1e-4) / 448))` (exponent
//!   clamped to [1, 254]), and pack the scale exponents as int32 words, four K blocks per word, MN-major.
//! - **qkv deferred resolve** (attention TP 1): the checkpoint stores qkv as four TP-4 slices
//!   `[Q_i | K_i | V_i]` with per-slice block scales. Each slice is dequantized with its own scale rows,
//!   the rows are regrouped to `[Q_0..Q_3 | K_0..K_3 | V_0..V_3]`, and every 128x128 block is
//!   requantized with the float scale `amax / 448`; on CUDA that division is `amax * fl32(1/448)`
//!   ([`super::num::INV_448`]), which changes bits against a true division. The UE8M0 requant follows.
//! - **dense TP 1** (layer 0 and the MTP layers): gate_up is `[gate; up]` with N = 32768, down keeps
//!   K = 16384; both go through the UE8M0 requant whole.
//! - **MXFP4 expert shuffle** (FlashInfer trtllm-gen): w13 is reordered to `[up; gate]`, its rows get
//!   the gated-activation interleave and the epilogue-tile shuffle, w2 rows get the shuffle, and both
//!   scale tensors get the same row permutation followed by the 128x4 swizzle. The FP4 nibbles and the
//!   E8M0 scale bytes themselves are unchanged.
//!
//! The expected hashes come from SGLang's own functions run on the real checkpoint
//! (`scripts/mimo26f/p2-load-check.py`, `p2-load-expected*.json`); `ig-mimo26f-s0` compares them.

use super::num::{bf16_to_f32, e4m3_to_f32, f32_to_bf16, f32_to_e4m3, E4M3_MAX, INV_448};

/// The FP8 block edge (rows and columns).
pub const BLOCK: usize = 128;

/// A block-quantized FP8 matrix: e4m3 weight `[n, k]` row-major and f32 scales `[ceil(n/128), k/128]`.
#[derive(Clone, Debug)]
pub struct Fp8Blocked {
    pub n: usize,
    pub k: usize,
    pub weight: Vec<u8>,
    pub scale: Vec<f32>,
}

impl Fp8Blocked {
    pub fn scale_rows(&self) -> usize {
        self.n.div_ceil(BLOCK)
    }

    pub fn scale_cols(&self) -> usize {
        self.k / BLOCK
    }

    /// Build from checkpoint bytes (e4m3 bytes, little-endian f32 scale bytes).
    pub fn from_bytes(n: usize, k: usize, weight: Vec<u8>, scale_bytes: &[u8], scale_rows: usize) -> Self {
        assert_eq!(weight.len(), n * k, "fp8 weight bytes");
        assert_eq!(k % BLOCK, 0, "K must be a multiple of the block");
        assert_eq!(scale_bytes.len(), scale_rows * (k / BLOCK) * 4, "fp8 scale bytes");
        let scale = scale_bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        Self { n, k, weight, scale }
    }
}

/// The weight and packed scale DeepGEMM reads after the UE8M0 requant.
#[derive(Clone, Debug)]
pub struct Ue8m0Linear {
    pub n: usize,
    pub k: usize,
    /// e4m3 `[n, k]` row-major.
    pub weight: Vec<u8>,
    /// Packed int32 words, logical `[n, words_per_row]` row-major; word j of row n holds the scale
    /// exponents of K blocks 4j..4j+3 in bytes 0..3.
    pub words: Vec<u32>,
    pub words_per_row: usize,
}

impl Ue8m0Linear {
    /// The logical int32 values in row-major order (what `.logical` hashes).
    pub fn logical_bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The memory order DeepGEMM reads: MN-major, `[words_per_row, n]` row-major (strides (1, n), which is
    /// the TMA-aligned layout because n % 4 == 0 for every MiMo shape). This is what `.storage` hashes.
    pub fn storage_bytes(&self) -> Vec<u8> {
        assert_eq!(self.n % 4, 0, "TMA-aligned MN equals N only when N % 4 == 0");
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for j in 0..self.words_per_row {
            for row in 0..self.n {
                out.extend_from_slice(&self.words[row * self.words_per_row + j].to_le_bytes());
            }
        }
        out
    }

    /// The listed row ranges `(start, len)` stacked: the shard an N-split TP loader keeps. Valid when every
    /// range is 128-row aligned, since the requant is per 128x128 block.
    pub fn take_rows(&self, ranges: &[(usize, usize)]) -> Ue8m0Linear {
        let (mut weight, mut words, mut n) = (Vec::new(), Vec::new(), 0);
        for &(r0, len) in ranges {
            assert!(r0.is_multiple_of(BLOCK) && len.is_multiple_of(BLOCK) && r0 + len <= self.n, "row range");
            weight.extend_from_slice(&self.weight[r0 * self.k..(r0 + len) * self.k]);
            words.extend_from_slice(&self.words[r0 * self.words_per_row..(r0 + len) * self.words_per_row]);
            n += len;
        }
        Ue8m0Linear { n, k: self.k, weight, words, words_per_row: self.words_per_row }
    }

    /// Input columns `[k0, k0 + len)`: the shard a K-split TP loader keeps (whole packed words, so both
    /// ends are multiples of 4 * 128).
    pub fn take_k(&self, k0: usize, len: usize) -> Ue8m0Linear {
        let wk = 4 * BLOCK;
        assert!(k0.is_multiple_of(wk) && len.is_multiple_of(wk) && k0 + len <= self.k, "column range");
        let (j0, jn) = (k0 / wk, len / wk);
        let mut weight = Vec::with_capacity(self.n * len);
        let mut words = Vec::with_capacity(self.n * jn);
        for row in 0..self.n {
            weight.extend_from_slice(&self.weight[row * self.k + k0..row * self.k + k0 + len]);
            words.extend_from_slice(&self.words[row * self.words_per_row + j0..row * self.words_per_row + j0 + jn]);
        }
        Ue8m0Linear { n: self.n, k: len, weight, words, words_per_row: jn }
    }
}

/// Run `f(first_block_row, chunk)` over `data` split at multiples of `rows_per_unit * row_len`, on up
/// to `threads` threads. Each unit is one 128-row block row, so per-block reductions stay in one thread.
fn par_block_rows<T: Send>(
    data: &mut [T],
    row_len: usize,
    rows_per_unit: usize,
    threads: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let unit = row_len * rows_per_unit;
    if unit == 0 || data.is_empty() {
        return;
    }
    let units = data.len().div_ceil(unit);
    let threads = threads.clamp(1, units);
    let per = units.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, chunk) in data.chunks_mut(per * unit).enumerate() {
            let f = &f;
            s.spawn(move || f(t * per, chunk));
        }
    });
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16)
}

/// `block_quant_dequant(q, s, [128, 128], bf16)`: `bf16_rne(f32(q) * s[row/128, col/128])`.
pub fn block_dequant_bf16(m: &Fp8Blocked) -> Vec<u16> {
    let (n, k, sc) = (m.n, m.k, m.scale_cols());
    let mut out = vec![0u16; n * k];
    par_block_rows(&mut out, k, BLOCK, threads(), |unit0, chunk| {
        for (r, row) in chunk.chunks_mut(k).enumerate() {
            let gr = unit0 * BLOCK + r;
            let srow = &m.scale[(gr / BLOCK) * sc..(gr / BLOCK + 1) * sc];
            let wrow = &m.weight[gr * k..(gr + 1) * k];
            for (c, o) in row.iter_mut().enumerate() {
                *o = f32_to_bf16(e4m3_to_f32(wrow[c]) * srow[c / BLOCK]);
            }
        }
    });
    out
}

/// `ceil_to_ue8m0`: the biased exponent of `x`, plus one when the mantissa is nonzero, clamped to
/// [1, 254].
#[inline]
pub fn ceil_ue8m0_exponent(x: f32) -> u32 {
    let bits = x.abs().to_bits();
    let exp = (bits >> 23) & 0xFF;
    let man = bits & 0x7F_FFFF;
    (exp + u32::from(man != 0)).clamp(1, 254)
}

/// SGLang `requant_weight_ue8m0` (2-D) followed by `transform_scale_ue8m0`: the weight DeepGEMM reads.
pub fn requant_ue8m0(m: &Fp8Blocked) -> Ue8m0Linear {
    let (n, k) = (m.n, m.k);
    let kb = k / BLOCK;
    assert_eq!(kb % 4, 0, "packed UE8M0 needs K / 128 to be a multiple of 4 for MiMo shapes");
    let bf = block_dequant_bf16(m);
    let nb = n.div_ceil(BLOCK);
    // Per block: amax over |bf16| as f32, clamped to 1e-4; target amax / 448 (CUDA: * fl32(1/448), which
    // gives the same ceiled exponent for every positive bf16 amax); exponent by the ceil rule.
    let mut exps = vec![0u32; nb * kb];
    par_block_rows(&mut exps, kb, 1, threads(), |b0, chunk| {
        for (i, row) in chunk.chunks_mut(kb).enumerate() {
            let br = b0 + i;
            let r_end = ((br + 1) * BLOCK).min(n);
            for (bc, e) in row.iter_mut().enumerate() {
                let mut amax = 0.0f32;
                for r in br * BLOCK..r_end {
                    for &v in &bf[r * k + bc * BLOCK..r * k + (bc + 1) * BLOCK] {
                        amax = amax.max(bf16_to_f32(v).abs());
                    }
                }
                *e = ceil_ue8m0_exponent(amax.max(1e-4) * INV_448);
            }
        }
    });
    let mut weight = vec![0u8; n * k];
    par_block_rows(&mut weight, k, BLOCK, threads(), |unit0, chunk| {
        for (r, row) in chunk.chunks_mut(k).enumerate() {
            let gr = unit0 * BLOCK + r;
            let erow = &exps[(gr / BLOCK) * kb..(gr / BLOCK + 1) * kb];
            for (c, o) in row.iter_mut().enumerate() {
                let sf = f32::from_bits(erow[c / BLOCK] << 23);
                let inv = 1.0f32 / sf;
                *o = f32_to_e4m3(bf16_to_f32(bf[gr * k + c]) * inv);
            }
        }
    });
    let words_per_row = kb / 4;
    let mut words = vec![0u32; n * words_per_row];
    for row in 0..n {
        let erow = &exps[(row / BLOCK) * kb..(row / BLOCK + 1) * kb];
        for j in 0..words_per_row {
            words[row * words_per_row + j] =
                erow[4 * j] | (erow[4 * j + 1] << 8) | (erow[4 * j + 2] << 16) | (erow[4 * j + 3] << 24);
        }
    }
    Ue8m0Linear { n, k, weight, words, words_per_row }
}

/// How a fused qkv checkpoint tensor is split: `slices` TP slices, each `[q | k | v]` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QkvLayout {
    pub slices: usize,
    pub q_rows: usize,
    pub k_rows: usize,
    pub v_rows: usize,
}

impl QkvLayout {
    /// Full attention (GA) layers: 64 q heads, 4 kv heads, head dim 192 (q, k) and 128 (v).
    pub const GA: QkvLayout = QkvLayout { slices: 4, q_rows: 16 * 192, k_rows: 192, v_rows: 128 };
    /// Sliding-window (SWA) and MTP layers: 64 q heads, 8 kv heads.
    pub const SWA: QkvLayout = QkvLayout { slices: 4, q_rows: 16 * 192, k_rows: 2 * 192, v_rows: 2 * 128 };

    pub fn slice_rows(&self) -> usize {
        self.q_rows + self.k_rows + self.v_rows
    }

    pub fn rows(&self) -> usize {
        self.slices * self.slice_rows()
    }
}

/// SGLang `_resolve_deferred_qkv_scale_inv` at attention TP 1 on a B200: the requantized qkv (before
/// the UE8M0 step). `ckpt.scale` has `slices * ceil(slice_rows / 128)` rows (`chunk` along rows).
pub fn resolve_qkv(ckpt: &Fp8Blocked, layout: QkvLayout) -> Fp8Blocked {
    resolve_qkv_rule(ckpt, layout, false)
}

/// [`resolve_qkv`] with both `/ 448` steps as true divisions instead of the CUDA reciprocal multiply.
/// Not what the competitor runs; the S0 check uses it as a negative control (its hashes are recorded).
pub fn resolve_qkv_true_division(ckpt: &Fp8Blocked, layout: QkvLayout) -> Fp8Blocked {
    resolve_qkv_rule(ckpt, layout, true)
}

fn resolve_qkv_rule(ckpt: &Fp8Blocked, layout: QkvLayout, true_division: bool) -> Fp8Blocked {
    let (n, k) = (ckpt.n, ckpt.k);
    assert_eq!(n, layout.rows(), "qkv rows");
    let kb = k / BLOCK;
    let srows = ckpt.scale.len() / kb;
    let per_chunk = srows.div_ceil(layout.slices);
    let sr = layout.slice_rows();
    assert!(per_chunk * BLOCK >= sr, "scale chunk too short for a slice");
    // Dequantize each slice with its own scale chunk (the slice's tail rows use the chunk's last row).
    let mut deq = vec![0u16; n * k];
    for (row, out) in deq.chunks_mut(k).enumerate() {
        let (slice, local) = (row / sr, row % sr);
        let s0 = (slice * per_chunk + local / BLOCK) * kb;
        let srow = &ckpt.scale[s0..s0 + kb];
        let wrow = &ckpt.weight[row * k..(row + 1) * k];
        for (c, o) in out.iter_mut().enumerate() {
            *o = f32_to_bf16(e4m3_to_f32(wrow[c]) * srow[c / BLOCK]);
        }
    }
    // Regroup to [Q_0..Q_{s-1} | K_0.. | V_0..].
    let mut merged = Vec::with_capacity(n * k);
    for (off, len) in [(0, layout.q_rows), (layout.q_rows, layout.k_rows), (layout.q_rows + layout.k_rows, layout.v_rows)] {
        for slice in 0..layout.slices {
            let r0 = slice * sr + off;
            merged.extend_from_slice(&deq[r0 * k..(r0 + len) * k]);
        }
    }
    // Requantize every 128x128 block with the float scale amax * fl32(1/448) (zero padding rows add
    // nothing to amax), then e4m3(clamp(x / s, -448, 448)) with a true division.
    let nb = n.div_ceil(BLOCK);
    let mut scale = vec![0f32; nb * kb];
    for br in 0..nb {
        for bc in 0..kb {
            let mut amax = 0.0f32;
            for r in br * BLOCK..((br + 1) * BLOCK).min(n) {
                for &v in &merged[r * k + bc * BLOCK..r * k + (bc + 1) * BLOCK] {
                    amax = amax.max(bf16_to_f32(v).abs());
                }
            }
            let a = amax.max(1e-12);
            scale[br * kb + bc] = if true_division { a / 448.0 } else { a * INV_448 };
        }
    }
    let mut weight = vec![0u8; n * k];
    for (row, out) in weight.chunks_mut(k).enumerate() {
        let srow = &scale[(row / BLOCK) * kb..(row / BLOCK + 1) * kb];
        for (c, o) in out.iter_mut().enumerate() {
            let q = (bf16_to_f32(merged[row * k + c]) / srow[c / BLOCK]).clamp(-E4M3_MAX, E4M3_MAX);
            *o = f32_to_e4m3(q);
        }
    }
    Fp8Blocked { n, k, weight, scale }
}

/// The qkv weight DeepGEMM reads: deferred resolve, then the UE8M0 requant.
pub fn load_qkv(ckpt: &Fp8Blocked, layout: QkvLayout) -> Ue8m0Linear {
    requant_ue8m0(&resolve_qkv(ckpt, layout))
}

/// Dense FFN at TP 1, gate_up: `[gate; up]` (N = 2 * intermediate), then the UE8M0 requant.
pub fn load_dense_gate_up(gate: &Fp8Blocked, up: &Fp8Blocked) -> Ue8m0Linear {
    assert_eq!((gate.n, gate.k), (up.n, up.k), "gate and up shapes");
    assert_eq!(gate.n % BLOCK, 0, "gate rows block-aligned");
    let mut weight = gate.weight.clone();
    weight.extend_from_slice(&up.weight);
    let mut scale = gate.scale.clone();
    scale.extend_from_slice(&up.scale);
    requant_ue8m0(&Fp8Blocked { n: gate.n * 2, k: gate.k, weight, scale })
}

/// Dense FFN at TP 1, down: the whole matrix through the UE8M0 requant.
pub fn load_dense_down(down: &Fp8Blocked) -> Ue8m0Linear {
    requant_ue8m0(down)
}

/// One routed expert in the layout the trtllm-gen MXFP4 MoE reads (per local slot).
#[derive(Clone, Debug)]
pub struct Mxfp4Expert {
    /// `[2 * inter, hidden / 2]` packed E2M1 bytes, rows permuted.
    pub w13: Vec<u8>,
    /// `[2 * inter, hidden / 32]` E8M0 bytes, rows permuted, then 128x4 swizzled (flat).
    pub w13_scale: Vec<u8>,
    /// `[hidden, inter / 2]` packed E2M1 bytes, rows permuted.
    pub w2: Vec<u8>,
    /// `[hidden, inter / 32]` E8M0 bytes, rows permuted, then 128x4 swizzled (flat).
    pub w2_scale: Vec<u8>,
}

/// FlashInfer's epilogue-tile shuffle (`epilogue_tile_m` 128, block 32): final row n reads row
/// `32 * (n / 32) + 4 * (j % 8) + j / 8`, j = n % 32.
#[inline]
pub fn shuffle_row(n: usize) -> usize {
    let (b, j) = (n / 32, n % 32);
    32 * b + 4 * (j % 8) + j / 8
}

/// The 128x4 scale-factor swizzle (`get_sf_out_offset_128x4`): byte (row m, column kk) of a
/// `[rows, kc]` scale goes to this flat offset.
#[inline]
pub fn swizzle_128x4(m: usize, kk: usize, kc: usize) -> usize {
    (m / 128) * (kc / 4) * 512 + (kk / 4) * 512 + (m % 32) * 16 + ((m % 128) / 32) * 4 + kk % 4
}

fn permute_rows(src: &[u8], row_len: usize, rows: usize, map: impl Fn(usize) -> usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * row_len);
    for n in 0..rows {
        let m = map(n);
        out.extend_from_slice(&src[m * row_len..(m + 1) * row_len]);
    }
    out
}

fn swizzle(rows_permuted: &[u8], rows: usize, kc: usize) -> Vec<u8> {
    assert_eq!(rows % 128, 0, "swizzle rows");
    assert_eq!(kc % 4, 0, "swizzle columns");
    let mut out = vec![0u8; rows * kc];
    for m in 0..rows {
        for kk in 0..kc {
            out[swizzle_128x4(m, kk, kc)] = rows_permuted[m * kc + kk];
        }
    }
    out
}

/// The MXFP4 expert transform of SGLang's `Mxfp4FlashinferTrtllmMoEMethod` with the official shuffle.
/// Inputs are the checkpoint bytes: gate/up `[inter, hidden/2]` with scales `[inter, hidden/32]`, down
/// `[hidden, inter/2]` with scale `[hidden, inter/32]`.
#[allow(clippy::too_many_arguments)]
pub fn shuffle_expert(
    hidden: usize,
    inter: usize,
    gate: &[u8],
    gate_scale: &[u8],
    up: &[u8],
    up_scale: &[u8],
    down: &[u8],
    down_scale: &[u8],
) -> Mxfp4Expert {
    let (wk, sk) = (hidden / 2, hidden / 32);
    let (dk, dsk) = (inter / 2, inter / 32);
    assert_eq!(gate.len(), inter * wk);
    assert_eq!(up.len(), inter * wk);
    assert_eq!(gate_scale.len(), inter * sk);
    assert_eq!(up_scale.len(), inter * sk);
    assert_eq!(down.len(), hidden * dk);
    assert_eq!(down_scale.len(), hidden * dsk);
    // reorder_w1w3_to_w3w1: [up; gate].
    let ug: Vec<u8> = [up, gate].concat();
    let ug_scale: Vec<u8> = [up_scale, gate_scale].concat();
    let rows13 = 2 * inter;
    // Gated-activation interleave then shuffle: interleaved row m takes [up; gate] row m/2 + (m%2)*inter.
    let map13 = |n: usize| {
        let m = shuffle_row(n);
        m / 2 + (m % 2) * inter
    };
    let w13 = permute_rows(&ug, wk, rows13, map13);
    let s13 = permute_rows(&ug_scale, sk, rows13, map13);
    let w2 = permute_rows(down, dk, hidden, shuffle_row);
    let s2 = permute_rows(down_scale, dsk, hidden, shuffle_row);
    Mxfp4Expert { w13, w13_scale: swizzle(&s13, rows13, sk), w2, w2_scale: swizzle(&s2, hidden, dsk) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    fn random_fp8(n: usize, k: usize, seed: u64) -> Fp8Blocked {
        let mut s = seed;
        let weight = (0..n * k)
            .map(|_| {
                let b = (lcg(&mut s) & 0xFF) as u8;
                if b & 0x7F == 0x7F { 0 } else { b }
            })
            .collect();
        let scale = (0..n.div_ceil(BLOCK) * (k / BLOCK))
            .map(|_| f32::from_bits(0x3800_0000 + (lcg(&mut s) as u32 & 0x00FF_FFFF)))
            .collect();
        Fp8Blocked { n, k, weight, scale }
    }

    #[test]
    fn ue8m0_exponent_is_the_ceil_rule() {
        assert_eq!(ceil_ue8m0_exponent(1.0), 127);
        assert_eq!(ceil_ue8m0_exponent(f32::from_bits(0x3F80_0001)), 128);
        assert_eq!(ceil_ue8m0_exponent(0.0), 1);
        assert_eq!(ceil_ue8m0_exponent(f32::MAX), 254);
    }

    #[test]
    fn requant_keeps_every_block_within_448_and_packs_four_blocks_per_word() {
        let m = random_fp8(256, 512, 7);
        let out = requant_ue8m0(&m);
        assert_eq!(out.words_per_row, 1);
        let bf = block_dequant_bf16(&m);
        for row in 0..256 {
            let w = out.words[row];
            for t in 0..4 {
                let e = (w >> (8 * t)) & 0xFF;
                let sf = f32::from_bits(e << 23);
                for c in t * 128..(t + 1) * 128 {
                    let x = bf16_to_f32(bf[row * 512 + c]);
                    assert!((x / sf).abs() <= 448.0, "block scale too small");
                    // The requantized value is the e4m3 rounding of x / sf.
                    assert_eq!(out.weight[row * 512 + c], f32_to_e4m3(x / sf));
                }
            }
        }
        // Rows of one 128-row block share their words.
        assert_eq!(out.words[0], out.words[127]);
        assert_eq!(out.storage_bytes().len(), out.logical_bytes().len());
    }

    #[test]
    fn floor_instead_of_ceil_changes_the_weight() {
        // Negative control: a floor exponent gives a different requantized weight on random data.
        let m = random_fp8(128, 512, 11);
        let out = requant_ue8m0(&m);
        let bf = block_dequant_bf16(&m);
        let mut differs = false;
        for (c, &v) in bf.iter().enumerate().take(512) {
            let e = (out.words[0] >> (8 * (c / 128))) & 0xFF;
            let floor_sf = f32::from_bits((e - 1) << 23);
            let alt = f32_to_e4m3((bf16_to_f32(v) / floor_sf).clamp(-448.0, 448.0));
            differs |= alt != out.weight[c];
        }
        assert!(differs);
    }

    #[test]
    fn qkv_tail_rows_use_their_own_slice_scale() {
        // GA geometry scaled down: slice rows 3392 = 26.5 blocks; the 64 tail rows use chunk row 26.
        let layout = QkvLayout::GA;
        let n = layout.rows();
        let k = 128;
        let mut ckpt = random_fp8(n, k, 3);
        ckpt.scale = (0..108).map(|i| 2f32.powi(-(i % 20))).collect();
        let r = resolve_qkv(&ckpt, layout);
        assert_eq!(r.scale.len(), 106);
        // Wrong rule (next chunk's first row) for the tail gives a different result when scales differ.
        let mut wrong = ckpt.clone();
        for slice in 0..3 {
            wrong.scale[slice * 27 + 26] = wrong.scale[(slice + 1) * 27];
        }
        assert_ne!(resolve_qkv(&wrong, layout).weight, r.weight);
    }

    #[test]
    fn expert_shuffle_closed_form() {
        assert_eq!(shuffle_row(0), 0);
        assert_eq!(shuffle_row(1), 4);
        assert_eq!(shuffle_row(8), 1);
        assert_eq!(shuffle_row(31), 31);
        assert_eq!(swizzle_128x4(0, 0, 128), 0);
        assert_eq!(swizzle_128x4(32, 0, 128), 4);
        assert_eq!(swizzle_128x4(1, 0, 128), 16);
        assert_eq!(swizzle_128x4(0, 4, 128), 512);
        assert_eq!(swizzle_128x4(128, 0, 128), 32 * 512);
        // The permutation is a bijection on 4096 rows.
        let mut seen = vec![false; 4096];
        for n in 0..4096 {
            let m = shuffle_row(n);
            assert!(!seen[m]);
            seen[m] = true;
        }
    }
}
