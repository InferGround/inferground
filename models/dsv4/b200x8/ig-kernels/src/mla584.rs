//! N0 contract v1 + N1 host reference for the upstream `fp8_ds_mla` 584 B/token
//! KV row (vLLM 0.29.0 store numerics, SGLang V4 page geometry).
//!
//! Frozen contract (scripts/dsv4/stage2-n0-mla584-contract.py carries the same spec):
//!
//! | field     | offset | bytes | dtype        | count | note                        |
//! |-----------|--------|-------|--------------|-------|-----------------------------|
//! | nope      | 0      | 448   | float8_e4m3  | 448   | quantized, per-64 ue8m0     |
//! | rope      | 448    | 128   | bfloat16     | 64    | raw bf16, NOT quantized     |
//! | scale     | 576    | 7     | ue8m0        | 7     | block i = dims [64i, 64i+64)|
//! | scale_pad | 583    | 1     | uint8        | 1     | always 0                    |
//!
//! Store numerics (vLLM cache_utils.py:119/121-126/128-137/142-149 + rope
//! :151-159): per-64 absmax over the *bf16 input domain* (the upstream kernel
//! asserts a bf16 input, :184-188), floored at 1e-4, `scale = 2^ceil(log2(b/448))`,
//! e4m3 round-to-nearest-even payload, scale byte = exponent + 127, pad 0, and
//! the RoPE tail stored as raw bf16 with a single rounding.
//!
//! What this module is: the CPU-runnable reference used by the N0 byte-vector
//! gate and by the N1 device kernel as its algorithm. What it is not: a pool,
//! a page table, a backend, or an attention read path (N2/N3/N4).
#![allow(dead_code)] // contract constants are referenced by tests and by N2

/// Frozen row size in bytes.
pub const TOKEN_ROW_BYTES: usize = 584;
/// NoPE dims (float8_e4m3), offset 0.
pub const TOKEN_FP8_DIM: usize = 448;
/// RoPE dims (bfloat16, raw), offset 448.
pub const TOKEN_BF16_DIM: usize = 64;
/// Scale plane bytes: 7 ue8m0 + 1 pad, offset 576.
pub const TOKEN_SCALE_DIM: usize = 8;
/// ue8m0 scale granularity inside the NoPE part.
pub const QUANT_BLOCK: usize = 64;
/// Number of ue8m0 scales per row.
pub const N_QUANT_BLOCKS: usize = TOKEN_FP8_DIM / QUANT_BLOCK;
/// Byte offset of the RoPE field.
pub const OFF_ROPE: usize = TOKEN_FP8_DIM;
/// Byte offset of the scale plane.
pub const OFF_SCALE: usize = TOKEN_FP8_DIM + TOKEN_BF16_DIM * 2;
/// e4m3fn max finite value.
pub const FP8_MAX: f32 = 448.0;
/// vLLM absmax floor (cache_utils.py:119).
pub const AMAX_FLOOR: f32 = 1.0e-4;
/// ue8m0 exponent bias (cache_utils.py:142-146).
pub const UE8M0_BIAS: i32 = 127;
/// SGLang V4 page alignment (kv_layout: data 576 / scale 8 / page_align 576).
pub const PAGE_ALIGN: usize = 576;
/// Upstream kernel block size: get_supported_kernel_block_sizes() -> [64].
pub const BLOCK_TOKENS: usize = 64;
/// Per-block data bytes: 64 tokens x 576 B.
pub const BLOCK_DATA_BYTES: usize = BLOCK_TOKENS * (TOKEN_FP8_DIM + TOKEN_BF16_DIM * 2);
/// Per-block scale bytes: 64 tokens x 8 B.
pub const BLOCK_SCALE_BYTES: usize = BLOCK_TOKENS * TOKEN_SCALE_DIM;
/// Unpadded block bytes.
pub const BLOCK_BYTES: usize = BLOCK_DATA_BYTES + BLOCK_SCALE_BYTES;
/// Byte offset of the scale plane inside a block: SGLang's
/// `scale_offset(page_size) = page_size * data_bytes` (kv_layout.py:54-56).
pub const BLOCK_SCALE_OFFSET: usize = BLOCK_TOKENS * (TOKEN_FP8_DIM + TOKEN_BF16_DIM * 2);

/// Page stride for `page_size` tokens, padded to `PAGE_ALIGN`
/// (SGLang kv_layout.py:50-52).
pub const fn page_bytes(page_size: usize) -> usize {
    let raw = page_size * (TOKEN_FP8_DIM + TOKEN_BF16_DIM * 2 + TOKEN_SCALE_DIM);
    raw.div_ceil(PAGE_ALIGN) * PAGE_ALIGN
}

/// Block bytes padded to a multiple of `PAGE_ALIGN`.
pub const BLOCK_PADDED_BYTES: usize = page_bytes(BLOCK_TOKENS);

/// N1 switch. Unset / any value but "1" keeps the legacy 1024 B bf16 path and
/// the legacy store numerics bit for bit (same shape as `IG_PREFIX_KV`).
pub const MLA584_ENV: &str = "IG_KV_MLA584";

/// Pure predicate so it is unit-testable without mutating process-global env
/// (parallel tests must not race on `set_var`).
pub fn enabled_from(v: Option<&str>) -> bool {
    v == Some("1")
}

/// Gate state read once per process.
pub fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| enabled_from(std::env::var(MLA584_ENV).ok().as_deref()))
}

/// f32 -> bfloat16 (round to nearest even), returned as the 16 bit pattern.
/// Mirrors `__float2bfloat16` (cvt.rn.bf16.f32).
pub fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7F80_0000) == 0x7F80_0000 {
        // NaN / inf: keep the sign, force a quiet NaN payload.
        return if (u & 0x007F_FFFF) != 0 {
            ((u >> 16) & 0x8000) as u16 | 0x7FC0
        } else {
            ((u >> 16) & 0x8000) as u16 | 0x7F80
        };
    }
    let sign = ((u >> 16) & 0x8000) as u32;
    let mag = u & 0x7FFF_FFFF;
    let rounded = mag + 0x7FFF + ((mag >> 16) & 1); // RNE
    (sign | (rounded >> 16)) as u16
}

/// f32 -> bfloat16 as an f32 (the value the store sees in the upstream bf16
/// input domain).
pub fn bf16_rne(x: f32) -> f32 {
    f32::from_bits((bf16_bits(x) as u32) << 16)
}

/// Decode an OCP e4m3fn byte (0x7F / 0xFF are NaN).
pub fn e4m3_dec(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as f32;
    if e == 0xF && m == 7.0 {
        return f32::NAN;
    }
    if e == 0 {
        sign * m * 2.0f32.powi(-9)
    } else {
        sign * (1.0 + m / 8.0) * 2.0f32.powi(e - 7)
    }
}

/// The 127 positive e4m3fn codes in value order, with their bit patterns.
/// Built once: the codes are monotonic in value by construction (0x00 is +0,
/// then the 2^-9 subnormal ladder, then one binade per exponent field).
fn positive_grid() -> &'static [(f32, u8); 127] {
    static GRID: std::sync::OnceLock<[(f32, u8); 127]> = std::sync::OnceLock::new();
    GRID.get_or_init(|| {
        let mut grid = [(0.0f32, 0u8); 127];
        for (i, slot) in grid.iter_mut().enumerate() {
            *slot = (e4m3_dec(i as u8), i as u8);
        }
        debug_assert!(grid.windows(2).all(|w| w[0].0 <= w[1].0));
        grid
    })
}

/// f32 -> e4m3fn byte: round to nearest even, saturating.
/// Matches `cvt.rn.satfinite.e4m3x2`, i.e. the intrinsic the repo already
/// calls at ig-kernels/cuda/ig_fp8_act_quant.cu:57. Sign of zero is preserved
/// (0x80 for -0.0), which is open item U1 in the N0 doc.
pub fn e4m3_rne(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a >= FP8_MAX {
        return sign | 0x7E; // satfinite saturates to max finite
    }
    let grid = positive_grid().as_slice();
    let (mut lo, mut hi) = (0usize, grid.len() - 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if grid[mid].0 < a {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let (vhi, chi) = grid[lo];
    let (vlo, clo) = grid[lo.saturating_sub(1)];
    let dhi = vhi - a;
    let dlo = a - vlo;
    let code = if dlo < dhi {
        clo
    } else if dhi < dlo {
        chi
    } else {
        // exact tie -> even mantissa (the significand LSB is the code LSB)
        if clo & 1 == 0 { clo } else { chi }
    };
    sign | code
}

/// ue8m0 scale as (stored byte, exponent, scale = 2^exponent).
///
/// The exponent is the exact `ceil(log2(max(amax, 1e-4) / 448))` over the
/// reals; `b <= 448 * 2^k` is tested as `b <= 7 * 2^(k + 6)`, which is exact
/// in f64 for every f32 `b`. The upstream float pipeline
/// `exp2f(ceilf(log2f(amax / 448)))` agrees with it on every positive bf16
/// amax plus the 1e-4 floor (N0 Python selftest: 0 of 32513 differ).
pub fn ue8m0_scale(amax: f32) -> (u8, i32, f32) {
    let b = if amax > AMAX_FLOOR { amax } else { AMAX_FLOOR } as f64;
    let mut k = (b / FP8_MAX as f64).log2().ceil() as i32;
    // exact bracketing: 2^(k-1) < b/448 <= 2^k  <=>  7*2^(k+5) < b <= 7*2^(k+6)
    while b > 7.0 * 2f64.powi(k + 6) {
        k += 1;
    }
    while b <= 7.0 * 2f64.powi(k + 5) {
        k -= 1;
    }
    let stored = (k + UE8M0_BIAS).clamp(0, 255) as u8;
    (stored, k, (2f64.powi(k)) as f32)
}

/// Encode one row: 448 f32 NoPE + 64 f32 RoPE -> the frozen 584 B row.
///
/// The NoPE input domain is bf16 (upstream asserts a bf16 input); ours arrives
/// as f32, so the contract rounds it to bf16 first. The RoPE tail is stored as
/// raw bf16 with a single rounding (no f16 intermediate).
pub fn enc_row(nope: &[f32], rope: &[f32]) -> [u8; TOKEN_ROW_BYTES] {
    assert_eq!(nope.len(), TOKEN_FP8_DIM);
    assert_eq!(rope.len(), TOKEN_BF16_DIM);
    let mut out = [0u8; TOKEN_ROW_BYTES];
    for blk in 0..N_QUANT_BLOCKS {
        let base = blk * QUANT_BLOCK;
        let mut vals = [0f32; QUANT_BLOCK];
        let mut amax = 0f32;
        for i in 0..QUANT_BLOCK {
            let v = bf16_rne(nope[base + i]);
            vals[i] = v;
            amax = amax.max(v.abs());
        }
        let (stored, _e, scale) = ue8m0_scale(amax);
        out[OFF_SCALE + blk] = stored;
        for i in 0..QUANT_BLOCK {
            let s = (vals[i] / scale).clamp(-FP8_MAX, FP8_MAX);
            out[base + i] = e4m3_rne(s);
        }
    }
    out[OFF_SCALE + 7] = 0;
    for i in 0..TOKEN_BF16_DIM {
        out[OFF_ROPE + 2 * i..OFF_ROPE + 2 * i + 2]
            .copy_from_slice(&bf16_bits(rope[i]).to_le_bytes());
    }
    out
}

/// Read side of the contract: (nope bytes, rope bf16 patterns, scales, pad).
pub fn read_row(row: &[u8]) -> (Vec<u8>, Vec<u16>, Vec<u8>, u8) {
    assert_eq!(row.len(), TOKEN_ROW_BYTES);
    let nope = row[0..OFF_ROPE].to_vec();
    let rope = (0..TOKEN_BF16_DIM)
        .map(|i| u16::from_le_bytes([row[OFF_ROPE + 2 * i], row[OFF_ROPE + 2 * i + 1]]))
        .collect();
    let scales = row[OFF_SCALE..OFF_SCALE + N_QUANT_BLOCKS].to_vec();
    (nope, rope, scales, row[OFF_SCALE + 7])
}

/// One frozen golden vector: known input row -> expected 584 B output.
pub struct Vector {
    pub id: String,
    pub nope: Vec<f32>,
    pub rope: Vec<f32>,
    pub row: Vec<u8>,
}

/// The frozen vector file, compiled into every binary that links this crate.
/// The E3 payload recomputes the FNV-1a of the on-disk file and compares it
/// with vectors_fnv1a(), so a stale on-disk copy cannot pass unnoticed.
pub const VECTORS_TEXT: &str = include_str!("../tests/data/mla584-contract-vectors.txt");

/// FNV-1a (64 bit) over a byte string; no dependency, stable across languages.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// FNV-1a of the embedded vector text (the drift guard above).
pub fn vectors_fnv1a() -> u64 {
    fnv1a(VECTORS_TEXT.as_bytes())
}

/// Parse the frozen vector file format:
/// id nope_hex[448 f32] rope_hex[64 f32] row_hex[584 u8].
pub fn parse_vectors(text: &str) -> Result<Vec<Vector>, String> {
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 4 {
            return Err(format!("vector line {}: {} fields", lineno + 1, f.len()));
        }
        let parse = |h: &str, n: usize| -> Result<Vec<f32>, String> {
            if h.len() != 8 * n {
                return Err(format!("{}: hex width {} != {}", f[0], h.len(), 8 * n));
            }
            (0..n)
                .map(|i| {
                    u32::from_str_radix(&h[8 * i..8 * i + 8], 16)
                        .map(f32::from_bits)
                        .map_err(|e| format!("{}: {e}", f[0]))
                })
                .collect()
        };
        let row_hex = f[3];
        if row_hex.len() != 2 * TOKEN_ROW_BYTES {
            return Err(format!("{}: row hex width {}", f[0], row_hex.len()));
        }
        let row: Result<Vec<u8>, String> = (0..TOKEN_ROW_BYTES)
            .map(|i| {
                u8::from_str_radix(&row_hex[2 * i..2 * i + 2], 16)
                    .map_err(|e| format!("{}: {e}", f[0]))
            })
            .collect();
        out.push(Vector {
            id: f[0].to_string(),
            nope: parse(f[1], TOKEN_FP8_DIM)?,
            rope: parse(f[2], TOKEN_BF16_DIM)?,
            row: row?,
        });
    }
    Ok(out)
}

/// The frozen vectors of this build.
pub fn load_vectors() -> Result<Vec<Vector>, String> {
    parse_vectors(VECTORS_TEXT)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// N0 gate: the frozen byte vectors must come back byte for byte.
    /// Prints the pass/fail counts so the evidence is quotable.
    #[test]
    fn mla584_contract_vectors_match() {
        let vecs = load_vectors().expect("frozen vector file parses");
        assert!(vecs.len() >= 16, "expected >= 16 frozen vectors, got {}", vecs.len());
        let mut pass = 0usize;
        let mut fail_bytes = 0usize;
        let mut failed: Vec<String> = Vec::new();
        for v in &vecs {
            let got = enc_row(&v.nope, &v.rope);
            let diff = (0..TOKEN_ROW_BYTES).filter(|&i| got[i] != v.row[i]).count();
            if diff == 0 {
                pass += 1;
            } else {
                fail_bytes += diff;
                failed.push(format!("{}: {diff} bytes differ", v.id));
            }
        }
        println!(
            "MLA584-CONTRACT-VECTORS pass={pass} fail={} bytes/vector={TOKEN_ROW_BYTES}",
            failed.len()
        );
        for f in &failed {
            println!("  FAILED {f}");
        }
        assert!(failed.is_empty(), "{fail_bytes} bytes differ across {} vectors", failed.len());
    }

    /// The field table and page geometry are frozen as data, not prose.
    #[test]
    fn mla584_row_geometry_is_frozen() {
        assert_eq!(TOKEN_ROW_BYTES, 584);
        assert_eq!(OFF_ROPE, 448);
        assert_eq!(OFF_SCALE, 576);
        assert_eq!(OFF_SCALE + TOKEN_SCALE_DIM, TOKEN_ROW_BYTES);
        assert_eq!(TOKEN_FP8_DIM, N_QUANT_BLOCKS * QUANT_BLOCK);
        assert_eq!(TOKEN_FP8_DIM + TOKEN_BF16_DIM * 2, 576);
        assert_eq!(BLOCK_TOKENS, 64);
        assert_eq!(BLOCK_DATA_BYTES, 36864);
        assert_eq!(BLOCK_SCALE_BYTES, 512);
        assert_eq!(BLOCK_BYTES, 37376);
        assert_eq!(BLOCK_PADDED_BYTES, 37440);
        assert_eq!(BLOCK_SCALE_OFFSET, 36864);
        assert_eq!(BLOCK_SCALE_OFFSET, BLOCK_DATA_BYTES);
        assert_eq!(page_bytes(1), 1152);
        assert_eq!(page_bytes(64), 37440);
    }

    /// e4m3 RNE pins, including the -0.0 sign (open item U1) and the
    /// tie-to-even rule in the subnormal band.
    #[test]
    fn mla584_e4m3_rne_pins() {
        assert_eq!(e4m3_rne(0.0), 0x00);
        assert_eq!(e4m3_rne(-0.0), 0x80);
        assert_eq!(e4m3_rne(448.0), 0x7E);
        assert_eq!(e4m3_rne(-448.0), 0xFE);
        assert_eq!(e4m3_rne(1.0e30), 0x7E);
        assert_eq!(e4m3_rne(-1.0e30), 0xFE);
        assert_eq!(e4m3_rne(256.0), 0x78);
        assert_eq!(e4m3_rne(2.0f32.powi(-9)), 0x01);
        assert_eq!(e4m3_rne(2.0f32.powi(-10)), 0x00); // half step -> even
        assert_eq!(e4m3_rne(3.0 * 2.0f32.powi(-10)), 0x02);
        for b in 0u16..256 {
            let v = e4m3_dec(b as u8);
            if v.is_nan() {
                continue;
            }
            assert_eq!(e4m3_rne(v), b as u8, "round trip 0x{b:02x}");
        }
    }

    /// The rope field is raw bf16 with a single rounding: the frozen witness
    /// is built so that bf16(f16(x)) != bf16(x) on some dims.
    #[test]
    fn mla584_rope_is_single_rounding() {
        let witness: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 * 2.0f32.powi(-11)).collect();
        let f16_round = |y: f32| -> f32 {
            // f32 -> f16 (RNE) -> f32, the legacy double-rounding step.
            let bits = y.to_bits();
            let sign = (bits >> 16) & 0x8000;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            if exp <= 0 {
                return f32::from_bits(sign << 16);
            }
            let man = (bits >> 13) & 0x3FF;
            let rem = bits & 0x1FFF;
            let mut m = man;
            if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
                m += 1;
            }
            let mut e = exp as u32;
            if m == 0x400 {
                m = 0;
                e += 1;
            }
            f32::from_bits(((sign as u32) << 16) | (e << 26) | (m << 13))
        };
        let n_diff = witness.iter().filter(|&&x| bf16_rne(f16_round(x)) != bf16_rne(x)).count();
        assert!(n_diff > 0, "witness does not witness double rounding");
        let nope = [0f32; TOKEN_FP8_DIM];
        let row = enc_row(&nope, &witness);
        let (_n, rope, _s, _p) = read_row(&row);
        for i in 0..TOKEN_BF16_DIM {
            assert_eq!(rope[i], bf16_bits(witness[i]), "rope[{i}] must be raw bf16");
        }
        // and the read side reconstructs the f32 the store saw
        for i in 0..TOKEN_BF16_DIM {
            assert_eq!(f32::from_bits((rope[i] as u32) << 16), bf16_rne(witness[i]));
        }
    }

    /// The scale plane is per-64 and the pad byte is zero; the read side can
    /// recover every block scale from the row alone.
    #[test]
    fn mla584_per_block_scales_and_read_contract() {
        let mut nope = [0f32; TOKEN_FP8_DIM];
        for blk in 0..N_QUANT_BLOCKS {
            nope[blk * QUANT_BLOCK] = 2.0f32.powi(6 - blk as i32);
        }
        let rope = [0f32; TOKEN_BF16_DIM];
        let row = enc_row(&nope, &rope);
        let (nope_b, rope_b, scales, pad) = read_row(&row);
        assert_eq!(pad, 0);
        assert_eq!(nope_b.len(), 448);
        assert_eq!(rope_b.len(), 64);
        assert_eq!(scales.len(), 7);
        for blk in 0..N_QUANT_BLOCKS {
            let base = blk * QUANT_BLOCK;
            let amax = (0..QUANT_BLOCK)
                .map(|i| bf16_rne(nope[base + i]).abs())
                .fold(0f32, f32::max);
            assert_eq!(scales[blk], ue8m0_scale(amax).0, "scale byte block {blk}");
        }
        assert_eq!(scales[0], 125, "block 0 amax 64 -> ceil(log2(64/448)) = -2");
        assert_eq!(scales[6], 119, "block 6 amax 1 -> ceil(log2(1/448)) = -8");
    }

    /// The store byte can never clamp for f32 inputs, and the amax floor pins
    /// the smallest byte at 105 (scale 2^-22).
    #[test]
    fn mla584_scale_byte_range() {
        assert_eq!(ue8m0_scale(0.0).0, 105);
        assert_eq!(ue8m0_scale(0.0).1, -22);
        assert_eq!(ue8m0_scale(AMAX_FLOOR).0, 105);
        assert_eq!(ue8m0_scale(f32::MAX).0, 247);
        assert!(ue8m0_scale(f32::MAX).0 < 255);
        // exact bracketing over every positive bf16 amax
        for bits in 1u32..0x7F80 {
            if bits & 0x7F80 == 0 {
                continue;
            }
            let v = f32::from_bits(bits << 16);
            let (_s, k, scale) = ue8m0_scale(v);
            let b = (if v > AMAX_FLOOR { v } else { AMAX_FLOOR }) as f64;
            assert!(b <= 7.0 * 2f64.powi(k + 6), "ceil(log2) upper bound at {v:e}");
            assert!(b > 7.0 * 2f64.powi(k + 5), "ceil(log2) lower bound at {v:e}");
            assert_eq!(scale, (2f64.powi(k)) as f32);
        }
    }

    /// Default off: only the exact value "1" opens the N1 path.
    #[test]
    fn mla584_gate_defaults_off() {
        assert!(!enabled_from(None));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some("")));
        assert!(!enabled_from(Some("true")));
        assert!(!enabled_from(Some("2")));
        assert!(enabled_from(Some("1")));
    }
}
