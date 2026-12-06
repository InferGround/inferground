//! Tap format shared by the O0 reference (`ref-layer0`) and the ABI
//! driver (`layer0`).
//!
//! Both producers must emit the same 24 files with the same names, dtypes and
//! sha256 column, because `layer0-diff` compares them file by file. The file
//! naming, the little-endian encoding of an `f32` tap and the manifest row are
//! therefore written in exactly one place: here.
//!
//! Moved out of `ref_layer0.rs` unchanged when the driver landed; the reference's
//! numbers do not move. `sha256_hex` is dependency-free (a 60-line compression
//! function) so that both binaries stay free of extra crates.

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// bf16
// ---------------------------------------------------------------------------

/// Widens a bf16 bit pattern to f32. Exact: bf16 is the top half of an f32.
#[allow(dead_code)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Rounds an f32 to bf16 (round-to-nearest-even) and widens it back. Used to
/// reproduce the upstream bf16 store, not as a numeric approximation.
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        // NaN: keep it quiet.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

pub fn bf16_round(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

// ---------------------------------------------------------------------------
// fixed input (the gate's LCG, identical on both sides)
// ---------------------------------------------------------------------------

/// Documented LCG (Numerical Recipes 32-bit constants) in [-1, 1), bf16-rounded
/// so that the two implementations see the same bits.
pub fn fixed_input(n: usize, cols: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    let mut out = vec![0f32; n * cols];
    for v in out.iter_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let unit = ((state >> 8) as f32) / 16_777_216.0;
        *v = bf16_round(unit * 2.0 - 1.0);
    }
    out
}

// ---------------------------------------------------------------------------
// sha256 (small, dependency-free)
// ---------------------------------------------------------------------------

pub fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = bytes.to_vec();
    let bit_len = (bytes.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut a = h;
        for i in 0..64 {
            let s1 = a[4].rotate_right(6) ^ a[4].rotate_right(11) ^ a[4].rotate_right(25);
            let ch = (a[4] & a[5]) ^ (!a[4] & a[6]);
            let t1 = a[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a[0].rotate_right(2) ^ a[0].rotate_right(13) ^ a[0].rotate_right(22);
            let maj = (a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]);
            let t2 = s0.wrapping_add(maj);
            a[7] = a[6];
            a[6] = a[5];
            a[5] = a[4];
            a[4] = a[3].wrapping_add(t1);
            a[3] = a[2];
            a[2] = a[1];
            a[1] = a[0];
            a[0] = t1.wrapping_add(t2);
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(a[i]);
        }
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

// ---------------------------------------------------------------------------
// taps
// ---------------------------------------------------------------------------

pub struct Tap {
    pub name: &'static str,
    pub shape: Vec<usize>,
    pub dtype: &'static str,
    pub bytes: Vec<u8>,
}

/// An `f32` tap, little-endian, row-major: the format both producers compare.
pub fn f32_tap(name: &'static str, shape: &[usize], data: &[f32]) -> Tap {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tap { name, shape: shape.to_vec(), dtype: "f32", bytes }
}

/// An `f32` tap whose values arrive as raw bf16 bits, as a kernel writes them.
///
/// The widening is exact (bf16 is the top half of an f32), so this is a format
/// conversion and not a computation: the driver never touches the numbers.
pub fn bf16_as_f32_tap(name: &'static str, shape: &[usize], bits: &[u8]) -> Tap {
    assert_eq!(bits.len() % 2, 0, "bf16 tap needs an even byte count");
    // bf16 -> f32 is exact: the f32 bits are `(bf16 << 16)`, so in little-endian
    // the low two bytes are zero and the bf16 pair lands in the high two. The
    // old loop pushed four bytes per element through Vec's growth path, which on
    // the s21 [n, vocab] tap (132 MB in, 264 MB out) made the conversion, not the
    // read or the GEMM, the step's wall. The bytes produced here are identical.
    let mut bytes = vec![0u8; bits.len() * 2];
    for (i, pair) in bits.chunks_exact(2).enumerate() {
        let o = i * 4;
        bytes[o + 2] = pair[0];
        bytes[o + 3] = pair[1];
    }
    Tap { name, shape: shape.to_vec(), dtype: "f32", bytes }
}

/// An `i32` tap (top-k indices), little-endian.
pub fn i32_tap(name: &'static str, shape: &[usize], data: &[i32]) -> Tap {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tap { name, shape: shape.to_vec(), dtype: "i32", bytes }
}

/// An `i64` tap, little-endian, 8 bytes per element.
///
/// The vision prefix tables cross the contract as i64 on purpose: the RGB byte
/// count can exceed 2 GiB (V6'), so narrowing one would be
/// wrong. The dtype string is therefore `i64` and not `i32`.
pub fn i64_tap(name: &'static str, shape: &[usize], data: &[i64]) -> Tap {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tap { name, shape: shape.to_vec(), dtype: "i64", bytes }
}

/// An `i64` tap narrowed to the contract's `i32` top-k index file.
///
/// Expert ids are bounded by `n_routed_experts < 2^31`, so the narrowing is
/// exact; the assertion is there so an ABI that starts returning a sentinel
/// (a masked slot, for example) fails loud instead of wrapping.
pub fn i64_as_i32_tap(name: &'static str, shape: &[usize], bits: &[u8]) -> Tap {
    assert_eq!(bits.len() % 8, 0, "i64 source needs a multiple of 8 bytes");
    let mut data = Vec::with_capacity(bits.len() / 8);
    for word in bits.chunks_exact(8) {
        let v = i64::from_le_bytes([word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7]]);
        data.push(i32::try_from(v).expect("top-k index outside i32") as i32);
    }
    i32_tap(name, shape, &data)
}

/// A tap with an explicit dtype tag (an `i32` scale-factor view, say), for the
/// payloads whose interpretation belongs to the contract rather than to a numeric
/// widening.
pub fn raw_tap(name: &'static str, shape: &[usize], dtype: &'static str, bytes: &[u8]) -> Tap {
    Tap { name, shape: shape.to_vec(), dtype, bytes: bytes.to_vec() }
}

/// A raw byte tap (`u8` payload of fp8/fp4/scale data).
#[allow(dead_code)]
pub fn u8_tap(name: &'static str, shape: &[usize], bytes: &[u8]) -> Tap {
    Tap { name, shape: shape.to_vec(), dtype: "u8", bytes: bytes.to_vec() }
}

/// e4m3 code -> f32, for the run-time sanity checks (finite codes only; NaN for the
/// reserved ones).
pub fn fx_e4m3(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((code >> 3) & 0x0f) as i32;
    let man = (code & 0x07) as f32;
    if exp == 0 {
        sign * man * 2f32.powi(-9)
    } else if exp == 0x0f && man == 7.0 {
        // e4m3fn reserves the last mantissa of the last exponent for NaN. The rest of that
        // exponent is the top of the finite range, up to 448 - treating all of it as NaN made
        // every large value look non-finite, which is how a good context read as 7639 NaNs.
        f32::NAN
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

/// The canonical encoding of every contract tap: `(name, dtype)`.
///
/// Two producers write the same tap (the ABI driver and the O0 reference) and the gate
/// compares bytes, so a producer that picks a different width makes the comparison
/// meaningless: the first device gate run reported a 4x "length differs" on `t09_context`
/// because one side wrote fp8 and the other f32. This table is the single statement of
/// what a tap is, and [`Taps::push`] checks every emitted tap against it, so a drift
/// fails at the producer instead of in a comparison hours later.
pub const TAP_ENCODINGS: &[(&str, &str)] = &[
    ("t00_residual_in", "f32"),
    // The Engram layer's post-gate layer input, widened exactly; the attention norm's input on
    // layers 1 and 14.
    ("t00_engram_gated", "f32"),
    ("t01_mhc_pre_out", "f32"),
    ("t01_mhc_pre_fp8", "u8"),
    ("t01_mhc_pre_sf", "u8"),
    ("t02_mix_pre_attn", "f32"),
    ("t02_mix_post_attn", "f32"),
    ("t02_mix_comb_attn", "f32"),
    ("t02_mix_pre_ffn", "f32"),
    ("t02_mix_post_ffn", "f32"),
    ("t02_mix_comb_ffn", "f32"),
    ("t03_q_a_kv_swa", "f32"),
    ("t04_q_a", "f32"),
    ("t04_kv_compressed_pre_rope", "f32"),
    ("t04_kv_compressed_roped", "f32"),
    ("t05_kv_swa", "f32"),
    ("t06_kv_swa_normed_roped", "f32"),
    // The same rows one stage earlier: the normed+roped bf16 the e4m3 quantiser reads,
    // before its per-32-channel round trip. Diagnosis only (see DIAGNOSTIC_TAPS): the
    // contract's file set is a normal run's output, and this point exists to separate
    // "the cast amplifies an inherited difference" from "this stage introduced it".
    ("t06_kv_swa_pre_cast", "f32"),
    ("t07_q_a_norm", "f32"),
    ("t08_q_b", "f32"),
    ("t09_context", "u8"),
    ("t09_context_sf", "i32"),
    ("t10_wv", "u8"),
    ("t10_wv_sf", "i32"),
    ("t11_attn_out", "f32"),
    // The FFN input norm's bf16 input and output, widened exactly; the mix's result and the
    // gate's own input.
    ("t15_ffn_norm_in", "f32"),
    ("t15_ffn_norm", "f32"),
    ("t12_gate_bias", "f32"),
    ("t12_gate_scores", "f32"),
    ("t12_topk_idx", "i32"),
    ("t12_topk_weights", "f32"),
    ("t12_moe_out", "f32"),
    ("t13_out_norm", "f32"),
    ("t14_logits", "f32"),
    // The same decision, taken where the row is: the five words `d41f_top2_row`
    // wrote (top1/top2 index and value, non-finite count). Produced only by the
    // row-less prompt arm (`DS41F_PREFILL_TOP2=1`), so a normal run's file set does
    // not gain it; it exists so that arm's product can be compared against the host
    // scan of the row the other arm reads.
    ("t14_top2", "i32"),
    // The model tail's post-mix result (`s19_tail_post_mix`'s `tail_mixed` buffer), the
    // final norm's input, `[tokens, hidden]` bf16 widened exactly. Diagnosis only (see
    // DIAGNOSTIC_TAPS): the reference's counterpart is its `tail_norm_in` capture, from a
    // different producer, so a normal run's file set must not gain it. With this point the
    // tail comparison is file-to-file instead of a reconstruction from the norm's output.
    ("t16_tail_mixed", "f32"),
];

/// Taps written for **diagnosis only**, and never part of the pass criterion.
///
/// `t12_gate_scores` is the gate's per-expert ranking vector (`score + bias`) and
/// `t12_gate_bias` is the bias that vector was built from. The reference writes both on
/// every run; the ABI driver writes them only under `LAYER0_GATE_DIAG=1`, because
/// `d41f_moe_gate` emits the top-k and not the scores, so the driver's copy is a host
/// replication of the vector its descriptors imply. That replication is exactly the
/// measurement that separates "the scores are wrong" from "the selection over correct
/// scores is wrong", and it must not be silently part of a normal run's file set:
/// `layer0-diff` therefore skips a diagnostic tap that exists on one side only.
pub const DIAGNOSTIC_TAPS: &[&str] = &[
    "d12_moe_out_oracle",
    "d16_ffn_cast",
    "d16_ffn_cast_sf",
    "t12_gate_bias",
    "t12_gate_scores",
    // The kv norm+rope stage's pre-quantiser rows, written only under
    // `DS41F_KV_PRE_CAST=1`. They answer a question no contract tap can: whether the
    // e4m3 round trip is where a small inherited difference becomes a large one, or
    // whether the difference is already present in the norm+rope output.
    "t06_kv_swa_pre_cast",
    // The model tail's post-mix result, written only under `DS41F_TAIL_MIXED=1`. It is
    // the port-side tensor the tail report had to reconstruct from `h/w`; the reference
    // writes its counterpart as `tail_norm_in`, so this is a diagnostic and not a
    // contract row.
    "t16_tail_mixed",
];

/// Whether a tap is diagnosis-only (written by one side, excluded from the criterion).
pub fn is_diagnostic(name: &str) -> bool {
    DIAGNOSTIC_TAPS.contains(&name)
}

/// The canonical dtype of a contract tap, if it is one.
pub fn canonical_dtype(name: &str) -> Option<&'static str> {
    TAP_ENCODINGS.iter().find(|(tap, _)| *tap == name).map(|(_, dtype)| *dtype)
}

pub struct Taps(pub Vec<Tap>);

impl Taps {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    pub fn push(&mut self, tap: Tap) {
        // A tap is a **logical array**, not the buffer it was read out of: a strided
        // descriptor's storage span includes padding (FlashMLA's scale view has
        // `stride[2] = align4(n) > n`), and a reader outside this process interprets a
        // tap file as `[shape]` row-major. Writing the span made "recompute the einsum
        // from the taps" disagree with the driver's own output by l2_rel 0.66 — the
        // padding read as data. Density is therefore checked here, at the producer.
        let expected = tap
            .shape
            .iter()
            .product::<usize>()
            * match tap.dtype {
                "u8" | "i8" => 1,
                "bf16" | "f16" => 2,
                "f32" | "i32" => 4,
                "i64" => 8,
                other => panic!("{}: unknown tap dtype {other}", tap.name),
            };
        assert_eq!(
            tap.bytes.len(),
            expected,
            "{}: tap is {:?} {} = {expected} bytes but carries {} — a tap must be dense \
             (de-stride the logical elements, do not write the storage span)",
            tap.name,
            tap.shape,
            tap.dtype,
            tap.bytes.len()
        );
        // The producer is where an encoding drift must fail: a tap written at a
        // different width than `TAP_ENCODINGS` says makes every numeric comparison
        // against it meaningless (the first gate reported a 4x length difference).
        if let Some(expected) = canonical_dtype(tap.name) {
            assert_eq!(
                tap.dtype, expected,
                "{} must be encoded as {expected}, not {}",
                tap.name, tap.dtype
            );
        }
        self.0.push(tap);
    }

    pub fn names(&self) -> Vec<&'static str> {
        self.0.iter().map(|tap| tap.name).collect()
    }

    /// Writes one tap to `<dir>/taps/<name>.bin` and returns its manifest row.
    ///
    /// The streaming entry point: `--run` writes each step's taps the moment they
    /// exist, so a device run that stops at step 18 still leaves 17 steps of
    /// evidence on disk instead of nothing.
    pub fn write_one(dir: &std::path::Path, tap: &Tap) -> Result<Value, String> {
        let tap_dir = dir.join("taps");
        std::fs::create_dir_all(&tap_dir).map_err(|e| format!("create {}: {e}", tap_dir.display()))?;
        std::fs::write(tap_dir.join(format!("{}.bin", tap.name)), &tap.bytes)
            .map_err(|e| format!("write {}: {e}", tap.name))?;
        Ok(json!({
            "name": tap.name,
            "shape": tap.shape,
            "dtype": tap.dtype,
            "bytes": tap.bytes.len(),
            "sha256": sha256_hex(&tap.bytes),
        }))
    }

    /// Writes `<dir>/taps/<name>.bin` for every tap and returns the manifest
    /// rows (name, shape, dtype, bytes, sha256) in emission order.
    pub fn write(&self, dir: &std::path::Path) -> Result<Value, String> {
        let tap_dir = dir.join("taps");
        std::fs::create_dir_all(&tap_dir).map_err(|e| format!("create {}: {e}", tap_dir.display()))?;
        let mut rows = Vec::new();
        for tap in &self.0 {
            std::fs::write(tap_dir.join(format!("{}.bin", tap.name)), &tap.bytes)
                .map_err(|e| format!("write {}: {e}", tap.name))?;
            rows.push(json!({
                "name": tap.name,
                "shape": tap.shape,
                "dtype": tap.dtype,
                "bytes": tap.bytes.len(),
                "sha256": sha256_hex(&tap.bytes),
            }));
        }
        Ok(Value::Array(rows))
    }
}

impl Default for Taps {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    /// The top of e4m3fn's range is finite; only one code per sign is NaN.
    #[test]
    fn the_e4m3_decoder_keeps_the_top_of_the_range_finite() {
        assert_eq!(super::fx_e4m3(0x7e), 448.0);
        assert!(super::fx_e4m3(0x7f).is_nan());
        assert_eq!(super::fx_e4m3(0xfe), -448.0);
        assert!(super::fx_e4m3(0xff).is_nan());
        assert_eq!(super::fx_e4m3(0x78), 256.0); // exp 15, mantissa 0 -> 2^8
        assert_eq!(super::fx_e4m3(0x00), 0.0);
        assert_eq!(super::fx_e4m3(0x01), 2f32.powi(-9)); // subnormal
    }


    use super::*;

    #[test]
    fn sha256_matches_known_digest() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    }

    #[test]
    fn fixed_input_is_deterministic() {
        let a = fixed_input(16, 8, 0x2545_f491);
        let b = fixed_input(16, 8, 0x2545_f491);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| (-1.0..1.0).contains(v)));
    }

    #[test]
    fn bf16_widening_is_exact() {
        for bits in [0x0000u16, 0x3f80, 0xbf80, 0x4049, 0x7f7f] {
            let wide = bf16_to_f32(bits);
            assert_eq!(f32_to_bf16(wide), bits);
        }
    }

    #[test]
    fn bf16_tap_bytes_are_the_widened_f32_rows() {
        let bits = [0x80u8, 0x3f, 0x00, 0xc0]; // 1.0, -2.0
        let tap = bf16_as_f32_tap("t", &[2], &bits);
        assert_eq!(tap.dtype, "f32");
        assert_eq!(tap.bytes.len(), 8);
        assert_eq!(f32::from_le_bytes([tap.bytes[0], tap.bytes[1], tap.bytes[2], tap.bytes[3]]), 1.0);
        assert_eq!(f32::from_le_bytes([tap.bytes[4], tap.bytes[5], tap.bytes[6], tap.bytes[7]]), -2.0);
    }

    #[test]
    fn i64_tap_narrows_exactly_and_refuses_out_of_range() {
        let mut bits = Vec::new();
        bits.extend_from_slice(&7i64.to_le_bytes());
        bits.extend_from_slice(&(-1i64).to_le_bytes());
        let tap = i64_as_i32_tap("t", &[2], &bits);
        assert_eq!(tap.dtype, "i32");
        assert_eq!(i32::from_le_bytes([tap.bytes[0], tap.bytes[1], tap.bytes[2], tap.bytes[3]]), 7);
        assert_eq!(i32::from_le_bytes([tap.bytes[4], tap.bytes[5], tap.bytes[6], tap.bytes[7]]), -1);
        let mut bad = Vec::new();
        bad.extend_from_slice(&(i64::from(i32::MAX) + 1).to_le_bytes());
        assert!(std::panic::catch_unwind(move || i64_as_i32_tap("t", &[1], &bad)).is_err());
    }
}
