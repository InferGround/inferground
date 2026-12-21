//! Host number formats the MiMo-V2.6-Flash load path and the dump writer need, bit for bit.
//!
//! Every rule here is the one the competitor's device code or ATen uses on the GPU, so that a host
//! computation reproduces the bytes a B200 rank holds:
//! - fp32 -> bf16 rounds to nearest even (ATen `c10::BFloat16` and the CUDA cast agree);
//! - fp32 -> e4m3fn is round to nearest even with finite saturation (`__nv_cvt_float_to_fp8` with
//!   `__NV_SATFINITE`, which ATen CUDA's copy kernel uses for `float8_e4m3fn`);
//! - a division of a tensor by a Python float on CUDA is a multiply by `fl32(1 / double(b))`
//!   (ATen `BinaryDivTrueKernel.cu`, the CPU-scalar branch), so `x / 448` becomes `x * INV_448`.

/// `fl32(1 / 448)`, the reciprocal ATen CUDA multiplies by for `x / 448.0` (bits 0x3B124925).
pub const INV_448: f32 = f32::from_bits(0x3B12_4925);

/// The largest finite e4m3fn magnitude.
pub const E4M3_MAX: f32 = 448.0;

/// bf16 bits -> f32 (exact).
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// f32 -> bf16 bits, round to nearest even; NaN becomes the quiet NaN 0x7fc0 with the sign kept.
#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

/// e4m3fn byte -> f32 (exact; 0x7f and 0xff are NaN).
#[inline]
pub fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = (byte >> 3) & 0x0F;
    let man = (byte & 0x07) as f32;
    if exp == 0x0F && byte & 0x07 == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * man * (1.0 / 512.0)
    } else {
        sign * (1.0 + man / 8.0) * f32::from_bits(((exp as u32) + 120) << 23)
    }
}

/// f32 -> e4m3fn byte: round to nearest even, saturate finite overflow to +-448, NaN to 0x7f.
#[inline]
pub fn f32_to_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7F;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let mag = bits & 0x7FFF_FFFF;
    let a = f32::from_bits(mag);
    if a >= 464.0 {
        // Above the midpoint between 448 and the (absent) next value: saturate.
        return sign | 0x7E;
    }
    let exp = mag >> 23;
    let code: u32 = if exp >= 121 {
        // Normal e4m3 range (|a| >= 2^-6): keep three mantissa bits, round half to even on the rest.
        let man = mag & 0x7F_FFFF;
        let mut base = ((exp - 120) << 3) | (man >> 20);
        let rest = man & 0xF_FFFF;
        if rest > 0x8_0000 || (rest == 0x8_0000 && base & 1 == 1) {
            base += 1;
        }
        base
    } else {
        // Subnormal e4m3 range: multiples of 2^-9 (a * 512 is exact in f32).
        let scaled = a * 512.0;
        scaled.round_ties_even() as u32
    };
    sign | (code.min(0x7E) as u8)
}

/// Streaming SHA-256 (FIPS 180-4), for the load-check hashes and the dump manifest.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    filled: usize,
    length: u64,
}

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buffer: [0; 64],
            filled: 0,
            length: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8]) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K256[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.length = self.length.wrapping_add(data.len() as u64);
        if self.filled > 0 {
            let take = (64 - self.filled).min(data.len());
            self.buffer[self.filled..self.filled + take].copy_from_slice(&data[..take]);
            self.filled += take;
            data = &data[take..];
            if self.filled == 64 {
                let block = self.buffer;
                Self::compress(&mut self.state, &block);
                self.filled = 0;
            }
        }
        let mut blocks = data.chunks_exact(64);
        for block in &mut blocks {
            Self::compress(&mut self.state, block);
        }
        let rest = blocks.remainder();
        self.buffer[..rest.len()].copy_from_slice(rest);
        self.filled += rest.len();
    }

    pub fn finish_hex(mut self) -> String {
        let bit_len = self.length.wrapping_mul(8);
        let mut pad = vec![0x80u8];
        let used = (self.filled + 1) % 64;
        let zeros = if used <= 56 { 56 - used } else { 120 - used };
        pad.extend(std::iter::repeat_n(0u8, zeros));
        pad.extend_from_slice(&bit_len.to_be_bytes());
        let length = self.length;
        self.update(&pad);
        self.length = length;
        debug_assert_eq!(self.filled, 0);
        self.state.iter().map(|w| format!("{w:08x}")).collect()
    }
}

/// SHA-256 of a byte slice, lower-case hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finish_hex()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inv_448_is_the_float_reciprocal_aten_cuda_uses() {
        assert_eq!(INV_448, (1.0f64 / 448.0) as f32);
        assert_eq!(INV_448.to_bits(), 0x3B12_4925);
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let long = vec![b'a'; 1_000_000];
        assert_eq!(sha256_hex(&long), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
        let mut h = Sha256::new();
        for chunk in long.chunks(63) {
            h.update(chunk);
        }
        assert_eq!(h.finish_hex(), sha256_hex(&long));
    }

    #[test]
    fn e4m3_round_trips_every_finite_byte() {
        for byte in 0u8..=255 {
            let v = e4m3_to_f32(byte);
            if v.is_nan() {
                assert!(byte & 0x7F == 0x7F);
                continue;
            }
            assert_eq!(f32_to_e4m3(v), byte, "byte {byte:#04x} value {v}");
        }
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0x01), 1.0 / 512.0);
    }

    #[test]
    fn e4m3_rounds_half_to_even_and_saturates() {
        // Midpoint between 1.0 (0x38) and 1.125 (0x39) rounds to even 1.0; just above goes up.
        assert_eq!(f32_to_e4m3(1.0625), 0x38);
        assert_eq!(f32_to_e4m3(f32::from_bits(1.0625f32.to_bits() + 1)), 0x39);
        // Midpoint between 1.125 and 1.25 rounds to even 1.25 (0x3a).
        assert_eq!(f32_to_e4m3(1.1875), 0x3A);
        // Subnormal midpoint 1.5 * 2^-9 rounds to even 2 * 2^-9.
        assert_eq!(f32_to_e4m3(1.5 / 512.0), 0x02);
        assert_eq!(f32_to_e4m3(0.5 / 512.0), 0x00);
        // Largest subnormal 7/512 and the rounding into the first normal 2^-6.
        assert_eq!(f32_to_e4m3(7.5 / 512.0), 0x08);
        assert_eq!(f32_to_e4m3(460.0), 0x7E);
        assert_eq!(f32_to_e4m3(1.0e9), 0x7E);
        assert_eq!(f32_to_e4m3(-1.0e9), 0xFE);
        assert_eq!(f32_to_e4m3(-0.0), 0x80);
        assert_eq!(f32_to_e4m3(f32::NAN), 0x7F);
    }

    #[test]
    fn e4m3_matches_nearest_by_search_on_a_dense_sweep() {
        let finite: Vec<(u8, f32)> = (0u8..=0x7E).map(|b| (b, e4m3_to_f32(b))).collect();
        let mut bits = 0u32;
        while bits < 0x43E0_0000 {
            // up to 448.0
            let x = f32::from_bits(bits);
            let got = f32_to_e4m3(x);
            let mut best = (0u8, f64::INFINITY);
            for &(b, v) in &finite {
                let d = (v as f64 - x as f64).abs();
                if d < best.1 || (d == best.1 && b & 1 == 0) {
                    best = (b, d);
                }
            }
            assert_eq!(got, best.0, "x = {x:e} ({bits:#010x})");
            bits += 0x1F3;
        }
    }

    #[test]
    fn bf16_rounds_half_to_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8001)), 0x3F81);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
    }
}
