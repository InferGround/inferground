//! R1 S4a: the initial noise of a MiniMax-H3 request, bit for bit as SGLang 0.5.23 draws it on the CPU
//! (latent_preparation.py `_prepare_denoise_state_from_plan`):
//!   video  torch.Generator().manual_seed(seed); torch.randn(1, 24, T, H, W, float32) -> patchify [1, 2, 2]
//!   audio  a fresh generator re-seeded with the same seed; torch.randn(2 * audio_t, 32, float32)
//!
//! torch 2.14.1 (git 5c48869) CPU `normal_` on a contiguous float tensor of >= 16 elements is
//! `normal_fill` (aten/src/ATen/native/cpu/DistributionTemplates.h): every element first gets
//! `uniform_real_distribution<float>(0, 1)` = (mt19937() & (2^24 - 1)) * 2^-24, then each block of 16
//! goes through Box-Muller on 8 pairs (u1 = 1 - d[j], u2 = d[j + 8]); a tail that is not a multiple of
//! 16 is redrawn as 16 fresh uniforms over the last 16 elements and transformed again.
//!
//! The installed build dispatches the AVX2 kernel (`NormalFill16<float, true>`): radius =
//! sqrt(-2 * log256_ps(u1)), theta = (2 pi as float) * u2, sincos256_ps(theta), out = fma(n, std, mean)
//! (exact for std 1, mean 0). log256_ps / sincos256_ps are the Cephes ports of avx_mathfun.h; the
//! compiler contracts their mul/add pairs into FMA. The contraction pattern below was pinned by
//! comparison with torch.randn (all elements identical for 100,000 draws and the full request sizes,
//! see the tests): every `y = y * x; y = y + p` polynomial step is fma(y, x, p); in log the
//! `y * z` is fused with the following `+ e * q1` (fma(y, z, round(e * q1))); in the cosine
//! polynomial the last `y * z` is fused with `- z * 0.5` (fma(y, z, -round(z * 0.5))); the range
//! reduction steps are fma(y, dp, x); `y2 * x + x` is fma(y2, x, x); `x + e * q2` is fma(e, q2, x).
//! English-only code.

/// at::mt19937 (the standard MT19937, seeded with the low 32 bits of the seed).
pub struct Mt19937 {
    mt: [u32; 624],
    i: usize,
}

impl Mt19937 {
    pub fn new(seed: u64) -> Mt19937 {
        let mut mt = [0u32; 624];
        mt[0] = seed as u32;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { mt, i: 624 }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % 624] & 0x7fff_ffff);
                self.mt[k] = self.mt[(k + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { 0x9908_b0df } else { 0 };
            }
            self.i = 0;
        }
        let mut y = self.mt[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// uniform_real_distribution<float>(0, 1): 24 random bits scaled by 2^-24 (exact in float).
    pub fn uniform_f32(&mut self) -> f32 {
        ((self.next_u32() & 0x00ff_ffff) as f64 * (1.0f64 / (1u64 << 24) as f64)) as f32
    }
}

const LOG_P: [f32; 9] = [
    7.0376836292E-2, -1.1514610310E-1, 1.1676998740E-1, -1.2420140846E-1, 1.4249322787E-1,
    -1.6668057665E-1, 2.0000714765E-1, -2.4999993993E-1, 3.3333331174E-1,
];
const LOG_Q1: f32 = -2.12194440e-4;
const LOG_Q2: f32 = 0.693359375;
// Cephes SQRTHF (0.707106781186547524); the std constant has the same f32 bits (0x3f3504f3)
const SQRTHF: f32 = std::f32::consts::FRAC_1_SQRT_2;
const FOPI: f32 = 1.27323954473516;
const DP: [f32; 3] = [-0.78515625, -2.4187564849853515625e-4, -3.77489497744594108e-8];
const SINCOF: [f32; 3] = [-1.9515295891E-4, 8.3321608736E-3, -1.6666654611E-1];
const COSCOF: [f32; 3] = [2.443315711809948E-005, -1.388731625493765E-003, 4.166664568298827E-002];

/// One lane of avx_mathfun log256_ps (inputs here are in (0, 1]).
fn log256(x: f32) -> f32 {
    let x = x.max(f32::from_bits(0x0080_0000));
    let imm0 = (x.to_bits() >> 23) as i32;
    let mut x = f32::from_bits((x.to_bits() & !0x7f80_0000) | 0.5f32.to_bits());
    let mut e = (imm0 - 0x7f) as f32;
    e += 1.0;
    let mask = x < SQRTHF;
    let tmp = if mask { x } else { 0.0 };
    x -= 1.0;
    e -= if mask { 1.0 } else { 0.0 };
    x += tmp;
    let z = x * x;
    let mut y = LOG_P[0];
    for &p in &LOG_P[1..] {
        y = y.mul_add(x, p);
    }
    y *= x;
    y = y.mul_add(z, e * LOG_Q1);
    y = (-z).mul_add(0.5, y);
    x += y;
    e.mul_add(LOG_Q2, x)
}

/// One lane of avx_mathfun sincos256_ps: (sin, cos).
fn sincos256(x: f32) -> (f32, f32) {
    let mut sign_sin = x.to_bits() & 0x8000_0000;
    let mut x = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    let y = x * FOPI;
    let mut j = y as i32; // _mm256_cvttps_epi32 (truncation)
    j = (j + 1) & !1;
    let y = j as f32;
    let swap = ((j & 4) as u32) << 29;
    let poly = (j & 2) == 0;
    for &d in &DP {
        x = y.mul_add(d, x);
    }
    let sign_cos = ((!(j - 2) & 4) as u32) << 29;
    sign_sin ^= swap;
    let z = x * x;
    let mut yc = COSCOF[0];
    yc = yc.mul_add(z, COSCOF[1]);
    yc = yc.mul_add(z, COSCOF[2]);
    yc *= z;
    yc = yc.mul_add(z, -(z * 0.5));
    yc += 1.0;
    let mut ys = SINCOF[0];
    ys = ys.mul_add(z, SINCOF[1]);
    ys = ys.mul_add(z, SINCOF[2]);
    ys *= z;
    ys = ys.mul_add(x, x);
    let (s, c) = if poly { (ys, yc) } else { (yc, ys) };
    (f32::from_bits(s.to_bits() ^ sign_sin), f32::from_bits(c.to_bits() ^ sign_cos))
}

const TWO_PI: f32 = (2.0f64 * std::f64::consts::PI) as f32;

fn normal_fill_16(d: &mut [f32]) {
    for j in 0..8 {
        let u1 = 1.0f32 - d[j];
        let u2 = d[j + 8];
        let radius = (-2.0f32 * log256(u1)).sqrt();
        let (s, c) = sincos256(TWO_PI * u2);
        d[j] = (radius * c).mul_add(1.0, 0.0);
        d[j + 8] = (radius * s).mul_add(1.0, 0.0);
    }
}

/// torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=float32) for n >= 16.
pub fn randn(n: usize, seed: u64) -> Vec<f32> {
    assert!(n >= 16, "randn below 16 elements takes torch's serial path, not modelled here");
    randn_threads(n, seed, crate::sgl_par::width())
}

/// [`randn`] with the Box-Muller groups split over `threads` threads (G8b P1a). The generator still draws every
/// uniform in order on this thread; each 16-group is transformed from its own 16 uniforms alone, and the tail
/// group (n % 16 != 0) is redrawn after every full group is done, as torch does, so the output is bitwise the
/// single-thread one.
pub fn randn_threads(n: usize, seed: u64, threads: usize) -> Vec<f32> {
    assert!(n >= 16, "randn below 16 elements takes torch's serial path, not modelled here");
    let mut g = Mt19937::new(seed);
    let mut d: Vec<f32> = (0..n).map(|_| g.uniform_f32()).collect();
    let full = n - n % 16;
    crate::sgl_par::for_chunks(&mut d[..full], 16, threads, |_, chunk| {
        for grp in chunk.chunks_exact_mut(16) {
            normal_fill_16(grp);
        }
    });
    if n % 16 != 0 {
        let tail = &mut d[n - 16..];
        for v in tail.iter_mut() {
            *v = g.uniform_f32();
        }
        normal_fill_16(tail);
    }
    d
}

/// minimax_h3_patchify_video_latent with patch [1, 2, 2]: [1, c, t, h, w] -> rows [t * h/2 * w/2, c * 4]
/// (einsum "nctrhpwq->nthwcrpq").
/// G8b P1a: the output rows are split over threads (a pure gather, bitwise the serial loop).
pub fn patchify_video(x: &[f32], c: usize, t: usize, h: usize, w: usize) -> Vec<f32> {
    assert_eq!(x.len(), c * t * h * w);
    let (hh, ww) = (h / 2, w / 2);
    let mut out = vec![0f32; x.len()];
    let row = c * 4;
    crate::sgl_par::for_chunks(&mut out, row, crate::sgl_par::width(), |start, chunk| {
        for (r, dst) in chunk.chunks_exact_mut(row).enumerate() {
            let rr = start / row + r;
            let (ti, hi, wi) = (rr / (hh * ww), rr / ww % hh, rr % ww);
            let mut k = 0;
            for ci in 0..c {
                for p in 0..2 {
                    for q in 0..2 {
                        dst[k] = x[((ci * t + ti) * h + 2 * hi + p) * w + 2 * wi + q];
                        k += 1;
                    }
                }
            }
        }
    });
    out
}

/// The request's initial latent rows: (video rows [T * H/2 * W/2, 96], audio rows [2 * audio_t, 32]).
pub fn initial_rows(seed: u64, latent_t: usize, latent_h: usize, latent_w: usize, audio_t: usize) -> (Vec<f32>, Vec<f32>) {
    let v = randn(24 * latent_t * latent_h * latent_w, seed);
    let video = patchify_video(&v, 24, latent_t, latent_h, latent_w);
    let audio = randn(2 * audio_t * 32, seed);
    (video, audio)
}

/// condition_noise.py `minimax_h3_imgvid_cond_noise_aug_rows`: `clean` rows [n, 96] fp32 in packed condition
/// order, `shapes` (latent_t, latent_h, latent_w) per condition. Every condition draws
/// torch.randn(1, 24, target_latent_t + n_cond, h, w) from a fresh CPU generator seeded with `seed`, keeps the
/// first latent_t frames, patchifies [1, 2, 2], and mixes t * clean + (1 - t) * noise with t = f32(noise_aug)
/// (three separately rounded fp32 ops, as the three torch kernels do). noise_aug == 1 returns `clean` as is.
pub fn imgvid_cond_noise_aug_rows(clean: &[f32], shapes: &[(usize, usize, usize)], target_latent_t: usize, seed: u64,
                                  noise_aug: f64) -> Result<Vec<f32>, String> {
    if !(0.0..=1.0).contains(&noise_aug) {
        return Err(format!("noise_aug must be in [0, 1], got {noise_aug}"));
    }
    if noise_aug == 1.0 {
        return Ok(clean.to_vec());
    }
    if clean.len() % 96 != 0 {
        return Err(format!("clean imgvid condition rows must have shape [n, 96], got {} values", clean.len()));
    }
    if target_latent_t == 0 || shapes.is_empty() {
        return Err("target_latent_t and the condition shapes must be non-empty".into());
    }
    let mut expected = 0;
    for &(lt, lh, lw) in shapes {
        if lt == 0 || lh == 0 || lw == 0 || lh % 2 != 0 || lw % 2 != 0 {
            return Err(format!("imgvid condition shape must be positive and spatially even, got {:?}", (lt, lh, lw)));
        }
        expected += lt * (lh / 2) * (lw / 2);
    }
    if clean.len() / 96 != expected {
        return Err(format!("clean imgvid condition rows {} != shape-derived rows {expected}", clean.len() / 96));
    }
    let t = noise_aug as f32;
    let one_minus_t = 1.0f32 - t;
    let full_t = target_latent_t + shapes.len();
    let mut out = Vec::with_capacity(clean.len());
    let mut row = 0;
    let mut memo: Option<((usize, usize, usize), Vec<f32>)> = None;
    for &(lt, lh, lw) in shapes {
        if full_t < lt {
            return Err(format!("condition latent_t {lt} exceeds the noise draw length {full_t}"));
        }
        // same seed, same draw length, same shape -> the same noise rows; reuse them
        let rows = match &memo {
            Some((k, r)) if *k == (lt, lh, lw) => r.clone(),
            _ => {
                let full = randn(24 * full_t * lh * lw, seed);
                let frame = lh * lw;
                let mut head = Vec::with_capacity(24 * lt * frame);
                for c in 0..24 {
                    head.extend_from_slice(&full[c * full_t * frame..c * full_t * frame + lt * frame]);
                }
                let r = patchify_video(&head, 24, lt, lh, lw);
                memo = Some(((lt, lh, lw), r.clone()));
                r
            }
        };
        let part = &clean[row * 96..row * 96 + rows.len()];
        let at = out.len();
        out.resize(at + rows.len(), 0.0);
        crate::sgl_par::for_chunks(&mut out[at..], 1, crate::sgl_par::width(), |start, chunk| {
            for (k, d) in chunk.iter_mut().enumerate() {
                let a = t * part[start + k];
                let b = one_minus_t * rows[start + k];
                *d = a + b;
            }
        });
        row += rows.len() / 96;
    }
    Ok(out)
}

/// condition_noise.py `minimax_h3_audio_cond_noise_aug_rows`: `clean` audio condition rows [2 * sum(T), 32]
/// fp32 in canonical request order, `audio_ts` each audio-bearing condition's latent T. Every condition draws
/// torch.randn([2 * T, 32]) from a fresh CPU generator seeded with `seed + 1` (each condition restarts the same
/// stream) and mixes t * clean + (1 - t) * noise in fp32 on the host. noise_aug == 1 returns `clean` as is.
pub fn audio_cond_noise_aug_rows(clean: &[f32], audio_ts: &[usize], seed: u64, noise_aug: f64)
                                 -> Result<Vec<f32>, String> {
    if !(0.0..=1.0).contains(&noise_aug) {
        return Err(format!("noise_aug must be in [0, 1], got {noise_aug}"));
    }
    if noise_aug == 1.0 {
        return Ok(clean.to_vec());
    }
    if clean.len() % 32 != 0 {
        return Err(format!("clean audio condition rows must have shape [n, 32], got {} values", clean.len()));
    }
    if audio_ts.is_empty() {
        return Err("condition_audio_t must not be empty".into());
    }
    if audio_ts.contains(&0) {
        return Err(format!("condition audio latent lengths must be positive, got {audio_ts:?}"));
    }
    let expected: usize = 2 * audio_ts.iter().sum::<usize>();
    if clean.len() / 32 != expected {
        return Err(format!("clean audio condition rows {} != shape-derived rows {expected}", clean.len() / 32));
    }
    let seed1 = seed.checked_add(1).ok_or_else(|| format!("seed {seed} + 1 does not fit a torch generator seed"))?;
    let t = noise_aug as f32;
    let one_minus_t = 1.0f32 - t;
    let mut out = Vec::with_capacity(clean.len());
    let mut off = 0;
    // a fresh draw per condition, as SGLang does (one concatenated draw would differ)
    for &at in audio_ts {
        let n = 2 * at * 32;
        let noise = randn(n, seed1);
        out.extend(clean[off..off + n].iter().zip(&noise).map(|(&c, &z)| {
            let a = t * c;
            let b = one_minus_t * z;
            a + b
        }));
        off += n;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// sum((i + 1) * bits[i]) mod 2^64, the checksum the reference values were computed with.
    fn ck(v: &[f32]) -> u64 {
        v.iter().enumerate().fold(0u64, |a, (i, x)| a.wrapping_add((i as u64 + 1).wrapping_mul(x.to_bits() as u64)))
    }

    #[test]
    fn short_tail_matches_torch() {
        // torch.randn(17, generator=manual_seed(123))
        let v = randn(17, 123);
        assert_eq!((v[0].to_bits(), v[1].to_bits(), v[16].to_bits()), (0x3eacbbc9, 0xbf829ed3, 0xbf48ec26));
        assert_eq!(ck(&v), 388000419958);
    }

    #[test]
    fn request_noise_matches_torch_and_the_refpack() {
        // torch.randn(1, 24, 37, 48, 84) and torch.randn(414, 32), seed 7; and the refpack's
        // latents/initial.pt rows (req2 lossless), checksums computed with torch on the host.
        let v = randn(24 * 37 * 48 * 84, 7);
        assert_eq!(ck(&v), 13797094169211459101);
        let (video, audio) = initial_rows(7, 37, 48, 84, 207);
        assert_eq!(ck(&video), 10930228477594888241);
        assert_eq!(ck(&audio), 185785211561222294);
        assert_eq!(audio[audio.len() - 1].to_bits(), 0xbf6eb06d);
    }

    /// G8b P1a: the threaded Box-Muller / patchify / mixing against torch 2.x CPU (SGLang 0.5.23's venv):
    /// torch.randn(n, generator=manual_seed(seed)), minimax_h3_patchify_video_latent of randn(1, 24, t, h, w), and
    /// SGLang's minimax_h3_imgvid_cond_noise_aug_rows itself (imgvid_cond_num_frames = the condition count) on
    /// clean rows (i % 1013) / 1024 - 0.5; at 1, 3 and 16 threads (and the default width).
    #[test]
    fn threaded_noise_matches_torch_for_many_seeds_and_shapes() {
        let randn_ref: [(usize, u64, u64); 9] = [
            (16, 0, 253248405101), (17, 123, 388000419958), (31, 42, 1237260339459), (48, 7, 2736918609114),
            (1000, 99, 1070812000149084), (65536 * 3 + 5, 2024, 4333243383622357359),
            (24 * 5 * 30 * 54, 123456789, 3395638223035014732), (24 * 33 * 48 * 84, 31337, 18171486773625182056),
            (24 * 33 * 48 * 84, (1 << 40) + 3, 4833521026875498330),
        ];
        for &(n, seed, want) in &randn_ref {
            for threads in [1usize, 3, 16] {
                assert_eq!(ck(&randn_threads(n, seed, threads)), want, "randn n {n} seed {seed} threads {threads}");
            }
            assert_eq!(ck(&randn(n, seed)), want, "randn n {n} seed {seed} default width");
        }
        for &(seed, t, h, w, want) in &[(7u64, 5usize, 30usize, 54usize, 3375039577086318598u64),
                                         (11, 9, 16, 24, 7328128362398728032)] {
            assert_eq!(ck(&patchify_video(&randn(24 * t * h * w, seed), 24, t, h, w)), want, "patchify seed {seed}");
        }
        let cases: [(u64, Vec<(usize, usize, usize)>, usize, f64, u64); 2] = [
            (5, vec![(3, 16, 24)], 4, 0.75, 817456716967531276),
            (19, vec![(2, 30, 54), (2, 30, 54), (1, 16, 24)], 5, 0.9, 10482060262746520192),
        ];
        for (seed, shapes, tl, aug, want) in cases {
            let rows: usize = shapes.iter().map(|&(a, b, c)| a * (b / 2) * (c / 2)).sum();
            let clean: Vec<f32> = (0..rows * 96).map(|i| (i % 1013) as f32 / 1024.0 - 0.5).collect();
            let out = imgvid_cond_noise_aug_rows(&clean, &shapes, tl, seed, aug).expect("cond noise");
            assert_eq!(ck(&out), want, "cond noise seed {seed} shapes {shapes:?}");
        }
    }
}
