//! R3 G8a: the reference-audio resample to 32 kHz, as SGLang 0.5.23 runs it on the host
//! (`minimax_h3/reference_encoding.py` `_audio_resampler` = `torchaudio.transforms.Resample(sr, 32000)`, then
//! `torchaudio.functional._apply_sinc_resample_kernel`):
//!   orig = sr / gcd, new = 32000 / gcd
//!   x = F.pad(waveform [C, N], (width, width + orig))           zeros
//!   y = F.conv1d(x[:, None], kernel [new, 1, taps], stride=orig)   [C, new, T], T = N / orig + 1
//!   y = y.transpose(1, 2).reshape(C, -1)[..., :ceil(float32(new * N / orig))]   (see [`out_len`])
//! The float32 kernel depends only on the rate. torch builds it in float64 with MKL VML sin / cos (closed source),
//! so it is replayed from `sgl_resample_kernels.bin`, recorded by scripts/mxh3/r3/g8a_resample_tables.py in the
//! SGLang venv (a rate without a recorded kernel is refused). The CPU conv1d of this shape (one input channel)
//! accumulates each output over the taps in order with fused multiply-adds from 0.0 (checked against torch on
//! the host, C-b gate `g8a_cb_resample.py`), which is what `resample_to_32k` does with `f32::mul_add`.
//! English-only code.

use std::sync::OnceLock;

pub const TARGET_RATE: u32 = 32000;
const TABLE: &[u8] = include_bytes!("sgl_resample_kernels.bin");

/// One recorded kernel.
pub struct Kernel {
    pub sr: u32,
    pub orig: usize,
    pub new: usize,
    pub width: usize,
    pub taps: usize,
    /// [new, taps] row-major
    pub k: Vec<f32>,
}

fn parse(t: &[u8]) -> Result<Vec<Kernel>, String> {
    let magic = b"IGRK1\n";
    if !t.starts_with(magic) {
        return Err("resample table: bad magic".into());
    }
    let mut p = magic.len();
    let u32_at = |p: &mut usize| -> Result<u32, String> {
        let b = t.get(*p..*p + 4).ok_or("resample table: truncated")?;
        *p += 4;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    };
    let count = u32_at(&mut p)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let sr = u32_at(&mut p)?;
        let (orig, new, width, taps) =
            (u32_at(&mut p)? as usize, u32_at(&mut p)? as usize, u32_at(&mut p)? as usize, u32_at(&mut p)? as usize);
        let g = gcd(sr as u64, TARGET_RATE as u64) as usize;
        if sr as usize != orig * g || TARGET_RATE as usize != new * g || taps != 2 * width + orig {
            return Err(format!("resample table: inconsistent entry sr={sr}"));
        }
        let n = new * taps;
        let b = t.get(p..p + 4 * n).ok_or("resample table: truncated kernel")?;
        p += 4 * n;
        let k = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        out.push(Kernel { sr, orig, new, width, taps, k });
    }
    if p != t.len() {
        return Err("resample table: trailing bytes".into());
    }
    Ok(out)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The recorded kernels (parsed once).
pub fn kernels() -> &'static [Kernel] {
    static K: OnceLock<Vec<Kernel>> = OnceLock::new();
    K.get_or_init(|| parse(TABLE).expect("sgl_resample_kernels.bin"))
}

/// The recorded kernel for `sr`, `None` when the rate has none (the front door refuses such a source).
pub fn kernel_for(sr: u32) -> Option<&'static Kernel> {
    kernels().iter().find(|k| k.sr == sr)
}

/// Whether a reference audio at `sr` can be served: 32 kHz (no resample) or a recorded rate.
pub fn rate_supported(sr: u32) -> bool {
    sr == TARGET_RATE || kernel_for(sr).is_some()
}

/// Output length of one channel: `torch.ceil(torch.as_tensor(new * n / orig))`. Python divides in float64, but
/// `as_tensor` of a Python float makes a tensor of the default dtype (float32), so the quotient is rounded to
/// float32 before the ceil: 320 * 646834 / 441 = 469358.0045 becomes 469358.0 (not 469359).
pub fn out_len(k: &Kernel, n: usize) -> usize {
    (((k.new as f64 * n as f64) / k.orig as f64) as f32).ceil() as usize
}

/// Resample `wave` ([channels, n] row-major, float32) from `sr` to 32 kHz; returns [channels, n_out] row-major.
/// 32 kHz input is returned unchanged (SGLang skips the resampler).
/// G8b P1a: the output blocks are split over up to 16 threads (SGLang's torchaudio conv1d runs multi-threaded);
/// every output still accumulates its taps in order from 0.0, so the result is bitwise the single-thread one.
pub fn resample_to_32k(wave: &[f32], channels: usize, sr: u32) -> Result<(Vec<f32>, usize), String> {
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).clamp(1, 16);
    resample_to_32k_threads(wave, channels, sr, threads)
}

/// [`resample_to_32k`] on `threads` threads (1: the sequential loop).
pub fn resample_to_32k_threads(wave: &[f32], channels: usize, sr: u32, threads: usize)
                               -> Result<(Vec<f32>, usize), String> {
    if channels == 0 || wave.len() % channels != 0 {
        return Err(format!("resample: {} samples is not a multiple of {channels} channels", wave.len()));
    }
    let n = wave.len() / channels;
    if sr == TARGET_RATE {
        return Ok((wave.to_vec(), n));
    }
    let k = kernel_for(sr).ok_or_else(|| format!("resample: no recorded kernel for {sr} Hz"))?;
    let (orig, new, width, taps) = (k.orig, k.new, k.width, k.taps);
    let padded = n + 2 * width + orig;
    let t_count = (padded - taps) / orig + 1;
    let keep = out_len(k, n);
    debug_assert!(keep <= t_count * new);
    let mut out = Vec::with_capacity(channels * keep);
    let mut xp = vec![0f32; padded];
    // one output block (the `new` outputs of input window t)
    let block = |xp: &[f32], t: usize, dst: &mut [f32]| {
        let x = &xp[t * orig..t * orig + taps];
        for (j, d) in dst.iter_mut().enumerate() {
            let kj = &k.k[j * taps..(j + 1) * taps];
            let mut acc = 0f32;
            for c in 0..taps {
                acc = kj[c].mul_add(x[c], acc);
            }
            *d = acc;
        }
    };
    let threads = threads.clamp(1, t_count.max(1));
    let per = t_count.div_ceil(threads);
    let mut row = vec![0f32; t_count * new];
    for ch in 0..channels {
        xp[width..width + n].copy_from_slice(&wave[ch * n..(ch + 1) * n]);
        if threads == 1 {
            for (t, dst) in row.chunks_mut(new).enumerate() {
                block(&xp, t, dst);
            }
        } else {
            let xp = &xp;
            std::thread::scope(|s| {
                for (ci, chunk) in row.chunks_mut(per * new).enumerate() {
                    s.spawn(move || {
                        for (lt, dst) in chunk.chunks_mut(new).enumerate() {
                            block(xp, ci * per + lt, dst);
                        }
                    });
                }
            });
        }
        out.extend_from_slice(&row[..keep]);
    }
    Ok((out, keep))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threaded_resample_is_bitwise_the_sequential_one() {
        // a deterministic pseudo-random stereo signal at every recorded rate
        for k in kernels() {
            let n = 7919usize;
            let mut x = 0x2545f491u32;
            let wave: Vec<f32> = (0..2 * n).map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32) * 2.0 - 1.0
            }).collect();
            let (a, na) = resample_to_32k_threads(&wave, 2, k.sr, 1).unwrap();
            for th in [2usize, 3, 7, 16] {
                let (b, nb) = resample_to_32k_threads(&wave, 2, k.sr, th).unwrap();
                assert_eq!(na, nb);
                assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "sr {} threads {th}", k.sr);
            }
        }
    }

    #[test]
    fn table_parses_with_the_recorded_rates() {
        let rates: Vec<u32> = kernels().iter().map(|k| k.sr).collect();
        assert_eq!(rates, [8000, 11025, 12000, 16000, 22050, 24000, 44100, 48000, 64000, 88200, 96000, 176400, 192000]);
        let k = kernel_for(44100).unwrap();
        assert_eq!((k.orig, k.new, k.width, k.taps), (441, 320, 9, 459));
        assert!(rate_supported(32000) && !rate_supported(44101) && !rate_supported(0));
    }

    #[test]
    fn lengths_follow_torch() {
        let k = kernel_for(44100).unwrap();
        // 1 s at 44.1 kHz -> 32000; ceil(320 * 1 / 441) = 1
        assert_eq!(out_len(k, 44100), 32000);
        assert_eq!(out_len(k, 1), 1);
        // the quotient goes through float32 before the ceil (the two C-b gate cases)
        assert_eq!(out_len(k, 646834), 469358);
        assert_eq!(out_len(kernel_for(88200).unwrap(), 1198514), 434835);
        let (y, m) = resample_to_32k(&vec![0.25f32; 2 * 4410], 2, 44100).unwrap();
        assert_eq!((m, y.len()), (3200, 6400));
        let (y, m) = resample_to_32k(&[1.0, 2.0, 3.0, 4.0], 2, 32000).unwrap();
        assert_eq!((m, y), (2, vec![1.0, 2.0, 3.0, 4.0]));
        assert!(resample_to_32k(&[0.0; 3], 2, 44100).is_err());
        assert!(resample_to_32k(&[0.0; 4], 2, 44101).is_err());
    }
}
