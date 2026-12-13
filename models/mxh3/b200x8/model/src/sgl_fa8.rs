//! R2 FP8 steps 2 and 3: the DiT blocks' self-attention on cuDNN's FP8 SDPA, behind `IG_MXH3_FP8_ATTN`
//! (default off; a precision-affecting, experimental option, not adopted: never on by default and
//! not in the recommended configuration). Independent of `IG_MXH3_MXFP8`.
//!   IG_MXH3_FP8_ATTN=1  step 2: one scale shared by q, k and v (below)
//!   IG_MXH3_FP8_ATTN=2  step 3: q, k and v each with their own scale, as SGLang's aiter backend quantizes them
//!                       (aiter.py:301-303): each is first copied out of the interleaved layout into a contiguous
//!                       tensor (cudaMemcpy2DAsync; SGLang's wrapper does `x.contiguous()`), then quantized by
//!                       the same SGLang kernel, one launch each; cuDNN gets descale_q, descale_k, descale_v
//!
//! Per block and rank, after the q/k/v all-to-all (recv = [seq, 7 heads, q|k|v, 128] bf16):
//!   main segment (rows 0..used)  SGLang's per-tensor FP8 quantizer (`_per_tensor_quant_fp8_kernel`, the
//!                                q/k/v quantizer of SGLang's diffusion FP8 attention, aiter.py) over the whole
//!                                segment: one scale = amax(|q|,|k|,|v|) / 448 shared by q, k and v, e4m3 out in
//!                                the same interleaved layout; then cuDNN FP8 SDPA with descale_q = descale_k =
//!                                descale_v = that scale, bf16 output into the same rows as the bf16 path
//!   pad segment (used..seq)      unchanged bf16 cuDNN SDPA (the rows that only pad the sequence to 8 x 4720;
//!                                none of their outputs reaches the video or the audio)
//! Softmax probabilities P are in [0, 1] (the row max is subtracted), so their FP8 scale is static:
//! scale_s = 448, descale_s = 1/448 (P x 448 uses the whole e4m3 range). O is bf16, scale_o = 1.
//! Why mode 1 shares one scale: the three are interleaved per head in the all-to-all output and SGLang's
//! quantizer takes a contiguous range; mode 2 pays a de-interleaving copy for separate scales.
//! The refiner's attention and everything outside the 50 DiT blocks are unchanged.
//! English-only code.

pub const ENV: &str = "IG_MXH3_FP8_ATTN";
/// FP8 e4m3 max (torch.finfo(float8_e4m3fn).max).
pub const E4M3_MAX: f32 = 448.0;
/// [descale_s, scale_s, scale_o]: P in [0, 1] mapped onto the e4m3 range; bf16 output unscaled.
pub const STATIC_SCALES: [f32; 3] = [1.0 / E4M3_MAX, E4M3_MAX, 1.0];
/// Byte offsets in the scale buffer: the quantizer's descales (q, k, v; mode 1 uses only the first), then the
/// static three (16-byte slots: the quantizer's pointer must be 16-byte aligned).
pub const SLOT_DESCALE: [usize; 3] = [0, 16, 32];
pub const SLOT_STATIC: [usize; 3] = [48, 64, 80];
pub const SCALE_BYTES: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Step 2: one scale over the interleaved q|k|v segment.
    Shared,
    /// Step 3: q, k and v each contiguous with their own scale.
    PerTensor,
}

/// `IG_MXH3_FP8_ATTN`: "1" shared scale, "2" per-tensor scales; unset or any other value leaves bf16.
pub fn mode_of(v: Option<&str>) -> Option<Mode> {
    match v {
        Some("1") => Some(Mode::Shared),
        Some("2") => Some(Mode::PerTensor),
        _ => None,
    }
}

pub fn mode() -> Option<Mode> {
    mode_of(std::env::var(ENV).ok().as_deref())
}

pub fn enabled() -> bool {
    mode().is_some()
}

/// Where the e4m3 q, k and v of one segment sit and how cuDNN reads them. The bf16 segment is
/// [rows = seq x heads, q|k|v, d]. Returns (element offsets of q, k, v in the e4m3 buffer, [b, h, s, d] strides
/// in elements, element count quantized per launch).
pub fn layout(mode: Mode, seq: usize, heads: usize, d: usize) -> ([usize; 3], [i64; 4], usize) {
    let n = seq * heads * d;
    match mode {
        Mode::Shared => ([0, d, 2 * d], [(3 * n) as i64, (3 * d) as i64, (heads * 3 * d) as i64, 1], 3 * n),
        Mode::PerTensor => ([0, n, 2 * n], [n as i64, d as i64, (heads * d) as i64, 1], n),
    }
}

/// The scale buffer's initial bytes: zero descale slot, then the static scales each at its slot.
pub fn scale_image() -> [u8; SCALE_BYTES] {
    let mut b = [0u8; SCALE_BYTES];
    for (v, at) in STATIC_SCALES.iter().zip(SLOT_STATIC) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    b
}

#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub mod device {
    use crate::sgl_r1::device::upload;
    use mxh3_kernels::ops::{DeviceBuf, Ops};
    use mxh3_kernels::sgl::{DevPtr, Fa8};

    use super::Mode;

    /// The FP8 attention state of one rank: the quantizer, the e4m3 copy of a segment's q/k/v, the scales and
    /// (mode 2) the contiguous bf16 q, k, v.
    pub struct Fa8Attn {
        pub mode: Mode,
        pub fa8: Fa8,
        pub q8: DeviceBuf,
        pub split: Option<DeviceBuf>,
        pub scales: DeviceBuf,
        pub max_elems: usize,
    }

    impl Fa8Attn {
        /// `max_elems`: the largest segment's q/k/v element count (seq x 7 x 3 x 128).
        pub fn open(ops: &Ops, device: i32, max_elems: usize, mode: Mode) -> Result<Fa8Attn, String> {
            let fa8 = Fa8::open(device)?;
            let q8 = ops.alloc(max_elems.max(16))?;
            let split = match mode {
                Mode::PerTensor => Some(ops.alloc(2 * max_elems.max(16))?),
                Mode::Shared => None,
            };
            let scales = upload(ops, &super::scale_image())?;
            Ok(Fa8Attn { mode, fa8, q8, split, scales, max_elems })
        }

        pub fn open_if_enabled(ops: &Ops, device: i32, max_elems: usize) -> Result<Option<Fa8Attn>, String> {
            match super::mode() {
                Some(m) => Fa8Attn::open(ops, device, max_elems, m).map(Some),
                None => Ok(None),
            }
        }

        fn at(&self, bytes: usize) -> DevPtr {
            (self.scales.as_ptr() as usize + bytes) as DevPtr
        }

        pub fn q8(&self) -> DevPtr {
            self.q8.as_ptr() as DevPtr
        }

        /// Quantize one segment's q/k/v (`x` = bf16 [seq x heads, q|k|v, d]) into the e4m3 buffer and the
        /// descale slot(s). Returns the e4m3 q, k, v pointers and their [b, h, s, d] strides for cuDNN.
        pub fn quant_segment(&self, s: DevPtr, x: DevPtr, seq: usize, heads: usize, d: usize)
            -> Result<([DevPtr; 3], [i64; 4]), String> {
            let (offs, strides, n) = super::layout(self.mode, seq, heads, d);
            if 3 * seq * heads * d > self.max_elems {
                return Err(format!("fa8: segment of {} elements > {}", 3 * seq * heads * d, self.max_elems));
            }
            let q8 = self.q8() as usize;
            let ptrs = offs.map(|o| (q8 + o) as DevPtr);
            match self.mode {
                Mode::Shared => self.fa8.quant(s, x, ptrs[0], self.at(super::SLOT_DESCALE[0]), n as i64)?,
                Mode::PerTensor => {
                    let split = self.split.as_ref().ok_or("fa8: no split buffer")?.as_ptr() as usize;
                    let (row, part, rows) = (3 * d * 2, d * 2, seq * heads);
                    for (t, &slot) in super::SLOT_DESCALE.iter().enumerate() {
                        let dst = (split + t * n * 2) as DevPtr;
                        self.fa8.gather(s, (x as usize + t * part) as DevPtr, row as i64, dst, part as i64,
                            rows as i64)?;
                        self.fa8.quant(s, dst, ptrs[t], self.at(slot), n as i64)?;
                    }
                }
            }
            Ok((ptrs, strides))
        }

        /// [descale_q, descale_k, descale_v, descale_s, scale_s, scale_o] for cuDNN.
        pub fn scale_ptrs(&self) -> [DevPtr; 6] {
            let [q, k, v] = super::SLOT_DESCALE;
            let [a, b, c] = super::SLOT_STATIC;
            let (dk, dv) = match self.mode {
                Mode::Shared => (q, q),
                Mode::PerTensor => (k, v),
            };
            [self.at(q), self.at(dk), self.at(dv), self.at(a), self.at(b), self.at(c)]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{layout, mode_of, Mode};

    #[test]
    fn switch_is_off_unless_exactly_one_or_two() {
        assert_eq!(mode_of(None), None);
        assert_eq!(mode_of(Some("1")), Some(Mode::Shared));
        assert_eq!(mode_of(Some("2")), Some(Mode::PerTensor));
        for v in ["0", "", "true", "01", " 1", "3"] {
            assert_eq!(mode_of(Some(v)), None, "{v:?}");
        }
    }

    #[test]
    fn layouts_address_the_same_elements_as_the_bf16_segment() {
        // Element (s, h, t, j) of the bf16 segment [s, h, q|k|v, d] must be read by cuDNN from the e4m3 buffer
        // at offs[t] + strides . (0, h, s, j); mode 1 keeps the interleaved order, mode 2 makes each of q, k, v
        // a contiguous [s, h, d] block (the gather copies row (s, h), part t, to t*n + (s*heads + h)*d).
        let (seq, heads, d) = (5, 7, 128);
        let n = seq * heads * d;
        for mode in [Mode::Shared, Mode::PerTensor] {
            let (offs, st, per_launch) = layout(mode, seq, heads, d);
            for s in 0..seq {
                for h in 0..heads {
                    for t in 0..3 {
                        for j in [0, 1, d - 1] {
                            let read = offs[t] as i64 + st[1] * h as i64 + st[2] * s as i64 + st[3] * j as i64;
                            let want = match mode {
                                Mode::Shared => ((s * heads + h) * 3 + t) * d + j,
                                Mode::PerTensor => t * n + (s * heads + h) * d + j,
                            };
                            assert_eq!(read, want as i64, "{mode:?} s{s} h{h} t{t} j{j}");
                        }
                    }
                }
            }
            assert_eq!(st[0], if mode == Mode::Shared { 3 * n } else { n } as i64);
            assert_eq!(per_launch, if mode == Mode::Shared { 3 * n } else { n });
            // the quantizer's key: n div16; every e4m3 start 16-byte aligned
            assert!(per_launch % 16 == 0 && offs.iter().all(|o| mode == Mode::Shared || o % 16 == 0));
        }
    }

    #[test]
    fn scale_image_holds_the_static_scales_in_16_byte_slots() {
        let b = super::scale_image();
        let f = |at: usize| f32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!((f(0), f(16), f(32)), (0.0, 0.0, 0.0));
        assert_eq!(f(48), 1.0 / 448.0);
        assert_eq!(f(64), 448.0);
        assert_eq!(f(80), 1.0);
        assert!(super::SLOT_STATIC.iter().chain(super::SLOT_DESCALE.iter()).all(|s| s % 16 == 0));
        assert_eq!(super::SLOT_STATIC[2] + 16, super::SCALE_BYTES);
        // descale_s x scale_s = 1: P is restored exactly up to the e4m3 rounding.
        assert_eq!(super::STATIC_SCALES[0] * super::STATIC_SCALES[1], 1.0);
    }
}
