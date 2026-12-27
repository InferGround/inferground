// SPDX-License-Identifier: Apache-2.0
//
// Copied from llm-multimodal (the `crates/multimodal` crate of https://github.com/smg-project/smg)
// at commit 2787f7cde21e0a2511f481994d731c98109020af, the revision vLLM 5790aa81 pins,
// Apache-2.0: crates/multimodal/src/encoder_inputs.rs, `PixelNorm` with `table_f32` and
// `f32_to_bf16_bits`. Record: scripts/hy4f/COPIED-FROM.json (kind "derived", upstream smg).
//
// What changed: only these items are kept (the encoder-input types, the F16 conversion and
// `table_u16` are left out); `table_bf16` is this crate's, the upstream `table_u16` with
// `f32_to_bf16_bits` as its conversion.

//! The fused rescale-and-normalize map of the reference image processors, per channel and
//! byte value, and the round-to-nearest-even cast to BF16.

/// The per-channel map from a pixel byte to the normalized value a float
/// destination takes: `(value * scale - offset[c]) / divisor[c]` in `f32`,
/// the arithmetic of the reference image processors (the torchvision-backed
/// ones the serving engines run). They fuse rescale and normalize by scaling
/// the mean and std into byte units and then subtract once and divide once,
/// so a byte maps to the same `f32` here as there, and so to the same
/// narrower float when the engine casts it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelNorm {
    /// Multiplies the byte first: the rescale factor when the bytes are
    /// rescaled but not normalized, else 1.
    pub scale: f32,
    /// Subtracted next, per channel: the mean, in byte units when the bytes
    /// are rescaled as well (`f32(mean) * f32(1 / rescale_factor)`, the
    /// reference's own rounding); 0 without normalization.
    pub offset: [f32; 3],
    /// Divides last, per channel: the std in the same units and the same
    /// rounding as `offset`; 1 without normalization.
    pub divisor: [f32; 3],
    /// Consecutive elements of one channel within a row of the encoder
    /// input: for a patch layout `[C, temporal, patch_h, patch_w]` the
    /// temporal × patch_h × patch_w product. Channel `c` owns elements
    /// `[c * channel_block, (c + 1) * channel_block)` of every row.
    pub channel_block: usize,
}

impl PixelNorm {
    /// The `f32` each byte maps to, per channel.
    pub fn table_f32(&self) -> [[f32; 256]; 3] {
        std::array::from_fn(|channel| {
            std::array::from_fn(|value| {
                (value as f32 * self.scale - self.offset[channel]) / self.divisor[channel]
            })
        })
    }

    /// The BF16 bits each byte maps to, per channel: [`Self::table_f32`] rounded by
    /// [`f32_to_bf16_bits`], what `pixel_values.to(torch.bfloat16)` gives.
    pub fn table_bf16(&self) -> [[u16; 256]; 3] {
        let table = self.table_f32();
        std::array::from_fn(|channel| std::array::from_fn(|value| f32_to_bf16_bits(table[channel][value])))
    }
}

/// Round an `f32` to the nearest `bfloat16` (ties to even), as the bits.
#[inline]
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
        assert_eq!(f32_to_bf16_bits(-1.0), 0xbf80);
        // 1 + 2^-8 is halfway between two BF16 values: ties go to the even one.
        assert_eq!(f32_to_bf16_bits(1.0 + 1.0 / 256.0), 0x3f80);
        assert_eq!(f32_to_bf16_bits(1.0 + 3.0 / 256.0), 0x3f82);
    }

    #[test]
    fn the_half_mean_half_std_table_spans_minus_one_to_one() {
        let norm = PixelNorm { scale: 1.0, offset: [127.5; 3], divisor: [127.5; 3], channel_block: 256 };
        let t = norm.table_f32();
        assert_eq!((t[0][0], t[1][255], t[2][128]), (-1.0, 1.0, 0.5 / 127.5));
    }
}
