//! P3.2-s D3-i: the DiT stream-dtype policy (bf16 activation stream + fp32
//! islands) and the bf16 dual-stream casts.
//!
//! Ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3.cpp:63-92` -- `RoundBf16` at `:63-79`
//! and `StreamDtype` at `:81-92` -- cross-checked against the Python host twin
//! `scripts/mxh3/h3_ref_dit.py:64 (bf16)-70 (bf16)` (`bf16()`, the function twin of
//! `RoundBf16`) and `:542-544` (`RefDiT.q`, the call-site twin of
//! `StreamDtype::operator()`). The brief cited the twin at `:309-311`; those
//! lines are the checkpoint weight-manifest loop, so that citation was stale and
//! the real call-site twin is `:542-544` (verified by reading the file).
//!
//! ```cpp
//! // Round through bfloat16 (round-to-nearest-even, matching torch's .to(bf16)).
//! // The production H3 stream is bf16 with fp32 islands; rounding IN PLACE rather
//! // than switching storage keeps this forward comparing the same CAST POINTS as
//! // upstream instead of a different accumulation strategy.
//! float RoundBf16(float value) {
//!   uint32_t bits;
//!   std::memcpy(&bits, &value, sizeof(bits));
//!   if ((bits & 0x7F800000u) == 0x7F800000u) {  // inf/nan pass through
//!     bits &= 0xFFFF0000u;
//!   } else {
//!     const uint32_t lsb = (bits >> 16) & 1u;
//!     bits = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
//!   }
//!   float out;
//!   std::memcpy(&out, &bits, sizeof(out));
//!   return out;
//! }
//!
//! // The block-stream dtype policy for one forward.
//! struct StreamDtype {
//!   bool bf16 = false;
//!   float operator()(float value) const { return bf16 ? RoundBf16(value) : value; }
//!   void Apply(float* data, int64_t count) const {
//!     if (!bf16) return;
//!     for (int64_t i = 0; i < count; ++i) data[i] = RoundBf16(data[i]);
//!   }
//!   void Apply(std::vector<float>& buffer) const {
//!     Apply(buffer.data(), static_cast<int64_t>(buffer.size()));
//!   }
//! };
//! ```
//!
//! # Where the stream is bf16 and where it is fp32 (contract C4)
//!
//! C4 keeps the fp32 islands in fp32 and everything else in
//! the bf16 stream. The C++ states the policy at `:545-549` ("the block stream is
//! bf16 while the patch projections, the time embedder, and both output heads
//! stay fp32 islands") and again at `:83` / `:86`: the whole switch is ONE bool
//! (`bf16`), and `Apply` is a no-op when it is false. [`is_fp32_island`] is the
//! name-level view of the same boundary, backed by the frozen 13-name set
//! [`crate::dit::tensors::DIT_FP32_NAMES`].
//!
//! The cast points this policy drives, in C++ order (`:650-658`):
//!
//! ```text
//!   dt.Apply(text_embed);        // :652  condition projection output
//!   dt.Apply(video_embed);       // :653  VIDEO stream cast point
//!   dt.Apply(audio_embed);       // :654  AUDIO stream cast point
//!   scatter(text_pos,  num_text,  text_embed);   // :655
//!   scatter(img_pos,   num_img,   video_embed);  // :656  stream[pos] += embed
//!   scatter(audio_pos, num_audio, audio_embed);  // :657
//!   dt.Apply(stream);            // :658  the packed stream cast
//! ```
//!
//! The video and the audio patch-island outputs are rounded at TWO SEPARATE
//! `Apply` calls (`:653` and `:654`), one per stream, and each modality's output
//! enters the bf16 stream only at its own cast point
//! (`minimax_h3_transformer.py:1166-1167 (MiniMaxH3DiTModel._embed)`).
//! Citations: every `minimax_h3_transformer.py:<line>` in PROSE here is VERIFIED against the
//! vendored revision and carries its symbol; a number inside a quoted C++ block is upstream's
//! own, verbatim. `scripts/mxh3/check-transformer-citations.py` is the gate (the inherited C++
//! numbers stay as the historical record in `scripts/mxh3/upstream/INTEGRITY.md`).
//!
//! # The rounding mode and the two branch cases
//!
//! [`round_bf16`] is round-to-nearest-EVEN on the f32 bit pattern, matching
//! torch's `.to(torch.bfloat16)`: `lsb` is the bf16 LSB (bit 16), and the
//! `+ 0x7FFF + lsb` bias is the RNE tie rule. Inf/NaN are passed through with
//! their low mantissa truncated (`:70-71`), so the sign and the exponent are
//! preserved and an infinity stays an infinity. The Rust port is exact integer
//! bit manipulation on the f32 pattern, so -- unlike every earlier DiT slice --
//! BIT EQUALITY with the twin is expected for every finite value: there is no
//! accumulation, no fp64-vs-f32 RMSNorm divergence and no GEMM reduction order.
//! One documented divergence remains and it is the TWIN's, not this port's: the
//! twin's `bf16()` (`h3_ref_dit.py:64 (bf16)-70 (bf16)`) has no inf/NaN branch, so it turns an
//! infinity into a NaN by the bias arithmetic, while the C++ (and this port)
//! passes it through. That branch is therefore pinned by this module's unit tests
//! and NOT by a twin-emitted golden.
//!
//! # The dual-stream casts
//!
//! [`apply_dual_stream`] is the two-stream view of the same policy: the
//! [`DualStreamCast::Independent`] arm is the C++ order -- one `Apply` per stream
//! (`:653`, `:654`) -- and [`DualStreamCast::SharedSingle`] is the documented
//! DEFECT in which a single hoisted `RoundBf16` covers a buffer where the two
//! streams have already been combined, so the second stream is no longer rounded
//! independently. Honest limit: `round_bf16` is a pure elementwise function and
//! idempotent, so a shared cast over the plain CONCATENATION of two
//! already-separated buffers is bit-identical to two separate casts; the defect
//! is only numerically visible once the shared buffer mixes the two streams,
//! which is exactly what a hoist past the packed `scatter` (`:643-648`) does.

use crate::dit::tensors::DIT_FP32_NAMES;

/// The bf16 exponent mask and the all-ones (inf/NaN) test (`minimax_h3.cpp:70`).
const EXPONENT_MASK: u32 = 0x7F80_0000;
/// The bias and the bf16 truncation mask (`minimax_h3.cpp:74`).
const RNE_BIAS: u32 = 0x0000_7FFF;
const BF16_MASK: u32 = 0xFFFF_0000;

/// Round one `f32` through bfloat16 and back (`RoundBf16`,
/// `minimax_h3.cpp:67-79`): round-to-nearest-EVEN, inf/NaN pass through with the
/// low mantissa truncated, the sign bit preserved for every value.
///
/// Bit-exact with the C++ for every input: the C++ does `bits + 0x7FFF + lsb` in
/// `uint32_t` arithmetic (mod 2^32); the `wrapping_add` here is the same
/// operation, and the bias can only carry into the exponent, never wrap the
/// finite range (`|FLT_MAX|`'s pattern plus the bias stays below `u32::MAX`).
#[inline]
pub fn round_bf16(value: f32) -> f32 {
    let mut bits = value.to_bits();
    if bits & EXPONENT_MASK == EXPONENT_MASK {
        // inf/nan pass through
        bits &= BF16_MASK;
    } else {
        let lsb = (bits >> 16) & 1;
        bits = bits.wrapping_add(RNE_BIAS).wrapping_add(lsb) & BF16_MASK;
    }
    f32::from_bits(bits)
}

/// The block-stream dtype policy for one forward (`StreamDtype`,
/// `minimax_h3.cpp:81-92`).
///
/// One bool selects the whole policy: `bf16 == false` is the fp32 parity gate in
/// which every operation is the identity; `bf16 == true` is the production stream
/// in which every activation at a cast point is [`round_bf16`]-ed IN PLACE,
/// exactly as `Apply` rounds its buffer in place.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StreamDtype {
    /// `bool bf16 = false;` (`minimax_h3.cpp:83`).
    pub bf16: bool,
}

impl StreamDtype {
    /// The fp32 parity gate: every cast is the identity.
    pub const FP32: StreamDtype = StreamDtype { bf16: false };
    /// The production stream: every cast is [`round_bf16`].
    pub const BF16: StreamDtype = StreamDtype { bf16: true };

    /// `StreamDtype{compute_dtype == DType::kBF16}` (`minimax_h3.cpp:549`).
    pub const fn new(bf16: bool) -> StreamDtype {
        StreamDtype { bf16 }
    }

    /// `float operator()(float value) const` (`minimax_h3.cpp:84`).
    #[inline]
    pub fn apply_scalar(&self, value: f32) -> f32 {
        if self.bf16 {
            round_bf16(value)
        } else {
            value
        }
    }

    /// `void Apply(float* data, int64_t count) const` (`minimax_h3.cpp:85-88`) /
    /// `void Apply(std::vector<float>& buffer)` (`:89-91`): round the buffer IN
    /// PLACE, a no-op in the fp32 gate (`if (!bf16) return;`).
    pub fn apply(&self, data: &mut [f32]) {
        if !self.bf16 {
            return;
        }
        for value in data.iter_mut() {
            *value = round_bf16(*value);
        }
    }
}

/// How the policy is applied to the TWO patch-island streams.
///
/// The C++ has no field for this: the two casts are two separate `dt.Apply`
/// calls (`minimax_h3.cpp:653-654`). The variants exist so the oracle's
/// `--mutation` modes can push the wrong cast structure through the very same
/// code path and show it is load-bearing. Nothing in the crate instantiates
/// [`DualStreamCast::SharedSingle`] outside tests and the candidate emitter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DualStreamCast {
    /// The C++ order: the video stream and the audio stream are rounded
    /// INDEPENDENTLY, one `Apply` per stream (`:653`, `:654`).
    Independent,
    /// The documented DEFECT: a single hoisted `RoundBf16` pass consumes a buffer
    /// in which the two streams have already been combined (the packed `scatter`
    /// semantics, `:643-648`), so the second stream is no longer rounded
    /// independently. Only the overlapping prefix can meet in the shared buffer;
    /// the remainder still gets its own cast.
    SharedSingle,
}

/// Apply the stream policy to the two patch-island streams
/// (`minimax_h3.cpp:650-658`).
///
/// [`DualStreamCast::Independent`] calls [`StreamDtype::apply`] once per stream,
/// exactly the two separate C++ cast points. [`DualStreamCast::SharedSingle`] is
/// the documented defect: ONE `RoundBf16` pass consumes the RAW combined overlap
/// `first[..rows] + second[..rows]` (the packed `scatter` semantics, `:643-648`),
/// that shared result is written back over `second`'s prefix, and only `second`'s
/// remainder gets its own cast. `first` still gets its own cast in both arms, but
/// the shared pass mixed the two streams before rounding, so `second` is no longer
/// rounded independently.
///
/// Honest limit: with a disjoint/plain-concatenated layout the two arms are
/// bit-identical, because [`round_bf16`] is elementwise and idempotent; the arms
/// only differ once the shared buffer mixes the two streams.
pub fn apply_dual_stream(
    dt: &StreamDtype,
    first: &mut [f32],
    second: &mut [f32],
    cast: DualStreamCast,
) {
    match cast {
        DualStreamCast::Independent => {
            dt.apply(first);
            dt.apply(second);
        }
        DualStreamCast::SharedSingle => {
            let rows = first.len().min(second.len());
            let mut shared = Vec::new();
            if dt.bf16 && rows > 0 {
                // The RAW sum, then ONE round: this is the shared pass.
                shared = (0..rows).map(|i| first[i] + second[i]).collect();
                dt.apply(&mut shared);
            }
            dt.apply(first);
            if !shared.is_empty() {
                second[..rows].copy_from_slice(&shared);
            }
            dt.apply(&mut second[rows..]);
        }
    }
}

/// Whether `name` is one of the fp32 islands of the C4 dtype boundary,
/// i.e. a tensor the bf16 stream policy must NOT round.
///
/// The C++ fixes the same set at load time (`test_minimax_h3.cpp:6045-6053`) and
/// the enumeration carries it as `DitTensorSpec::fp32`
/// ([`crate::dit::tensors::enumerate_dit_tensors`]).
pub fn is_fp32_island(name: &str) -> bool {
    DIT_FP32_NAMES.contains(&name)
}

/// The stream dtype to STORE `name` in under the C4 policy: fp32 islands are
/// `false`, everything else is `true` (the bf16 stream).
pub fn stored_in_bf16_stream(name: &str) -> bool {
    !is_fp32_island(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact edge table of `cases.py DTYPE_EDGE_BITS`,
    /// `(input bits, expected output bits)`.
    const EDGE: [(u32, u32); 13] = [
        (0x3F80_0000, 0x3F80_0000), // 1.0: exact bf16, unchanged
        (0x3F80_8000, 0x3F80_0000), // RNE tie, bf16 lsb even -> round down
        (0x3F81_8000, 0x3F82_0000), // RNE tie, bf16 lsb odd  -> round up
        (0x3F80_FFFF, 0x3F81_0000), // carry into the next bf16
        (0x3F7F_FFFF, 0x3F80_0000), // carry ACROSS the exponent boundary
        (0xBF80_0000, 0xBF80_0000), // -1.0: sign preserved, exact
        (0xBF80_8000, 0xBF80_0000), // negative tie -> round toward even
        (0x0000_0001, 0x0000_0000), // smallest positive denormal -> +0
        (0x8000_0001, 0x8000_0000), // smallest negative denormal -> -0
        (0x0080_0000, 0x0080_0000), // smallest normal, exact in bf16
        (0x3E80_0000, 0x3E80_0000), // 0.25: exact
        (0x3E80_8000, 0x3E80_0000), // tie again, round down
        (0x4049_0FDB, 0x4049_0000), // pi: truncate the low 16 mantissa bits
    ];

    fn from_bits(bits: u32) -> f32 {
        f32::from_bits(bits)
    }

    #[test]
    fn round_bf16_is_round_to_nearest_even_on_the_edge_table() {
        for (input, expected) in EDGE {
            let got = round_bf16(from_bits(input));
            assert_eq!(
                got.to_bits(),
                expected,
                "round_bf16(0x{input:08X}) = 0x{:08X}, want 0x{expected:08X}",
                got.to_bits()
            );
        }
    }

    #[test]
    fn round_bf16_is_idempotent_and_lands_on_bf16() {
        for (input, _) in EDGE {
            let once = round_bf16(from_bits(input));
            assert_eq!(round_bf16(once).to_bits(), once.to_bits());
            assert_eq!(once.to_bits() & 0x0000_FFFF, 0);
        }
    }

    #[test]
    fn round_bf16_passes_infinities_and_nan_through() {
        // `minimax_h3.cpp:70-71`: inf/nan keep the sign and the exponent, with the
        // low mantissa truncated. The twin's `bf16()` has no such branch (it turns
        // +inf into a NaN); the C++ is authoritative, so this is pinned here.
        assert_eq!(round_bf16(f32::INFINITY), f32::INFINITY);
        assert_eq!(round_bf16(f32::NEG_INFINITY), f32::NEG_INFINITY);
        let quiet_nan = f32::from_bits(0x7FC0_1234);
        let rounded = round_bf16(quiet_nan);
        assert!(rounded.is_nan());
        assert_eq!(rounded.to_bits(), 0x7FC0_0000);
        assert_eq!(
            round_bf16(f32::from_bits(0xFFC0_1234)).to_bits(),
            0xFFC0_0000
        );
    }

    #[test]
    fn round_bf16_preserves_the_sign_of_negative_values() {
        let value = from_bits(0xBF80_8000);
        assert!(round_bf16(value) < 0.0);
        assert_eq!(round_bf16(value).to_bits() & 0x8000_0000, 0x8000_0000);
    }

    #[test]
    fn the_fp32_gate_is_the_identity_and_the_bf16_stream_rounds() {
        let value = from_bits(0x3F80_FFFF);
        assert_eq!(
            StreamDtype::FP32.apply_scalar(value).to_bits(),
            value.to_bits()
        );
        assert_eq!(StreamDtype::BF16.apply_scalar(value).to_bits(), 0x3F81_0000);
        assert_eq!(StreamDtype::new(false), StreamDtype::FP32);
        assert_eq!(StreamDtype::new(true), StreamDtype::BF16);
    }

    #[test]
    fn apply_rounds_a_buffer_in_place_and_is_a_noop_in_the_fp32_gate() {
        let original: Vec<f32> = EDGE.iter().map(|(bits, _)| from_bits(*bits)).collect();
        let mut buffer = original.clone();
        StreamDtype::FP32.apply(&mut buffer);
        assert_eq!(buffer, original);

        StreamDtype::BF16.apply(&mut buffer);
        for (slot, (_, expected)) in buffer.iter().zip(EDGE.iter()) {
            assert_eq!(slot.to_bits(), *expected);
        }
        // The rounding happened at the bf16 precision.
        assert!(buffer
            .iter()
            .all(|value| value.to_bits() & 0x0000_FFFF == 0));
    }

    #[test]
    fn the_two_streams_are_rounded_independently_under_the_cxx_order() {
        // The case's two island buffers: 6x8 video and 3x8 audio (`cases.py
        // DTYPE_VIDEO_ROWS` / `DTYPE_AUDIO_ROWS` / `DTYPE_HIDDEN`).
        let video: Vec<f32> = (0..48)
            .map(|i| from_bits(0x3F80_0000 | (i * 7919) as u32))
            .collect();
        let audio: Vec<f32> = (0..24)
            .map(|i| from_bits(0xBF00_0000 | (i * 6151) as u32))
            .collect();
        let dt = StreamDtype::BF16;

        let mut want_video = video.clone();
        let mut want_audio = audio.clone();
        dt.apply(&mut want_video);
        dt.apply(&mut want_audio);

        let mut got_video = video.clone();
        let mut got_audio = audio.clone();
        apply_dual_stream(
            &dt,
            &mut got_video,
            &mut got_audio,
            DualStreamCast::Independent,
        );
        assert_eq!(got_video, want_video);
        assert_eq!(got_audio, want_audio);

        // The fp32 gate leaves both streams untouched.
        let mut gate_video = video.clone();
        let mut gate_audio = audio.clone();
        apply_dual_stream(
            &StreamDtype::FP32,
            &mut gate_video,
            &mut gate_audio,
            DualStreamCast::Independent,
        );
        assert_eq!(gate_video, video);
        assert_eq!(gate_audio, audio);
    }

    #[test]
    fn the_shared_single_round_defect_breaks_the_audio_stream() {
        // The documented defect: ONE hoisted RoundBf16 pass over a buffer that
        // already combines the two streams. The audio stream must move, and the
        // video stream's own cast is unchanged.
        let video: Vec<f32> = (0..48)
            .map(|i| from_bits(0x3F80_0000 | (i * 7919) as u32))
            .collect();
        let audio: Vec<f32> = (0..24)
            .map(|i| from_bits(0xBF00_0000 | (i * 6151) as u32))
            .collect();
        let dt = StreamDtype::BF16;

        let mut want_video = video.clone();
        let mut want_audio = audio.clone();
        dt.apply(&mut want_video);
        dt.apply(&mut want_audio);

        let mut got_video = video.clone();
        let mut got_audio = audio.clone();
        apply_dual_stream(
            &dt,
            &mut got_video,
            &mut got_audio,
            DualStreamCast::SharedSingle,
        );

        assert_eq!(got_video, want_video, "the first stream keeps its own cast");
        assert_ne!(
            got_audio, want_audio,
            "the shared pass must move the audio stream"
        );
        let moved = got_audio
            .iter()
            .zip(want_audio.iter())
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        assert_eq!(moved, audio.len(), "every overlapped audio element moves");
    }

    #[test]
    fn a_disjoint_concatenation_makes_the_shared_round_identical() {
        // Honest limit of the "shared concat" reading: elementwise + idempotent
        // means a shared cast over the plain concatenation IS the two separate
        // casts. The defect only bites once the shared buffer mixes the streams.
        let first: Vec<f32> = (0..24)
            .map(|i| from_bits(0x3F80_0000 | (i * 7919) as u32))
            .collect();
        let second: Vec<f32> = (0..24)
            .map(|i| from_bits(0xBF00_0000 | (i * 6151) as u32))
            .collect();
        let dt = StreamDtype::BF16;
        let separate: Vec<f32> = first
            .iter()
            .chain(second.iter())
            .map(|value| round_bf16(*value))
            .collect();
        let mut concat = first.clone();
        concat.extend_from_slice(&second);
        dt.apply(&mut concat);
        assert_eq!(separate, concat);
    }

    #[test]
    fn the_fp32_island_boundary_is_the_frozen_thirteen() {
        // The patch projections (two of the thirteen) are the two streams this
        // slice rounds at their own cast points; the output heads are islands too
        // (`minimax_h3.cpp:747-748`: "Cast UP before both output heads").
        assert!(is_fp32_island("video_patch_proj.weight"));
        assert!(is_fp32_island("audio_patch_proj.weight"));
        assert!(is_fp32_island("final_layer.video_out.weight"));
        assert!(is_fp32_island("final_layer.audio_out.weight"));
        assert!(is_fp32_island("rope.inv_freq"));
        assert_eq!(
            DIT_FP32_NAMES
                .iter()
                .filter(|name| is_fp32_island(name))
                .count(),
            13
        );
        assert!(!stored_in_bf16_stream("video_patch_proj.weight"));
        // Everything else is the bf16 stream, including the AdaLN parameters.
        assert!(stored_in_bf16_stream("blocks.0.adaln_proj.linear.weight"));
        assert!(stored_in_bf16_stream("blocks.0.norm1.weight"));
        assert!(stored_in_bf16_stream("condition_proj.weight"));
    }
}
