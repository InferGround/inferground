//! P3.3-q: the three video-VAE seam steps that live OUTSIDE `ViT3DDecoder`.
//!
//! `post_quant_conv` (`minimax_h3.h:826-838`) is the `AutoencoderKL` wrapper's
//! Conv3d(latent_ch -> latent_ch, 1x1x1) -- a per-position channel MIX plus bias
//! -- applied to the latent BEFORE the decoder. The two pixel-space maps
//! (`MiniMaxH3VideoDenormalizePixels` / `MiniMaxH3VideoNormalizePixels`,
//! `minimax_h3_pipeline.cpp:53-80`) convert between ImageNet-normalized pixel
//! space and `[-1, 1]`. All three sit OUTSIDE the decoder, which is why the
//! decoder's own gates (8.9e-8 / 1.19e-07) never covered them
//! (`minimax_h3.h:830-833,868-870`; `minimax_h3_pipeline.cpp:503-511`), and why
//! loading `post_quant_conv` without applying it is "the worst outcome: a decode
//! that runs, looks plausible, and is wrong".
//!
//! Twin correspondence: `scripts/mxh3/h3_ref_vae.py::post_quant_conv`,
//! `latent_denormalize`, `denormalize_pixels`, `normalize_pixels`. The latent
//! statistics are the REAL 24-channel `latents_mean` / `latents_std` from the
//! shipped config (`goldens/minimax_h3_vae_configs.inc`, byte-identical to
//! upstream master), carried here with a source-anchored re-read test so the Rust
//! side and the generator cannot drift.

/// ImageNet per-channel means (`minimax_h3.h:876`).
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// ImageNet per-channel standard deviations (`minimax_h3.h:877`).
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// The video VAE decoder's latent channels (`kH3VideoVaeConfigJson`
/// `latent_channels = 24`); the real stats have one value per channel.
pub const VIDEO_VAE_LATENT_CHANNELS: usize = 24;

/// `kH3VideoVaeConfigJson.latents_mean` (`goldens/minimax_h3_vae_configs.inc`,
/// the 24 entries after `"latents_mean"`), the values the shipped
/// `AutoencoderKLMiniMaxH3` config carries. `minimax_h3.h:705-707` requires these
/// to come from the config rather than a caller-hardcoded table.
#[rustfmt::skip]
pub const VIDEO_VAE_LATENTS_MEAN: [f32; VIDEO_VAE_LATENT_CHANNELS] = [
    0.85809034f32, -0.96065915f32, 1.066164f32, -0.50903255f32,
    -0.2727582f32, -1.3675414f32, -0.2553255f32, -0.26907554f32,
    -0.5376841f32, -0.04640973f32, 0.66573703f32, 0.19690128f32,
    -0.5460608f32, -0.4035342f32, -0.23683025f32, 0.25928453f32,
    -0.30133945f32, 0.21134199f32, -1.1206849f32, 0.35819334f32,
    -0.042251438f32, 0.260483f32, 0.22864093f32, 0.7056032f32,
];

/// `kH3VideoVaeConfigJson.latents_std` (same file, the 24 entries after
/// `"latents_std"`).
#[rustfmt::skip]
pub const VIDEO_VAE_LATENTS_STD: [f32; VIDEO_VAE_LATENT_CHANNELS] = [
    1.2223774f32, 1.2767264f32, 1.6831775f32, 1.7549455f32,
    1.5636216f32, 2.1941435f32, 0.9653138f32, 1.0569886f32,
    0.8419489f32, 0.7729953f32, 1.8955938f32, 0.94684184f32,
    0.79968095f32, 0.449889f32, 0.71974f32, 0.6936293f32,
    2.961095f32, 2.76942f32, 3.0496185f32, 2.1088054f32,
    3.2762263f32, 3.1627357f32, 2.2816813f32, 2.6127844f32,
];

/// The audio VAE's latent channels (`kH3AudioVaeConfigJson` `latent_channels = 32`
/// in `goldens/minimax_h3_vae_configs.inc`); the real stats have one value per
/// channel, and the reference encoder requires exactly that many
/// (`minimax_h3_audio_vae.cpp:692-696`).
pub const AUDIO_VAE_LATENT_CHANNELS: usize = 32;

/// `kH3AudioVaeConfigJson.latents_mean` (the 32 entries after `"latents_mean"` in
/// `goldens/minimax_h3_vae_configs.inc`). The audio reference encoder subtracts
/// these before the DiT sees the rows (`minimax_h3_audio_vae.cpp:716-724`).
#[rustfmt::skip]
pub const AUDIO_VAE_LATENTS_MEAN: [f32; AUDIO_VAE_LATENT_CHANNELS] = [
    -0.020211687f32, 0.38764665f32, -0.043982796f32, -0.28591514f32,
    0.08179686f32, -0.3578264f32, 0.04062381f32, -0.015525345f32,
    -0.22336248f32, 0.18210068f32, 0.2941779f32, -0.07901168f32,
    -0.056815073f32, -0.36990282f32, -0.31616315f32, 0.5905951f32,
    -0.05213957f32, 0.01367316f32, -0.03691648f32, 0.09732661f32,
    -0.33946624f32, -0.30685678f32, -0.24504599f32, -0.034698524f32,
    0.028680323f32, -0.2121778f32, -0.16782631f32, 0.3221288f32,
    -0.12230559f32, 0.43566048f32, -0.05025992f32, 0.39792582f32,
];

/// `kH3AudioVaeConfigJson.latents_std` (same file, the 32 entries after
/// `"latents_std"`); the divisor of the same normalisation.
#[rustfmt::skip]
pub const AUDIO_VAE_LATENTS_STD: [f32; AUDIO_VAE_LATENT_CHANNELS] = [
    1.6895524f32, 2.7626374f32, 1.7945344f32, 1.6801682f32,
    1.6390227f32, 2.7788298f32, 1.765909f32, 1.6199758f32,
    2.6336524f32, 1.8539357f32, 2.5056498f32, 1.8110192f32,
    1.9579657f32, 1.6685498f32, 1.492247f32, 3.2986703f32,
    1.9491805f32, 1.8720003f32, 1.833408f32, 1.648807f32,
    1.6176958f32, 1.913145f32, 1.5695245f32, 1.694366f32,
    1.8318421f32, 1.5540638f32, 1.9344931f32, 1.5991982f32,
    1.718046f32, 1.6307219f32, 1.8661226f32, 1.5613768f32,
];

/// `MiniMaxH3VideoVaePostQuantConv` (`minimax_h3.h:836-838`;
/// `minimax_h3_pipeline.cpp:508-511`).
///
/// A Conv3d(latent_ch -> latent_ch, kernel 1x1x1): per output channel `o` and
/// per position `p`, `out[o*P+p] = bias[o] + sum_i W[o*C+i] * latent[i*P+p]`.
/// fp64 accumulation, f32 store. The contraction is exactly the one upstream
/// hand-computes (`test_minimax_h3.cpp:6986-7006`). `latent` is `[C, P]`
/// contiguous with `C` outermost, the same layout as the decoder's input.
pub fn post_quant_conv(
    weight: &[f32],
    bias: &[f32],
    latent: &[f32],
    channels: usize,
    elems_per_channel: usize,
) -> Result<Vec<f32>, String> {
    if channels == 0 || elems_per_channel == 0 {
        return Err("post_quant_conv: channels/elems_per_channel must be positive".to_string());
    }
    if latent.len() != channels * elems_per_channel {
        return Err(format!(
            "post_quant_conv: latent has {} elements, want {} (channels x elems_per_channel)",
            latent.len(),
            channels * elems_per_channel
        ));
    }
    if weight.len() != channels * channels {
        return Err(format!(
            "post_quant_conv: weight has {} elements, want {} (a 1x1x1 [C, C] mix)",
            weight.len(),
            channels * channels
        ));
    }
    if bias.len() != channels {
        return Err(format!(
            "post_quant_conv: bias has {} elements, want {channels}",
            bias.len()
        ));
    }
    let mut out = vec![0.0f32; channels * elems_per_channel];
    for o in 0..channels {
        for p in 0..elems_per_channel {
            let mut acc = bias[o] as f64;
            for i in 0..channels {
                acc += weight[o * channels + i] as f64 * latent[i * elems_per_channel + p] as f64;
            }
            out[o * elems_per_channel + p] = acc as f32;
        }
    }
    Ok(out)
}

/// Per-channel latent de-normalization (`minimax_h3_pipeline.cpp:426-437`):
/// `v = v * std[c] + mean[c]`.
///
/// Empty `mean` AND `std` return the latent unchanged -- a synthetic/reduced
/// weight set without them still runs (the same guard the C++ uses at `:429`).
/// Otherwise both must carry exactly `channels` values.
pub fn latent_denormalize(
    latent: &[f32],
    channels: usize,
    elems_per_channel: usize,
    mean: &[f32],
    std: &[f32],
) -> Result<Vec<f32>, String> {
    if mean.is_empty() && std.is_empty() {
        return Ok(latent.to_vec());
    }
    if mean.len() != channels || std.len() != channels {
        return Err(format!(
            "latent_denormalize: latents_mean/std must have one value per channel \
             (channels={channels}, mean={}, std={})",
            mean.len(),
            std.len()
        ));
    }
    if latent.len() != channels * elems_per_channel {
        return Err(format!(
            "latent_denormalize: latent has {} elements, want {}",
            latent.len(),
            channels * elems_per_channel
        ));
    }
    let mut out = vec![0.0f32; latent.len()];
    for c in 0..channels {
        for i in 0..elems_per_channel {
            out[c * elems_per_channel + i] =
                (latent[c * elems_per_channel + i] as f64 * std[c] as f64 + mean[c] as f64) as f32;
        }
    }
    Ok(out)
}

/// The AUDIO latent's per-DIMENSION de-normalization
/// (`minimax_h3_pipeline.cpp:486-500`).
///
/// The audio latent is `[audio_channel, latent_dim, steps]` -- the STEREO channel is
/// outermost, NOT `latent_dim` -- and every latent dim `d` takes `mean[d]`/`std[d]` in
/// BOTH stereo channels. Upstream records what applying the video-shaped walk here
/// costs (`:469-484`): "dim d must take mean[d] / std[d] in BOTH stereo channels ...
/// the latent came out with roughly HALF the per-channel |mean| of real speech ...
/// and it did not round-trip (encode(decode(z)) cosine +0.016). That is the metallic
/// voice." Empty `mean` AND `std` return the latent unchanged (`:485`).
pub fn audio_latent_denormalize(
    latent: &[f32],
    audio_channel: usize,
    latent_dim: usize,
    steps: usize,
    mean: &[f32],
    std: &[f32],
) -> Result<Vec<f32>, String> {
    if audio_channel == 0 || latent_dim == 0 || steps == 0 {
        return Err(format!(
            "audio_latent_denormalize: geometry must be positive, got ({audio_channel}, \
             {latent_dim}, {steps})"
        ));
    }
    if latent.len() != audio_channel * latent_dim * steps {
        return Err(format!(
            "audio_latent_denormalize: latent has {} elements, want {} \
             ([audio_channel, latent_dim, steps] = [{audio_channel}, {latent_dim}, {steps}])",
            latent.len(),
            audio_channel * latent_dim * steps
        ));
    }
    if mean.is_empty() && std.is_empty() {
        return Ok(latent.to_vec());
    }
    if mean.len() != latent_dim || std.len() != latent_dim {
        return Err(format!(
            "audio_latent_denormalize: latents_mean/std must have one value per latent \
             dim (latent_dim={latent_dim}, mean={}, std={})",
            mean.len(),
            std.len()
        ));
    }
    let mut out = vec![0.0f32; latent.len()];
    for ac in 0..audio_channel {
        for d in 0..latent_dim {
            let base = (ac * latent_dim + d) * steps;
            for t in 0..steps {
                out[base + t] = (latent[base + t] as f64 * std[d] as f64 + mean[d] as f64) as f32;
            }
        }
    }
    Ok(out)
}

/// `MiniMaxH3VideoDenormalizePixels` (`minimax_h3_pipeline.cpp:53-68`).
///
/// The baseline clamps the PIXEL to `[0, 1]` first and only then maps to
/// `[-1, 1]` (`:62-65`, "clamping afterwards would let out-of-gamut values
/// survive rescaled"). `clamp_after_map` is the documented counterfactual: map
/// first, then clamp the mapped value to `[0, 1]`, which turns a below-gamut
/// value into `0` instead of `-1`.
pub fn denormalize_pixels(
    frames: &[f32],
    channels: usize,
    per_channel: usize,
    clamp_after_map: bool,
) -> Result<Vec<f32>, String> {
    if channels != 3 {
        return Err("denormalize_pixels: ImageNet de-normalization expects 3 channels".to_string());
    }
    if frames.len() != channels * per_channel {
        return Err(format!(
            "denormalize_pixels: frame buffer has {} elements, want {}",
            frames.len(),
            channels * per_channel
        ));
    }
    let mut out = vec![0.0f32; frames.len()];
    for c in 0..channels {
        for i in 0..per_channel {
            let idx = c * per_channel + i;
            let raw = frames[idx] as f64 * IMAGENET_STD[c] as f64 + IMAGENET_MEAN[c] as f64;
            let value = if clamp_after_map {
                (raw * 2.0 - 1.0).clamp(0.0, 1.0)
            } else {
                (raw.clamp(0.0, 1.0)) * 2.0 - 1.0
            };
            out[idx] = value as f32;
        }
    }
    Ok(out)
}

/// `MiniMaxH3VideoNormalizePixels` (`minimax_h3_pipeline.cpp:70-80`):
/// `v = ((v + 1) * 0.5 - mean) / std`.
///
/// `inverse_mismatch` is the documented counterfactual: drop the `(v + 1) * 0.5`
/// inverse of the `*2 - 1` map and use `(v - mean) / std` instead.
pub fn normalize_pixels(
    frames: &[f32],
    channels: usize,
    per_channel: usize,
    inverse_mismatch: bool,
) -> Result<Vec<f32>, String> {
    if channels != 3 {
        return Err("normalize_pixels: ImageNet normalization expects 3 channels".to_string());
    }
    if frames.len() != channels * per_channel {
        return Err(format!(
            "normalize_pixels: frame buffer has {} elements, want {}",
            frames.len(),
            channels * per_channel
        ));
    }
    let mut out = vec![0.0f32; frames.len()];
    for c in 0..channels {
        for i in 0..per_channel {
            let idx = c * per_channel + i;
            let value = frames[idx] as f64;
            let pixel = if inverse_mismatch {
                value
            } else {
                (value + 1.0) * 0.5
            };
            out[idx] = ((pixel - IMAGENET_MEAN[c] as f64) / IMAGENET_STD[c] as f64) as f32;
        }
    }
    Ok(out)
}

/// A deterministic `count`-point ramp from `start` to `stop`, f64 -> f32.
///
/// The seam case's pixel input. A ramp spanning `[-4, 4]` maps outside `[0, 1]`
/// on BOTH sides for every ImageNet channel, so the clamp in
/// `denormalize_pixels` is guaranteed to be exercised (unlike an H3Rand draw,
/// whose `[-1, 1)` values never leave `[0, 1]` after `v*std + mean`). The twin
/// (`h3_ref_vae.py::pixel_ramp`) computes the identical expression.
pub fn pixel_ramp(start: f64, stop: f64, count: usize) -> Vec<f32> {
    assert!(count >= 2, "pixel_ramp: count must be at least 2");
    (0..count)
        .map(|i| (start + (stop - start) * i as f64 / (count - 1) as f64) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// P4.5-c: the AUDIO walk is per LATENT DIM in BOTH stereo channels.
    ///
    /// Constructive, not descriptive: the video-shaped walk (`latent_denormalize`
    /// with `channels = latent_dim`) produces a DIFFERENT buffer on the same input,
    /// which is exactly the mistake upstream documents as the "metallic voice"
    /// (`minimax_h3_pipeline.cpp:469-484`). Also pins the empty-table identity and
    /// both length checks.
    #[test]
    fn audio_latent_denormalize_is_per_dim_in_both_stereo_channels() {
        let (channel, dim, steps) = (2usize, 2usize, 3usize);
        let latent: Vec<f32> = (0..channel * dim * steps).map(|v| v as f32).collect();
        let mean = [10.0f32, 20.0];
        let std_dev = [2.0f32, 3.0];
        let out = audio_latent_denormalize(&latent, channel, dim, steps, &mean, &std_dev)
            .expect("stereo walk");
        // Channel 0: dim 0 takes mean 10 / std 2, dim 1 takes 20 / 3; channel 1 the
        // SAME statistics (that is the property the video-shaped walk breaks).
        // ac=0: d=0 -> 0,1,2 with mean 10 / std 2; d=1 -> 3,4,5 with mean 20 / std 3.
        assert_eq!(out[0..3], [10.0, 12.0, 14.0]);
        assert_eq!(out[3..6], [29.0, 32.0, 35.0]);
        // ac=1: the SAME per-dim statistics on 6,7,8 and 9,10,11.
        assert_eq!(out[6..9], [22.0, 24.0, 26.0]);
        assert_eq!(out[9..12], [47.0, 50.0, 53.0]);
        // The video-shaped walk on the same buffer (channels = dim) is DIFFERENT.
        let video_shaped =
            latent_denormalize(&latent, dim, channel * steps, &mean, &std_dev).expect("video walk");
        assert_ne!(out, video_shaped);
        // Empty tables are the identity (the reference's own guard).
        assert_eq!(
            audio_latent_denormalize(&latent, channel, dim, steps, &[], &[]).expect("empty"),
            latent
        );
        // Length checks: one statistics pair per latent DIM, and a shape that really
        // is [audio_channel, latent_dim, steps].
        assert!(audio_latent_denormalize(&latent, channel, dim, steps, &[0.0], &std_dev).is_err());
        assert!(
            audio_latent_denormalize(&latent[..11], channel, dim, steps, &mean, &std_dev).is_err()
        );
    }

    /// The upstream hand-computed contraction (`test_minimax_h3.cpp:6986-7006`):
    /// `C = 3`, `P = 4`, `W = [1..9]`, `bias = [0.5, -0.5, 1.0]`,
    /// `latent = [1..12]`, tolerance `epsilon(1e-6)`, plus upstream's own
    /// counterexample `CHECK(got[0] != latent[0])`.
    #[test]
    fn post_quant_conv_matches_the_upstream_hand_computed_contraction() {
        let channels = 3usize;
        let elems = 4usize;
        let weight: Vec<f32> = (1..=9).map(|v| v as f32).collect();
        let bias = vec![0.5f32, -0.5, 1.0];
        let latent: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let got = post_quant_conv(&weight, &bias, &latent, channels, elems).unwrap();
        assert_eq!(got.len(), latent.len());
        for o in 0..channels {
            for p in 0..elems {
                let mut want = bias[o] as f64;
                for i in 0..channels {
                    want += weight[o * channels + i] as f64 * latent[i * elems + p] as f64;
                }
                let delta = (got[o * elems + p] as f64 - want).abs();
                assert!(
                    delta <= 1e-6,
                    "o={o} p={p} got={} want={want}",
                    got[o * elems + p]
                );
            }
        }
        // A channel MIX, not a passthrough.
        assert_ne!(got[0], latent[0]);
    }

    /// The "weights do not carry it" branch (`minimax_h3_pipeline.cpp:508`): when
    /// the bag has no `post_quant_conv`, the emitter never calls this function at
    /// all. This pins that the function is a real mix (so skipping it is visible)
    /// and that a shape that is not a 1x1x1 `[C, C]` mix is rejected rather than
    /// silently reinterpreted.
    #[test]
    fn post_quant_conv_rejects_a_non_channel_mix_shape_and_moves_the_latent() {
        let weight = vec![0.0f32; 24 * 23];
        assert!(post_quant_conv(&weight, &[0.0; 24], &[0.0; 24 * 6], 24, 6).is_err());
        let latent = vec![1.0f32; 3 * 4];
        let weight: Vec<f32> = (1..=9).map(|v| v as f32).collect();
        let bias = vec![0.5f32, -0.5, 1.0];
        let got = post_quant_conv(&weight, &bias, &latent, 3, 4).unwrap();
        assert!(got.iter().any(|v| (*v - latent[0]).abs() > 1e-6));
    }

    #[test]
    fn latent_denormalize_is_empty_tolerant_and_length_checked() {
        let latent = vec![1.0f32, 2.0, 3.0, 4.0];
        let unchanged = latent_denormalize(&latent, 2, 2, &[], &[]).unwrap();
        assert_eq!(unchanged, latent);
        // One value per channel is required as soon as either side is present.
        assert!(latent_denormalize(&latent, 2, 2, &[0.0], &[1.0, 1.0]).is_err());
        assert!(latent_denormalize(&latent, 2, 2, &[0.0, 0.0], &[1.0]).is_err());
        // The real 24-channel stats are non-trivial, so the step is load-bearing.
        let out = latent_denormalize(
            &[1.0f32; 24],
            24,
            1,
            &VIDEO_VAE_LATENTS_MEAN,
            &VIDEO_VAE_LATENTS_STD,
        )
        .unwrap();
        for c in 0..24 {
            let want = VIDEO_VAE_LATENTS_STD[c] + VIDEO_VAE_LATENTS_MEAN[c];
            assert!((out[c] - want).abs() < 1e-6);
        }
        assert!(out.iter().any(|v| (*v - 1.0f32).abs() > 1e-3));
    }

    #[test]
    fn denormalize_pixels_clamps_before_the_minus_one_one_map() {
        let channels = 3usize;
        let per_channel = 6usize;
        let ramp = pixel_ramp(-4.0, 4.0, per_channel);
        let frames: Vec<f32> = (0..channels).flat_map(|_| ramp.clone()).collect();
        let baseline = denormalize_pixels(&frames, channels, per_channel, false).unwrap();
        // The out-of-gamut ends land exactly on -1 and +1.
        assert_eq!(baseline[0], -1.0);
        assert_eq!(baseline[per_channel - 1], 1.0);
        // Every value is inside [-1, 1].
        assert!(baseline.iter().all(|v| (-1.0..=1.0).contains(v)));
        // The clamp is load-bearing: the map-first variant differs by exactly 1.
        let after = denormalize_pixels(&frames, channels, per_channel, true).unwrap();
        let worst = baseline
            .iter()
            .zip(after.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst > 1e-3,
            "the clamp order must be visible, worst={worst:e}"
        );
        assert!(denormalize_pixels(&frames, 2, per_channel, false).is_err());
    }

    #[test]
    fn normalize_pixels_is_the_inverse_of_the_denormalize_map() {
        let per_channel = 6usize;
        let l1 = pixel_ramp(-1.0, 1.0, per_channel);
        let frames: Vec<f32> = (0..3).flat_map(|_| l1.clone()).collect();
        let normalized = normalize_pixels(&frames, 3, per_channel, false).unwrap();
        // Denormalizing a clamped ImageNet value returns exactly this pixel map.
        let restored = denormalize_pixels(&normalized, 3, per_channel, false).unwrap();
        let worst = frames
            .iter()
            .zip(restored.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "round trip worst={worst:e}");
        // The mismatch counterfactual drops the inverse map and is far away.
        let mismatched = normalize_pixels(&frames, 3, per_channel, true).unwrap();
        let worst = normalized
            .iter()
            .zip(mismatched.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst > 1.0,
            "the inverse mismatch must be visible, worst={worst:e}"
        );
        assert!(normalize_pixels(&frames, 4, per_channel, false).is_err());
    }

    /// Re-read the 24-channel constants from the vendored config values as
    /// literals, so a transcription slip in the arrays above cannot pass. The
    /// generator (`gen_vae_seam_goldens.py`) parses the same JSON from
    /// `goldens/minimax_h3_vae_configs.inc`; this is the Rust-side anchor.
    #[test]
    fn latent_stats_match_the_config_golden_values() {
        #[rustfmt::skip]
        const MEAN: [f64; 24] = [
            0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
            -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
            -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
            -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
            -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
            -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
        ];
        #[rustfmt::skip]
        const STD: [f64; 24] = [
            1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
            1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
            0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
            0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
            2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
            3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
        ];
        assert_eq!(VIDEO_VAE_LATENTS_MEAN.len(), VIDEO_VAE_LATENT_CHANNELS);
        assert_eq!(VIDEO_VAE_LATENTS_STD.len(), VIDEO_VAE_LATENT_CHANNELS);
        for c in 0..24 {
            assert_eq!(VIDEO_VAE_LATENTS_MEAN[c], MEAN[c] as f32, "mean[{c}]");
            assert_eq!(VIDEO_VAE_LATENTS_STD[c], STD[c] as f32, "std[{c}]");
        }
    }

    #[test]
    fn pixel_ramp_matches_the_twin_expression() {
        let ramp = pixel_ramp(-4.0, 4.0, 18);
        assert_eq!(ramp.len(), 18);
        assert_eq!(ramp[0], -4.0);
        assert_eq!(ramp[17], 4.0);
        // The expression is evaluated in f64 then narrowed once, like the twin.
        let want = (-4.0f64 + 8.0 * 4.0 / 17.0) as f32;
        assert_eq!(ramp[4], want);
    }
}
