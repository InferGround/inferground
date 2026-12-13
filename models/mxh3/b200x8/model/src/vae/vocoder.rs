//! P3.3-l/m/n: the audio-side BigVGAN/DAC primitives -- the kaiser-sinc
//! anti-aliasing filter (`BesselI0` / `Sinc` / `KaiserWindow` /
//! `KaiserSincFilter1d`), the shared 1-D convolution layer (`Pad1d` /
//! `Conv1d` / `ConvTranspose1d` / `MaterializeWeightNorm`), and the decoder's
//! activation pair (`SnakeActivation` / `AliasFreeActivation1d`).
//!
//! A line-faithful port of the vendored upstream C++
//! `scripts/mxh3/upstream/cpp/vocoder1d.cpp`:
//!
//! * `BesselI0` `:28-37` -- the 64-term series with the early-exit rule
//!   `term < sum * 1e-18` (`:34`);
//! * `Sinc` `:39-43`;
//! * `KaiserWindow` `:45-56` -- `torch.kaiser_window(n, periodic=false, beta)`,
//!   i.e. the window spans `[0, length-1]` through the `n_minus_1` denominator
//!   (`:49-50`);
//! * `KaiserSincFilter1d` `:338-380` -- the two `VT_CHECK`s (`:341-342`), the
//!   `even`/`half_size` split (`:343-344`), `delta_f`/`a` (`:346-349`), the beta
//!   three-way branch (`:350-355`), the `cutoff == 0` zero return (`:364-367`),
//!   the fp64 accumulation and the divide-by-sum normalisation (`:368-378`);
//! * `Conv1d` `:198-222` -- the input arrives ALREADY padded, the weight is
//!   `[C_out, C_in/groups, K]` and the reduction is fp64 (`:205-207` notes that
//!   the op's own `padding` is 0 and its shape arithmetic collapses);
//! * `ConvTranspose1d` `:225-249` -- weight `[C_in, C_out/groups, K]`,
//!   `out_len = (T-1)*stride - 2*padding + K` (`:225`);
//! * `Pad1d` `:252-270` -- `replicate` clamps the source index, otherwise the
//!   out-of-range taps stay zero;
//! * `MaterializeWeightNorm` `:444-466` -- one `sqrt(sum v^2)` per dim-0 slice,
//!   `scale = g/norm`, and `norm == 0` yields 0 rather than NaN.
//! * `SnakeActivation` `:276-336` -- `x + (b + kSnakeEps)^-1 sin^2(a x)`, a null
//!   `beta` reusing alpha (plain Snake, LTX-2.5 `vocoder.py:198`), a non-null one
//!   selecting SnakeBeta (`vocoder.py:221`), both exponentiated under
//!   `logscale`; `kSnakeEps` is declared at `vocoder1d.h:58`;
//! * `AliasFreeActivation1d` `:384-438` -- `Build` shares one window between the
//!   two directions (`:386-387`), `Apply` upsamples (`:396-423`, with the
//!   `* ratio` gain at `:413` and the `pad_left`/`pad_right` trim at `:414-423`),
//!   applies SnakeBeta (`:426`) and low-passes (`:428-437`); BOTH pads are
//!   REPLICATE (`:401`, `:433-434`).
//!
//! cross-checked against the Python twin `scripts/mxh3/h3_ref_audio.py`:
//! `bessel_i0` `:32-47`, `sinc` `:49-53`, `kaiser_window` `:56-64`,
//! `kaiser_sinc_filter1d` `:67-94` (and its flagged port note `:18-25`),
//! `materialize_weight_norm` `:271-283`, `conv1d` `:286-311`, `pad_zero`
//! `:314-320`, `pad1d` `:561-573`, `conv_transpose1d` `:576-605`.
//!
//! # The two facts this slice exists to pin
//!
//! 1. **The `a > 50` branch is the live one.** The shipped anti-aliased
//!    activation builds the filter at `(0.5/ratio, 0.6/ratio, kernel)` with
//!    `ratio = 2`, `kernel = 12` (`vocoder1d.cpp:386-387`, `h3_ref_audio.py:551 (audio_vae_latent_stats)-552`,
//!    `cases.py:4447-4449 (_property_video_vae_block_rope_is_rotation)`) so `half_size = 6`, `half_width = 0.3`,
//!    `delta_f = 1.2` and `a = 2.285 * 5 * pi * 1.2 + 7.95 ~ 51.02 > 50`.
//!    The `21 <= a <= 50` branch is therefore NOT taken by the frozen golden.
//! 2. **The filter sums to one.** The baseline divides by the fp64 sum
//!    (`:374-378`); the case pins that separately as a property
//!    (`_property_audio_up_filter_normalized`, `cases.py:4457-4464 (_property_video_vae_block_rope_is_rotation)`), which this
//!    module re-implements against the Rust port.
//!
//! # The `0.4` / `0.6` divergence (erratum E4) and what the golden can judge
//!
//! The canonical DAC `kaiser_sinc_filter1d` uses the exponent `0.6` in the
//! `21 <= a <= 50` branch; the vendored C++ (`:354`) and the twin (`:82`) both use
//! `0.4`. At the H3 shipped parameters `a > 50`, so the golden can never
//! discriminate that branch -- this port reproduces the C++ baseline (`0.4`) and
//! records the divergence here. Only the `a > 50` branch is judgeable, and the
//! counterfactual that routes `a ~ 51.02` into the `21 <= a <= 50` body with the
//! canonical `0.6` exponent is the documented must-fail mutation
//! [`KaiserOptions::wrong_branch_0_6`].
//!
//! # Why the Rust bytes need their own evidence (erratum E12)
//!
//! `run_cases.py:157-158 (_run)` calls `properties=[...]` with NO arguments, so
//! `_property_audio_up_filter_normalized` only ever exercises the HOST TWIN and
//! can never judge these Rust bytes. The candidate-side evidence is therefore the
//! golden field (`f32_filter`, atol `1e-6`), the byte-provenance checker, the
//! unit tests below, and the emitter mutations.
//!
//! # The slice-m invariants these primitives exist to pin
//!
//! 1. **`weight_norm`'s reduction axis is dim 0.** For `nn.Conv1d` that is the
//!    OUTPUT channel; for `nn.ConvTranspose1d` it is the INPUT channel, which is
//!    the trap `MaterializeWeightNorm`'s `dim0` naming exists for
//!    (`vocoder1d.cpp:240-242`). The defining property `||w_i|| == g_i`
//!    (`cases.py:4496 (_producer_video_vae_decoder)-4496 (_producer_video_vae_decoder)`) is the only thing that pins it, and
//!    [`WeightNormOptions::global_norm`] is the documented must-fail
//!    counterfactual.
//! 2. **`pad1d`'s two branches are not the same function.** `replicate` clamps
//!    the source index while the zero path leaves the tap at 0; the anti-aliased
//!    activation uses `replicate = true` on BOTH its up- and down-sampling pads
//!    (`vocoder1d.cpp:401,433-434`), which is slice n's invariant. A port that
//!    collapsed the two branches would still produce a plausible waveform.
//! 3. **`norm == 0` is 0, not NaN.** The baseline's `norm > 0.0 ? g/norm : 0.0`
//!    guard (`:459`) keeps a dead slice dead; dividing directly would poison the
//!    whole kernel with NaN.
//!
//! Slice m has no case of its own (`l2.audio_vae.encoder_stages` is the DAC
//! encoder graph, slice o), so these unit tests plus o's candidate-side negative
//! -- the `vocoder-weightnorm-global-norm` mutation threaded through the whole
//! encoder -- are the whole of the evidence. That is why m and o ship together.

/// The Bessel series truncation threshold (`vocoder1d.cpp:34`, twin `:44`).
///
/// The baseline exits the 64-term loop as soon as `term < sum * 1e-18`; at the
/// shipped `beta ~ 4.6638` that happens at `k = 18`, far inside the budget.
pub const BESSEL_TRUNCATION: f64 = 1e-18;

/// The loosened threshold of the documented NO-OP counterfactual
/// ([`KaiserOptions::bessel_truncation_loose`]).
pub const BESSEL_TRUNCATION_LOOSE: f64 = 1e-6;

/// Zeroth-order modified Bessel function of the first kind, series form
/// (`BesselI0`, `vocoder1d.cpp:28-37`; twin `h3_ref_audio.py:34-48 (bessel_i0)`).
///
/// Matches the series `torch.kaiser_window` uses, so the two sides agree bit for
/// bit rather than merely to library precision. The loop runs `k = 1..64` and
/// breaks once the term drops below `sum * 1e-18`.
pub fn bessel_i0(x: f64) -> f64 {
    bessel_i0_with_truncation(x, BESSEL_TRUNCATION)
}

/// `BesselI0` with the early-exit threshold spelled out, so the slice can carry
/// the truncation counterfactual through the same code path.
fn bessel_i0_with_truncation(x: f64, truncation: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half_x_sq = (x / 2.0) * (x / 2.0);
    for k in 1..64i32 {
        term *= half_x_sq / (f64::from(k) * f64::from(k));
        sum += term;
        if term < sum * truncation {
            break;
        }
    }
    sum
}

/// `Sinc(x) = sin(pi x) / (pi x)`, with `sinc(0) = 1`
/// (`vocoder1d.cpp:39-43`; twin `h3_ref_audio.py:51-55 (sinc)`).
pub fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let pix = std::f64::consts::PI * x;
    pix.sin() / pix
}

/// `torch.kaiser_window(n, periodic=false, beta)`: the window spans `[0, len-1]`
/// (`KaiserWindow`, `vocoder1d.cpp:45-56`; twin `h3_ref_audio.py:58-66 (kaiser_window)`).
///
/// The `periodic=false` convention is the whole point of `n_minus_1`: the
/// denominator is `length - 1`, not `length`, so the two endpoints are the
/// symmetric `I0(0)/I0(beta)` taps and the centre tap is exactly 1.
pub fn kaiser_window(length: i64, beta: f64) -> Vec<f64> {
    kaiser_window_with(length, beta, KaiserOptions::default())
}

fn kaiser_window_with(length: i64, beta: f64, options: KaiserOptions) -> Vec<f64> {
    assert!(
        length >= 1,
        "kaiser_window: length must be positive, got {length}"
    );
    let truncation = if options.bessel_truncation_loose {
        BESSEL_TRUNCATION_LOOSE
    } else {
        BESSEL_TRUNCATION
    };
    let denom = bessel_i0_with_truncation(beta, truncation);
    let n_minus_1 = length as f64 - 1.0;
    (0..length)
        .map(|i| {
            let ratio = (2.0 * i as f64 - n_minus_1) / n_minus_1;
            let argument = beta * (1.0 - ratio * ratio).max(0.0).sqrt();
            bessel_i0_with_truncation(argument, truncation) / denom
        })
        .collect()
}

/// Documented departures from the kaiser-sinc baseline (the emitter's
/// counterfactuals). Every field is `false` at the baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KaiserOptions {
    /// Route the live `a > 50` branch into the `21 <= a <= 50` body with the
    /// canonical DAC exponent `0.6` (`0.5842 (a-21)^0.6 + 0.07886 (a-21)`)
    /// instead of the baseline `0.1102 (a - 8.7)` (`vocoder1d.cpp:351-352`).
    ///
    /// This is the slice's primary must-fail mutation: the shipped `a ~ 51.02`
    /// makes it a pure value change of the one pinned key.
    pub wrong_branch_0_6: bool,
    /// Drop the `+ 0.5` half-sample offset on the EVEN time grid
    /// (`vocoder1d.cpp:360`; twin `h3_ref_audio.py:86 (kaiser_sinc_filter1d)`). The odd grid is
    /// untouched, because the baseline only adds the offset when `even`.
    pub even_grid_no_half: bool,
    /// Loosen the Bessel series truncation threshold from `1e-18` to `1e-6`
    /// (`vocoder1d.cpp:34`). At the shipped `beta` the series then parks on
    /// `k = 10` instead of `k = 18`; this moves `bessel_i0` but NOT the filter
    /// above the case gate, so it is a recorded NO-OP, not a negative.
    pub bessel_truncation_loose: bool,
}

/// The Kaiser shape parameter `a` and the window's `beta`
/// (`vocoder1d.cpp:346-355`; twin `h3_ref_audio.py:76-82 (kaiser_sinc_filter1d)`).
///
/// `a = 2.285 (half_size - 1) pi delta_f + 7.95` with `delta_f = 4 half_width`.
/// The three-way branch reproduces the C++ and the twin, including their shared
/// exponent `0.4` for `21 <= a <= 50` (see erratum E4 in the module docs).
pub fn kaiser_params(half_size: i64, half_width: f64, options: KaiserOptions) -> (f64, f64) {
    let delta_f = 4.0 * half_width;
    let a = 2.285 * (half_size as f64 - 1.0) * std::f64::consts::PI * delta_f + 7.95;
    let beta = if a > 50.0 {
        if options.wrong_branch_0_6 {
            0.5842 * (a - 21.0).powf(0.6) + 0.07886 * (a - 21.0)
        } else {
            0.1102 * (a - 8.7)
        }
    } else if a >= 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    };
    (a, beta)
}

/// The even/odd sample grid of the windowed sinc (`vocoder1d.cpp:358-362`; twin
/// `h3_ref_audio.py:85-87 (kaiser_sinc_filter1d)`).
fn filter_time_grid(kernel_size: i64, even: bool, options: KaiserOptions) -> Vec<f64> {
    let half_size = kernel_size / 2;
    (0..kernel_size)
        .map(|i| {
            let centered = (i - half_size) as f64;
            if even && !options.even_grid_no_half {
                centered + 0.5
            } else {
                centered
            }
        })
        .collect()
}

/// `kaiser_sinc_filter1d` (`vocoder1d.cpp:338-380`; twin
/// `h3_ref_audio.py:69-96 (kaiser_sinc_filter1d)`) at the baseline options.
pub fn kaiser_sinc_filter1d(
    cutoff: f64,
    half_width: f64,
    kernel_size: i64,
) -> Result<Vec<f32>, String> {
    kaiser_sinc_filter1d_with(cutoff, half_width, kernel_size, KaiserOptions::default())
}

/// `kaiser_sinc_filter1d` with the documented counterfactuals spelled out.
///
/// Bad geometry is an explicit error, matching the twin's two `ValueError`s
/// (`h3_ref_audio.py:69-72 (kaiser_sinc_filter1d)`) and the C++'s two `VT_CHECK`s (`:341-342`):
/// a non-positive `kernel_size`, or a `cutoff` outside `[0, 0.5]`.
///
/// The baseline accumulates the taps in `f64` and divides every tap by the
/// fp64 sum, so the filter sums to one, then narrows to `f32` -- which is what
/// the `f32_filter` golden holds.
pub fn kaiser_sinc_filter1d_with(
    cutoff: f64,
    half_width: f64,
    kernel_size: i64,
    options: KaiserOptions,
) -> Result<Vec<f32>, String> {
    if kernel_size <= 0 {
        return Err(format!(
            "kaiser_sinc_filter1d: kernel_size must be positive, got {kernel_size}"
        ));
    }
    if !(0.0..=0.5).contains(&cutoff) {
        return Err(format!(
            "kaiser_sinc_filter1d: cutoff must be in [0, 0.5], got {cutoff}"
        ));
    }
    let even = kernel_size % 2 == 0;
    let half_size = kernel_size / 2;

    let (_, beta) = kaiser_params(half_size, half_width, options);
    let window = kaiser_window_with(kernel_size, beta, options);
    let time = filter_time_grid(kernel_size, even, options);

    if cutoff == 0.0 {
        return Ok(vec![0.0f32; kernel_size as usize]);
    }

    let mut filter = vec![0.0f64; kernel_size as usize];
    let mut sum = 0.0f64;
    for ((slot, weight), t) in filter.iter_mut().zip(window.iter()).zip(time.iter()) {
        *slot = 2.0 * cutoff * weight * sinc(2.0 * cutoff * t);
        sum += *slot;
    }
    Ok(filter.iter().map(|value| (value / sum) as f32).collect())
}

// ---------------------------------------------------------------------------
// P3.3-m: Pad1d / Conv1d / ConvTranspose1d / MaterializeWeightNorm
// ---------------------------------------------------------------------------

/// Documented departures from the weight-norm baseline (the slice-m
/// counterfactual). Every field is `false` at the baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightNormOptions {
    /// Reduce `||v||` over EVERY element and hand that single scalar to every
    /// dim-0 slice, instead of one norm per slice (`vocoder1d.cpp:452-459`).
    ///
    /// This is the slice's primary must-fail mutation: the defining property of
    /// `weight_norm` -- each materialized dim-0 slice has norm exactly `g_i`
    /// (`cases.py:4496 (_producer_video_vae_decoder)-4496 (_producer_video_vae_decoder)`) -- stops holding, and the resulting convolution is
    /// a plausible-looking but wrong kernel with an unchanged shape.
    pub global_norm: bool,
}

/// `MaterializeWeightNorm` (`vocoder1d.cpp:444-466`; twin
/// `h3_ref_audio.py:273-285 (materialize_weight_norm)`): `torch.weight_norm` with `dim = 0`, i.e.
/// `w = g * v / ||v||` with one norm per dim-0 slice.
pub fn materialize_weight_norm(g: &[f32], v: &[f32], dim0: usize) -> Result<Vec<f32>, String> {
    materialize_weight_norm_with(g, v, dim0, WeightNormOptions::default())
}

/// [`materialize_weight_norm`] with the documented counterfactual spelled out.
///
/// The accumulation is `f64` and the store is `f32`, the same as the twin. The
/// `norm == 0` slice is pinned to `0.0` (not `NaN`), matching the twin's
/// `np.where(norms > 0, ...)` guard and the C++'s ternary.
pub fn materialize_weight_norm_with(
    g: &[f32],
    v: &[f32],
    dim0: usize,
    options: WeightNormOptions,
) -> Result<Vec<f32>, String> {
    if dim0 == 0 || !v.len().is_multiple_of(dim0) {
        return Err(format!(
            "materialize_weight_norm: direction of {} elements does not divide by dim0={dim0}",
            v.len()
        ));
    }
    if g.len() != dim0 {
        return Err(format!(
            "materialize_weight_norm: magnitude has {} values, expected one per slice ({dim0})",
            g.len()
        ));
    }
    let per_slice = v.len() / dim0;
    // The counterfactual's single scalar, `sqrt(sum over EVERY element)`.
    let global = if options.global_norm {
        let mut sum = 0.0f64;
        for &value in v {
            let value = value as f64;
            sum += value * value;
        }
        sum.sqrt()
    } else {
        0.0
    };
    let mut out = vec![0.0f32; v.len()];
    for slice in 0..dim0 {
        let block = &v[slice * per_slice..(slice + 1) * per_slice];
        let norm = if options.global_norm {
            global
        } else {
            let mut sum_squares = 0.0f64;
            for &value in block {
                let value = value as f64;
                sum_squares += value * value;
            }
            sum_squares.sqrt()
        };
        let scale = if norm > 0.0 {
            g[slice] as f64 / norm
        } else {
            0.0
        };
        for (offset, &value) in block.iter().enumerate() {
            out[slice * per_slice + offset] = (value as f64 * scale) as f32;
        }
    }
    Ok(out)
}

/// `Pad1d` (`vocoder1d.cpp:252-270`; twin `h3_ref_audio.py:561-573 (audio_encode_to_rows)`):
/// `F.pad` along time. `replicate` clamps the out-of-range source index;
/// otherwise the tap is left at zero (which is what `nn.Conv1d`'s `padding=`
/// does, and what the twin's `pad_zero` `:314-320` builds).
///
/// `x` is the flat `[channels, in_len]` row-major tensor; the output is
/// `[channels, in_len + left + right]`.
pub fn pad1d(
    x: &[f32],
    channels: usize,
    in_len: usize,
    left: usize,
    right: usize,
    replicate: bool,
) -> Result<Vec<f32>, String> {
    if x.len() != channels * in_len {
        return Err(format!(
            "pad1d: payload has {} elements, expected {channels} x {in_len}",
            x.len()
        ));
    }
    let out_len = in_len + left + right;
    let mut out = vec![0.0f32; channels * out_len];
    for c in 0..channels {
        for t in 0..out_len {
            let src = t as i64 - left as i64;
            if (src < 0 || src >= in_len as i64) && !replicate {
                continue; // already zero
            }
            let src = src.clamp(0, in_len as i64 - 1) as usize;
            out[c * out_len + t] = x[c * in_len + src];
        }
    }
    Ok(out)
}

/// `Conv1d` (`vocoder1d.cpp:198-222`; twin `h3_ref_audio.py:288-313 (conv1d)`).
///
/// The input is assumed ALREADY padded (`padding = 0` in the baseline's own
/// words), the weight is `[C_out, C_in/groups, K]`, and every output element is
/// accumulated in `f64` in the baseline's fixed `seed -> ic -> k` order before
/// the `f32` store. The plan asks for "fixed and reproducible", not bit
/// alignment with the twin's `np.tensordot` reduction (`PLAN-...:410`).
#[allow(clippy::too_many_arguments)]
pub fn conv1d(
    x: &[f32],
    in_channels: usize,
    in_len: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    kernel: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Result<(Vec<f32>, usize), String> {
    if x.len() != in_channels * in_len {
        return Err(format!(
            "conv1d: payload has {} elements, expected {in_channels} x {in_len}",
            x.len()
        ));
    }
    if groups == 0 || !in_channels.is_multiple_of(groups) {
        return Err(format!(
            "conv1d: {in_channels} input channels do not divide into {groups} groups"
        ));
    }
    if kernel == 0 || stride == 0 || dilation == 0 {
        return Err("conv1d: kernel, stride and dilation must be positive".to_string());
    }
    let in_per_group = in_channels / groups;
    let per_out = in_per_group * kernel;
    if per_out == 0 || !weight.len().is_multiple_of(per_out) {
        return Err(format!(
            "conv1d: weight of {} elements is not [C_out, {in_per_group}, {kernel}]",
            weight.len()
        ));
    }
    let out_channels = weight.len() / per_out;
    if !out_channels.is_multiple_of(groups) {
        return Err(format!(
            "conv1d: {out_channels} output channels do not divide into {groups} groups"
        ));
    }
    if let Some(bias) = bias {
        if bias.len() != out_channels {
            return Err(format!(
                "conv1d: bias has {} values, expected {out_channels}",
                bias.len()
            ));
        }
    }
    let out_len = (in_len as i64 - (dilation as i64) * (kernel as i64 - 1) - 1) / stride as i64 + 1;
    if out_len <= 0 {
        return Err("conv1d: the output length is empty".to_string());
    }
    let out_len = out_len as usize;
    let out_per_group = out_channels / groups;
    // Output channels are independent: each row's reduction over `ic` and `k` keeps the
    // serial order, so the bytes equal the one-core form. The host stages run on one rank
    // per process; MXH3_HOST_THREADS (default min(nproc, 32)) is the deliberate fan-out.
    let rows = crate::parallel::map_indexed(out_channels, |oc| {
        let group = oc / out_per_group;
        let mut row = vec![0.0f32; out_len];
        for (t, slot) in row.iter_mut().enumerate() {
            // seed: the bias (or 0), then the reduction over ic, then k.
            let mut acc = bias.map_or(0.0f64, |values| values[oc] as f64);
            for ic in 0..in_per_group {
                let in_row = (group * in_per_group + ic) * in_len;
                for k in 0..kernel {
                    let src = t * stride + k * dilation;
                    acc += x[in_row + src] as f64
                        * weight[(oc * in_per_group + ic) * kernel + k] as f64;
                }
            }
            *slot = acc as f32;
        }
        row
    });
    let mut out = Vec::with_capacity(out_channels * out_len);
    for row in rows {
        out.extend_from_slice(&row);
    }
    Ok((out, out_len))
}

/// `ConvTranspose1d` (`vocoder1d.cpp:225-249`; twin `h3_ref_audio.py:656-685 (conv_transpose1d)`).
///
/// The weight is `[C_in, C_out/groups, K]` -- dim 0 is the INPUT channel, the
/// opposite of [`conv1d`] -- and `out_len = (T-1)*stride - 2*padding + K`
/// (`vocoder1d.cpp:225`). `kernel` is passed explicitly because the flat weight
/// has no shape to read it from.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d(
    x: &[f32],
    in_channels: usize,
    in_len: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    kernel: usize,
    stride: usize,
    padding: usize,
    groups: usize,
) -> Result<(Vec<f32>, usize), String> {
    if x.len() != in_channels * in_len {
        return Err(format!(
            "conv_transpose1d: payload has {} elements, expected {in_channels} x {in_len}",
            x.len()
        ));
    }
    if groups == 0 || !in_channels.is_multiple_of(groups) {
        return Err(format!(
            "conv_transpose1d: {in_channels} input channels do not divide into {groups} groups"
        ));
    }
    if kernel == 0 || stride == 0 {
        return Err("conv_transpose1d: kernel and stride must be positive".to_string());
    }
    let per_in = in_channels * kernel;
    if !weight.len().is_multiple_of(per_in) {
        return Err(format!(
            "conv_transpose1d: weight of {} elements is not [{in_channels}, C_out/{groups}, {kernel}]",
            weight.len()
        ));
    }
    let out_per_group = weight.len() / per_in;
    let out_channels = out_per_group * groups;
    if let Some(bias) = bias {
        if bias.len() != out_channels {
            return Err(format!(
                "conv_transpose1d: bias has {} values, expected {out_channels}",
                bias.len()
            ));
        }
    }
    let out_len = (in_len as i64 - 1) * stride as i64 - 2 * padding as i64 + kernel as i64;
    if out_len <= 0 {
        return Err("conv_transpose1d: the output length is empty".to_string());
    }
    let out_len = out_len as usize;
    let in_per_group = in_channels / groups;
    let mut out = vec![0.0f64; out_channels * out_len];
    if let Some(bias) = bias {
        for oc in 0..out_channels {
            for t in 0..out_len {
                out[oc * out_len + t] = bias[oc] as f64;
            }
        }
    }
    for group in 0..groups {
        for ic in 0..in_per_group {
            let in_row = (group * in_per_group + ic) * in_len;
            let weight_row = (group * in_per_group + ic) * out_per_group * kernel;
            for k in 0..kernel {
                for t in 0..in_len {
                    let index = t as i64 * stride as i64 - padding as i64 + k as i64;
                    if index < 0 || index >= out_len as i64 {
                        continue;
                    }
                    let value = x[in_row + t] as f64;
                    for oc in 0..out_per_group {
                        out[(group * out_per_group + oc) * out_len + index as usize] +=
                            value * weight[weight_row + oc * kernel + k] as f64;
                    }
                }
            }
        }
    }
    Ok((out.iter().map(|value| *value as f32).collect(), out_len))
}

// ---------------------------------------------------------------------------
// P3.3-n: Snake / SnakeBeta and the anti-aliased activation
// ---------------------------------------------------------------------------

/// `kSnakeEps`, declared at `vocoder1d.h:58` (the comment above it spans
/// `:49-57`; an erratum note in the construction plan covers it). It guards the reciprocal in `vocoder1d.cpp:328`.
///
/// Upstream's own comment records that mutation proves NO reduced-dimension
/// golden can separate `1e-9` from `0.0`: `beta` is `O(1)` there and never small
/// enough for the term to matter. The constant is therefore held by the
/// source-anchored assertion in the tests below, not by a tensor comparison --
/// the same disposition as errata E16/E17.
pub const SNAKE_EPS: f64 = 1e-9;

/// The anti-aliased activation's ratio (`vocoder1d.cpp:77`, twin
/// `h3_ref_audio.py:551 (audio_vae_latent_stats)`).
pub const ACT_RATIO: usize = 2;

/// The anti-aliased activation's shared window length (`vocoder1d.cpp:78`, twin
/// `h3_ref_audio.py:530-551 (audio_vae_latent_stats)`).
pub const ACT_KERNEL: usize = 12;

/// Documented departures from the Snake/SnakeBeta baseline
/// (`vocoder1d.cpp:271-336`). Every field is at its baseline value in
/// [`SnakeOptions::default`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SnakeOptions {
    /// Leave `alpha` un-exponentiated under `logscale`
    /// (`vocoder1d.cpp:324-327`).
    pub alpha_logscale_off: bool,
    /// Leave `beta` un-exponentiated under `logscale`
    /// (`vocoder1d.cpp:324-327`).
    pub beta_logscale_off: bool,
    /// Drop the `+ kSnakeEps` from the reciprocal
    /// (`vocoder1d.cpp:328`). Recorded NO-OP on this geometry: upstream writes
    /// at `vocoder1d.h:49-57` that no reduced-dimension golden can see it.
    pub eps_off: bool,
}

/// `SnakeActivation` (`vocoder1d.cpp:276-336`; twin `h3_ref_audio.py:688-697 (snake_activation)`):
/// `x + (b + eps)^-1 sin^2(a x)`, with `a`/`b` optionally exponentiated.
///
/// A NULL `beta` selects plain Snake, which reuses ALPHA as the reciprocal
/// scale (LTX-2.5 `vocoder.py:198`); a non-null one selects SnakeBeta
/// (`vocoder.py:221`), which is what every MiniMax-H3 checkpoint carries.
/// `logscale` exponentiates both, which is how the parameters are stored.
///
/// `x` is the flat `[channels, length]` tensor and the result has its shape.
pub fn snake_activation(
    x: &[f32],
    channels: usize,
    length: usize,
    alpha: &[f32],
    beta: Option<&[f32]>,
    logscale: bool,
    options: SnakeOptions,
) -> Result<Vec<f32>, String> {
    if x.len() != channels * length {
        return Err(format!(
            "snake_activation: payload has {} elements, expected {channels} x {length}",
            x.len()
        ));
    }
    if alpha.len() != channels {
        return Err(format!(
            "snake_activation: alpha has {} values, expected one per channel ({channels})",
            alpha.len()
        ));
    }
    if let Some(beta) = beta {
        if beta.len() != channels {
            return Err(format!(
                "snake_activation: beta has {} values, expected one per channel ({channels})",
                beta.len()
            ));
        }
    }
    let eps = if options.eps_off { 0.0 } else { SNAKE_EPS };
    let mut out = vec![0.0f32; x.len()];
    for c in 0..channels {
        let mut a = alpha[c] as f64;
        // The null-beta branch reuses the RAW alpha, before either exp: the
        // baseline reads `b = beta ? beta[c] : a` first and exponentiates after
        // (`vocoder1d.cpp:322-327`).
        let mut b = match beta {
            Some(beta) => beta[c] as f64,
            None => a,
        };
        if logscale {
            if !options.alpha_logscale_off {
                a = a.exp();
            }
            if !options.beta_logscale_off {
                b = b.exp();
            }
        }
        let inv_beta = 1.0 / (b + eps);
        for t in 0..length {
            let v = x[c * length + t] as f64;
            let s = (a * v).sin();
            out[c * length + t] = (v + inv_beta * s * s) as f32;
        }
    }
    Ok(out)
}

/// `GetPadding` (`minimax_h3_audio_vae.cpp:68-70`; twin `h3_ref_audio.py:556-558 (audio_encode_to_rows)`):
/// `(kernel*dilation - dilation) / 2`, the resblock's "same" padding.
pub fn get_padding(kernel_size: usize, dilation: usize) -> usize {
    (kernel_size * dilation - dilation) / 2
}

/// Documented departures from the anti-aliased activation baseline
/// (`vocoder1d.cpp:390-438`). Every field is `false` at the baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AliasFreeOptions {
    /// Zero-pad the upsample input instead of REPLICATE-padding it
    /// (`vocoder1d.cpp:401`). Same shape, different numbers.
    pub upsample_zero_pad: bool,
    /// Zero-pad the low-pass input instead of REPLICATE-padding it
    /// (`vocoder1d.cpp:433-434`). Same shape, different numbers.
    pub lowpass_replicate_off: bool,
    /// Drop the `* ratio` gain the upsample carries
    /// (`vocoder1d.cpp:413`). Same shape, different numbers.
    pub upsample_gain_off: bool,
}

/// `AliasFreeActivation1d` (`vocoder1d.cpp:384-438`; twin
/// `h3_ref_audio.py:700-727 (alias_free_activation)`): upsample by `ratio` through the kaiser window,
/// trim, SnakeBeta, then low-pass through the SAME window, both with REPLICATE
/// padding.
///
/// `Build()` computes the window once from `(0.5/ratio, 0.6/ratio, kernel)`
/// (`vocoder1d.cpp:384-388`: "Up and down use the same cutoff/half_width/kernel,
/// so one window serves both"); `apply` is `&self` and may be reused.
pub struct AliasFreeActivation {
    /// Upsample/downsample factor.
    pub ratio: usize,
    /// Shared window length.
    pub kernel_size: usize,
    /// The shared kaiser-sinc window.
    pub filter: Vec<f32>,
}

impl AliasFreeActivation {
    /// `AliasFreeActivation1d::Build` (`vocoder1d.cpp:384-388`).
    pub fn build(ratio: usize, kernel_size: usize) -> Result<Self, String> {
        if ratio == 0 {
            return Err("alias_free_activation: ratio must be positive".to_string());
        }
        if kernel_size < ratio {
            return Err(format!(
                "alias_free_activation: kernel {kernel_size} must be at least the ratio {ratio}"
            ));
        }
        let filter =
            kaiser_sinc_filter1d(0.5 / ratio as f64, 0.6 / ratio as f64, kernel_size as i64)?;
        Ok(Self {
            ratio,
            kernel_size,
            filter,
        })
    }

    /// `AliasFreeActivation1d::Apply` (`vocoder1d.cpp:390-438`).
    ///
    /// The upsample is a depthwise `ConvTranspose1d(stride = ratio)` of the
    /// SHARED window scaled by `ratio`, trimmed by `pad_left`/`pad_right`, then
    /// fed through Snake/SnakeBeta, then a depthwise `Conv1d(stride = ratio)`
    /// low-pass of the same window. Both pads are REPLICATE at the baseline.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        x: &[f32],
        channels: usize,
        in_len: usize,
        alpha: &[f32],
        beta: Option<&[f32]>,
        logscale: bool,
        snake: SnakeOptions,
        options: AliasFreeOptions,
    ) -> Result<(Vec<f32>, usize), String> {
        if x.len() != channels * in_len {
            return Err(format!(
                "alias_free_activation: payload has {} elements, expected {channels} x {in_len}",
                x.len()
            ));
        }
        if channels == 0 {
            return Err("alias_free_activation: channels must be positive".to_string());
        }
        let ratio = self.ratio;
        let kernel = self.kernel_size;

        // --- UpSample1d (`vocoder1d.cpp:395-423`). ---
        let pad = kernel / ratio - 1;
        let pad_left = pad * ratio + (kernel - ratio) / 2;
        let pad_right = pad * ratio + (kernel - ratio).div_ceil(2);
        let padded = pad1d(x, channels, in_len, pad, pad, !options.upsample_zero_pad)?;
        let padded_len = in_len + 2 * pad;
        // `filter.expand(C, -1, -1)`: the same flat `[C, 1, K]` layout is both
        // the transposed-conv weight and the depthwise low-pass weight.
        let mut depthwise = vec![0.0f32; channels * kernel];
        for c in 0..channels {
            depthwise[c * kernel..(c + 1) * kernel].copy_from_slice(&self.filter);
        }
        let (mut up, up_len) = conv_transpose1d(
            &padded, channels, padded_len, &depthwise, None, kernel, ratio, 0, channels,
        )?;
        if !options.upsample_gain_off {
            for value in up.iter_mut() {
                *value *= ratio as f32;
            }
        }
        // x[..., pad_left : -pad_right].
        let trimmed_len = up_len
            .checked_sub(pad_left + pad_right)
            .ok_or_else(|| "alias_free_activation: upsample trim emptied the signal".to_string())?;
        if trimmed_len == 0 {
            return Err("alias_free_activation: upsample trim emptied the signal".to_string());
        }
        let mut trimmed = vec![0.0f32; channels * trimmed_len];
        for c in 0..channels {
            let base = c * up_len + pad_left;
            trimmed[c * trimmed_len..(c + 1) * trimmed_len]
                .copy_from_slice(&up[base..base + trimmed_len]);
        }

        // --- Snake / SnakeBeta (`vocoder1d.cpp:425-426`). ---
        let trimmed = snake_activation(
            &trimmed,
            channels,
            trimmed_len,
            alpha,
            beta,
            logscale,
            snake,
        )?;

        // --- DownSample1d / LowPassFilter1d (`vocoder1d.cpp:428-437`). ---
        let even = kernel.is_multiple_of(2);
        let lp_left = kernel / 2 - if even { 1 } else { 0 };
        let lp_right = kernel / 2;
        let lp_padded = pad1d(
            &trimmed,
            channels,
            trimmed_len,
            lp_left,
            lp_right,
            !options.lowpass_replicate_off,
        )?;
        conv1d(
            &lp_padded,
            channels,
            trimmed_len + lp_left + lp_right,
            &depthwise,
            None,
            kernel,
            ratio,
            1,
            channels,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The twelve frozen `kH3AudioVaeUpFilterGolden` values
    /// (`scripts/mxh3/goldens/minimax_h3_audio_vae_goldens.inc:18-21`), verbatim
    /// at the `%.9g` emit precision that round-trips `f32`.
    const UP_FILTER_GOLDEN: [f64; 12] = [
        0.00202896469,
        0.00938946567,
        -0.0255434588,
        -0.0576573834,
        0.128572583,
        0.443209797,
        0.443209797,
        0.128572583,
        -0.0576573834,
        -0.0255434588,
        0.00938946567,
        0.00202896469,
    ];

    /// The case's call parameters: `kaiser_sinc_filter1d(0.5/2, 0.6/2, 12)`
    /// (`cases.py:4447-4449 (_property_video_vae_block_rope_is_rotation)`, built by `AliasFreeActivation1d::Build`
    /// `vocoder1d.cpp:386-387` at `ratio = 2`).
    const CUTOFF: f64 = 0.5 / 2.0;
    const HALF_WIDTH: f64 = 0.6 / 2.0;
    const KERNEL: i64 = 12;

    /// The case's own gate: `f32_filter` is atol `1e-6`, rtol `0`
    /// (`scripts/mxh3/compare.py:45 (TOLERANCE)`).
    const GATE: f64 = 1e-6;

    fn max_abs(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (*x as f64 - *y as f64).abs())
            .fold(0.0f64, f64::max)
    }

    /// `max |candidate - golden|` with the golden kept at the emitted decimal
    /// precision, which is how the plan measured the twin's `3.000e-08` gap.
    fn max_abs_vs_golden(values: &[f32]) -> f64 {
        values
            .iter()
            .zip(UP_FILTER_GOLDEN.iter())
            .map(|(value, golden)| (*value as f64 - *golden).abs())
            .fold(0.0f64, f64::max)
    }

    /// The 64-term series WITHOUT the early exit, as the convergence reference.
    fn bessel_i0_all_terms(x: f64) -> f64 {
        let mut sum = 1.0f64;
        let mut term = 1.0f64;
        let half_x_sq = (x / 2.0) * (x / 2.0);
        for k in 1..64i32 {
            term *= half_x_sq / (f64::from(k) * f64::from(k));
            sum += term;
        }
        sum
    }

    #[test]
    fn shipped_up_filter_reproduces_the_frozen_golden() {
        let filter = kaiser_sinc_filter1d(CUTOFF, HALF_WIDTH, KERNEL).expect("shipped filter");
        assert_eq!(filter.len(), UP_FILTER_GOLDEN.len());
        let worst = max_abs_vs_golden(&filter);
        assert!(
            worst <= GATE,
            "Rust vs frozen golden worst={worst:e} on a {GATE:e} gate"
        );
        // Non-vacuous: the Rust taps are f32 and the golden was emitted at
        // `%.9g`, so a few f32 ulps of difference are expected and allowed.
        assert!(worst > 0.0, "the pin must actually compare two sides");
    }

    #[test]
    fn shipped_parameters_are_the_live_a_gt_50_branch() {
        let (a, beta) = kaiser_params(KERNEL / 2, HALF_WIDTH, KaiserOptions::default());
        assert!(
            (a - 51.02123528071606).abs() < 1e-9,
            "shipped a = {a}, want ~51.0212352807"
        );
        assert!(a > 50.0, "the a > 50 branch must be the live one, a = {a}");
        // The live branch is `0.1102 (a - 8.7)`, not the `21 <= a <= 50` family.
        let live = 0.1102 * (a - 8.7);
        assert!((beta - live).abs() < 1e-12, "beta = {beta}, live = {live}");
        let canonical = 0.5842 * (a - 21.0).powf(0.6) + 0.07886 * (a - 21.0);
        assert!(
            (beta - canonical).abs() > 1.0,
            "the two branches must be far apart at a = {a}"
        );
    }

    #[test]
    fn filter_is_normalized_to_one() {
        // Port of `_property_audio_up_filter_normalized` (`cases.py:4457-4464 (_property_video_vae_block_rope_is_rotation)`)
        // against the Rust bytes. The sum is taken in fp64 over the f32 taps.
        let filter = kaiser_sinc_filter1d(CUTOFF, HALF_WIDTH, KERNEL).expect("shipped filter");
        let total: f64 = filter.iter().map(|value| *value as f64).sum();
        assert!(
            (total - 1.0).abs() <= 1e-6,
            "filter sum={total:.9} (must be 1.0 +/- 1e-6)"
        );
    }

    #[test]
    fn cutoff_zero_returns_zeros_with_the_declared_length() {
        // `vocoder1d.cpp:364-367`; twin `h3_ref_audio.py:88-89 (kaiser_sinc_filter1d)`.
        let filter = kaiser_sinc_filter1d(0.0, HALF_WIDTH, KERNEL).expect("zero cutoff");
        assert_eq!(filter, vec![0.0f32; KERNEL as usize]);
    }

    #[test]
    fn bad_geometry_is_an_explicit_error() {
        // The twin's two `ValueError`s (`h3_ref_audio.py:69-72 (kaiser_sinc_filter1d)`).
        assert!(kaiser_sinc_filter1d(CUTOFF, HALF_WIDTH, 0).is_err());
        assert!(kaiser_sinc_filter1d(CUTOFF, HALF_WIDTH, -2).is_err());
        assert!(kaiser_sinc_filter1d(-0.1, HALF_WIDTH, KERNEL).is_err());
        assert!(kaiser_sinc_filter1d(0.5 + 1e-9, HALF_WIDTH, KERNEL).is_err());
        assert!(kaiser_sinc_filter1d(f64::NAN, HALF_WIDTH, KERNEL).is_err());
        // The inclusive ends are legal.
        assert!(kaiser_sinc_filter1d(0.0, HALF_WIDTH, KERNEL).is_ok());
        assert!(kaiser_sinc_filter1d(0.5, HALF_WIDTH, KERNEL).is_ok());
    }

    #[test]
    fn kaiser_window_uses_the_periodic_false_convention() {
        // `n_minus_1` denominator: both endpoints are `I0(0)/I0(beta)`, the
        // centre tap is exactly 1, and the window is symmetric.
        let beta = 4.663800127934911;
        let window = kaiser_window(12, beta);
        assert_eq!(window.len(), 12);
        let endpoint = 1.0 / bessel_i0(beta);
        assert!((window[0] - endpoint).abs() < 1e-15);
        assert!((window[11] - endpoint).abs() < 1e-15);
        for i in 0..6 {
            assert!(
                (window[i] - window[11 - i]).abs() < 1e-15,
                "window must be symmetric at {i}"
            );
        }
        // A `periodic=true` window would use `length` as the denominator and so
        // would NOT hit `I0(0)/I0(beta)` at the endpoint.
        let periodic_endpoint =
            bessel_i0(beta * (1.0f64 - (11.0f64 / 12.0).powi(2)).sqrt()) / bessel_i0(beta);
        assert!((window[0] - periodic_endpoint).abs() > 1e-3);
    }

    #[test]
    fn sinc_is_one_at_zero_and_symmetric() {
        assert_eq!(sinc(0.0), 1.0);
        assert!(sinc(1.0).abs() < 1e-15);
        assert!((sinc(0.25) - sinc(-0.25)).abs() < 1e-15);
    }

    #[test]
    fn even_grid_half_offset_is_constructive() {
        let baseline = kaiser_sinc_filter1d(CUTOFF, HALF_WIDTH, KERNEL).expect("baseline");
        let mutated = kaiser_sinc_filter1d_with(
            CUTOFF,
            HALF_WIDTH,
            KERNEL,
            KaiserOptions {
                even_grid_no_half: true,
                ..KaiserOptions::default()
            },
        )
        .expect("mutated");
        assert_eq!(mutated.len(), baseline.len(), "shape must not change");
        let worst = max_abs(&baseline, &mutated);
        assert!(
            worst > GATE,
            "dropping the +0.5 must clear the gate, worst={worst:e}"
        );
        // The twin measured 1.488e-01; this Rust port must land there too.
        assert!(
            (worst - 1.487651e-01).abs() < 1e-3,
            "worst={worst:e}, want ~1.488e-01"
        );

        // The option must be a NO-OP on an ODD kernel: the baseline only adds
        // the offset when `even`.
        let odd = kaiser_sinc_filter1d(CUTOFF, HALF_WIDTH, KERNEL + 1).expect("odd baseline");
        let odd_mutated = kaiser_sinc_filter1d_with(
            CUTOFF,
            HALF_WIDTH,
            KERNEL + 1,
            KaiserOptions {
                even_grid_no_half: true,
                ..KaiserOptions::default()
            },
        )
        .expect("odd mutated");
        assert_eq!(max_abs(&odd, &odd_mutated), 0.0);
    }

    #[test]
    fn beta_branch_is_constructive() {
        let baseline = kaiser_sinc_filter1d(CUTOFF, HALF_WIDTH, KERNEL).expect("baseline");
        let mutated = kaiser_sinc_filter1d_with(
            CUTOFF,
            HALF_WIDTH,
            KERNEL,
            KaiserOptions {
                wrong_branch_0_6: true,
                ..KaiserOptions::default()
            },
        )
        .expect("mutated");
        assert_eq!(mutated.len(), baseline.len(), "shape must not change");
        let worst = max_abs(&baseline, &mutated);
        assert!(
            worst > GATE,
            "the wrong branch must clear the gate, worst={worst:e}"
        );
        // The twin measured 1.248e-02.
        assert!(
            (worst - 1.247561e-02).abs() < 1e-3,
            "worst={worst:e}, want ~1.248e-02"
        );

        // The mutated beta is exactly the canonical 0.6 formula.
        let (a, beta) = kaiser_params(
            KERNEL / 2,
            HALF_WIDTH,
            KaiserOptions {
                wrong_branch_0_6: true,
                ..KaiserOptions::default()
            },
        );
        let canonical = 0.5842 * (a - 21.0).powf(0.6) + 0.07886 * (a - 21.0);
        assert!((beta - canonical).abs() < 1e-12);
    }

    #[test]
    fn bessel_series_converges_far_inside_the_64_term_budget() {
        let (_, beta) = kaiser_params(KERNEL / 2, HALF_WIDTH, KaiserOptions::default());
        // The baseline early exit lands on a fully converged value: running all
        // 64 terms changes not a single bit.
        assert_eq!(
            bessel_i0(beta).to_bits(),
            bessel_i0_all_terms(beta).to_bits()
        );
        for x in [beta, 0.5, 1.0, 2.0, 8.0] {
            assert_eq!(
                bessel_i0(x).to_bits(),
                bessel_i0_all_terms(x).to_bits(),
                "bessel_i0({x}) is not converged at the baseline threshold"
            );
        }
        // The loosened threshold parks earlier and DOES move `bessel_i0` ...
        let loose = bessel_i0_with_truncation(beta, BESSEL_TRUNCATION_LOOSE);
        assert_ne!(loose.to_bits(), bessel_i0(beta).to_bits());
        assert!((loose - bessel_i0(beta)).abs() < 1e-6);
        // ... but NOT the filter above the case gate: recorded NO-OP, not a
        // negative, and the gate is never loosened to make it one.
        let baseline = kaiser_sinc_filter1d(CUTOFF, HALF_WIDTH, KERNEL).expect("baseline");
        let mutated = kaiser_sinc_filter1d_with(
            CUTOFF,
            HALF_WIDTH,
            KERNEL,
            KaiserOptions {
                bessel_truncation_loose: true,
                ..KaiserOptions::default()
            },
        )
        .expect("mutated");
        assert_eq!(mutated.len(), baseline.len(), "shape must not change");
        let worst = max_abs(&baseline, &mutated);
        assert!(worst > 0.0, "the loosened threshold must still move a bit");
        assert!(
            worst < GATE,
            "recorded: the loosened threshold stays inside the gate, worst={worst:e}"
        );
    }

    // -----------------------------------------------------------------------
    // P3.3-m: the shared 1-D primitives.
    // -----------------------------------------------------------------------

    /// The case's `f32_block` gate (`compare.py:44 (TOLERANCE)`), the tightest numeric class
    /// slice m/o are judged at.
    const BLOCK_GATE: f64 = 1e-5;

    fn flat_max_abs(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len(), "the counterfactual must keep the shape");
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (*x as f64 - *y as f64).abs())
            .fold(0.0f64, f64::max)
    }

    /// (a) A zero direction slice folds to all zeros -- never NaN/Inf. This is
    /// the baseline's `norm > 0.0 ? g/norm : 0.0` guard (`vocoder1d.cpp:459`),
    /// which the twin's `np.where` mirrors (`h3_ref_audio.py:281-282 (materialize_weight_norm)`).
    #[test]
    fn zero_norm_slice_folds_to_zeros_without_nan() {
        let g = [2.0f32, -3.0];
        let v = [3.0f32, 4.0, 0.0, 0.0, 0.0, 0.0];
        let folded = materialize_weight_norm(&g, &v, 2).expect("fold");
        // Slice 0: ||[3,4,0]|| = 5 -> g * v / 5.
        assert!((folded[0] - 1.2).abs() < 1e-6);
        assert!((folded[1] - 1.6).abs() < 1e-6);
        assert_eq!(folded[2], 0.0);
        // Slice 1 is all zeros: every element must be exactly 0, and none may be
        // NaN or Inf (dividing by the zero norm directly would give NaN).
        for value in &folded[3..] {
            assert_eq!(*value, 0.0, "the dead slice must stay zero");
        }
        assert!(
            folded.iter().all(|value| value.is_finite()),
            "no NaN/Inf may survive the fold"
        );
    }

    /// (b) `replicate = true` and `replicate = false` must DIFFER at both ends, so
    /// the two branches cannot be secretly identical. Both ends are checked: a
    /// port that clamped only the left edge (or only the right) would pass a
    /// single-end probe.
    #[test]
    fn pad1d_replicate_and_zero_differ_at_both_ends() {
        let x = [1.0f32, 2.0, 3.0];
        let replicated = pad1d(&x, 1, 3, 2, 2, true).expect("replicate");
        let zeroed = pad1d(&x, 1, 3, 2, 2, false).expect("zero");
        assert_eq!(replicated.len(), 7);
        assert_eq!(zeroed.len(), 7);
        // Left end: the replicated edge sample vs the zero pad.
        assert_eq!(replicated[..2], [1.0, 1.0]);
        assert_eq!(zeroed[..2], [0.0, 0.0]);
        // Right end.
        assert_eq!(replicated[5..], [3.0, 3.0]);
        assert_eq!(zeroed[5..], [0.0, 0.0]);
        // Interior is shared, so the difference really is the pad policy.
        assert_eq!(replicated[2..5], zeroed[2..5]);
        assert!(flat_max_abs(&replicated, &zeroed) > 0.0);
        // The zero path IS `pad_zero` (`h3_ref_audio.py:316-322 (pad_zero)`).
        assert_eq!(zeroed, [0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0]);
        // Per-channel rows pad independently.
        let two = pad1d(&[1.0, 2.0, 3.0, 4.0], 2, 2, 1, 1, true).expect("two rows");
        assert_eq!(two, [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);
        assert!(pad1d(&[1.0], 1, 3, 1, 1, false).is_err());
    }

    /// (d) `conv_transpose1d`'s length formula `(T-1)*stride - 2*padding + K` on a
    /// non-trivial case (`vocoder1d.cpp:225`), including the two stride-1
    /// identities and a smaller output than the input when `padding` bites.
    #[test]
    fn conv_transpose1d_output_length_formula_holds() {
        let x = [0.5f32, -1.0, 2.0, 0.25];
        // in 4, stride 2, padding 1, K 4 -> (4-1)*2 - 2 + 4 = 8.
        let weight = vec![1.0f32; 4]; // [C_in=1, C_out=1, K=4]
        let (out, len) = conv_transpose1d(&x, 1, 4, &weight, None, 4, 2, 1, 1).expect("ct");
        assert_eq!(len, 8);
        assert_eq!(out.len(), 8);
        // stride 1, padding 0, K 1 is the identity.
        let identity = [1.0f32];
        let (same, len) =
            conv_transpose1d(&x, 1, 4, &identity, None, 1, 1, 0, 1).expect("identity");
        assert_eq!(len, 4);
        assert_eq!(same, x);
        // Padding can shrink the output: (4-1)*1 - 2*2 + 3 = 2.
        let shrunk = vec![1.0f32; 3]; // [C_in=1, C_out=1, K=3]
        let (_, len) = conv_transpose1d(&x, 1, 4, &shrunk, None, 3, 1, 2, 1).expect("shrink");
        assert_eq!(len, 2);
        // A bias seeds every output element before the scatter.
        let (biased, _) =
            conv_transpose1d(&x, 1, 4, &identity, Some(&[10.0]), 1, 1, 0, 1).expect("biased");
        assert_eq!(biased, [10.5, 9.0, 12.0, 10.25]);
        // Degenerate geometry is an explicit error, never a silent empty tensor.
        assert!(conv_transpose1d(&x, 1, 4, &shrunk, None, 3, 1, 4, 1).is_err());
    }

    /// `conv1d`'s own length `(T - dilation*(K-1) - 1)/stride + 1`, its
    /// `[C_out, C_in, K]` weight layout and the `seed -> ic -> k` reduction.
    #[test]
    fn conv1d_matches_a_hand_rolled_reduction() {
        // One output channel, two input channels, K = 2, stride 1, dilation 1.
        let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2, 3]
        let weight = [1.0f32, 10.0, 100.0, 1000.0]; // [1, 2, 2]
        let (out, len) = conv1d(&x, 2, 3, &weight, Some(&[0.5]), 2, 1, 1, 1).expect("conv1d");
        assert_eq!(len, 2);
        // t=0: 0.5 + 1*1 + 10*2 + 100*4 + 1000*5 = 5421.5;
        // t=1: 0.5 + 1*2 + 10*3 + 100*5 + 1000*6 = 6532.5.
        assert!((out[0] - 5421.5).abs() < 1e-3);
        assert!((out[1] - 6532.5).abs() < 1e-3);
        // Dilation grows the effective kernel: K=2, dilation=2 -> out len 1.
        let (_, len) = conv1d(&x, 2, 3, &weight, None, 2, 1, 2, 1).expect("dilated");
        assert_eq!(len, 1);
        // Stride 2 halves the length.
        let (_, len) = conv1d(&x, 2, 3, &weight, None, 2, 2, 1, 1).expect("strided");
        assert_eq!(len, 1);
        // Depthwise groups: one kernel per channel.
        let depth = [1.0f32, 10.0, 100.0, 1000.0]; // [2, 1, 2]
        let (grouped, len) = conv1d(&x, 2, 3, &depth, None, 2, 1, 1, 2).expect("groups");
        assert_eq!(len, 2);
        assert!((grouped[0] - 21.0).abs() < 1e-6);
        assert!((grouped[2] - 5400.0).abs() < 1e-3);
        assert!(conv1d(&x, 2, 3, &weight, None, 2, 1, 1, 3).is_err());
    }

    /// (c) The wrong reduction axis is CONSTRUCTIVE: replacing the per-slice
    /// norm with one norm over every element changes the materialized weight of
    /// the real encoder kernels. The magnitude is measured, not asserted tight:
    /// what matters is that it clears the `f32_block` gate once it reaches a
    /// pinned key (the emitter's `vocoder-weightnorm-global-norm` run measures
    /// that end to end).
    #[test]
    fn global_norm_counterfactual_moves_the_materialised_weight() {
        // Two slices with the SAME direction: each per-slice norm is 5, but the
        // single global norm is sqrt(50) ~ 7.071, so both materialized norms move.
        let g = [10.0f32, 10.0];
        let v = [3.0f32, 4.0, 3.0, 4.0];
        let baseline = materialize_weight_norm(&g, &v, 2).expect("baseline");
        let mutated =
            materialize_weight_norm_with(&g, &v, 2, WeightNormOptions { global_norm: true })
                .expect("mutated");
        assert_eq!(baseline.len(), mutated.len(), "the shape must not change");
        let worst = flat_max_abs(&baseline, &mutated);
        assert!(
            worst > BLOCK_GATE,
            "the global norm must clear the block gate, worst={worst:e}"
        );
        // The defining property (each materialized slice's norm == g_i) holds for
        // the baseline and is exactly what the counterfactual breaks.
        let slice_norm = |values: &[f32], at: usize| {
            let block = &values[at * 2..at * 2 + 2];
            (block.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()).sqrt()
        };
        assert!((slice_norm(&baseline, 0) - 10.0).abs() < 1e-6);
        assert!((slice_norm(&baseline, 1) - 10.0).abs() < 1e-6);
        assert!((slice_norm(&mutated, 0) - 10.0).abs() > 1.0);
        assert!((slice_norm(&mutated, 1) - 10.0).abs() > 1.0);

        // The same counterfactual on the real encoder kernel shapes: every one
        // of the 16 weight-normalized encoder convs moves.
        let mut moved = 0usize;
        for (full, out_ch, in_ch, kernel) in
            crate::vae::weights::audio_encoder_conv_specs(&crate::vae::weights::AUDIO_ENCODER)
        {
            let g = crate::h3rand::h3_rand_f32(
                &format!("{full}.parametrizations.weight.original0"),
                out_ch,
            );
            let v = crate::h3rand::h3_rand_f32(
                &format!("{full}.parametrizations.weight.original1"),
                out_ch * in_ch * kernel,
            );
            let baseline = materialize_weight_norm(&g, &v, out_ch).expect("baseline");
            let mutated = materialize_weight_norm_with(
                &g,
                &v,
                out_ch,
                WeightNormOptions { global_norm: true },
            )
            .expect("mutated");
            if flat_max_abs(&baseline, &mutated) > BLOCK_GATE {
                moved += 1;
            }
        }
        assert_eq!(moved, 16, "all 16 encoder convs must move");
    }

    /// `weight_norm`'s axis really is dim 0: a slice is one output channel of the
    /// `[C_out, C_in, K]` kernel, NOT the whole tensor and NOT dim 1.
    #[test]
    fn weight_norm_reduces_over_every_axis_except_zero() {
        // [C_out=2, C_in=2, K=1]: the two rows are (3,4) and (0,1).
        let v = [3.0f32, 4.0, 0.0, 1.0];
        let g = [5.0f32, 7.0];
        let folded = materialize_weight_norm(&g, &v, 2).expect("fold");
        assert_eq!(folded, [3.0, 4.0, 0.0, 7.0]);
        // Reducing over dim 0 instead (the classic transpose-conv trap) would
        // give a different answer only when the per-column norms differ.
        assert!(materialize_weight_norm(&[1.0, 1.0], &v, 2).unwrap() != [1.0, 1.0, 1.0, 1.0]);
    }

    // -----------------------------------------------------------------------
    // P3.3-n: Snake / SnakeBeta and the anti-aliased activation.
    // -----------------------------------------------------------------------

    /// A small two-channel signal that the activation tests share.
    fn snake_probe() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let alpha = vec![0.0f32, 0.5];
        let beta = vec![0.0f32, -0.5];
        let x = vec![0.25f32, -1.5, 0.75, 2.0];
        (x, alpha, beta)
    }

    /// (1) The activation's structure: `x + (b + eps)^-1 sin^2(a x)` with the
    /// baseline's log-scale, the null-beta branch reusing the RAW alpha, and a
    /// per-channel independent map that keeps the shape.
    #[test]
    fn snake_activation_matches_the_baseline_formula() {
        let (x, alpha, beta) = snake_probe();
        let out = snake_activation(&x, 2, 2, &alpha, Some(&beta), true, SnakeOptions::default())
            .expect("snakebeta");
        assert_eq!(out.len(), x.len());
        for c in 0..2usize {
            let a = (alpha[c] as f64).exp();
            let b = (beta[c] as f64).exp();
            for t in 0..2usize {
                let v = x[c * 2 + t] as f64;
                let want = v + (1.0 / (b + SNAKE_EPS)) * (a * v).sin().powi(2);
                assert!(
                    (out[c * 2 + t] as f64 - want).abs() < 1e-6,
                    "channel {c} tap {t}: got {} want {want}",
                    out[c * 2 + t]
                );
            }
        }

        // A NULL beta is plain Snake: the reciprocal scale is the RAW alpha
        // (before any exp), and `logscale = false` leaves both untouched
        // (`vocoder1d.cpp:322-327`, LTX-2.5 `vocoder.py:198`).
        let plain = snake_activation(&x, 2, 2, &alpha, None, false, SnakeOptions::default())
            .expect("snake");
        for c in 0..2usize {
            let a = alpha[c] as f64;
            for t in 0..2usize {
                let v = x[c * 2 + t] as f64;
                let want = v + (1.0 / (a + SNAKE_EPS)) * (a * v).sin().powi(2);
                assert!((plain[c * 2 + t] as f64 - want).abs() < 1e-6);
            }
        }
        // Reusing alpha as the reciprocal is EXACTLY the SnakeBeta spelling with
        // `beta == alpha`, so the null-beta branch is pinned by equality.
        let as_beta = snake_activation(
            &x,
            2,
            2,
            &alpha,
            Some(&alpha),
            false,
            SnakeOptions::default(),
        )
        .expect("alpha as beta");
        assert_eq!(plain, as_beta);
        // A different beta, however, is an observable function.
        let other_beta = [1.0f32, -1.0];
        let snake_beta = snake_activation(
            &x,
            2,
            2,
            &alpha,
            Some(&other_beta),
            false,
            SnakeOptions::default(),
        )
        .expect("snakebeta");
        assert!(flat_max_abs(&plain, &snake_beta) > 1e-3);

        // Degenerate geometry is an explicit error.
        assert!(
            snake_activation(&x, 2, 2, &alpha[..1], None, false, SnakeOptions::default()).is_err()
        );
        assert!(snake_activation(
            &x,
            2,
            2,
            &alpha,
            Some(&beta[..1]),
            false,
            SnakeOptions::default()
        )
        .is_err());
        assert!(
            snake_activation(&x[..3], 2, 2, &alpha, None, false, SnakeOptions::default()).is_err()
        );
    }

    /// (4) The eps/log-scale semantics. `kSnakeEps` is source-anchored
    /// (`vocoder1d.h:58`); dropping it stays inside the `f32_block` gate on any
    /// reduced geometry (upstream says so itself at `vocoder1d.h:49-57`), while
    /// dropping either `exp` is a large, shape-preserving numeric change.
    #[test]
    fn snake_eps_and_logscale_are_constructive() {
        // Source anchor first: the constant, not a tensor, holds the value.
        assert_eq!(SNAKE_EPS, 1e-9);
        assert_eq!(ACT_RATIO, 2);
        assert_eq!(ACT_KERNEL, 12);

        let (x, alpha, beta) = snake_probe();
        let baseline =
            snake_activation(&x, 2, 2, &alpha, Some(&beta), true, SnakeOptions::default())
                .expect("baseline");

        // `b + 1e-9 -> b`: inside the gate on ANY reduced geometry -- in fact it
        // is bit-identical here, exactly as upstream says at `vocoder1d.h:49-57`.
        let no_eps = snake_activation(
            &x,
            2,
            2,
            &alpha,
            Some(&beta),
            true,
            SnakeOptions {
                eps_off: true,
                ..SnakeOptions::default()
            },
        )
        .expect("eps off");
        let eps_delta = flat_max_abs(&baseline, &no_eps);
        assert!(
            eps_delta < BLOCK_GATE,
            "recorded: beta's 1e-9 stays inside the gate, worst={eps_delta:e}"
        );
        // The constant is still load-bearing where it was written for: a learned
        // beta that approaches zero. `beta = -20` under log-scale is `2.06e-9`,
        // so `b + 1e-9` nearly doubles the reciprocal.
        let tiny_beta = [-20.0f32];
        let tiny_x = [0.5f32];
        let with_eps = snake_activation(
            &tiny_x,
            1,
            1,
            &[0.0],
            Some(&tiny_beta),
            true,
            SnakeOptions::default(),
        )
        .expect("with eps");
        let without_eps = snake_activation(
            &tiny_x,
            1,
            1,
            &[0.0],
            Some(&tiny_beta),
            true,
            SnakeOptions {
                eps_off: true,
                ..SnakeOptions::default()
            },
        )
        .expect("without eps");
        assert!(
            flat_max_abs(&with_eps, &without_eps) > 1.0,
            "near-zero beta is where kSnakeEps decides divide-vs-explode"
        );

        // `a = exp(alpha) -> alpha`: a different amplitude entirely.
        let alpha_linear = snake_activation(
            &x,
            2,
            2,
            &alpha,
            Some(&beta),
            true,
            SnakeOptions {
                alpha_logscale_off: true,
                ..SnakeOptions::default()
            },
        )
        .expect("alpha logscale off");
        let alpha_delta = flat_max_abs(&baseline, &alpha_linear);
        assert!(
            alpha_delta > BLOCK_GATE,
            "the alpha exp must clear the block gate, worst={alpha_delta:e}"
        );

        // `b = exp(beta) -> beta`: likewise. `beta = 0` gives `b = 0`, so the
        // reciprocal becomes 1e9 and the sine term dominates.
        let beta_linear = snake_activation(
            &x,
            2,
            2,
            &alpha,
            Some(&beta),
            true,
            SnakeOptions {
                beta_logscale_off: true,
                ..SnakeOptions::default()
            },
        )
        .expect("beta logscale off");
        let beta_delta = flat_max_abs(&baseline, &beta_linear);
        assert!(
            beta_delta > BLOCK_GATE,
            "the beta exp must clear the block gate, worst={beta_delta:e}"
        );
    }

    /// The activation's output length must be the input length for the shipped
    /// `ratio 2 / kernel 12` geometry, and the window it shares with the
    /// upsampler is exactly `kaiser_sinc_filter1d(0.5/2, 0.6/2, 12)`.
    #[test]
    fn alias_free_activation_preserves_length_and_builds_one_window() {
        let act = AliasFreeActivation::build(ACT_RATIO, ACT_KERNEL).expect("build");
        assert_eq!(act.filter.len(), ACT_KERNEL);
        let twin = kaiser_sinc_filter1d(0.5 / 2.0, 0.6 / 2.0, 12).expect("filter");
        assert_eq!(act.filter, twin);
        let x: Vec<f32> = (0..2 * 5).map(|i| (i as f32) * 0.1 - 0.4).collect();
        let alpha = [0.1f32, 0.2];
        let beta = [0.3f32, 0.4];
        let (out, len) = act
            .apply(
                &x,
                2,
                5,
                &alpha,
                Some(&beta),
                true,
                SnakeOptions::default(),
                AliasFreeOptions::default(),
            )
            .expect("apply");
        assert_eq!(len, 5, "the anti-aliased activation is length preserving");
        assert_eq!(out.len(), 2 * 5);
        // The pad/trim geometry at kernel 12 / ratio 2: pad 5, trim 15/15, so
        // `pad_left == pad_right` -- which is why swapping the two trim endpoints
        // is an exact identity at this geometry and is NOT used as a negative.
        let pad = ACT_KERNEL / ACT_RATIO - 1;
        assert_eq!(pad, 5);
        assert_eq!(
            pad * ACT_RATIO + (ACT_KERNEL - ACT_RATIO) / 2,
            pad * ACT_RATIO + (ACT_KERNEL - ACT_RATIO).div_ceil(2),
        );
        // Degenerate geometry is explicit, never a silent empty tensor.
        assert!(AliasFreeActivation::build(0, ACT_KERNEL).is_err());
        assert!(AliasFreeActivation::build(ACT_RATIO, 1).is_err());
        assert!(act
            .apply(
                &x,
                2,
                5,
                &alpha,
                Some(&beta),
                true,
                SnakeOptions::default(),
                AliasFreeOptions::default()
            )
            .is_ok());
        assert!(act
            .apply(
                &x[..9],
                2,
                5,
                &alpha,
                Some(&beta),
                true,
                SnakeOptions::default(),
                AliasFreeOptions::default()
            )
            .is_err());
    }

    /// The upsample carries an exact `* ratio` gain (`vocoder1d.cpp:413`). With
    /// `alpha = 0` (and no log-scale) the Snake term is identically zero, so the
    /// whole activation is LINEAR and dropping the gain must halve the output
    /// exactly -- a constructive pin of the gain, not just "something moved".
    #[test]
    fn alias_free_upsample_carries_the_ratio_gain() {
        let act = AliasFreeActivation::build(ACT_RATIO, ACT_KERNEL).expect("build");
        let x: Vec<f32> = (0..3 * 7).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let alpha = [0.0f32; 3];
        let beta = [0.7f32; 3];
        let run = |options| {
            act.apply(
                &x,
                3,
                7,
                &alpha,
                Some(&beta),
                false,
                SnakeOptions::default(),
                options,
            )
            .expect("apply")
            .0
        };
        let baseline = run(AliasFreeOptions::default());
        let no_gain = run(AliasFreeOptions {
            upsample_gain_off: true,
            ..AliasFreeOptions::default()
        });
        assert_eq!(baseline.len(), no_gain.len());
        // Snake is the identity here: `sin(0 * v) = 0`, so `up / gain` is exact.
        for (i, (with_gain, without)) in baseline.iter().zip(no_gain.iter()).enumerate() {
            let want = *without as f64 * ACT_RATIO as f64;
            assert!(
                (*with_gain as f64 - want).abs() < 1e-6,
                "tap {i}: baseline {with_gain} must be ratio * {}",
                *without
            );
        }
        assert!(flat_max_abs(&baseline, &no_gain) > BLOCK_GATE);
    }

    /// (3) The two pad modes are genuinely different INSIDE the activation:
    /// zero-padding the upsample input and zero-padding the low-pass input each
    /// move the output with the shape unchanged, so neither pad can be silently
    /// collapsed into the other.
    #[test]
    fn alias_free_both_pads_are_replicate_and_constructive() {
        let act = AliasFreeActivation::build(ACT_RATIO, ACT_KERNEL).expect("build");
        let x: Vec<f32> = (0..2 * 6).map(|i| (i as f32) * 0.2 - 1.0).collect();
        let alpha = [0.3f32, -0.2];
        let beta = [0.1f32, 0.4];
        let options = AliasFreeOptions::default();
        let run = |options| {
            act.apply(
                &x,
                2,
                6,
                &alpha,
                Some(&beta),
                true,
                SnakeOptions::default(),
                options,
            )
            .expect("apply")
            .0
        };
        let baseline = run(options);
        let up_zero = run(AliasFreeOptions {
            upsample_zero_pad: true,
            ..options
        });
        let lp_zero = run(AliasFreeOptions {
            lowpass_replicate_off: true,
            ..options
        });
        assert_eq!(baseline.len(), up_zero.len());
        assert_eq!(baseline.len(), lp_zero.len());
        let up_delta = flat_max_abs(&baseline, &up_zero);
        let lp_delta = flat_max_abs(&baseline, &lp_zero);
        assert!(
            up_delta > BLOCK_GATE,
            "the upsample pad must clear the gate, worst={up_delta:e}"
        );
        assert!(
            lp_delta > BLOCK_GATE,
            "the low-pass pad must clear the gate, worst={lp_delta:e}"
        );
        // And the two pad sites are not the same mutation.
        assert!(flat_max_abs(&up_zero, &lp_zero) > BLOCK_GATE);
    }

    /// The alias-free trim geometry at the shipped kernel is symmetric, so
    /// swapping `pad_left`/`pad_right` is an exact identity. This is recorded
    /// here so the plan's degenerate-mutation warning is pinned
    /// by a test rather than by a comment.
    #[test]
    fn alias_free_trim_is_symmetric_at_the_shipped_kernel() {
        let ratio = ACT_RATIO;
        let kernel = ACT_KERNEL;
        let pad = kernel / ratio - 1;
        let left = pad * ratio + (kernel - ratio) / 2;
        let right = pad * ratio + (kernel - ratio).div_ceil(2);
        assert_eq!(left, right);
        // An ODD `kernel - ratio` is what would make the trim asymmetric, and the
        // formula still is not symmetric there (kernel 11, ratio 2 -> 9).
        let odd_kernel = 11usize;
        let odd_left = (odd_kernel / ratio - 1) * ratio + (odd_kernel - ratio) / 2;
        let odd_right = (odd_kernel / ratio - 1) * ratio + (odd_kernel - ratio).div_ceil(2);
        assert_ne!(odd_left, odd_right);
    }
}
