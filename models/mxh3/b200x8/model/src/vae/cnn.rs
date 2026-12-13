//! P3.3-c/d: causal Conv3d, `reflect` spatial padding, GroupNorm3d and
//! ResnetBlock3D -- the repeated unit of the video VAE's 3D-CNN ENCODER.
//!
//! The video VAE's decoder is a ViT (port of that graph lands later in P3.3);
//! its encoder is this CNN, and the encoder is what conditions on keyframes /
//! reference images. Ported from the vendored C++
//! `scripts/mxh3/upstream/cpp/minimax_h3_vae_cnn.cpp`:
//!
//! * `ReflectIndex` `:28-38`, `ReflectIndexPublic` `:41`;
//! * `MiniMaxH3CausalConv3d` `:43-113`;
//! * `MiniMaxH3GroupNorm3d` `:115-149`;
//! * `MiniMaxH3ResnetBlock3dForward` `:150-199`;
//!
//! cross-checked against the Python twin `scripts/mxh3/h3_ref_vae.py`:
//! `reflect_index` `:95-105`, `causal_conv3d` `:107-155`, `group_norm3d`
//! `:156-176`, `silu` `:177-181`, `resnet_block3d` `:182-220`.
//!
//! # The two properties this slice exists to pin
//!
//! 1. **The convolution is causal in time.** All temporal padding goes on the
//!    LEFT (`2 * pad_t` frames) and none on the right, so a frame never reads a
//!    later frame. The baseline's own `causal = false` branch would put `pad_t`
//!    on BOTH sides (`minimax_h3_vae_cnn.cpp:58-59`) -- same output shape, future
//!    leaking in -- which is why that branch is this file's documented mutation
//!    rather than an invented edit.
//! 2. **GroupNorm's statistics span TIME.** The C++ passes `spatial = t*h*w`
//!    (`:187`), so one mean/variance covers the group's channels and every
//!    frame. A per-frame normalisation has the same shape and silently different
//!    numbers.
//!
//! # Bit-equality
//!
//! Unlike the DiT's `RoundBf16` slice, this slice is NOT required to be
//! bit-identical to the twin: the C++ accumulates the convolution in `f64` in
//! `(ic, kt, kh, kw)` order (`:85-105`) while the twin reduces each kernel tap
//! with `np.tensordot` (`h3_ref_vae.py:152 (causal_conv3d)`), and GroupNorm/`silu` go through
//! libm (`std::exp` vs `np.exp`). The gate is the case's own `f32_vae` class
//! `(1e-4, 0.0)` (`scripts/mxh3/compare.py:43 (TOLERANCE)`), which is also the tolerance the
//! upstream consumer test applies to this golden.

use crate::vae::tensors::TensorBag;
use crate::vae::weights;

/// `ReflectIndex` (`minimax_h3_vae_cnn.cpp:28-36`; twin `h3_ref_vae.py:105-114 (reflect_index)`).
///
/// torch's `reflect` padding excludes the edge sample (`[a b c] -> b a b c b`).
/// `size == 1` returns 0 because the reflection of a single sample is itself.
pub fn reflect_index(index: i64, size: i64) -> i64 {
    assert!(size >= 1, "reflect_index: size must be >= 1, got {size}");
    if size == 1 {
        return 0;
    }
    let mut index = index;
    while index < 0 || index >= size {
        if index < 0 {
            index = -index;
        }
        if index >= size {
            index = 2 * (size - 1) - index;
        }
    }
    index
}

/// `MiniMaxH3Conv3dSpec` (`minimax_h3.h:734-741`).
///
/// Note what is NOT here: the baseline has no `dilation` field. `:85-105` indexes
/// the padded buffer as `ot * stride_t + a`, i.e. stride only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv3dSpec {
    /// Input channels.
    pub in_channels: usize,
    /// Output channels.
    pub out_channels: usize,
    /// Input time extent.
    pub t: usize,
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// Temporal kernel.
    pub kernel_t: usize,
    /// Height kernel.
    pub kernel_h: usize,
    /// Width kernel.
    pub kernel_w: usize,
    /// Temporal padding per side (doubled on the left in causal mode).
    pub pad_t: usize,
    /// Height padding per side.
    pub pad_h: usize,
    /// Width padding per side.
    pub pad_w: usize,
    /// Temporal stride.
    pub stride_t: usize,
    /// Height stride.
    pub stride_h: usize,
    /// Width stride.
    pub stride_w: usize,
}

impl Conv3dSpec {
    /// The spec every ResnetBlock3D convolution uses: 3x3x3 at pad 1, stride 1
    /// (`minimax_h3_vae_cnn.cpp:162-173`).
    pub fn resnet3d(in_channels: usize, out_channels: usize, t: usize, h: usize, w: usize) -> Self {
        Self {
            in_channels,
            out_channels,
            t,
            h,
            w,
            kernel_t: 3,
            kernel_h: 3,
            kernel_w: 3,
            pad_t: 1,
            pad_h: 1,
            pad_w: 1,
            stride_t: 1,
            stride_h: 1,
            stride_w: 1,
        }
    }

    /// The 1x1x1 shortcut convolution: no padding, so the causal branch is a
    /// no-op at `pad_t == 0` (`minimax_h3_vae_cnn.cpp:188-194`).
    pub fn shortcut1x1(
        in_channels: usize,
        out_channels: usize,
        t: usize,
        h: usize,
        w: usize,
    ) -> Self {
        Self {
            in_channels,
            out_channels,
            t,
            h,
            w,
            kernel_t: 1,
            kernel_h: 1,
            kernel_w: 1,
            pad_t: 0,
            pad_h: 0,
            pad_w: 0,
            stride_t: 1,
            stride_h: 1,
            stride_w: 1,
        }
    }

    /// `(out_t, out_h, out_w)` for the padded input (`:73-78`).
    pub fn output_extent(&self, temporal_pad: TemporalPad) -> (usize, usize, usize) {
        let (pad_left, pad_right) = temporal_pad.extents(self.pad_t);
        let padded_t = self.t + pad_left + pad_right;
        let padded_h = self.h + 2 * self.pad_h;
        let padded_w = self.w + 2 * self.pad_w;
        (
            (padded_t - self.kernel_t) / self.stride_t + 1,
            (padded_h - self.kernel_h) / self.stride_h + 1,
            (padded_w - self.kernel_w) / self.stride_w + 1,
        )
    }
}

/// Where the temporal padding goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalPad {
    /// The baseline: `2 * pad_t` frames on the LEFT, none on the right
    /// (`minimax_h3_vae_cnn.cpp:58-59`).
    Causal,
    /// The baseline's OWN `causal = false` branch (`:53-55`): `pad_t` on both
    /// sides. Same output shape as [`TemporalPad::Causal`], but frame `t` now
    /// sees frame `t + 1`. Pushed through the same code path by
    /// `--mutation temporal-pad-symmetric`.
    Symmetric,
}

impl TemporalPad {
    /// `(pad_left, pad_right)` (`minimax_h3_vae_cnn.cpp:58-59`).
    pub fn extents(self, pad_t: usize) -> (usize, usize) {
        match self {
            Self::Causal => (2 * pad_t, 0),
            Self::Symmetric => (pad_t, pad_t),
        }
    }
}

/// A 3D convolution with `reflect` spatial padding, `[C, T, H, W]` in and out,
/// weight `[out, in, kt, kh, kw]` (`minimax_h3_vae_cnn.cpp:45-113`).
///
/// Temporal padding is constant (zeros); spatial padding is `reflect`. The
/// accumulation is `f64` and the store is `f32`, exactly as the baseline's
/// `double acc` (`:85-105`).
pub fn conv3d(
    input: &[f32],
    spec: &Conv3dSpec,
    weight: &[f32],
    bias: Option<&[f32]>,
    temporal_pad: TemporalPad,
) -> Result<Vec<f32>, String> {
    let (ci, co) = (spec.in_channels, spec.out_channels);
    let (t, h, w) = (spec.t, spec.h, spec.w);
    let (kt, kh, kw) = (spec.kernel_t, spec.kernel_h, spec.kernel_w);
    if input.len() != ci * t * h * w {
        return Err(format!(
            "conv3d: input has {} elements, expected [C,T,H,W] = {ci}*{t}*{h}*{w} = {}",
            input.len(),
            ci * t * h * w
        ));
    }
    if weight.len() != co * ci * kt * kh * kw {
        return Err(format!(
            "conv3d: weight has {} elements, expected [out,in,kt,kh,kw] = {co}*{ci}*{kt}*{kh}*{kw} = {}",
            weight.len(),
            co * ci * kt * kh * kw
        ));
    }
    if let Some(values) = bias {
        if values.len() != co {
            return Err(format!(
                "conv3d: bias has {} elements, expected {co}",
                values.len()
            ));
        }
    }
    if spec.stride_t == 0 || spec.stride_h == 0 || spec.stride_w == 0 {
        return Err("conv3d: stride must be positive".to_string());
    }

    let (pad_left_t, pad_right_t) = temporal_pad.extents(spec.pad_t);
    let (ph, pw) = (spec.pad_h, spec.pad_w);
    let padded_t = t + pad_left_t + pad_right_t;
    let padded_h = h + 2 * ph;
    let padded_w = w + 2 * pw;

    let mut padded = vec![0.0f32; ci * padded_t * padded_h * padded_w];
    for c in 0..ci {
        for pti in 0..padded_t {
            // Temporal padding is CONSTANT (zeros): the out-of-range frames stay
            // at the value the buffer was initialised with (`:64-67`).
            let src_t = pti as i64 - pad_left_t as i64;
            if src_t < 0 || src_t >= t as i64 {
                continue;
            }
            for phi in 0..padded_h {
                let src_h = reflect_index(phi as i64 - ph as i64, h as i64) as usize;
                for pwi in 0..padded_w {
                    let src_w = reflect_index(pwi as i64 - pw as i64, w as i64) as usize;
                    padded[((c * padded_t + pti) * padded_h + phi) * padded_w + pwi] =
                        input[((c * t + src_t as usize) * h + src_h) * w + src_w];
                }
            }
        }
    }

    let (out_t, out_h, out_w) = spec.output_extent(temporal_pad);
    if out_t == 0 || out_h == 0 || out_w == 0 {
        return Err("conv3d: empty output".to_string());
    }
    let mut out = vec![0.0f32; co * out_t * out_h * out_w];
    for oc in 0..co {
        for ot in 0..out_t {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut acc = bias.map_or(0.0f64, |values| values[oc] as f64);
                    for ic in 0..ci {
                        for a in 0..kt {
                            for b in 0..kh {
                                for c2 in 0..kw {
                                    let v = padded[((ic * padded_t + ot * spec.stride_t + a)
                                        * padded_h
                                        + oh * spec.stride_h
                                        + b)
                                        * padded_w
                                        + ow * spec.stride_w
                                        + c2];
                                    let k = weight[(((oc * ci + ic) * kt + a) * kh + b) * kw + c2];
                                    acc += v as f64 * k as f64;
                                }
                            }
                        }
                    }
                    out[((oc * out_t + ot) * out_h + oh) * out_w + ow] = acc as f32;
                }
            }
        }
    }
    Ok(out)
}

/// [`conv3d`] with the baseline's causal temporal padding
/// (`MiniMaxH3CausalConv3d`, `minimax_h3_vae_cnn.cpp:45-113`).
pub fn causal_conv3d(
    input: &[f32],
    spec: &Conv3dSpec,
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    conv3d(input, spec, weight, bias, TemporalPad::Causal)
}

/// What the GroupNorm statistics cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupNormScope {
    /// The baseline (`minimax_h3_vae_cnn.cpp:115-148`, called with
    /// `spatial = t*h*w` at `:187`): one mean/variance per (group) over the
    /// group's channels AND every frame.
    CrossTime,
    /// One mean/variance per (group, frame), i.e. `spatial = h*w`. Same output
    /// shape, different numbers whenever frames differ.
    ///
    /// This is the SHIPPED encoder's scope: `FL2VA/video_vae/source/config.json`
    /// sets `use_t_isolated_gn: true`, which `vae_cnn.py:236` threads into every
    /// `ResnetBlock3D` norm (`vae_cnn.py:104-105`) and `vae_cnn.py:261-263` into the
    /// encoder's `norm_out`; `norm.py:342-356` then builds
    /// `TemporalIsolatedSpatialParallelGroupNorm`, whose forward reshapes with
    /// `_merge_time_to_batch` (`norm.py:32-38`, `:147-152`). It is gated by
    /// `l2.video_vae.encoder_isolated_gn` (P4.3-g) and is the scope
    /// [`EncfcnOptions::shipped`] selects.
    ///
    /// For the `l2.video_vae.encoder_fcn3d` case it is a MUTATION
    /// (`--mutation encfcn-groupnorm-per-frame`), because that case's frozen
    /// golden came from the vendored upstream generator, which never sets the
    /// flag -- so the two cases pin the two scopes and must differ.
    PerFrame,
}

/// The GroupNorm geometry (`MiniMaxH3ResnetBlock3dConfig`, `minimax_h3.h:716-732`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupNorm3dSpec {
    /// Channels.
    pub channels: usize,
    /// Time extent.
    pub t: usize,
    /// Height.
    pub h: usize,
    /// Width.
    pub w: usize,
    /// Groups (`num_groups`).
    pub num_groups: usize,
    /// `eps` added inside the square root.
    pub eps: f64,
}

impl GroupNorm3dSpec {
    /// Flat samples per channel (`t * h * w`).
    pub fn spatial(&self) -> usize {
        self.t * self.h * self.w
    }
}

/// GroupNorm over `[C, T, H, W]` with affine parameters
/// (`minimax_h3_vae_cnn.cpp:115-148`; twin `h3_ref_vae.py:166-197 (group_norm3d)`).
///
/// The reduction is `f64` and the store is `f32`, as in both references.
pub fn group_norm3d(
    x: &mut [f32],
    spec: &GroupNorm3dSpec,
    weight: &[f32],
    bias: &[f32],
    scope: GroupNormScope,
) -> Result<(), String> {
    if spec.num_groups == 0 || !spec.channels.is_multiple_of(spec.num_groups) {
        return Err(format!(
            "group_norm3d: channels {} must be divisible by num_groups {}",
            spec.channels, spec.num_groups
        ));
    }
    let spatial = spec.spatial();
    if x.len() != spec.channels * spatial {
        return Err(format!(
            "group_norm3d: input has {} elements, expected {}*{} = {}",
            x.len(),
            spec.channels,
            spatial,
            spec.channels * spatial
        ));
    }
    if weight.len() != spec.channels || bias.len() != spec.channels {
        return Err(format!(
            "group_norm3d: affine parameters must have {} elements, got {} and {}",
            spec.channels,
            weight.len(),
            bias.len()
        ));
    }

    let per_group = spec.channels / spec.num_groups;
    let spatial_per_frame = spec.h * spec.w;
    let (frames, frame_spatial) = match scope {
        GroupNormScope::CrossTime => (1usize, spatial),
        GroupNormScope::PerFrame => (spec.t, spatial_per_frame),
    };
    for frame in 0..frames {
        let base = frame * frame_spatial;
        let count = (per_group * frame_spatial) as f64;
        for group in 0..spec.num_groups {
            let begin = group * per_group;
            let mut mean = 0.0f64;
            for c in begin..begin + per_group {
                for j in 0..frame_spatial {
                    mean += x[c * spatial + base + j] as f64;
                }
            }
            mean /= count;
            let mut var = 0.0f64;
            for c in begin..begin + per_group {
                for j in 0..frame_spatial {
                    let d = x[c * spatial + base + j] as f64 - mean;
                    var += d * d;
                }
            }
            var /= count;
            let inv = 1.0 / (var + spec.eps).sqrt();
            for c in begin..begin + per_group {
                for j in 0..frame_spatial {
                    let index = c * spatial + base + j;
                    let normed = (x[index] as f64 - mean) * inv;
                    x[index] = (normed * weight[c] as f64 + bias[c] as f64) as f32;
                }
            }
        }
    }
    Ok(())
}

/// `silu` in `f32` (`minimax_h3_vae_cnn.cpp:178`; twin `h3_ref_vae.py:177-181 (group_norm3d)`).
///
/// Both references evaluate `x / (1 + exp(-x))` in single precision, so this is
/// an `f32` `exp`, not a promoted `f64` one.
pub fn silu(x: &mut [f32]) {
    for value in x.iter_mut() {
        *value = *value / (1.0f32 + (-*value).exp());
    }
}

/// How the residual branch is formed (`minimax_h3_vae_cnn.cpp:188-194`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shortcut {
    /// The baseline: a 1x1x1 convolution when the channel count changes, and the
    /// identity otherwise.
    Conv1x1,
    /// The documented defect: no shortcut at all, i.e. a zero residual. Pushed
    /// through the same code path by `--mutation shortcut-none`.
    None,
}

/// How one ResnetBlock3D is assembled.
///
/// The fields exist so the candidate emitter can push each documented defect
/// through the very same code path that produces the judged bytes (the P3.2
/// `DualStreamCast` pattern); [`Resnet3dOptions::baseline`] is what the gate
/// judges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resnet3dOptions {
    /// Temporal padding mode of every convolution in the block.
    pub temporal_pad: TemporalPad,
    /// What the two GroupNorms reduce over.
    pub group_norm_scope: GroupNormScope,
    /// The residual branch.
    pub shortcut: Shortcut,
}

impl Resnet3dOptions {
    /// The baseline assembly.
    pub const fn baseline() -> Self {
        Self {
            temporal_pad: TemporalPad::Causal,
            group_norm_scope: GroupNormScope::CrossTime,
            shortcut: Shortcut::Conv1x1,
        }
    }
}

impl Default for Resnet3dOptions {
    fn default() -> Self {
        Self::baseline()
    }
}

/// The ResnetBlock3D geometry (`minimax_h3.h:716-732`) at the gate's reduced
/// dimensions (`h3_ref_vae.py:323 (encoder_fcn3d)`: `RES3D`, mirrored by `cases.py:4865-4868 (_audio_encoder_samples)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resnet3dGeometry {
    /// Input channels.
    pub in_channels: usize,
    /// Output channels.
    pub out_channels: usize,
    /// Time extent.
    pub t: usize,
    /// Height.
    pub h: usize,
    /// Width.
    pub w: usize,
    /// Groups.
    pub num_groups: usize,
    /// `eps`.
    pub eps: f64,
}

impl Resnet3dGeometry {
    /// Flat samples per channel (`t * h * w`).
    pub fn spatial(&self) -> usize {
        self.t * self.h * self.w
    }

    /// The GroupNorm geometry implied by this block.
    pub fn group_norm(&self) -> GroupNorm3dSpec {
        GroupNorm3dSpec {
            channels: self.in_channels,
            t: self.t,
            h: self.h,
            w: self.w,
            num_groups: self.num_groups,
            eps: self.eps,
        }
    }
}

/// The gate's ResnetBlock3D geometry (`h3_ref_vae.py:323 (encoder_fcn3d)`).
///
/// The channel counts come from [`weights::RESNET3D`] so the geometry and the
/// weight bag cannot drift apart; the rest is the gate's reduced shape.
pub fn resnet3d_geometry() -> Resnet3dGeometry {
    Resnet3dGeometry {
        in_channels: weights::RESNET3D.in_channels,
        out_channels: weights::RESNET3D.out_channels,
        t: 3,
        h: 4,
        w: 4,
        num_groups: 32,
        eps: 1e-6,
    }
}

/// Look up `"<prefix>.<name>"`, or `name` when the prefix is empty
/// (`h3_ref_vae.py:194-195 (group_norm3d)`; the C++ passes `prefix + ".norm1.weight"`).
fn key(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// ResnetBlock3D: `norm -> SiLU -> conv -> norm -> SiLU -> conv`, plus a 1x1x1
/// `nin_shortcut` when the channel count changes
/// (`minimax_h3_vae_cnn.cpp:150-198`; twin `h3_ref_vae.py:224-263 (resnet_block3d)`).
pub fn resnet_block3d(
    x: &[f32],
    geometry: &Resnet3dGeometry,
    bag: &TensorBag,
    prefix: &str,
    options: Resnet3dOptions,
) -> Result<Vec<f32>, String> {
    let (ci, co) = (geometry.in_channels, geometry.out_channels);
    let spatial = geometry.spatial();
    if x.len() != ci * spatial {
        return Err(format!(
            "resnet_block3d: input has {} elements, expected [C,T,H,W] = {ci}*{spatial} = {}",
            x.len(),
            ci * spatial
        ));
    }

    let tensor = |name: &str| -> Result<&[f32], String> {
        let full = key(prefix, name);
        bag.get(&full).map(|t| t.data())
    };

    let mut hbuf = x.to_vec();
    group_norm3d(
        &mut hbuf,
        &geometry.group_norm(),
        tensor("norm1.weight")?,
        tensor("norm1.bias")?,
        options.group_norm_scope,
    )?;
    silu(&mut hbuf);
    hbuf = conv3d(
        &hbuf,
        &Conv3dSpec::resnet3d(ci, co, geometry.t, geometry.h, geometry.w),
        tensor("conv1.weight")?,
        Some(tensor("conv1.bias")?),
        options.temporal_pad,
    )?;

    let mut norm2 = geometry.group_norm();
    norm2.channels = co;
    group_norm3d(
        &mut hbuf,
        &norm2,
        tensor("norm2.weight")?,
        tensor("norm2.bias")?,
        options.group_norm_scope,
    )?;
    silu(&mut hbuf);
    hbuf = conv3d(
        &hbuf,
        &Conv3dSpec::resnet3d(co, co, geometry.t, geometry.h, geometry.w),
        tensor("conv2.weight")?,
        Some(tensor("conv2.bias")?),
        options.temporal_pad,
    )?;

    let residual = match options.shortcut {
        Shortcut::None => vec![0.0f32; hbuf.len()],
        Shortcut::Conv1x1 if ci != co => conv3d(
            x,
            &Conv3dSpec::shortcut1x1(ci, co, geometry.t, geometry.h, geometry.w),
            tensor("nin_shortcut.weight")?,
            Some(tensor("nin_shortcut.bias")?),
            options.temporal_pad,
        )?,
        Shortcut::Conv1x1 => x.to_vec(),
    };
    if residual.len() != hbuf.len() {
        return Err(format!(
            "resnet_block3d: residual has {} elements, main branch has {}",
            residual.len(),
            hbuf.len()
        ));
    }
    for (value, add) in hbuf.iter_mut().zip(residual.iter()) {
        *value += *add;
    }
    Ok(hbuf)
}

/// Where Downsample3D's stride-2 spatial pre-pad goes
/// (`minimax_h3_vae_cnn.cpp:200-224`; twin `h3_ref_vae.py:243-250 (resnet_block3d)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DownsamplePad {
    /// The baseline: ONE pixel on the RIGHT of W and the BOTTOM of H, with
    /// `reflect` on the added edge, BEFORE the `(1, 0, 0)` causal convolution.
    /// Padding symmetrically instead shifts the whole sampling lattice by half a
    /// pixel -- no error, just a subtly wrong latent (`:200-203`).
    Asymmetric,
    /// The documented defect, which is what `cases.py:4214-4216 (B4_L1_CASES)` builds as the
    /// property's counterfactual: the symmetric reflect window
    /// `reflect_index(i - 1, size)` over `size + 2` samples. Same output shape on
    /// the gate geometry, different numbers. Pushed through the same code path by
    /// `--mutation downsample-pad-symmetric`.
    Symmetric,
}

/// `MiniMaxH3Downsample3dConfig` plus the two strides
/// (`minimax_h3.h:743-753`; twin `h3_ref_vae.py:354 (encoder_fcn3d)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Downsample3dSpec {
    /// Input channels.
    pub in_channels: usize,
    /// Output channels.
    pub out_channels: usize,
    /// Input time extent.
    pub t: usize,
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// Temporal stride (`1` or `2`).
    pub time_stride: usize,
    /// Spatial stride (`1`, `2` or `3`).
    pub space_stride: usize,
}

impl Downsample3dSpec {
    /// The RECORDED `(out_t, out_h, out_w)`: the baseline's unconditional shape
    /// update (`minimax_h3_vae_cnn.cpp:322-325`, twin `h3_ref_vae.py:328-331 (encoder_fcn3d)`).
    /// This is what the case pins.
    ///
    /// It bakes in the one-pixel H/W pre-pad, so it equals [`Self::tensor_extent`]
    /// exactly when that pre-pad happens (spatial stride 2). At spatial stride 1
    /// with a temporal stride above 1 the baseline over-reports H and W by one
    /// (construction-plan erratum E15): no gate geometry and no shipped level has
    /// that combination, so the inconsistency is latent.
    pub fn output_extent(&self) -> (usize, usize, usize) {
        (
            (self.t + 2 - 3) / self.time_stride + 1,
            (self.h + 1 - 3) / self.space_stride + 1,
            (self.w + 1 - 3) / self.space_stride + 1,
        )
    }

    /// The extent the convolution ACTUALLY produces, from the pre-padded input.
    /// Equal to [`Self::output_extent`] whenever the spatial stride is 2.
    pub fn tensor_extent(&self, pad: DownsamplePad) -> (usize, usize, usize) {
        let (ph, pw) = self.padded_extent(pad);
        (
            (self.t + 2 - 3) / self.time_stride + 1,
            (ph - 3) / self.space_stride + 1,
            (pw - 3) / self.space_stride + 1,
        )
    }

    /// The spatial extent the pre-pad produces: one extra row and column when
    /// the spatial stride is 2, unchanged otherwise (`:213-224`).
    pub fn padded_extent(&self, pad: DownsamplePad) -> (usize, usize) {
        match (self.space_stride, pad) {
            (2, DownsamplePad::Asymmetric) => (self.h + 1, self.w + 1),
            (2, DownsamplePad::Symmetric) => (self.h + 2, self.w + 2),
            _ => (self.h, self.w),
        }
    }
}

/// Downsample3D (`minimax_h3_vae_cnn.cpp:204-250`; twin `h3_ref_vae.py:266-295 (downsample3d)`).
///
/// The pre-pad is the whole point of this function: at `space_stride == 2` the
/// input grows by one row at the BOTTOM and one column at the RIGHT (with
/// `reflect` on the added edge), and only then is the `(1, 0, 0)` causal
/// convolution applied. The convolution's spatial padding is ZERO -- all of the
/// spatial context comes from the pre-pad.
pub fn downsample3d(
    x: &[f32],
    spec: &Downsample3dSpec,
    weight: &[f32],
    bias: Option<&[f32]>,
    pad: DownsamplePad,
) -> Result<Vec<f32>, String> {
    if spec.time_stride != 1 && spec.time_stride != 2 {
        return Err(format!(
            "downsample3d: time_stride must be 1 or 2, got {}",
            spec.time_stride
        ));
    }
    if spec.space_stride == 0 || spec.space_stride > 3 {
        return Err(format!(
            "downsample3d: space_stride must be 1, 2 or 3, got {}",
            spec.space_stride
        ));
    }
    let expected = spec.in_channels * spec.t * spec.h * spec.w;
    if x.len() != expected {
        return Err(format!(
            "downsample3d: input has {} elements, expected [C,T,H,W] = {}*{}*{}*{} = {}",
            x.len(),
            spec.in_channels,
            spec.t,
            spec.h,
            spec.w,
            expected
        ));
    }
    let kernel = 3 * 3 * 3 * spec.in_channels * spec.out_channels;
    if weight.len() != kernel {
        return Err(format!(
            "downsample3d: weight has {} elements, expected 3*3*3*{}*{} = {}",
            weight.len(),
            spec.in_channels,
            spec.out_channels,
            kernel
        ));
    }

    let (ph, pw) = spec.padded_extent(pad);
    let (padded, conv_h, conv_w) = if (ph, pw) != (spec.h, spec.w) {
        let mut out = vec![0.0f32; spec.in_channels * spec.t * ph * pw];
        for c in 0..spec.in_channels {
            for ti in 0..spec.t {
                for hi in 0..ph {
                    // The baseline maps an in-range row to itself and reflects
                    // only the added edge (`:216-219`). The symmetric defect
                    // reflects the whole window around index 0 instead.
                    let sh = match pad {
                        DownsamplePad::Asymmetric if hi < spec.h => hi as i64,
                        DownsamplePad::Asymmetric => reflect_index(hi as i64, spec.h as i64),
                        DownsamplePad::Symmetric => reflect_index(hi as i64 - 1, spec.h as i64),
                    } as usize;
                    for wi in 0..pw {
                        let sw = match pad {
                            DownsamplePad::Asymmetric if wi < spec.w => wi as i64,
                            DownsamplePad::Asymmetric => reflect_index(wi as i64, spec.w as i64),
                            DownsamplePad::Symmetric => reflect_index(wi as i64 - 1, spec.w as i64),
                        } as usize;
                        out[((c * spec.t + ti) * ph + hi) * pw + wi] =
                            x[((c * spec.t + ti) * spec.h + sh) * spec.w + sw];
                    }
                }
            }
        }
        (out, ph, pw)
    } else {
        (x.to_vec(), spec.h, spec.w)
    };

    let conv = Conv3dSpec {
        in_channels: spec.in_channels,
        out_channels: spec.out_channels,
        t: spec.t,
        h: conv_h,
        w: conv_w,
        kernel_t: 3,
        kernel_h: 3,
        kernel_w: 3,
        pad_t: 1,
        // padding=(1, 0, 0): the temporal pad is handled causally, the spatial
        // padding is delegated entirely to the pre-pad above (`:236-243`).
        pad_h: 0,
        pad_w: 0,
        stride_t: spec.time_stride,
        stride_h: spec.space_stride,
        stride_w: spec.space_stride,
    };
    conv3d(&padded, &conv, weight, bias, TemporalPad::Causal)
}

/// The Downsample3D gate geometry (`h3_ref_vae.py:354 (encoder_fcn3d)`): 32 channels in and out,
/// `T/H/W = 3/4/4`, both strides 2. The channel count comes from
/// [`weights::DOWNSAMPLE3D`] so the geometry and the weight bag cannot drift.
pub fn downsample3d_spec() -> Downsample3dSpec {
    Downsample3dSpec {
        in_channels: weights::DOWNSAMPLE3D.channels,
        out_channels: weights::DOWNSAMPLE3D.channels,
        t: 3,
        h: 4,
        w: 4,
        time_stride: 2,
        space_stride: 2,
    }
}

/// The EncoderFCN3D gate geometry (`h3_ref_vae.py:465-467 (ENCFCN)`): `ch 32`,
/// `ch_mult [1,2]`, `space_down/time_down [2,1]`, one resblock per level,
/// `3 -> z 4`, `T/H/W = 3/4/4`. Everything sized comes from [`weights::ENCFCN`].
pub fn encfcn_spec() -> EncfcnSpec {
    encfcn_spec_for(&weights::ENCFCN)
}

/// The same spec for an arbitrary config (P4.3-f adds [`weights::ENCHEAD`], whose
/// `z_channels` is the MOMENTS width). The gate geometry is `T/H/W = 3/4/4` for
/// both -- the reduced sizes are what shrink, not the layout.
pub fn encfcn_spec_for(cfg: &weights::EncfcnCfg) -> EncfcnSpec {
    EncfcnSpec {
        ch: cfg.ch,
        ch_mult: cfg.ch_mult.to_vec(),
        space_down: cfg.space_down.to_vec(),
        time_down: cfg.time_down.to_vec(),
        num_res_blocks: cfg.num_res_blocks,
        in_channels: cfg.in_channels,
        z_channels: cfg.z_channels,
        t: 3,
        h: 4,
        w: 4,
        num_groups: cfg.num_groups,
        eps: cfg.eps,
    }
}

/// Which condition inserts a Downsample3D after a level's ResnetBlock3D stack
/// (`minimax_h3_vae_cnn.cpp:253-258`, `:311`; twin `h3_ref_vae.py:299-301 (encoder_fcn3d)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DownsampleCondition {
    /// The baseline: `space_down[i] * time_down[i] > 1`. A level whose temporal
    /// stride alone is 2 therefore DOES get a Downsample3D.
    Product,
    /// The documented defect: only the spatial factor is consulted, dropping
    /// `time_down`. Indistinguishable on a geometry whose temporal strides are
    /// all covered by the spatial ones (the gate's own configuration is such a
    /// geometry -- see the module test); it diverges as soon as a level has
    /// `time_down > 1, space_down == 1`. Pushed through the same code path by
    /// `--mutation encfcn-space-only-condition`.
    SpaceOnly,
}

impl DownsampleCondition {
    /// Does level `level` get a Downsample3D?
    pub fn inserts(self, space_down: usize, time_down: usize) -> bool {
        match self {
            Self::Product => space_down * time_down > 1,
            Self::SpaceOnly => space_down > 1,
        }
    }
}

/// The reduced-dim EncoderFCN3D gate geometry (`h3_ref_vae.py:465-467 (ENCFCN)`).
#[derive(Clone, Debug, PartialEq)]
pub struct EncfcnSpec {
    /// Base channel count (`ch`).
    pub ch: usize,
    /// Per-level channel multipliers.
    pub ch_mult: Vec<usize>,
    /// Per-level spatial downsample factors.
    pub space_down: Vec<usize>,
    /// Per-level temporal downsample factors.
    pub time_down: Vec<usize>,
    /// ResnetBlock3D repeats per level.
    pub num_res_blocks: usize,
    /// Input channels.
    pub in_channels: usize,
    /// Latent channels (`z_channels`).
    pub z_channels: usize,
    /// Input time extent.
    pub t: usize,
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// GroupNorm groups.
    pub num_groups: usize,
    /// `eps`.
    pub eps: f64,
}

impl EncfcnSpec {
    /// The number of levels.
    pub fn levels(&self) -> usize {
        self.ch_mult.len()
    }

    /// `block_mid[i] = ch * ch_mult[i]` (`minimax_h3_vae_cnn.cpp:269-270`).
    pub fn block_mid(&self) -> Vec<usize> {
        self.ch_mult.iter().map(|m| self.ch * m).collect()
    }

    /// `block_in[0] = block_mid[0]`, `block_in[i>0] = block_mid[i-1]`
    /// (`:271-273`).
    pub fn block_in(&self) -> Vec<usize> {
        let mid = self.block_mid();
        let mut out = vec![mid[0]];
        out.extend_from_slice(&mid[..mid.len() - 1]);
        out
    }
}

/// What [`encoder_fcn3d`] returns about the latent it produced
/// (`minimax_h3_vae_cnn.cpp:346-350`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncfcnShape {
    /// Output channels (`z_channels`).
    pub channels: usize,
    /// Output time extent.
    pub t: usize,
    /// Output height.
    pub h: usize,
    /// Output width.
    pub w: usize,
}

/// How the whole encoder runs. The baseline is [`EncfcnOptions::baseline`]; every
/// other field combination is a documented, constructively-failing mutation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncfcnOptions {
    /// The downsample-insertion condition.
    pub condition: DownsampleCondition,
    /// Temporal padding for every convolution in the level loop.
    pub temporal_pad: TemporalPad,
    /// GroupNorm scope for every ResnetBlock3D.
    pub group_norm_scope: GroupNormScope,
    /// Pre-pad mode for every Downsample3D.
    pub downsample_pad: DownsamplePad,
}

impl EncfcnOptions {
    /// The baseline: product condition, causal pad, cross-time statistics,
    /// asymmetric pre-pad.
    pub fn baseline() -> Self {
        Self {
            condition: DownsampleCondition::Product,
            temporal_pad: TemporalPad::Causal,
            group_norm_scope: GroupNormScope::CrossTime,
            downsample_pad: DownsamplePad::Asymmetric,
        }
    }

    /// The options the SHIPPED video VAE uses: the baseline with the GroupNorm
    /// statistics taken PER FRAME (`use_t_isolated_gn: true`; see
    /// [`GroupNormScope::PerFrame`] for the source lines). The other three fields
    /// are unchanged -- the checkpoint's config only turns on the isolated norm.
    pub fn shipped() -> Self {
        Self {
            group_norm_scope: GroupNormScope::PerFrame,
            ..Self::baseline()
        }
    }
}

/// EncoderFCN3D (`minimax_h3_vae_cnn.cpp:259-349`; twin `h3_ref_vae.py:298-368 (encoder_fcn3d)`).
///
/// `conv_in -> per level [N x ResnetBlock3D, then an optional Downsample3D or a
/// 1x1x1 channel-matching conv] -> GroupNorm -> SiLU -> conv_out`. The channel
/// plan is `block_mid[i] = ch * ch_mult[i]` and `block_in[i>0] = block_mid[i-1]`
/// (`:269-273`); a level gets a Downsample3D when
/// `space_down[i] * time_down[i] > 1`, else a 1x1x1 conv only when its output
/// channel count still differs, else nothing at all (`:311-333`).
pub fn encoder_fcn3d(
    x: &[f32],
    spec: &EncfcnSpec,
    bag: &TensorBag,
    options: EncfcnOptions,
) -> Result<(Vec<f32>, EncfcnShape), String> {
    let levels = spec.levels();
    if levels == 0 {
        return Err("encoder_fcn3d: ch_mult must not be empty".to_string());
    }
    if spec.space_down.len() != levels || spec.time_down.len() != levels {
        return Err(format!(
            "encoder_fcn3d: space_down/time_down must match ch_mult ({} levels)",
            levels
        ));
    }
    let expected = spec.in_channels * spec.t * spec.h * spec.w;
    if x.len() != expected {
        return Err(format!(
            "encoder_fcn3d: input has {} elements, expected [C,T,H,W] = {}*{}*{}*{} = {}",
            x.len(),
            spec.in_channels,
            spec.t,
            spec.h,
            spec.w,
            expected
        ));
    }

    let block_mid = spec.block_mid();
    let block_in = spec.block_in();
    let tensor = |name: &str| -> Result<&[f32], String> { bag.get(name).map(|t| t.data()) };

    let (mut t, mut h, mut w) = (spec.t, spec.h, spec.w);
    let mut hbuf = conv3d(
        x,
        &Conv3dSpec::resnet3d(spec.in_channels, block_in[0], t, h, w),
        tensor("conv_in.weight")?,
        Some(tensor("conv_in.bias")?),
        options.temporal_pad,
    )?;
    let mut channels = block_in[0];

    for level in 0..levels {
        for b in 0..spec.num_res_blocks {
            let block = Resnet3dGeometry {
                in_channels: if b == 0 {
                    block_in[level]
                } else {
                    block_mid[level]
                },
                out_channels: block_mid[level],
                t,
                h,
                w,
                num_groups: spec.num_groups,
                eps: spec.eps,
            };
            let prefix = format!("down.{level}.block.{b}");
            hbuf = resnet_block3d(
                &hbuf,
                &block,
                bag,
                &prefix,
                Resnet3dOptions {
                    temporal_pad: options.temporal_pad,
                    group_norm_scope: options.group_norm_scope,
                    ..Resnet3dOptions::baseline()
                },
            )?;
            channels = block.out_channels;
        }

        let (sd, td) = (spec.space_down[level], spec.time_down[level]);
        let prefix = format!("down.{level}.downsample");
        if options.condition.inserts(sd, td) {
            let down = Downsample3dSpec {
                in_channels: channels,
                out_channels: block_mid[level],
                t,
                h,
                w,
                time_stride: td,
                space_stride: sd,
            };
            hbuf = downsample3d(
                &hbuf,
                &down,
                tensor(&format!("{prefix}.conv.weight"))?,
                Some(tensor(&format!("{prefix}.conv.bias"))?),
                options.downsample_pad,
            )?;
            // The causal temporal pad means T shrinks by the stride like H and W do.
            let (out_t, out_h, out_w) = down.output_extent();
            t = out_t;
            h = out_h;
            w = out_w;
            channels = down.out_channels;
        } else if block_mid[level] != channels {
            // A 1x1x1 conv with no padding: the causal path is a no-op at pad 0.
            hbuf = conv3d(
                &hbuf,
                &Conv3dSpec::shortcut1x1(channels, block_mid[level], t, h, w),
                tensor(&format!("{prefix}.weight"))?,
                Some(tensor(&format!("{prefix}.bias"))?),
                options.temporal_pad,
            )?;
            channels = block_mid[level];
        }
    }

    group_norm3d(
        &mut hbuf,
        &GroupNorm3dSpec {
            channels,
            t,
            h,
            w,
            num_groups: spec.num_groups,
            eps: spec.eps,
        },
        tensor("norm_out.weight")?,
        tensor("norm_out.bias")?,
        options.group_norm_scope,
    )?;
    silu(&mut hbuf);
    hbuf = conv3d(
        &hbuf,
        &Conv3dSpec::resnet3d(channels, spec.z_channels, t, h, w),
        tensor("conv_out.weight")?,
        Some(tensor("conv_out.bias")?),
        options.temporal_pad,
    )?;

    Ok((
        hbuf,
        EncfcnShape {
            channels: spec.z_channels,
            t,
            h,
            w,
        },
    ))
}

/// How the encode head finishes. The baseline is [`HeadOptions::baseline`]; every
/// other field combination is a documented, constructively-failing mutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadOptions {
    /// Take the LOGVAR half (the SECOND) instead of the mean
    /// (`vae_module.py:12`). The mutation a port that reads the wrong half makes.
    pub take_logvar_half: bool,
    /// Return the whole `2 * z_channels` moments instead of the mean half -- the
    /// small head the vendored upstream C++ baseline has
    /// (`minimax_h3_vae_cnn.cpp:339-341`).
    pub keep_moments: bool,
}

impl HeadOptions {
    /// The reference: the mean half.
    pub fn baseline() -> Self {
        Self {
            take_logvar_half: false,
            keep_moments: false,
        }
    }
}

/// The whole video-VAE ENCODE HEAD
/// (`MiniMaxH3VideoVaeEncodeToLatent`, `minimax_h3_vae_loader.cpp:299-349`;
/// twin `h3_ref_vae.py::video_vae_encode_to_latent`).
///
/// [`encoder_fcn3d`] stops at `conv_out`. The SHIPPED VAE builds that encoder with
/// `double_z=True` (`klvae.py:1158`), so `conv_out` emits `2 * z_channels`
/// (`vae_cnn.py:272-278`) -- the mean and the logvar -- `quant_conv`, a
/// `Conv3d(2z -> 2z, 1x1x1)` (`klvae.py:1175`; the manifest's `[48,48,1,1,1]`),
/// mixes those channels, and the latent the DiT is conditioned on is the
/// DISTRIBUTION MEAN: the FIRST half along the channel dim (`vae_module.py:12`:
/// `mean, logvar = torch.chunk(parameters, 2, dim=1)`). A sample would make one
/// reference image condition differently on every run, which is why upstream takes
/// the mean (`minimax_h3.h:817-820`).
///
/// `spec.z_channels` is therefore the MOMENTS width, not the latent width: the
/// real checkpoint is `conv_out -> 48` with a 24-channel latent
/// (`vae/manifest.rs:467-468`, `:583-584`), which is why
/// [`crate::vae::weights::VIDEO_VAE_ENCODER_SHIPPED`] carries 48. `quant_conv` is
/// applied only when the bag carries it, mirroring upstream's
/// `weights.Has("quant_conv.weight")` guard (`:324`).
///
/// The returned shape is at the LATENT width (`channels == z_channels / 2`), or at
/// the moments width under [`HeadOptions::keep_moments`].
pub fn video_vae_encode_to_latent(
    x: &[f32],
    spec: &EncfcnSpec,
    bag: &TensorBag,
    options: EncfcnOptions,
) -> Result<(Vec<f32>, EncfcnShape), String> {
    video_vae_encode_to_latent_with(x, spec, bag, options, HeadOptions::baseline())
}

/// [`video_vae_encode_to_latent`] with the head's mutation knobs exposed.
pub fn video_vae_encode_to_latent_with(
    x: &[f32],
    spec: &EncfcnSpec,
    bag: &TensorBag,
    options: EncfcnOptions,
    head: HeadOptions,
) -> Result<(Vec<f32>, EncfcnShape), String> {
    let (moments, mut shape) = encoder_fcn3d(x, spec, bag, options)?;
    let two_z = spec.z_channels;
    if !two_z.is_multiple_of(2) {
        return Err(format!(
            "video_vae_encode_to_latent: z_channels must be even (it carries mean|logvar), got {two_z}"
        ));
    }
    let latent_ch = two_z / 2;
    let per_channel = shape.t * shape.h * shape.w;
    let expected = two_z * per_channel;
    if moments.len() != expected {
        return Err(format!(
            "video_vae_encode_to_latent: encoder output is not [2 * z_channels, T, H, W] \
             ({} elements, want {expected})",
            moments.len()
        ));
    }
    // `quant_conv` is the ENCODER-side twin of `seam::post_quant_conv` and shares
    // its contraction (`minimax_h3_vae_loader.cpp:322-342`); reuse it rather than
    // write the same 1x1x1 mix twice.
    let mixed = match bag.get("quant_conv.weight") {
        Ok(weight) => {
            let bias = bag.get("quant_conv.bias").map_err(|error| {
                format!("video_vae_encode_to_latent: quant_conv.weight without bias: {error}")
            })?;
            crate::vae::seam::post_quant_conv(
                weight.data(),
                bias.data(),
                &moments,
                two_z,
                per_channel,
            )
            .map_err(|error| format!("video_vae_encode_to_latent: {error}"))?
        }
        Err(_) => moments,
    };
    if head.keep_moments {
        return Ok((mixed, shape));
    }
    // `DiagonalGaussianDistribution.mean == the first half of the moments`
    // (`:344-346`). The half is a CHANNEL half, so the element offset is
    // `latent_ch * per_channel` -- not `latent_ch`.
    let start = if head.take_logvar_half {
        latent_ch * per_channel
    } else {
        0
    };
    let latent = mixed[start..start + latent_ch * per_channel].to_vec();
    shape.channels = latent_ch;
    Ok((latent, shape))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `_property_resnet3d_causality` bare convolution
    /// (`scripts/mxh3/cases.py:4163-4169 (B4_L1_CASES)`): a `[1, 2, 4]` kernel at pad 1, and
    /// two inputs that differ only in the LAST frame. The first two outputs must
    /// be bit-identical and the third must differ.
    #[test]
    fn temporal_padding_is_causal_on_the_bare_convolution() {
        let weight = [1.0f32, 2.0, 4.0];
        let spec = Conv3dSpec {
            in_channels: 1,
            out_channels: 1,
            t: 3,
            h: 1,
            w: 1,
            kernel_t: 3,
            kernel_h: 1,
            kernel_w: 1,
            pad_t: 1,
            pad_h: 0,
            pad_w: 0,
            stride_t: 1,
            stride_h: 1,
            stride_w: 1,
        };
        let a = [1.0f32, 0.0, 0.0];
        let b = [1.0f32, 0.0, 9.0];
        let ca = causal_conv3d(&a, &spec, &weight, None).expect("causal conv a");
        let cb = causal_conv3d(&b, &spec, &weight, None).expect("causal conv b");
        assert_eq!(ca.len(), 3, "causal padding keeps the three frames");
        assert_eq!(
            ca[0].to_bits(),
            cb[0].to_bits(),
            "frame 0 must not see frame 2"
        );
        assert_eq!(
            ca[1].to_bits(),
            cb[1].to_bits(),
            "frame 1 must not see frame 2"
        );
        assert_ne!(ca[2].to_bits(), cb[2].to_bits(), "frame 2 must see frame 2");
        // The concrete values the twin property prints.
        assert_eq!(ca, vec![4.0, 2.0, 1.0]);
        assert_eq!(cb, vec![4.0, 2.0, 37.0]);

        // The documented mutation: symmetric padding keeps the shape but shifts
        // every window one frame later, so frame 1 -- which causally cannot see
        // frame 2 -- now does.
        let sa = conv3d(&a, &spec, &weight, None, TemporalPad::Symmetric).expect("symmetric a");
        let sb = conv3d(&b, &spec, &weight, None, TemporalPad::Symmetric).expect("symmetric b");
        assert_eq!(sa.len(), ca.len(), "the mutation must not change the shape");
        assert_ne!(sa, ca, "symmetric padding must move the baseline output");
        assert_eq!(sa, vec![2.0, 1.0, 0.0]);
        assert_eq!(sb, vec![2.0, 37.0, 18.0]);
        assert_ne!(
            sa[1].to_bits(),
            sb[1].to_bits(),
            "symmetric padding lets frame 1 see frame 2"
        );
    }

    #[test]
    fn reflect_index_mirrors_without_repeating_the_edge() {
        // `[a b c] -> b a b c b` (minimax_h3_vae_cnn.cpp:29-30).
        let size = 3;
        let expected = [-1, 3, -2, 4, -3, 5];
        for index in expected {
            let got = reflect_index(index, size);
            assert!(
                (0..size).contains(&got),
                "reflect_index({index}, {size}) = {got} is out of range"
            );
        }
        assert_eq!(reflect_index(-1, 3), 1);
        assert_eq!(reflect_index(-2, 3), 2);
        assert_eq!(reflect_index(3, 3), 1);
        assert_eq!(reflect_index(4, 3), 0);
        // abs-mirror over the reachable window.
        for index in -2..=4 {
            let mirrored = reflect_index(index, size);
            let from_end = reflect_index(index + 2 * (size - 1), size);
            assert_eq!(mirrored, from_end, "index {index} is not an abs mirror");
        }
        assert_eq!(reflect_index(-7, 1), 0, "size 1 reflects to 0");
        assert_eq!(reflect_index(7, 1), 0, "size 1 reflects to 0");
    }

    #[test]
    fn group_norm_statistics_span_time() {
        let geometry = resnet3d_geometry();
        let spec = geometry.group_norm();
        let channels = spec.channels;
        let spatial = spec.spatial();
        let weight = vec![1.0f32; channels];
        let bias = vec![0.0f32; channels];
        let mut base = (0..channels * spatial)
            .map(|i| (i as f32) * 1e-3 - 0.5)
            .collect::<Vec<f32>>();
        let mut perturbed = base.clone();
        // Shift the LAST frame of every channel.
        let frame = spec.h * spec.w;
        for c in 0..channels {
            for j in 0..frame {
                perturbed[c * spatial + (spec.t - 1) * frame + j] += 5.0;
            }
        }
        group_norm3d(&mut base, &spec, &weight, &bias, GroupNormScope::CrossTime).expect("norm");
        group_norm3d(
            &mut perturbed,
            &spec,
            &weight,
            &bias,
            GroupNormScope::CrossTime,
        )
        .expect("norm");

        // Cross-time statistics: EVERY frame moves, because the mean and
        // variance are shared. That is what the golden pins.
        let mut per_frame_max = vec![0.0f32; spec.t];
        for (t, frame_max) in per_frame_max.iter_mut().enumerate() {
            for c in 0..channels {
                for j in 0..frame {
                    let index = c * spatial + t * frame + j;
                    let delta = (perturbed[index] - base[index]).abs();
                    *frame_max = frame_max.max(delta);
                }
            }
        }
        for (t, delta) in per_frame_max.iter().enumerate() {
            assert!(
                *delta > 0.0,
                "frame {t} did not move: cross-time statistics"
            );
        }

        // The documented mutation normalises each frame alone, so the perturbed
        // frame still moves but the OTHER frames do not: same shape, different
        // numbers, which is why the golden must catch it.
        let mut per_frame_base = (0..channels * spatial)
            .map(|i| (i as f32) * 1e-3 - 0.5)
            .collect::<Vec<f32>>();
        let mut per_frame_perturbed = per_frame_base.clone();
        for c in 0..channels {
            for j in 0..frame {
                per_frame_perturbed[c * spatial + (spec.t - 1) * frame + j] += 5.0;
            }
        }
        group_norm3d(
            &mut per_frame_base,
            &spec,
            &weight,
            &bias,
            GroupNormScope::PerFrame,
        )
        .expect("norm");
        group_norm3d(
            &mut per_frame_perturbed,
            &spec,
            &weight,
            &bias,
            GroupNormScope::PerFrame,
        )
        .expect("norm");
        // Frames 0..t-1 of EVERY channel, i.e. exactly the frames not touched.
        let early_moved = (0..channels).any(|c| {
            (0..(spec.t - 1) * frame).any(|j| {
                per_frame_base[c * spatial + j].to_bits()
                    != per_frame_perturbed[c * spatial + j].to_bits()
            })
        });
        assert!(
            !early_moved,
            "per-frame statistics must leave the untouched frames alone"
        );
        let differs = per_frame_base
            .iter()
            .zip(base.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits());
        assert!(differs, "per-frame statistics must differ from cross-time");
    }

    #[test]
    fn the_shortcut_carries_the_channel_change() {
        let geometry = resnet3d_geometry();
        assert_ne!(
            geometry.in_channels, geometry.out_channels,
            "this gate uses the 1x1x1 shortcut precisely because the channels differ"
        );
        let bag = weights::resnet3d_bag().expect("bag");
        let input =
            crate::h3rand::h3_rand_f32("resnet3d.input", geometry.in_channels * geometry.spatial());
        let baseline = resnet_block3d(&input, &geometry, &bag, "", Resnet3dOptions::baseline())
            .expect("baseline");
        let mut no_shortcut = Resnet3dOptions::baseline();
        no_shortcut.shortcut = Shortcut::None;
        let dropped =
            resnet_block3d(&input, &geometry, &bag, "", no_shortcut).expect("no shortcut");
        assert_eq!(baseline.len(), dropped.len());
        let moved = baseline
            .iter()
            .zip(dropped.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(moved > 0, "dropping the shortcut must move the output");
    }

    // -----------------------------------------------------------------------
    // P3.3-e: Downsample3D's asymmetric pre-pad
    // -----------------------------------------------------------------------

    fn downsample3d_input(spec: &Downsample3dSpec) -> Vec<f32> {
        crate::h3rand::h3_rand_f32("down3d.input", spec.in_channels * spec.t * spec.h * spec.w)
    }

    /// The three `out_*` scalars the case pins are exactly
    /// `minimax_h3_vae_cnn.cpp:322-325` (`cases.py:4193-4195 (B4_L1_CASES)`).
    #[test]
    fn downsample3d_extent_matches_the_baseline_formula() {
        let spec = downsample3d_spec();
        assert_eq!(spec.output_extent(), (2, 2, 2));
        // h = 5 is the geometry where ignoring the pre-pad is arithmetically
        // visible: the baseline gets (5+1-3)/2+1 = 2, a no-pre-pad variant would
        // get (5+2-3)/2+1 = 3. Both reachable, and they differ.
        let taller = Downsample3dSpec { h: 5, ..spec };
        assert_eq!(taller.output_extent(), (2, 2, 2));
        assert_eq!((taller.h + 2 - 3) / 2 + 1, 3);
        assert_eq!(taller.padded_extent(DownsamplePad::Asymmetric), (6, 5));
        assert_eq!(taller.padded_extent(DownsamplePad::Symmetric), (7, 6));
    }

    /// The pre-pad is load bearing in BOTH directions: the symmetric defect
    /// changes the numbers without changing the shape.
    #[test]
    fn downsample3d_symmetric_pad_moves_the_numbers_not_the_shape() {
        let spec = downsample3d_spec();
        let bag = weights::downsample3d_bag().expect("bag");
        let weight = bag.get("conv.weight").expect("weight").data();
        let bias = bag.get("conv.bias").expect("bias").data();
        let input = downsample3d_input(&spec);
        let baseline = downsample3d(&input, &spec, weight, Some(bias), DownsamplePad::Asymmetric)
            .expect("baseline");
        let symmetric = downsample3d(&input, &spec, weight, Some(bias), DownsamplePad::Symmetric)
            .expect("symmetric");
        let extent = spec.output_extent();
        assert_eq!(
            baseline.len(),
            spec.out_channels * extent.0 * extent.1 * extent.2
        );
        assert_eq!(
            baseline.len(),
            symmetric.len(),
            "the symmetric counterfactual must keep the output SHAPE"
        );
        let worst = baseline
            .iter()
            .zip(symmetric.iter())
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0f64, f64::max);
        // The twin property measured 3.93 on this geometry (`cases.py:4224 (B4_L1_CASES)`).
        assert!(
            worst > 1e-3,
            "the asymmetric pre-pad must be distinguishable, worst={worst:e}"
        );
    }

    /// The added right/bottom edge is REFLECTED, not zero padded and not the
    /// edge duplicated: the baseline maps row `hi < h` to itself and row `h` to
    /// `h - 2` (`minimax_h3_vae_cnn.cpp:216-219`).
    #[test]
    fn downsample3d_prepad_edge_is_reflected() {
        assert_eq!(reflect_index(4, 4), 2);
        assert_eq!(reflect_index(5, 4), 1);
        assert_eq!(reflect_index(-1, 4), 1);
        let spec = downsample3d_spec();
        assert_eq!(spec.padded_extent(DownsamplePad::Asymmetric), (5, 5));
        // space_stride 1 is the no-pre-pad arm: `:213` only pads at stride 2.
        let stride1 = Downsample3dSpec {
            space_stride: 1,
            ..spec
        };
        assert_eq!(stride1.padded_extent(DownsamplePad::Asymmetric), (4, 4));
        // At stride 1 there is no pre-pad, so the recorded formula over-reports
        // H and W by one (E15). The gate and every shipped level use stride 2 or
        // no downsample at all, so the two agree wherever it matters.
        assert_eq!(stride1.output_extent(), (2, 3, 3));
        assert_eq!(stride1.tensor_extent(DownsamplePad::Asymmetric), (2, 2, 2));
        assert_eq!(
            spec.output_extent(),
            spec.tensor_extent(DownsamplePad::Asymmetric)
        );
    }

    // -----------------------------------------------------------------------
    // P3.3-f: the EncoderFCN3D level loop
    // -----------------------------------------------------------------------

    fn encfcn_input(spec: &EncfcnSpec) -> Vec<f32> {
        crate::h3rand::h3_rand_f32("encfcn.input", spec.in_channels * spec.t * spec.h * spec.w)
    }

    /// The head's own input stream (`cases.py::_producer_encoder_head`).
    fn encfcn_input_for(spec: &EncfcnSpec) -> Vec<f32> {
        crate::h3rand::h3_rand_f32("enchead.input", spec.in_channels * spec.t * spec.h * spec.w)
    }

    /// A copy of `bag` whose `quant_conv` rows are rewritten by `row`: `None`
    /// leaves a row exactly as it is, `Some((weight_scale, bias_delta))` scales the
    /// row's weights and adds to its bias. That lets a test blank or perturb the
    /// MEAN and LOGVAR output halves independently while the other half stays
    /// byte-identical.
    fn rebuild_with_quant_conv(
        bag: &TensorBag,
        two_z: usize,
        row: impl Fn(usize) -> Option<(f32, f32)>,
    ) -> TensorBag {
        let mut out = TensorBag::new();
        for key in bag.keys() {
            let tensor = bag.get(key).expect("key");
            let mut data = tensor.data().to_vec();
            match key {
                "quant_conv.weight" => {
                    // The kernel is [2z, 2z, 1, 1, 1], so output row `o` is the
                    // contiguous `data[o * two_z..(o + 1) * two_z]`.
                    for (o, kernel_row) in data.chunks_mut(two_z).enumerate() {
                        if let Some((scale, _)) = row(o) {
                            for value in kernel_row.iter_mut() {
                                *value *= scale;
                            }
                        }
                    }
                }
                "quant_conv.bias" => {
                    for (o, value) in data.iter_mut().enumerate() {
                        if let Some((_, delta)) = row(o) {
                            *value += delta;
                        }
                    }
                }
                _ => {}
            }
            out.insert(key, tensor.shape(), data).expect("insert");
        }
        out
    }

    /// The channel plan is structural, not numerical: `block_mid` / `block_in`
    /// are what `_structure_encfcn` (h3_ref_vae.py:531-554 (_structure_encfcn)) checks against the
    /// python-side expansion.
    #[test]
    fn encfcn_channel_plan_matches_the_baseline_expansion() {
        let spec = encfcn_spec();
        assert_eq!(spec.levels(), 2);
        assert_eq!(spec.block_mid(), vec![32, 64]);
        assert_eq!(spec.block_in(), vec![32, 32]);
        // level 0: space 2 * time 2 > 1 -> Downsample3D; level 1: 1 * 1 == 1 and
        // block_mid[1] (64) != channels (32) -> the 1x1x1 channel-matching conv.
        assert!(DownsampleCondition::Product.inserts(2, 2));
        assert!(!DownsampleCondition::Product.inserts(1, 1));
        assert_ne!(spec.block_mid()[1], spec.block_mid()[0]);
    }

    /// The gate's shape: one spatial+temporal downsample at level 0 leaves
    /// `t = h = w = 2`, and the output is `z_channels = 4` wide.
    #[test]
    fn encfcn_output_geometry_matches_the_gate() {
        let spec = encfcn_spec();
        let bag = weights::encfcn_bag().expect("bag");
        let input = encfcn_input(&spec);
        let (out, shape) =
            encoder_fcn3d(&input, &spec, &bag, EncfcnOptions::baseline()).expect("baseline");
        assert_eq!(
            shape,
            EncfcnShape {
                channels: 4,
                t: 2,
                h: 2,
                w: 2
            }
        );
        assert_eq!(out.len(), 4 * 2 * 2 * 2);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    /// The head's three constructive clauses, all on the reduced gate geometry:
    /// the mean is the FIRST half of the mixed moments, the LOGVAR half is exactly
    /// the second, and only the mean rows of `quant_conv` reach the latent.
    #[test]
    fn encode_head_takes_the_mean_half_and_can_be_mutated() {
        let spec = encfcn_spec_for(&weights::ENCHEAD);
        let bag = weights::enchead_bag().expect("head bag");
        let input = encfcn_input_for(&spec);
        let baseline = EncfcnOptions::baseline();
        let (mean, shape) =
            video_vae_encode_to_latent(&input, &spec, &bag, baseline).expect("baseline head");
        let latent_ch = spec.z_channels / 2;
        assert_eq!(shape.channels, latent_ch);
        assert_eq!(mean.len(), latent_ch * shape.t * shape.h * shape.w);

        // The wrong half: same width, different values.
        let (logvar, logvar_shape) = video_vae_encode_to_latent_with(
            &input,
            &spec,
            &bag,
            baseline,
            HeadOptions {
                take_logvar_half: true,
                ..HeadOptions::baseline()
            },
        )
        .expect("logvar half");
        assert_eq!(logvar_shape, shape);
        assert_eq!(logvar.len(), mean.len());
        assert_ne!(logvar, mean, "the two halves must be distinguishable");

        // The moments themselves: the mean IS the first half and the logvar IS the
        // second -- `vae_module.py:12`, `minimax_h3_vae_loader.cpp:344-346`.
        let (moments, moments_shape) = video_vae_encode_to_latent_with(
            &input,
            &spec,
            &bag,
            baseline,
            HeadOptions {
                keep_moments: true,
                ..HeadOptions::baseline()
            },
        )
        .expect("moments");
        assert_eq!(moments.len(), 2 * mean.len());
        assert_eq!(moments_shape.channels, spec.z_channels);
        assert_eq!(&moments[..mean.len()], &mean[..]);
        assert_eq!(&moments[mean.len()..], &logvar[..]);

        // Only `quant_conv`'s MEAN output rows reach the latent: blanking the
        // logvar rows must leave the baseline bit-identical, and perturbing the
        // mean rows must move it. Same construction as the twin's
        // `_property_encoder_head_emits_the_mean_half`.
        let per_channel = shape.t * shape.h * shape.w;
        let blanked = rebuild_with_quant_conv(&bag, spec.z_channels, |row| {
            if row >= latent_ch {
                Some((0.0, 0.0))
            } else {
                None
            }
        });
        let (unchanged, _) = video_vae_encode_to_latent(&input, &spec, &blanked, baseline)
            .expect("blanked logvar rows");
        assert_eq!(unchanged, mean, "the logvar rows must not reach the latent");

        let perturbed = rebuild_with_quant_conv(&bag, spec.z_channels, |row| {
            if row >= latent_ch {
                None
            } else {
                Some((1.0, 0.25))
            }
        });
        let (moved, _) = video_vae_encode_to_latent(&input, &spec, &perturbed, baseline)
            .expect("perturbed mean rows");
        assert_ne!(moved, mean, "the mean rows must be load bearing");
        assert_eq!(moved.len(), per_channel * latent_ch);
    }

    /// P4.3-g, clause 1: the shipped scope is per-frame, and at more than one frame
    /// the two scopes REALLY differ -- otherwise the new case would not pin it.
    #[test]
    fn shipped_scope_is_per_frame_and_the_two_scopes_are_distinguishable() {
        assert_eq!(
            EncfcnOptions::shipped().group_norm_scope,
            GroupNormScope::PerFrame
        );
        // The shipped options differ from the baseline in the scope ONLY.
        assert_eq!(
            EncfcnOptions::shipped(),
            EncfcnOptions {
                group_norm_scope: GroupNormScope::PerFrame,
                ..EncfcnOptions::baseline()
            }
        );
        let spec = encfcn_spec();
        let bag = weights::encfcn_bag().expect("bag");
        let input = encfcn_input(&spec);
        let (cross, _) = encoder_fcn3d(&input, &spec, &bag, EncfcnOptions::baseline())
            .expect("cross-time baseline");
        let (per_frame, _) =
            encoder_fcn3d(&input, &spec, &bag, EncfcnOptions::shipped()).expect("shipped scope");
        let moved = cross
            .iter()
            .zip(per_frame.iter())
            .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs() as f64));
        assert!(
            moved > 1.0e-4,
            "per-frame vs cross-time must clear the gate at T={}, moved={moved:e}",
            spec.t
        );
    }

    /// P4.3-g, clause 2: with ONE frame the two scopes are the SAME statistics, so
    /// they must agree BIT FOR BIT. That is the invariant that makes the scope a
    /// time-split rather than a different normalisation, and it is what the twin's
    /// `_property_encoder_isolated_gn_scope_is_discriminating` asserts too.
    #[test]
    fn per_frame_group_norm_equals_cross_time_at_one_frame() {
        let channels = 8;
        let spec = GroupNorm3dSpec {
            channels,
            t: 1,
            h: 3,
            w: 2,
            num_groups: 4,
            eps: 1e-6,
        };
        let weight: Vec<f32> = (0..channels).map(|i| 0.5 + i as f32 * 0.125).collect();
        let bias: Vec<f32> = (0..channels).map(|i| -0.25 + i as f32 * 0.0625).collect();
        let x: Vec<f32> = (0..channels * spec.spatial())
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1875)
            .collect();
        let mut cross = x.clone();
        let mut per_frame = x;
        group_norm3d(&mut cross, &spec, &weight, &bias, GroupNormScope::CrossTime)
            .expect("cross-time");
        group_norm3d(
            &mut per_frame,
            &spec,
            &weight,
            &bias,
            GroupNormScope::PerFrame,
        )
        .expect("per-frame");
        assert_eq!(
            cross, per_frame,
            "one frame cannot tell the two scopes apart (norm.py:32-38)"
        );
    }

    /// The SHIPPED encoder's `z_channels` is the MOMENTS width, so the graph's
    /// `conv_out` is the manifest's `[48, 1024, 3, 3, 3]`
    /// (`vae/manifest.rs:467-468`) and the latent it yields is 24 wide.
    #[test]
    fn encode_head_halves_the_moments_at_the_shipped_width() {
        let cfg = weights::VIDEO_VAE_ENCODER_SHIPPED;
        assert_eq!(cfg.z_channels, 48);
        assert_eq!(cfg.z_channels / 2, 24);
        let bag = weights::encfcn_bag_for(&cfg).expect("shipped encoder bag");
        assert_eq!(
            bag.get("conv_out.weight").expect("conv_out.weight").shape(),
            &[48, 1024, 3, 3, 3]
        );
        assert_eq!(
            bag.get("conv_out.bias").expect("conv_out.bias").shape(),
            &[48]
        );
        // The level-loop bag has no quant_conv (the `l2.video_vae.encoder_fcn3d`
        // graph never reads it); the head's does, at the manifest's [48,48,1,1,1].
        assert!(!bag.contains("quant_conv.weight"));
        let head = weights::enchead_bag().expect("head bag");
        assert_eq!(
            head.get("quant_conv.weight").expect("quant_conv").shape(),
            &[8, 8, 1, 1, 1]
        );
        assert_eq!(
            head.get("quant_conv.bias")
                .expect("quant_conv bias")
                .shape(),
            &[8]
        );
    }

    /// `time_down` is load bearing, but NOT on the gate's own geometry: with
    /// `space_down = [2, 1]` and `time_down = [2, 1]` every level whose temporal
    /// stride is 2 also has a spatial stride of 2, so `space_down > 1` picks the
    /// same levels. That is why the construction plan's proposed mutation is a
    /// weak one here (recorded as erratum E15) -- the condition needs its own
    /// discriminating geometry, which this test supplies.
    #[test]
    fn encfcn_downsample_condition_is_discriminated_by_a_temporal_only_level() {
        let gate = encfcn_spec();
        for level in 0..gate.levels() {
            assert_eq!(
                DownsampleCondition::Product.inserts(gate.space_down[level], gate.time_down[level]),
                DownsampleCondition::SpaceOnly
                    .inserts(gate.space_down[level], gate.time_down[level]),
                "the gate geometry cannot separate the two conditions at level {level}"
            );
        }

        // Temporal-only downsample at level 1: space 1, time 2. The baseline
        // inserts a Downsample3D there and T shrinks; dropping `time_down` skips
        // it and T stays. A full forward cannot be run on this geometry with the
        // gate's weight bag (that level would need `down.1.downsample.conv.*`
        // instead of the 1x1x1 `down.1.downsample.*`), so the discrimination is
        // asserted on the predicate and on the shape it implies -- which is
        // exactly what the case's `out_t/out_h/out_w` scalars pin.
        assert!(DownsampleCondition::Product.inserts(1, 2));
        assert!(!DownsampleCondition::SpaceOnly.inserts(1, 2));
        let t = 3usize;
        assert_eq!((t + 2 - 3) / 2 + 1, 2, "the product condition shrinks T");
        assert_eq!(t, 3, "the space-only condition leaves T untouched");
    }

    /// Two shape-preserving mutations that DO move the numbers on the gate
    /// geometry: the temporal pad and the GroupNorm scope.
    #[test]
    fn encfcn_numeric_mutations_move_the_baseline_without_changing_shape() {
        let spec = encfcn_spec();
        let bag = weights::encfcn_bag().expect("bag");
        let input = encfcn_input(&spec);
        let (baseline, shape) =
            encoder_fcn3d(&input, &spec, &bag, EncfcnOptions::baseline()).expect("baseline");

        let mut symmetric = EncfcnOptions::baseline();
        symmetric.temporal_pad = TemporalPad::Symmetric;
        let (pad_out, pad_shape) =
            encoder_fcn3d(&input, &spec, &bag, symmetric).expect("symmetric pad");
        assert_eq!(pad_shape, shape, "the pad mutation must keep the shape");

        let mut per_frame = EncfcnOptions::baseline();
        per_frame.group_norm_scope = GroupNormScope::PerFrame;
        let (norm_out, norm_shape) =
            encoder_fcn3d(&input, &spec, &bag, per_frame).expect("per-frame");
        assert_eq!(norm_shape, shape, "the norm mutation must keep the shape");

        for (label, other) in [
            ("temporal-pad-symmetric", &pad_out),
            ("groupnorm-per-frame", &norm_out),
        ] {
            let worst = baseline
                .iter()
                .zip(other.iter())
                .map(|(a, b)| (a - b).abs() as f64)
                .fold(0.0f64, f64::max);
            assert!(
                worst > 1e-3,
                "{label} must move the numbers, worst={worst:e}"
            );
        }
    }

    /// The pre-pad mode is threaded through the whole encoder, so the
    /// Downsample3D mutation is observable from the EncoderFCN3D gate too.
    #[test]
    fn encfcn_symmetric_downsample_pad_reaches_the_level_loop() {
        let spec = encfcn_spec();
        let bag = weights::encfcn_bag().expect("bag");
        let input = encfcn_input(&spec);
        let (baseline, shape) =
            encoder_fcn3d(&input, &spec, &bag, EncfcnOptions::baseline()).expect("baseline");
        let mut symmetric = EncfcnOptions::baseline();
        symmetric.downsample_pad = DownsamplePad::Symmetric;
        let (other, other_shape) =
            encoder_fcn3d(&input, &spec, &bag, symmetric).expect("symmetric pre-pad");
        assert_eq!(other_shape, shape);
        let worst = baseline
            .iter()
            .zip(other.iter())
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0f64, f64::max);
        assert!(worst > 1e-3, "worst={worst:e}");
    }
}
