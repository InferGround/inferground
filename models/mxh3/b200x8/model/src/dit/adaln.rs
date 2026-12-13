//! AdaLN time embedding (dual form) and projection -- slice P3.2-n.
//!
//! # What this is
//!
//! The timestep side of the DiT: the unpruned fp32 sinusoidal + 2-layer-MLP
//! embedder, the pruned/curve `adaln_t_table` lerp that REPLACES it, and the
//! AdaLN projection whose SiLU is skipped in the curve form because the table
//! rows already carry the activated embedding.
//!
//! Porting baseline: `scripts/mxh3/upstream/cpp/minimax_h3.cpp` --
//! `AdalnProject`/`AdalnChunk` (`:184-220`), `MiniMaxH3SinusoidalTimeEmbed`
//! (`:445-472`), `MiniMaxH3AdalnCurveEmbed` (`:474-497`) and the forward
//! dispatch (`:666-693`). The Python host twin is
//! `scripts/mxh3/h3_ref_dit.py` (`adaln_curve_embed` `:133-157`,
//! `RefAdalnProj` `:447-467`, `RefDiT.embed_timesteps` `:556-560`).
//!
//! # The two rules that must not be "simplified"
//!
//! 1. **`apply_silu = !use_adaln_curves`** (`minimax_h3.cpp:188-190,691-692,
//!    735-736`; comfy `model.py:197,421`). The curve table already holds
//!    `silu(time_embedder(t))`; activating it again is the documented P3.2-n
//!    mutation that the `curve_pruned_dit_reproduces_unpruned` property catches.
//! 2. **Cosine before sine** (`minimax_h3.cpp:457-461`): `t_freq` is
//!    `[cos(args) | sin(args)]`, not the other way round.
//!
//! The curve lerp additionally relies on two clamps (`minimax_h3.cpp:480-487`):
//! the outer `t.clamp(0, 1)` (out-of-range timesteps hold the curve ends) and
//! the `i0` max-clamp to `grid - 2` (t = 1.0 stays on the LAST interval instead
//! of reading `table[grid]`).
//!
//! # Deferred
//!
//! `AdalnProject` casts the activated embedding to the block-stream dtype before
//! the GEMM (`minimax_h3.cpp:200-201`) and its output afterwards (`:204`). That
//! is the C4 bf16 stream policy, slice P3.2-s, and is NOT implemented here: this
//! module is fp32-only. The reference `Lora` argument is likewise P3.2-q/s.

use crate::dit::DitArch;

/// `Silu` (`minimax_h3.cpp:78`): `x / (1 + exp(-x))`.
///
/// ```cpp
/// float Silu(float x) { return x / (1.0f + std::exp(-x)); }
/// ```
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `vt::MatmulBT + optional bias` (`minimax_h3.cpp:85-106`): `y = x @ W^T + b`,
/// with `W` stored `[out_features, in_features]` and `x` row-major
/// `[rows, in_features]`.
///
/// The reference delegates the GEMM to the shared kernel and only names its
/// shape contract; this port fixes the accumulation as a plain sequential dot
/// product. No gated key depends on this function matching a BLAS reduction
/// order -- the only candidate key built from AdaLN arithmetic here is the curve
/// embedding, which has no GEMM -- so the order is documented rather than
/// claimed to be bit-identical to `vt::MatmulBT`.
pub fn linear(
    input: &[f32],
    rows: i64,
    in_features: i64,
    weight: &[f32],
    out_features: i64,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    assert!(rows >= 0, "minimax_h3 linear: rows must be non-negative");
    assert!(
        in_features > 0 && out_features > 0,
        "minimax_h3 linear: weight shape must be positive"
    );
    let rows = rows as usize;
    let in_features = in_features as usize;
    let out_features = out_features as usize;
    assert_eq!(
        weight.len(),
        out_features * in_features,
        "minimax_h3 linear: weight shape does not match input width"
    );
    assert!(
        input.len() >= rows * in_features,
        "minimax_h3 linear: input does not hold rows * in_features elements"
    );
    if let Some(bias) = bias {
        assert_eq!(bias.len(), out_features, "minimax_h3 linear: bias shape");
    }
    let mut out = vec![0.0_f32; rows * out_features];
    for r in 0..rows {
        let x = &input[r * in_features..(r + 1) * in_features];
        let o = &mut out[r * out_features..(r + 1) * out_features];
        for (j, slot) in o.iter_mut().enumerate() {
            let w = &weight[j * in_features..(j + 1) * in_features];
            let mut acc = 0.0_f32;
            for i in 0..in_features {
                acc += x[i] * w[i];
            }
            *slot = match bias {
                Some(bias) => acc + bias[j],
                None => acc,
            };
        }
    }
    out
}

/// The fp32 sinusoid fed to the time-embedder MLP (`minimax_h3.cpp:450-463`).
///
/// ```cpp
///   const int64_t half = params.timestep_input_dim / 2;
///   for (int64_t r = 0; r < m; ++r) {
///     for (int64_t i = 0; i < half; ++i) {
///       const double freq =
///           std::exp(-std::log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
///       const double arg = static_cast<double>(timesteps[r]) * freq;
///       // Cosine values are concatenated BEFORE sine values.
///       t_freq[r * D + i]          = static_cast<float>(std::cos(arg));
///       t_freq[r * D + half + i]   = static_cast<float>(std::sin(arg));
///     }
///   }
/// ```
///
/// The frequency and argument are evaluated in `f64` and only the `cos`/`sin`
/// results are narrowed, exactly as the reference does. (The Python twin
/// `h3_ref_dit.py:546-554 (RefDiT.time_embed)` evaluates the frequencies in `f32`; this port follows
/// the C++ baseline named by the plan. The constructed-curve identity below is
/// internal to this module, so it holds under either choice.)
pub fn sinusoidal_frequencies(arch: &DitArch, timesteps: &[f32]) -> Vec<f32> {
    let half = arch.timestep_input_dim / 2;
    assert!(
        arch.timestep_input_dim > 0 && half > 0,
        "minimax_h3 time embedder: timestep_input_dim must be positive"
    );
    let dim = arch.timestep_input_dim as usize;
    let half = half as usize;
    let mut t_freq = vec![0.0_f32; timesteps.len() * dim];
    for (r, &t) in timesteps.iter().enumerate() {
        for i in 0..half {
            let freq = ((-(10000.0_f64).ln()) * (i as f64) / (half as f64)).exp();
            let arg = (t as f64) * freq;
            t_freq[r * dim + i] = arg.cos() as f32;
            t_freq[r * dim + half + i] = arg.sin() as f32;
        }
    }
    t_freq
}

/// `MiniMaxH3SinusoidalTimeEmbed` (`minimax_h3.cpp:445-472`):
/// `t_freq -> proj_in -> silu -> proj_out`.
pub fn sinusoidal_time_embed(
    arch: &DitArch,
    timesteps: &[f32],
    proj_in_weight: &[f32],
    proj_in_bias: &[f32],
    proj_out_weight: &[f32],
    proj_out_bias: &[f32],
) -> Vec<f32> {
    let rows = timesteps.len() as i64;
    let t_freq = sinusoidal_frequencies(arch, timesteps);
    let mut mid = linear(
        &t_freq,
        rows,
        arch.timestep_input_dim,
        proj_in_weight,
        arch.time_embed_hidden_size,
        Some(proj_in_bias),
    );
    for value in mid.iter_mut() {
        *value = silu(*value);
    }
    linear(
        &mid,
        rows,
        arch.time_embed_hidden_size,
        proj_out_weight,
        arch.time_embed_dim,
        Some(proj_out_bias),
    )
}

/// `MiniMaxH3AdalnCurveEmbed` (`minimax_h3.cpp:474-497`), which is
/// `comfy/ldm/minimax/model.py:612-615` verbatim:
///
/// ```cpp
///   const float t = std::min(1.0f, std::max(0.0f, timesteps[r]));
///   const float pos = t * static_cast<float>(grid - 1);
///   int64_t i0 = static_cast<int64_t>(std::floor(pos));
///   if (i0 > grid - 2) i0 = grid - 2;
///   if (i0 < 0) i0 = 0;
///   const float frac = pos - static_cast<float>(i0);
///   ...
///   out[...] = lo[d] + frac * (hi[d] - lo[d]);   // torch.lerp(a, b, w) == a + w * (b - a)
/// ```
///
/// `table` is row-major `[grid, dim]`. Returns row-major `[m, dim]`.
pub fn adaln_curve_embed(
    table: &[f32],
    grid: i64,
    dim: i64,
    timesteps: &[f32],
    m: i64,
) -> Vec<f32> {
    assert!(
        grid >= 2,
        "minimax_h3 curve: adaln_t_table needs at least two rows to interpolate"
    );
    assert!(dim > 0, "minimax_h3 curve: dim must be positive");
    let m = m as usize;
    assert_eq!(
        timesteps.len(),
        m,
        "minimax_h3 curve: timestep count does not match m"
    );
    assert_eq!(
        table.len(),
        (grid * dim) as usize,
        "minimax_h3 curve: table does not hold grid * dim elements"
    );
    let dim = dim as usize;
    let mut out = vec![0.0_f32; m * dim];
    for (r, &t_in) in timesteps.iter().enumerate() {
        let t = t_in.clamp(0.0, 1.0);
        let pos = t * ((grid - 1) as f32);
        let mut i0 = pos.floor() as i64;
        if i0 > grid - 2 {
            i0 = grid - 2;
        }
        if i0 < 0 {
            i0 = 0;
        }
        let frac = pos - (i0 as f32);
        let lo = &table[(i0 as usize) * dim..(i0 as usize) * dim + dim];
        let hi = &table[((i0 + 1) as usize) * dim..((i0 + 1) as usize) * dim + dim];
        for d in 0..dim {
            out[r * dim + d] = lo[d] + frac * (hi[d] - lo[d]);
        }
    }
    out
}

/// `AdalnProject` (`minimax_h3.cpp:191-206`): activate (or not) then the AdaLN
/// linear. Returns the flat `[m, out_features]` buffer.
///
/// The stream-dtype casts at `:200-201`/`:204` belong to P3.2-s and are absent.
pub fn adaln_project(
    t_emb: &[f32],
    m: i64,
    time_embed_dim: i64,
    weight: &[f32],
    out_features: i64,
    bias: &[f32],
    apply_silu: bool,
) -> Vec<f32> {
    assert_eq!(
        t_emb.len(),
        (m * time_embed_dim) as usize,
        "minimax_h3 adaln: t_emb does not hold m * time_embed_dim elements"
    );
    let mut activated = vec![0.0_f32; t_emb.len()];
    for (dst, &src) in activated.iter_mut().zip(t_emb.iter()) {
        *dst = if apply_silu { silu(src) } else { src };
    }
    linear(
        &activated,
        m,
        time_embed_dim,
        weight,
        out_features,
        Some(bias),
    )
}

/// `AdalnChunk` (`minimax_h3.cpp:210-220`): materialize chunk `chunk` of the
/// `[m * modality_num, expand_ratio * hidden_size]` projection as
/// `[m * modality_num, hidden_size]`.
pub fn adaln_chunk(
    projected: &[f32],
    m: i64,
    modality_num: i64,
    hidden_size: i64,
    expand_ratio: i64,
    chunk: i64,
) -> Vec<f32> {
    assert!(m >= 0 && modality_num > 0 && hidden_size > 0 && expand_ratio > 0);
    assert!(
        (0..expand_ratio).contains(&chunk),
        "minimax_h3 adaln: chunk index out of range"
    );
    let rows = m * modality_num;
    let row_width = expand_ratio * hidden_size;
    assert_eq!(projected.len(), (rows * row_width) as usize);
    let hidden_size = hidden_size as usize;
    let row_width = row_width as usize;
    let mut out = vec![0.0_f32; (rows as usize) * hidden_size];
    for r in 0..rows as usize {
        let src = &projected[r * row_width + (chunk as usize) * hidden_size..];
        out[r * hidden_size..(r + 1) * hidden_size].copy_from_slice(&src[..hidden_size]);
    }
    out
}

/// `combined_indices = inverse_indices * modality_num + token_tags.clamp(min=0)`
/// (`minimax_h3.cpp:676-682`; `minimax_h3_transformer.py:764 (MiniMaxH3DiTBlock.forward)`,
/// combined in `:1290 (MiniMaxH3DiTModel.forward)`).
/// Citations: every `minimax_h3_transformer.py:<line>` in PROSE here is VERIFIED against the
/// vendored revision and carries its symbol; a number inside a quoted C++ block is upstream's
/// own, verbatim. `scripts/mxh3/check-transformer-citations.py` is the gate (the inherited C++
/// numbers stay as the historical record in `scripts/mxh3/upstream/INTEGRITY.md`).
///
/// Padding rows carry tag `-1` and are folded to modality 0 rather than
/// indexing out of range.
pub fn combined_indices(
    inverse_indices: &[i64],
    token_tags: &[i64],
    modality_num: i64,
) -> Vec<i64> {
    assert_eq!(inverse_indices.len(), token_tags.len());
    inverse_indices
        .iter()
        .zip(token_tags.iter())
        .map(|(&inverse, &tag)| inverse * modality_num + tag.max(0))
        .collect()
}

/// A BOUND timestep-embedding form, i.e. the `use_adaln_curves()` branch of the
/// forward dispatch (`minimax_h3.cpp:666-674`).
///
/// The reference keeps the two forms mutually exclusive: a curve checkpoint
/// binds `adaln_t_table` and does NOT carry the four time-embedder tensors
/// (`minimax_h3.cpp:392-402`; enforced by
/// [`crate::dit::tensors::validate_dit_tensor_manifest`]). The form also decides
/// the AdaLN SiLU rule, so it is carried as one value instead of two booleans.
#[derive(Clone, Copy, Debug)]
pub enum TimestepForm<'a> {
    /// PRUNED: `adaln_t_table` (`[grid, time_embed_dim]`, row-major) replaces the
    /// sinusoidal MLP.
    Curve {
        /// Row-major `[grid, time_embed_dim]` curve table.
        table: &'a [f32],
        /// Row count (`adaln_curve_grid`).
        grid: i64,
    },
    /// Unpruned: the fp32 sinusoidal + 2-layer MLP time embedder.
    Sinusoidal {
        /// `time_embedder.proj_in.weight`, `[time_embed_hidden_size, timestep_input_dim]`.
        proj_in_weight: &'a [f32],
        /// `time_embedder.proj_in.bias`, `[time_embed_hidden_size]`.
        proj_in_bias: &'a [f32],
        /// `time_embedder.proj_out.weight`, `[time_embed_dim, time_embed_hidden_size]`.
        proj_out_weight: &'a [f32],
        /// `time_embedder.proj_out.bias`, `[time_embed_dim]`.
        proj_out_bias: &'a [f32],
    },
}

impl TimestepForm<'_> {
    /// `MiniMaxH3DitParams::use_adaln_curves() == adaln_curve_grid > 0`
    /// (`minimax_h3.h:104`).
    pub fn use_adaln_curves(&self) -> bool {
        match self {
            TimestepForm::Curve { .. } => true,
            TimestepForm::Sinusoidal { .. } => false,
        }
    }

    /// `!params.use_adaln_curves()`, the value both `AdalnProject` call sites
    /// pass (`minimax_h3.cpp:691-692`, `:735-736`).
    pub fn apply_silu(&self) -> bool {
        !self.use_adaln_curves()
    }

    /// `embed_timesteps`: the curve lerp for the pruned form, the sinusoidal MLP
    /// otherwise (`minimax_h3.cpp:666-674`; `h3_ref_dit.py:556-560 (RefDiT.embed_timesteps)`). Returns
    /// row-major `[m, time_embed_dim]`.
    pub fn embed(&self, arch: &DitArch, timesteps: &[f32]) -> Vec<f32> {
        match *self {
            TimestepForm::Curve { table, grid } => adaln_curve_embed(
                table,
                grid,
                arch.time_embed_dim,
                timesteps,
                timesteps.len() as i64,
            ),
            TimestepForm::Sinusoidal {
                proj_in_weight,
                proj_in_bias,
                proj_out_weight,
                proj_out_bias,
            } => sinusoidal_time_embed(
                arch,
                timesteps,
                proj_in_weight,
                proj_in_bias,
                proj_out_weight,
                proj_out_bias,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3rand;

    /// The constructed curve's grid (`cases.py:796-798 (_dit_rung_forward)`): a power-of-two spacing
    /// so every sampled `t_k = k / 16` lands on an exact grid point.
    const PROP_GRID: i64 = 17;
    const PROP_ROWS: [usize; 4] = [0, 5, 10, 16];
    const PROP_FILLER: f32 = 7.0;
    /// The `l1.adaln.curve_pruned_embed` reduced grid (`cases.py:399-400 (_producer_audio_pack)`).
    const CASE_GRID: i64 = 17;
    const CASE_DIM: i64 = 8;
    const CASE_T: [f32; 9] = [0.0, 0.0625, 0.03125, 0.5, 0.53125, 0.999, 1.0, -0.25, 1.25];

    /// `RefLinear` weights from the twin's per-tensor stream
    /// (`h3_ref_dit.py:383-399 (RefLinear)`: weight scale 0.05, bias scale 0.02).
    fn linear_weights(name: &str, out_features: i64, in_features: i64) -> (Vec<f32>, Vec<f32>) {
        (
            h3rand::make_param_f32(
                &format!("{name}.weight"),
                (out_features * in_features) as usize,
                0.05,
                0.0,
            ),
            h3rand::make_param_f32(&format!("{name}.bias"), out_features as usize, 0.02, 0.0),
        )
    }

    /// Build the table of the upstream constructed-curve property
    /// (`test_minimax_h3.cpp:8119-8164`; `cases.py:801-827 (_dit_rung_forward)`): the row at grid
    /// point `t_k` IS `silu(time_embedder(t_k))`, everything else is filler.
    fn constructed_table(arch: &DitArch, form: &TimestepForm<'_>, t_on_grid: &[f32]) -> Vec<f32> {
        let dim = arch.time_embed_dim as usize;
        let activated: Vec<f32> = form.embed(arch, t_on_grid).into_iter().map(silu).collect();
        let mut table = vec![PROP_FILLER; (PROP_GRID as usize) * dim];
        for (index, &row) in PROP_ROWS.iter().enumerate() {
            table[row * dim..(row + 1) * dim]
                .copy_from_slice(&activated[index * dim..(index + 1) * dim]);
        }
        table
    }

    #[test]
    fn curve_grid_indices_are_exact_grid_points() {
        // t_k = k/16 is exact in f32 and 16 * t_k == k, so `pos` is an integer
        // and the lerp reads exactly table[k] (cases.py:197-199 (_producer_fl2va)).
        for &k in PROP_ROWS.iter() {
            let t = (k as f32) / ((PROP_GRID - 1) as f32);
            assert_eq!(t * ((PROP_GRID - 1) as f32), k as f32);
            assert_eq!((t * ((PROP_GRID - 1) as f32)).floor() as i64, k as i64);
        }
    }

    /// The oracle's f32 gate (`compare.py:42 (TOLERANCE)`: atol 1e-6, rtol 1e-5), applied to
    /// the AdaLN slice. Returns `(within_gate, elements_beyond, max_abs)`.
    fn f32_gate(got: &[f32], want: &[f32]) -> (bool, usize, f32) {
        assert_eq!(got.len(), want.len());
        let (atol, rtol) = (1e-6_f32, 1e-5_f32);
        let mut within = true;
        let mut beyond = 0;
        let mut max_abs = 0.0_f32;
        for (&g, &w) in got.iter().zip(want.iter()) {
            let diff = (g - w).abs();
            max_abs = max_abs.max(diff);
            if diff > atol + rtol * w.abs() {
                within = false;
                beyond += 1;
            }
        }
        (within, beyond, max_abs)
    }

    #[test]
    fn constructed_curve_reproduces_the_unpruned_adaln_input() {
        // The AdaLN-slice form of the oracle property
        // `curve_pruned_dit_reproduces_unpruned` (cases.py:790-831 (_dit_rung_forward)): the curve
        // table row at t_k IS silu(time_embedder(t_k)), so with apply_silu=false
        // the curve path must hand `adaln_proj.linear` the SAME buffer the
        // unpruned path hands it with apply_silu=true.
        let arch = DitArch::reduced();
        let (pi_w, pi_b) = linear_weights(
            "time_embedder.proj_in",
            arch.time_embed_hidden_size,
            arch.timestep_input_dim,
        );
        let (po_w, po_b) = linear_weights(
            "time_embedder.proj_out",
            arch.time_embed_dim,
            arch.time_embed_hidden_size,
        );
        let sinusoidal = TimestepForm::Sinusoidal {
            proj_in_weight: &pi_w,
            proj_in_bias: &pi_b,
            proj_out_weight: &po_w,
            proj_out_bias: &po_b,
        };
        let t_on_grid: Vec<f32> = PROP_ROWS
            .iter()
            .map(|&k| (k as f32) / ((PROP_GRID - 1) as f32))
            .collect();
        let raw_t_emb = sinusoidal.embed(&arch, &t_on_grid);
        let unpruned_in: Vec<f32> = raw_t_emb.iter().copied().map(silu).collect();

        let table = constructed_table(&arch, &sinusoidal, &t_on_grid);
        let curve = TimestepForm::Curve {
            table: &table,
            grid: PROP_GRID,
        };
        let curve_in = curve.embed(&arch, &t_on_grid);

        // Rows 0/5/10 sample with frac = 0 and are therefore bit-exact. The
        // t = 1.0 endpoint lands on frac = 1, where `lo + 1 * (hi - lo)` is only
        // exact when the subtraction is, so it is judged by the same f32 gate
        // the oracle uses (compare.py TOLERANCE["f32"]).
        let dim = arch.time_embed_dim as usize;
        assert_eq!(&curve_in[..3 * dim], &unpruned_in[..3 * dim]);
        let (within, beyond, _) = f32_gate(&curve_in, &unpruned_in);
        assert!(
            within,
            "constructed curve must reproduce the activated time embedding ({beyond} beyond)"
        );

        // Both forms must disagree about SiLU in exactly the documented way.
        assert!(sinusoidal.apply_silu());
        assert!(!curve.apply_silu());

        let m = t_on_grid.len() as i64;
        let (adaln_w, adaln_b) = linear_weights(
            "blocks.0.adaln_proj.linear",
            arch.adaln_out_features(),
            arch.time_embed_dim,
        );
        let want = adaln_project(
            &raw_t_emb,
            m,
            arch.time_embed_dim,
            &adaln_w,
            arch.adaln_out_features(),
            &adaln_b,
            sinusoidal.apply_silu(),
        );
        let got = adaln_project(
            &curve_in,
            m,
            arch.time_embed_dim,
            &adaln_w,
            arch.adaln_out_features(),
            &adaln_b,
            curve.apply_silu(),
        );
        let (projection_ok, _, projection_max) = f32_gate(&got, &want);
        assert!(
            projection_ok,
            "curve form must reproduce the unpruned projection (max|diff|={projection_max:e})"
        );
        // Non-trivial: the reference is not a dead/zero buffer.
        assert!(want.iter().fold(0.0_f32, |a, &v| a.max(v.abs())) > 1e-3);

        // Documented mutation A: the curve path re-applies SiLU to an already
        // activated table (minimax_h3.cpp:188-197).
        let mutant = adaln_project(
            &curve_in,
            m,
            arch.time_embed_dim,
            &adaln_w,
            arch.adaln_out_features(),
            &adaln_b,
            true,
        );
        let (mutant_within, mutant_beyond, mutant_max) = f32_gate(&mutant, &want);
        assert!(
            !mutant_within,
            "apply_silu=true on the curve must break the identity"
        );
        assert!(
            mutant_beyond > 0,
            "the mutation must move at least one element"
        );
        assert!(mutant_max > 1e-6);
    }

    #[test]
    fn curve_reads_filler_when_the_lerp_index_is_wrong() {
        // Negative counterpart of the identity: if `pos` used the row count
        // instead of `grid - 1`, the interior grid point k=5 would interpolate
        // into the filler rows and the identity would break -- which is why the
        // property's filler is load-bearing (cases.py:199-200 (_producer_fl2va)).
        let arch = DitArch::reduced();
        let (pi_w, pi_b) = linear_weights(
            "time_embedder.proj_in",
            arch.time_embed_hidden_size,
            arch.timestep_input_dim,
        );
        let (po_w, po_b) = linear_weights(
            "time_embedder.proj_out",
            arch.time_embed_dim,
            arch.time_embed_hidden_size,
        );
        let sinusoidal = TimestepForm::Sinusoidal {
            proj_in_weight: &pi_w,
            proj_in_bias: &pi_b,
            proj_out_weight: &po_w,
            proj_out_bias: &po_b,
        };
        let t_on_grid: Vec<f32> = PROP_ROWS
            .iter()
            .map(|&k| (k as f32) / ((PROP_GRID - 1) as f32))
            .collect();
        let table = constructed_table(&arch, &sinusoidal, &t_on_grid);
        let dim = arch.time_embed_dim as usize;
        let correct = adaln_curve_embed(&table, PROP_GRID, arch.time_embed_dim, &t_on_grid, 4);

        // A wrong `pos` scale (`grid` instead of `grid - 1`) at k=5.
        let t = t_on_grid[1];
        let pos = t * (PROP_GRID as f32);
        let i0 = pos.floor() as i64;
        let frac = pos - (i0 as f32);
        let lo = &table[(i0 as usize) * dim..(i0 as usize) * dim + dim];
        let hi = &table[((i0 + 1) as usize) * dim..((i0 + 1) as usize) * dim + dim];
        assert!(
            hi.iter().all(|&v| v == PROP_FILLER),
            "the wrong index must reach a filler row"
        );
        let wrong: Vec<f32> = (0..dim).map(|d| lo[d] + frac * (hi[d] - lo[d])).collect();
        assert_ne!(
            &wrong[..],
            &correct[dim..2 * dim],
            "a wrong lerp index must not reproduce table[k]"
        );
    }

    #[test]
    fn curve_endpoints_clamp_and_never_read_past_the_table() {
        let arch = DitArch::reduced();
        let dim = arch.time_embed_dim as usize;
        let mut table = vec![PROP_FILLER; (PROP_GRID as usize) * dim];
        for row in 0..PROP_GRID as usize {
            for d in 0..dim {
                table[row * dim + d] = (row * dim + d) as f32;
            }
        }
        // t = 1.0: the i0 max-clamp keeps i0 at grid-2 with frac = 1, so the
        // result is the LAST row (a naive i0 = grid-1 would read table[grid]).
        let at_one = adaln_curve_embed(&table, PROP_GRID, arch.time_embed_dim, &[1.0], 1);
        assert_eq!(at_one, table[(PROP_GRID as usize - 1) * dim..].to_vec());
        let pos = 1.0_f32 * ((PROP_GRID - 1) as f32);
        assert_eq!(pos.floor() as i64, PROP_GRID - 1);
        let clamped = (pos.floor() as i64).min(PROP_GRID - 2);
        assert_eq!(clamped, PROP_GRID - 2);

        // Out-of-range t holds the curve ends.
        let below = adaln_curve_embed(&table, PROP_GRID, arch.time_embed_dim, &[-0.25], 1);
        assert_eq!(below, table[..dim].to_vec());
        let above = adaln_curve_embed(&table, PROP_GRID, arch.time_embed_dim, &[1.25], 1);
        assert_eq!(above, table[(PROP_GRID as usize - 1) * dim..].to_vec());
    }

    #[test]
    fn curve_interpolates_the_interior_linearly() {
        let dim = 3;
        let table = [
            0.0, 0.0, 0.0, // row 0
            1.0, 2.0, 3.0, // row 1
            4.0, 5.0, 6.0, // row 2
        ];
        // grid = 3, t = 0.25 -> pos = 0.5, i0 = 0, frac = 0.5.
        let out = adaln_curve_embed(&table, 3, dim, &[0.25], 1);
        assert_eq!(out, vec![0.5, 1.0, 1.5]);
    }

    #[test]
    #[should_panic(expected = "at least two rows")]
    fn curve_rejects_a_grid_below_two() {
        let _ = adaln_curve_embed(&[1.0, 2.0], 1, 2, &[0.5], 1);
    }

    #[test]
    fn sinusoidal_places_cosine_before_sine() {
        let arch = DitArch::reduced();
        let t = [0.25_f32];
        let freqs = sinusoidal_frequencies(&arch, &t);
        let half = (arch.timestep_input_dim / 2) as usize;
        assert_eq!(freqs.len(), arch.timestep_input_dim as usize);
        for i in 0..half {
            let f = ((-(10000.0_f64).ln()) * (i as f64) / (half as f64)).exp();
            let arg = 0.25_f64 * f;
            assert_eq!(freqs[i], arg.cos() as f32, "cosine half at {i}");
            assert_eq!(freqs[half + i], arg.sin() as f32, "sine half at {i}");
        }
        // The two halves are not interchangeable for this argument.
        assert_ne!(&freqs[..half], &freqs[half..]);
    }

    #[test]
    fn adaln_chunk_takes_a_contiguous_hidden_block_per_row() {
        // 2 timesteps x 3 modalities = 6 rows, expand 2, hidden 3 -> row width 6.
        let projected: Vec<f32> = (0..36).map(|v| v as f32).collect();
        let chunk0 = adaln_chunk(&projected, 2, 3, 3, 2, 0);
        let chunk1 = adaln_chunk(&projected, 2, 3, 3, 2, 1);
        assert_eq!(
            chunk0,
            vec![
                0.0, 1.0, 2.0, 6.0, 7.0, 8.0, 12.0, 13.0, 14.0, 18.0, 19.0, 20.0, 24.0, 25.0, 26.0,
                30.0, 31.0, 32.0
            ]
        );
        assert_eq!(
            chunk1,
            vec![
                3.0, 4.0, 5.0, 9.0, 10.0, 11.0, 15.0, 16.0, 17.0, 21.0, 22.0, 23.0, 27.0, 28.0,
                29.0, 33.0, 34.0, 35.0
            ]
        );
    }

    #[test]
    fn combined_indices_clamp_padding_tags_to_modality_zero() {
        // inverse_indices * 3 + token_tags.clamp(min=0) (minimax_h3.cpp:676-682).
        let inverse = [0_i64, 1, 2, 1];
        let tags = [0_i64, 1, 2, -1];
        assert_eq!(combined_indices(&inverse, &tags, 3), vec![0, 4, 8, 3]);
    }

    #[test]
    fn case_timestep_vector_matches_the_oracle_bit_for_bit() {
        // cases.py:400 (_producer_audio_pack) pins the 9 timesteps; the comparator stores them as f32.
        let bits: Vec<u32> = CASE_T.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            bits,
            vec![
                0x0000_0000,
                0x3d80_0000,
                0x3d00_0000,
                0x3f00_0000,
                0x3f08_0000,
                0x3f7f_be77,
                0x3f80_0000,
                0xbe80_0000,
                0x3fa0_0000,
            ]
        );
    }

    #[test]
    fn case_curve_embedding_matches_the_oracle_bit_for_bit() {
        // The candidate key `l1.adaln.curve_pruned_embed::emb`
        // (case `l1.adaln.curve_pruned_embed`, key `emb`): table = h3_rand("adaln_t_table", 17*8) stored f32,
        // then the curve lerp. Reproduced here bit-for-bit so the Rust emitter's
        // bytes are the twin's bytes, not merely inside the f32 gate.
        let table = h3rand::h3_rand_f32("adaln_t_table", (CASE_GRID * CASE_DIM) as usize);
        assert_eq!(table.len(), 136);
        assert_eq!(table[0].to_bits(), 0x3ef9_c500);
        let emb = adaln_curve_embed(&table, CASE_GRID, CASE_DIM, &CASE_T, CASE_T.len() as i64);
        let bit_patterns: Vec<u32> = emb[..4].iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            bit_patterns,
            vec![0x3ef9_c500, 0x3eff_a157, 0xbf4d_0187, 0xbf1a_d103]
        );
        let tail: Vec<u32> = emb[emb.len() - 3..].iter().map(|v| v.to_bits()).collect();
        assert_eq!(tail, vec![0x3f58_a1ad, 0x3f50_3060, 0x3f31_0484]);
    }
}
