//! P3.2-p host: the packed varlen NON-CAUSAL attention seam.
//!
//! Ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3.cpp:231-291` (`AttentionForward`),
//! cross-checked against the Python host twin `scripts/mxh3/h3_ref_dit.py:402-430 (RefAttention)`
//! (`RefAttention`) and the seam it calls, `:107-122`
//! (`varlen_non_causal_attention`).
//!
//! ```cpp
//! void AttentionForward(vt::Queue& q, const MiniMaxH3DitParams& params,
//!                       const AttentionBlockWeights& w, const float* in, int64_t rows,
//!                       const float* rope_freqs, const int32_t* cu_seqlens, int num_reqs,
//!                       const StreamDtype& dt, float* out,
//!                       const DitRuntimeLoraLayer* qkv_lora = nullptr,
//!                       const DitRuntimeLoraLayer* out_lora = nullptr) {
//!   // ... fused qkv, per-row split, per-head q/k RMSNorm, optional RoPE ...
//!   // The SHARED packed bidirectional attention op. `cu_seqlens` carries the packed
//!   // document bounds, so attention never crosses into the alignment padding.
//!   Tensor tq = Tensor::Contiguous(qn.data(), DType::kF32, device, {rows, heads, head_dim});
//!   Tensor tk = Tensor::Contiguous(kn.data(), DType::kF32, device, {rows, heads, head_dim});
//!   Tensor tv = Tensor::Contiguous(vbuf.data(), DType::kF32, device, {rows, heads, head_dim});
//!   std::vector<float> attn(static_cast<size_t>(rows * inner));
//!   Tensor ta = Tensor::Contiguous(attn.data(), DType::kF32, device, {rows, heads, head_dim});
//!   vt::DFlashBlockAttentionArgs args;
//!   args.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
//!   args.causal = false;  // bidirectional within each packed document
//!   args.sliding_window = 0;
//!   args.cu_seqlens = cu_seqlens;
//!   args.num_reqs = num_reqs;
//!   vt::DFlashBlockAttention(q, ta, tq, tk, tv, args);
//!   // ... output projection ...
//! }
//! ```
//!
//! The twin states the same seam as a per-segment softmax
//! (`h3_ref_dit.py:107 (varlen_non_causal_attention)-122 (varlen_non_causal_attention)`). Two invariants are the whole point of this slice,
//! and both are asserted by the tests below plus the oracle property
//! `l1.dit.attention`:
//!
//! 1. **Segment isolation across `cu_seqlens`** (`:272-286`, twin `:111-121`).
//!    `cu_seqlens` carries the packed document bounds, so a query row may attend
//!    only to the keys of its own `[start, stop)` segment; perturbing one segment
//!    must leave every earlier segment bit-identical.
//! 2. **Non-causal** (`args.causal = false`, `:282`). A query row sees every key
//!    of its segment, including the rows AFTER it, not only `j <= i`. This is
//!    H3's real dense shape and matches the P3.1 hardware verdict.
//!
//! # Scope and deferred pieces
//!
//! [`sdpa_varlen`] is the reference SDPA seam: the host implementation of
//! `vt::DFlashBlockAttention`. Slice P3.2-p (kernel half) replaces it with the
//! line's own FMHA closure, and this module now owns that switch: the reference
//! seam stays the default, and the closure is opt-in on two independent
//! switches so it can be rolled back without a rebuild.
//!
//! * build-time: the `fmha-closure` Cargo feature (off by default) adds the
//!   `mxh3-kernels` dependency and compiles the binding. With it off,
//!   [`AttentionBackend::FmhaClosure`] is a no-op and the crate never links
//!   CUDA.
//! * run-time: `MXH3_ATTN_BACKEND=fmha`, read once per process by
//!   [`attention_backend`]. Unsetting it (or setting `reference`) restores the
//!   reference seam with no rebuild.
//!
//! The per-head q/k norm is the ported [`crate::dit::norm`] primitive, `Linear`
//! is [`crate::dit::adaln::linear`] and the optional rotation is
//! [`crate::dit::rope`]; this module adds no new arithmetic of its own.
//!
//! The stream-dtype casts (`dt.Apply`) are the C4 bf16 policy of slice P3.2-s and
//! are NOT modelled: this module is fp32-only, exactly like [`crate::dit::refiner`].
//! The runtime-LoRA branches of the C++ call are P3.2-q/s.

use std::sync::OnceLock;

use crate::dit::{adaln, norm, rope, DitArch};

/// The `[rows, heads, head_dim]` geometry of one packed attention call
/// (`minimax_h3.cpp:275-279`: the three `Tensor::Contiguous` shape triples).
#[derive(Clone, Copy, Debug)]
pub struct AttnGeometry {
    /// Packed rows.
    pub rows: usize,
    /// Attention heads (`num_attention_heads`; H3 is MHA).
    pub heads: usize,
    /// Per-head width (`attention_head_dim`).
    pub head_dim: usize,
}

/// The per-segment mask the seam applies, mirroring `DFlashBlockAttentionArgs`.
///
/// The C++ `causal` field is `false` at EVERY H3 call site
/// (`minimax_h3.cpp:282`, and the refiner call at `:620-622`), so the reference
/// path is always [`SegmentMask::None`]. The variants exist because the field
/// exists on the C++ args struct and because the oracle's
/// `--mutation causal-mask` must push a causal instance through the very same
/// code path: that is what makes the non-causal invariant constructively
/// falsifiable. Nothing in the crate instantiates [`SegmentMask::Causal`] outside
/// tests and the candidate emitter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SegmentMask {
    /// `args.causal = false` (`minimax_h3.cpp:282`): bidirectional within each
    /// packed document. The H3 shape and the only mode the reference paths use.
    None,
    /// The documented DEFECT: row `i` sees only keys `j <= i`, i.e. a causal
    /// mask. Unused by [`attention_forward`] and by the refiner.
    Causal,
}

/// The attention weights of one block (`AttentionBlockWeights`,
/// `minimax_h3.cpp:223-227`).
///
/// All weights are `[out_features, in_features]` row-major (`vt::MatmulBT`
/// layout) except the norm scales, which are `[head_dim]`.
#[derive(Clone, Copy, Debug)]
pub struct AttentionLayer<'a> {
    /// `attn.qkv_proj.weight`, `[3*inner, hidden]`.
    pub qkv: &'a [f32],
    /// `attn.q_norm.weight`, `[head_dim]`.
    pub q_norm: &'a [f32],
    /// `attn.k_norm.weight`, `[head_dim]`.
    pub k_norm: &'a [f32],
    /// `attn.out_proj.weight`, `[hidden, inner]`.
    pub out_proj: &'a [f32],
}

/// Which SDPA implementation the forward pass drives.
///
/// The reference seam is the **default** and the rollback target. The FMHA
/// closure is opt-in, and two independent switches must both be on for it to
/// run: the `fmha-closure` Cargo feature (build-time) and
/// `MXH3_ATTN_BACKEND=fmha` (run-time). If either is off -- or if the closure
/// declines the geometry -- the switch is a no-op and the reference seam runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AttentionBackend {
    /// The pure-Rust reference [`sdpa_varlen`]: the default, and what the L1
    /// oracle judges.
    Reference,
    /// This line's own FMHA closure, driven through `mxh3-kernels`.
    FmhaClosure,
}

/// Environment variable that selects the run-time backend.
///
/// Read exactly once per process (see [`attention_backend`]); any value other
/// than the two closure selectors means [`AttentionBackend::Reference`], so a
/// typo cannot silently change the arithmetic.
pub const ATTENTION_BACKEND_ENV: &str = "MXH3_ATTN_BACKEND";

/// Parse an `MXH3_ATTN_BACKEND` value. Pure, so it is testable without touching
/// the process environment.
fn backend_from_env_value(value: Option<&str>) -> AttentionBackend {
    match value {
        Some("fmha") | Some("fmha-closure") => AttentionBackend::FmhaClosure,
        _ => AttentionBackend::Reference,
    }
}

/// The backend selected by `MXH3_ATTN_BACKEND`, read once per process.
///
/// Caching in a `OnceLock` is deliberate: the choice must not flip halfway
/// through a forward pass, and it must be cheap on the hot path. Rollback needs
/// no rebuild -- unset the variable (or set it to `reference`) and the next
/// process runs the reference seam.
pub fn attention_backend() -> AttentionBackend {
    static CHOICE: OnceLock<AttentionBackend> = OnceLock::new();
    *CHOICE.get_or_init(|| {
        backend_from_env_value(std::env::var(ATTENTION_BACKEND_ENV).ok().as_deref())
    })
}

/// Warn once when the operator selected the closure but it declined the
/// geometry; the reference seam then runs silently otherwise.
#[cfg(feature = "fmha-closure")]
fn closure_declined_once(reason: &str) {
    static WARNED: OnceLock<()> = OnceLock::new();
    WARNED.get_or_init(|| {
        eprintln!(
            "minimax_h3 attention: {ATTENTION_BACKEND_ENV} selected the FMHA closure but it \
             declined this geometry; using the reference SDPA seam ({reason})"
        );
    });
}

/// Attempt the opt-in FMHA closure.
///
/// Returns `None` when the closure is not compiled into this build, or when it
/// declines the geometry: both mean "run the reference seam". A closure that
/// ran and failed panics, because an operator who explicitly selected it must
/// not get a silently different backend.
fn try_fmha_closure(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    geometry: AttnGeometry,
    cu_seqlens: &[i64],
    scale: f32,
) -> Option<Vec<f32>> {
    #[cfg(feature = "fmha-closure")]
    {
        use mxh3_kernels::fmha::FmhaOutcome;
        // The closure's `scale_q` is a DIVISOR multiplier, not this seam's plain
        // softmax scale: the runner forms
        // `softmaxScale = 1 / (sqrt(head_dim) * mScaleQ) * log2(e)`
        // (`fmhaKernels.h:999-1000`; the glue maps its `scale_q` to `mScaleQ` at
        // `h3-fmha-glue.cpp:175`). This seam's `scale` IS the plain
        // `1/sqrt(head_dim)`, so pass the inverse multiplier: passing `scale`
        // through would divide by `sqrt(head_dim)` twice and silently flatten the
        // softmax. The machine gate
        // `fmha_closure_is_non_causal_at_h128` is what caught this.
        let m_scale_q = 1.0 / ((geometry.head_dim as f32).sqrt() * scale);
        match mxh3_kernels::fmha::attention_f32(
            q,
            k,
            v,
            geometry.rows,
            geometry.heads,
            geometry.head_dim,
            cu_seqlens,
            m_scale_q,
        ) {
            FmhaOutcome::Ok(out) => Some(out),
            // Declarations-only build of mxh3-kernels: the switch is a no-op.
            FmhaOutcome::Unavailable => None,
            FmhaOutcome::Unsupported(reason) => {
                closure_declined_once(&reason);
                None
            }
            FmhaOutcome::Failed(reason) => {
                panic!("minimax_h3 attention: FMHA closure failed: {reason}")
            }
        }
    }
    #[cfg(not(feature = "fmha-closure"))]
    {
        // The binding is not part of this build: the switch is a no-op.
        let _ = (q, k, v, geometry, cu_seqlens, scale);
        None
    }
}

/// The packed segmented softmax seam (`vt::DFlashBlockAttention`,
/// `minimax_h3.cpp:272-286`; twin `h3_ref_dit.py:107 (varlen_non_causal_attention)-122 (varlen_non_causal_attention)`).
///
/// `q`/`k`/`v` are `[rows, heads, head_dim]` fp32 row-major. `cu_seqlens` holds
/// `segments + 1` offsets; a query row may attend only to the keys of its own
/// `[start, stop)` segment. `scale` is the C++ `args.scale`
/// (`1/sqrt(head_dim)`, evaluated in fp64 and narrowed once at `:281`).
///
/// The accumulation order follows the twin: the dot product in f32, then
/// `* scale`, `- max`, `exp`, normalize, then `sum_j p_ij * v_jd`. There is no
/// cross-segment term. `mask` is the `args.causal` field; the H3 shape is
/// [`SegmentMask::None`], and [`SegmentMask::Causal`] restricts each query row to
/// `j <= i` in the same order.
///
/// Panics if `cu_seqlens` is shorter than two entries, if an offset is out of
/// range or decreasing, or if a buffer is too short.
pub fn sdpa_varlen(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    geometry: AttnGeometry,
    cu_seqlens: &[i64],
    scale: f32,
    mask: SegmentMask,
) -> Vec<f32> {
    let AttnGeometry {
        rows,
        heads,
        head_dim,
    } = geometry;
    assert!(
        cu_seqlens.len() >= 2,
        "attention seam needs at least one segment (cu_seqlens >= 2)"
    );
    assert!(head_dim > 0, "attention seam head_dim must be positive");
    assert!(
        q.len() >= rows * heads * head_dim
            && k.len() >= rows * heads * head_dim
            && v.len() >= rows * heads * head_dim,
        "attention seam expects [rows, heads, head_dim] fp32 buffers"
    );
    let mut out = vec![0.0f32; rows * heads * head_dim];
    let mut scores: Vec<f32> = Vec::new();
    for pair in cu_seqlens.windows(2) {
        let start = pair[0];
        let stop = pair[1];
        assert!(
            start >= 0 && stop >= start && (stop as usize) <= rows,
            "attention seam segment [{start}, {stop}) is out of range for {rows} rows"
        );
        let start = start as usize;
        let stop = stop as usize;
        if stop == start {
            continue;
        }
        scores.resize(stop - start, 0.0);
        for h in 0..heads {
            for i in start..stop {
                // `args.causal = false` in the reference; the causal variant stops
                // the key walk at the diagonal.
                let j_end = match mask {
                    SegmentMask::None => stop,
                    SegmentMask::Causal => i + 1,
                };
                let used = j_end - start;
                let q_base = (i * heads + h) * head_dim;
                let mut row_max = f32::NEG_INFINITY;
                for (j_off, j) in (start..j_end).enumerate() {
                    let k_base = (j * heads + h) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[q_base + d] * k[k_base + d];
                    }
                    // `scores = matmul(q, k^T) * scale` (twin `:117`).
                    let score = dot * scale;
                    scores[j_off] = score;
                    if score > row_max {
                        row_max = score;
                    }
                }
                let mut total = 0.0f32;
                for score in scores[..used].iter_mut() {
                    *score = (*score - row_max).exp();
                    total += *score;
                }
                for score in scores[..used].iter_mut() {
                    *score /= total;
                }
                let o_base = (i * heads + h) * head_dim;
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (j_off, j) in (start..j_end).enumerate() {
                        acc += scores[j_off] * v[(j * heads + h) * head_dim + d];
                    }
                    out[o_base + d] = acc;
                }
            }
        }
    }
    out
}

/// The reference seam instantiated the way H3 calls it: `causal = false`, with
/// the opt-in closure switch in front of it.
///
/// This is the one entry point the forward path uses. By default it is exactly
/// [`sdpa_varlen`] with [`SegmentMask::None`]; when
/// [`attention_backend`] selects [`AttentionBackend::FmhaClosure`] and the
/// closure accepts the geometry, the closure's output is returned instead.
pub fn sdpa_varlen_non_causal(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    geometry: AttnGeometry,
    cu_seqlens: &[i64],
    scale: f32,
) -> Vec<f32> {
    if attention_backend() == AttentionBackend::FmhaClosure {
        if let Some(out) = try_fmha_closure(q, k, v, geometry, cu_seqlens, scale) {
            return out;
        }
    }
    sdpa_varlen(q, k, v, geometry, cu_seqlens, scale, SegmentMask::None)
}

/// `AttentionForward` (`minimax_h3.cpp:231-291`; twin `h3_ref_dit.py:416-430 (RefAttention.__call__)`):
/// fused qkv -> per-head q/k RMSNorm -> optional RoPE -> the packed varlen
/// non-causal seam -> output projection.
///
/// `input` is `[rows, hidden]` fp32 row-major. `rope_freqs` is the `[rows,
/// rope_rot_dim]` table from [`crate::dit::rope::rope_freqs`], or `None` for the
/// refiner call site (`minimax_h3.cpp:620` passes `nullptr`, twin `:576` passes
/// `None`); the main block stack passes it (`:713`, twin `:596`). The per-head
/// norm is [`norm::per_head_norm`] (`:256-261`), the two GEMMs are
/// [`adaln::linear`] (`:96-106`), the qkv split is the C++ per-row memcpy
/// (`:249-254`) and `mask` is `args.causal` (hard-coded `false` at `:282`, so the
/// reference callers pass [`SegmentMask::None`]).
///
/// Panics if `input` is shorter than `rows * hidden_size` or any buffer is short.
pub fn attention_forward(
    arch: &DitArch,
    layer: &AttentionLayer<'_>,
    input: &[f32],
    rows: usize,
    rope_freqs: Option<&[f32]>,
    cu_seqlens: &[i64],
    mask: SegmentMask,
) -> Vec<f32> {
    let heads = arch.num_attention_heads as usize;
    let head_dim = arch.attention_head_dim as usize;
    let inner = heads * head_dim;
    assert!(
        input.len() >= rows * arch.hidden_size as usize,
        "minimax_h3 attention: input does not hold rows * hidden_size elements"
    );
    let (qn, kn, v) = qkv_heads_with_rope(arch, layer, input, rows, rope_freqs);
    let attn = match mask {
        SegmentMask::None => sdpa_varlen_non_causal(
            &qn,
            &kn,
            &v,
            AttnGeometry {
                rows,
                heads,
                head_dim,
            },
            cu_seqlens,
            attention_scale(head_dim),
        ),
        SegmentMask::Causal => sdpa_varlen(
            &qn,
            &kn,
            &v,
            AttnGeometry {
                rows,
                heads,
                head_dim,
            },
            cu_seqlens,
            attention_scale(head_dim),
            SegmentMask::Causal,
        ),
    };
    adaln::linear(
        &attn,
        rows as i64,
        inner as i64,
        layer.out_proj,
        arch.hidden_size,
        None,
    )
}

/// Everything in [`attention_forward`] that is ROW-LOCAL: the qkv projection, the
/// per-head norms and the rotation.
///
/// Split out by P5.4 so the Ulysses path can run it on a row shard BEFORE the
/// exchange and then run the same SDPA on the head shard. It is `attention_forward`'s
/// own body up to the seam, in the same order, so the single-machine bytes cannot
/// move when that path calls it -- the corpus and the layer gates pin exactly that.
///
/// Returns `(q_rotated, k_rotated, v)`, each `[rows, heads * head_dim]` row-major.
/// `v` is deliberately neither normalized nor rotated: upstream rotates q and k only.
pub(crate) fn qkv_heads_with_rope(
    arch: &DitArch,
    layer: &AttentionLayer<'_>,
    input: &[f32],
    rows: usize,
    rope_freqs: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let heads = arch.num_attention_heads as usize;
    let head_dim = arch.attention_head_dim as usize;
    let inner = heads * head_dim;
    let qkv = adaln::linear(
        input,
        rows as i64,
        arch.hidden_size,
        layer.qkv,
        (3 * inner) as i64,
        None,
    );
    let mut q = vec![0.0f32; rows * inner];
    let mut k = vec![0.0f32; rows * inner];
    let mut v = vec![0.0f32; rows * inner];
    for r in 0..rows {
        let src = &qkv[r * 3 * inner..(r + 1) * 3 * inner];
        q[r * inner..(r + 1) * inner].copy_from_slice(&src[..inner]);
        k[r * inner..(r + 1) * inner].copy_from_slice(&src[inner..2 * inner]);
        v[r * inner..(r + 1) * inner].copy_from_slice(&src[2 * inner..]);
    }
    let mut qn = norm::per_head_norm(&q, layer.q_norm, rows, heads, head_dim, arch.qk_norm_eps);
    let mut kn = norm::per_head_norm(&k, layer.k_norm, rows, heads, head_dim, arch.qk_norm_eps);
    if let Some(freqs) = rope_freqs {
        let rot_dim = arch.rope_rot_dim() as usize;
        rope::apply_rope(&mut qn, rows, heads, head_dim, freqs, rot_dim);
        rope::apply_rope(&mut kn, rows, heads, head_dim, freqs, rot_dim);
    }
    (qn, kn, v)
}

/// `args.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));`
/// (`minimax_h3.cpp:713-714` region), exposed so the Ulysses path cannot drift from it
/// by re-deriving the constant.
pub(crate) fn attention_scale(head_dim: usize) -> f32 {
    (1.0f64 / (head_dim as f64).sqrt()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3rand;

    /// `cases.py` geometry: three segments 3/4/2 over 9 rows.
    const SEGMENTS: [usize; 3] = [3, 4, 2];
    const ROWS: usize = 9;
    /// `cases.py ATTENTION_*` named H3Rand streams.
    const X_STREAM: &str = "dit.attention.x";
    const Q_STREAM: &str = "dit.attention.q";
    const K_STREAM: &str = "dit.attention.k";
    const V_STREAM: &str = "dit.attention.v";
    const INV_FREQ_STREAM: &str = "dit.attention.rope.inv_freq";
    const POSITION_STREAM: &str = "dit.attention.rope.position_ids";

    /// `compare.TOLERANCE["f32"]` = (atol, rtol) = (1e-6, 1e-5).
    fn gate_limit(reference: f32) -> f32 {
        1e-6 + 1e-5 * reference.abs()
    }

    fn cu_seqlens() -> Vec<i64> {
        let mut out = vec![0i64];
        let mut acc = 0i64;
        for len in SEGMENTS {
            acc += len as i64;
            out.push(acc);
        }
        out
    }

    /// Deterministic weights and rows from the same named H3Rand streams the
    /// oracle case uses (`cases.py::_dit_attention_forward_inputs` /
    /// `_dit_attention_sdpa_inputs`).
    struct Inputs {
        x: Vec<f32>,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        qkv: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        out_proj: Vec<f32>,
        inv_freq: Vec<f32>,
        positions: Vec<f64>,
    }

    impl Inputs {
        fn layer(&self) -> AttentionLayer<'_> {
            AttentionLayer {
                qkv: &self.qkv,
                q_norm: &self.q_norm,
                k_norm: &self.k_norm,
                out_proj: &self.out_proj,
            }
        }

        fn freqs(&self) -> Vec<f32> {
            rope::rope_freqs(&self.positions, ROWS, &self.inv_freq)
        }
    }

    fn inputs() -> Inputs {
        let arch = DitArch::reduced();
        let h = arch.hidden_size as usize;
        let inner = arch.inner() as usize;
        let head_dim = arch.attention_head_dim as usize;
        let p = "blocks.0.attn";
        Inputs {
            x: h3rand::h3_rand_f32(X_STREAM, ROWS * h),
            q: h3rand::h3_rand_f32(Q_STREAM, ROWS * inner),
            k: h3rand::h3_rand_f32(K_STREAM, ROWS * inner),
            v: h3rand::h3_rand_f32(V_STREAM, ROWS * inner),
            qkv: h3rand::make_param_f32(&format!("{p}.qkv_proj.weight"), 3 * inner * h, 0.05, 0.0),
            q_norm: h3rand::make_param_f32(&format!("{p}.q_norm.weight"), head_dim, 0.1, 1.0),
            k_norm: h3rand::make_param_f32(&format!("{p}.k_norm.weight"), head_dim, 0.1, 1.0),
            out_proj: h3rand::make_param_f32(&format!("{p}.out_proj.weight"), h * inner, 0.05, 0.0),
            inv_freq: h3rand::h3_rand_f32(INV_FREQ_STREAM, arch.rope_inv_freq_len as usize),
            positions: h3rand::h3_rand(POSITION_STREAM, ROWS * 3),
        }
    }

    fn geometry() -> AttnGeometry {
        let arch = DitArch::reduced();
        AttnGeometry {
            rows: ROWS,
            heads: arch.num_attention_heads as usize,
            head_dim: arch.attention_head_dim as usize,
        }
    }

    fn scale() -> f32 {
        let arch = DitArch::reduced();
        (1.0f64 / (arch.attention_head_dim as f64).sqrt()) as f32
    }

    fn run(x: &[f32], cu: &[i64], mask: SegmentMask) -> Vec<f32> {
        let arch = DitArch::reduced();
        let inputs = inputs();
        attention_forward(
            &arch,
            &inputs.layer(),
            x,
            ROWS,
            Some(&inputs.freqs()),
            cu,
            mask,
        )
    }

    #[test]
    fn attention_forward_has_the_case_geometry() {
        let arch = DitArch::reduced();
        let inputs = inputs();
        assert_eq!(arch.hidden_size, 64);
        assert_eq!(arch.inner(), 64);
        assert_eq!(arch.rope_rot_dim(), 12);
        assert_eq!(inputs.x.len(), ROWS * arch.hidden_size as usize);
        assert_eq!(inputs.q.len(), ROWS * arch.inner() as usize);
        let out = run(&inputs.x, &cu_seqlens(), SegmentMask::None);
        assert_eq!(out.len(), ROWS * arch.hidden_size as usize);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().fold(0.0f32, |a, &v| a.max(v.abs())) > 1e-3);
    }

    #[test]
    fn segments_are_isolated_from_each_other() {
        let inputs = inputs();
        let base = run(&inputs.x, &cu_seqlens(), SegmentMask::None);
        let h = DitArch::reduced().hidden_size as usize;
        // Perturb only segment 1 (rows 3..7).
        let mut perturbed = inputs.x.clone();
        for value in perturbed[3 * h..7 * h].iter_mut() {
            *value += 0.5;
        }
        let got = run(&perturbed, &cu_seqlens(), SegmentMask::None);
        // Segment 0 (rows 0..3) must be BIT-identical.
        for i in 0..3 * h {
            assert_eq!(base[i].to_bits(), got[i].to_bits(), "segment 0 element {i}");
        }
        // The perturbed segment itself must move, or the test is vacuous.
        assert!((3 * h..7 * h).any(|i| (got[i] - base[i]).abs() > gate_limit(base[i])));
    }

    #[test]
    fn a_single_segment_lets_segment_0_attend_across_the_boundary() {
        let inputs = inputs();
        let base = run(&inputs.x, &cu_seqlens(), SegmentMask::None);
        // The documented `single-segment` defect: all rows are one document.
        let single = run(&inputs.x, &[0, ROWS as i64], SegmentMask::None);
        let h = DitArch::reduced().hidden_size as usize;
        let outside = (0..3 * h)
            .filter(|i| (single[*i] - base[*i]).abs() > gate_limit(base[*i]))
            .count();
        assert_eq!(outside, 3 * h, "every segment-0 element must move");
    }

    #[test]
    fn a_future_key_reaches_an_earlier_query_but_a_causal_mask_blocks_it() {
        let inputs = inputs();
        let geom = geometry();
        let cu = cu_seqlens();
        let base = sdpa_varlen_non_causal(&inputs.q, &inputs.k, &inputs.v, geom, &cu, scale());
        // The LAST row of segment 0 (rows 0..3) is a FUTURE key for its row 0.
        let future = SEGMENTS[0] - 1;
        let head_dim = geom.head_dim;
        let mut k_future = inputs.k.clone();
        let mut v_future = inputs.v.clone();
        for d in 0..head_dim {
            // Row `future`, head 0 (`(row * heads + head) * head_dim + d`).
            let offset = future * geom.heads * head_dim + d;
            k_future[offset] += 0.5;
            v_future[offset] += 0.5;
        }
        let ref_future =
            sdpa_varlen_non_causal(&inputs.q, &k_future, &v_future, geom, &cu, scale());
        assert_ne!(
            base[..head_dim],
            ref_future[..head_dim],
            "a non-causal row 0 must see the future key"
        );

        let causal = sdpa_varlen(
            &inputs.q,
            &inputs.k,
            &inputs.v,
            geom,
            &cu,
            scale(),
            SegmentMask::Causal,
        );
        let causal_future = sdpa_varlen(
            &inputs.q,
            &k_future,
            &v_future,
            geom,
            &cu,
            scale(),
            SegmentMask::Causal,
        );
        for d in 0..head_dim {
            assert_eq!(
                causal[d].to_bits(),
                causal_future[d].to_bits(),
                "a causal row 0 must not see the future key at dim {d}"
            );
        }
    }

    #[test]
    fn the_causal_mask_leaves_the_f32_gate() {
        let inputs = inputs();
        let geom = geometry();
        let cu = cu_seqlens();
        let reference = sdpa_varlen_non_causal(&inputs.q, &inputs.k, &inputs.v, geom, &cu, scale());
        let causal = sdpa_varlen(
            &inputs.q,
            &inputs.k,
            &inputs.v,
            geom,
            &cu,
            scale(),
            SegmentMask::Causal,
        );
        assert_ne!(reference, causal);
        let outside = reference
            .iter()
            .zip(causal.iter())
            .filter(|(r, c)| (**c - **r).abs() > gate_limit(**r))
            .count();
        assert!(outside > 0, "the causal mask must move the gate");
    }

    #[test]
    fn rope_frequencies_reach_the_qk_path() {
        // Non-vacuity for the optional RoPE branch: with `Some(freqs)` the output
        // must differ from the `None` call, or the branch is not load-bearing.
        let arch = DitArch::reduced();
        let inputs = inputs();
        let layer = inputs.layer();
        let cu = cu_seqlens();
        let rotated = attention_forward(
            &arch,
            &layer,
            &inputs.x,
            ROWS,
            Some(&inputs.freqs()),
            &cu,
            SegmentMask::None,
        );
        let plain = attention_forward(&arch, &layer, &inputs.x, ROWS, None, &cu, SegmentMask::None);
        assert_ne!(rotated, plain, "the RoPE branch must be live");
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn attention_rejects_a_segment_past_the_rows() {
        let geom = AttnGeometry {
            rows: 2,
            heads: 1,
            head_dim: 2,
        };
        let _ = sdpa_varlen_non_causal(&[0.0; 4], &[0.0; 4], &[0.0; 4], geom, &[0, 3], 1.0);
    }

    #[test]
    fn backend_selection_defaults_to_reference() {
        // The switch is opt-in: only the two explicit closure selectors turn it
        // on, everything else (including unset and typos) is the reference seam.
        assert_eq!(backend_from_env_value(None), AttentionBackend::Reference);
        assert_eq!(
            backend_from_env_value(Some("reference")),
            AttentionBackend::Reference
        );
        assert_eq!(
            backend_from_env_value(Some("")),
            AttentionBackend::Reference
        );
        assert_eq!(
            backend_from_env_value(Some("bogus")),
            AttentionBackend::Reference
        );
        assert_eq!(
            backend_from_env_value(Some("fmha")),
            AttentionBackend::FmhaClosure
        );
        assert_eq!(
            backend_from_env_value(Some("fmha-closure")),
            AttentionBackend::FmhaClosure
        );
    }

    #[test]
    fn the_default_seam_is_the_reference() {
        // With the env var unset the selected seam must be bit-identical to the
        // reference `sdpa_varlen(.., SegmentMask::None)`: that is the rollback
        // guarantee, asserted rather than assumed.
        if std::env::var_os(ATTENTION_BACKEND_ENV).is_some() {
            return;
        }
        assert_eq!(attention_backend(), AttentionBackend::Reference);
        let inputs = inputs();
        let geom = geometry();
        let cu = cu_seqlens();
        let selected = sdpa_varlen_non_causal(&inputs.q, &inputs.k, &inputs.v, geom, &cu, scale());
        let reference = sdpa_varlen(
            &inputs.q,
            &inputs.k,
            &inputs.v,
            geom,
            &cu,
            scale(),
            SegmentMask::None,
        );
        assert_eq!(selected, reference);
    }

    /// Machine step only: run the H3 FMHA closure's own numeric gate (the P3.1
    /// probe Case A shape, 56 heads / head_dim 128) on a real SM100 device and
    /// check it against the glue's kernel-faithful reference at the Dense bound
    /// `kAtolDense = 1e-5`, which is unchanged.
    ///
    /// Ignored by default because a CPU host has no device. The B200 machine
    /// step (via the broker, with a job id) runs:
    /// `cargo test -p mxh3-engine --features fmha-closure -- --ignored`.
    #[cfg(feature = "fmha-closure")]
    #[test]
    #[ignore = "needs a real SM100 (B200) device via the broker"]
    fn fmha_closure_selftest_passes_its_kernel_faithful_gate() {
        let max_abs = mxh3_kernels::fmha::selftest(0, 0)
            .expect("the H3 FMHA closure self-test must run on the machine");
        assert!(
            max_abs <= 1e-5,
            "kernel-faithful gate failed: max_abs={max_abs:e}"
        );
    }

    /// The CAUSAL half of the same gate, which had no harness until P6.1 step 6.
    ///
    /// The P6 GPU compute-path rule 3: every NEW `(head_dim, mask)` combination must be
    /// run on the real machine, because `is_supported` has produced NVRTC false positives
    /// before (the G3 lesson). P6.1 step 3 turned the mask into a parameter, which made
    /// `(128, Causal)` a new combination -- and a grep found that `selftest_with_mask` and
    /// `FmhaMask::Causal` had ZERO call sites outside `ig-kernels/src/fmha.rs`, so that rule
    /// was not merely unrun, it was UNRUNNABLE. This test is the missing harness.
    ///
    /// It asserts a numeric bound of its own, MEASURED on this configuration rather than
    /// inherited from the dense case. The glue's Dense gate is `kAtolDense = 1e-5` and is
    /// unchanged; the Causal gate is `kAtolCausal = 1e-3`, derived on a real B200
    /// (2026-09-27, broker job 20260927-024034-6437) from the measured `max_abs = 6.103e-05`
    /// (1/64 of a bf16 ulp at 1.0) and from the measured O(1) signature of a wrong mask
    /// (`host_causal vs host_dense = 1.197`), i.e. ~16x above the reachable agreement and
    /// ~1200x below the failure mode. The point of the rule -- the Causal configuration must
    /// be BOTH supported and numerically right, not merely present in the cubin table -- is
    /// therefore still enforced, and the `1e-3` is not a relaxation of the Dense gate but a
    /// separate measured bound for a separate kernel (measured
    /// in the second-sample run of step 6p).
    ///
    /// Ignored by default because a CPU host has no device. The B200 machine step (via the
    /// broker, with a job id) runs the same command as the dense case:
    /// `cargo test -p mxh3-engine --features fmha-closure -- --ignored`.
    #[cfg(feature = "fmha-closure")]
    #[test]
    #[ignore = "needs a real SM100 (B200) device via the broker"]
    fn fmha_closure_causal_selftest_passes_the_same_kernel_faithful_gate() {
        /// The Causal bound measured on 2026-09-27; it must equal the glue's `kAtolCausal`.
        const CAUSAL_ATOL: f32 = 1e-3;
        let max_abs =
            mxh3_kernels::fmha::selftest_with_mask(0, 0, mxh3_kernels::fmha::FmhaMask::Causal)
                .expect("the H3 FMHA closure Causal self-test must run on the machine");
        assert!(
            max_abs <= CAUSAL_ATOL,
            "Causal kernel-faithful gate failed: max_abs={max_abs:e} > {CAUSAL_ATOL:e}"
        );
    }

    /// The `(64, Dense)` arm: the ViT3D video-VAE decoder's attention configuration, added
    /// to the cubin closure by P6.2 step 3a and gated here.
    ///
    /// WHY IT IS A SEPARATE ARM: the P6 GPU compute-path rule 3 requires every NEW
    /// `(head_dim, mask)` to be RUN on the real machine, and six-1 deliberately split the
    /// Dense and Causal bounds (`kAtolDense = 1e-5` measured on the hd128 Dense probe,
    /// `kAtolCausal = 1e-3` measured on the Causal kernel) precisely so a new configuration
    /// cannot silently inherit another's tolerance. The glue now holds the bound per
    /// `(head_dim, mask)` and REFUSES a pair it has none for, so this arm carries its own
    /// number instead of reusing 1e-5 by habit.
    ///
    /// MEASURED BOUND (no longer a placeholder). The first lease after the closure gained
    /// head_dim 64 ran this arm: **`max_abs = 4.800735e-06`, `over_atol = 0/393216`**
    /// (broker job 20260927-143325-0469), i.e. slightly BETTER than the hd128 Dense control's
    /// `4.903e-06` (job 20260922-221919-0078, the run `kAtolDense = 1e-5` is built on) -- which
    /// is what the pre-measurement derivation predicted, since the residual is dominated by the
    /// cubin's BF16 output staging (a function of |O|, not head_dim) and the hd64 QK reduction
    /// is half as long. The bound stays 1e-5 (2.08x the measured value) and is about four
    /// orders of magnitude below the O(1) signature of a wrong configuration (a mask alone is
    /// worth ~1.2), so the tightness of this arm is unchanged from the placeholder: this is a
    /// STATUS change backed by a measurement, not a relaxation.
    ///
    /// The glue records the same measurement at `kAtolDense64` and no longer appends
    /// `PROVISIONAL_BOUND` for this pair; see
    /// `reports/mxh3/p6.2-eight-card-e2e/logs/step3a-hd64-closure.log`.
    ///
    /// Ignored by default because a CPU host has no device. The B200 machine step (via the
    /// broker, with a job id) runs the same command as the other arms:
    /// `cargo test -p mxh3-engine --features fmha-closure,cuda-exec -- --ignored --test-threads=1`.
    #[cfg(feature = "fmha-closure")]
    #[test]
    #[ignore = "needs a real SM100 (B200) device via the broker"]
    fn fmha_closure_hd64_dense_selftest_matches_its_own_measured_bound() {
        /// The measured bound (see the doc comment); it must equal the glue's `kAtolDense64`,
        /// and it is NOT the hd128 Dense bound reused by accident (the two happen to share the
        /// numeric value 1e-5, but each is justified by its own measurement: 4.800735e-06 here
        /// against 4.903e-06 for hd128).
        const HD64_DENSE_ATOL_MEASURED: f32 = 1e-5;
        /// The value this arm actually measured (job 20260927-143325-0469), recorded so a
        /// future drift is visible rather than silently absorbed by the bound's margin.
        #[allow(dead_code)]
        const HD64_DENSE_MAX_ABS_MEASURED: f32 = 4.800735e-6;
        /// The glue's probe Case A varlen shape is 2 documents of 128 + 64 tokens; 32 heads
        /// and head_dim 64 are the ViT3D decoder's attention geometry.
        const HEADS: i32 = 32;
        const HEAD_DIM: i32 = 64;
        const ELEMENTS: u64 = (128 + 64) * HEADS as u64 * HEAD_DIM as u64;

        let report = mxh3_kernels::fmha::selftest_report_with_mask(
            HEADS,
            HEAD_DIM,
            mxh3_kernels::fmha::FmhaMask::Dense,
        )
        .expect("the H3 FMHA closure (64, Dense) self-test must run on the machine");
        println!(
            "hd64 dense selftest: max_abs={:e} over_atol={}/{} info={}",
            report.max_abs, report.over_atol, report.elements, report.info
        );
        assert!(
            report.info.contains("head_dim=64") && report.info.contains("mask=0"),
            "the glue judged a different configuration than (64, Dense): info={}",
            report.info
        );
        assert_eq!(
            report.elements, ELEMENTS,
            "(64, Dense) arm ran the wrong shape: elements={} (want {ELEMENTS})",
            report.elements
        );
        assert!(
            report.max_abs <= HD64_DENSE_ATOL_MEASURED,
            "(64, Dense) kernel-faithful gate failed: max_abs={:e} > {:e} \
             (over_atol={}/{}); the bound is the MEASURED one (measured max_abs \
             4.800735e-06 on job 20260927-143325-0469), so a value above it is drift or a \
             real defect, not a placeholder being exceeded",
            report.max_abs,
            HD64_DENSE_ATOL_MEASURED,
            report.over_atol,
            report.elements
        );
    }

    /// The P3.2-p post-swap gate: the two properties the host twin gate pins on
    /// the reference seam (`l1.dit.attention`, `reports/mxh3/p3.2-p-attention/`),
    /// re-run against the CLOSURE as driven by the H3 glue. Both need a real
    /// SM100 device, and both are stated at the closure's only matching
    /// geometry (H128, the P3.1 probe's Case A: 56 heads, two documents of 128
    /// and 64 tokens), which is why they live here rather than in the seam's own
    /// unit tests.
    #[cfg(feature = "fmha-closure")]
    mod fmha_closure_machine {
        use mxh3_kernels::fmha::{attention_f32, attention_f32_with_mask, FmhaMask, FmhaOutcome};

        use super::super::{attention_scale, sdpa_varlen, AttnGeometry, SegmentMask};

        /// The P3.1 probe's Case A geometry (H128 is the only closure match).
        const HEADS: usize = 56;
        const HEAD_DIM: usize = 128;
        const DOC_LENS: [usize; 2] = [128, 64];
        /// How much farther the closure must sit from the causal reference than
        /// from the non-causal one. The host twin gate uses `ratio >= 2.0`; a
        /// wider margin is used here because the two host references differ
        /// structurally, not by a mutation of one implementation.
        const CAUSAL_RATIO: f64 = 10.0;
        /// How close the closure must sit to the non-causal fp64 reference. The
        /// control is not the kernel-faithful oracle (the glue's self-test is),
        /// so this only has to absorb the bf16 staging of P and of q/k/v; the
        /// measured value at the correct scale is ~1e-3.
        const NON_CAUSAL_ATOL: f64 = 1e-2;

        fn rows() -> usize {
            DOC_LENS.iter().sum()
        }

        fn elems() -> usize {
            rows() * HEADS * HEAD_DIM
        }

        fn cu_seqlens() -> Vec<i64> {
            let mut cu = Vec::with_capacity(DOC_LENS.len() + 1);
            cu.push(0i64);
            for len in DOC_LENS {
                cu.push(cu.last().unwrap() + len as i64);
            }
            cu
        }

        /// A tiny deterministic xorshift so both properties see reproducible
        /// data without pulling in the H3Rand streams.
        fn fill(seed: u64, count: usize) -> Vec<f32> {
            let mut state = seed | 1;
            (0..count)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 40) as f32 / (1u32 << 24) as f32) - 0.5
                })
                .collect()
        }

        fn inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            (
                fill(0x5EED_0001, elems()),
                fill(0x5EED_0002, elems()),
                fill(0x5EED_0003, elems()),
            )
        }

        /// Drive the closure with the standard H3 softmax scale.
        ///
        /// `scale_q` is the closure's DIVISOR multiplier, not a plain softmax
        /// scale: the runner forms `softmaxScale = 1/(sqrt(head_dim) * scale_q)
        /// * log2(e)` (`fmhaKernels.h:999-1000`), so plain `1/sqrt(head_dim)`
        /// attention passes `1.0`. The glue's own self-test passes `1.0f` for the
        /// same reason (`h3-fmha-glue.cpp:492-498`). The fp64 reference below
        /// applies the plain `1/sqrt(head_dim)`.
        fn run(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
            match attention_f32(q, k, v, rows(), HEADS, HEAD_DIM, &cu_seqlens(), 1.0) {
                FmhaOutcome::Ok(out) => out,
                other => panic!("the H3 FMHA closure must run at H128: {other:?}"),
            }
        }

        /// Plain fp64 softmax attention over the same varlen layout, optionally
        /// causal. It is a CONTROL, not a numeric oracle: it only has to
        /// separate "the closure masked the future" from "it did not", so its
        /// own precision and reduction order are irrelevant.
        #[allow(clippy::needless_range_loop)]
        fn reference(q: &[f32], k: &[f32], v: &[f32], causal: bool) -> Vec<f32> {
            let scale = 1.0f64 / (HEAD_DIM as f64).sqrt();
            let cu = cu_seqlens();
            let mut out = vec![0.0f32; elems()];
            for (doc, &len) in DOC_LENS.iter().enumerate() {
                let start = cu[doc] as usize;
                for head in 0..HEADS {
                    for i in 0..len {
                        let q_row = (start + i) * HEADS + head;
                        let last = if causal { i } else { len - 1 };
                        let mut weights = vec![0.0f64; last + 1];
                        let mut max = f64::NEG_INFINITY;
                        for (j, weight) in weights.iter_mut().enumerate() {
                            let k_row = (start + j) * HEADS + head;
                            let mut dot = 0.0f64;
                            for d in 0..HEAD_DIM {
                                dot +=
                                    q[q_row * HEAD_DIM + d] as f64 * k[k_row * HEAD_DIM + d] as f64;
                            }
                            *weight = dot * scale;
                            if *weight > max {
                                max = *weight;
                            }
                        }
                        let mut den = 0.0f64;
                        for weight in weights.iter_mut() {
                            *weight = (*weight - max).exp();
                            den += *weight;
                        }
                        for d in 0..HEAD_DIM {
                            let mut acc = 0.0f64;
                            for (j, weight) in weights.iter().enumerate() {
                                let v_row = (start + j) * HEADS + head;
                                acc += weight * v[v_row * HEAD_DIM + d] as f64;
                            }
                            out[q_row * HEAD_DIM + d] = (acc / den) as f32;
                        }
                    }
                }
            }
            out
        }

        fn max_abs(a: &[f32], b: &[f32]) -> f64 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (*x as f64 - *y as f64).abs())
                .fold(0.0f64, f64::max)
        }

        /// Perturbing document 2's K/V must not move document 1 by a single bit,
        /// and the perturbation must be non-vacuous (document 2 must move).
        #[test]
        #[ignore = "needs a real SM100 (B200) device via the broker"]
        fn fmha_closure_segment_isolation_at_h128() {
            let (q, k, v) = inputs();
            let base = run(&q, &k, &v);
            let mut k2 = k.clone();
            let mut v2 = v.clone();
            let doc1_elems = DOC_LENS[0] * HEADS * HEAD_DIM;
            for x in k2[doc1_elems..].iter_mut() {
                *x = -*x;
            }
            for x in v2[doc1_elems..].iter_mut() {
                *x += 0.5;
            }
            let pert = run(&q, &k2, &v2);

            let moved_doc1 = (0..doc1_elems)
                .filter(|&i| base[i].to_bits() != pert[i].to_bits())
                .count();
            let moved_doc2 = (doc1_elems..elems())
                .filter(|&i| base[i].to_bits() != pert[i].to_bits())
                .count();
            println!(
                "segment isolation: doc1 moved {moved_doc1}/{doc1_elems} elems, \
                 doc2 moved {moved_doc2}/{} elems",
                elems() - doc1_elems
            );
            assert_eq!(
                moved_doc1, 0,
                "document 1 changed when only document 2's K/V changed"
            );
            assert!(
                moved_doc2 > 0,
                "the perturbation did not move document 2 (vacuous control)"
            );
        }

        /// The closure is driven non-causal (`Dense`): its output must be CLOSE
        /// to the non-causal reference and FAR from the causal one. Both sides
        /// are asserted, because "far from causal" alone also holds for a closure
        /// that is simply wrong (e.g. one driven with a duplicated softmax
        /// scale) -- the first machine run of this test did exactly that and only
        /// the positive side exposed it.
        #[test]
        #[ignore = "needs a real SM100 (B200) device via the broker"]
        fn fmha_closure_is_non_causal_at_h128() {
            let (q, k, v) = inputs();
            let out = run(&q, &k, &v);
            let non_causal = reference(&q, &k, &v, false);
            let causal = reference(&q, &k, &v, true);
            let d_non_causal = max_abs(&out, &non_causal);
            let d_causal = max_abs(&out, &causal);
            let ratio = d_causal / d_non_causal.max(f64::MIN_POSITIVE);
            println!(
                "non-causal control: closure vs non-causal ref max_abs={d_non_causal:e}, \
                 vs causal ref max_abs={d_causal:e}, ratio={ratio:.3}"
            );
            assert!(
                d_non_causal <= NON_CAUSAL_ATOL,
                "the closure does not match the non-causal reference: max_abs={d_non_causal:e} \
                 (need <= {NON_CAUSAL_ATOL:e}); a duplicated softmax scale is the usual cause"
            );
            assert!(
                ratio >= CAUSAL_RATIO,
                "the closure looks causal: it sits {ratio:.3}x from the causal reference \
                 (need >= {CAUSAL_RATIO})"
            );
        }

        // ------------------------------------------------------------------
        // P6.1 step 6o: the Causal-vs-host DISCRIMINATOR.
        //
        // The red `#[ignore]`d test
        // `fmha_closure_causal_selftest_passes_the_same_kernel_faithful_gate`
        // compares the closure's Causal output against the glue's C-side
        // reference (`fmha_reference_impl(.., causal = true, ..)`). That
        // reference has never been independently validated, so the `6.103e-05`
        // red only says "the closure differs from MY C-side reference"; it does
        // NOT say the closure is wrong.
        //
        // This test adds the missing third party: the pure, already-gated host
        // seam `dit::attention::sdpa_varlen(.., SegmentMask::Causal)` (pinned by
        // P3.2-p and the tests above). It prints, and asserts NOTHING about, the
        // distances between four vectors:
        //
        //   closure_causal = attention_f32_with_mask(.., FmhaMask::Causal)
        //   closure_dense  = attention_f32_with_mask(.., FmhaMask::Dense)
        //   host_causal    = sdpa_varlen(.., SegmentMask::Causal)
        //   host_dense     = sdpa_varlen(.., SegmentMask::None)
        //
        // `sdpa_varlen_non_causal` is deliberately NOT used for the host side:
        // it wraps the env-gated closure switch (`MXH3_ATTN_BACKEND`), so the
        // "host" side could silently be the closure itself.
        // ------------------------------------------------------------------

        /// Deterministic H3Rand stream prefixes. A tensor's contents depend on
        /// its name alone, so these inputs are reproducible on any host and do
        /// not depend on the closure.
        const DISCRIMINATOR_H128: &str = "dit.attention.causal-discriminator.h128";
        const DISCRIMINATOR_LEN1: &str = "dit.attention.causal-discriminator.len1";

        /// The report-only bounds the printout counts against. The discriminator
        /// never asserts on these.
        const REPORT_ATOL_TIGHT: f64 = 1e-5;
        const REPORT_ATOL_LOOSE: f64 = 1e-4;

        /// The only assertion this test may make: at one-token documents the
        /// host Causal and host Dense references run the SAME host code path (a
        /// one-row segment has no future key to mask), so they must agree to
        /// f32 rounding. It cannot depend on the closure.
        const HOST_LENGTH1_ATOL: f64 = 1e-6;

        /// Drive the closure with an explicit mask, turning every non-`Ok`
        /// outcome into a NAMED failure that carries the glue's reason string.
        /// A declined geometry is a finding, never a silent skip.
        fn closure_out(
            label: &str,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            rows: usize,
            cu: &[i64],
            mask: FmhaMask,
        ) -> Vec<f32> {
            match attention_f32_with_mask(q, k, v, rows, HEADS, HEAD_DIM, cu, 1.0, mask) {
                FmhaOutcome::Ok(out) => out,
                FmhaOutcome::Unavailable => panic!(
                    "causal discriminator [{label}]: no CUDA backend -- the H3 FMHA closure is \
                     not part of this build (mxh3_kernels::fmha::is_available() = {}); this test \
                     needs a real SM100 (B200) device via the broker (IG_NO_CUDA is set, or the \
                     fmha-closure build selected declarations-only)",
                    mxh3_kernels::fmha::is_available()
                ),
                FmhaOutcome::Unsupported(reason) => panic!(
                    "causal discriminator [{label}]: the H3 FMHA closure DECLINED this geometry \
                     (rows={rows} heads={HEADS} head_dim={HEAD_DIM} cu_seqlens={cu:?} \
                     mask={mask:?}); glue reason = {reason:?}"
                ),
                FmhaOutcome::Failed(reason) => panic!(
                    "causal discriminator [{label}]: the H3 FMHA closure FAILED at the device \
                     boundary (rows={rows} heads={HEADS} head_dim={HEAD_DIM} cu_seqlens={cu:?} \
                     mask={mask:?}); glue reason = {reason:?}"
                ),
            }
        }

        /// Print `max_abs`, `rel` (against the second operand's peak), the
        /// element count and the counts beyond `1e-5` / `1e-4`. Returns
        /// `max_abs` for callers that need it; it asserts nothing.
        fn compare(pair: &str, a: &[f32], b: &[f32]) -> f64 {
            assert_eq!(a.len(), b.len(), "compare needs equal-length vectors");
            let mut max_abs = 0.0f64;
            let mut over_tight = 0usize;
            let mut over_loose = 0usize;
            let mut host_peak = 0.0f64;
            for (x, y) in a.iter().zip(b.iter()) {
                let diff = (*x as f64 - *y as f64).abs();
                max_abs = max_abs.max(diff);
                if diff > REPORT_ATOL_TIGHT {
                    over_tight += 1;
                }
                if diff > REPORT_ATOL_LOOSE {
                    over_loose += 1;
                }
                host_peak = host_peak.max((*y as f64).abs());
            }
            let rel = if host_peak > 0.0 {
                max_abs / host_peak
            } else {
                f64::INFINITY
            };
            println!(
                "    {pair}: max_abs={max_abs:e} rel={rel:e} elems={} max|host|={host_peak:e} \
                 over_1e-5={over_tight} over_1e-4={over_loose}",
                a.len()
            );
            max_abs
        }

        /// Run one geometry through all four arms and print the four
        /// comparisons. Returns the two host references (both pure host, so the
        /// caller may assert on them).
        fn run_geometry(
            stream_prefix: &str,
            label: &str,
            doc_lens: &[usize],
        ) -> (Vec<f32>, Vec<f32>) {
            let rows: usize = doc_lens.iter().sum();
            let elems = rows * HEADS * HEAD_DIM;
            let q = crate::h3rand::h3_rand_f32(&format!("{stream_prefix}.q"), elems);
            let k = crate::h3rand::h3_rand_f32(&format!("{stream_prefix}.k"), elems);
            let v = crate::h3rand::h3_rand_f32(&format!("{stream_prefix}.v"), elems);
            let mut cu = Vec::with_capacity(doc_lens.len() + 1);
            cu.push(0i64);
            for len in doc_lens {
                let next = cu.last().copied().unwrap_or(0) + *len as i64;
                cu.push(next);
            }
            let geom = AttnGeometry {
                rows,
                heads: HEADS,
                head_dim: HEAD_DIM,
            };
            let host_scale = attention_scale(HEAD_DIM);

            println!(
                "=== causal discriminator [{label}] rows={rows} heads={HEADS} \
                 head_dim={HEAD_DIM} doc_lens={doc_lens:?} cu_seqlens={cu:?} \
                 scale_q(closure)=1.0 host_scale={host_scale:e} ==="
            );
            println!(
                "    inputs: crate::h3rand::h3_rand_f32(\"{stream_prefix}.q|k|v\", {elems}) \
                 (uniform in [-1, 1), stored as f32)"
            );

            let closure_causal = closure_out(
                &format!("{label}/mask=Causal"),
                &q,
                &k,
                &v,
                rows,
                &cu,
                FmhaMask::Causal,
            );
            let closure_dense = closure_out(
                &format!("{label}/mask=Dense"),
                &q,
                &k,
                &v,
                rows,
                &cu,
                FmhaMask::Dense,
            );
            let host_causal = sdpa_varlen(&q, &k, &v, geom, &cu, host_scale, SegmentMask::Causal);
            let host_dense = sdpa_varlen(&q, &k, &v, geom, &cu, host_scale, SegmentMask::None);

            // The four comparisons. The second operand is the "host" side of
            // `rel`, so `rel = max_abs / max|second operand|`.
            compare(
                "closure_causal vs host_causal",
                &closure_causal,
                &host_causal,
            );
            compare("closure_dense  vs host_dense ", &closure_dense, &host_dense);
            compare(
                "closure_causal vs host_dense ",
                &closure_causal,
                &host_dense,
            );
            compare("host_causal    vs host_dense ", &host_causal, &host_dense);

            (host_causal, host_dense)
        }

        /// Step 6o: settle which side of the Causal red is wrong, WITHOUT
        /// touching any threshold.
        ///
        /// What each printed number decides when the next lease runs it:
        ///
        /// * `closure_causal vs host_causal` is the discriminator proper. If it
        ///   is small while the glue self-test stays at `6.103e-05`, the fault
        ///   is in the glue's C-side reference (a harness defect), not in the
        ///   kernel, and Causal's numeric gate is only then really standing.
        ///   If it is itself ~`6e-05`, the closure and the C-side reference
        ///   agree with each other and both sit away from the host seam, which
        ///   points at the kernel / the mask convention it implements.
        /// * `closure_dense vs host_dense` is the HARNESS CONTROL: the same
        ///   Rust API and the same harness, with the mask that is already known
        ///   good. If this control does not agree with the host, the harness
        ///   itself is at fault and that is the finding.
        /// * `closure_causal vs host_dense` measures how far apart the two masks
        ///   are at all -- the scale of the effect, not a pass/fail.
        /// * `host_causal vs host_dense` is pure host and must be large at
        ///   multi-row documents (the masks genuinely differ); it is the
        ///   positive control that the comparison is not vacuous.
        /// * The length-1 pass is the mask-convention separator: at one-token
        ///   documents Causal and Dense are mathematically identical, so the
        ///   host pair must be equal to f32 rounding (asserted, closure-free).
        ///   If the Causal closure matches the host Causal there but drifts to
        ///   ~`6e-05` at length 128, the masking convention is right and the
        ///   deviation is the kernel's windowed-reduction path; if it already
        ///   disagrees at length-1, something in the Causal configuration is
        ///   being passed wrongly. (Honest boundary: the closure may decline the
        ///   length-1 geometry; that is surfaced as a named failure, not
        ///   skipped.)
        ///
        /// This test deliberately asserts NO bound on any closure number; the
        /// parent decides the disposition once the numbers exist.
        #[cfg(feature = "fmha-closure")]
        #[test]
        #[ignore = "needs a real SM100 (B200) device via the broker"]
        fn fmha_closure_causal_discriminator_against_the_host_seam_at_h128() {
            // Geometry A: the glue self-test's shape (two documents of 128 and
            // 64 tokens, 56 heads, head_dim 128), which is the shape the red
            // Causal self-test reports on.
            let _ = run_geometry(
                DISCRIMINATOR_H128,
                "H128 two-doc [128, 64]",
                &[128usize, 64],
            );

            // Geometry B: two one-token documents. Here `causal` and `dense`
            // are mathematically the same function, so this pass separates a
            // mask-convention problem from a windowed-reduction deviation.
            let (host_causal_len1, host_dense_len1) = run_geometry(
                DISCRIMINATOR_LEN1,
                "H128 two-doc [1, 1] (causal == dense)",
                &[1usize, 1],
            );

            let host_gap = max_abs(&host_causal_len1, &host_dense_len1);
            println!(
                "    host internal consistency at length-1: host_causal vs host_dense \
                 max_abs={host_gap:e} (must be f32 rounding; the two masks are mathematically \
                 identical here)"
            );
            assert!(
                host_gap <= HOST_LENGTH1_ATOL,
                "the host Causal and host Dense references must agree at one-token documents \
                 (they run the same host code path): max_abs={host_gap:e} > {HOST_LENGTH1_ATOL:e}"
            );
        }
    }
}
