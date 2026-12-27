//! DSA (lightning) indexer scoring, causal masking and top-k selection.
//!
//! Semantics come from the Phase 2 oracle twins (the internal `hy4f_ref.py`,
//! read directly during the design review):
//!
//!   * `dsa_index_scores:330` -- q/k projections, LayerNorm for k (with bias, eps 1e-6),
//!     **interleaved RoPE on the first 64 dims**, `relu((q.k) / sqrt(128))`, per-head
//!     weights `w = weights_proj(x) / sqrt(32)` (fp32), `score = sum_h w_h * raw_h`,
//!     returned as f32 `[S, T]` after f64 arithmetic;
//!   * `causal_index_mask:361` -- `key_pos <= query_pos + query_offset`;
//!   * `dsa_topk:368` -- mask, **stable** descending sort, take k, return **ascending**
//!     indices (set semantics). The stable sort is what makes ties resolve to the
//!     lowest index, which is a contract, not an implementation detail: the design
//!     makes the index *set* an EXACT gate.
//!
//! Averages are f64 here because the twin is f64; the final score is narrowed once to
//! f32 like the twin does.
//!
//! "The first 64 dims" are those of each head as these functions receive it. Hy4f's checkpoint
//! stores an indexer head as `[content (64) | rope (64)]`; the engine's loader moves the rope
//! half to the front (hy4f-engine `weights::indexer_layout`, as SGLang's
//! `permute_hyv4_indexer_weight` does), so the rotation here acts on the checkpoint's dims
//! 64..128.

use super::dequant::{bf16_to_f32, f32_to_bf16_rne};
use super::rope::{apply_rope_interleaved_host, RopeLayout, ROPE_DIM};
use super::{Fp8Error, Fp8Result};

/// Order policy for windows that fit entirely in the selection width.
/// Longer windows retain the legacy selection algorithm and ordering contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AllSelectedOrder {
    #[default]
    Legacy,
    Ascending,
}

impl AllSelectedOrder {
    /// Parse an explicit policy without mutating process state.
    pub fn parse(text: Option<&str>) -> Fp8Result<Self> {
        match text {
            None | Some("legacy") => Ok(Self::Legacy),
            Some("ascending") => Ok(Self::Ascending),
            _ => Err(Fp8Error::InvalidArgument(
                "HY4F_DSA_ALL_SELECTED_ORDER must be ascending or legacy",
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Ascending => "ascending",
        }
    }
}

/// `index_topk` (config).
pub const INDEX_TOPK: u32 = 2048;
/// `index_n_heads` (config).
pub const INDEX_N_HEADS: u32 = 32;
/// `index_head_dim` (config).
pub const INDEX_HEAD_DIM: u32 = 128;
/// `indexer.k_norm` epsilon (LayerNorm, with bias).
pub const INDEX_K_NORM_EPS: f32 = 1e-6;

/// `key_pos <= query_pos + query_offset`, row-major `[seq_len, key_len]`, 0/1.
pub fn causal_mask(seq_len: u32, key_len: u32, query_offset: u32) -> Vec<u8> {
    let mut mask = vec![0u8; seq_len as usize * key_len as usize];
    for q in 0..seq_len as usize {
        let qpos = q as u64 + query_offset as u64;
        for k in 0..key_len as usize {
            mask[q * key_len as usize + k] = if (k as u64) <= qpos { 1 } else { 0 };
        }
    }
    mask
}

/// LayerNorm over a row (mean/variance in f64, affine in f32), matching the oracle.
fn layer_norm_row(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) -> Fp8Result<()> {
    if x.len() != w.len() || x.len() != b.len() || x.len() != out.len() {
        return Err(Fp8Error::InvalidArgument("layer_norm row width mismatch"));
    }
    let n = x.len() as f64;
    let mut mean = 0.0f64;
    for v in x {
        if !v.is_finite() {
            return Err(Fp8Error::InvalidArgument(
                "non-finite value in indexer k_norm input",
            ));
        }
        mean += *v as f64;
    }
    mean /= n;
    let mut var = 0.0f64;
    for v in x {
        let d = *v as f64 - mean;
        var += d * d;
    }
    var /= n;
    let inv = 1.0f64 / (var + eps as f64).sqrt();
    for i in 0..x.len() {
        out[i] = (((x[i] as f64 - mean) * inv) as f32) * w[i] + b[i];
    }
    Ok(())
}

/// The q/k projections and the `k_norm` LayerNorm, into scratch (the prepare half).
///
/// This is the host twin of the device `hy4f_indexer_prepare` kernel
/// (`cuda/hy4f_indexer.cu`): `q = q_resid @ wq_b^T` as `[seq_len * 32, 128]` and
/// `k = LayerNorm(hidden @ wk^T)` as `[key_len, 128]`, both f64-accumulated and narrowed
/// to f32 exactly like the fused twin did before the split.
///
/// **The two halves are separate on purpose.** The indexer rotates the first 64 dims
/// of both scratch buffers *between* the projection and the score, so a fused entry point
/// has no place to insert that rotation -- which is how the first device indexer ended up scoring
/// unrotated q/k. The caller now owns that step:
///
/// ```text
/// let (mut q, k) = indexer_prepare_host(...)?;
/// // q is [seq_len * 32, 128]: expand the per-position table to one 64-value row per
/// // head and rotate every head, not only head 0 of each [seq_len, 32 * 128] row.
/// apply_rope_interleaved_host(&mut q_heads, cos_heads, sin_heads, seq_len * 32, 128,
///                             IndexerRopeFirst)?;
/// apply_rope_interleaved_host(&mut k, cos, sin, key_len, 128, IndexerRopeFirst)?;
/// let scores = indexer_scores_only_host(hidden, weights_proj, &q, &k, ...)?;
/// ```
#[allow(clippy::too_many_arguments)]
pub fn indexer_prepare_host(
    hidden: &[f32],
    q_resid: &[f32],
    wq_b: &[f32],
    wk: &[f32],
    k_norm_w: &[f32],
    k_norm_b: &[f32],
    seq_len: u32,
    key_len: u32,
    hidden_dim: u32,
    q_lora: u32,
) -> Fp8Result<(Vec<f32>, Vec<f32>)> {
    let s = seq_len as usize;
    let t = key_len as usize;
    let d = INDEX_HEAD_DIM as usize;
    let nh = INDEX_N_HEADS as usize;
    let hd = hidden_dim as usize;
    let ql = q_lora as usize;
    if s == 0 || t == 0 {
        return Err(Fp8Error::InvalidArgument("empty indexer input"));
    }
    if hd == 0 || ql == 0 {
        return Err(Fp8Error::InvalidArgument(
            "indexer projections need non-zero widths",
        ));
    }
    if hidden.len() < t * hd {
        return Err(Fp8Error::InvalidArgument(
            "hidden shorter than [key_len, hidden_dim]",
        ));
    }
    if q_resid.len() < s * ql {
        return Err(Fp8Error::InvalidArgument(
            "q_resid shorter than [seq_len, q_lora]",
        ));
    }
    if wq_b.len() != nh * d * ql {
        return Err(Fp8Error::InvalidArgument("wq_b must be [32 * 128, q_lora]"));
    }
    if wk.len() != d * hd {
        return Err(Fp8Error::InvalidArgument("wk must be [128, hidden_dim]"));
    }
    if k_norm_w.len() != d || k_norm_b.len() != d {
        return Err(Fp8Error::InvalidArgument(
            "k_norm must have index_head_dim entries",
        ));
    }

    // q = q_resid @ wq_b^T -> [S, 32, 128]
    let mut q = vec![0.0f32; s * nh * d];
    for row in 0..s {
        for h in 0..nh {
            for i in 0..d {
                let wrow = h * d + i;
                let mut acc = 0.0f64;
                for c in 0..ql {
                    acc += q_resid[row * ql + c] as f64 * wq_b[wrow * ql + c] as f64;
                }
                q[(row * nh + h) * d + i] = acc as f32;
            }
        }
    }
    // k = LayerNorm(hidden @ wk^T) -> [T, 128] (single head, broadcast to all heads)
    let mut k = vec![0.0f32; t * d];
    let mut k_row = vec![0.0f32; d];
    for row in 0..t {
        for i in 0..d {
            let mut acc = 0.0f64;
            for c in 0..hd {
                acc += hidden[row * hd + c] as f64 * wk[i * hd + c] as f64;
            }
            k_row[i] = acc as f32;
        }
        layer_norm_row(
            &k_row,
            k_norm_w,
            k_norm_b,
            INDEX_K_NORM_EPS,
            &mut k[row * d..(row + 1) * d],
        )?;
    }
    Ok((q, k))
}

/// The per-query scores from already-projected (and already rotated) q/k scratch.
///
/// Host twin of `hy4f_indexer_scores`: `raw = relu((q.k) / sqrt(128))`, per-head weights
/// `w = weights_proj(x) / sqrt(32)`, `score = sum_h w_h * raw_h`, narrowed to f32 once.
/// `q_scratch` is `[seq_len * 32, 128]`, `k_scratch` is `[key_len, 128]`, `hidden` supplies
/// the per-query rows the head weights are projected from.
#[allow(clippy::too_many_arguments)]
pub fn indexer_scores_only_host(
    hidden: &[f32],
    weights_proj: &[f32],
    q_scratch: &[f32],
    k_scratch: &[f32],
    seq_len: u32,
    key_len: u32,
    hidden_dim: u32,
) -> Fp8Result<Vec<f32>> {
    let s = seq_len as usize;
    let t = key_len as usize;
    let d = INDEX_HEAD_DIM as usize;
    let nh = INDEX_N_HEADS as usize;
    let hd = hidden_dim as usize;
    if s == 0 || t == 0 {
        return Err(Fp8Error::InvalidArgument("empty indexer input"));
    }
    if hd == 0 {
        return Err(Fp8Error::InvalidArgument(
            "indexer scoring needs a non-zero hidden width",
        ));
    }
    if hidden.len() < s * hd {
        return Err(Fp8Error::InvalidArgument(
            "hidden shorter than [seq_len, hidden_dim]",
        ));
    }
    if weights_proj.len() != nh * hd {
        return Err(Fp8Error::InvalidArgument(
            "weights_proj must be [32, hidden_dim]",
        ));
    }
    if q_scratch.len() < s * nh * d {
        return Err(Fp8Error::InvalidArgument(
            "q scratch shorter than [S * 32, 128]",
        ));
    }
    if k_scratch.len() < t * d {
        return Err(Fp8Error::InvalidArgument("k scratch shorter than [T, 128]"));
    }

    // raw = relu(q.k / sqrt(128)); score = sum_h w_h * raw_h
    let scale = 1.0f64 / (d as f64).sqrt();
    let wscale = 1.0f64 / (nh as f64).sqrt();
    let mut scores = vec![0.0f32; s * t];
    for row in 0..s {
        // per-head weights
        let mut w = vec![0.0f64; nh];
        for h in 0..nh {
            let mut acc = 0.0f64;
            for c in 0..hd {
                acc += hidden[row * hd + c] as f64 * weights_proj[h * hd + c] as f64;
            }
            w[h] = acc * wscale;
        }
        for col in 0..t {
            let mut acc = 0.0f64;
            for h in 0..nh {
                let mut dot = 0.0f64;
                for i in 0..d {
                    dot += q_scratch[(row * nh + h) * d + i] as f64 * k_scratch[col * d + i] as f64;
                }
                let raw = (dot * scale).max(0.0);
                acc += w[h] * raw;
            }
            scores[row * t + col] = acc as f32;
        }
    }
    Ok(scores)
}

/// The indexer's per-query scores, f32 `[seq_len, key_len]`.
///
/// `hidden` is `[seq_len, hidden_dim]` (used for both `wk` and `weights_proj`),
/// `q_resid` is `[seq_len, q_lora]`, `wq_b` is `[32*128, q_lora]`, `wk` is
/// `[128, hidden_dim]`, `weights_proj` is `[32, hidden_dim]`. `rope` is an optional
/// `(cos, sin)` pair for `seq_len` positions applied to the first 64 dims.
///
/// This fused form is kept for the existing callers (the indexer oracle A/B and the CLI device
/// line); it is now exactly [`indexer_prepare_host`] -> optional rope ->
/// [`indexer_scores_only_host`], so the split above cannot drift from it. A **decode** step
/// must not use it: its key rows are the cached ones, not a re-projection of `hidden`, so it
/// uses the two halves directly.
#[allow(clippy::too_many_arguments)]
pub fn indexer_scores_host(
    hidden: &[f32],
    q_resid: &[f32],
    wq_b: &[f32],
    wk: &[f32],
    k_norm_w: &[f32],
    k_norm_b: &[f32],
    weights_proj: &[f32],
    seq_len: u32,
    key_len: u32,
    rope: Option<(&[f32], &[f32])>,
) -> Fp8Result<Vec<f32>> {
    let s = seq_len as usize;
    let t = key_len as usize;
    let d = INDEX_HEAD_DIM as usize;
    let nh = INDEX_N_HEADS as usize;
    if s == 0 || t == 0 {
        return Err(Fp8Error::InvalidArgument("empty indexer input"));
    }
    if !wk.len().is_multiple_of(d) {
        return Err(Fp8Error::InvalidArgument(
            "wk row width must be a multiple of 128",
        ));
    }
    let hidden_dim = wk.len() / d;
    if hidden.len() < s * hidden_dim + t * hidden_dim {
        return Err(Fp8Error::InvalidArgument(
            "hidden shorter than [seq_len+key_len, hidden_dim]",
        ));
    }
    if !wq_b.len().is_multiple_of(nh * d) {
        return Err(Fp8Error::InvalidArgument(
            "wq_b rows must be a multiple of 32*128",
        ));
    }
    let q_lora = wq_b.len() / (nh * d);
    let (mut q, mut k) = indexer_prepare_host(
        hidden,
        q_resid,
        wq_b,
        wk,
        k_norm_w,
        k_norm_b,
        seq_len,
        key_len,
        hidden_dim as u32,
        q_lora as u32,
    )?;
    if let Some((cos, sin)) = rope {
        if cos.len() < s * 64 || sin.len() < s * 64 || cos.len() < t * 64 || sin.len() < t * 64 {
            return Err(Fp8Error::InvalidArgument(
                "rope table shorter than [rows, 64]",
            ));
        }
        // The indexer scores all `index_heads` heads, so the query rotation must cover the
        // first 64 dims of EVERY head, not only the first head of each `[seq_len, nh * d]`
        // row. Upstream rotates `q.view(B, S, H, D)[..., :qk_rope_head_dim]` with cos/sin
        // broadcast over the head axis (`refs/tf_glm_moe_dsa.py:226-234`).
        // `apply_rope_interleaved_host` reads one 64-wide table row per row it rotates
        // (`cos[r*64..(r+1)*64]`), so the per-position table is expanded to one row per head
        // and the query is rotated as `seq_len * nh` rows of `d`. Passing `seq_len` rows of
        // `nh * d` instead touches only head 0 of each query row.
        let rope = ROPE_DIM as usize;
        let q_rows = s * nh;
        let mut q_cos = Vec::with_capacity(q_rows * rope);
        let mut q_sin = Vec::with_capacity(q_rows * rope);
        for r in 0..q_rows {
            let p = r / nh;
            q_cos.extend_from_slice(&cos[p * rope..(p + 1) * rope]);
            q_sin.extend_from_slice(&sin[p * rope..(p + 1) * rope]);
        }
        apply_rope_interleaved_host(
            &mut q,
            &q_cos,
            &q_sin,
            q_rows as u32,
            d as u32,
            RopeLayout::IndexerRopeFirst,
        )?;
        // the indexer rotates only the first 64 of each 128-wide head, so a row of
        // 128 dims is rotated with the head's own table row
        apply_rope_interleaved_host(
            &mut k,
            cos,
            sin,
            key_len,
            d as u32,
            RopeLayout::IndexerRopeFirst,
        )?;
    }
    indexer_scores_only_host(
        hidden,
        weights_proj,
        &q,
        &k,
        seq_len,
        key_len,
        hidden_dim as u32,
    )
}

/// Top-k key indices per query row as a **fixed-width** `[seq_len, k]` buffer, each row
/// ascending, ties resolved to the lowest index.
///
/// `mask[i] != 0` means key `i` is visible. Two properties are contract, not
/// implementation detail:
///
///   * the width is `k = min(topk, key_len)` for *every* row, because a device kernel
///     indexes this buffer with a uniform stride. The oracle does the same (numpy
///     `argsort(...)[:, :k]`), and the first test run failed precisely because this
///     implementation returned a variable-length row;
///   * ties (including the masked-out entries, which are all `-inf`) keep ascending
///     index order, so the selected set is the `k` lowest indices among equals.
///
/// Consequently a row with `v < k` visible keys carries its true selections first and
/// then masked positions; those have score `-inf`, so any downstream softmax gives them
/// zero weight -- padding is safe by construction rather than by convention.
pub fn topk_indices_host(
    scores: &[f32],
    mask: &[u8],
    seq_len: u32,
    key_len: u32,
    topk: u32,
) -> Fp8Result<Vec<u32>> {
    let s = seq_len as usize;
    let t = key_len as usize;
    if s == 0 || t == 0 {
        return Err(Fp8Error::InvalidArgument("empty top-k input"));
    }
    if topk == 0 || topk > INDEX_TOPK {
        return Err(Fp8Error::InvalidArgument("topk must be in 1..=index_topk"));
    }
    if scores.len() < s * t || mask.len() < s * t {
        return Err(Fp8Error::InvalidArgument(
            "scores/mask shorter than [seq_len, key_len]",
        ));
    }
    let k = (topk as usize).min(t);
    let mut out = Vec::with_capacity(s * k);
    for row in 0..s {
        // Masked entries rank as -inf, exactly like the oracle; comparing them to each
        // other is Equal, which the comparator resolves by ascending index.
        let key_score = |c: usize| -> f32 {
            if mask[row * t + c] != 0 {
                scores[row * t + c]
            } else {
                f32::NEG_INFINITY
            }
        };
        let mut order: Vec<usize> = (0..t).collect();
        order.sort_by(|&a, &b| match key_score(b).partial_cmp(&key_score(a)) {
            Some(std::cmp::Ordering::Equal) | None => a.cmp(&b),
            Some(ord) => ord,
        });
        let mut picked: Vec<u32> = order[..k].iter().map(|&c| c as u32).collect();
        picked.sort_unstable();
        out.extend_from_slice(&picked);
    }
    Ok(out)
}

/// Monotone unsigned key for a finite f32: unsigned comparison then follows float
/// order, which is what lets the threshold search below run as a plain integer binary
/// search (and is the same trick the device kernel will use).
fn monotone_key(x: f32) -> u32 {
    let bits = x.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// Threshold-binary-search top-k: the algorithm the device kernel will use.
///
/// It must agree element for element with [`topk_indices_host`] (which mirrors the
/// oracle's stable sort), ties included. Masked entries take key 0, below every finite
/// or infinite value, so they are selected last -- which is exactly the oracle's row
/// padding for rows with fewer visible keys than `k`.
///
/// Prototyped on the host on purpose: the fixture proves the algorithm before it is
/// written in CUDA, where a wrong tie rule is invisible until a hardware cycle.
pub fn topk_indices_threshold_host(
    scores: &[f32],
    mask: &[u8],
    seq_len: u32,
    key_len: u32,
    topk: u32,
) -> Fp8Result<Vec<u32>> {
    let s = seq_len as usize;
    let t = key_len as usize;
    if s == 0 || t == 0 {
        return Err(Fp8Error::InvalidArgument("empty top-k input"));
    }
    if topk == 0 || topk > INDEX_TOPK {
        return Err(Fp8Error::InvalidArgument("topk must be in 1..=index_topk"));
    }
    if scores.len() < s * t || mask.len() < s * t {
        return Err(Fp8Error::InvalidArgument(
            "scores/mask shorter than [seq_len, key_len]",
        ));
    }
    let k = (topk as usize).min(t);
    let mut out = Vec::with_capacity(s * k);
    let mut keys = vec![0u32; t];
    for row in 0..s {
        for col in 0..t {
            let v = scores[row * t + col];
            if !v.is_finite() {
                return Err(Fp8Error::InvalidArgument(
                    "non-finite score cannot be ranked",
                ));
            }
            keys[col] = if mask[row * t + col] != 0 {
                monotone_key(v)
            } else {
                0
            };
        }
        // largest threshold whose count(key >= threshold) is still >= k
        let (mut lo, mut hi) = (0u32, u32::MAX);
        while lo < hi {
            let mid = lo + (hi - lo) / 2 + 1;
            let count = keys.iter().filter(|&&x| x >= mid).count();
            if count >= k {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let threshold = lo;
        let mut picked: Vec<u32> = Vec::with_capacity(k);
        for (col, &key) in keys.iter().enumerate() {
            if key > threshold && picked.len() < k {
                picked.push(col as u32);
            }
        }
        // ties at the threshold are taken by ascending index until exactly k
        for (col, &key) in keys.iter().enumerate() {
            if picked.len() >= k {
                break;
            }
            if key == threshold && threshold != 0 {
                picked.push(col as u32);
            }
        }
        // rows with fewer than k visible keys: the remainder is the masked positions,
        // ascending, exactly like the oracle's padding
        if picked.len() < k {
            for (col, &key) in keys.iter().enumerate() {
                if picked.len() >= k {
                    break;
                }
                if key == 0 && threshold == 0 {
                    picked.push(col as u32);
                }
            }
        }
        picked.sort_unstable();
        picked.truncate(k);
        out.extend_from_slice(&picked);
    }
    Ok(out)
}

/// Verdict of comparing a candidate top-k index set against a reference under a score
/// tolerance (U-W4-2: the boundary between the EXACT set gate D6 and the score drift gate
/// D5).
///
/// The exact-set gate is only *decidable* where scores are separated by more than the
/// allowed score error. With D5 (`rtol=atol=5e-4` for fp32) a boundary gap of less than
/// `eps` can flip the selected index through rounding alone, so the rule is:
///
///   * `violations` -- a candidate index more than `eps` below the boundary score, or a
///     reference index more than `eps` above the boundary that the candidate skipped.
///     **Any violation fails the gate** (`pinned_ok == false`);
///   * `ambiguous` -- indices whose score lies within `eps` of the boundary score: any
///     choice among them is accepted, but the caller must **record how many** (on real
///     data a non-zero count is an observation about the data, not a failure);
///   * everything else is pinned and must agree exactly.
///
/// `eps = 0.0` gives the strict behaviour: only exactly-equal scores are ambiguous, and
/// since both paths break ties by the lowest index the strict comparison still holds.
#[derive(Clone, Debug, PartialEq)]
pub struct TopkSetVerdict {
    /// True when no candidate index is more than `eps` below the boundary.
    pub pinned_ok: bool,
    /// Indices within `eps` of the boundary score, ascending (ties included).
    pub ambiguous: Vec<u32>,
    /// Candidate indices that are more than `eps` below the boundary, or reference
    /// indices more than `eps` above it that were not selected, ascending.
    pub violations: Vec<u32>,
}

/// Compare `candidate` (already selected indices of one row) against `reference` scores
/// with tolerance `eps`. See [`TopkSetVerdict`].
pub fn topk_set_verdict(
    reference: &[f32],
    candidate: &[u32],
    topk: u32,
    eps: f32,
) -> Fp8Result<TopkSetVerdict> {
    let n = reference.len();
    let k = topk as usize;
    if n == 0 || k == 0 || k > n {
        return Err(Fp8Error::InvalidArgument(
            "topk must be in 1..=reference.len()",
        ));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(Fp8Error::InvalidArgument(
            "eps must be finite and non-negative",
        ));
    }
    for &v in reference {
        if !v.is_finite() {
            return Err(Fp8Error::InvalidArgument(
                "non-finite score cannot be ranked",
            ));
        }
    }
    for &i in candidate {
        if i as usize >= n {
            return Err(Fp8Error::InvalidArgument("candidate index out of range"));
        }
    }
    // Reference top-k with the same stable rule the kernels use: score descending, ties by
    // ascending index.
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_by(|&a, &b| {
        reference[b as usize]
            .partial_cmp(&reference[a as usize])
            .unwrap_or(core::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let picked: Vec<u32> = order[..k].to_vec();
    let boundary = reference[picked[k - 1] as usize];
    let mut ambiguous: Vec<u32> = Vec::new();
    for (i, &v) in reference.iter().enumerate() {
        if (v - boundary).abs() <= eps {
            ambiguous.push(i as u32);
        }
    }
    let mut violations: Vec<u32> = Vec::new();
    // A candidate index outside both the reference top-k and the boundary bucket is a
    // violation (a clearly-worse index was selected).
    for &i in candidate {
        if !picked.contains(&i) && !ambiguous.contains(&i) {
            violations.push(i);
        }
    }
    // Pinned indices the candidate skipped are reported when the candidate is short (a
    // truncated set) or when the set is already known to be wrong, so the caller sees both
    // sides of a flip. A full-length set that swapped a boundary index for another index
    // inside the boundary bucket is *not* a violation (U-W4-2).
    let mut replaced_pinned: Vec<u32> = picked
        .iter()
        .copied()
        .filter(|i| !candidate.contains(i))
        .collect();
    if !violations.is_empty() || candidate.len() < k {
        violations.append(&mut replaced_pinned);
    }
    violations.sort_unstable();
    violations.dedup();
    Ok(TopkSetVerdict {
        pinned_ok: violations.is_empty(),
        ambiguous,
        violations,
    })
}

/// Narrow a f32 score block to bf16 (engine dtype) with one RNE cast, exposed so the
/// sparse kernel can consume the same rounding the host path uses.
pub fn scores_to_bf16(scores: &[f32]) -> Vec<u16> {
    scores.iter().map(|&v| f32_to_bf16_rne(v)).collect()
}

/// Inverse of [`scores_to_bf16`].
pub fn scores_from_bf16(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| bf16_to_f32(b)).collect()
}

// ---------------------------------------------------------------------------
// Device entry points
// ---------------------------------------------------------------------------
//
// Launch code lives in `cuda/hy4f_indexer.cu` and `cuda/hy4f_topk.cu`. The scoring
// path is two-stage by contract: `indexer_prepare_device` fills the
// q/k scratch, the caller applies the RoPE kernel to both scratch buffers (the
// indexer is rope-first, which is exactly `RopeLayout::IndexerRopeFirst` on 128-wide
// rows), and then `indexer_scores_only_device` runs the score kernel over the (s,t) grid.
// `indexer_scores_device` is the two calls back to back, with no rope in between.

// Short-prefill K-only admission. Scoring consumers are checked by the caller.
#[cfg(any(test, not(hy4f_no_cuda)))] // used by `device` and the tests only (dead in the no-CUDA build)
fn k_only_extents(rows: u32, hidden: u32, sizes: [usize; 5]) -> Fp8Result<[usize; 5]> {
    if !matches!(rows, 1 | 3) || hidden != 6144 {
        return Err(Fp8Error::InvalidArgument(
            "short-prefill K-only prepare requires one or three rows and checkpoint hidden 6144",
        ));
    }
    let required = [
        rows as usize * hidden as usize * 4,
        INDEX_HEAD_DIM as usize * hidden as usize * 4,
        INDEX_HEAD_DIM as usize * 4,
        INDEX_HEAD_DIM as usize * 4,
        rows as usize * INDEX_HEAD_DIM as usize * 4,
    ];
    if sizes
        .iter()
        .zip(required)
        .any(|(actual, need)| *actual < need)
    {
        return Err(Fp8Error::InvalidArgument(
            "short-prefill K-only prepare refuses an incomplete input or output extent",
        ));
    }
    Ok(required)
}

#[cfg(any(test, not(hy4f_no_cuda)))] // used by `device` and the tests only (dead in the no-CUDA build)
fn k_batch_extents(rows: u32, hidden: u32, sizes: [usize; 5]) -> Fp8Result<[usize; 5]> {
    if !matches!(rows, 32 | 64) || hidden != 6144 {
        return Err(Fp8Error::InvalidArgument(
            "short-prefill K-only prepare requires thirty-two or sixty-four rows and checkpoint hidden 6144",
        ));
    }
    let required = [
        rows as usize * hidden as usize * 4,
        INDEX_HEAD_DIM as usize * hidden as usize * 4,
        INDEX_HEAD_DIM as usize * 4,
        INDEX_HEAD_DIM as usize * 4,
        rows as usize * INDEX_HEAD_DIM as usize * 4,
    ];
    if sizes
        .iter()
        .zip(required)
        .any(|(actual, need)| *actual < need)
    {
        return Err(Fp8Error::InvalidArgument(
            "short-prefill K-only prepare refuses an incomplete input or output extent",
        ));
    }
    Ok(required)
}

#[cfg(any(test, not(hy4f_no_cuda)))] // used by `device` and the tests only (dead in the no-CUDA build)
fn k_only_disjoint(
    input: usize,
    input_bytes: usize,
    output: usize,
    output_bytes: usize,
) -> Fp8Result<()> {
    let end = |pointer: usize, bytes: usize| {
        if pointer == 0 || !pointer.is_multiple_of(16) {
            return Err(Fp8Error::InvalidArgument(
                "short-prefill K-only pointer must be nonnull and 16-byte aligned",
            ));
        }
        pointer.checked_add(bytes).ok_or(Fp8Error::InvalidArgument(
            "short-prefill K-only pointer interval overflow",
        ))
    };
    let input_end = end(input, input_bytes)?;
    let output_end = end(output, output_bytes)?;
    if input < output_end && output < input_end {
        return Err(Fp8Error::InvalidArgument(
            "short-prefill K-only output overlaps a retained input",
        ));
    }
    Ok(())
}

#[cfg(not(hy4f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn hy4f_r4_indexer_prepare_k(
            stream: *mut core::ffi::c_void,
            hidden: *const f32,
            wk: *const f32,
            k_norm_w: *const f32,
            k_norm_b: *const f32,
            k_scratch: *mut f32,
            rows: u32,
            hidden_dim: u32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn hy4f_r4_indexer_prepare_k_batch(
            stream: *mut core::ffi::c_void,
            hidden: *const f32,
            wk: *const f32,
            k_norm_w: *const f32,
            k_norm_b: *const f32,
            k_scratch: *mut f32,
            rows: u32,
            hidden_dim: u32,
        ) -> i32;
        fn hy4f_causal_mask(
            stream: *mut core::ffi::c_void,
            mask: *mut u8,
            seq_len: u32,
            key_len: u32,
            query_offset: u32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn hy4f_indexer_prepare(
            stream: *mut core::ffi::c_void,
            hidden: *const f32,
            q_resid: *const f32,
            wq_b: *const f32,
            wk: *const f32,
            k_norm_w: *const f32,
            k_norm_b: *const f32,
            q_scratch: *mut f32,
            k_scratch: *mut f32,
            seq_len: u32,
            key_len: u32,
            hidden_dim: u32,
            q_lora: u32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn hy4f_indexer_scores(
            stream: *mut core::ffi::c_void,
            hidden: *const f32,
            weights_proj: *const f32,
            q_scratch: *const f32,
            k_scratch: *const f32,
            scores: *mut f32,
            seq_len: u32,
            key_len: u32,
            hidden_dim: u32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn hy4f_topk_params(
            stream: *mut core::ffi::c_void,
            scores: *const f32,
            mask: *const u8,
            params: *const u32,
            out_indices: *mut u32,
            seq_len: u32,
            stride: u32,
            topk: u32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn hy4f_topk_params_ascending(
            stream: *mut core::ffi::c_void,
            scores: *const f32,
            mask: *const u8,
            params: *const u32,
            out_indices: *mut u32,
            seq_len: u32,
            stride: u32,
            topk: u32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn hy4f_topk(
            stream: *mut core::ffi::c_void,
            scores: *const f32,
            mask: *const u8,
            out_indices: *mut u32,
            seq_len: u32,
            key_len: u32,
            topk: u32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn hy4f_topk_ascending(
            stream: *mut core::ffi::c_void,
            scores: *const f32,
            mask: *const u8,
            out_indices: *mut u32,
            seq_len: u32,
            key_len: u32,
            topk: u32,
        ) -> i32;
    }

    /// Write the causal mask on the device.
    pub fn causal_mask_device(
        stream: &Stream,
        mask: &mut DeviceBuf,
        seq_len: u32,
        key_len: u32,
        query_offset: u32,
    ) -> Fp8Result<()> {
        if seq_len == 0 || key_len == 0 {
            return Err(Fp8Error::InvalidArgument("empty causal mask"));
        }
        if mask.bytes() < seq_len as usize * key_len as usize {
            return Err(Fp8Error::InvalidArgument(
                "mask buffer shorter than [seq_len, key_len]",
            ));
        }
        let ret = unsafe {
            hy4f_causal_mask(
                stream.as_raw(),
                mask.ptr_mut() as *mut u8,
                seq_len,
                key_len,
                query_offset,
            )
        };
        check(ret, "hy4f_causal_mask").map_err(Fp8Error::from)
    }

    /// Reuse the original F32 K projection and LayerNorm without Q work.
    /// Inputs and outputs must survive the caller's complete stream drain.
    /// This does not write cache rows or decide whether scoring has a consumer.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_prepare_k_device(
        stream: &Stream,
        hidden: &DeviceBuf,
        wk: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        k_norm_b: &DeviceBuf,
        k_scratch: &mut DeviceBuf,
        rows: u32,
        hidden_dim: u32,
    ) -> Fp8Result<()> {
        prepare_k(stream, hidden, wk, k_norm_w, k_norm_b, k_scratch, rows, hidden_dim, false)
    }

    /// Submit the identical one-row K projection to an admitted capture.
    ///
    /// # Safety
    /// The graph owner must retain every buffer until its last executable retires.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_prepare_k_captured(
        stream: &Stream,
        hidden: &DeviceBuf,
        wk: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        k_norm_b: &DeviceBuf,
        k_scratch: &mut DeviceBuf,
        rows: u32,
        hidden_dim: u32,
    ) -> Fp8Result<()> {
        prepare_k(stream, hidden, wk, k_norm_w, k_norm_b, k_scratch, rows, hidden_dim, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_k(
        stream: &Stream,
        hidden: &DeviceBuf,
        wk: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        k_norm_b: &DeviceBuf,
        k_scratch: &mut DeviceBuf,
        rows: u32,
        hidden_dim: u32,
        captured: bool,
    ) -> Fp8Result<()> {
        let inputs = [hidden, wk, k_norm_w, k_norm_b];
        let required = k_only_extents(
            rows,
            hidden_dim,
            [
                hidden.bytes(),
                wk.bytes(),
                k_norm_w.bytes(),
                k_norm_b.bytes(),
                k_scratch.bytes(),
            ],
        )?;
        let owner = crate::host::current_device_index();
        if k_scratch.device() != owner || inputs.iter().any(|buffer| buffer.device() != owner) {
            return Err(Fp8Error::InvalidArgument(
                "short-prefill K-only buffer owner differs from the caller",
            ));
        }
        for (input, bytes) in inputs.into_iter().zip(required) {
            k_only_disjoint(
                input.ptr() as usize,
                bytes,
                k_scratch.ptr() as usize,
                required[4],
            )?;
        }
        if captured {
            if rows != 1 || stream.as_raw().is_null() || !crate::CaptureGuard::active()
                || !stream.is_capturing().map_err(Fp8Error::from)?
            {
                return Err(Fp8Error::InvalidArgument("captured K-only projection requires an admitted one-row stream"));
            }
        } else {
            super::super::r4_group_rows::validate_eager_stream(stream).map_err(Fp8Error::from)?;
        }
        let ret = unsafe {
            hy4f_r4_indexer_prepare_k(
                stream.as_raw(),
                hidden.ptr().cast(),
                wk.ptr().cast(),
                k_norm_w.ptr().cast(),
                k_norm_b.ptr().cast(),
                k_scratch.ptr_mut().cast(),
                rows,
                hidden_dim,
            )
        };
        check(ret, "hy4f_r4_indexer_prepare_k").map_err(Fp8Error::from)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_prepare_k_batch_device(
        stream: &Stream,
        hidden: &DeviceBuf,
        wk: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        k_norm_b: &DeviceBuf,
        k_scratch: &mut DeviceBuf,
        rows: u32,
        hidden_dim: u32,
    ) -> Fp8Result<()> {
        let inputs = [hidden, wk, k_norm_w, k_norm_b];
        let required = k_batch_extents(
            rows,
            hidden_dim,
            [
                hidden.bytes(),
                wk.bytes(),
                k_norm_w.bytes(),
                k_norm_b.bytes(),
                k_scratch.bytes(),
            ],
        )?;
        let owner = crate::host::current_device_index();
        if k_scratch.device() != owner || inputs.iter().any(|buffer| buffer.device() != owner) {
            return Err(Fp8Error::InvalidArgument(
                "short-prefill K-only buffer owner differs from the caller",
            ));
        }
        for (input, bytes) in inputs.into_iter().zip(required) {
            k_only_disjoint(
                input.ptr() as usize,
                bytes,
                k_scratch.ptr() as usize,
                required[4],
            )?;
        }
        super::super::r4_group_rows::validate_eager_stream(stream).map_err(Fp8Error::from)?;
        let ret = unsafe {
            hy4f_r4_indexer_prepare_k_batch(
                stream.as_raw(),
                hidden.ptr().cast(),
                wk.ptr().cast(),
                k_norm_w.ptr().cast(),
                k_norm_b.ptr().cast(),
                k_scratch.ptr_mut().cast(),
                rows,
                hidden_dim,
            )
        };
        check(ret, "hy4f_r4_indexer_prepare_k_batch").map_err(Fp8Error::from)
    }

    /// Fill the q/k scratch (the prepare half). The caller **must** rotate the two scratch
    /// buffers with the RoPE kernel before [`indexer_scores_only_device`], which is what
    /// the split exists for: the single fused entry point had no insertion point, so
    /// the indexer RoPE was silently never applied on the device path.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_prepare_device(
        stream: &Stream,
        hidden: &DeviceBuf,
        q_resid: &DeviceBuf,
        wq_b: &DeviceBuf,
        wk: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        k_norm_b: &DeviceBuf,
        q_scratch: &mut DeviceBuf,
        k_scratch: &mut DeviceBuf,
        seq_len: u32,
        key_len: u32,
        hidden_dim: u32,
        q_lora: u32,
    ) -> Fp8Result<()> {
        let q_rows = seq_len as usize * INDEX_N_HEADS as usize;
        if q_scratch.bytes() < q_rows * INDEX_HEAD_DIM as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "q scratch shorter than [S*32, 128]",
            ));
        }
        if k_scratch.bytes() < key_len as usize * INDEX_HEAD_DIM as usize * 4 {
            return Err(Fp8Error::InvalidArgument("k scratch shorter than [T, 128]"));
        }
        let ret = unsafe {
            hy4f_indexer_prepare(
                stream.as_raw(),
                hidden.ptr() as *const f32,
                q_resid.ptr() as *const f32,
                wq_b.ptr() as *const f32,
                wk.ptr() as *const f32,
                k_norm_w.ptr() as *const f32,
                k_norm_b.ptr() as *const f32,
                q_scratch.ptr_mut() as *mut f32,
                k_scratch.ptr_mut() as *mut f32,
                seq_len,
                key_len,
                hidden_dim,
                q_lora,
            )
        };
        check(ret, "hy4f_indexer_prepare").map_err(Fp8Error::from)
    }

    /// Score already-projected (and already rotated) q/k scratch (the score half).
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_scores_only_device(
        stream: &Stream,
        hidden: &DeviceBuf,
        weights_proj: &DeviceBuf,
        q_scratch: &DeviceBuf,
        k_scratch: &DeviceBuf,
        scores: &mut DeviceBuf,
        seq_len: u32,
        key_len: u32,
        hidden_dim: u32,
    ) -> Fp8Result<()> {
        if scores.bytes() < seq_len as usize * key_len as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "score buffer shorter than [S, T]",
            ));
        }
        let ret = unsafe {
            hy4f_indexer_scores(
                stream.as_raw(),
                hidden.ptr() as *const f32,
                weights_proj.ptr() as *const f32,
                q_scratch.ptr() as *const f32,
                k_scratch.ptr() as *const f32,
                scores.ptr_mut() as *mut f32,
                seq_len,
                key_len,
                hidden_dim,
            )
        };
        check(ret, "hy4f_indexer_scores").map_err(Fp8Error::from)
    }

    /// Fill the q/k scratch, then score, with **no** rope in between. This is the original
    /// composition, kept so the existing device indexer line and its evidence stay comparable;
    /// a caller that needs the indexer rotation uses the two halves above.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_scores_device(
        stream: &Stream,
        hidden: &DeviceBuf,
        q_resid: &DeviceBuf,
        wq_b: &DeviceBuf,
        wk: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        k_norm_b: &DeviceBuf,
        weights_proj: &DeviceBuf,
        q_scratch: &mut DeviceBuf,
        k_scratch: &mut DeviceBuf,
        scores: &mut DeviceBuf,
        seq_len: u32,
        key_len: u32,
        hidden_dim: u32,
        q_lora: u32,
    ) -> Fp8Result<()> {
        indexer_prepare_device(
            stream, hidden, q_resid, wq_b, wk, k_norm_w, k_norm_b, q_scratch, k_scratch, seq_len,
            key_len, hidden_dim, q_lora,
        )?;
        indexer_scores_only_device(
            stream,
            hidden,
            weights_proj,
            q_scratch,
            k_scratch,
            scores,
            seq_len,
            key_len,
            hidden_dim,
        )
    }

    /// Select the top-k indices on the device (a fixed-width set per row; order inside a
    /// row is not part of the contract, so compare after sorting).
    pub fn topk_indices(
        stream: &Stream,
        scores: &DeviceBuf,
        mask: &DeviceBuf,
        out_indices: &mut DeviceBuf,
        seq_len: u32,
        key_len: u32,
        topk: u32,
    ) -> Fp8Result<()> {
        topk_indices_with_order(
            stream,
            scores,
            mask,
            out_indices,
            seq_len,
            key_len,
            topk,
            AllSelectedOrder::Legacy,
        )
    }

    /// Explicit order policy; legacy remains the default API.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_indices_with_order(
        stream: &Stream,
        scores: &DeviceBuf,
        mask: &DeviceBuf,
        out_indices: &mut DeviceBuf,
        seq_len: u32,
        key_len: u32,
        topk: u32,
        order: AllSelectedOrder,
    ) -> Fp8Result<()> {
        let k = topk.min(key_len);
        if topk == 0 || topk > INDEX_TOPK || k == 0 {
            return Err(Fp8Error::InvalidArgument("topk must be in 1..=index_topk"));
        }
        if out_indices.bytes() < seq_len as usize * k as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "index buffer shorter than [seq_len, k]",
            ));
        }
        let ret = unsafe {
            (match order {
                AllSelectedOrder::Legacy => hy4f_topk,
                AllSelectedOrder::Ascending => hy4f_topk_ascending,
            })(
                stream.as_raw(),
                scores.ptr() as *const f32,
                mask.ptr() as *const u8,
                out_indices.ptr_mut() as *mut u32,
                seq_len,
                key_len,
                topk,
            )
        };
        check(ret, "hy4f_topk").map_err(Fp8Error::from)
    }

    /// Capture-safe top-k: the visible length is read from the device
    /// parameter slot (`params[2]`), so one captured graph serves a whole bucket. `stride`
    /// is the bucket candidate width and the output row width; `topk` is the real selection
    /// width. The row's first `min(topk, valid_len)` slots hold the selection, the rest are
    /// filled with `0xFFFFFFFF`.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_indices_params(
        stream: &Stream,
        scores: &DeviceBuf,
        mask: &DeviceBuf,
        params: &DeviceBuf,
        out_indices: &mut DeviceBuf,
        seq_len: u32,
        stride: u32,
        topk: u32,
    ) -> Fp8Result<()> {
        topk_indices_params_with_order(
            stream,
            scores,
            mask,
            params,
            out_indices,
            seq_len,
            stride,
            topk,
            AllSelectedOrder::Legacy,
        )
    }

    /// Explicit order policy; legacy remains the default API.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_indices_params_with_order(
        stream: &Stream,
        scores: &DeviceBuf,
        mask: &DeviceBuf,
        params: &DeviceBuf,
        out_indices: &mut DeviceBuf,
        seq_len: u32,
        stride: u32,
        topk: u32,
        order: AllSelectedOrder,
    ) -> Fp8Result<()> {
        if seq_len == 0 || stride == 0 || topk == 0 || topk > INDEX_TOPK {
            return Err(Fp8Error::InvalidArgument(
                "topk_params needs seq>0, stride>0, 1<=topk<=index_topk",
            ));
        }
        if params.bytes() < crate::hy4f::decode::DECODE_PARAM_BYTES {
            return Err(Fp8Error::InvalidArgument(
                "parameter slot shorter than 16 bytes",
            ));
        }
        if scores.bytes() < seq_len as usize * stride as usize * 4
            || mask.bytes() < seq_len as usize * stride as usize
        {
            return Err(Fp8Error::InvalidArgument(
                "scores/mask shorter than [seq, stride]",
            ));
        }
        if out_indices.bytes() < seq_len as usize * topk as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "index buffer shorter than [seq, topk]",
            ));
        }
        let ret = unsafe {
            (match order {
                AllSelectedOrder::Legacy => hy4f_topk_params,
                AllSelectedOrder::Ascending => hy4f_topk_params_ascending,
            })(
                stream.as_raw(),
                scores.ptr() as *const f32,
                mask.ptr() as *const u8,
                params.ptr() as *const u32,
                out_indices.ptr_mut() as *mut u32,
                seq_len,
                stride,
                topk,
            )
        };
        check(ret, "hy4f_topk_params").map_err(Fp8Error::from)
    }
}

#[cfg(hy4f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// Declarations-only build: no device, so these fail loudly.
    pub fn causal_mask_device(
        _stream: &Stream,
        _mask: &mut DeviceBuf,
        _seq_len: u32,
        _key_len: u32,
        _query_offset: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device mask requires a CUDA build"))
    }

    /// Declarations-only build: this seam must never fabricate K rows.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_prepare_k_device(
        _stream: &Stream,
        _hidden: &DeviceBuf,
        _wk: &DeviceBuf,
        _k_norm_w: &DeviceBuf,
        _k_norm_b: &DeviceBuf,
        _k_scratch: &mut DeviceBuf,
        _rows: u32,
        _hidden_dim: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "short-prefill K-only prepare requires a CUDA build",
        ))
    }

    /// # Safety
    /// The graph owner must retain every buffer until its last executable retires.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn indexer_prepare_k_captured(
        _stream: &Stream,
        _hidden: &DeviceBuf,
        _wk: &DeviceBuf,
        _k_norm_w: &DeviceBuf,
        _k_norm_b: &DeviceBuf,
        _k_scratch: &mut DeviceBuf,
        _rows: u32,
        _hidden_dim: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "short-prefill K-only prepare requires a CUDA build",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_prepare_k_batch_device(
        _stream: &Stream,
        _hidden: &DeviceBuf,
        _wk: &DeviceBuf,
        _k_norm_w: &DeviceBuf,
        _k_norm_b: &DeviceBuf,
        _k_scratch: &mut DeviceBuf,
        _rows: u32,
        _hidden_dim: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "short-prefill K-only prepare requires a CUDA build",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_prepare_device(
        _stream: &Stream,
        _hidden: &DeviceBuf,
        _q_resid: &DeviceBuf,
        _wq_b: &DeviceBuf,
        _wk: &DeviceBuf,
        _k_norm_w: &DeviceBuf,
        _k_norm_b: &DeviceBuf,
        _q_scratch: &mut DeviceBuf,
        _k_scratch: &mut DeviceBuf,
        _seq_len: u32,
        _key_len: u32,
        _hidden_dim: u32,
        _q_lora: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device indexer prepare requires a CUDA build",
        ))
    }

    /// See the CUDA twin.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_scores_only_device(
        _stream: &Stream,
        _hidden: &DeviceBuf,
        _weights_proj: &DeviceBuf,
        _q_scratch: &DeviceBuf,
        _k_scratch: &DeviceBuf,
        _scores: &mut DeviceBuf,
        _seq_len: u32,
        _key_len: u32,
        _hidden_dim: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device indexer scoring requires a CUDA build",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexer_scores_device(
        _stream: &Stream,
        _hidden: &DeviceBuf,
        _q_resid: &DeviceBuf,
        _wq_b: &DeviceBuf,
        _wk: &DeviceBuf,
        _k_norm_w: &DeviceBuf,
        _k_norm_b: &DeviceBuf,
        _weights_proj: &DeviceBuf,
        _q_scratch: &mut DeviceBuf,
        _k_scratch: &mut DeviceBuf,
        _scores: &mut DeviceBuf,
        _seq_len: u32,
        _key_len: u32,
        _hidden_dim: u32,
        _q_lora: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device scoring requires a CUDA build",
        ))
    }

    pub fn topk_indices(
        _stream: &Stream,
        _scores: &DeviceBuf,
        _mask: &DeviceBuf,
        _out_indices: &mut DeviceBuf,
        _seq_len: u32,
        _key_len: u32,
        _topk: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device top-k requires a CUDA build"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn topk_indices_with_order(
        _stream: &Stream,
        _scores: &DeviceBuf,
        _mask: &DeviceBuf,
        _out_indices: &mut DeviceBuf,
        _seq_len: u32,
        _key_len: u32,
        _topk: u32,
        _order: AllSelectedOrder,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device top-k requires a CUDA build"))
    }
    /// See the CUDA twin.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_indices_params(
        _stream: &Stream,
        _scores: &DeviceBuf,
        _mask: &DeviceBuf,
        _params: &DeviceBuf,
        _out_indices: &mut DeviceBuf,
        _seq_len: u32,
        _stride: u32,
        _topk: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device top-k requires a CUDA build"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn topk_indices_params_with_order(
        _stream: &Stream,
        _scores: &DeviceBuf,
        _mask: &DeviceBuf,
        _params: &DeviceBuf,
        _out_indices: &mut DeviceBuf,
        _seq_len: u32,
        _stride: u32,
        _topk: u32,
        _order: AllSelectedOrder,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device top-k requires a CUDA build"))
    }
}

#[cfg(not(hy4f_no_cuda))]
pub use device::{
    causal_mask_device, indexer_prepare_device, indexer_prepare_k_batch_device,
    indexer_prepare_k_captured, indexer_prepare_k_device, indexer_scores_device, indexer_scores_only_device, topk_indices,
    topk_indices_params, topk_indices_params_with_order, topk_indices_with_order,
};
#[cfg(hy4f_no_cuda)]
pub use device_stub::{
    causal_mask_device, indexer_prepare_device, indexer_prepare_k_batch_device,
    indexer_prepare_k_captured, indexer_prepare_k_device, indexer_scores_device, indexer_scores_only_device, topk_indices,
    topk_indices_params, topk_indices_params_with_order, topk_indices_with_order,
};

#[cfg(test)]
mod order_tests {
    use super::*;
    #[test]
    fn all_selected_policy_is_strict_and_legacy_by_default() {
        assert_eq!(
            AllSelectedOrder::parse(None).unwrap(),
            AllSelectedOrder::Legacy
        );
        for text in ["legacy", "ascending"] {
            assert_eq!(AllSelectedOrder::parse(Some(text)).unwrap().as_str(), text);
        }
        for text in ["", "1", "Ascending", "ascending "] {
            assert!(AllSelectedOrder::parse(Some(text)).is_err());
        }
    }
}

#[cfg(test)]
mod r4_k_only_tests {
    use super::*;
    #[test]
    fn k_only_admission_covers_every_retained_extent_before_launch() {
        for rows in [1, 3] {
            let required = k_only_extents(rows, 6144, [usize::MAX; 5]).unwrap();
            assert_eq!(required[0], rows as usize * 6144 * 4);
            assert_eq!(required[1], 128 * 6144 * 4);
            assert_eq!(required[2], 128 * 4);
            assert_eq!(required[3], 128 * 4);
            assert_eq!(required[4], rows as usize * 128 * 4);
            k_only_extents(rows, 6144, required).unwrap();
            for field in 0..5 {
                let mut shortened = required;
                shortened[field] -= 1;
                assert!(k_only_extents(rows, 6144, shortened).is_err());
            }
        }
        for rows in [0, 2, 4, 64, u32::MAX] {
            assert!(k_only_extents(rows, 6144, [usize::MAX; 5]).is_err());
        }
        for width in [0, 1, 6143, 6145, u32::MAX] {
            assert!(k_only_extents(3, width, [usize::MAX; 5]).is_err());
        }
    }
    #[test]
    fn k_only_rejects_aliases_and_wrapping_intervals_without_device_queries() {
        k_only_disjoint(0x1000, 512, 0x1200, 1536).unwrap();
        k_only_disjoint(0x2000, 512, 0x1200, 1536).unwrap();
        for output in [0x1000, 0x1100, 0x11f0] {
            assert!(k_only_disjoint(0x1000, 512, output, 1536).is_err());
        }
        assert!(k_only_disjoint(0x1200, 512, 0x1000, 1536).is_err());
        for bad in [0, 1, 0x1001, usize::MAX - 15] {
            assert!(k_only_disjoint(bad, 512, 0x2000, 1536).is_err());
            assert!(k_only_disjoint(0x1000, 512, bad, 1536).is_err());
        }
    }
}

#[cfg(test)]
mod wide_k_only_tests {
    use super::*;
    #[test]
    fn wide_k_admission_keeps_original_small_interface_and_checks_each_extent() {
        for rows in [32, 64] {
            let need = k_batch_extents(rows, 6144, [usize::MAX; 5]).unwrap();
            assert_eq!(
                need,
                [
                    rows as usize * 6144 * 4,
                    128 * 6144 * 4,
                    512,
                    512,
                    rows as usize * 128 * 4
                ]
            );
            k_batch_extents(rows, 6144, need).unwrap();
            assert!(k_only_extents(rows, 6144, need).is_err());
            for slot in 0..5 {
                let mut short = need;
                short[slot] -= 1;
                assert!(k_batch_extents(rows, 6144, short).is_err());
            }
        }
        for rows in [0, 1, 3, 8, 31, 33, 63, 65, u32::MAX] {
            assert!(k_batch_extents(rows, 6144, [usize::MAX; 5]).is_err());
        }
        for width in [0, 6143, 6145, u32::MAX] {
            assert!(k_batch_extents(64, width, [usize::MAX; 5]).is_err());
        }
    }
}
