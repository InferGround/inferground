//! P3.2-o D3-e: the DiT token refiner.
//!
//! Ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3.cpp:608-639`, cross-checked against the
//! Python host twin `scripts/mxh3/h3_ref_dit.py:573 (RefDiT.__call__)-579 (RefDiT.__call__)` (the refiner stack in
//! `RefDiT.__call__`) and the ops it calls: `RefAttention` (`:402-430`),
//! `RefMLP` (`:433-444`) and `varlen_non_causal_attention` (`:107-122`). The vendored
//! revision has `MiniMaxH3TokenRefiner` at
//! `minimax_h3_transformer.py:685-715 (MiniMaxH3TokenRefiner)` (`forward` at
//! `:706-715 (MiniMaxH3TokenRefiner.forward)`).
//!
//! Citations: every `minimax_h3_transformer.py:<line>` in PROSE here is VERIFIED against the
//! vendored revision and carries its symbol; a number inside a quoted C++ block is upstream's
//! own, verbatim. `scripts/mxh3/check-transformer-citations.py` is the gate (the inherited C++
//! numbers stay as the historical record in `scripts/mxh3/upstream/INTEGRITY.md`).
//!
//! ```cpp
//!   // Token refiner: a plain pre-norm stack, no AdaLN and no RoPE
//!   // (minimax_h3_transformer.py:564-623). It runs on the REPLICATED text rows, so
//!   // it uses the refiner's own cu_seqlens.
//!   {
//!     const int64_t rows = inputs.num_text_pos;
//!     std::vector<float> normed(text_embed.size()), tmp(text_embed.size());
//!     for (size_t ri = 0; ri < weights.refiner.size(); ++ri) {
//!       const MiniMaxH3DitBlockWeights& block = weights.refiner[ri];
//!       const std::string rp = "token_refiner.blocks." + std::to_string(ri);
//!       RmsNormRows(text_embed.data(), block.norm1.Ptr<float>(), normed.data(), rows, hidden,
//!                   params.norm_eps);
//!       dt.Apply(normed.data(), rows * hidden);
//!       AttentionForward(q, params, AttnOf(block), normed.data(), rows, nullptr,
//!                        inputs.refiner_cu_seqlens,
//!                        static_cast<int>(inputs.num_refiner_cu_seqlens - 1), dt, tmp.data(),
//!                        lora_find(rp + ".attn.qkv_proj.weight"),
//!                        lora_find(rp + ".attn.out_proj.weight"));
//!       for (size_t i = 0; i < text_embed.size(); ++i) text_embed[i] = dt(text_embed[i] + tmp[i]);
//!       RmsNormRows(text_embed.data(), block.norm2.Ptr<float>(), normed.data(), rows, hidden,
//!                   params.norm_eps);
//!       dt.Apply(normed.data(), rows * hidden);
//!       MlpForward(q, params, block.fc1, block.fc2, normed.data(), rows, dt, tmp.data(),
//!                  lora_find(rp + ".mlp.fc1.weight"),
//!                  lora_find(rp + ".mlp.fc2.weight"));
//!       for (size_t i = 0; i < text_embed.size(); ++i) text_embed[i] = dt(text_embed[i] + tmp[i]);
//!     }
//!     std::vector<float> final_normed(text_embed.size());
//!     RmsNormRows(text_embed.data(), weights.refiner_final_norm.Ptr<float>(), final_normed.data(),
//!                 rows, hidden, params.final_norm_eps);
//!     dt.Apply(final_normed);
//!     text_embed.swap(final_normed);
//!   }
//! ```
//!
//! Two invariants are the whole point of this slice, and both are asserted by the
//! tests below plus the oracle property `l1.dit.refiner`:
//!
//! 1. **`refiner_cu_seqlens` segmentation is independent** (`:620-622`). The
//!    refiner runs on the REPLICATED text rows and uses its OWN segment table,
//!    not the main `cu_seqlens`; attention is bidirectional only WITHIN a segment
//!    (`varlen_non_causal_attention`, twin `:111-121`), so perturbing one segment
//!    must leave every earlier segment bit-identical.
//! 2. **No AdaLN and no RoPE** (`:608-610`, `:620-621`). The rope argument is
//!    `nullptr` and there is no AdaLN projection in the refiner block, unlike the
//!    main block stack (`h3_ref_dit.py:590-603 (RefDiT.__call__)`). [`refiner_forward`] therefore
//!    takes neither a timestep embedding nor rope frequencies.
//!
//! # Scope and deferred pieces
//!
//! The host reference attention is [`refiner_attention`], a thin wrapper over the
//! shared seam [`crate::dit::attention::sdpa_varlen_non_causal`]. Slice P3.2-p
//! (host) promoted the plain segmented softmax attention into
//! [`crate::dit::attention`], so the FMHA kernel swap has exactly one place to
//! land (`minimax_h3.cpp:231-291` calls `vt::DFlashBlockAttention`); the refiner
//! keeps its own named entry point so the refiner semantics stay visible at this
//! call site. The per-head q/k norm and the row norm are the ported
//! [`crate::dit::norm`] primitives, and `Linear` is
//! [`crate::dit::adaln::linear`]; this module adds no new arithmetic of its own.
//!
//! The stream-dtype casts (`dt.Apply`) are the C4 bf16 policy of slice P3.2-s and
//! are NOT modelled: this module is fp32-only, exactly like [`crate::dit::adaln`].
//! The runtime-LoRA branches of the C++ calls are P3.2-q/s.

use crate::dit::{adaln, attention, norm, DitArch};

/// The `[rows, heads, head_dim]` geometry of one packed attention call
/// (`minimax_h3.cpp:275-279`: the three `Tensor::Contiguous` shape triples).
///
/// Re-exported from [`crate::dit::attention`], which P3.2-p (host) made the owner
/// of the shared seam; the refiner keeps the name in scope so its call sites read
/// the same as before.
pub use crate::dit::attention::AttnGeometry;

/// The per-layer refiner weights (`MiniMaxH3DitBlockWeights` restricted to the
/// tensors the refiner block uses, `minimax_h3.cpp:614-631`).
///
/// All weights are `[out_features, in_features]` row-major (`vt::MatmulBT`
/// layout) except the norm scales, which are `[width]`.
#[derive(Clone, Copy, Debug)]
pub struct RefinerLayer<'a> {
    /// `token_refiner.blocks.<i>.norm1.weight`, `[hidden]`.
    pub norm1: &'a [f32],
    /// `token_refiner.blocks.<i>.attn.qkv_proj.weight`, `[3*inner, hidden]`.
    pub qkv_proj: &'a [f32],
    /// `token_refiner.blocks.<i>.attn.q_norm.weight`, `[head_dim]`.
    pub q_norm: &'a [f32],
    /// `token_refiner.blocks.<i>.attn.k_norm.weight`, `[head_dim]`.
    pub k_norm: &'a [f32],
    /// `token_refiner.blocks.<i>.attn.out_proj.weight`, `[hidden, inner]`.
    pub out_proj: &'a [f32],
    /// `token_refiner.blocks.<i>.norm2.weight`, `[hidden]`.
    pub norm2: &'a [f32],
    /// `token_refiner.blocks.<i>.mlp.fc1.weight`, `[2*ffn, hidden]`.
    pub fc1: &'a [f32],
    /// `token_refiner.blocks.<i>.mlp.fc2.weight`, `[hidden, ffn]`.
    pub fc2: &'a [f32],
}

/// The packed bidirectional attention of one `refiner_cu_seqlens` table
/// (`vt::DFlashBlockAttention`, `minimax_h3.cpp:272-286`; twin
/// `h3_ref_dit.py:107-122 (varlen_non_causal_attention)`).
///
/// This is a thin, named wrapper over the shared P3.2-p seam
/// [`attention::sdpa_varlen_non_causal`]: the arithmetic and the accumulation
/// order (`dot -> * scale -> - max -> exp -> normalize -> sum_j p_ij * v_jd`,
/// no cross-segment term, no causal mask) live there. It is kept here because the
/// refiner's segmentation invariant is stated at THIS call site: `cu_seqlens` is
/// the refiner's own `refiner_cu_seqlens`, so a query row may attend only to the
/// keys of its own `[start, stop)` segment. `scale` is the C++ `args.scale`
/// (`1/sqrt(head_dim)`, evaluated in fp64 and narrowed once at `:281`).
///
/// Panics if `cu_seqlens` is shorter than two entries, if an offset is out of
/// range or decreasing, or if a buffer is too short.
pub fn refiner_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    geometry: AttnGeometry,
    cu_seqlens: &[i64],
    scale: f32,
) -> Vec<f32> {
    attention::sdpa_varlen_non_causal(q, k, v, geometry, cu_seqlens, scale)
}

/// `AttentionForward` (`minimax_h3.cpp:231-291`) restricted to the refiner's call
/// site: fused qkv -> per-head q/k RMSNorm -> segmented bidirectional attention ->
/// output projection, with NO RoPE (`rope_freqs == nullptr`, `:620`).
///
/// `input` is `[rows, hidden]` fp32 row-major. The per-head norm is
/// [`norm::per_head_norm`] (`:256-261`) and the two GEMMs are
/// [`adaln::linear`] (`:96-106`); the qkv split is the C++ per-row memcpy
/// (`:249-254`) and the twin's `qkv[:, :size]` slices (`:420`).
#[allow(clippy::too_many_arguments)]
fn refiner_attention_forward(
    arch: &DitArch,
    layer: &RefinerLayer<'_>,
    input: &[f32],
    rows: usize,
    cu_seqlens: &[i64],
    sp: Option<&crate::dit::sp::SpContext<'_>>,
) -> Result<Vec<f32>, String> {
    let heads = arch.num_attention_heads as usize;
    let head_dim = arch.attention_head_dim as usize;
    let inner = heads * head_dim;
    let qkv = adaln::linear(
        input,
        rows as i64,
        arch.hidden_size,
        layer.qkv_proj,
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
    let qn = norm::per_head_norm(&q, layer.q_norm, rows, heads, head_dim, arch.qk_norm_eps);
    let kn = norm::per_head_norm(&k, layer.k_norm, rows, heads, head_dim, arch.qk_norm_eps);
    // `args.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)))`.
    let scale = (1.0f64 / (head_dim as f64).sqrt()) as f32;
    let attn = match sp {
        None => refiner_attention(
            &qn,
            &kn,
            &v,
            AttnGeometry {
                rows,
                heads,
                head_dim,
            },
            cu_seqlens,
            scale,
        ),
        Some(sp) => {
            use crate::dit::sp;
            let world = sp.world();
            let plan = sp::a2a_plan(sp.rows(), inner, world, sp.rank())?;
            let send_counts: Vec<i32> = plan.send.iter().map(|count| *count as i32).collect();
            let recv_counts: Vec<i32> = plan.recv.iter().map(|count| *count as i32).collect();
            let mut divided: Vec<Vec<f32>> = Vec::with_capacity(3);
            for tensor in [&qn, &kn, &v] {
                let mut send = Vec::new();
                for peer in 0..world {
                    send.extend(sp::pack_for_peer(
                        tensor,
                        sp.rows(),
                        inner,
                        world,
                        sp.rank(),
                        peer,
                    )?);
                }
                let (received, _) = sp.transport_exchange(&send, &send_counts, &recv_counts)?;
                divided.push(sp::unpack_from_peers(
                    &sp::split_peer_blocks(&received, &plan.recv)?,
                    sp.rows(),
                    inner,
                    world,
                    sp.rank(),
                )?);
            }
            let local = inner / world;
            let attended = attention::sdpa_varlen_non_causal(
                &divided[0],
                &divided[1],
                &divided[2],
                AttnGeometry {
                    rows: sp.rows(),
                    heads: local / head_dim,
                    head_dim,
                },
                cu_seqlens,
                scale,
            );
            let inverse = sp::a2a_inverse_plan(sp.rows(), inner, world, sp.rank())?;
            let back_counts: Vec<i32> = inverse.send.iter().map(|count| *count as i32).collect();
            let back_recv: Vec<i32> = inverse.recv.iter().map(|count| *count as i32).collect();
            let mut send_back = Vec::new();
            for peer in 0..world {
                send_back.extend(sp::pack_heads_for_peer(
                    &attended,
                    sp.rows(),
                    inner,
                    world,
                    sp.rank(),
                    peer,
                )?);
            }
            let (returned, _) = sp.transport_exchange(&send_back, &back_counts, &back_recv)?;
            sp::unpack_heads_from_peers(
                &sp::split_peer_blocks(&returned, &inverse.recv)?,
                sp.rows(),
                inner,
                world,
                sp.rank(),
            )?
        }
    };
    Ok(adaln::linear(
        &attn,
        rows as i64,
        inner as i64,
        layer.out_proj,
        arch.hidden_size,
        None,
    ))
}

/// `MlpForward` (`minimax_h3.cpp:294-311`): `fc1 -> silu(gate) * up -> fc2`.
///
/// `input` is `[rows, hidden]`; the fused gate/up half split is the C++ per-row
/// loop at `:303-307` (twin `h3_ref_dit.py:441-444 (RefMLP.__call__)`).
fn refiner_mlp(arch: &DitArch, layer: &RefinerLayer<'_>, input: &[f32], rows: usize) -> Vec<f32> {
    let ffn = arch.ffn_hidden_size as usize;
    let hidden = adaln::linear(
        input,
        rows as i64,
        arch.hidden_size,
        layer.fc1,
        (2 * ffn) as i64,
        None,
    );
    let mut act = vec![0.0f32; rows * ffn];
    for r in 0..rows {
        let src = &hidden[r * 2 * ffn..(r + 1) * 2 * ffn];
        let dst = &mut act[r * ffn..(r + 1) * ffn];
        for i in 0..ffn {
            // `dst[i] = Silu(src[i]) * src[ffn + i];`
            dst[i] = adaln::silu(src[i]) * src[ffn + i];
        }
    }
    adaln::linear(
        &act,
        rows as i64,
        arch.ffn_hidden_size,
        layer.fc2,
        arch.hidden_size,
        None,
    )
}

/// One refiner block (`minimax_h3.cpp:614-633`): pre-norm attention with a
/// residual, then pre-norm MLP with a residual. Nothing else -- no AdaLN
/// modulation and no RoPE pass, which is invariant (b).
fn refiner_block(
    arch: &DitArch,
    layer: &RefinerLayer<'_>,
    hidden: &[f32],
    rows: usize,
    cu_seqlens: &[i64],
    sp: Option<&crate::dit::sp::SpContext<'_>>,
) -> Result<Vec<f32>, String> {
    let hidden_size = arch.hidden_size as usize;
    let width = rows * hidden_size;
    assert!(
        hidden.len() >= width,
        "minimax_h3 refiner: hidden state does not hold rows * hidden_size elements"
    );
    let normed = norm::rms_norm_rows(hidden, layer.norm1, rows, hidden_size, arch.norm_eps);
    let attn = refiner_attention_forward(arch, layer, &normed, rows, cu_seqlens, sp)?;
    let mut out = vec![0.0f32; width];
    for i in 0..width {
        // `text_embed[i] = dt(text_embed[i] + tmp[i]);` (fp32-only here).
        out[i] = hidden[i] + attn[i];
    }
    let normed = norm::rms_norm_rows(&out, layer.norm2, rows, hidden_size, arch.norm_eps);
    let mlp = refiner_mlp(arch, layer, &normed, rows);
    for i in 0..width {
        out[i] += mlp[i];
    }
    Ok(out)
}

/// The token refiner (`minimax_h3.cpp:608-639`; twin `h3_ref_dit.py:573 (RefDiT.__call__)-579 (RefDiT.__call__)`).
///
/// `input` is the replicated text embedding `[rows, hidden]` fp32 row-major,
/// `layers` is `weights.refiner` (one entry per `token_refiner_num_layers`) and
/// `final_norm` is `weights.refiner_final_norm`. `cu_seqlens` is the refiner's
/// OWN segment table (`inputs.refiner_cu_seqlens`, `n + 1` offsets for `n`
/// segments), which is why the refiner is independent of the main packed
/// document bounds. Returns the `[rows, hidden]` fp32 final norm.
///
/// This function has no timestep, AdaLN or rope parameter: the C++ refiner block
/// passes `nullptr` for the rope frequencies (`:620-621`) and owns no AdaLN
/// projection, so there is nothing for such a parameter to do.
///
/// Panics if `input` is shorter than `rows * hidden_size` or `cu_seqlens` has
/// fewer than two entries.
pub fn refiner_forward(
    arch: &DitArch,
    layers: &[RefinerLayer<'_>],
    final_norm: &[f32],
    input: &[f32],
    rows: usize,
    cu_seqlens: &[i64],
) -> Vec<f32> {
    let hidden_size = arch.hidden_size as usize;
    assert!(
        input.len() >= rows * hidden_size,
        "minimax_h3 refiner: input does not hold rows * hidden_size elements"
    );
    assert!(
        cu_seqlens.len() >= 2,
        "minimax_h3 refiner: refiner_cu_seqlens needs at least one segment"
    );
    let mut hidden = input[..rows * hidden_size].to_vec();
    for layer in layers {
        hidden = refiner_block(arch, layer, &hidden, rows, cu_seqlens, None)
            .expect("minimax_h3 refiner: the single-machine path cannot fail");
    }
    norm::rms_norm_rows(&hidden, final_norm, rows, hidden_size, arch.final_norm_eps)
}

/// The token refiner under Ulysses sequence parallelism (P5.4-b).
///
/// `input_local` is this rank's `[local_rows, hidden]` slice of the replicated text
/// embedding, `rows` is the GLOBAL refiner row count and `cu_seqlens` the refiner's own
/// GLOBAL segment table -- the refiner has no position table
/// and no AdaLN row index to slice, which is the one place it is simpler than a DiT block.
///
/// The returned rows are this rank's own, so a caller either keeps the sharding or merges
/// with [`crate::dit::sp::gather_rows`] before the final norm's consumers.
#[allow(clippy::too_many_arguments)]
pub fn refiner_forward_sharded(
    arch: &DitArch,
    layers: &[RefinerLayer<'_>],
    final_norm: &[f32],
    input_local: &[f32],
    local_rows: usize,
    cu_seqlens: &[i64],
    sp: &crate::dit::sp::SpContext<'_>,
) -> Result<Vec<f32>, String> {
    let hidden_size = arch.hidden_size as usize;
    if cu_seqlens.len() < 2 {
        return Err(
            "minimax_h3 refiner: refiner_cu_seqlens needs at least one segment".to_string(),
        );
    }
    if input_local.len() < local_rows * hidden_size {
        return Err(format!(
            "minimax_h3 refiner: rank {} holds {} elements, want local_rows*hidden = {}",
            sp.rank(),
            input_local.len(),
            local_rows * hidden_size
        ));
    }
    let mut hidden = input_local[..local_rows * hidden_size].to_vec();
    for layer in layers {
        hidden = refiner_block(arch, layer, &hidden, local_rows, cu_seqlens, Some(sp))?;
    }
    Ok(norm::rms_norm_rows(
        &hidden,
        final_norm,
        local_rows,
        hidden_size,
        arch.final_norm_eps,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dit::rope;
    use crate::h3rand;

    /// `cases.py` geometry: three segments 3/4/2 over 9 rows.
    const SEGMENTS: [usize; 3] = [3, 4, 2];
    const ROWS: usize = 9;
    /// `cases.py REFINER_X_STREAM`.
    const X_STREAM: &str = "dit.refiner.x";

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
    /// oracle case uses (`cases.py::_dit_refiner_inputs`).
    struct Inputs {
        x: Vec<f32>,
        weights: Vec<Vec<f32>>,
        final_norm: Vec<f32>,
    }

    fn inputs() -> Inputs {
        let arch = DitArch::reduced();
        let h = arch.hidden_size as usize;
        let inner = arch.inner() as usize;
        let head_dim = arch.attention_head_dim as usize;
        let ffn = arch.ffn_hidden_size as usize;
        let mut weights = Vec::new();
        for i in 0..arch.token_refiner_num_layers as usize {
            let p = format!("token_refiner.blocks.{i}");
            for (name, count, scale, offset) in [
                (format!("{p}.norm1.weight"), h, 0.1, 1.0),
                (format!("{p}.norm2.weight"), h, 0.1, 1.0),
                (
                    format!("{p}.attn.qkv_proj.weight"),
                    3 * inner * h,
                    0.05,
                    0.0,
                ),
                (format!("{p}.attn.q_norm.weight"), head_dim, 0.1, 1.0),
                (format!("{p}.attn.k_norm.weight"), head_dim, 0.1, 1.0),
                (format!("{p}.attn.out_proj.weight"), h * inner, 0.05, 0.0),
                (format!("{p}.mlp.fc1.weight"), 2 * ffn * h, 0.05, 0.0),
                (format!("{p}.mlp.fc2.weight"), h * ffn, 0.05, 0.0),
            ] {
                weights.push(h3rand::make_param_f32(&name, count, scale, offset));
            }
        }
        Inputs {
            x: h3rand::h3_rand(X_STREAM, ROWS * h)
                .into_iter()
                .map(|v| v as f32)
                .collect(),
            weights,
            final_norm: h3rand::make_param_f32("token_refiner.final_norm.weight", h, 0.1, 1.0),
        }
    }

    fn layer_of(weights: &[Vec<f32>]) -> RefinerLayer<'_> {
        RefinerLayer {
            norm1: &weights[0],
            norm2: &weights[1],
            qkv_proj: &weights[2],
            q_norm: &weights[3],
            k_norm: &weights[4],
            out_proj: &weights[5],
            fc1: &weights[6],
            fc2: &weights[7],
        }
    }

    fn run(x: &[f32], cu: &[i64]) -> Vec<f32> {
        let arch = DitArch::reduced();
        let inputs = inputs();
        let layer = layer_of(&inputs.weights);
        refiner_forward(&arch, &[layer], &inputs.final_norm, x, ROWS, cu)
    }

    /// P5.4-b: the refiner's attention under USP must equal the single machine BIT FOR BIT.
    ///
    /// Its rows are the refiner's own (text) rows and its table is the refiner's own global
    /// `refiner_cu_seqlens`, so each rank exchanges q/k/v, attends its own head group over
    /// the whole text row set, and exchanges back. The comparison is on the WHOLE output:
    /// the refiner adds the attention result to the hidden state element-wise, so a
    /// right-shape wrong-row result would still add up and a length check would miss it.
    #[test]
    fn the_sharded_refiner_attention_equals_the_single_machine_bit_for_bit() {
        use crate::dit::sp::sp_forward_tests::ThreadBus;
        use crate::dit::sp::{gather_rows, local_rows, split_rows, SpContext};
        let arch = DitArch::reduced();
        let h = arch.hidden_size as usize;
        let inner = arch.inner() as usize;
        let head_dim = arch.attention_head_dim as usize;
        let ffn = arch.ffn_hidden_size as usize;
        let x = h3rand::h3_rand_f32(X_STREAM, ROWS * h);
        let qkv =
            h3rand::make_param_f32("dit.refiner.attn.qkv_proj.weight", 3 * inner * h, 0.05, 0.0);
        let q_norm = h3rand::make_param_f32("dit.refiner.attn.q_norm.weight", head_dim, 0.1, 1.0);
        let k_norm = h3rand::make_param_f32("dit.refiner.attn.k_norm.weight", head_dim, 0.1, 1.0);
        let out_proj =
            h3rand::make_param_f32("dit.refiner.attn.out_proj.weight", h * inner, 0.05, 0.0);
        let norm1 = h3rand::make_param_f32("dit.refiner.norm1.weight", h, 0.1, 1.0);
        let norm2 = h3rand::make_param_f32("dit.refiner.norm2.weight", h, 0.1, 1.0);
        let fc1 = h3rand::make_param_f32("dit.refiner.fc1.weight", 2 * ffn * h, 0.05, 0.0);
        let fc2 = h3rand::make_param_f32("dit.refiner.fc2.weight", h * ffn, 0.05, 0.0);
        let layer = RefinerLayer {
            norm1: &norm1,
            qkv_proj: &qkv,
            q_norm: &q_norm,
            k_norm: &k_norm,
            out_proj: &out_proj,
            norm2: &norm2,
            fc1: &fc1,
            fc2: &fc2,
        };
        let cu = cu_seqlens();
        let single = refiner_attention_forward(&arch, &layer, &x, ROWS, &cu, None)
            .expect("the single-machine refiner attention");
        for world in [1usize, 2, 4] {
            let bus = ThreadBus::new(world, false);
            let mut collected: Vec<(usize, Vec<f32>)> = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for rank in 0..world {
                    let bus = &bus;
                    let layer = &layer;
                    let x = &x;
                    let cu = &cu;
                    handles.push(scope.spawn(move || -> Result<(usize, Vec<f32>), String> {
                        let spans = split_rows(ROWS, world)?;
                        let own_rows = spans[rank].1 - spans[rank].0;
                        let local_x = local_rows(x, ROWS, h, world, rank)?;
                        let context = SpContext::new(rank, world, ROWS, bus)?;
                        let out = refiner_attention_forward(
                            &arch,
                            layer,
                            &local_x,
                            own_rows,
                            cu,
                            Some(&context),
                        )?;
                        Ok((rank, out))
                    }));
                }
                for handle in handles {
                    collected.push(
                        handle
                            .join()
                            .expect("a rank thread panicked")
                            .expect("a rank failed"),
                    );
                }
            });
            collected.sort_by_key(|(rank, _)| *rank);
            let shards: Vec<Vec<f32>> = collected.into_iter().map(|(_, out)| out).collect();
            let merged = gather_rows(&shards, ROWS, h, world).expect("merge");
            assert_eq!(merged.len(), single.len(), "world={world}");
            for (index, (a, b)) in merged.iter().zip(single.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "world={world} element {index}: the sharded refiner attention must equal \
                     the single machine"
                );
            }
        }
    }

    /// P5.4-b: the WHOLE refiner (every layer plus the final norm) under USP must equal the
    /// single machine bit for bit. The attention-only judgement above cannot see a mistake
    /// in the layer loop or in the final norm, and this one cannot see a mistake inside the
    /// attention, so both are kept.
    #[test]
    fn the_sharded_refiner_forward_equals_the_single_machine_bit_for_bit() {
        use crate::dit::sp::sp_forward_tests::ThreadBus;
        use crate::dit::sp::{gather_rows, local_rows, split_rows, SpContext};
        let arch = DitArch::reduced();
        let h = arch.hidden_size as usize;
        let inner = arch.inner() as usize;
        let head_dim = arch.attention_head_dim as usize;
        let ffn = arch.ffn_hidden_size as usize;
        let x = h3rand::h3_rand_f32(X_STREAM, ROWS * h);
        let qkv =
            h3rand::make_param_f32("dit.refiner.attn.qkv_proj.weight", 3 * inner * h, 0.05, 0.0);
        let q_norm = h3rand::make_param_f32("dit.refiner.attn.q_norm.weight", head_dim, 0.1, 1.0);
        let k_norm = h3rand::make_param_f32("dit.refiner.attn.k_norm.weight", head_dim, 0.1, 1.0);
        let out_proj =
            h3rand::make_param_f32("dit.refiner.attn.out_proj.weight", h * inner, 0.05, 0.0);
        let norm1 = h3rand::make_param_f32("dit.refiner.norm1.weight", h, 0.1, 1.0);
        let norm2 = h3rand::make_param_f32("dit.refiner.norm2.weight", h, 0.1, 1.0);
        let fc1 = h3rand::make_param_f32("dit.refiner.fc1.weight", 2 * ffn * h, 0.05, 0.0);
        let fc2 = h3rand::make_param_f32("dit.refiner.fc2.weight", h * ffn, 0.05, 0.0);
        let final_norm = h3rand::make_param_f32("dit.refiner.final_norm.weight", h, 0.1, 1.0);
        let layers = [RefinerLayer {
            norm1: &norm1,
            qkv_proj: &qkv,
            q_norm: &q_norm,
            k_norm: &k_norm,
            out_proj: &out_proj,
            norm2: &norm2,
            fc1: &fc1,
            fc2: &fc2,
        }];
        let cu = cu_seqlens();
        let single = refiner_forward(&arch, &layers, &final_norm, &x, ROWS, &cu);
        for world in [1usize, 2, 4] {
            let bus = ThreadBus::new(world, false);
            let mut collected: Vec<(usize, Vec<f32>)> = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for rank in 0..world {
                    let bus = &bus;
                    let layers = &layers;
                    let x = &x;
                    let cu = &cu;
                    let final_norm = &final_norm;
                    handles.push(scope.spawn(move || -> Result<(usize, Vec<f32>), String> {
                        let spans = split_rows(ROWS, world)?;
                        let own_rows = spans[rank].1 - spans[rank].0;
                        let local_x = local_rows(x, ROWS, h, world, rank)?;
                        let context = SpContext::new(rank, world, ROWS, bus)?;
                        let out = refiner_forward_sharded(
                            &arch, layers, final_norm, &local_x, own_rows, cu, &context,
                        )?;
                        Ok((rank, out))
                    }));
                }
                for handle in handles {
                    collected.push(
                        handle
                            .join()
                            .expect("a rank thread panicked")
                            .expect("a rank failed"),
                    );
                }
            });
            collected.sort_by_key(|(rank, _)| *rank);
            let shards: Vec<Vec<f32>> = collected.into_iter().map(|(_, out)| out).collect();
            let merged = gather_rows(&shards, ROWS, h, world).expect("merge");
            assert_eq!(merged.len(), single.len(), "world={world}");
            for (index, (a, b)) in merged.iter().zip(single.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "world={world} element {index}: the sharded refiner must equal the single machine"
                );
            }
        }
    }

    #[test]
    fn refiner_forward_has_the_case_geometry() {
        let arch = DitArch::reduced();
        assert_eq!(arch.token_refiner_num_layers, 1);
        assert_eq!(arch.hidden_size, 64);
        assert_eq!(arch.inner(), 64);
        let inputs = inputs();
        assert_eq!(inputs.x.len(), ROWS * arch.hidden_size as usize);
        assert_eq!(inputs.weights.len(), 8);
        let out = run(&inputs.x, &cu_seqlens());
        assert_eq!(out.len(), ROWS * arch.hidden_size as usize);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().fold(0.0f32, |a, &v| a.max(v.abs())) > 1e-3);
    }

    #[test]
    fn segments_are_isolated_from_each_other() {
        let inputs = inputs();
        let cu = cu_seqlens();
        let base = run(&inputs.x, &cu);
        let h = DitArch::reduced().hidden_size as usize;
        // Perturb only segment 1 (rows 3..7).
        let mut perturbed = inputs.x.clone();
        for value in perturbed[3 * h..7 * h].iter_mut() {
            *value += 0.5;
        }
        let got = run(&perturbed, &cu);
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
        let base = run(&inputs.x, &cu_seqlens());
        // The documented `single-segment` defect: all rows are one document.
        let single = run(&inputs.x, &[0, ROWS as i64]);
        let h = DitArch::reduced().hidden_size as usize;
        let outside = (0..3 * h)
            .filter(|i| (single[*i] - base[*i]).abs() > gate_limit(base[*i]))
            .count();
        assert_eq!(outside, 3 * h, "every segment-0 element must move");
        assert_ne!(base, single);
    }

    #[test]
    fn attention_is_bidirectional_inside_a_segment_only() {
        // One row per segment: softmax over a single key is 1, so the output is
        // exactly that segment's value row.
        let q = [1.0f32, 1.0, 1.0];
        let k = [0.0f32, 1.0, 2.0];
        let v = [10.0f32, 20.0, 30.0];
        let geom = AttnGeometry {
            rows: 3,
            heads: 1,
            head_dim: 1,
        };
        let out = refiner_attention(&q, &k, &v, geom, &[0, 1, 2, 3], 0.5);
        assert_eq!(out, vec![10.0, 20.0, 30.0]);
        // One segment: every query now sees every key.
        let all = refiner_attention(&q, &k, &v, geom, &[0, 3], 0.5);
        assert!(all.iter().all(|v| v.is_finite()));
        assert!((all[0] - out[0]).abs() > 0.0, "the boundary must matter");
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn attention_rejects_a_segment_past_the_rows() {
        let geom = AttnGeometry {
            rows: 2,
            heads: 1,
            head_dim: 2,
        };
        let _ = refiner_attention(&[0.0; 4], &[0.0; 4], &[0.0; 4], geom, &[0, 3], 1.0);
    }

    #[test]
    fn the_ambient_adaln_and_rope_contexts_are_live_but_do_not_reach_the_refiner() {
        // Invariant (b), constructive form: two completely different ambient
        // contexts. Neither can reach `refiner_forward` (it has no such
        // parameter), and the refiner output is bit-identical across reruns --
        // while the SAME contexts move the block stack's consumers, so the
        // invariant is not a statement about dead inputs.
        let arch = DitArch::reduced();
        let inputs = inputs();
        let base = run(&inputs.x, &cu_seqlens());
        let h = arch.hidden_size as usize;
        assert_eq!(base, run(&inputs.x, &cu_seqlens()));

        // AdaLN consumer (main block stack): `modulate_scale_shift`.
        let modality = crate::dit::ADALN_MODALITY_NUM as usize;
        let t_emb =
            h3rand::h3_rand_f32("dit.refiner.probe.t_emb", 2 * arch.time_embed_dim as usize);
        let w = h3rand::make_param_f32(
            "dit.refiner.probe.adaln.weight",
            (arch.adaln_out_features() * arch.time_embed_dim) as usize,
            0.05,
            0.0,
        );
        let b = h3rand::make_param_f32(
            "dit.refiner.probe.adaln.bias",
            arch.adaln_out_features() as usize,
            0.02,
            0.0,
        );
        let projected = adaln::adaln_project(
            &t_emb,
            2,
            arch.time_embed_dim,
            &w,
            arch.adaln_out_features(),
            &b,
            true,
        );
        let shift = adaln::adaln_chunk(&projected, 2, modality as i64, arch.hidden_size, 6, 0);
        let scale = adaln::adaln_chunk(&projected, 2, modality as i64, arch.hidden_size, 6, 1);
        let modulate = |row_of: &dyn Fn(usize) -> usize| -> Vec<f32> {
            (0..ROWS * h)
                .map(|i| {
                    let m = row_of(i / h);
                    base[i] * (1.0 + scale[m]) + shift[m]
                })
                .collect()
        };
        let first = modulate(&|row| row % modality);
        let second = modulate(&|row| modality + row % modality);
        assert_ne!(first, second, "the two AdaLN contexts must differ");

        // RoPE consumer (main block stack): `apply_rope`. The position grid is
        // `[rows, 3]` fp64 (`t, h, w`).
        let inv_freq = h3rand::h3_rand_f32("dit.refiner.probe.inv_freq", 2);
        let grid = |scale: f64| -> Vec<f64> {
            (0..ROWS)
                .flat_map(|r| {
                    let r = r as f64;
                    [r * scale, r * scale * 0.5, r * scale * 0.25]
                })
                .collect()
        };
        let positions_a = grid(1.0);
        let positions_b = grid(2.0);
        let freqs_a = rope::rope_freqs(&positions_a, ROWS, &inv_freq);
        let freqs_b = rope::rope_freqs(&positions_b, ROWS, &inv_freq);
        let heads = arch.num_attention_heads as usize;
        let head_dim = arch.attention_head_dim as usize;
        let rot_dim = 6 * inv_freq.len();
        let mut rot_a = inputs.x.clone();
        let mut rot_b = inputs.x.clone();
        rope::apply_rope(&mut rot_a, ROWS, heads, head_dim, &freqs_a, rot_dim);
        rope::apply_rope(&mut rot_b, ROWS, heads, head_dim, &freqs_b, rot_dim);
        assert_ne!(
            rot_a, rot_b,
            "the two RoPE contexts must move the block path"
        );
    }
}
