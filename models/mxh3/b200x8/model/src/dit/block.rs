//! P3.2-q D3-g: the DiT transformer block.
//!
//! Ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3.cpp:707-730` -- the body of the block
//! stack loop opened at `:684-687` -- cross-checked against the Python host twin
//! `scripts/mxh3/h3_ref_dit.py:589 (RefDiT.__call__)-603 (RefDiT.__call__)` (the `for block in self.blocks:` loop in
//! `RefDiT.__call__`). The brief cited the twin at `:351-364`; those lines are
//! the tensor-table helper, so the citation was stale and the real block stack is at
//! `:589-603` (verified by reading the file).
//!
//! ```cpp
//!     RmsNormRows(stream.data(), block.norm1.Ptr<float>(), normed.data(), seq_len, hidden,
//!                 params.norm_eps);
//!     dt.Apply(normed);
//!     ModulateScaleShift(normed.data(), seq_len, hidden, shift_msa.data(), scale_msa.data(),
//!                        combined.data());
//!     dt.Apply(normed);  // _modulate_scale_shift casts its result to the stream dtype
//!     AttentionForward(q, params, AttnOf(block), normed.data(), seq_len, freqs.data(),
//!                      inputs.cu_seqlens, num_reqs, dt, tmp.data(),
//!                      lora_find(bp + ".attn.qkv_proj.weight"),
//!                      lora_find(bp + ".attn.out_proj.weight"));
//!     ModulateGate(stream.data(), seq_len, hidden, gate_msa.data(), tmp.data(), combined.data());
//!     dt.Apply(stream);
//!
//!     RmsNormRows(stream.data(), block.norm2.Ptr<float>(), normed.data(), seq_len, hidden,
//!                 params.norm_eps);
//!     dt.Apply(normed);
//!     ModulateScaleShift(normed.data(), seq_len, hidden, shift_mlp.data(), scale_mlp.data(),
//!                        combined.data());
//!     dt.Apply(normed);
//!     MlpForward(q, params, block.fc1, block.fc2, normed.data(), seq_len, dt, tmp.data(),
//!                lora_find(bp + ".mlp.fc1.weight"),
//!                lora_find(bp + ".mlp.fc2.weight"));
//!     ModulateGate(stream.data(), seq_len, hidden, gate_mlp.data(), tmp.data(), combined.data());
//!     dt.Apply(stream);
//! ```
//!
//! # The wiring, and why it is the point of this slice
//!
//! The block is a PRE-norm pair, and both residual sites are gated:
//!
//! ```text
//!   residual = stream
//!   normed   = RmsNormRows(stream, norm1)                          // :707-708
//!   normed   = ModulateScaleShift(normed, shift_msa, scale_msa)    // :710-711
//!   tmp      = AttentionForward(normed, freqs, cu_seqlens)         // :713-716
//!   stream   = ModulateGate(residual, gate_msa, tmp)               // :717
//!
//!   residual = stream
//!   normed   = RmsNormRows(stream, norm2)                          // :720-721
//!   normed   = ModulateScaleShift(normed, shift_mlp, scale_mlp)    // :723-724
//!   tmp      = MlpForward(normed, fc1, fc2)                        // :726-728
//!   stream   = ModulateGate(residual, gate_mlp, tmp)               // :729
//! ```
//!
//! `ModulateGate` (`:173-182`) is `residual[i] += gate[i] * other[i]`, so the
//! residual is the stream value from BEFORE the sublayer and is added AFTER the
//! norm + the sublayer. [`BlockWiring`] carries the two documented ways a port
//! can get that order wrong, so the oracle's `--mutation` modes can push a wrong
//! wiring through this very code path; the reference forward path always passes
//! [`BlockWiring::Reference`].
//!
//! # Scope and deferred pieces
//!
//! The six AdaLN chunk tables are materialized OUTSIDE this function by the
//! call site (`minimax_h3.cpp:690-705`, i.e. `AdalnProject` + six `AdalnChunk`
//! calls), already ported in [`crate::dit::adaln`]; [`BlockAdaln`] is the
//! boundary. `MlpForward` (`:294-311`) is the same upstream function the refiner
//! calls, and [`crate::dit::refiner`] (P3.2-o) owns its own private copy of it;
//! this module ports it again for the block rather than re-homing the refiner's
//! copy inside this slice. The two GEMMs are [`adaln::linear`], the norm is
//! [`norm::rms_norm_rows`], the rotation + seam are [`attention::attention_forward`]
//! (`minimax_h3.cpp:231-291`, P3.2-p), and the two modulation helpers are ported
//! here from `:161-182`. The stream-dtype casts (`dt.Apply`) are the C4 bf16
//! stream policy of slice P3.2-s and are NOT modelled: this module is fp32-only,
//! exactly like [`crate::dit::adaln`], [`crate::dit::refiner`] and
//! [`crate::dit::attention`]. Contract C4 keeps the DiT
//! trunk GEMM / attention / MLP bf16-resident while RMSNorm, RoPE and the
//! attention gate stay fp32 islands, which is why the two `dt.Apply` sites after
//! the norms (`:709`, `:712`) and the two after the residuals (`:718`, `:730`)
//! are the boundary this slice defers rather than ignores. The runtime-LoRA
//! arguments of the C++ attention/MLP calls are likewise P3.2-s.

use crate::dit::{adaln, attention, norm, DitArch};

/// The per-block weights (`MiniMaxH3DitBlockWeights` restricted to what the
/// block body consumes, `minimax_h3.cpp:687-730`).
///
/// All weights are `[out_features, in_features]` row-major (`vt::MatmulBT`
/// layout) except the norm scales, which are `[width]`.
#[derive(Clone, Copy, Debug)]
pub struct BlockLayer<'a> {
    /// `blocks.<i>.norm1.weight`, `[hidden]`.
    pub norm1: &'a [f32],
    /// `blocks.<i>.norm2.weight`, `[hidden]`.
    pub norm2: &'a [f32],
    /// `blocks.<i>.attn.*` (`AttentionBlockWeights`, `minimax_h3.cpp:223-227`).
    pub attention: attention::AttentionLayer<'a>,
    /// `blocks.<i>.mlp.fc1.weight`, `[2*ffn, hidden]`.
    pub fc1: &'a [f32],
    /// `blocks.<i>.mlp.fc2.weight`, `[hidden, ffn]`.
    pub fc2: &'a [f32],
}

/// The six AdaLN modulation chunks of one block, each `[m * modality_num,
/// hidden]` row-major.
///
/// The C++ materializes each with `AdalnChunk` (`minimax_h3.cpp:210-220`) out of
/// the `AdalnProject` output (`:690-705`); both are ported in
/// [`crate::dit::adaln`], so the block receives the chunks as boundary inputs
/// exactly like the C++ `ModulateScaleShift` / `ModulateGate` calls do.
#[derive(Clone, Copy, Debug)]
pub struct BlockAdaln<'a> {
    /// Chunk 0: `shift_msa` (`:694-695`).
    pub shift_msa: &'a [f32],
    /// Chunk 1: `scale_msa` (`:696-697`).
    pub scale_msa: &'a [f32],
    /// Chunk 2: `gate_msa` (`:698-699`).
    pub gate_msa: &'a [f32],
    /// Chunk 3: `shift_mlp` (`:700-701`).
    pub shift_mlp: &'a [f32],
    /// Chunk 4: `scale_mlp` (`:702-703`).
    pub scale_mlp: &'a [f32],
    /// Chunk 5: `gate_mlp` (`:704-705`).
    pub gate_mlp: &'a [f32],
}

/// The residual wiring of the block, i.e. the one structural choice this slice
/// exists to pin.
///
/// The C++ has no field for this: the order is implicit in which buffer
/// `RmsNormRows` reads at `:720-721` after `ModulateGate` wrote `stream` at
/// `:717`. The variants exist so the oracle's `--mutation` modes can push a
/// wrong order through the very same code path and show the wiring is
/// load-bearing. Nothing in the crate instantiates the two defect variants
/// outside tests and the candidate emitter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockWiring {
    /// The C++ order: `norm2` reads the POST-attention-residual stream
    /// (`stream` after `:717`), so the second residual is added after the norm.
    Reference,
    /// The documented DEFECT: `norm2` reads the stream from BEFORE the attention
    /// residual was added (`residual`, `:717-720`), i.e. the residual is added
    /// after the norm instead of before it.
    ResidualBeforeNorm,
    /// The documented DEFECT: the second RMSNorm (`:720-721`) is omitted and the
    /// modulated stream is fed to the MLP directly.
    DropSecondNorm,
}

/// `ModulateScaleShift` (`minimax_h3.cpp:161-170`): `x = x * (1 + scale[idx]) +
/// shift[idx]`, per row, with `idx = indices[r]`.
///
/// ```cpp
/// for (int64_t r = 0; r < rows; ++r) {
///   const int64_t idx = indices[r];
///   float* dst = x + r * width;
///   const float* s = scale + idx * width;
///   const float* h = shift + idx * width;
///   for (int64_t i = 0; i < width; ++i) dst[i] = dst[i] * (1.0f + s[i]) + h[i];
/// }
/// ```
///
/// Panics if a buffer is too short for its row.
pub fn modulate_scale_shift(
    x: &mut [f32],
    rows: usize,
    width: usize,
    shift: &[f32],
    scale: &[f32],
    indices: &[i64],
) {
    assert!(x.len() >= rows * width, "minimax_h3 block: x is too short");
    assert!(
        indices.len() >= rows,
        "minimax_h3 block: modulation index row is too short"
    );
    for r in 0..rows {
        let idx = indices[r];
        assert!(idx >= 0, "minimax_h3 block: negative modulation index");
        let idx = idx as usize;
        let dst = &mut x[r * width..(r + 1) * width];
        let s = &scale[idx * width..(idx + 1) * width];
        let h = &shift[idx * width..(idx + 1) * width];
        for i in 0..width {
            // `dst[i] = dst[i] * (1.0f + s[i]) + h[i];`
            dst[i] = dst[i] * (1.0 + s[i]) + h[i];
        }
    }
}

/// `ModulateGate` (`minimax_h3.cpp:173-182`): `residual += gate[idx] * other`,
/// per row, with `idx = indices[r]`.
///
/// ```cpp
/// for (int64_t r = 0; r < rows; ++r) {
///   const int64_t idx = indices[r];
///   float* dst = residual + r * width;
///   const float* g = gate + idx * width;
///   const float* o = other + r * width;
///   for (int64_t i = 0; i < width; ++i) dst[i] += g[i] * o[i];
/// }
/// ```
///
/// This is where the residual enters: `residual` is the pre-sublayer stream and
/// `other` is the sublayer output (`tmp` in the C++).
///
/// Panics if a buffer is too short for its row.
pub fn modulate_gate(
    residual: &mut [f32],
    rows: usize,
    width: usize,
    gate: &[f32],
    other: &[f32],
    indices: &[i64],
) {
    assert!(
        residual.len() >= rows * width,
        "minimax_h3 block: residual is too short"
    );
    assert!(
        other.len() >= rows * width,
        "minimax_h3 block: sublayer output is too short"
    );
    assert!(
        indices.len() >= rows,
        "minimax_h3 block: modulation index row is too short"
    );
    for r in 0..rows {
        let idx = indices[r];
        assert!(idx >= 0, "minimax_h3 block: negative modulation index");
        let idx = idx as usize;
        let dst = &mut residual[r * width..(r + 1) * width];
        let g = &gate[idx * width..(idx + 1) * width];
        let o = &other[r * width..(r + 1) * width];
        for i in 0..width {
            // `dst[i] += g[i] * o[i];`
            dst[i] += g[i] * o[i];
        }
    }
}

/// `MlpForward` (`minimax_h3.cpp:294-311`): `fc1 -> silu(gate) * up -> fc2`.
///
/// `input` is `[rows, hidden]`; the fused gate/up half split is the C++ per-row
/// loop at `:303-307` (twin `h3_ref_dit.py:441-444 (RefMLP.__call__)`). This is the same upstream
/// function the refiner calls; [`crate::dit::refiner`] keeps its own private copy
/// and this module keeps this one, so neither slice re-homes the other's code.
fn block_mlp(arch: &DitArch, fc1: &[f32], fc2: &[f32], input: &[f32], rows: usize) -> Vec<f32> {
    let ffn = arch.ffn_hidden_size as usize;
    let hidden = adaln::linear(
        input,
        rows as i64,
        arch.hidden_size,
        fc1,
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
        fc2,
        arch.hidden_size,
        None,
    )
}

/// The per-call block context: the RoPE table, the packed document bounds and the
/// per-row AdaLN index.
///
/// The C++ reads these straight off the enclosing forward (`freqs` at `:713`,
/// `inputs.cu_seqlens` at `:714`, `combined` at `:676-682`); they are bundled
/// here so the block call stays within the argument-count budget and so the
/// three "ambient" inputs are impossible to confuse at a call site.
#[derive(Clone, Copy, Debug)]
pub struct BlockContext<'a> {
    /// `[rows, rope_rot_dim]` from [`crate::dit::rope::rope_freqs`]. The main
    /// block stack always passes it; the refiner passes `nullptr` (`:620`).
    pub freqs: &'a [f32],
    /// MAIN packed document bounds (`inputs.cu_seqlens`, `n + 1` offsets), NOT
    /// the refiner's own table.
    pub cu_seqlens: &'a [i64],
    /// `combined_indices` (`:676-682`, [`adaln::combined_indices`]).
    pub combined: &'a [i64],
}

/// One DiT transformer block (`minimax_h3.cpp:707-730`; twin
/// `h3_ref_dit.py:589 (RefDiT.__call__)-603 (RefDiT.__call__)`).
///
/// `input` is the packed block stream `[rows, hidden]` fp32 row-major and
/// `context` carries the RoPE table, the MAIN `cu_seqlens` table and the AdaLN
/// index row.
///
/// `wiring` selects the C++ residual order or one of the two documented defects;
/// the reference forward path always passes [`BlockWiring::Reference`]. The seam
/// is NON-CAUSAL at every H3 call site, so `attention::SegmentMask::None` is what
/// this function passes.
///
/// Panics if `input` is shorter than `rows * hidden_size`, if `context.combined`
/// is shorter than `rows`, or if any weight buffer is short.
#[allow(clippy::too_many_arguments)]
fn block_body(
    arch: &DitArch,
    layer: &BlockLayer<'_>,
    adaln: &BlockAdaln<'_>,
    input: &[f32],
    rows: usize,
    context: &BlockContext<'_>,
    wiring: BlockWiring,
    sp: Option<&crate::dit::sp::SpContext<'_>>,
) -> Result<Vec<f32>, String> {
    let combined = context.combined;
    let hidden_size = arch.hidden_size as usize;
    let width = rows * hidden_size;
    assert!(
        input.len() >= width,
        "minimax_h3 block: input does not hold rows * hidden_size elements"
    );
    assert!(
        combined.len() >= rows,
        "minimax_h3 block: combined index row is too short"
    );
    let mut stream = input[..width].to_vec();

    // --- first sub-layer (minimax_h3.cpp:707-718): pre-norm attention ---
    let residual = stream.clone();
    let mut normed = norm::rms_norm_rows(&stream, layer.norm1, rows, hidden_size, arch.norm_eps);
    modulate_scale_shift(
        &mut normed,
        rows,
        hidden_size,
        adaln.shift_msa,
        adaln.scale_msa,
        combined,
    );
    let attn = match sp {
        Some(sp) => crate::dit::sp::sp_attention_forward(
            arch,
            &layer.attention,
            &normed,
            rows,
            Some(context.freqs),
            context.cu_seqlens,
            sp,
        )?,
        None => attention::attention_forward(
            arch,
            &layer.attention,
            &normed,
            rows,
            Some(context.freqs),
            context.cu_seqlens,
            attention::SegmentMask::None,
        ),
    };
    modulate_gate(
        &mut stream,
        rows,
        hidden_size,
        adaln.gate_msa,
        &attn,
        combined,
    );

    // --- second sub-layer (minimax_h3.cpp:720-730): pre-norm MLP ---
    // The residual of the second site is the stream AFTER the attention residual
    // (`residual = stream` at `:719-720`), and the reference `norm2` reads that
    // same post-residual stream.
    let norm_input: &[f32] = match wiring {
        BlockWiring::ResidualBeforeNorm => &residual[..width],
        _ => &stream,
    };
    let second_residual = stream.clone();
    let mut normed = match wiring {
        BlockWiring::DropSecondNorm => norm_input.to_vec(),
        _ => norm::rms_norm_rows(norm_input, layer.norm2, rows, hidden_size, arch.norm_eps),
    };
    modulate_scale_shift(
        &mut normed,
        rows,
        hidden_size,
        adaln.shift_mlp,
        adaln.scale_mlp,
        combined,
    );
    let mlp = block_mlp(arch, layer.fc1, layer.fc2, &normed, rows);
    let mut out = second_residual;
    modulate_gate(&mut out, rows, hidden_size, adaln.gate_mlp, &mlp, combined);
    Ok(out)
}

/// One DiT transformer block (`minimax_h3.cpp:707-730`) on the single machine.
///
/// This is the entry point the forward path has always used. It runs the SAME body as
/// [`block_forward_sharded`] with no USP context, and `sp = None` cannot fail, so its
/// behaviour -- including the panics its own doc comment above describes -- is unchanged.
pub fn block_forward(
    arch: &DitArch,
    layer: &BlockLayer<'_>,
    adaln: &BlockAdaln<'_>,
    input: &[f32],
    rows: usize,
    context: &BlockContext<'_>,
    wiring: BlockWiring,
) -> Vec<f32> {
    block_body(arch, layer, adaln, input, rows, context, wiring, None)
        .expect("minimax_h3 block: the single-machine path cannot fail")
}

/// The SAME block under Ulysses sequence parallelism (P5.4-b).
///
/// `input_local` is this rank's `[local_rows, hidden]` row shard; `context.freqs` must be
/// that shard's own slice of the position table and `context.combined` its own slice of the
/// AdaLN row index. Everything else in the block is row-local, so the ONLY difference from
/// [`block_forward`] is that the attention runs through
/// [`crate::dit::sp::sp_attention_forward`] with its two exchanges. `context.cu_seqlens`
/// stays the GLOBAL packed-document table.
///
/// It returns the SP path's named error instead of panicking: unlike the single-machine
/// path this one can be handed a rank and world that do not fit the geometry, and the caller
/// is the one that knows what to do about it.
#[allow(clippy::too_many_arguments)]
pub fn block_forward_sharded(
    arch: &DitArch,
    layer: &BlockLayer<'_>,
    adaln: &BlockAdaln<'_>,
    input_local: &[f32],
    local_rows: usize,
    context: &BlockContext<'_>,
    wiring: BlockWiring,
    sp: &crate::dit::sp::SpContext<'_>,
) -> Result<Vec<f32>, String> {
    block_body(
        arch,
        layer,
        adaln,
        input_local,
        local_rows,
        context,
        wiring,
        Some(sp),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dit::rope;
    use crate::h3rand;

    /// `cases.py BLOCK_*` geometry: three segments 3/4/2 over 9 rows.
    const SEGMENTS: [usize; 3] = [3, 4, 2];
    const ROWS: usize = 9;
    const UNIQUE_TIMESTEPS: usize = 2;
    const INVERSE_INDICES: [i64; 9] = [0, 1, 0, 1, 0, 1, 0, 1, 1];
    const TOKEN_TAGS: [i64; 9] = [0, 1, 2, 0, 1, 2, 0, -1, 1];
    /// `cases.py BLOCK_X_STREAM` / `BLOCK_T_EMB_STREAM`.
    const X_STREAM: &str = "dit.block.x";
    const T_EMB_STREAM: &str = "dit.block.t_emb";
    const INV_FREQ_STREAM: &str = "dit.block.rope.inv_freq";
    const POSITION_STREAM: &str = "dit.block.rope.position_ids";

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
    /// oracle case uses (`cases.py::_dit_block_inputs`).
    struct Inputs {
        x: Vec<f32>,
        t_emb: Vec<f32>,
        combined: Vec<i64>,
        freqs: Vec<f32>,
        norm1: Vec<f32>,
        norm2: Vec<f32>,
        qkv: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        out_proj: Vec<f32>,
        fc1: Vec<f32>,
        fc2: Vec<f32>,
        adaln_weight: Vec<f32>,
        adaln_bias: Vec<f32>,
    }

    fn inputs() -> Inputs {
        let arch = DitArch::reduced();
        let h = arch.hidden_size as usize;
        let inner = arch.inner() as usize;
        let head_dim = arch.attention_head_dim as usize;
        let ffn = arch.ffn_hidden_size as usize;
        let p = "blocks.0";
        Inputs {
            x: h3rand::h3_rand_f32(X_STREAM, ROWS * h),
            t_emb: h3rand::h3_rand_f32(
                T_EMB_STREAM,
                UNIQUE_TIMESTEPS * arch.time_embed_dim as usize,
            ),
            combined: INVERSE_INDICES
                .iter()
                .zip(TOKEN_TAGS.iter())
                .map(|(&inverse, &tag)| inverse * crate::dit::ADALN_MODALITY_NUM + tag.max(0))
                .collect(),
            freqs: rope::rope_freqs(
                &h3rand::h3_rand(POSITION_STREAM, ROWS * 3),
                ROWS,
                &h3rand::h3_rand_f32(INV_FREQ_STREAM, arch.rope_inv_freq_len as usize),
            ),
            norm1: h3rand::make_param_f32(&format!("{p}.norm1.weight"), h, 0.1, 1.0),
            norm2: h3rand::make_param_f32(&format!("{p}.norm2.weight"), h, 0.1, 1.0),
            qkv: h3rand::make_param_f32(
                &format!("{p}.attn.qkv_proj.weight"),
                3 * inner * h,
                0.05,
                0.0,
            ),
            q_norm: h3rand::make_param_f32(&format!("{p}.attn.q_norm.weight"), head_dim, 0.1, 1.0),
            k_norm: h3rand::make_param_f32(&format!("{p}.attn.k_norm.weight"), head_dim, 0.1, 1.0),
            out_proj: h3rand::make_param_f32(
                &format!("{p}.attn.out_proj.weight"),
                h * inner,
                0.05,
                0.0,
            ),
            fc1: h3rand::make_param_f32(&format!("{p}.mlp.fc1.weight"), 2 * ffn * h, 0.05, 0.0),
            fc2: h3rand::make_param_f32(&format!("{p}.mlp.fc2.weight"), h * ffn, 0.05, 0.0),
            adaln_weight: h3rand::make_param_f32(
                &format!("{p}.adaln_proj.linear.weight"),
                (arch.adaln_out_features() * arch.time_embed_dim) as usize,
                0.05,
                0.0,
            ),
            adaln_bias: h3rand::make_param_f32(
                &format!("{p}.adaln_proj.linear.bias"),
                arch.adaln_out_features() as usize,
                0.02,
                0.0,
            ),
        }
    }

    /// The six AdaLN chunks, materialized exactly as the C++ does at `:690-705`.
    fn adaln_chunks(inputs: &Inputs) -> [Vec<f32>; 6] {
        let arch = DitArch::reduced();
        let m = UNIQUE_TIMESTEPS as i64;
        let modality = crate::dit::ADALN_MODALITY_NUM;
        let projected = adaln::adaln_project(
            &inputs.t_emb,
            m,
            arch.time_embed_dim,
            &inputs.adaln_weight,
            arch.adaln_out_features(),
            &inputs.adaln_bias,
            true,
        );
        let mut out: [Vec<f32>; 6] = Default::default();
        for (chunk, slot) in out.iter_mut().enumerate() {
            *slot = adaln::adaln_chunk(&projected, m, modality, arch.hidden_size, 6, chunk as i64);
        }
        out
    }

    fn run(inputs: &Inputs, wiring: BlockWiring) -> Vec<f32> {
        let arch = DitArch::reduced();
        let chunks = adaln_chunks(inputs);
        let segments = cu_seqlens();
        let layer = BlockLayer {
            norm1: &inputs.norm1,
            norm2: &inputs.norm2,
            attention: attention::AttentionLayer {
                qkv: &inputs.qkv,
                q_norm: &inputs.q_norm,
                k_norm: &inputs.k_norm,
                out_proj: &inputs.out_proj,
            },
            fc1: &inputs.fc1,
            fc2: &inputs.fc2,
        };
        let adaln = BlockAdaln {
            shift_msa: &chunks[0],
            scale_msa: &chunks[1],
            gate_msa: &chunks[2],
            shift_mlp: &chunks[3],
            scale_mlp: &chunks[4],
            gate_mlp: &chunks[5],
        };
        let context = BlockContext {
            freqs: &inputs.freqs,
            cu_seqlens: &segments,
            combined: &inputs.combined,
        };
        block_forward(&arch, &layer, &adaln, &inputs.x, ROWS, &context, wiring)
    }

    /// P5.4-b: a STACK of blocks under Ulysses must equal the single machine bit for bit.
    ///
    /// The single-block judgement above cannot see a mistake in how one block's output
    /// becomes the next block's input under sharding, and that chaining is exactly what the
    /// real forward does fifty times. Two blocks with the same weights are enough to expose
    /// it: each rank runs the pair, exchanging inside each one, and the merged rows must
    /// equal the single machine's two-block chain exactly.
    #[test]
    fn the_sharded_block_stack_equals_the_single_machine_bit_for_bit() {
        use crate::dit::sp::sp_forward_tests::ThreadBus;
        use crate::dit::sp::{local_rope_table, local_rows, split_rows, SpContext};
        let arch = DitArch::reduced();
        let inputs = inputs();
        let chunks = adaln_chunks(&inputs);
        let segments = cu_seqlens();
        let h = arch.hidden_size as usize;
        let rot_dim = arch.rope_rot_dim() as usize;
        let layer = BlockLayer {
            norm1: &inputs.norm1,
            norm2: &inputs.norm2,
            attention: attention::AttentionLayer {
                qkv: &inputs.qkv,
                q_norm: &inputs.q_norm,
                k_norm: &inputs.k_norm,
                out_proj: &inputs.out_proj,
            },
            fc1: &inputs.fc1,
            fc2: &inputs.fc2,
        };
        let adaln = BlockAdaln {
            shift_msa: &chunks[0],
            scale_msa: &chunks[1],
            gate_msa: &chunks[2],
            shift_mlp: &chunks[3],
            scale_mlp: &chunks[4],
            gate_mlp: &chunks[5],
        };
        let context = BlockContext {
            freqs: &inputs.freqs,
            cu_seqlens: &segments,
            combined: &inputs.combined,
        };
        let mut single = inputs.x.clone();
        for _ in 0..2 {
            single = block_forward(
                &arch,
                &layer,
                &adaln,
                &single,
                ROWS,
                &context,
                BlockWiring::Reference,
            );
        }
        for world in [1usize, 2, 4] {
            let bus = ThreadBus::new(world, false);
            let mut collected: Vec<(usize, Vec<f32>)> = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for rank in 0..world {
                    let bus = &bus;
                    let layer = &layer;
                    let adaln = &adaln;
                    let segments = &segments;
                    let inputs = &inputs;
                    handles.push(scope.spawn(move || -> Result<(usize, Vec<f32>), String> {
                        let spans = split_rows(ROWS, world)?;
                        let own_rows = spans[rank].1 - spans[rank].0;
                        let mut stream = local_rows(&inputs.x, ROWS, h, world, rank)?;
                        let local_freqs =
                            local_rope_table(&inputs.freqs, ROWS, rot_dim, world, rank)?;
                        let local_combined = inputs.combined[spans[rank].0..spans[rank].1].to_vec();
                        let context = BlockContext {
                            freqs: &local_freqs,
                            cu_seqlens: segments,
                            combined: &local_combined,
                        };
                        for _ in 0..2 {
                            stream = block_forward_sharded(
                                &arch,
                                layer,
                                adaln,
                                &stream,
                                own_rows,
                                &context,
                                BlockWiring::Reference,
                                &SpContext::new(rank, world, ROWS, bus)?,
                            )?;
                        }
                        Ok((rank, stream))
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
            let merged = crate::dit::sp::gather_rows(&shards, ROWS, h, world).expect("merge");
            assert_eq!(merged.len(), single.len(), "world={world}");
            for (index, (a, b)) in merged.iter().zip(single.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "world={world} element {index}: the sharded block stack must equal the single machine"
                );
            }
        }
    }

    /// P5.4-b: the WHOLE block under Ulysses must equal the single machine bit for bit.
    ///
    /// Every rank does its own row-local work (norms, AdaLN, qkv, RoPE, MLP), its own real
    /// exchange through the thread bus, its own head group's attention, and its own inverse
    /// exchange; the merged rows must reproduce `run(&inputs, Reference)` exactly. The
    /// AdaLN row index and the position table are sliced WITH the rows here -- handing the
    /// sharded block the global ones is one of the registered mutations.
    #[test]
    fn the_sharded_block_equals_the_single_machine_bit_for_bit() {
        use crate::dit::sp::sp_forward_tests::ThreadBus;
        use crate::dit::sp::{local_rope_table, local_rows, split_rows, SpContext};
        let arch = DitArch::reduced();
        let inputs = inputs();
        let chunks = adaln_chunks(&inputs);
        let segments = cu_seqlens();
        let h = arch.hidden_size as usize;
        let rot_dim = arch.rope_rot_dim() as usize;
        let single = run(&inputs, BlockWiring::Reference);
        for world in [1usize, 2, 4] {
            let bus = ThreadBus::new(world, false);
            let mut collected: Vec<(usize, Vec<f32>)> = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for rank in 0..world {
                    let bus = &bus;
                    let chunks = &chunks;
                    let segments = &segments;
                    let inputs = &inputs;
                    handles.push(scope.spawn(move || -> Result<(usize, Vec<f32>), String> {
                        let spans = split_rows(ROWS, world)?;
                        let own_rows = spans[rank].1 - spans[rank].0;
                        let local_x = local_rows(&inputs.x, ROWS, h, world, rank)?;
                        let local_freqs =
                            local_rope_table(&inputs.freqs, ROWS, rot_dim, world, rank)?;
                        let local_combined = inputs.combined[spans[rank].0..spans[rank].1].to_vec();
                        let layer = BlockLayer {
                            norm1: &inputs.norm1,
                            norm2: &inputs.norm2,
                            attention: attention::AttentionLayer {
                                qkv: &inputs.qkv,
                                q_norm: &inputs.q_norm,
                                k_norm: &inputs.k_norm,
                                out_proj: &inputs.out_proj,
                            },
                            fc1: &inputs.fc1,
                            fc2: &inputs.fc2,
                        };
                        let adaln = BlockAdaln {
                            shift_msa: &chunks[0],
                            scale_msa: &chunks[1],
                            gate_msa: &chunks[2],
                            shift_mlp: &chunks[3],
                            scale_mlp: &chunks[4],
                            gate_mlp: &chunks[5],
                        };
                        let context = BlockContext {
                            freqs: &local_freqs,
                            cu_seqlens: segments,
                            combined: &local_combined,
                        };
                        let out = block_forward_sharded(
                            &arch,
                            &layer,
                            &adaln,
                            &local_x,
                            own_rows,
                            &context,
                            BlockWiring::Reference,
                            &SpContext::new(rank, world, ROWS, bus)?,
                        )?;
                        Ok((rank, out))
                    }));
                }
                for handle in handles {
                    collected.push(
                        handle
                            .join()
                            .expect("a rank thread panicked")
                            .expect("rank failed"),
                    );
                }
            });
            collected.sort_by_key(|(rank, _)| *rank);
            let shards: Vec<Vec<f32>> = collected.into_iter().map(|(_, out)| out).collect();
            let merged = crate::dit::sp::gather_rows(&shards, ROWS, h, world).expect("merge");
            for (index, (a, b)) in merged.iter().zip(single.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "world={world} element {index}: the sharded block must equal the single machine"
                );
            }
        }
    }

    #[test]
    fn block_forward_has_the_case_geometry() {
        let arch = DitArch::reduced();
        let inputs = inputs();
        assert_eq!(inputs.x.len(), ROWS * arch.hidden_size as usize);
        assert_eq!(inputs.combined.len(), ROWS);
        // The 9 rows cover ALL SIX AdaLN chunks; a mixed-up chunk index would
        // otherwise go unnoticed.
        let mut seen: Vec<i64> = inputs.combined.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen, vec![0, 1, 2, 3, 4, 5]);
        let out = run(&inputs, BlockWiring::Reference);
        assert_eq!(out.len(), ROWS * arch.hidden_size as usize);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().fold(0.0f32, |a, &v| a.max(v.abs())) > 1e-3);
    }

    #[test]
    fn the_reference_wiring_is_deterministic() {
        let inputs = inputs();
        assert_eq!(
            run(&inputs, BlockWiring::Reference),
            run(&inputs, BlockWiring::Reference)
        );
    }

    #[test]
    fn residual_before_norm_moves_the_output() {
        let inputs = inputs();
        let base = run(&inputs, BlockWiring::Reference);
        let mutated = run(&inputs, BlockWiring::ResidualBeforeNorm);
        assert_ne!(base, mutated);
        let outside = base
            .iter()
            .zip(mutated.iter())
            .filter(|(g, m)| (*m - *g).abs() > gate_limit(**g))
            .count();
        assert!(
            outside > 0,
            "the residual-before-norm defect must leave the f32 gate"
        );
    }

    #[test]
    fn drop_second_norm_moves_the_output_on_most_elements() {
        let inputs = inputs();
        let base = run(&inputs, BlockWiring::Reference);
        let mutated = run(&inputs, BlockWiring::DropSecondNorm);
        let outside = base
            .iter()
            .zip(mutated.iter())
            .filter(|(g, m)| (*m - *g).abs() > gate_limit(**g))
            .count();
        assert!(
            outside > base.len() / 2,
            "omitting the second RMSNorm must move the whole stream, got {outside}/{}",
            base.len()
        );
    }

    #[test]
    fn the_two_wiring_defects_are_distinct() {
        let inputs = inputs();
        assert_ne!(
            run(&inputs, BlockWiring::ResidualBeforeNorm),
            run(&inputs, BlockWiring::DropSecondNorm)
        );
    }

    #[test]
    fn modulate_scale_shift_matches_the_cxx_formula() {
        // `x = x * (1 + scale[idx]) + shift[idx]`, per row, where `idx` selects
        // the modulation ROW (`:161-170`).
        let shift = [0.5f32, -0.25, 1.0, 2.0];
        let scale = [0.1f32, 0.2, -0.5, 0.0];
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        modulate_scale_shift(&mut x, 2, 2, &shift, &scale, &[1, 0]);
        // Row 0 uses modulation row 1: scale [-0.5, 0.0], shift [1.0, 2.0].
        assert_eq!(x[0], 1.0 * (1.0 - 0.5) + 1.0);
        assert_eq!(x[1], 2.0 * (1.0 + 0.0) + 2.0);
        // Row 1 uses modulation row 0: scale [0.1, 0.2], shift [0.5, -0.25].
        assert_eq!(x[2], 3.0 * (1.0 + 0.1) + 0.5);
        assert_eq!(x[3], 4.0 * (1.0 + 0.2) - 0.25);
    }

    #[test]
    fn modulate_gate_adds_the_gated_sublayer_to_the_residual() {
        // `residual += gate[idx] * other`, per row (`:173-182`).
        let gate = [2.0f32, 3.0, -1.0, 0.5];
        let other = [10.0f32, 20.0, 30.0, 40.0];
        let mut residual = [1.0f32, 1.0, 1.0, 1.0];
        modulate_gate(&mut residual, 2, 2, &gate, &other, &[1, 0]);
        // Row 0 uses gate row 1: [-1.0, 0.5].
        assert_eq!(residual[0], 1.0 - 1.0 * 10.0);
        assert_eq!(residual[1], 1.0 + 0.5 * 20.0);
        // Row 1 uses gate row 0: [2.0, 3.0].
        assert_eq!(residual[2], 1.0 + 2.0 * 30.0);
        assert_eq!(residual[3], 1.0 + 3.0 * 40.0);
    }

    #[test]
    fn the_block_assembles_the_primitives_in_the_cxx_order() {
        // Independent recomputation of `minimax_h3.cpp:707-730` from the public
        // primitives. Any change to the block's wiring -- or to the order in
        // which it consumes a ported primitive -- moves this.
        let arch = DitArch::reduced();
        let h = arch.hidden_size as usize;
        let inputs = inputs();
        let chunks = adaln_chunks(&inputs);
        let got = run(&inputs, BlockWiring::Reference);

        let cu = cu_seqlens();
        let attn_layer = attention::AttentionLayer {
            qkv: &inputs.qkv,
            q_norm: &inputs.q_norm,
            k_norm: &inputs.k_norm,
            out_proj: &inputs.out_proj,
        };
        let mut stream = inputs.x.clone();
        // First sub-layer: `stream` IS the residual (`residual = stream`, `:707`),
        // and the gated attention output is added to it at `:717`.
        let mut normed = norm::rms_norm_rows(&stream, &inputs.norm1, ROWS, h, arch.norm_eps);
        modulate_scale_shift(
            &mut normed,
            ROWS,
            h,
            &chunks[0],
            &chunks[1],
            &inputs.combined,
        );
        let tmp = attention::attention_forward(
            &arch,
            &attn_layer,
            &normed,
            ROWS,
            Some(&inputs.freqs),
            &cu,
            attention::SegmentMask::None,
        );
        modulate_gate(&mut stream, ROWS, h, &chunks[2], &tmp, &inputs.combined);
        assert_ne!(stream, inputs.x, "the gated attention residual must bite");
        // Second sub-layer: the residual is now the POST-attention stream
        // (`residual = stream`, `:719-720`), which is exactly what `norm2` reads.
        let second_residual = stream.clone();
        assert_ne!(second_residual, inputs.x);
        let mut normed = norm::rms_norm_rows(&stream, &inputs.norm2, ROWS, h, arch.norm_eps);
        modulate_scale_shift(
            &mut normed,
            ROWS,
            h,
            &chunks[3],
            &chunks[4],
            &inputs.combined,
        );
        let tmp = block_mlp(&arch, &inputs.fc1, &inputs.fc2, &normed, ROWS);
        modulate_gate(&mut stream, ROWS, h, &chunks[5], &tmp, &inputs.combined);

        assert_eq!(got, stream);
    }
}
