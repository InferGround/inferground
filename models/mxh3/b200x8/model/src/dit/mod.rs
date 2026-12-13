//! DiT (denoiser transformer) slices of the MiniMax-H3 forward.
//!
//! # Scope of this module tree
//!
//! Ten Phase-3 slices (P3.2-k/-l/-m/-n/-o/-p/-q/-r/-s/-t) live here so far, all
//! ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3.cpp` with the Python host twin
//! `scripts/mxh3/h3_ref_dit.py` as the executable cross-check:
//!
//! * [`adaln`] -- P3.2-n, the dual-form timestep embedding (fp32 sinusoidal MLP
//!   vs. the pruned `adaln_t_table` curve) and the AdaLN projection/chunk
//!   (`minimax_h3.cpp:184-220`, `:446-497`, `:666-693`);
//! * [`attention`] -- P3.2-p, the packed varlen NON-CAUSAL attention seam:
//!   `AttentionForward` (qkv -> per-head q/k RMSNorm -> optional RoPE ->
//!   `vt::DFlashBlockAttention(causal=false)` -> out_proj) and the segmented
//!   softmax core it calls (`minimax_h3.cpp:231-291`, `:272-286`). Segment
//!   isolation across `cu_seqlens` and the non-causal shape are the two
//!   invariants. The host reference seam is the default; the kernel swap
//!   (P3.2-p second half) is an opt-in switch there: the FMHA closure runs only
//!   when the `fmha-closure` feature is built in **and**
//!   `MXH3_ATTN_BACKEND=fmha` is set, so rollback needs no rebuild;
//! * [`block`] -- P3.2-q, ONE DiT transformer block assembled out of the
//!   primitives above: `norm1 -> AdaLN(m) -> attention -> gated residual ->
//!   norm2 -> AdaLN(m) -> MLP -> gated residual` (`minimax_h3.cpp:707-730`; twin
//!   `:589-603`). The residual WIRING ORDER (the residual is the pre-sublayer
//!   stream and is added after the norm) is the load-bearing invariant;
//! * [`final_layer`] -- P3.2-r, the DiT final layer and its dual output heads:
//!   `final_adaln -> RMSNorm(final_norm) -> ModulateScaleShift(inverse_indices) ->
//!   video_out / audio_out (fp32 islands, contract
//!   C4) -> select the `infer_out_pos` / `audio_pos` rows ->
//!   zero the pinned mask rows` (`minimax_h3.cpp:733-786`; twin `:605-617`). The
//!   after-selection MASK ZEROING and the direct `inverse_indices` modulation
//!   indexing are the two load-bearing invariants;
//! * [`dtype`] -- P3.2-s, the stream-dtype policy: `RoundBf16` (round-to-nearest-
//!   even on the f32 pattern, inf/NaN passed through with the low mantissa
//!   truncated, `minimax_h3.cpp:63-79`) and `StreamDtype` (one `bf16` bool; the
//!   fp32 gate is the identity, the bf16 stream rounds IN PLACE,
//!   `minimax_h3.cpp:81-92`). The two patch-island streams are cast at TWO
//!   SEPARATE points (`dt.Apply(video_embed); dt.Apply(audio_embed);`,
//!   `:653-654`); a single shared/hoisted `RoundBf16` over both is the documented
//!   defect, and the fp32-island boundary is the one C4 sets.
//!   Unlike every other slice here this port IS bit-exact with the twin for every
//!   finite value (exact integer bit manipulation, no accumulation);
//! * [`norm`] -- P3.2-m, the row-wise RMSNorm with fp64 variance accumulation
//!   and the per-head q/k norm (`RmsNormRows`, `minimax_h3.cpp:49-59`, called
//!   per head at `:256-261`): the fp64 accumulation and the eps site are the two
//!   load-bearing line-level details;
//! * [`refiner`] -- P3.2-o, the token refiner, a pre-norm stack with NO AdaLN and
//!   no RoPE that runs on its own `refiner_cu_seqlens` (`minimax_h3.cpp:608-639`):
//!   segment isolation and the absence of AdaLN/RoPE are the two invariants;
//! * [`rope`] -- P3.2-l, the fp32 rotary embedding (`RopeFreqs` / `ApplyRope`,
//!   `minimax_h3.cpp:119-158`): the whole-block `[t|h|w]` duplication and the
//!   bit-exact pass-through outside `rot_dim`;
//! * [`tensors`] -- P3.2-k, the checkpoint name -> shape -> byte-interval
//!   contract and the fp32-island set
//!   (`minimax_h3.cpp:381-443`;
//!   `minimax_h3_transformer.py:95-110 (MINIMAX_H3_FP32_PARAM_NAMES)`,
//!   `:111 (MINIMAX_H3_FP32_BUFFER_NAMES)`);
//!
//! Citations: every `minimax_h3_transformer.py:<line>` in PROSE here is VERIFIED against the
//! vendored revision and carries its symbol; a number inside a quoted C++ block is upstream's
//! own, verbatim. `scripts/mxh3/check-transformer-citations.py` is the gate (the inherited C++
//! numbers stay as the historical record in `scripts/mxh3/upstream/INTEGRITY.md`).
//! * [`weights`] -- P3.2-k, the load-time grouped-qkv fold and the fused
//!   gate/up half split (`minimax_h3.cpp:499-529`, `:412-414`);
//! * [`forward`] -- P3.2-t, the whole reduced-geometry DiT forward: the block
//!   STACK, the token refiner ahead of it, the final layer behind it and the
//!   stream-dtype policy at every C++ cast point (`minimax_h3.cpp:600-790`; twin
//!   `h3_ref_dit.py:562-617 (RefDiT.__call__)`). It adds no arithmetic of its own; the per-slice
//!   invariants are the ones it composes. The packed-sequence INPUTS arrive
//!   through [`forward::DitInputs`] because MiniMax-H3 sequence packing is D1
//!   slices d/e/f/g and is not ported yet -- the Rust judgement starts at the DiT
//!   input tensors and is stated as such in the emitter.
//!
//! # What is deliberately absent
//!
//! The rest of the DiT is later slices and is NOT stubbed here. The whole-forward
//! wiring now exists ([`forward`]) for the reduced geometry only, so the
//! constructed-curve identity that the oracle's
//! `curve_pruned_dit_reproduces_unpruned` property asserts end-to-end is still
//! reproduced here only at the AdaLN slice boundary (see
//! [`adaln::TimestepForm`] and its tests): [`forward`] implements the UNPRUNED
//! form, which is the form every whole-forward L1 case pins. The shipped
//! 5376-wide geometry and the packed-sequence builders are later slices.
//!
//! # Geometry
//!
//! [`DitArch`] mirrors the Python twin's `ARCH` mapping
//! (`h3_ref_dit.py:31 (ARCH)-49 (ARCH)`, with the two derived fields at
//! `:50 (ARCH["adaln_out_features"])` and `:51 (ARCH["final_adaln_out_features"])`) and the derived helpers of
//! `MiniMaxH3DitParams` (`minimax_h3.h:67-106`). Only the reduced oracle
//! geometry is provided: it is the one the L1 goldens pin, so it is the one the
//! candidate emitter and the tensor-table tests are judged against. The shipped
//! 5376-wide geometry is a config value, not a new mechanism, and arrives with
//! the slice that first needs it.

pub mod adaln;
pub mod assembly;
pub mod attention;
pub mod block;
pub mod denoise;
// P6.1 step 6h: the per-op device-vs-host numeric gate. It is a
// machine instrument only -- `#![cfg(test)]` inside the file keeps every helper out of
// a non-test build -- and it exists only in a build that can name the device ops.
#[cfg(feature = "cuda-exec")]
pub mod device_ops_gate;
pub mod device_tables;
pub mod dtype;
pub mod final_layer;
pub mod forward;
#[cfg(feature = "cuda-exec")]
pub mod forward_device;
// P6.2 step 4d: the device-side 8-way sharded DiT forward ("device-SP"), the SP twin of
// `forward_device` that 4c's named `Device + SP` refusal is waiting for.
#[cfg(feature = "cuda-exec")]
#[cfg(all(feature = "cuda-exec", feature = "nccl-a2a"))]
pub mod forward_device_sp;
pub mod norm;
pub mod refiner;
pub mod rope;
pub mod sp;
#[cfg(test)]
pub mod st_fixture;
pub mod st_weights;
pub mod tensors;
pub mod weights;
#[cfg(feature = "cuda-exec")]
pub mod weights_device;

/// AdaLN modality count (`kMiniMaxH3AdalnModalityNum`,
/// `minimax_h3.h:104-106`; `minimax_h3_transformer.py:116 (MINIMAX_H3_ADALN_MODALITY_NUM)`,
/// combined at `:1290 (MiniMaxH3DiTModel.forward)`): token tags are
/// `-1` padding and `0/1/2` for video/text/audio.
pub const ADALN_MODALITY_NUM: i64 = 3;

/// The DiT architecture (geometry only), mirroring the twin's `ARCH` dict.
///
/// Field order and names follow `h3_ref_dit.py:31 (ARCH)-49 (ARCH)` so a reader can line the
/// two up one-for-one. `adaln_out_features` / `final_adaln_out_features` are
/// derived (`h3_ref_dit.py:50 (ARCH["adaln_out_features"])`,
/// `:51 (ARCH["final_adaln_out_features"])`) rather than stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DitArch {
    /// `num_layers`.
    pub num_layers: i64,
    /// `token_refiner_num_layers`.
    pub token_refiner_num_layers: i64,
    /// `hidden_size`.
    pub hidden_size: i64,
    /// `num_attention_heads` (H3 is MHA, so this is also the KV head count).
    pub num_attention_heads: i64,
    /// `attention_head_dim`.
    pub attention_head_dim: i64,
    /// `ffn_hidden_size`.
    pub ffn_hidden_size: i64,
    /// `latents_dim` (video VAE latent channels).
    pub latents_dim: i64,
    /// `audio_latents_dim`.
    pub audio_latents_dim: i64,
    /// `patch_size` as `(t, h, w)`.
    pub patch_size: [i64; 3],
    /// `text_dim` (H3-Encoder hidden width).
    pub text_dim: i64,
    /// `timestep_input_dim`.
    pub timestep_input_dim: i64,
    /// `time_embed_hidden_size`.
    pub time_embed_hidden_size: i64,
    /// `time_embed_dim`.
    pub time_embed_dim: i64,
    /// `rope_inv_freq_len`.
    pub rope_inv_freq_len: i64,
    /// `norm_eps`.
    pub norm_eps: f64,
    /// `qk_norm_eps`.
    pub qk_norm_eps: f64,
    /// `final_norm_eps`.
    pub final_norm_eps: f64,
}

impl DitArch {
    /// The SHIPPED FL2VA geometry.
    ///
    /// Transcribed from the checkpoint's own `FL2VA/transformer/config.json`
    /// (`_class_name: MiniMaxH3DiTModel`, sha256
    /// `f619093a231fcfbcc3d035bec26c50ad864e7331a500d5c519f5045dc1e50458`,
    /// fetched from `https://hf-mirror.com/MiniMaxAI/MiniMax-H3/resolve/main/FL2VA/transformer/config.json`),
    /// not from a guess. `adaln_out_features`/`final_adaln_out_features` are derived,
    /// exactly as the config records them (96768 = 6*5376*3, 10752 = 2*5376).
    pub const fn shipped() -> DitArch {
        DitArch {
            num_layers: 50,
            token_refiner_num_layers: 2,
            hidden_size: 5376,
            num_attention_heads: 56,
            attention_head_dim: 128,
            ffn_hidden_size: 14336,
            latents_dim: 24,
            audio_latents_dim: 32,
            patch_size: [1, 2, 2],
            text_dim: 5120,
            timestep_input_dim: 256,
            time_embed_hidden_size: 5376,
            time_embed_dim: 2688,
            rope_inv_freq_len: 16,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
        }
    }

    /// The reduced oracle geometry (`h3_ref_dit.py:31 (ARCH)-49 (ARCH)`), i.e. exactly the
    /// frozen `kH3Dit_*` scalars the L1 goldens carry.
    pub const fn reduced() -> DitArch {
        DitArch {
            num_layers: 2,
            token_refiner_num_layers: 1,
            hidden_size: 64,
            num_attention_heads: 4,
            attention_head_dim: 16,
            ffn_hidden_size: 128,
            latents_dim: 8,
            audio_latents_dim: 6,
            patch_size: [1, 2, 2],
            text_dim: 24,
            timestep_input_dim: 16,
            time_embed_hidden_size: 64,
            time_embed_dim: 32,
            rope_inv_freq_len: 2,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
        }
    }

    /// `num_attention_heads * attention_head_dim` (`minimax_h3.cpp:383`).
    pub const fn inner(&self) -> i64 {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Packed video token width
    /// (`MiniMaxH3DitParams::video_row_width`, `minimax_h3.h:92-95`):
    /// `latents_dim * patch_t * patch_h * patch_w`.
    pub const fn video_row_width(&self) -> i64 {
        self.latents_dim * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    /// `6 * hidden_size * 3` (`h3_ref_dit.py:50 (ARCH["adaln_out_features"])`;
    /// `minimax_h3.cpp:364-365`).
    pub const fn adaln_out_features(&self) -> i64 {
        6 * self.hidden_size * ADALN_MODALITY_NUM
    }

    /// `2 * hidden_size` (`h3_ref_dit.py:51 (ARCH["final_adaln_out_features"])`;
    /// `minimax_h3.cpp:366-367`).
    pub const fn final_adaln_out_features(&self) -> i64 {
        2 * self.hidden_size
    }

    /// `6 * rope_inv_freq_len` (`minimax_h3.h:96-99`; `minimax_h3.cpp:368-369`).
    pub const fn rope_rot_dim(&self) -> i64 {
        6 * self.rope_inv_freq_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduced_arch_derived_geometry_matches_the_frozen_goldens() {
        let arch = DitArch::reduced();
        // The 14 `kH3Dit_*` scalars the `l1.dit.weight_contract` case pins.
        assert_eq!(arch.num_layers, 2);
        assert_eq!(arch.token_refiner_num_layers, 1);
        assert_eq!(arch.hidden_size, 64);
        assert_eq!(arch.num_attention_heads, 4);
        assert_eq!(arch.attention_head_dim, 16);
        assert_eq!(arch.ffn_hidden_size, 128);
        assert_eq!(arch.latents_dim, 8);
        assert_eq!(arch.audio_latents_dim, 6);
        assert_eq!(arch.text_dim, 24);
        assert_eq!(arch.timestep_input_dim, 16);
        assert_eq!(arch.time_embed_hidden_size, 64);
        assert_eq!(arch.time_embed_dim, 32);
        assert_eq!(arch.rope_inv_freq_len, 2);
        assert_eq!(arch.video_row_width(), 32);
        // Derived, not stored.
        assert_eq!(arch.inner(), 64);
        assert_eq!(arch.adaln_out_features(), 18 * 64);
        assert_eq!(arch.final_adaln_out_features(), 128);
        assert_eq!(arch.rope_rot_dim(), 12);
    }
}
