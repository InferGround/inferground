//! Per-layer 4-stream mHC-4096 weight residency and sublayer launch helpers.
//!
//! Each of the 45 trunk layers carries two mHC sublayers (`attn` and `ffn`), each backed by:
//! - `hc_{attn,ffn}_fn`:    BF16 `[24, 16384]` (projects flattened 4-stream `[T, 16384]` -> `dot_mix [T, 24]` F32)
//! - `hc_{attn,ffn}_scale`: F32  `[3]` (`[scale_pre, scale_post, scale_comb]`)
//! - `hc_{attn,ffn}_base`:  F32  `[24]` (`[base_pre(4), base_post(4), base_comb(16)]`)
//!
//! Layer 45 (MTP) does NOT use mHC.

use crate::flash_contract::{HC_DIM, HC_EPS, HC_MIX_DIM, HC_SINKHORN_ITERS, HIDDEN, LAYERS, RMS_NORM_EPS};

/// Device pointers for one mHC sublayer (`attn` or `ffn`).
#[derive(Debug, Clone, Copy)]
pub struct MhcSublayerWeights {
    /// BF16 `[24, 16384]`.
    pub fn_bf16: u64,
    /// F32 `[3]`.
    pub scale_f32: u64,
    /// F32 `[24]`.
    pub base_f32: u64,
}

/// Device pointers for both mHC sublayers of one trunk layer.
#[derive(Debug, Clone, Copy)]
pub struct MhcLayerWeights {
    pub attn: MhcSublayerWeights,
    pub ffn: MhcSublayerWeights,
}

/// Scratch layout sizes (in bytes) for `max_rows` tokens passing through mHC-4096.
#[derive(Debug, Clone, Copy)]
pub struct MhcScratchLayout {
    pub max_rows: usize,
    /// Two ping-pong `[max_rows, 4, 4096]` BF16 stream buffers (`streams_a`, `streams_b`).
    pub streams_bytes: usize,
    /// `[max_rows, 24]` F32 `dot_mix` GEMM output.
    pub dot_mix_bytes: usize,
    /// `[max_rows, 4]` F32 `post_mix`.
    pub post_mix_bytes: usize,
    /// `[max_rows, 16]` F32 `comb_mix`.
    pub comb_mix_bytes: usize,
    /// `[max_rows, 4096]` BF16 collapsed single-stream input to attention / MLP.
    pub collapsed_bytes: usize,
}

impl MhcScratchLayout {
    pub const fn for_rows(max_rows: usize) -> Self {
        Self {
            max_rows,
            streams_bytes: max_rows * HC_DIM * 2,
            dot_mix_bytes: max_rows * HC_MIX_DIM * 4,
            post_mix_bytes: max_rows * 4 * 4,
            comb_mix_bytes: max_rows * 16 * 4,
            collapsed_bytes: max_rows * HIDDEN * 2,
        }
    }

    pub const fn total_bytes(&self) -> usize {
        // Two stream buffers (ping-pong) + dot_mix + post_mix + comb_mix + collapsed
        2 * self.streams_bytes
            + self.dot_mix_bytes
            + self.post_mix_bytes
            + self.comb_mix_bytes
            + self.collapsed_bytes
    }
}

/// Checkpoint suffix names for layer `layer` (0..45) mHC tensors.
pub const MHC_ATTN_SUFFIXES: [&str; 3] = ["hc_attn_fn", "hc_attn_scale", "hc_attn_base"];
pub const MHC_FFN_SUFFIXES: [&str; 3] = ["hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"];

/// Total resident weight bytes for all 45 trunk layers' mHC weights on one GPU.
pub const fn total_mhc_weight_bytes() -> usize {
    let per_sublayer = HC_MIX_DIM * HC_DIM * 2 + 3 * 4 + HC_MIX_DIM * 4;
    LAYERS as usize * 2 * per_sublayer
}

/// Default mHC numeric parameters matching GLM-5.3-Flash checkpoint contract.
#[derive(Debug, Clone, Copy)]
pub struct MhcParams {
    pub hidden_size: i32,
    pub rms_eps: f32,
    pub hc_eps: f32,
    pub sinkhorn_iters: i32,
}

impl Default for MhcParams {
    fn default() -> Self {
        Self {
            hidden_size: HIDDEN as i32,
            rms_eps: RMS_NORM_EPS,
            hc_eps: HC_EPS,
            sinkhorn_iters: HC_SINKHORN_ITERS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mhc_weight_and_scratch_sizes_are_exact() {
        // 45 * 2 * (24 * 16384 * 2 + 12 + 96) = 90 * 786,540 = 70,788,600 B (~67.5 MiB)
        assert_eq!(total_mhc_weight_bytes(), 70_788_600);
        let scratch = MhcScratchLayout::for_rows(4096);
        // 2 * 128 MiB + ~32 MiB collapsed + ~0.7 MiB mix = ~288.7 MiB
        assert!(scratch.total_bytes() < (300usize << 20));
    }
}
