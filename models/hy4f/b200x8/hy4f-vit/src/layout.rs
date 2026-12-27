//! Host-side layouts of the vision tower's weights for the device path,
//! all exact rearrangements of the checkpoint's BF16 values (zeros added, nothing
//! rounded):
//!
//! - q, k, v: each head padded from 96 to 128 rows with zero weights and zero bias, packed
//!   q | k | v: row `part * 2048 + h * 128 + d` of the [6144, 1536] weight is row `h * 96 + d`
//!   of q_proj / k_proj / v_proj for `d < 96`, zero otherwise. The GEMM output is then the
//!   packed QKV layout of the trtllm-gen kernel ([tokens, (16 + 16 + 16) x 128]). The padded
//!   dimensions add `0 * 0` to every q.k and give zero columns of the attention output, so the
//!   attention is the 96-dimensional one exactly.
//! - o_proj: input dimension padded the same way, [1536, 2048], column `h * 128 + d` is column
//!   `h * 96 + d` for `d < 96`, zero otherwise.
//! - merger conv 2x2: the weight's K order changed from (c, ky, kx) to (ky, kx, c), so that the
//!   input of one merged token is two contiguous runs of 2 x 1536 elements of the row-major
//!   [h, w, 1536] tower output (one per ky) and the convolution is two strided-batched GEMMs.
//! - LayerNorm gamma and beta: BF16 to F32 (exact), the dtype FlashInfer's layernorm takes.
//! - the patch convolution [1536, 3, 16, 16] and the 1x1 convolution [6144, 6144, 1, 1] are
//!   plain [N, K] matrices as stored.

use crate::config::{ATTN_PAD, HEADS, HEAD_DIM, HEAD_DIM_PAD, HIDDEN, MERGE, MERGER_HIDDEN, QKV_PAD};

/// BF16 bits to f32 (exact).
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// f32 to the nearest BF16 (ties to even), as the bits.
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    hy4f_image::f32_to_bf16_bits(v)
}

/// LayerNorm gamma or beta: BF16 to F32, exactly.
pub fn to_f32(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16_to_f32(b)).collect()
}

/// Packed, head-padded q | k | v weight [3 * 16 * 128, 1536] from three [1536, 1536] weights.
pub fn pack_qkv_weight(q: &[u16], k: &[u16], v: &[u16]) -> Vec<u16> {
    assert!(q.len() == HIDDEN * HIDDEN && k.len() == q.len() && v.len() == q.len());
    let mut out = vec![0u16; QKV_PAD * HIDDEN];
    for (part, w) in [q, k, v].into_iter().enumerate() {
        for h in 0..HEADS {
            for d in 0..HEAD_DIM {
                let dst = (part * ATTN_PAD + h * HEAD_DIM_PAD + d) * HIDDEN;
                let src = (h * HEAD_DIM + d) * HIDDEN;
                out[dst..dst + HIDDEN].copy_from_slice(&w[src..src + HIDDEN]);
            }
        }
    }
    out
}

/// Packed, head-padded q | k | v bias [6144] from three [1536] biases.
pub fn pack_qkv_bias(q: &[u16], k: &[u16], v: &[u16]) -> Vec<u16> {
    assert!(q.len() == HIDDEN && k.len() == HIDDEN && v.len() == HIDDEN);
    let mut out = vec![0u16; QKV_PAD];
    for (part, b) in [q, k, v].into_iter().enumerate() {
        for h in 0..HEADS {
            for d in 0..HEAD_DIM {
                out[part * ATTN_PAD + h * HEAD_DIM_PAD + d] = b[h * HEAD_DIM + d];
            }
        }
    }
    out
}

/// o_proj weight [1536, 1536] with its input padded per head to [1536, 2048].
pub fn pad_o_proj(w: &[u16]) -> Vec<u16> {
    assert!(w.len() == HIDDEN * HIDDEN);
    let mut out = vec![0u16; HIDDEN * ATTN_PAD];
    for n in 0..HIDDEN {
        for h in 0..HEADS {
            let dst = n * ATTN_PAD + h * HEAD_DIM_PAD;
            let src = n * HIDDEN + h * HEAD_DIM;
            out[dst..dst + HEAD_DIM].copy_from_slice(&w[src..src + HEAD_DIM]);
        }
    }
    out
}

/// Merger 2x2 convolution [6144, 1536, 2, 2] (K index `c * 4 + ky * 2 + kx`) reordered to
/// [6144, 6144] with K index `(ky * 2 + kx) * 1536 + c`.
pub fn reorder_merger_conv(w: &[u16]) -> Vec<u16> {
    let k = HIDDEN * MERGE * MERGE;
    assert!(w.len() == MERGER_HIDDEN * k);
    let mut out = vec![0u16; w.len()];
    for m in 0..MERGER_HIDDEN {
        let row = &w[m * k..(m + 1) * k];
        let dst = &mut out[m * k..(m + 1) * k];
        for c in 0..HIDDEN {
            for ky in 0..MERGE {
                for kx in 0..MERGE {
                    dst[(ky * MERGE + kx) * HIDDEN + c] = row[c * MERGE * MERGE + ky * MERGE + kx];
                }
            }
        }
    }
    out
}

/// The unpadded [rows, 1536] view of rows of 16 heads of 128 (column `h * 96 + d`), from `src`
/// with `stride` elements per row starting at element `offset` (q at 0, k at 2048, v at 4096 of
/// a packed QKV row; the attention output at 0 of a 2048 row).
pub fn unpad_heads(src: &[u16], rows: usize, stride: usize, offset: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(rows * HIDDEN);
    for r in 0..rows {
        let base = r * stride + offset;
        for h in 0..HEADS {
            out.extend_from_slice(&src[base + h * HEAD_DIM_PAD..base + h * HEAD_DIM_PAD + HEAD_DIM]);
        }
    }
    out
}

/// True when every padded column (d >= 96 of every head) of those rows is +0 or -0.
pub fn padding_is_zero(src: &[u16], rows: usize, stride: usize, offset: usize) -> bool {
    (0..rows).all(|r| {
        (0..HEADS).all(|h| {
            let base = r * stride + offset + h * HEAD_DIM_PAD;
            src[base + HEAD_DIM..base + HEAD_DIM_PAD].iter().all(|&b| b & 0x7fff == 0)
        })
    })
}
