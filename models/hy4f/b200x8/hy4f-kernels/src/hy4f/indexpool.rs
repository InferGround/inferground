//! Host FFI and CPU reference for Hy4f Compressed Indexer (IndexPool) CUDA kernels.

use std::ffi::c_void;

#[cfg(not(hy4f_no_cuda))]
use crate::error::check_rt;
use crate::error::Result;
use crate::fp8::{bf16_to_f32, ceil_to_ue8m0, f32_to_bf16_rne, f32_to_e4m3_rne, FP8_E4M3_MAX};
use crate::host::Stream;

pub const INDEX_DIM: usize = 128;
pub const INDEX_HEADS: usize = 16;
pub const DEEPGEMM_HEADS: usize = 32;
pub const GROUP_SIZE: usize = 4;
pub const POOL_PAGE_GROUPS: usize = 64;
pub const MAX_PRIOR_GROUPS: usize = 511;
pub const TOPK_TOKENS: usize = 2048;
/// Exact Hy4f head weight scaling factor: `16^-0.5 * 128^-0.5 = 1 / (32 * sqrt(2))`.
pub const HEAD_WEIGHT_SCALE: f32 = 0.02209708691207961;

#[cfg(not(hy4f_no_cuda))]
extern "C" {
    fn hy4f_indexpool_token_key_norm_bf16(
        in_tk: *const c_void,
        weight: *const c_void,
        out_tk: *mut c_void,
        num_tokens: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_indexpool_pool_rope_fwht_fp8(
        group_tk: *const c_void,
        w_val: *const f32,
        w_gate: *const f32,
        ape: *const f32,
        key_norm_w: *const f32,
        group_first_pos: *const i32,
        cos_sin_table: *const f32,
        dst_group_slots: *const i32,
        k_cache_fp8: *mut c_void,
        k_cache_scale: *mut f32,
        num_groups: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_indexpool_q_rope_fwht_fp8(
        q_bf16: *const c_void,
        hw_bf16: *const c_void,
        positions: *const i32,
        cos_sin_table: *const f32,
        q_fp8_out: *mut c_void,
        weights_out: *mut f32,
        num_tokens: i32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_indexpool_select_expand_2048(
        group_scores: *const f32,
        positions: *const i32,
        req_indices: *const i32,
        page_table: *const i32,
        out_indices: *mut i32,
        num_tokens: i32,
        score_stride: i32,
        page_table_stride: i32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_indexpool_pool_ring_to_page32_fp8(
        norm_tk: *const c_void,
        tail_ring: *const c_void,
        group_src_idx: *const i32,
        w_val: *const f32,
        w_gate: *const f32,
        ape: *const f32,
        key_norm_w: *const f32,
        group_first_pos: *const i32,
        cos_sin_table: *const f32,
        dst_group_slots: *const i32,
        k_cache_page32: *mut c_void,
        num_groups: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_indexpool_scatter_tail_bf16(
        norm_tk: *const c_void,
        src_rows: *const i32,
        dst_ring_slots: *const i32,
        tail_ring: *mut c_void,
        num_tail: i32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_indexpool_gather_page_table(
        seq_pages: *const i32,
        row_to_seq: *const i32,
        row_pages: *mut i32,
        num_rows: i32,
        stride: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Launch `hy4f_indexpool_token_key_norm_bf16`.
///
/// # Safety
/// Device pointers must be valid for `num_tokens * 128` BF16 elements (`weight`: 128 BF16).
pub unsafe fn launch_token_key_norm_bf16(
    in_tk: *const c_void,
    weight: *const c_void,
    out_tk: *mut c_void,
    num_tokens: i32,
    eps: f32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_indexpool_token_key_norm_bf16(in_tk, weight, out_tk, num_tokens, eps, stream.as_raw()),
            "hy4f_indexpool_token_key_norm_bf16",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (in_tk, weight, out_tk, num_tokens, eps, stream);
        Ok(())
    }
}

/// Launch `hy4f_indexpool_pool_rope_fwht_fp8`.
///
/// # Safety
/// All device pointers must be valid for `num_groups` 4-token groups.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_pool_rope_fwht_fp8(
    group_tk: *const c_void,
    w_val: *const f32,
    w_gate: *const f32,
    ape: *const f32,
    key_norm_w: *const f32,
    group_first_pos: *const i32,
    cos_sin_table: *const f32,
    dst_group_slots: *const i32,
    k_cache_fp8: *mut c_void,
    k_cache_scale: *mut f32,
    num_groups: i32,
    eps: f32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_indexpool_pool_rope_fwht_fp8(
                group_tk,
                w_val,
                w_gate,
                ape,
                key_norm_w,
                group_first_pos,
                cos_sin_table,
                dst_group_slots,
                k_cache_fp8,
                k_cache_scale,
                num_groups,
                eps,
                stream.as_raw(),
            ),
            "hy4f_indexpool_pool_rope_fwht_fp8",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (
            group_tk,
            w_val,
            w_gate,
            ape,
            key_norm_w,
            group_first_pos,
            cos_sin_table,
            dst_group_slots,
            k_cache_fp8,
            k_cache_scale,
            num_groups,
            eps,
            stream,
        );
        Ok(())
    }
}

/// Launch `hy4f_indexpool_q_rope_fwht_fp8`.
///
/// # Safety
/// Device pointers must be valid for `num_tokens` rows.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_q_rope_fwht_fp8(
    q_bf16: *const c_void,
    hw_bf16: *const c_void,
    positions: *const i32,
    cos_sin_table: *const f32,
    q_fp8_out: *mut c_void,
    weights_out: *mut f32,
    num_tokens: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_indexpool_q_rope_fwht_fp8(
                q_bf16,
                hw_bf16,
                positions,
                cos_sin_table,
                q_fp8_out,
                weights_out,
                num_tokens,
                stream.as_raw(),
            ),
            "hy4f_indexpool_q_rope_fwht_fp8",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (q_bf16, hw_bf16, positions, cos_sin_table, q_fp8_out, weights_out, num_tokens, stream);
        Ok(())
    }
}

/// Launch `hy4f_indexpool_select_expand_2048`.
///
/// # Safety
/// Device pointers must be valid for `num_tokens` rows.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_select_expand_2048(
    group_scores: *const f32,
    positions: *const i32,
    req_indices: *const i32,
    page_table: *const i32,
    out_indices: *mut i32,
    num_tokens: i32,
    score_stride: i32,
    page_table_stride: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_indexpool_select_expand_2048(
                group_scores,
                positions,
                req_indices,
                page_table,
                out_indices,
                num_tokens,
                score_stride,
                page_table_stride,
                stream.as_raw(),
            ),
            "hy4f_indexpool_select_expand_2048",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (
            group_scores,
            positions,
            req_indices,
            page_table,
            out_indices,
            num_tokens,
            score_stride,
            page_table_stride,
            stream,
        );
        Ok(())
    }
}

/// Launch `hy4f_indexpool_pool_ring_to_page32_fp8`.
///
/// # Safety
/// All device pointers must be valid for `num_groups` 4-token groups.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_pool_ring_to_page32_fp8(
    norm_tk: *const c_void,
    tail_ring: *const c_void,
    group_src_idx: *const i32,
    w_val: *const f32,
    w_gate: *const f32,
    ape: *const f32,
    key_norm_w: *const f32,
    group_first_pos: *const i32,
    cos_sin_table: *const f32,
    dst_group_slots: *const i32,
    k_cache_page32: *mut c_void,
    num_groups: i32,
    eps: f32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_indexpool_pool_ring_to_page32_fp8(
                norm_tk,
                tail_ring,
                group_src_idx,
                w_val,
                w_gate,
                ape,
                key_norm_w,
                group_first_pos,
                cos_sin_table,
                dst_group_slots,
                k_cache_page32,
                num_groups,
                eps,
                stream.as_raw(),
            ),
            "hy4f_indexpool_pool_ring_to_page32_fp8",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (
            norm_tk,
            tail_ring,
            group_src_idx,
            w_val,
            w_gate,
            ape,
            key_norm_w,
            group_first_pos,
            cos_sin_table,
            dst_group_slots,
            k_cache_page32,
            num_groups,
            eps,
            stream,
        );
        Ok(())
    }
}

/// Launch `hy4f_indexpool_scatter_tail_bf16`.
///
/// # Safety
/// Device pointers must be valid for `num_tail` entries.
pub unsafe fn launch_scatter_tail_bf16(
    norm_tk: *const c_void,
    src_rows: *const i32,
    dst_ring_slots: *const i32,
    tail_ring: *mut c_void,
    num_tail: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_indexpool_scatter_tail_bf16(
                norm_tk,
                src_rows,
                dst_ring_slots,
                tail_ring,
                num_tail,
                stream.as_raw(),
            ),
            "hy4f_indexpool_scatter_tail_bf16",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (norm_tk, src_rows, dst_ring_slots, tail_ring, num_tail, stream);
        Ok(())
    }
}

/// Launch `hy4f_indexpool_gather_page_table`.
///
/// # Safety
/// Device pointers must be valid for `num_rows * stride` int32 entries.
pub unsafe fn launch_gather_page_table(
    seq_pages: *const i32,
    row_to_seq: *const i32,
    row_pages: *mut i32,
    num_rows: i32,
    stride: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_indexpool_gather_page_table(
                seq_pages,
                row_to_seq,
                row_pages,
                num_rows,
                stride,
                stream.as_raw(),
            ),
            "hy4f_indexpool_gather_page_table",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (seq_pages, row_to_seq, row_pages, num_rows, stride, stream);
        Ok(())
    }
}

/// Normalized 128-point Walsh-Hadamard transform (CPU reference).
pub fn fwht_128_host(vec: &mut [f32; INDEX_DIM]) {
    let mut stride = 1usize;
    while stride < INDEX_DIM {
        let step = stride * 2;
        for base in (0..INDEX_DIM).step_by(step) {
            for j in 0..stride {
                let a = vec[base + j];
                let b = vec[base + j + stride];
                vec[base + j] = a + b;
                vec[base + j + stride] = a - b;
            }
        }
        stride = step;
    }
    let scale = (INDEX_DIM as f32).sqrt().recip();
    for x in vec.iter_mut() {
        *x *= scale;
    }
}

/// CPU reference for trailing-64 GPT-J RoPE + deinterleave + FWHT-128 + pow2 FP8.
pub fn rope_fwht_fp8_host(
    input_f32: &[f32; INDEX_DIM],
    cos_sin_64: &[f32; 64],
) -> ([u8; INDEX_DIM], f32) {
    let mut v = [0.0f32; INDEX_DIM];
    for i in 0..INDEX_DIM {
        v[i] = bf16_to_f32(f32_to_bf16_rne(input_f32[i]));
    }
    let mut deint = [0.0f32; INDEX_DIM];
    deint[..64].copy_from_slice(&v[..64]);
    for p in 0..32 {
        let c = cos_sin_64[p];
        let s = cos_sin_64[32 + p];
        let x0 = v[64 + 2 * p];
        let x1 = v[64 + 2 * p + 1];
        deint[64 + p] = bf16_to_f32(f32_to_bf16_rne(x0 * c - x1 * s));
        deint[96 + p] = bf16_to_f32(f32_to_bf16_rne(x0 * s + x1 * c));
    }
    fwht_128_host(&mut deint);
    let amax = deint.iter().fold(0.0f32, |acc, &x| acc.max(x.abs())).max(1e-4);
    let scale = ceil_to_ue8m0(amax / FP8_E4M3_MAX);
    let mut out = [0u8; INDEX_DIM];
    for i in 0..INDEX_DIM {
        let q = (deint[i] / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
        out[i] = f32_to_e4m3_rne(q);
    }
    (out, scale)
}

/// CPU reference for strictly-prior Top-511 group selection + ascending sort + 4x expand
/// + unconditional own-group causal tail -> 2048 physical slots.
pub fn select_expand_2048_host(scores: &[f32], pos: i32, page_table: &[i32]) -> [i32; TOPK_TOKENS] {
    let mut out = [-1i32; TOPK_TOKENS];
    let map = |p: i32| page_table[(p >> 6) as usize] * 64 + (p & 63);
    if pos < TOPK_TOKENS as i32 {
        for i in 0..=(pos as usize) {
            out[i] = map(i as i32);
        }
        return out;
    }
    let upper = (pos >> 2) as usize;
    let mut cand: Vec<(f32, usize)> = (0..upper)
        .map(|g| {
            let s = scores[g];
            (if s.is_nan() { f32::NEG_INFINITY } else { s }, g)
        })
        .collect();
    cand.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut top: Vec<usize> = cand.into_iter().take(MAX_PRIOR_GROUPS).map(|(_, g)| g).collect();
    top.sort_unstable();
    for (slot, g) in top.into_iter().enumerate() {
        for r in 0..4 {
            out[slot * 4 + r] = map((g * 4 + r) as i32);
        }
    }
    let tail_base = (upper * 4) as i32;
    for r in 0..=((pos - tail_base) as usize) {
        out[MAX_PRIOR_GROUPS * 4 + r] = map(tail_base + r as i32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_128_is_involutory() {
        let mut orig = [0.0f32; INDEX_DIM];
        for (i, x) in orig.iter_mut().enumerate() {
            *x = ((i as f32) * 0.13).sin();
        }
        let mut v = orig;
        fwht_128_host(&mut v);
        fwht_128_host(&mut v);
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn select_expand_excludes_own_group_even_at_mod3() {
        // pos = 4099 -> pos % 4 == 3, own_group = 1024; strictly prior = 0..1024.
        let pos = 4099;
        let pages: Vec<i32> = (0..100).map(|p| p + 10).collect();
        let mut scores = vec![0.0f32; 1025];
        for (g, s) in scores.iter_mut().enumerate() {
            *s = g as f32;
        }
        scores[1024] = 1e9; // own group has huge score, must NOT be picked in top-511!
        let out = select_expand_2048_host(&scores, pos, &pages);
        // Top-511 strictly prior groups are 513..=1023 sorted ascending.
        assert_eq!(out[0], pages[513 * 4 / 64] * 64 + (513 * 4 % 64));
        assert_eq!(out[2043], pages[4095 / 64] * 64 + (4095 % 64));
        // Own-group tail: 4096..=4099 in slots 2044..=2047.
        for r in 0..4 {
            let p = 4096 + r;
            assert_eq!(out[2044 + r], pages[p / 64] * 64 + (p % 64) as i32);
        }
    }
}
