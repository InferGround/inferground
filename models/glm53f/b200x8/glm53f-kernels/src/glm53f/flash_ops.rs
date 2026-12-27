//! Rust FFI bindings for GLM-5.3-Flash native CUDA kernels:
//! - 4-stream mHC (hidden=4096, 20-iter Sinkhorn-Knopp)
//! - KDA fused decode / MTP verify / chunked prefill (64H x 128D)
//! - Compressed Indexer (`kpool=4`, no-RoPE LayerNorm, FWHT-128, top-512 + tail -> 2176)
//! - NoPE MLA raw576 FP8 padding/scatter, clamped SwiGLU (10.0), 288E Top-8 router, MTP eh_norm.

#[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
use std::ffi::c_void;

#[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
extern "C" {
    pub fn glm53f_hc_expand_4(
        stream: *mut c_void,
        in_h: *const c_void,
        out_streams: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
    ) -> i32;

    pub fn glm53f_hc_mean_4(
        stream: *mut c_void,
        in_streams: *const c_void,
        out_h: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
    ) -> i32;

    pub fn glm53f_mhc_pre_4096(
        stream: *mut c_void,
        dot_mix: *const f32,
        streams: *const c_void,
        hc_scale: *const f32,
        hc_base: *const f32,
        post_mix: *mut f32,
        comb_mix: *mut f32,
        collapsed: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: i32,
    ) -> i32;

    pub fn glm53f_mhc_pre_fused_4096(
        stream: *mut c_void,
        hc_fn: *const c_void,
        streams: *const c_void,
        hc_scale: *const f32,
        hc_base: *const f32,
        post_mix: *mut f32,
        comb_mix: *mut f32,
        collapsed: *mut c_void,
        num_tokens: i32,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: i32,
    ) -> i32;

    pub fn glm53f_mhc_pre_rmsnorm_4096(
        stream: *mut c_void,
        dot_mix: *const f32,
        streams: *const c_void,
        hc_scale: *const f32,
        hc_base: *const f32,
        norm_w: *const c_void,
        post_mix: *mut f32,
        comb_mix: *mut f32,
        normed: *mut c_void,
        num_tokens: i32,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: i32,
    ) -> i32;

    pub fn glm53f_mhc_post_4096(
        stream: *mut c_void,
        block_out: *const c_void,
        in_streams: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        out_streams: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
    ) -> i32;

    pub fn glm53f_mhc_pre_rmsnorm_fused_4096(
        stream: *mut c_void,
        hc_fn: *const c_void,
        streams: *const c_void,
        dot_partial_scratch: *mut f32,
        hc_scale: *const f32,
        hc_base: *const f32,
        norm_w: *const c_void,
        post_mix: *mut f32,
        comb_mix: *mut f32,
        normed: *mut c_void,
        num_tokens: i32,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: i32,
    ) -> i32;

    pub fn glm53f_mhc_post_pre_rmsnorm_fused_4096(
        stream: *mut c_void,
        block_out: *const c_void,
        in_streams: *const c_void,
        cur_post_mix: *const f32,
        cur_comb_mix: *const f32,
        out_streams: *mut c_void,
        next_hc_fn: *const c_void,
        dot_partial_scratch: *mut f32,
        next_hc_scale: *const f32,
        next_hc_base: *const f32,
        next_norm_w: *const c_void,
        next_post_mix: *mut f32,
        next_comb_mix: *mut f32,
        normed: *mut c_void,
        num_tokens: i32,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: i32,
    ) -> i32;

    pub fn glm53f_kda_fused_forward(
        stream: *mut c_void,
        qkv_raw_bf16: *const c_void,
        qkv_stride: i32,
        g_raw_bf16: *const c_void,
        beta_raw_bf16: *const c_void,
        beta_stride: i32,
        beta_offset: i32,
        o_gate_bf16: *const c_void,
        conv_w_f32: *const f32,
        a_log_f32: *const f32,
        dt_bias_f32: *const f32,
        o_norm_w_f32: *const f32,
        conv_state_bf16: *mut c_void,
        ssm_state_f32: *mut f32,
        init_slots: *const i32,
        out_slots: *const i32,
        cu_seqlens: *const i32,
        out_bf16: *mut c_void,
        batch: i32,
        gate_lower_bound: f32,
        rms_norm_eps: f32,
        save_every_step: i32,
    ) -> i32;

    pub fn glm53f_kpool_knorm(
        stream: *mut c_void,
        in_k_bf16: *const c_void,
        weight_bf16: *const c_void,
        bias_bf16: *const c_void,
        out_k_bf16: *mut c_void,
        num_tokens: i32,
        eps: f32,
    ) -> i32;

    pub fn glm53f_kpool_q_fwht_fp8(
        stream: *mut c_void,
        q_in_bf16: *const c_void,
        w_fp32: *const f32,
        q_fp8: *mut c_void,
        w_scaled: *mut f32,
        num_tokens: i32,
    ) -> i32;

    pub fn glm53f_kpool_compress_write(
        stream: *mut c_void,
        group_k_bf16: *const c_void,
        group_gate_bf16: *const c_void,
        ape_f32: *const f32,
        dst_slots: *const i32,
        k_cache_fp8: *mut c_void,
        k_cache_scale: *mut f32,
        num_groups: i32,
    ) -> i32;

    pub fn glm53f_kpool_compress_indexed_paged(
        stream: *mut c_void,
        step_k_bf16: *const c_void,
        step_gate_bf16: *const c_void,
        tail_k_bf16: *const c_void,
        tail_gate_bf16: *const c_void,
        ape_f32: *const f32,
        group_srcs: *const i32,
        dst_slots: *const i32,
        paged_cache: *mut c_void,
        mirror_slots: *const i32,
        block_kpool: *mut c_void,
        num_groups: i32,
    ) -> i32;

    pub fn glm53f_kpool_restore_from_blocks(
        stream: *mut c_void,
        block_kpool: *const c_void,
        src_blocks: *const i32,
        dst_seq_pages: *const i32,
        paged_cache: *mut c_void,
        num_blocks: i32,
    ) -> i32;

    pub fn glm53f_kpool_save_tail(
        stream: *mut c_void,
        step_k_bf16: *const c_void,
        step_gate_bf16: *const c_void,
        src_rows: *const i32,
        dst_tail_slots: *const i32,
        tail_k_bf16: *mut c_void,
        tail_gate_bf16: *mut c_void,
        num_copies: i32,
    ) -> i32;

    pub fn glm53f_kpool_gather_row_pages(
        stream: *mut c_void,
        seq_pages: *const i32,
        row_to_seq: *const i32,
        out_row_pages: *mut i32,
        num_rows: i32,
        stride: i32,
    ) -> i32;

    pub fn glm53f_kpool_select_top512(
        stream: *mut c_void,
        scores: *const f32,
        group_counts: *const i32,
        score_stride: i32,
        top_groups: *mut i32,
        num_queries: i32,
    ) -> i32;

    pub fn glm53f_kpool_select_top512_offset(
        stream: *mut c_void,
        scores: *const f32,
        group_counts: *const i32,
        row_starts: *const i32,
        score_stride: i32,
        top_groups: *mut i32,
        num_queries: i32,
    ) -> i32;

    pub fn glm53f_kpool_compress_write_paged(
        stream: *mut c_void,
        group_k_bf16: *const c_void,
        group_gate_bf16: *const c_void,
        ape_f32: *const f32,
        dst_slots: *const i32,
        paged_cache: *mut c_void,
        num_groups: i32,
    ) -> i32;

    pub fn glm53f_kpool_expand_topk_seq(
        stream: *mut c_void,
        top_groups: *const i32,
        query_seqlens: *const i32,
        row_to_seq: *const i32,
        page_table: *const i32,
        max_pages: i32,
        page_size: i32,
        out_indices: *mut i32,
        num_queries: i32,
    ) -> i32;

    pub fn glm53f_kpool_expand_topk(
        stream: *mut c_void,
        top_groups: *const i32,
        query_seqlens: *const i32,
        page_table: *const i32,
        max_pages: i32,
        page_size: i32,
        out_indices: *mut i32,
        num_queries: i32,
    ) -> i32;

    pub fn glm53f_pad_512_to_576_fp8(
        stream: *mut c_void,
        src_bf16: *const c_void,
        dst_fp8: *mut c_void,
        num_rows: i32,
        inv_scale: f32,
    ) -> i32;

    pub fn glm53f_transpose_pad_q_512_to_576_fp8(
        stream: *mut c_void,
        src_bf16: *const c_void,
        dst_fp8: *mut c_void,
        num_rows: i32,
        num_heads: i32,
        inv_scale: f32,
    ) -> i32;

    pub fn glm53f_scatter_nope_kv_fp8(
        stream: *mut c_void,
        src_bf16: *const c_void,
        locations: *const i32,
        kv_cache_fp8: *mut c_void,
        num_rows: i32,
        inv_scale: f32,
    ) -> i32;

    pub fn glm53f_swiglu_clamped_bf16(
        stream: *mut c_void,
        gate_up_bf16: *const c_void,
        out_bf16: *mut c_void,
        num_rows: i32,
        width: i32,
        limit: f32,
    ) -> i32;

    pub fn glm53f_swiglu_clamped_interleaved_bf16(
        stream: *mut c_void,
        gate_up_bf16: *const c_void,
        out_bf16: *mut c_void,
        num_rows: i32,
        width: i32,
        limit: f32,
    ) -> i32;

    pub fn glm53f_router_288_top8(
        stream: *mut c_void,
        logits_f32: *const f32,
        bias_f32: *const f32,
        topk_ids: *mut i32,
        topk_weights: *mut f32,
        num_tokens: i32,
        num_experts: i32,
        routed_scaling_factor: f32,
    ) -> i32;

    pub fn glm53f_router_288_top8_padded(
        stream: *mut c_void,
        logits_f32: *const f32,
        bias_f32: *const f32,
        live_rows: *const i32,
        topk_ids: *mut i32,
        topk_weights: *mut f32,
        padded_rows: i32,
        num_experts: i32,
        routed_scaling_factor: f32,
    ) -> i32;

    pub fn glm53f_mtp_fused_eh_norm(
        stream: *mut c_void,
        positions: *const i32,
        embeds_bf16: *const c_void,
        prev_h_bf16: *const c_void,
        enorm_w_bf16: *const c_void,
        hnorm_w_bf16: *const c_void,
        out_2h_bf16: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
        eps: f32,
    ) -> i32;

    pub fn glm53f_kda_split_fa_ga(
        stream: *mut c_void,
        qkvbfg_bf16: *const c_void,
        stride: i32,
        fa_offset: i32,
        ga_offset: i32,
        f_a_bf16: *mut c_void,
        g_a_bf16: *mut c_void,
        rows: i32,
    ) -> i32;

    pub fn glm53f_kda_fb_gb_fused(
        stream: *mut c_void,
        qkvbfg_bf16: *const c_void,
        stride: i32,
        fa_offset: i32,
        ga_offset: i32,
        w_fb_bf16: *const c_void,
        w_gb_bf16: *const c_void,
        g_raw_bf16: *mut c_void,
        o_gate_bf16: *mut c_void,
        rows: i32,
    ) -> i32;

    pub fn glm53f_kda_replay_all_layers(
        stream: *mut c_void,
        layer_ptrs: *const c_void,
        rep_init_slots: *const i32,
        rep_bos: *const i32,
        rep_steps: *const i32,
        rep_dst_slots: *const i32,
        rep_snap_steps: *const i32,
        rep_snap_slots: *const i32,
        num_repairs: i32,
        qkv_stride: i32,
        beta_offset: i32,
        gate_lower_bound: f32,
    ) -> i32;

    pub fn glm53f_kda_splitv_decode(
        stream: *mut c_void,
        qkv_raw_bf16: *const c_void,
        qkv_stride: i32,
        g_raw_bf16: *const c_void,
        beta_raw_bf16: *const c_void,
        beta_stride: i32,
        beta_offset: i32,
        o_gate_bf16: *const c_void,
        conv_w_f32: *const f32,
        a_log_f32: *const f32,
        dt_bias_f32: *const f32,
        o_norm_w_f32: *const f32,
        conv_state_bf16: *mut c_void,
        ssm_state_f32: *mut f32,
        init_slots: *const i32,
        out_slots: *const i32,
        cu_seqlens: *const i32,
        o_raw_f32: *mut f32,
        out_bf16: *mut c_void,
        batch: i32,
        total_tokens: i32,
        gate_lower_bound: f32,
        rms_norm_eps: f32,
        save_every_step: i32,
        max_seq_len_filter: i32,
    ) -> i32;

    pub fn glm53f_kda_chunked_wy_prefill(
        stream: *mut c_void,
        qkv_raw_bf16: *const c_void,
        qkv_stride: i32,
        g_raw_bf16: *const c_void,
        beta_raw_bf16: *const c_void,
        beta_stride: i32,
        beta_offset: i32,
        o_gate_bf16: *const c_void,
        conv_w_f32: *const f32,
        a_log_f32: *const f32,
        dt_bias_f32: *const f32,
        o_norm_w_f32: *const f32,
        conv_state_bf16: *mut c_void,
        ssm_state_f32: *mut f32,
        init_slots: *const i32,
        out_slots: *const i32,
        cu_seqlens: *const i32,
        seq_chunk_start: *const i32,
        seq_chunk_count: *const i32,
        chunk_seq: *const i32,
        chunk_start: *const i32,
        chunk_len: *const i32,
        q_buf: *mut f32,
        k_buf: *mut f32,
        v_buf: *mut f32,
        g_cum_buf: *mut f32,
        beta_buf: *mut f32,
        w_buf: *mut f32,
        u_buf: *mut f32,
        v_new_buf: *mut f32,
        o_inter_buf: *mut f32,
        out_bf16: *mut c_void,
        batch: i32,
        total_chunks: i32,
        total_tokens: i32,
        gate_lower_bound: f32,
        rms_norm_eps: f32,
        save_every_step: i32,
    ) -> i32;

    pub fn glm53f_kda_chunked_wy_prefill_bt64(
        stream: *mut c_void,
        qkv_raw_bf16: *const c_void,
        qkv_stride: i32,
        g_raw_bf16: *const c_void,
        beta_raw_bf16: *const c_void,
        beta_stride: i32,
        beta_offset: i32,
        o_gate_bf16: *const c_void,
        conv_w_f32: *const f32,
        a_log_f32: *const f32,
        dt_bias_f32: *const f32,
        o_norm_w_f32: *const f32,
        conv_state_bf16: *mut c_void,
        ssm_state_f32: *mut f32,
        init_slots: *const i32,
        out_slots: *const i32,
        cu_seqlens: *const i32,
        seq_chunk_start: *const i32,
        seq_chunk_count: *const i32,
        chunk_seq: *const i32,
        chunk_start: *const i32,
        chunk_len: *const i32,
        q_buf: *mut f32,
        k_buf: *mut f32,
        v_buf: *mut f32,
        g_cum_buf: *mut f32,
        beta_buf: *mut f32,
        w_buf: *mut f32,
        u_buf: *mut f32,
        v_new_buf: *mut f32,
        o_inter_buf: *mut f32,
        out_bf16: *mut c_void,
        batch: i32,
        total_chunks: i32,
        total_tokens: i32,
        gate_lower_bound: f32,
        rms_norm_eps: f32,
        save_every_step: i32,
    ) -> i32;

    pub fn glm53f_kpool_proj_fused(
        stream: *mut c_void,
        input_bf16: *const c_void,
        wk_bf16: *const c_void,
        wproj_bf16: *const c_void,
        wgate_bf16: *const c_void,
        k_raw_bf16: *mut c_void,
        w_fp32: *mut c_void,
        gate_bf16: *mut c_void,
        m: i32,
    ) -> i32;
}

/// Constants matching the GLM-5.3-Flash checkpoint geometry.
pub const FLASH_HIDDEN_SIZE: usize = 4096;
pub const FLASH_HC_MULT: usize = 4;
pub const FLASH_HC_SINKHORN_ITERS: i32 = 20;
pub const FLASH_HC_EPS: f32 = 1e-6;
pub const FLASH_RMS_EPS: f32 = 1e-5;
pub const FLASH_KDA_HEADS: usize = 64;
pub const FLASH_KDA_HEAD_DIM: usize = 128;
pub const FLASH_KDA_GATE_LOWER_BOUND: f32 = -5.0;
pub const FLASH_SWIGLU_LIMIT: f32 = 10.0;
pub const FLASH_ROUTED_EXPERTS: usize = 288;
pub const FLASH_TOP_K: usize = 8;
pub const FLASH_ROUTED_SCALING: f32 = 2.5;
pub const FLASH_INDEX_KPOOL: usize = 4;
pub const FLASH_TOPK_BUF_WIDTH: usize = 2176;

use crate::host::{DeviceBuf, Stream};
use crate::{Error, Result};

#[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
fn check_ok(rc: i32, msg: &'static str) -> Result<()> {
    if rc == 1 { Ok(()) } else { Err(Error(msg)) }
}

pub fn hc_expand_4(
    stream: &Stream,
    in_h: &DeviceBuf,
    out_streams: &mut DeviceBuf,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_hc_expand_4(
                stream.as_raw(),
                in_h.ptr().cast(),
                out_streams.ptr_mut().cast(),
                num_tokens as i32,
                hidden_size as i32,
            )
        };
        check_ok(rc, "hc_expand_4")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, in_h, out_streams, num_tokens, hidden_size);
        Err(Error("glm53f-flash-ops: hc_expand_4 requires CUDA build"))
    }
}

pub fn hc_mean_4(
    stream: &Stream,
    in_streams: &DeviceBuf,
    out_h: &mut DeviceBuf,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_hc_mean_4(
                stream.as_raw(),
                in_streams.ptr().cast(),
                out_h.ptr_mut().cast(),
                num_tokens as i32,
                hidden_size as i32,
            )
        };
        check_ok(rc, "hc_mean_4")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, in_streams, out_h, num_tokens, hidden_size);
        Err(Error("glm53f-flash-ops: hc_mean_4 requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mhc_pre_4096(
    stream: &Stream,
    dot_mix: &DeviceBuf,
    streams: &DeviceBuf,
    hc_scale: &DeviceBuf,
    hc_base: &DeviceBuf,
    post_mix: &mut DeviceBuf,
    comb_mix: &mut DeviceBuf,
    collapsed: &mut DeviceBuf,
    num_tokens: usize,
    hidden_size: usize,
    rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: i32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_mhc_pre_4096(
                stream.as_raw(),
                dot_mix.ptr().cast(),
                streams.ptr().cast(),
                hc_scale.ptr().cast(),
                hc_base.ptr().cast(),
                post_mix.ptr_mut().cast(),
                comb_mix.ptr_mut().cast(),
                collapsed.ptr_mut().cast(),
                num_tokens as i32,
                hidden_size as i32,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
            )
        };
        check_ok(rc, "mhc_pre_4096")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, dot_mix, streams, hc_scale, hc_base, post_mix, comb_mix, collapsed,
            num_tokens, hidden_size, rms_eps, hc_eps, sinkhorn_iters,
        );
        Err(Error("glm53f-flash-ops: mhc_pre_4096 requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mhc_pre_fused_4096(
    stream: &Stream,
    hc_fn: &DeviceBuf,
    streams: &DeviceBuf,
    hc_scale: &DeviceBuf,
    hc_base: &DeviceBuf,
    post_mix: &mut DeviceBuf,
    comb_mix: &mut DeviceBuf,
    collapsed: &mut DeviceBuf,
    num_tokens: usize,
    rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: i32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_mhc_pre_fused_4096(
                stream.as_raw(),
                hc_fn.ptr().cast(),
                streams.ptr().cast(),
                hc_scale.ptr().cast(),
                hc_base.ptr().cast(),
                post_mix.ptr_mut().cast(),
                comb_mix.ptr_mut().cast(),
                collapsed.ptr_mut().cast(),
                num_tokens as i32,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
            )
        };
        check_ok(rc, "mhc_pre_fused_4096")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, hc_fn, streams, hc_scale, hc_base, post_mix, comb_mix, collapsed,
            num_tokens, rms_eps, hc_eps, sinkhorn_iters,
        );
        Err(Error("glm53f-flash-ops: mhc_pre_fused_4096 requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mhc_pre_rmsnorm_4096(
    stream: &Stream,
    dot_mix: &DeviceBuf,
    streams: &DeviceBuf,
    hc_scale: &DeviceBuf,
    hc_base: &DeviceBuf,
    norm_w: &DeviceBuf,
    post_mix: &mut DeviceBuf,
    comb_mix: &mut DeviceBuf,
    normed: &mut DeviceBuf,
    num_tokens: usize,
    rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: i32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_mhc_pre_rmsnorm_4096(
                stream.as_raw(),
                dot_mix.ptr().cast(),
                streams.ptr().cast(),
                hc_scale.ptr().cast(),
                hc_base.ptr().cast(),
                norm_w.ptr().cast(),
                post_mix.ptr_mut().cast(),
                comb_mix.ptr_mut().cast(),
                normed.ptr_mut().cast(),
                num_tokens as i32,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
            )
        };
        check_ok(rc, "mhc_pre_rmsnorm_4096")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, dot_mix, streams, hc_scale, hc_base, norm_w, post_mix, comb_mix, normed,
            num_tokens, rms_eps, hc_eps, sinkhorn_iters,
        );
        Err(Error("glm53f-flash-ops: mhc_pre_rmsnorm_4096 requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mhc_pre_rmsnorm_fused_4096(
    stream: &Stream,
    hc_fn: &DeviceBuf,
    streams: &DeviceBuf,
    dot_partial_scratch: &mut DeviceBuf,
    hc_scale: &DeviceBuf,
    hc_base: &DeviceBuf,
    norm_w: &DeviceBuf,
    post_mix: &mut DeviceBuf,
    comb_mix: &mut DeviceBuf,
    normed: &mut DeviceBuf,
    num_tokens: usize,
    rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: i32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_mhc_pre_rmsnorm_fused_4096(
                stream.as_raw(),
                hc_fn.ptr().cast(),
                streams.ptr().cast(),
                dot_partial_scratch.ptr_mut().cast(),
                hc_scale.ptr().cast(),
                hc_base.ptr().cast(),
                norm_w.ptr().cast(),
                post_mix.ptr_mut().cast(),
                comb_mix.ptr_mut().cast(),
                normed.ptr_mut().cast(),
                num_tokens as i32,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
            )
        };
        check_ok(rc, "mhc_pre_rmsnorm_fused_4096")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, hc_fn, streams, dot_partial_scratch, hc_scale, hc_base, norm_w,
            post_mix, comb_mix, normed, num_tokens, rms_eps, hc_eps, sinkhorn_iters,
        );
        Err(Error("glm53f-flash-ops: mhc_pre_rmsnorm_fused_4096 requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mhc_post_pre_rmsnorm_fused_4096(
    stream: &Stream,
    block_out: &DeviceBuf,
    in_streams: &DeviceBuf,
    cur_post_mix: &DeviceBuf,
    cur_comb_mix: &DeviceBuf,
    out_streams: &mut DeviceBuf,
    next_hc_fn: &DeviceBuf,
    dot_partial_scratch: &mut DeviceBuf,
    next_hc_scale: &DeviceBuf,
    next_hc_base: &DeviceBuf,
    next_norm_w: &DeviceBuf,
    next_post_mix: &mut DeviceBuf,
    next_comb_mix: &mut DeviceBuf,
    normed: &mut DeviceBuf,
    num_tokens: usize,
    rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: i32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_mhc_post_pre_rmsnorm_fused_4096(
                stream.as_raw(),
                block_out.ptr().cast(),
                in_streams.ptr().cast(),
                cur_post_mix.ptr().cast(),
                cur_comb_mix.ptr().cast(),
                out_streams.ptr_mut().cast(),
                next_hc_fn.ptr().cast(),
                dot_partial_scratch.ptr_mut().cast(),
                next_hc_scale.ptr().cast(),
                next_hc_base.ptr().cast(),
                next_norm_w.ptr().cast(),
                next_post_mix.ptr_mut().cast(),
                next_comb_mix.ptr_mut().cast(),
                normed.ptr_mut().cast(),
                num_tokens as i32,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
            )
        };
        check_ok(rc, "mhc_post_pre_rmsnorm_fused_4096")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, block_out, in_streams, cur_post_mix, cur_comb_mix, out_streams,
            next_hc_fn, dot_partial_scratch, next_hc_scale, next_hc_base, next_norm_w,
            next_post_mix, next_comb_mix, normed, num_tokens, rms_eps, hc_eps, sinkhorn_iters,
        );
        Err(Error("glm53f-flash-ops: mhc_post_pre_rmsnorm_fused_4096 requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mhc_post_4096(
    stream: &Stream,
    block_out: &DeviceBuf,
    in_streams: &DeviceBuf,
    post_mix: &DeviceBuf,
    comb_mix: &DeviceBuf,
    out_streams: &mut DeviceBuf,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_mhc_post_4096(
                stream.as_raw(),
                block_out.ptr().cast(),
                in_streams.ptr().cast(),
                post_mix.ptr().cast(),
                comb_mix.ptr().cast(),
                out_streams.ptr_mut().cast(),
                num_tokens as i32,
                hidden_size as i32,
            )
        };
        check_ok(rc, "mhc_post_4096")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, block_out, in_streams, post_mix, comb_mix, out_streams, num_tokens, hidden_size);
        Err(Error("glm53f-flash-ops: mhc_post_4096 requires CUDA build"))
    }
}

pub fn swiglu_clamped_bf16(
    stream: &Stream,
    gate_up: &DeviceBuf,
    out: &mut DeviceBuf,
    num_rows: usize,
    width: usize,
    limit: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_swiglu_clamped_bf16(
                stream.as_raw(),
                gate_up.ptr().cast(),
                out.ptr_mut().cast(),
                num_rows as i32,
                width as i32,
                limit,
            )
        };
        check_ok(rc, "swiglu_clamped_bf16")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, gate_up, out, num_rows, width, limit);
        Err(Error("glm53f-flash-ops: swiglu_clamped_bf16 requires CUDA build"))
    }
}

pub fn swiglu_clamped_interleaved_bf16(
    stream: &Stream,
    gate_up: &DeviceBuf,
    out: &mut DeviceBuf,
    num_rows: usize,
    width: usize,
    limit: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_swiglu_clamped_interleaved_bf16(
                stream.as_raw(),
                gate_up.ptr().cast(),
                out.ptr_mut().cast(),
                num_rows as i32,
                width as i32,
                limit,
            )
        };
        check_ok(rc, "swiglu_clamped_interleaved_bf16")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, gate_up, out, num_rows, width, limit);
        Err(Error("glm53f-flash-ops: swiglu_clamped_interleaved_bf16 requires CUDA build"))
    }
}

pub fn router_288_top8(
    stream: &Stream,
    logits: &DeviceBuf,
    bias: &DeviceBuf,
    topk_ids: &mut DeviceBuf,
    topk_weights: &mut DeviceBuf,
    num_tokens: usize,
    routed_scaling_factor: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_router_288_top8(
                stream.as_raw(),
                logits.ptr().cast(),
                bias.ptr().cast(),
                topk_ids.ptr_mut().cast(),
                topk_weights.ptr_mut().cast(),
                num_tokens as i32,
                FLASH_ROUTED_EXPERTS as i32,
                routed_scaling_factor,
            )
        };
        check_ok(rc, "router_288_top8")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, logits, bias, topk_ids, topk_weights, num_tokens, routed_scaling_factor);
        Err(Error("glm53f-flash-ops: router_288_top8 requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn router_288_top8_padded(
    stream: &Stream,
    logits: &DeviceBuf,
    bias: &DeviceBuf,
    live_rows: &DeviceBuf,
    topk_ids: &mut DeviceBuf,
    topk_weights: &mut DeviceBuf,
    padded_rows: usize,
    routed_scaling_factor: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_router_288_top8_padded(
                stream.as_raw(),
                logits.ptr().cast(),
                bias.ptr().cast(),
                live_rows.ptr().cast(),
                topk_ids.ptr_mut().cast(),
                topk_weights.ptr_mut().cast(),
                padded_rows as i32,
                FLASH_ROUTED_EXPERTS as i32,
                routed_scaling_factor,
            )
        };
        check_ok(rc, "router_288_top8_padded")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, logits, bias, live_rows, topk_ids, topk_weights, padded_rows, routed_scaling_factor);
        Err(Error("glm53f-flash-ops: router_288_top8_padded requires CUDA build"))
    }
}

pub fn pad_512_to_576_fp8(
    stream: &Stream,
    src_bf16: &DeviceBuf,
    dst_fp8: &mut DeviceBuf,
    num_rows: usize,
    inv_scale: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_pad_512_to_576_fp8(
                stream.as_raw(),
                src_bf16.ptr().cast(),
                dst_fp8.ptr_mut().cast(),
                num_rows as i32,
                inv_scale,
            )
        };
        check_ok(rc, "pad_512_to_576_fp8")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, src_bf16, dst_fp8, num_rows, inv_scale);
        Err(Error("glm53f-flash-ops: pad_512_to_576_fp8 requires CUDA build"))
    }
}

pub fn transpose_pad_q_512_to_576_fp8(
    stream: &Stream,
    src_bf16: &DeviceBuf,
    dst_fp8: &mut DeviceBuf,
    num_rows: usize,
    num_heads: usize,
    inv_scale: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_transpose_pad_q_512_to_576_fp8(
                stream.as_raw(),
                src_bf16.ptr().cast(),
                dst_fp8.ptr_mut().cast(),
                num_rows as i32,
                num_heads as i32,
                inv_scale,
            )
        };
        check_ok(rc, "transpose_pad_q_512_to_576_fp8")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, src_bf16, dst_fp8, num_rows, num_heads, inv_scale);
        Err(Error("glm53f-flash-ops: transpose_pad_q_512_to_576_fp8 requires CUDA build"))
    }
}

pub fn scatter_nope_kv_fp8(
    stream: &Stream,
    src_bf16: &DeviceBuf,
    locations: &DeviceBuf,
    kv_cache_fp8: &mut DeviceBuf,
    num_rows: usize,
    inv_scale: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_scatter_nope_kv_fp8(
                stream.as_raw(),
                src_bf16.ptr().cast(),
                locations.ptr().cast(),
                kv_cache_fp8.ptr_mut().cast(),
                num_rows as i32,
                inv_scale,
            )
        };
        check_ok(rc, "scatter_nope_kv_fp8")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, src_bf16, locations, kv_cache_fp8, num_rows, inv_scale);
        Err(Error("glm53f-flash-ops: scatter_nope_kv_fp8 requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mtp_fused_eh_norm(
    stream: &Stream,
    positions: &DeviceBuf,
    embeds_bf16: &DeviceBuf,
    prev_h_bf16: &DeviceBuf,
    enorm_w_bf16: &DeviceBuf,
    hnorm_w_bf16: &DeviceBuf,
    out_2h_bf16: &mut DeviceBuf,
    num_tokens: usize,
    hidden_size: usize,
    eps: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_mtp_fused_eh_norm(
                stream.as_raw(),
                positions.ptr().cast(),
                embeds_bf16.ptr().cast(),
                prev_h_bf16.ptr().cast(),
                enorm_w_bf16.ptr().cast(),
                hnorm_w_bf16.ptr().cast(),
                out_2h_bf16.ptr_mut().cast(),
                num_tokens as i32,
                hidden_size as i32,
                eps,
            )
        };
        check_ok(rc, "mtp_fused_eh_norm")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, positions, embeds_bf16, prev_h_bf16, enorm_w_bf16, hnorm_w_bf16, out_2h_bf16,
            num_tokens, hidden_size, eps,
        );
        Err(Error("glm53f-flash-ops: mtp_fused_eh_norm requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kda_fused_forward(
    stream: &Stream,
    qkv_raw_bf16: &DeviceBuf,
    qkv_stride: i32,
    g_raw_bf16: &DeviceBuf,
    beta_raw_bf16: &DeviceBuf,
    beta_stride: i32,
    beta_offset: i32,
    o_gate_bf16: &DeviceBuf,
    conv_w_f32: &DeviceBuf,
    a_log_f32: &DeviceBuf,
    dt_bias_f32: &DeviceBuf,
    o_norm_w_f32: &DeviceBuf,
    conv_state_bf16: &mut DeviceBuf,
    ssm_state_f32: &mut DeviceBuf,
    init_slots: &DeviceBuf,
    out_slots: &DeviceBuf,
    cu_seqlens: &DeviceBuf,
    out_bf16: &mut DeviceBuf,
    batch: usize,
    gate_lower_bound: f32,
    rms_norm_eps: f32,
    save_every_step: bool,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kda_fused_forward(
                stream.as_raw(),
                qkv_raw_bf16.ptr().cast(),
                qkv_stride,
                g_raw_bf16.ptr().cast(),
                beta_raw_bf16.ptr().cast(),
                beta_stride,
                beta_offset,
                o_gate_bf16.ptr().cast(),
                conv_w_f32.ptr().cast(),
                a_log_f32.ptr().cast(),
                dt_bias_f32.ptr().cast(),
                o_norm_w_f32.ptr().cast(),
                conv_state_bf16.ptr_mut().cast(),
                ssm_state_f32.ptr_mut().cast(),
                init_slots.ptr().cast(),
                out_slots.ptr().cast(),
                cu_seqlens.ptr().cast(),
                out_bf16.ptr_mut().cast(),
                batch as i32,
                gate_lower_bound,
                rms_norm_eps,
                i32::from(save_every_step),
            )
        };
        check_ok(rc, "kda_fused_forward")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, qkv_raw_bf16, qkv_stride, g_raw_bf16, beta_raw_bf16, beta_stride, beta_offset,
            o_gate_bf16, conv_w_f32, a_log_f32, dt_bias_f32, o_norm_w_f32, conv_state_bf16,
            ssm_state_f32, init_slots, out_slots, cu_seqlens, out_bf16, batch, gate_lower_bound,
            rms_norm_eps, save_every_step,
        );
        Err(Error("glm53f-flash-ops: kda_fused_forward requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kda_split_fa_ga(
    stream: &Stream,
    qkvbfg_bf16: &DeviceBuf,
    stride: i32,
    fa_offset: i32,
    ga_offset: i32,
    f_a_bf16: &mut DeviceBuf,
    g_a_bf16: &mut DeviceBuf,
    rows: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kda_split_fa_ga(
                stream.as_raw(),
                qkvbfg_bf16.ptr().cast(),
                stride,
                fa_offset,
                ga_offset,
                f_a_bf16.ptr_mut().cast(),
                g_a_bf16.ptr_mut().cast(),
                rows as i32,
            )
        };
        check_ok(rc, "kda_split_fa_ga")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, qkvbfg_bf16, stride, fa_offset, ga_offset, f_a_bf16, g_a_bf16, rows);
        Err(Error("glm53f-flash-ops: kda_split_fa_ga requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kda_fb_gb_fused(
    stream: &Stream,
    qkvbfg_bf16: &DeviceBuf,
    stride: i32,
    fa_offset: i32,
    ga_offset: i32,
    w_fb_bf16: &DeviceBuf,
    w_gb_bf16: &DeviceBuf,
    g_raw_bf16: &mut DeviceBuf,
    o_gate_bf16: &mut DeviceBuf,
    rows: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kda_fb_gb_fused(
                stream.as_raw(),
                qkvbfg_bf16.ptr().cast(),
                stride,
                fa_offset,
                ga_offset,
                w_fb_bf16.ptr().cast(),
                w_gb_bf16.ptr().cast(),
                g_raw_bf16.ptr_mut().cast(),
                o_gate_bf16.ptr_mut().cast(),
                rows as i32,
            )
        };
        check_ok(rc, "kda_fb_gb_fused")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, qkvbfg_bf16, stride, fa_offset, ga_offset,
            w_fb_bf16, w_gb_bf16, g_raw_bf16, o_gate_bf16, rows,
        );
        Err(Error("glm53f-flash-ops: kda_fb_gb_fused requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kda_replay_all_layers(
    stream: &Stream,
    layer_ptrs: &DeviceBuf,
    rep_init_slots: &DeviceBuf,
    rep_bos: &DeviceBuf,
    rep_steps: &DeviceBuf,
    rep_dst_slots: &DeviceBuf,
    rep_snap_steps: &DeviceBuf,
    rep_snap_slots: &DeviceBuf,
    num_repairs: usize,
    qkv_stride: i32,
    beta_offset: i32,
    gate_lower_bound: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kda_replay_all_layers(
                stream.as_raw(),
                layer_ptrs.ptr().cast(),
                rep_init_slots.ptr().cast(),
                rep_bos.ptr().cast(),
                rep_steps.ptr().cast(),
                rep_dst_slots.ptr().cast(),
                rep_snap_steps.ptr().cast(),
                rep_snap_slots.ptr().cast(),
                num_repairs as i32,
                qkv_stride,
                beta_offset,
                gate_lower_bound,
            )
        };
        check_ok(rc, "kda_replay_all_layers")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, layer_ptrs, rep_init_slots, rep_bos, rep_steps,
            rep_dst_slots, rep_snap_steps, rep_snap_slots, num_repairs,
            qkv_stride, beta_offset, gate_lower_bound,
        );
        Err(Error("glm53f-flash-ops: kda_replay_all_layers requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kda_splitv_decode(
    stream: &Stream,
    qkv_raw_bf16: &DeviceBuf,
    qkv_stride: i32,
    g_raw_bf16: &DeviceBuf,
    beta_raw_bf16: &DeviceBuf,
    beta_stride: i32,
    beta_offset: i32,
    o_gate_bf16: &DeviceBuf,
    conv_w_f32: &DeviceBuf,
    a_log_f32: &DeviceBuf,
    dt_bias_f32: &DeviceBuf,
    o_norm_w_f32: &DeviceBuf,
    conv_state_bf16: &mut DeviceBuf,
    ssm_state_f32: &mut DeviceBuf,
    init_slots: &DeviceBuf,
    out_slots: &DeviceBuf,
    cu_seqlens: &DeviceBuf,
    o_raw_f32: &mut DeviceBuf,
    out_bf16: &mut DeviceBuf,
    batch: usize,
    total_tokens: usize,
    gate_lower_bound: f32,
    rms_norm_eps: f32,
    save_every_step: bool,
    max_seq_len_filter: i32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kda_splitv_decode(
                stream.as_raw(),
                qkv_raw_bf16.ptr().cast(),
                qkv_stride,
                g_raw_bf16.ptr().cast(),
                beta_raw_bf16.ptr().cast(),
                beta_stride,
                beta_offset,
                o_gate_bf16.ptr().cast(),
                conv_w_f32.ptr().cast(),
                a_log_f32.ptr().cast(),
                dt_bias_f32.ptr().cast(),
                o_norm_w_f32.ptr().cast(),
                conv_state_bf16.ptr_mut().cast(),
                ssm_state_f32.ptr_mut().cast(),
                init_slots.ptr().cast(),
                out_slots.ptr().cast(),
                cu_seqlens.ptr().cast(),
                o_raw_f32.ptr_mut().cast(),
                out_bf16.ptr_mut().cast(),
                batch as i32,
                total_tokens as i32,
                gate_lower_bound,
                rms_norm_eps,
                i32::from(save_every_step),
                max_seq_len_filter,
            )
        };
        check_ok(rc, "kda_splitv_decode")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, qkv_raw_bf16, qkv_stride, g_raw_bf16, beta_raw_bf16, beta_stride, beta_offset,
            o_gate_bf16, conv_w_f32, a_log_f32, dt_bias_f32, o_norm_w_f32, conv_state_bf16,
            ssm_state_f32, init_slots, out_slots, cu_seqlens, o_raw_f32, out_bf16, batch,
            total_tokens, gate_lower_bound, rms_norm_eps, save_every_step, max_seq_len_filter,
        );
        Err(Error("glm53f-flash-ops: kda_splitv_decode requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kda_chunked_wy_prefill(
    stream: &Stream,
    qkv_raw_bf16: &DeviceBuf,
    qkv_stride: i32,
    g_raw_bf16: &DeviceBuf,
    beta_raw_bf16: &DeviceBuf,
    beta_stride: i32,
    beta_offset: i32,
    o_gate_bf16: &DeviceBuf,
    conv_w_f32: &DeviceBuf,
    a_log_f32: &DeviceBuf,
    dt_bias_f32: &DeviceBuf,
    o_norm_w_f32: &DeviceBuf,
    conv_state_bf16: &mut DeviceBuf,
    ssm_state_f32: &mut DeviceBuf,
    init_slots: &DeviceBuf,
    out_slots: &DeviceBuf,
    cu_seqlens: &DeviceBuf,
    seq_chunk_start: &DeviceBuf,
    seq_chunk_count: &DeviceBuf,
    chunk_seq: &DeviceBuf,
    chunk_start: &DeviceBuf,
    chunk_len: &DeviceBuf,
    q_buf: &mut DeviceBuf,
    k_buf: &mut DeviceBuf,
    v_buf: &mut DeviceBuf,
    g_cum_buf: &mut DeviceBuf,
    beta_buf: &mut DeviceBuf,
    w_buf: &mut DeviceBuf,
    u_buf: &mut DeviceBuf,
    v_new_buf: &mut DeviceBuf,
    o_inter_buf: &mut DeviceBuf,
    out_bf16: &mut DeviceBuf,
    batch: usize,
    total_chunks: usize,
    total_tokens: usize,
    gate_lower_bound: f32,
    rms_norm_eps: f32,
    save_every_step: bool,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kda_chunked_wy_prefill(
                stream.as_raw(),
                qkv_raw_bf16.ptr().cast(),
                qkv_stride,
                g_raw_bf16.ptr().cast(),
                beta_raw_bf16.ptr().cast(),
                beta_stride,
                beta_offset,
                o_gate_bf16.ptr().cast(),
                conv_w_f32.ptr().cast(),
                a_log_f32.ptr().cast(),
                dt_bias_f32.ptr().cast(),
                o_norm_w_f32.ptr().cast(),
                conv_state_bf16.ptr_mut().cast(),
                ssm_state_f32.ptr_mut().cast(),
                init_slots.ptr().cast(),
                out_slots.ptr().cast(),
                cu_seqlens.ptr().cast(),
                seq_chunk_start.ptr().cast(),
                seq_chunk_count.ptr().cast(),
                chunk_seq.ptr().cast(),
                chunk_start.ptr().cast(),
                chunk_len.ptr().cast(),
                q_buf.ptr_mut().cast(),
                k_buf.ptr_mut().cast(),
                v_buf.ptr_mut().cast(),
                g_cum_buf.ptr_mut().cast(),
                beta_buf.ptr_mut().cast(),
                w_buf.ptr_mut().cast(),
                u_buf.ptr_mut().cast(),
                v_new_buf.ptr_mut().cast(),
                o_inter_buf.ptr_mut().cast(),
                out_bf16.ptr_mut().cast(),
                batch as i32,
                total_chunks as i32,
                total_tokens as i32,
                gate_lower_bound,
                rms_norm_eps,
                i32::from(save_every_step),
            )
        };
        check_ok(rc, "kda_chunked_wy_prefill")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, qkv_raw_bf16, qkv_stride, g_raw_bf16, beta_raw_bf16, beta_stride, beta_offset,
            o_gate_bf16, conv_w_f32, a_log_f32, dt_bias_f32, o_norm_w_f32, conv_state_bf16,
            ssm_state_f32, init_slots, out_slots, cu_seqlens, seq_chunk_start, seq_chunk_count,
            chunk_seq, chunk_start, chunk_len, q_buf, k_buf, v_buf, g_cum_buf, beta_buf, w_buf,
            u_buf, v_new_buf, o_inter_buf, out_bf16, batch, total_chunks, total_tokens,
            gate_lower_bound, rms_norm_eps, save_every_step,
        );
        Err(Error("glm53f-flash-ops: kda_chunked_wy_prefill requires CUDA build"))
    }
}

pub fn kpool_knorm(
    stream: &Stream,
    in_k_bf16: &DeviceBuf,
    weight_bf16: &DeviceBuf,
    bias_bf16: &DeviceBuf,
    out_k_bf16: &mut DeviceBuf,
    num_tokens: usize,
    eps: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_knorm(
                stream.as_raw(),
                in_k_bf16.ptr().cast(),
                weight_bf16.ptr().cast(),
                bias_bf16.ptr().cast(),
                out_k_bf16.ptr_mut().cast(),
                num_tokens as i32,
                eps,
            )
        };
        check_ok(rc, "kpool_knorm")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, in_k_bf16, weight_bf16, bias_bf16, out_k_bf16, num_tokens, eps);
        Err(Error("glm53f-flash-ops: kpool_knorm requires CUDA build"))
    }
}

pub fn kpool_q_fwht_fp8(
    stream: &Stream,
    q_in_bf16: &DeviceBuf,
    w_fp32: &DeviceBuf,
    q_fp8: &mut DeviceBuf,
    w_scaled: &mut DeviceBuf,
    num_tokens: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_q_fwht_fp8(
                stream.as_raw(),
                q_in_bf16.ptr().cast(),
                w_fp32.ptr().cast(),
                q_fp8.ptr_mut().cast(),
                w_scaled.ptr_mut().cast(),
                num_tokens as i32,
            )
        };
        check_ok(rc, "kpool_q_fwht_fp8")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, q_in_bf16, w_fp32, q_fp8, w_scaled, num_tokens);
        Err(Error("glm53f-flash-ops: kpool_q_fwht_fp8 requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kpool_compress_write(
    stream: &Stream,
    group_k_bf16: &DeviceBuf,
    group_gate_bf16: &DeviceBuf,
    ape_f32: &DeviceBuf,
    dst_slots: &DeviceBuf,
    k_cache_fp8: &mut DeviceBuf,
    k_cache_scale: &mut DeviceBuf,
    num_groups: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_compress_write(
                stream.as_raw(),
                group_k_bf16.ptr().cast(),
                group_gate_bf16.ptr().cast(),
                ape_f32.ptr().cast(),
                dst_slots.ptr().cast(),
                k_cache_fp8.ptr_mut().cast(),
                k_cache_scale.ptr_mut().cast(),
                num_groups as i32,
            )
        };
        check_ok(rc, "kpool_compress_write")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, group_k_bf16, group_gate_bf16, ape_f32, dst_slots, k_cache_fp8,
            k_cache_scale, num_groups,
        );
        Err(Error("glm53f-flash-ops: kpool_compress_write requires CUDA build"))
    }
}

pub fn kpool_select_top512(
    stream: &Stream,
    scores: &DeviceBuf,
    group_counts: &DeviceBuf,
    score_stride: usize,
    top_groups: &mut DeviceBuf,
    num_queries: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_select_top512(
                stream.as_raw(),
                scores.ptr().cast(),
                group_counts.ptr().cast(),
                score_stride as i32,
                top_groups.ptr_mut().cast(),
                num_queries as i32,
            )
        };
        check_ok(rc, "kpool_select_top512")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, scores, group_counts, score_stride, top_groups, num_queries);
        Err(Error("glm53f-flash-ops: kpool_select_top512 requires CUDA build"))
    }
}

pub fn kpool_select_top512_offset(
    stream: &Stream,
    scores: &DeviceBuf,
    group_counts: &DeviceBuf,
    row_starts: &DeviceBuf,
    score_stride: usize,
    top_groups: &mut DeviceBuf,
    num_queries: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_select_top512_offset(
                stream.as_raw(),
                scores.ptr().cast(),
                group_counts.ptr().cast(),
                row_starts.ptr().cast(),
                score_stride as i32,
                top_groups.ptr_mut().cast(),
                num_queries as i32,
            )
        };
        check_ok(rc, "kpool_select_top512_offset")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, scores, group_counts, row_starts, score_stride, top_groups, num_queries);
        Err(Error("glm53f-flash-ops: kpool_select_top512_offset requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kpool_compress_indexed_paged(
    stream: &Stream,
    step_k_bf16: &DeviceBuf,
    step_gate_bf16: &DeviceBuf,
    tail_k_bf16: &DeviceBuf,
    tail_gate_bf16: &DeviceBuf,
    ape_f32: &DeviceBuf,
    group_srcs: &DeviceBuf,
    dst_slots: &DeviceBuf,
    paged_cache: &mut DeviceBuf,
    mirror_slots: Option<&DeviceBuf>,
    block_kpool: Option<&mut DeviceBuf>,
    num_groups: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let m_ptr = mirror_slots.map_or(std::ptr::null(), |b| b.ptr().cast());
        let bk_ptr = block_kpool.map_or(std::ptr::null_mut(), |b| b.ptr_mut().cast());
        let rc = unsafe {
            glm53f_kpool_compress_indexed_paged(
                stream.as_raw(),
                step_k_bf16.ptr().cast(),
                step_gate_bf16.ptr().cast(),
                tail_k_bf16.ptr().cast(),
                tail_gate_bf16.ptr().cast(),
                ape_f32.ptr().cast(),
                group_srcs.ptr().cast(),
                dst_slots.ptr().cast(),
                paged_cache.ptr_mut().cast(),
                m_ptr,
                bk_ptr,
                num_groups as i32,
            )
        };
        check_ok(rc, "kpool_compress_indexed_paged")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, step_k_bf16, step_gate_bf16, tail_k_bf16, tail_gate_bf16, ape_f32,
            group_srcs, dst_slots, paged_cache, mirror_slots, block_kpool, num_groups,
        );
        Err(Error("glm53f-flash-ops: kpool_compress_indexed_paged requires CUDA build"))
    }
}

pub fn kpool_restore_from_blocks(
    stream: &Stream,
    block_kpool: &DeviceBuf,
    src_blocks: &DeviceBuf,
    dst_seq_pages: &DeviceBuf,
    paged_cache: &mut DeviceBuf,
    num_blocks: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_restore_from_blocks(
                stream.as_raw(),
                block_kpool.ptr().cast(),
                src_blocks.ptr().cast(),
                dst_seq_pages.ptr().cast(),
                paged_cache.ptr_mut().cast(),
                num_blocks as i32,
            )
        };
        check_ok(rc, "kpool_restore_from_blocks")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, block_kpool, src_blocks, dst_seq_pages, paged_cache, num_blocks);
        Err(Error("glm53f-flash-ops: kpool_restore_from_blocks requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kpool_save_tail(
    stream: &Stream,
    step_k_bf16: &DeviceBuf,
    step_gate_bf16: &DeviceBuf,
    src_rows: &DeviceBuf,
    dst_tail_slots: &DeviceBuf,
    tail_k_bf16: &mut DeviceBuf,
    tail_gate_bf16: &mut DeviceBuf,
    num_copies: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_save_tail(
                stream.as_raw(),
                step_k_bf16.ptr().cast(),
                step_gate_bf16.ptr().cast(),
                src_rows.ptr().cast(),
                dst_tail_slots.ptr().cast(),
                tail_k_bf16.ptr_mut().cast(),
                tail_gate_bf16.ptr_mut().cast(),
                num_copies as i32,
            )
        };
        check_ok(rc, "kpool_save_tail")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, step_k_bf16, step_gate_bf16, src_rows, dst_tail_slots, tail_k_bf16,
            tail_gate_bf16, num_copies,
        );
        Err(Error("glm53f-flash-ops: kpool_save_tail requires CUDA build"))
    }
}

pub fn kpool_gather_row_pages(
    stream: &Stream,
    seq_pages: &DeviceBuf,
    row_to_seq: &DeviceBuf,
    out_row_pages: &mut DeviceBuf,
    num_rows: usize,
    stride: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_gather_row_pages(
                stream.as_raw(),
                seq_pages.ptr().cast(),
                row_to_seq.ptr().cast(),
                out_row_pages.ptr_mut().cast(),
                num_rows as i32,
                stride as i32,
            )
        };
        check_ok(rc, "kpool_gather_row_pages")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, seq_pages, row_to_seq, out_row_pages, num_rows, stride);
        Err(Error("glm53f-flash-ops: kpool_gather_row_pages requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kpool_compress_write_paged(
    stream: &Stream,
    group_k_bf16: &DeviceBuf,
    group_gate_bf16: &DeviceBuf,
    ape_f32: &DeviceBuf,
    dst_slots: &DeviceBuf,
    paged_cache: &mut DeviceBuf,
    num_groups: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_compress_write_paged(
                stream.as_raw(),
                group_k_bf16.ptr().cast(),
                group_gate_bf16.ptr().cast(),
                ape_f32.ptr().cast(),
                dst_slots.ptr().cast(),
                paged_cache.ptr_mut().cast(),
                num_groups as i32,
            )
        };
        check_ok(rc, "kpool_compress_write_paged")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, group_k_bf16, group_gate_bf16, ape_f32, dst_slots, paged_cache, num_groups);
        Err(Error("glm53f-flash-ops: kpool_compress_write_paged requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kpool_expand_topk_seq(
    stream: &Stream,
    top_groups: &DeviceBuf,
    query_seqlens: &DeviceBuf,
    row_to_seq: &DeviceBuf,
    page_table: &DeviceBuf,
    max_pages: usize,
    page_size: usize,
    out_indices: &mut DeviceBuf,
    num_queries: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_expand_topk_seq(
                stream.as_raw(),
                top_groups.ptr().cast(),
                query_seqlens.ptr().cast(),
                row_to_seq.ptr().cast(),
                page_table.ptr().cast(),
                max_pages as i32,
                page_size as i32,
                out_indices.ptr_mut().cast(),
                num_queries as i32,
            )
        };
        check_ok(rc, "kpool_expand_topk_seq")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, top_groups, query_seqlens, row_to_seq, page_table, max_pages, page_size,
            out_indices, num_queries,
        );
        Err(Error("glm53f-flash-ops: kpool_expand_topk_seq requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kpool_expand_topk(
    stream: &Stream,
    top_groups: &DeviceBuf,
    query_seqlens: &DeviceBuf,
    page_table: &DeviceBuf,
    max_pages: usize,
    page_size: usize,
    out_indices: &mut DeviceBuf,
    num_queries: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_expand_topk(
                stream.as_raw(),
                top_groups.ptr().cast(),
                query_seqlens.ptr().cast(),
                page_table.ptr().cast(),
                max_pages as i32,
                page_size as i32,
                out_indices.ptr_mut().cast(),
                num_queries as i32,
            )
        };
        check_ok(rc, "kpool_expand_topk")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, top_groups, query_seqlens, page_table, max_pages, page_size, out_indices,
            num_queries,
        );
        Err(Error("glm53f-flash-ops: kpool_expand_topk requires CUDA build"))
    }
}

/// SM100 BT=64 Fused Prep+WY + BT=64 Recurrence + BT=64 OIntra+Norm KDA prefill.
#[allow(clippy::too_many_arguments)]
pub fn kda_chunked_wy_prefill_bt64(
    stream: &Stream,
    qkv_raw_bf16: &DeviceBuf,
    qkv_stride: i32,
    g_raw_bf16: &DeviceBuf,
    beta_raw_bf16: &DeviceBuf,
    beta_stride: i32,
    beta_offset: i32,
    o_gate_bf16: &DeviceBuf,
    conv_w_f32: &DeviceBuf,
    a_log_f32: &DeviceBuf,
    dt_bias_f32: &DeviceBuf,
    o_norm_w_f32: &DeviceBuf,
    conv_state_bf16: &mut DeviceBuf,
    ssm_state_f32: &mut DeviceBuf,
    init_slots: &DeviceBuf,
    out_slots: &DeviceBuf,
    cu_seqlens: &DeviceBuf,
    seq_chunk_start: &DeviceBuf,
    seq_chunk_count: &DeviceBuf,
    chunk_seq: &DeviceBuf,
    chunk_start: &DeviceBuf,
    chunk_len: &DeviceBuf,
    q_buf: &mut DeviceBuf,
    k_buf: &mut DeviceBuf,
    v_buf: &mut DeviceBuf,
    g_cum_buf: &mut DeviceBuf,
    beta_buf: &mut DeviceBuf,
    w_buf: &mut DeviceBuf,
    u_buf: &mut DeviceBuf,
    v_new_buf: &mut DeviceBuf,
    o_inter_buf: &mut DeviceBuf,
    out_bf16: &mut DeviceBuf,
    batch: usize,
    total_chunks: usize,
    total_tokens: usize,
    gate_lower_bound: f32,
    rms_norm_eps: f32,
    save_every_step: bool,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kda_chunked_wy_prefill_bt64(
                stream.as_raw(),
                qkv_raw_bf16.ptr().cast(),
                qkv_stride,
                g_raw_bf16.ptr().cast(),
                beta_raw_bf16.ptr().cast(),
                beta_stride,
                beta_offset,
                o_gate_bf16.ptr().cast(),
                conv_w_f32.ptr().cast(),
                a_log_f32.ptr().cast(),
                dt_bias_f32.ptr().cast(),
                o_norm_w_f32.ptr().cast(),
                conv_state_bf16.ptr_mut().cast(),
                ssm_state_f32.ptr_mut().cast(),
                init_slots.ptr().cast(),
                out_slots.ptr().cast(),
                cu_seqlens.ptr().cast(),
                seq_chunk_start.ptr().cast(),
                seq_chunk_count.ptr().cast(),
                chunk_seq.ptr().cast(),
                chunk_start.ptr().cast(),
                chunk_len.ptr().cast(),
                q_buf.ptr_mut().cast(),
                k_buf.ptr_mut().cast(),
                v_buf.ptr_mut().cast(),
                g_cum_buf.ptr_mut().cast(),
                beta_buf.ptr_mut().cast(),
                w_buf.ptr_mut().cast(),
                u_buf.ptr_mut().cast(),
                v_new_buf.ptr_mut().cast(),
                o_inter_buf.ptr_mut().cast(),
                out_bf16.ptr_mut().cast(),
                batch as i32,
                total_chunks as i32,
                total_tokens as i32,
                gate_lower_bound,
                rms_norm_eps,
                i32::from(save_every_step),
            )
        };
        check_ok(rc, "kda_chunked_wy_prefill_bt64")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, qkv_raw_bf16, qkv_stride, g_raw_bf16, beta_raw_bf16, beta_stride, beta_offset,
            o_gate_bf16, conv_w_f32, a_log_f32, dt_bias_f32, o_norm_w_f32, conv_state_bf16,
            ssm_state_f32, init_slots, out_slots, cu_seqlens, seq_chunk_start, seq_chunk_count,
            chunk_seq, chunk_start, chunk_len, q_buf, k_buf, v_buf, g_cum_buf, beta_buf, w_buf,
            u_buf, v_new_buf, o_inter_buf, out_bf16, batch, total_chunks, total_tokens,
            gate_lower_bound, rms_norm_eps, save_every_step,
        );
        Err(Error("glm53f-flash-ops: kda_chunked_wy_prefill_bt64 requires CUDA build"))
    }
}

/// 3-in-1 fused DSA Indexer projection (`wk` [128,4096] + `w_proj` [32,4096] FP32 + `w_gate` [128,4096]).
#[allow(clippy::too_many_arguments)]
pub fn kpool_proj_fused(
    stream: &Stream,
    input_bf16: &DeviceBuf,
    wk_bf16: &DeviceBuf,
    wproj_bf16: &DeviceBuf,
    wgate_bf16: &DeviceBuf,
    k_raw_bf16: &mut DeviceBuf,
    w_fp32: &mut DeviceBuf,
    gate_bf16: &mut DeviceBuf,
    m: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_kpool_proj_fused(
                stream.as_raw(),
                input_bf16.ptr().cast(),
                wk_bf16.ptr().cast(),
                wproj_bf16.ptr().cast(),
                wgate_bf16.ptr().cast(),
                k_raw_bf16.ptr_mut().cast(),
                w_fp32.ptr_mut().cast(),
                gate_bf16.ptr_mut().cast(),
                m as i32,
            )
        };
        check_ok(rc, "kpool_proj_fused")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, input_bf16, wk_bf16, wproj_bf16, wgate_bf16, k_raw_bf16, w_fp32, gate_bf16, m);
        Err(Error("glm53f-flash-ops: kpool_proj_fused requires CUDA build"))
    }
}
