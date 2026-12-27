//! Host FFI and CPU reference for Hy4f Engram device kernels (layers 1, 11, 21, 31).

use std::ffi::c_void;

#[cfg(not(hy4f_no_cuda))]
use crate::error::check_rt;
use crate::error::Result;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::host::Stream;

pub const ENGRAM_HIDDEN: usize = 3072;
pub const ENGRAM_MULT: usize = 4;
pub const ENGRAM_HEADS: usize = 16;
pub const ENGRAM_HEAD_DIM: usize = 96;
pub const ENGRAM_EMBED_DIM: usize = ENGRAM_HEADS * ENGRAM_HEAD_DIM;
/// `finfo(bf16).eps = 2^-7` (SGLang / HF reference default).
pub const ENGRAM_EPS_BF16: f32 = 0.0078125;
/// `finfo(fp32).eps = 2^-23` (vLLM variant, toggled for Phase 2 Oracle).
pub const ENGRAM_EPS_FP32: f32 = f32::EPSILON;

#[cfg(not(hy4f_no_cuda))]
extern "C" {
    fn hy4f_engram_lookup_norm(
        raw_embeds: *const c_void,
        head_norm_w: *const c_void,
        skip_mask: *const u8,
        out_concat: *mut c_void,
        num_tokens: i32,
        eps_lookup: f32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_engram_add_bias_5x3072(
        kv_buf: *mut c_void,
        bias: *const c_void,
        num_tokens: i32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_engram_gate_update(
        h_streams: *mut c_void,
        kv_buf: *const c_void,
        norm_key_w: *const c_void,
        norm_query_w: *const c_void,
        pre_gamma: *const c_void,
        per_hc_scales: *const c_void,
        skip_mask: *const u8,
        num_tokens: i32,
        eps_qk: f32,
        eps_val: f32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_engram_p2p_hash_gather_norm(
        tok_lb: *const i32,
        lookup_table: *const i32,
        peer_ptrs_host: *const *const c_void,
        mult_host: *const i64,
        primes_host: *const i64,
        head_norm_w: *const c_void,
        out_concat: *mut c_void,
        skip_mask: *mut u8,
        num_tokens: i32,
        eps_lookup: f32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_cuda_enable_peer_access_all(self_rank: i32, world_size: i32) -> i32;
    fn hy4f_cuda_ipc_get_handle(dev_ptr: *mut c_void, out_handle: *mut u8) -> i32;
    fn hy4f_cuda_ipc_open_handle(handle: *const u8, out_dev_ptr: *mut *mut c_void) -> i32;
    fn hy4f_cuda_ipc_close_handle(dev_ptr: *mut c_void) -> i32;
}

/// Launch `hy4f_engram_lookup_norm`.
///
/// # Safety
/// Device pointers must be valid for `num_tokens` rows.
pub unsafe fn launch_engram_lookup_norm(
    raw_embeds: *const c_void,
    head_norm_w: *const c_void,
    skip_mask: *const u8,
    out_concat: *mut c_void,
    num_tokens: i32,
    eps_lookup: f32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_engram_lookup_norm(raw_embeds, head_norm_w, skip_mask, out_concat, num_tokens, eps_lookup, stream.as_raw()),
            "hy4f_engram_lookup_norm",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (raw_embeds, head_norm_w, skip_mask, out_concat, num_tokens, eps_lookup, stream);
        Ok(())
    }
}

/// Launch `hy4f_engram_add_bias_5x3072`.
///
/// # Safety
/// Device pointers must be valid for `[num_tokens, 5 * 3072]` BF16 (`bias`: `[5 * 3072]`).
pub unsafe fn launch_engram_add_bias_5x3072(
    kv_buf: *mut c_void,
    bias: *const c_void,
    num_tokens: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_engram_add_bias_5x3072(kv_buf, bias, num_tokens, stream.as_raw()),
            "hy4f_engram_add_bias_5x3072",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (kv_buf, bias, num_tokens, stream);
        Ok(())
    }
}

/// Launch `hy4f_engram_gate_update`.
///
/// # Safety
/// All non-null device pointers must be valid for `num_tokens` tokens.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_engram_gate_update(
    h_streams: *mut c_void,
    kv_buf: *const c_void,
    norm_key_w: *const c_void,
    norm_query_w: *const c_void,
    pre_gamma: *const c_void,
    per_hc_scales: *const c_void,
    skip_mask: *const u8,
    num_tokens: i32,
    eps_qk: f32,
    eps_val: f32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_engram_gate_update(
                h_streams,
                kv_buf,
                norm_key_w,
                norm_query_w,
                pre_gamma,
                per_hc_scales,
                skip_mask,
                num_tokens,
                eps_qk,
                eps_val,
                stream.as_raw(),
            ),
            "hy4f_engram_gate_update",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (
            h_streams,
            kv_buf,
            norm_key_w,
            norm_query_w,
            pre_gamma,
            per_hc_scales,
            skip_mask,
            num_tokens,
            eps_qk,
            eps_val,
            stream,
        );
        Ok(())
    }
}

/// Launch `hy4f_engram_p2p_hash_gather_norm`: fused on-GPU Engram XOR hash, NVLink P2P gather
/// across all 8 GPUs (`peer_ptrs[h >> 1]`), and per-head FP32 RMSNorm.
///
/// # Safety
/// All device pointers (`tok_lb`, `lookup_table`, `peer_ptrs`, `head_norm_w`, `out_concat`,
/// `skip_mask`) must be valid device/peer-accessible pointers for `num_tokens` tokens.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_engram_p2p_hash_gather_norm(
    tok_lb: *const i32,
    lookup_table: *const i32,
    peer_ptrs: &[*const c_void; 8],
    mult: &[i64; 3],
    primes: &[i64; ENGRAM_HEADS],
    head_norm_w: *const c_void,
    out_concat: *mut c_void,
    skip_mask: *mut u8,
    num_tokens: i32,
    eps_lookup: f32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_engram_p2p_hash_gather_norm(
                tok_lb,
                lookup_table,
                peer_ptrs.as_ptr(),
                mult.as_ptr(),
                primes.as_ptr(),
                head_norm_w,
                out_concat,
                skip_mask,
                num_tokens,
                eps_lookup,
                stream.as_raw(),
            ),
            "hy4f_engram_p2p_hash_gather_norm",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (
            tok_lb,
            lookup_table,
            peer_ptrs,
            mult,
            primes,
            head_norm_w,
            out_concat,
            skip_mask,
            num_tokens,
            eps_lookup,
            stream,
        );
        Ok(())
    }
}

/// Enable CUDA P2P peer access from `self_rank` to all other GPUs `0..world_size`.
pub fn enable_peer_access_all(self_rank: i32, world_size: i32) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            unsafe { hy4f_cuda_enable_peer_access_all(self_rank, world_size) },
            "hy4f_cuda_enable_peer_access_all",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (self_rank, world_size);
        Ok(())
    }
}

/// Export a 64-byte `cudaIpcMemHandle_t` for a device allocation base pointer.
///
/// # Safety
/// `dev_ptr` must be a base pointer returned by `cudaMalloc`.
pub unsafe fn ipc_get_handle(dev_ptr: *mut c_void) -> Result<[u8; 64]> {
    let mut handle = [0u8; 64];
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(hy4f_cuda_ipc_get_handle(dev_ptr, handle.as_mut_ptr()), "hy4f_cuda_ipc_get_handle")?;
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = dev_ptr;
    }
    Ok(handle)
}

/// Open a peer GPU's 64-byte `cudaIpcMemHandle_t` into a P2P-accessible device pointer.
///
/// # Safety
/// `handle` must be a valid `cudaIpcMemHandle_t` exported by a live peer process on another GPU.
pub unsafe fn ipc_open_handle(handle: &[u8; 64]) -> Result<*mut c_void> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(hy4f_cuda_ipc_open_handle(handle.as_ptr(), &mut ptr), "hy4f_cuda_ipc_open_handle")?;
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = handle;
    }
    Ok(ptr)
}

/// Close a peer device pointer opened by [`ipc_open_handle`].
///
/// # Safety
/// `dev_ptr` must have been returned by [`ipc_open_handle`] and not yet closed.
pub unsafe fn ipc_close_handle(dev_ptr: *mut c_void) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(hy4f_cuda_ipc_close_handle(dev_ptr), "hy4f_cuda_ipc_close_handle")
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = dev_ptr;
        Ok(())
    }
}

/// CPU reference for `hy4f_engram_gate_update` on a single non-skipped token.
#[allow(clippy::too_many_arguments)]
pub fn engram_gate_update_host(
    h_streams: &mut [u16],
    kv_5x3072: &[u16],
    norm_key_w: &[u16],
    norm_query_w: &[u16],
    pre_gamma: &[u16],
    per_hc_scales: &[u16],
    eps_qk: f32,
    eps_val: f32,
) {
    assert_eq!(h_streams.len(), ENGRAM_MULT * ENGRAM_HIDDEN);
    assert_eq!(kv_5x3072.len(), 5 * ENGRAM_HIDDEN);
    let v_row = &kv_5x3072[4 * ENGRAM_HIDDEN..5 * ENGRAM_HIDDEN];
    let v_sq: f32 = v_row.iter().map(|&b| bf16_to_f32(b).powi(2)).sum();
    let v_inv_rms = (v_sq / (ENGRAM_HIDDEN as f32) + eps_val).sqrt().recip();
    let inv_sqrt_h = (ENGRAM_HIDDEN as f32).sqrt().recip();

    for c in 0..ENGRAM_MULT {
        let h_c = &mut h_streams[c * ENGRAM_HIDDEN..(c + 1) * ENGRAM_HIDDEN];
        let k_c = &kv_5x3072[c * ENGRAM_HIDDEN..(c + 1) * ENGRAM_HIDDEN];
        let nk_c = &norm_key_w[c * ENGRAM_HIDDEN..(c + 1) * ENGRAM_HIDDEN];
        let nq_c = &norm_query_w[c * ENGRAM_HIDDEN..(c + 1) * ENGRAM_HIDDEN];
        let sc_c = &per_hc_scales[c * ENGRAM_HIDDEN..(c + 1) * ENGRAM_HIDDEN];

        let q_sq: f32 = h_c.iter().map(|&b| bf16_to_f32(b).powi(2)).sum();
        let k_sq: f32 = k_c.iter().map(|&b| bf16_to_f32(b).powi(2)).sum();
        let q_inv = (q_sq / (ENGRAM_HIDDEN as f32) + eps_qk).sqrt().recip();
        let k_inv = (k_sq / (ENGRAM_HIDDEN as f32) + eps_qk).sqrt().recip();

        let mut dot_acc = 0.0f32;
        for d in 0..ENGRAM_HIDDEN {
            let qn = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(h_c[d]) * q_inv * bf16_to_f32(nq_c[d])));
            let kn = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(k_c[d]) * k_inv * bf16_to_f32(nk_c[d])));
            dot_acc += bf16_to_f32(f32_to_bf16_rne(qn * kn));
        }
        let dot = dot_acc * inv_sqrt_h;
        let s_dot = dot.abs().max(1e-6).sqrt().copysign(dot);
        let gate = 1.0f32 / (1.0f32 + (-s_dot).exp());

        for d in 0..ENGRAM_HIDDEN {
            let sig = bf16_to_f32(v_row[d]) * v_inv_rms * bf16_to_f32(pre_gamma[d]);
            let delta = bf16_to_f32(f32_to_bf16_rne((gate + bf16_to_f32(sc_c[d])) * sig));
            h_c[d] = f32_to_bf16_rne(bf16_to_f32(h_c[d]) + delta);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engram_signed_sqrt_gate_updates_all_four_streams() {
        let one = f32_to_bf16_rne(1.0);
        let zero = f32_to_bf16_rne(0.0);
        let mut h = vec![one; ENGRAM_MULT * ENGRAM_HIDDEN];
        let kv = vec![one; 5 * ENGRAM_HIDDEN];
        let w = vec![one; ENGRAM_MULT * ENGRAM_HIDDEN];
        let gamma = vec![one; ENGRAM_HIDDEN];
        let scales = vec![zero; ENGRAM_MULT * ENGRAM_HIDDEN];
        engram_gate_update_host(&mut h, &kv, &w, &w, &gamma, &scales, ENGRAM_EPS_BF16, 1e-5);
        // dot ~ sqrt(3072) ~ 55.4 -> s_dot ~ 7.44 -> gate ~ 0.9994 -> h' ~ 2.0
        for &b in &h {
            assert!((bf16_to_f32(b) - 2.0).abs() < 0.05, "got {}", bf16_to_f32(b));
        }
    }
}
