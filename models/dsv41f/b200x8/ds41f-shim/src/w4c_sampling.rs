//! w4c_sampling - safe Rust wrappers for the "sampling" operator group.
//!
//! One file per porting task: the FFI declarations and the wrappers live here,
//! so groups never edit the same source.
//!
//! Upstream module (DeepInfer
//! `deepinfer/model_executor/layers/tilelang_ops/cuda/sampler.py`), one Rust
//! entry per `@tilelang.jit` factory:
//!
//! | upstream factory | entry |
//! | --- | --- |
//! | `prepare_verification_metadata_tl(num_steps)` | [`prepare_verification_metadata`] |
//! | `expand_sampling_params_tl()` | [`expand_sampling_params`] |
//! | `map_lookup_tl(force_topk, mode, value_dtype)` | [`map_lookup_by_key`] / [`map_lookup_by_index_f32`] / [`map_lookup_by_index_i32`] |
//! | `remap_draft_topk_tl(force_topk, vocab_size)` | [`remap_draft_topk`] |
//! | `get_accept_result_tl(has_golden)` | [`get_accept_result`] |
//! | `finalize_verification_tl(has_sum_smaller_probs, has_confidence, num_steps, num_stop_tokens)` | [`finalize_verification`] |
//!
//! ABI contract: `csrc/d41f_abi_w4c_sampling.h` (read it first). Conventions:
//!
//!   - factory arguments are runtime scalars, validated here and again in the
//!     shim before the first write; `prepare_verification_metadata_tl`'s
//!     `num_steps` is dropped upstream (`del num_steps`) and is not in the ABI;
//!   - a mask is `u8` (dtype 6) with values exactly 0 or 1;
//!   - `seq_seeds` travels as an 8-byte `u8` view of the `u64` words (the ABI has
//!     no 64-bit dtype code), the convention dflash settled;
//!   - an absent optional tensor is a null pointer here, where upstream passes a
//!     fabricated placeholder.
//!
//! Exactness (the header carries the full statement): this group normalises
//! nothing, so every output is bit exact except `batch_confidence_error`, the one
//! float reduction whose total depends on the device atomic-add order. The tests
//! below assert **bits** for everything exact and pick confidence addends whose
//! sum is exact in f32.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

/// `tilelang_ops/common.py::DRAFT_POS_HASH_MUL`, verbatim.
pub const DRAFT_POS_HASH_MUL: i32 = 10000019;

/// `finalize_verification` factory bit: `has_sum_smaller_probs`.
pub const FINALIZE_HAS_SUM_SMALLER_PROBS: u32 = 1;
/// `finalize_verification` factory bit: `has_confidence`.
pub const FINALIZE_HAS_CONFIDENCE: u32 = 2;

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        #[link_name = "d41f_sampler_prepare_verification_metadata"]
        pub fn d41f_sampler_prepare_verification_metadata_impl(
            ftp: *const Tensor,
            seqlen_q: *const Tensor,
            row_to_req: *mut Tensor,
            local_step: *mut Tensor,
            is_verify: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_expand_sampling_params"]
        pub fn d41f_sampler_expand_sampling_params_impl(
            temperatures: *const Tensor,
            top_ps: *const Tensor,
            top_ks: *const Tensor,
            sample_positions: *const Tensor,
            seq_seeds: *const Tensor,
            row_to_req: *const Tensor,
            local_step: *const Tensor,
            temperatures_q: *mut Tensor,
            top_ps_q: *mut Tensor,
            top_ks_q: *mut Tensor,
            sample_positions_q: *mut Tensor,
            seq_seeds_q: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_map_lookup"]
        pub fn d41f_sampler_map_lookup_impl(
            key: *const Tensor,
            value: *const Tensor,
            query: *const Tensor,
            out: *mut Tensor,
            force_topk: i32,
            mode: i32,
            value_dtype: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_remap_draft_topk"]
        pub fn d41f_sampler_remap_draft_topk_impl(
            draft_topk_index: *const Tensor,
            draft_topk_logprobs: *const Tensor,
            draft_token_ids_pool: *const Tensor,
            target_topk_index: *const Tensor,
            read_rows: *const Tensor,
            aligned_logprobs: *mut Tensor,
            draft_local_ids: *mut Tensor,
            identity_rows: *mut Tensor,
            force_topk: i32,
            vocab_size: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_get_accept_result"]
        pub fn d41f_sampler_get_accept_result_impl(
            raw_accept: *const Tensor,
            golden: *const Tensor,
            draft_token_ids_pool: *const Tensor,
            read_rows: *const Tensor,
            candidate_token_ids: *const Tensor,
            is_verify: *const Tensor,
            ftp: *const Tensor,
            row_to_req: *const Tensor,
            token_ids_out: *mut Tensor,
            accept_out: *mut Tensor,
            is_final_out: *mut Tensor,
            has_golden: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_finalize_verification"]
        pub fn d41f_sampler_finalize_verification_impl(
            args: *const FinalizeVerificationArgs,
            stream: *mut c_void,
        ) -> i32;

        // Host oracles. Always compiled; the dispatching names above are strong
        // CUDA definitions under DS41F_WITH_CUDA_OPS=1 and weak aliases of these
        // otherwise. Unit tests bind the oracles directly so a `cargo test` run on
        // a GPU host never launches a kernel, and the parity tests compare the two
        // sides through these two names.
        #[link_name = "d41f_sampler_prepare_verification_metadata_ref"]
        pub fn d41f_sampler_prepare_verification_metadata_ref(
            ftp: *const Tensor,
            seqlen_q: *const Tensor,
            row_to_req: *mut Tensor,
            local_step: *mut Tensor,
            is_verify: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_expand_sampling_params_ref"]
        pub fn d41f_sampler_expand_sampling_params_ref(
            temperatures: *const Tensor,
            top_ps: *const Tensor,
            top_ks: *const Tensor,
            sample_positions: *const Tensor,
            seq_seeds: *const Tensor,
            row_to_req: *const Tensor,
            local_step: *const Tensor,
            temperatures_q: *mut Tensor,
            top_ps_q: *mut Tensor,
            top_ks_q: *mut Tensor,
            sample_positions_q: *mut Tensor,
            seq_seeds_q: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_map_lookup_ref"]
        pub fn d41f_sampler_map_lookup_ref(
            key: *const Tensor,
            value: *const Tensor,
            query: *const Tensor,
            out: *mut Tensor,
            force_topk: i32,
            mode: i32,
            value_dtype: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_remap_draft_topk_ref"]
        pub fn d41f_sampler_remap_draft_topk_ref(
            draft_topk_index: *const Tensor,
            draft_topk_logprobs: *const Tensor,
            draft_token_ids_pool: *const Tensor,
            target_topk_index: *const Tensor,
            read_rows: *const Tensor,
            aligned_logprobs: *mut Tensor,
            draft_local_ids: *mut Tensor,
            identity_rows: *mut Tensor,
            force_topk: i32,
            vocab_size: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_get_accept_result_ref"]
        pub fn d41f_sampler_get_accept_result_ref(
            raw_accept: *const Tensor,
            golden: *const Tensor,
            draft_token_ids_pool: *const Tensor,
            read_rows: *const Tensor,
            candidate_token_ids: *const Tensor,
            is_verify: *const Tensor,
            ftp: *const Tensor,
            row_to_req: *const Tensor,
            token_ids_out: *mut Tensor,
            accept_out: *mut Tensor,
            is_final_out: *mut Tensor,
            has_golden: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_sampler_finalize_verification_ref"]
        pub fn d41f_sampler_finalize_verification_ref(
            args: *const FinalizeVerificationArgs,
            stream: *mut c_void,
        ) -> i32;
    }

    // The safe wrappers below call `ffi::d41f_sampler_<op>`. In a test build that
    // name is the host oracle (so a CPU-only `cargo test` on a GPU host launches
    // nothing); everywhere else it is the dispatching entry, which is the CUDA
    // kernel when this artifact was built with DS41F_WITH_CUDA_OPS=1 and the weak
    // oracle alias otherwise. The parity tests call `_impl` and `_ref` explicitly.
    #[cfg(test)]
    pub use d41f_sampler_expand_sampling_params_ref as d41f_sampler_expand_sampling_params;
    #[cfg(not(test))]
    pub use d41f_sampler_expand_sampling_params_impl as d41f_sampler_expand_sampling_params;
    #[cfg(test)]
    pub use d41f_sampler_finalize_verification_ref as d41f_sampler_finalize_verification;
    #[cfg(not(test))]
    pub use d41f_sampler_finalize_verification_impl as d41f_sampler_finalize_verification;
    #[cfg(test)]
    pub use d41f_sampler_get_accept_result_ref as d41f_sampler_get_accept_result;
    #[cfg(not(test))]
    pub use d41f_sampler_get_accept_result_impl as d41f_sampler_get_accept_result;
    #[cfg(test)]
    pub use d41f_sampler_map_lookup_ref as d41f_sampler_map_lookup;
    #[cfg(not(test))]
    pub use d41f_sampler_map_lookup_impl as d41f_sampler_map_lookup;
    #[cfg(test)]
    pub use d41f_sampler_prepare_verification_metadata_ref as d41f_sampler_prepare_verification_metadata;
    #[cfg(not(test))]
    pub use d41f_sampler_prepare_verification_metadata_impl as d41f_sampler_prepare_verification_metadata;
    #[cfg(test)]
    pub use d41f_sampler_remap_draft_topk_ref as d41f_sampler_remap_draft_topk;
    #[cfg(not(test))]
    pub use d41f_sampler_remap_draft_topk_impl as d41f_sampler_remap_draft_topk;

    /// `d41f_sampler_finalize_verification_args`, field for field.
    #[repr(C)]
    pub struct FinalizeVerificationArgs {
        pub effective_accept: *const Tensor,
        pub is_final_input: *const Tensor,
        pub effective_token_ids: *const Tensor,
        pub token_logprobs: *const Tensor,
        pub sum_smaller_probs: *const Tensor,
        pub top_logprobs: *const Tensor,
        pub top_token_ids: *const Tensor,
        pub ftp: *const Tensor,
        pub seqlen_q: *const Tensor,
        pub row_to_req: *const Tensor,
        pub is_verify: *const Tensor,
        pub accept_probs: *const Tensor,
        pub confidence_pool: *const Tensor,
        pub mtp_info_read_rows: *const Tensor,
        pub stop_token_ids: *const Tensor,
        pub last_valid_offset: *mut Tensor,
        pub num_generated_tokens: *mut Tensor,
        pub num_verified_tokens: *mut Tensor,
        pub batch_confidence_error: *mut Tensor,
        pub emitted_stop_token: *mut Tensor,
        pub sampled_token_ids: *mut Tensor,
        pub sampled_token_logprobs: *mut Tensor,
        pub sampled_sum_smaller_probs: *mut Tensor,
        pub sampled_top_logprobs: *mut Tensor,
        pub sampled_top_token_ids: *mut Tensor,
        pub verified_token_ids: *mut Tensor,
        pub verified_token_logprobs: *mut Tensor,
        pub verified_sum_smaller_probs: *mut Tensor,
        pub verified_top_logprobs: *mut Tensor,
        pub verified_top_token_ids: *mut Tensor,
        pub num_steps: i32,
        pub num_stop_tokens: i32,
        pub flags: u32,
    }
}

// ---------------------------------------------------------------------------
// Descriptor builders
// ---------------------------------------------------------------------------

#[cfg(not(ds41f_shim_stub))]
fn f32_1d(buffer: &[f32]) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [buffer.len() as i64, 0, 0, 0],
        stride: [1, 0, 0, 0],
        ndim: 1,
        dtype: dtype::F32,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn i32_1d(buffer: &[i32]) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [buffer.len() as i64, 0, 0, 0],
        stride: [1, 0, 0, 0],
        ndim: 1,
        dtype: dtype::I32,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn u8_1d(buffer: &[u8]) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [buffer.len() as i64, 0, 0, 0],
        stride: [1, 0, 0, 0],
        ndim: 1,
        dtype: dtype::U8,
    }
}

/// `u64` words as the 8-byte `u8` view the ABI carries.
#[cfg(not(ds41f_shim_stub))]
fn u64_view(buffer: &[u64]) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [(buffer.len() * 8) as i64, 0, 0, 0],
        stride: [1, 0, 0, 0],
        ndim: 1,
        dtype: dtype::U8,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn f32_2d(buffer: &[f32], rows: usize, row_stride: usize) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [rows as i64, 1, 0, 0],
        stride: [row_stride as i64, 1, 0, 0],
        ndim: 2,
        dtype: dtype::F32,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn f32_matrix(buffer: &[f32], rows: usize, cols: usize, row_stride: usize) -> Tensor {
    let mut tensor = f32_2d(buffer, rows, row_stride);
    tensor.shape[1] = cols as i64;
    tensor
}

#[cfg(not(ds41f_shim_stub))]
fn i32_2d(buffer: &[i32], rows: usize, row_stride: usize) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [rows as i64, 1, 0, 0],
        stride: [row_stride as i64, 1, 0, 0],
        ndim: 2,
        dtype: dtype::I32,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn i32_matrix(buffer: &[i32], rows: usize, cols: usize, row_stride: usize) -> Tensor {
    let mut tensor = i32_2d(buffer, rows, row_stride);
    tensor.shape[1] = cols as i64;
    tensor
}

// Output builders: the same layouts with a mutable data pointer.
#[cfg(not(ds41f_shim_stub))]
fn f32_1d_mut(buffer: &mut [f32]) -> Tensor {
    let mut tensor = f32_1d(buffer);
    tensor.data = buffer.as_mut_ptr() as *mut c_void;
    tensor
}

#[cfg(not(ds41f_shim_stub))]
fn i32_1d_mut(buffer: &mut [i32]) -> Tensor {
    let mut tensor = i32_1d(buffer);
    tensor.data = buffer.as_mut_ptr() as *mut c_void;
    tensor
}

#[cfg(not(ds41f_shim_stub))]
fn u8_1d_mut(buffer: &mut [u8]) -> Tensor {
    let mut tensor = u8_1d(buffer);
    tensor.data = buffer.as_mut_ptr() as *mut c_void;
    tensor
}

#[cfg(not(ds41f_shim_stub))]
fn u64_view_mut(buffer: &mut [u64]) -> Tensor {
    let mut tensor = u64_view(buffer);
    tensor.data = buffer.as_mut_ptr() as *mut c_void;
    tensor
}

#[cfg(not(ds41f_shim_stub))]
fn f32_matrix_mut(buffer: &mut [f32], rows: usize, cols: usize, row_stride: usize) -> Tensor {
    let mut tensor = f32_matrix(buffer, rows, cols, row_stride);
    tensor.data = buffer.as_mut_ptr() as *mut c_void;
    tensor
}

#[cfg(not(ds41f_shim_stub))]
fn i32_matrix_mut(buffer: &mut [i32], rows: usize, cols: usize, row_stride: usize) -> Tensor {
    let mut tensor = i32_matrix(buffer, rows, cols, row_stride);
    tensor.data = buffer.as_mut_ptr() as *mut c_void;
    tensor
}

/// Every strided accessor reads `rows` rows that start `stride` elements apart,
/// so the buffer has to hold at least `rows * stride` elements.
fn check_span(role: &str, len: usize, rows: usize, stride: usize) -> Result<(), String> {
    if stride == 0 {
        return Err(format!("{role}: row stride must be positive"));
    }
    let wanted = rows
        .checked_mul(stride)
        .ok_or_else(|| format!("{role}: {rows} rows x {stride} elements overflows"))?;
    if len < wanted {
        return Err(format!(
            "{role}: holds {} elements, need {rows} rows x {stride} = {wanted}",
            len
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// prepare_verification_metadata
// ---------------------------------------------------------------------------

/// Outputs of [`prepare_verification_metadata`], all `total_q` long.
pub struct PrepareMetadataOutputs<'a> {
    pub row_to_req: &'a mut [i32],
    pub local_step: &'a mut [i32],
    pub is_verify: &'a mut [u8],
}

/// `sampler.py::prepare_verification_metadata_tl(num_steps)`.
///
/// Packs the per-request metadata into per-row vectors: request `req` owns the
/// rows `[ftp[req], ftp[req] + seqlen_q[req])`, each row's `local_step` is its
/// offset inside the request, and `is_verify` is 0 only on the request's last
/// (fresh-sampling) row. The metadata must tile `total_q` exactly; a hole or an
/// overlap is rejected before the first write.
pub fn prepare_verification_metadata(
    ftp: &[i32],
    seqlen_q: &[i32],
    out: PrepareMetadataOutputs<'_>,
) -> Result<(), String> {
    if ftp.is_empty() {
        return Err("ftp must not be empty".to_string());
    }
    if ftp.len() != seqlen_q.len() {
        return Err(format!(
            "seqlen_q holds {} requests, ftp holds {}",
            seqlen_q.len(),
            ftp.len()
        ));
    }
    let total_q = out.row_to_req.len();
    if total_q == 0 {
        return Err("row_to_req must not be empty".to_string());
    }
    if out.local_step.len() != total_q || out.is_verify.len() != total_q {
        return Err(format!(
            "outputs must all hold total_q = {total_q} elements, got local_step {} and is_verify {}",
            out.local_step.len(),
            out.is_verify.len()
        ));
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_ftp = i32_1d(ftp);
        let t_seqlen = i32_1d(seqlen_q);
        let mut t_rows = i32_1d_mut(out.row_to_req);
        let mut t_steps = i32_1d_mut(out.local_step);
        let mut t_verify = u8_1d_mut(out.is_verify);
        // SAFETY: every descriptor borrows a live buffer for the whole call; the
        // shim reads ftp/seqlen_q and writes only the three outputs.
        let code = unsafe {
            ffi::d41f_sampler_prepare_verification_metadata(
                &t_ftp,
                &t_seqlen,
                &mut t_rows,
                &mut t_steps,
                &mut t_verify,
                crate::stream::entry_or_refuse("d41f_sampler_prepare_verification_metadata"),
            )
        };
        crate::status_result(code)
            .map_err(|message| format!("prepare_verification_metadata: {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (ftp, seqlen_q, out);
        Err("shim not built".to_string())
    }
}

// ---------------------------------------------------------------------------
// expand_sampling_params
// ---------------------------------------------------------------------------

/// Per-request `[req_cnt]` sampling parameters.
pub struct SamplingParamsPerRequest<'a> {
    pub temperatures: &'a [f32],
    pub top_ps: &'a [f32],
    pub top_ks: &'a [i32],
    pub sample_positions: &'a [i32],
    pub seq_seeds: &'a [u64],
}

/// Per-row `[total_q]` sampling parameters.
pub struct SamplingParamsPerRow<'a> {
    pub temperatures: &'a mut [f32],
    pub top_ps: &'a mut [f32],
    pub top_ks: &'a mut [i32],
    pub sample_positions: &'a mut [i32],
    pub seq_seeds: &'a mut [u64],
}

/// `sampler.py::expand_sampling_params_tl()`.
///
/// Expands the per-request parameters onto the packed rows addressed by
/// `row_to_req`, and mixes `local_step` into the RNG position:
/// `sample_positions_q[row] = sample_positions[req] + local_step[row] * 10000019`,
/// where the multiply/add wrap in i32 exactly like the device.
pub fn expand_sampling_params(
    params: SamplingParamsPerRequest<'_>,
    row_to_req: &[i32],
    local_step: &[i32],
    out: SamplingParamsPerRow<'_>,
) -> Result<(), String> {
    let req_cnt = params.temperatures.len();
    if req_cnt == 0 {
        return Err("temperatures must not be empty".to_string());
    }
    for (role, len) in [
        ("top_ps", params.top_ps.len()),
        ("top_ks", params.top_ks.len()),
        ("sample_positions", params.sample_positions.len()),
        ("seq_seeds", params.seq_seeds.len()),
    ] {
        if len != req_cnt {
            return Err(format!("{role} holds {len} entries, expected {req_cnt}"));
        }
    }
    let total_q = row_to_req.len();
    if total_q == 0 || local_step.len() != total_q {
        return Err(format!(
            "row_to_req/local_step must both hold total_q > 0 rows, got {} and {}",
            row_to_req.len(),
            local_step.len()
        ));
    }
    for (role, len) in [
        ("temperatures_q", out.temperatures.len()),
        ("top_ps_q", out.top_ps.len()),
        ("top_ks_q", out.top_ks.len()),
        ("sample_positions_q", out.sample_positions.len()),
        ("seq_seeds_q", out.seq_seeds.len()),
    ] {
        if len != total_q {
            return Err(format!(
                "{role} holds {len} entries, expected total_q = {total_q}"
            ));
        }
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_temperatures = f32_1d(params.temperatures);
        let t_top_ps = f32_1d(params.top_ps);
        let t_top_ks = i32_1d(params.top_ks);
        let t_positions = i32_1d(params.sample_positions);
        let t_seeds = u64_view(params.seq_seeds);
        let t_rows = i32_1d(row_to_req);
        let t_steps = i32_1d(local_step);
        let mut t_temperatures_q = f32_1d_mut(out.temperatures);
        let mut t_top_ps_q = f32_1d_mut(out.top_ps);
        let mut t_top_ks_q = i32_1d_mut(out.top_ks);
        let mut t_positions_q = i32_1d_mut(out.sample_positions);
        let mut t_seeds_q = u64_view_mut(out.seq_seeds);
        // SAFETY: all descriptors borrow live buffers for the call; the shim
        // reads the seven inputs and writes only the five outputs.
        let code = unsafe {
            ffi::d41f_sampler_expand_sampling_params(
                &t_temperatures,
                &t_top_ps,
                &t_top_ks,
                &t_positions,
                &t_seeds,
                &t_rows,
                &t_steps,
                &mut t_temperatures_q,
                &mut t_top_ps_q,
                &mut t_top_ks_q,
                &mut t_positions_q,
                &mut t_seeds_q,
                crate::stream::entry_or_refuse("d41f_sampler_expand_sampling_params"),
            )
        };
        crate::status_result(code).map_err(|message| format!("expand_sampling_params: {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (params, row_to_req, local_step, out);
        Err("shim not built".to_string())
    }
}

// ---------------------------------------------------------------------------
// map_lookup
// ---------------------------------------------------------------------------

fn check_map_lookup(
    rows: usize,
    force_topk: usize,
    value_len: usize,
    value_stride: usize,
    out_len: usize,
    out_stride: usize,
    query_len: usize,
    query_stride: usize,
) -> Result<(), String> {
    if rows == 0 || force_topk == 0 {
        return Err("rows and force_topk must be positive".to_string());
    }
    if force_topk > i32::MAX as usize {
        return Err("force_topk must fit in i32".to_string());
    }
    if force_topk > value_stride {
        return Err(format!(
            "force_topk {force_topk} exceeds the value row stride {value_stride}"
        ));
    }
    check_span("value", value_len, rows, value_stride)?;
    check_span("out", out_len, rows, out_stride)?;
    check_span("query", query_len, rows, query_stride)
}

/// `sampler.py::map_lookup_tl(force_topk, mode="by_key", value_dtype=f32)`.
///
/// For every row, `out[row]` is the largest `value[row, j]` over the columns with
/// `key[row, j] == query[row, 0]`, or `-inf` when no column matches. Duplicate
/// keys are an upstream data race; the reference resolves them with `max` and so
/// does this entry.
#[allow(clippy::too_many_arguments)]
pub fn map_lookup_by_key(
    value: &[f32],
    value_stride: usize,
    key: &[i32],
    key_stride: usize,
    rows: usize,
    force_topk: usize,
    query: &[i32],
    query_stride: usize,
    out: &mut [f32],
    out_stride: usize,
) -> Result<(), String> {
    check_map_lookup(
        rows,
        force_topk,
        value.len(),
        value_stride,
        out.len(),
        out_stride,
        query.len(),
        query_stride,
    )?;
    check_span("key", key.len(), rows, key_stride)?;

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_value = f32_matrix(value, rows, force_topk, value_stride);
        let t_key = i32_matrix(key, rows, force_topk, key_stride);
        let t_query = i32_2d(query, rows, query_stride);
        let mut t_out = f32_2d(out, rows, out_stride);
        // SAFETY: descriptors borrow live buffers; the shim writes only `out`.
        let code = unsafe {
            ffi::d41f_sampler_map_lookup(
                &t_key,
                &t_value,
                &t_query,
                &mut t_out,
                force_topk as i32,
                1, // D41F_SAMPLER_MAP_BY_KEY
                dtype::F32,
                crate::stream::entry_or_refuse("d41f_sampler_map_lookup"),
            )
        };
        crate::status_result(code).map_err(|message| format!("map_lookup(by_key): {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            value,
            value_stride,
            key,
            key_stride,
            rows,
            force_topk,
            query,
            query_stride,
            out,
            out_stride,
        );
        Err("shim not built".to_string())
    }
}

/// `sampler.py::map_lookup_tl(force_topk, mode="by_index", value_dtype=f32)`.
///
/// `out[row] = value[row, query[row, 0]]`, or `-inf` when the column is outside
/// `[0, force_topk)`.
#[allow(clippy::too_many_arguments)]
pub fn map_lookup_by_index_f32(
    value: &[f32],
    value_stride: usize,
    rows: usize,
    force_topk: usize,
    query: &[i32],
    query_stride: usize,
    out: &mut [f32],
    out_stride: usize,
) -> Result<(), String> {
    check_map_lookup(
        rows,
        force_topk,
        value.len(),
        value_stride,
        out.len(),
        out_stride,
        query.len(),
        query_stride,
    )?;

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_value = f32_matrix(value, rows, force_topk, value_stride);
        let t_query = i32_2d(query, rows, query_stride);
        let mut t_out = f32_2d(out, rows, out_stride);
        // SAFETY: descriptors borrow live buffers; the shim writes only `out`.
        let code = unsafe {
            ffi::d41f_sampler_map_lookup(
                core::ptr::null(),
                &t_value,
                &t_query,
                &mut t_out,
                force_topk as i32,
                0, // D41F_SAMPLER_MAP_BY_INDEX
                dtype::F32,
                crate::stream::entry_or_refuse("d41f_sampler_map_lookup"),
            )
        };
        crate::status_result(code).map_err(|message| format!("map_lookup(by_index): {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            value,
            value_stride,
            rows,
            force_topk,
            query,
            query_stride,
            out,
            out_stride,
        );
        Err("shim not built".to_string())
    }
}

/// `sampler.py::map_lookup_tl(force_topk, mode="by_index", value_dtype=i32)`.
///
/// The integer variant exists because upstream runs `by_index` on top-k **token
/// ids** (`map_lookup(None, token_index_cur, ...)`), where the out-of-bounds
/// filler is `-1` instead of `-inf`.
#[allow(clippy::too_many_arguments)]
pub fn map_lookup_by_index_i32(
    value: &[i32],
    value_stride: usize,
    rows: usize,
    force_topk: usize,
    query: &[i32],
    query_stride: usize,
    out: &mut [i32],
    out_stride: usize,
) -> Result<(), String> {
    check_map_lookup(
        rows,
        force_topk,
        value.len(),
        value_stride,
        out.len(),
        out_stride,
        query.len(),
        query_stride,
    )?;

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_value = i32_matrix(value, rows, force_topk, value_stride);
        let t_query = i32_2d(query, rows, query_stride);
        let mut t_out = i32_2d(out, rows, out_stride);
        // SAFETY: descriptors borrow live buffers; the shim writes only `out`.
        let code = unsafe {
            ffi::d41f_sampler_map_lookup(
                core::ptr::null(),
                &t_value,
                &t_query,
                &mut t_out,
                force_topk as i32,
                0, // D41F_SAMPLER_MAP_BY_INDEX
                dtype::I32,
                crate::stream::entry_or_refuse("d41f_sampler_map_lookup"),
            )
        };
        crate::status_result(code).map_err(|message| format!("map_lookup(by_index): {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            value,
            value_stride,
            rows,
            force_topk,
            query,
            query_stride,
            out,
            out_stride,
        );
        Err("shim not built".to_string())
    }
}

// ---------------------------------------------------------------------------
// remap_draft_topk
// ---------------------------------------------------------------------------

/// Inputs of [`remap_draft_topk`].
pub struct RemapDraftTopkInputs<'a> {
    /// `[pool_rows, force_topk]` i32, dense.
    pub draft_topk_index: &'a [i32],
    /// `[pool_rows, force_topk]` f32, dense.
    pub draft_topk_logprobs: &'a [f32],
    /// `[pool_rows]` i32.
    pub draft_token_ids_pool: &'a [i32],
    /// `[total_q, force_topk]` i32, `target_stride` elements per row.
    pub target_topk_index: &'a [i32],
    pub target_stride: usize,
    /// `[total_q]` i32: pool row of each packed row.
    pub read_rows: &'a [i32],
    pub force_topk: usize,
    pub vocab_size: usize,
}

/// Outputs of [`remap_draft_topk`].
pub struct RemapDraftTopkOutputs<'a> {
    /// `[total_q, force_topk]` f32, `aligned_stride` elements per row.
    pub aligned_logprobs: &'a mut [f32],
    pub aligned_stride: usize,
    /// `[total_q]` i32.
    pub draft_local_ids: &'a mut [i32],
    /// `[total_q]` i32.
    pub identity_rows: &'a mut [i32],
}

/// `sampler.py::remap_draft_topk_tl(force_topk, vocab_size)`.
///
/// Aligns the previous draft step's top-k to the current target top-k space:
/// `aligned_logprobs[row, j]` is the draft logprob of the draft column whose
/// vocabulary id equals `target_topk_index[row, j]`, or `-inf` when the draft row
/// does not contain that id; `draft_local_ids[row]` is the lowest matching column
/// of the draft token id, or `-1`; `identity_rows[row] = row`.
pub fn remap_draft_topk(
    inputs: RemapDraftTopkInputs<'_>,
    out: RemapDraftTopkOutputs<'_>,
) -> Result<(), String> {
    let force_topk = inputs.force_topk;
    if force_topk == 0 || force_topk > i32::MAX as usize {
        return Err("force_topk must be positive and fit in i32".to_string());
    }
    if inputs.vocab_size == 0 || inputs.vocab_size > i32::MAX as usize {
        return Err("vocab_size must be positive and fit in i32".to_string());
    }
    if inputs.draft_topk_logprobs.len() != inputs.draft_topk_index.len() {
        return Err(format!(
            "draft_topk_logprobs holds {} elements, draft_topk_index holds {}",
            inputs.draft_topk_logprobs.len(),
            inputs.draft_topk_index.len()
        ));
    }
    if inputs.draft_topk_index.is_empty()
        || !inputs.draft_topk_index.len().is_multiple_of(force_topk)
    {
        return Err(format!(
            "draft_topk_index must hold whole rows of {force_topk} columns"
        ));
    }
    let pool_rows = inputs.draft_topk_index.len() / force_topk;
    if inputs.draft_token_ids_pool.len() != pool_rows {
        return Err(format!(
            "draft_token_ids_pool holds {} rows, draft_topk_index holds {pool_rows}",
            inputs.draft_token_ids_pool.len()
        ));
    }
    let total_q = inputs.read_rows.len();
    if total_q == 0 {
        return Err("read_rows must not be empty".to_string());
    }
    if out.aligned_stride < force_topk
        || out.aligned_logprobs.len() != total_q * out.aligned_stride
    {
        return Err(format!(
            "aligned_logprobs must hold {total_q} rows with a stride of at least {force_topk}, \
             got {} elements and stride {}",
            out.aligned_logprobs.len(),
            out.aligned_stride
        ));
    }
    if out.draft_local_ids.len() != total_q || out.identity_rows.len() != total_q {
        return Err(format!(
            "draft_local_ids/identity_rows must hold {total_q} rows, got {} and {}",
            out.draft_local_ids.len(),
            out.identity_rows.len()
        ));
    }
    check_span(
        "target_topk_index",
        inputs.target_topk_index.len(),
        total_q,
        inputs.target_stride,
    )?;
    if force_topk > inputs.target_stride {
        return Err(format!(
            "force_topk {force_topk} exceeds the target row stride {}",
            inputs.target_stride
        ));
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_draft_index =
            i32_matrix(inputs.draft_topk_index, pool_rows, force_topk, force_topk);
        let t_draft_values =
            f32_matrix(inputs.draft_topk_logprobs, pool_rows, force_topk, force_topk);
        let t_pool_ids = i32_1d(inputs.draft_token_ids_pool);
        let t_targets = i32_matrix(
            inputs.target_topk_index,
            total_q,
            force_topk,
            inputs.target_stride,
        );
        let t_read_rows = i32_1d(inputs.read_rows);
        let mut t_aligned =
            f32_matrix_mut(out.aligned_logprobs, total_q, force_topk, out.aligned_stride);
        let mut t_local_ids = i32_1d_mut(out.draft_local_ids);
        let mut t_identities = i32_1d_mut(out.identity_rows);
        // SAFETY: descriptors borrow live buffers; the shim reads the five inputs
        // and writes only the three outputs.
        let code = unsafe {
            ffi::d41f_sampler_remap_draft_topk(
                &t_draft_index,
                &t_draft_values,
                &t_pool_ids,
                &t_targets,
                &t_read_rows,
                &mut t_aligned,
                &mut t_local_ids,
                &mut t_identities,
                force_topk as i32,
                inputs.vocab_size as i32,
                crate::stream::entry_or_refuse("d41f_sampler_remap_draft_topk"),
            )
        };
        crate::status_result(code).map_err(|message| format!("remap_draft_topk: {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (inputs, out);
        Err("shim not built".to_string())
    }
}

// ---------------------------------------------------------------------------
// get_accept_result
// ---------------------------------------------------------------------------

/// Inputs of [`get_accept_result`].
pub struct AcceptResultInputs<'a> {
    /// `[total_q]` u8 mask: the rejection-sampling decision.
    pub raw_accept: &'a [u8],
    /// `[total_q]` i32, optional: forced token ids, `-1` leaves the row alone.
    pub golden: Option<&'a [i32]>,
    /// `[pool_rows]` i32, required exactly when `golden` is present.
    pub draft_token_ids_pool: Option<&'a [i32]>,
    /// `[total_q]` i32, required exactly when `golden` is present.
    pub read_rows: Option<&'a [i32]>,
    /// `[total_q]` i32: the token fused sampling already chose.
    pub candidate_token_ids: &'a [i32],
    /// `[total_q]` u8 mask: 1 on verification rows.
    pub is_verify: &'a [u8],
    /// `[req_cnt]` i32: first packed row of each request.
    pub ftp: &'a [i32],
    /// `[total_q]` i32.
    pub row_to_req: &'a [i32],
}

/// Outputs of [`get_accept_result`], all `total_q` long.
pub struct AcceptResultOutputs<'a> {
    pub token_ids: &'a mut [i32],
    pub accept: &'a mut [u8],
    pub is_final: &'a mut [u8],
}

/// `sampler.py::get_accept_result_tl(has_golden)`.
///
/// Applies the golden-token override and the accepted-prefix scan: a row is
/// accepted only when every earlier row of its request was a verification row
/// and was accepted, and the first rejected (or the fresh) row of a request is
/// its final row. `has_golden` is 1 exactly when `golden` is `Some`.
pub fn get_accept_result(
    inputs: AcceptResultInputs<'_>,
    out: AcceptResultOutputs<'_>,
) -> Result<(), String> {
    let total_q = inputs.raw_accept.len();
    if total_q == 0 {
        return Err("raw_accept must not be empty".to_string());
    }
    for (role, len) in [
        ("candidate_token_ids", inputs.candidate_token_ids.len()),
        ("is_verify", inputs.is_verify.len()),
        ("row_to_req", inputs.row_to_req.len()),
    ] {
        if len != total_q {
            return Err(format!("{role} holds {len} rows, expected {total_q}"));
        }
    }
    if inputs.ftp.is_empty() {
        return Err("ftp must not be empty".to_string());
    }
    for (role, len) in [
        ("token_ids", out.token_ids.len()),
        ("accept", out.accept.len()),
        ("is_final", out.is_final.len()),
    ] {
        if len != total_q {
            return Err(format!("{role} holds {len} rows, expected {total_q}"));
        }
    }
    match (inputs.golden, inputs.draft_token_ids_pool, inputs.read_rows) {
        (Some(golden), Some(pool), Some(read_rows)) => {
            if golden.len() != total_q {
                return Err(format!(
                    "golden holds {} rows, expected {total_q}",
                    golden.len()
                ));
            }
            if read_rows.len() != total_q {
                return Err(format!(
                    "read_rows holds {} rows, expected {total_q}",
                    read_rows.len()
                ));
            }
            if pool.is_empty() {
                return Err("draft_token_ids_pool must not be empty".to_string());
            }
        }
        (None, None, None) => {}
        _ => {
            return Err(
                "golden, draft_token_ids_pool and read_rows must be present together or absent \
                 together"
                    .to_string(),
            )
        }
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_raw = u8_1d(inputs.raw_accept);
        let t_candidates = i32_1d(inputs.candidate_token_ids);
        let t_verify = u8_1d(inputs.is_verify);
        let t_ftp = i32_1d(inputs.ftp);
        let t_rows = i32_1d(inputs.row_to_req);
        let mut t_tokens = i32_1d_mut(out.token_ids);
        let mut t_accept = u8_1d_mut(out.accept);
        let mut t_final = u8_1d_mut(out.is_final);
        if let (Some(golden), Some(pool), Some(read_rows)) =
            (inputs.golden, inputs.draft_token_ids_pool, inputs.read_rows)
        {
            let t_golden = i32_1d(golden);
            let t_pool = i32_1d(pool);
            let t_read_rows = i32_1d(read_rows);
            // SAFETY: descriptors borrow live buffers; the shim writes only the
            // three outputs.
            let code = unsafe {
                ffi::d41f_sampler_get_accept_result(
                    &t_raw,
                    &t_golden,
                    &t_pool,
                    &t_read_rows,
                    &t_candidates,
                    &t_verify,
                    &t_ftp,
                    &t_rows,
                    &mut t_tokens,
                    &mut t_accept,
                    &mut t_final,
                    1,
                    crate::stream::entry_or_refuse("d41f_sampler_get_accept_result"),
                )
            };
            crate::status_result(code)
                .map_err(|message| format!("get_accept_result: {message}"))?;
        } else {
            // SAFETY: as above; the null golden path is the has_golden == 0 case.
            let code = unsafe {
                ffi::d41f_sampler_get_accept_result(
                    &t_raw,
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    &t_candidates,
                    &t_verify,
                    &t_ftp,
                    &t_rows,
                    &mut t_tokens,
                    &mut t_accept,
                    &mut t_final,
                    0,
                    crate::stream::entry_or_refuse("d41f_sampler_get_accept_result"),
                )
            };
            crate::status_result(code)
                .map_err(|message| format!("get_accept_result: {message}"))?;
        }
        Ok(())
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (inputs, out);
        Err("shim not built".to_string())
    }
}

// ---------------------------------------------------------------------------
// finalize_verification
// ---------------------------------------------------------------------------

/// Inputs of [`finalize_verification`].
pub struct FinalizeVerificationInputs<'a> {
    pub effective_accept: &'a [u8],
    pub is_final: &'a [u8],
    pub effective_token_ids: &'a [i32],
    pub token_logprobs: &'a [f32],
    /// Present iff `has_sum_smaller_probs`.
    pub sum_smaller_probs: Option<&'a [f32]>,
    /// `(data, row stride)` of `[total_q, topk_n]`, present iff `topk_n > 0`.
    pub top_logprobs: Option<(&'a [f32], usize)>,
    /// `(data, row stride)` of `[total_q, topk_n]`, present iff `topk_n > 0`.
    pub top_token_ids: Option<(&'a [i32], usize)>,
    pub ftp: &'a [i32],
    pub seqlen_q: &'a [i32],
    pub row_to_req: &'a [i32],
    pub is_verify: &'a [u8],
    /// The four confidence tensors, present together iff `has_confidence`.
    pub accept_probs: Option<&'a [f32]>,
    pub confidence_pool: Option<&'a [f32]>,
    pub mtp_info_read_rows: Option<&'a [i32]>,
    /// `(data, num_stop_tokens)` of `[req_cnt, num_stop_tokens]`; a
    /// `num_stop_tokens` of 0 means no stop token can match.
    pub stop_token_ids: Option<(&'a [i32], usize)>,
    /// The requested top-k width (`top_logprobs.shape[1]` upstream). `0` turns
    /// every top-k tensor into an absent one, upstream's zero-width case.
    pub topk_n: usize,
    pub num_steps: i32,
}

/// Outputs of [`finalize_verification`].
pub struct FinalizeVerificationOutputs<'a> {
    pub last_valid_offset: &'a mut [i32],
    pub num_generated_tokens: &'a mut [i32],
    pub num_verified_tokens: &'a mut [i32],
    pub batch_confidence_error: &'a mut [f32],
    /// Present iff `has_confidence`.
    pub emitted_stop_token: Option<&'a mut [u8]>,
    pub sampled_token_ids: &'a mut [i32],
    pub sampled_token_logprobs: &'a mut [f32],
    pub sampled_sum_smaller_probs: Option<&'a mut [f32]>,
    pub sampled_top_logprobs: Option<(&'a mut [f32], usize)>,
    pub sampled_top_token_ids: Option<(&'a mut [i32], usize)>,
    pub verified_token_ids: &'a mut [i32],
    pub verified_token_logprobs: &'a mut [f32],
    pub verified_sum_smaller_probs: Option<&'a mut [f32]>,
    pub verified_top_logprobs: Option<(&'a mut [f32], usize)>,
    pub verified_top_token_ids: Option<(&'a mut [i32], usize)>,
}

/// `sampler.py::finalize_verification_tl(has_sum_smaller_probs, has_confidence,
/// num_steps, num_stop_tokens)`.
///
/// The final pass over the packed rows: masks the per-row payload to the accepted
/// rows, counts accepted and verified rows per speculative step, accumulates
/// `batch_confidence_error`, publishes each request's final row and copies the
/// top-k payload. A request without an `is_final` row keeps whatever the caller
/// put in `last_valid_offset` / `sampled_*`, exactly like the kernel (which never
/// writes those slots).
pub fn finalize_verification(
    inputs: FinalizeVerificationInputs<'_>,
    out: FinalizeVerificationOutputs<'_>,
) -> Result<(), String> {
    let FinalizeVerificationInputs {
        effective_accept,
        is_final,
        effective_token_ids,
        token_logprobs,
        sum_smaller_probs,
        top_logprobs,
        top_token_ids,
        ftp,
        seqlen_q,
        row_to_req,
        is_verify,
        accept_probs,
        confidence_pool,
        mtp_info_read_rows,
        stop_token_ids,
        topk_n,
        num_steps,
    } = inputs;
    let FinalizeVerificationOutputs {
        last_valid_offset,
        num_generated_tokens,
        num_verified_tokens,
        batch_confidence_error,
        emitted_stop_token,
        sampled_token_ids,
        sampled_token_logprobs,
        sampled_sum_smaller_probs,
        sampled_top_logprobs,
        sampled_top_token_ids,
        verified_token_ids,
        verified_token_logprobs,
        verified_sum_smaller_probs,
        verified_top_logprobs,
        verified_top_token_ids,
    } = out;

    let total_q = effective_accept.len();
    if total_q == 0 {
        return Err("effective_accept must not be empty".to_string());
    }
    if num_steps < 1 {
        return Err(format!("num_steps must be >= 1, got {num_steps}"));
    }
    for (role, len) in [
        ("is_final", is_final.len()),
        ("is_verify", is_verify.len()),
        ("effective_token_ids", effective_token_ids.len()),
        ("token_logprobs", token_logprobs.len()),
        ("row_to_req", row_to_req.len()),
    ] {
        if len != total_q {
            return Err(format!("{role} holds {len} rows, expected {total_q}"));
        }
    }
    if ftp.is_empty() {
        return Err("ftp must not be empty".to_string());
    }
    let req_cnt = ftp.len();
    if seqlen_q.len() != req_cnt {
        return Err(format!(
            "seqlen_q holds {} requests, ftp holds {req_cnt}",
            seqlen_q.len()
        ));
    }
    if last_valid_offset.len() != req_cnt
        || sampled_token_ids.len() != req_cnt
        || sampled_token_logprobs.len() != req_cnt
    {
        return Err(format!(
            "last_valid_offset/sampled_token_ids/sampled_token_logprobs must hold \
             req_cnt = {req_cnt} rows"
        ));
    }
    let steps = num_steps as usize;
    if num_generated_tokens.len() != steps || num_verified_tokens.len() != steps {
        return Err(format!(
            "num_generated_tokens/num_verified_tokens must hold num_steps = {steps} rows"
        ));
    }
    if batch_confidence_error.len() != 1 {
        return Err("batch_confidence_error must hold exactly one element".to_string());
    }
    if verified_token_ids.len() != total_q || verified_token_logprobs.len() != total_q {
        return Err(format!(
            "verified_token_ids/verified_token_logprobs must hold {total_q} rows"
        ));
    }

    // has_sum_smaller_probs: three tensors, together or none.
    let sum_presence = [
        sum_smaller_probs.is_some(),
        sampled_sum_smaller_probs.is_some(),
        verified_sum_smaller_probs.is_some(),
    ];
    let has_sum = sum_presence.iter().all(|present| *present);
    if sum_presence.iter().any(|present| *present) && !has_sum {
        return Err(
            "sum_smaller_probs, sampled_sum_smaller_probs and verified_sum_smaller_probs must be \
             present together or absent together"
                .to_string(),
        );
    }
    if let Some(masses) = sum_smaller_probs.as_ref() {
        if masses.len() != total_q {
            return Err(format!(
                "sum_smaller_probs holds {} rows, expected {total_q}",
                masses.len()
            ));
        }
    }
    if let Some(masses) = sampled_sum_smaller_probs.as_ref() {
        if masses.len() != req_cnt {
            return Err(format!(
                "sampled_sum_smaller_probs holds {} rows, expected {req_cnt}",
                masses.len()
            ));
        }
    }
    if let Some(masses) = verified_sum_smaller_probs.as_ref() {
        if masses.len() != total_q {
            return Err(format!(
                "verified_sum_smaller_probs holds {} rows, expected {total_q}",
                masses.len()
            ));
        }
    }

    // top-k: seven tensors, together or none, all of width topk_n.
    if topk_n > i32::MAX as usize {
        return Err("topk_n must fit in i32".to_string());
    }
    let topk_input_presence = [top_logprobs.is_some(), top_token_ids.is_some()];
    if topk_n > 0 && !topk_input_presence.iter().all(|present| *present) {
        return Err(
            "top_logprobs and top_token_ids must be present when topk_n is positive".to_string(),
        );
    }
    if topk_n == 0 && topk_input_presence.iter().any(|present| *present) {
        return Err("top_logprobs/top_token_ids must be absent when topk_n is 0".to_string());
    }
    let top_output_presence = [
        sampled_top_logprobs.is_some(),
        sampled_top_token_ids.is_some(),
        verified_top_logprobs.is_some(),
        verified_top_token_ids.is_some(),
    ];
    if topk_n > 0 && !top_output_presence.iter().all(|present| *present) {
        return Err(
            "the four top-k outputs must be present when top_logprobs/top_token_ids are"
                .to_string(),
        );
    }
    if topk_n == 0 && top_output_presence.iter().any(|present| *present) {
        return Err("the four top-k outputs must be absent when the top-k width is 0".to_string());
    }
    if let Some((data, stride)) = top_logprobs.as_ref() {
        if *stride < topk_n || data.len() != total_q * *stride {
            return Err(format!(
                "top_logprobs must hold {total_q} rows of stride {stride} (topk_n {topk_n})"
            ));
        }
    }
    if let Some((data, stride)) = top_token_ids.as_ref() {
        if *stride < topk_n || data.len() != total_q * *stride {
            return Err(format!(
                "top_token_ids must hold {total_q} rows of stride {stride} (topk_n {topk_n})"
            ));
        }
    }
    if let Some((data, stride)) = sampled_top_logprobs.as_ref() {
        if *stride < topk_n || data.len() != req_cnt * *stride {
            return Err(format!(
                "sampled_top_logprobs must hold {req_cnt} rows of stride {stride} (topk_n {topk_n})"
            ));
        }
    }
    if let Some((data, stride)) = sampled_top_token_ids.as_ref() {
        if *stride < topk_n || data.len() != req_cnt * *stride {
            return Err(format!(
                "sampled_top_token_ids must hold {req_cnt} rows of stride {stride} (topk_n {topk_n})"
            ));
        }
    }
    if let Some((data, stride)) = verified_top_logprobs.as_ref() {
        if *stride < topk_n || data.len() != total_q * *stride {
            return Err(format!(
                "verified_top_logprobs must hold {total_q} rows of stride {stride} (topk_n {topk_n})"
            ));
        }
    }
    if let Some((data, stride)) = verified_top_token_ids.as_ref() {
        if *stride < topk_n || data.len() != total_q * *stride {
            return Err(format!(
                "verified_top_token_ids must hold {total_q} rows of stride {stride} (topk_n {topk_n})"
            ));
        }
    }

    // has_confidence: three inputs plus the emitted_stop_token output.
    let confidence_presence = [
        accept_probs.is_some(),
        confidence_pool.is_some(),
        mtp_info_read_rows.is_some(),
        emitted_stop_token.is_some(),
    ];
    let has_confidence = confidence_presence.iter().all(|present| *present);
    if confidence_presence.iter().any(|present| *present) && !has_confidence {
        return Err(
            "accept_probs, confidence_pool, mtp_info_read_rows and emitted_stop_token must be \
             present together or absent together"
                .to_string(),
        );
    }
    if let Some(values) = accept_probs.as_ref() {
        if values.len() != total_q {
            return Err(format!(
                "accept_probs holds {} rows, expected {total_q}",
                values.len()
            ));
        }
    }
    if let Some(pool) = confidence_pool.as_ref() {
        if pool.is_empty() {
            return Err("confidence_pool must not be empty".to_string());
        }
    }
    if let Some(read_rows) = mtp_info_read_rows.as_ref() {
        if read_rows.len() != total_q {
            return Err(format!(
                "mtp_info_read_rows holds {} rows, expected {total_q}",
                read_rows.len()
            ));
        }
    }
    if let Some(masks) = emitted_stop_token.as_ref() {
        if masks.len() != req_cnt {
            return Err(format!(
                "emitted_stop_token holds {} rows, expected {req_cnt}",
                masks.len()
            ));
        }
    }
    let mut num_stop_tokens = 0i32;
    if let Some((stop_ids, per_request)) = stop_token_ids.as_ref() {
        if *per_request == 0 {
            return Err("stop_token_ids is present but holds 0 stop tokens".to_string());
        }
        if stop_ids.len() != req_cnt * *per_request {
            return Err(format!(
                "stop_token_ids holds {} elements, expected {req_cnt} x {per_request}",
                stop_ids.len()
            ));
        }
        if *per_request > i32::MAX as usize {
            return Err("num_stop_tokens must fit in i32".to_string());
        }
        num_stop_tokens = *per_request as i32;
    }

    let mut flags = 0u32;
    if has_sum {
        flags |= FINALIZE_HAS_SUM_SMALLER_PROBS;
    }
    if has_confidence {
        flags |= FINALIZE_HAS_CONFIDENCE;
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_accept = u8_1d(effective_accept);
        let t_final_input = u8_1d(is_final);
        let t_tokens = i32_1d(effective_token_ids);
        let t_logprobs = f32_1d(token_logprobs);
        let t_ftp = i32_1d(ftp);
        let t_seqlen = i32_1d(seqlen_q);
        let t_rows = i32_1d(row_to_req);
        let t_verify = u8_1d(is_verify);
        let mut t_last_valid = i32_1d_mut(last_valid_offset);
        let mut t_generated = i32_1d_mut(num_generated_tokens);
        let mut t_verified_counts = i32_1d_mut(num_verified_tokens);
        let mut t_confidence_error = f32_1d_mut(batch_confidence_error);
        let mut t_sampled_ids = i32_1d_mut(sampled_token_ids);
        let mut t_sampled_logprobs = f32_1d_mut(sampled_token_logprobs);
        let mut t_verified_ids = i32_1d_mut(verified_token_ids);
        let mut t_verified_logprobs = f32_1d_mut(verified_token_logprobs);

        let mut t_sums: Option<Tensor> = None;
        if let Some(masses) = sum_smaller_probs {
            t_sums = Some(f32_1d(masses));
        }
        let mut t_sampled_sums: Option<Tensor> = None;
        if let Some(masses) = sampled_sum_smaller_probs {
            t_sampled_sums = Some(f32_1d_mut(masses));
        }
        let mut t_verified_sums: Option<Tensor> = None;
        if let Some(masses) = verified_sum_smaller_probs {
            t_verified_sums = Some(f32_1d_mut(masses));
        }
        let mut t_top_logprobs: Option<Tensor> = None;
        if let Some((logprobs, stride)) = top_logprobs {
            t_top_logprobs = Some(f32_matrix(logprobs, total_q, topk_n, stride));
        }
        let mut t_top_ids: Option<Tensor> = None;
        if let Some((ids, stride)) = top_token_ids {
            t_top_ids = Some(i32_matrix(ids, total_q, topk_n, stride));
        }
        let mut t_sampled_top_logprobs: Option<Tensor> = None;
        if let Some((logprobs, stride)) = sampled_top_logprobs {
            t_sampled_top_logprobs = Some(f32_matrix_mut(logprobs, req_cnt, topk_n, stride));
        }
        let mut t_sampled_top_ids: Option<Tensor> = None;
        if let Some((ids, stride)) = sampled_top_token_ids {
            t_sampled_top_ids = Some(i32_matrix_mut(ids, req_cnt, topk_n, stride));
        }
        let mut t_verified_top_logprobs: Option<Tensor> = None;
        if let Some((logprobs, stride)) = verified_top_logprobs {
            t_verified_top_logprobs = Some(f32_matrix_mut(logprobs, total_q, topk_n, stride));
        }
        let mut t_verified_top_ids: Option<Tensor> = None;
        if let Some((ids, stride)) = verified_top_token_ids {
            t_verified_top_ids = Some(i32_matrix_mut(ids, total_q, topk_n, stride));
        }
        let mut t_accept_probs: Option<Tensor> = None;
        let mut t_confidence_pool: Option<Tensor> = None;
        let mut t_mtp_rows: Option<Tensor> = None;
        let mut t_emitted: Option<Tensor> = None;
        let mut t_stop_ids: Option<Tensor> = None;
        if has_confidence {
            t_accept_probs = accept_probs.map(f32_1d);
            t_confidence_pool = confidence_pool.map(f32_1d);
            t_mtp_rows = mtp_info_read_rows.map(i32_1d);
            t_emitted = emitted_stop_token.map(u8_1d_mut);
            if let Some((stop_ids, per_request)) = stop_token_ids {
                t_stop_ids = Some(i32_matrix(stop_ids, req_cnt, per_request, per_request));
            }
        }

        let mut args = ffi::FinalizeVerificationArgs {
            effective_accept: &t_accept,
            is_final_input: &t_final_input,
            effective_token_ids: &t_tokens,
            token_logprobs: &t_logprobs,
            sum_smaller_probs: t_sums
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            top_logprobs: t_top_logprobs
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            top_token_ids: t_top_ids
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            ftp: &t_ftp,
            seqlen_q: &t_seqlen,
            row_to_req: &t_rows,
            is_verify: &t_verify,
            accept_probs: t_accept_probs
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            confidence_pool: t_confidence_pool
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            mtp_info_read_rows: t_mtp_rows
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            stop_token_ids: t_stop_ids
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            last_valid_offset: &mut t_last_valid,
            num_generated_tokens: &mut t_generated,
            num_verified_tokens: &mut t_verified_counts,
            batch_confidence_error: &mut t_confidence_error,
            emitted_stop_token: t_emitted
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            sampled_token_ids: &mut t_sampled_ids,
            sampled_token_logprobs: &mut t_sampled_logprobs,
            sampled_sum_smaller_probs: t_sampled_sums
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            sampled_top_logprobs: t_sampled_top_logprobs
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            sampled_top_token_ids: t_sampled_top_ids
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            verified_token_ids: &mut t_verified_ids,
            verified_token_logprobs: &mut t_verified_logprobs,
            verified_sum_smaller_probs: t_verified_sums
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            verified_top_logprobs: t_verified_top_logprobs
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            verified_top_token_ids: t_verified_top_ids
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            num_steps,
            num_stop_tokens,
            flags,
        };
        // SAFETY: every pointer in `args` borrows a live descriptor for the whole
        // call; the shim reads the inputs and writes only the outputs.
        let code =
            unsafe { ffi::d41f_sampler_finalize_verification(&mut args, crate::stream::entry_or_refuse("d41f_sampler_finalize_verification")) };
        crate::status_result(code).map_err(|message| format!("finalize_verification: {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            flags,
            num_stop_tokens,
            topk_n,
            has_sum,
            has_confidence,
            last_valid_offset,
            num_generated_tokens,
            num_verified_tokens,
            batch_confidence_error,
            emitted_stop_token,
            sampled_token_ids,
            sampled_token_logprobs,
            sampled_sum_smaller_probs,
            sampled_top_logprobs,
            sampled_top_token_ids,
            verified_token_ids,
            verified_token_logprobs,
            verified_sum_smaller_probs,
            verified_top_logprobs,
            verified_top_token_ids,
        );
        Err("shim not built".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SENTINEL: f32 = -777.0;
    const NEG_INF: u32 = 0xFF80_0000;

    fn bits(value: f32) -> u32 {
        value.to_bits()
    }

    // ------------------------------------------------- prepare_verification_metadata ---

    #[test]
    fn prepare_metadata_fills_every_row_of_every_request() {
        let ftp = [0i32, 3, 4];
        let seqlen = [3i32, 1, 4];
        let mut row_to_req = [-1i32; 8];
        let mut local_step = [-1i32; 8];
        let mut is_verify = [9u8; 8];
        prepare_verification_metadata(
            &ftp,
            &seqlen,
            PrepareMetadataOutputs {
                row_to_req: &mut row_to_req,
                local_step: &mut local_step,
                is_verify: &mut is_verify,
            },
        )
        .expect("prepare metadata");
        assert_eq!(row_to_req, [0, 0, 0, 1, 2, 2, 2, 2]);
        assert_eq!(local_step, [0, 1, 2, 0, 0, 1, 2, 3]);
        // The last row of a request is the fresh one; everything else verifies.
        assert_eq!(is_verify, [1, 1, 0, 0, 1, 1, 1, 0]);
    }

    #[test]
    fn prepare_metadata_rejects_a_hole_and_writes_nothing() {
        let ftp = [0i32, 2, 4];
        let seqlen = [3i32, 1, 4];
        let mut row_to_req = [-1i32; 8];
        let mut local_step = [-1i32; 8];
        let mut is_verify = [9u8; 8];
        let error = prepare_verification_metadata(
            &ftp,
            &seqlen,
            PrepareMetadataOutputs {
                row_to_req: &mut row_to_req,
                local_step: &mut local_step,
                is_verify: &mut is_verify,
            },
        )
        .unwrap_err();
        assert!(error.contains("ftp[1]"), "{error}");
        assert_eq!(row_to_req, [-1i32; 8]);
        assert_eq!(local_step, [-1i32; 8]);
        assert_eq!(is_verify, [9u8; 8]);
    }

    #[test]
    fn prepare_metadata_rejects_a_length_sum_that_does_not_tile_total_q() {
        let ftp = [0i32, 3, 4];
        let seqlen = [3i32, 1, 3];
        let mut row_to_req = [-1i32; 8];
        let mut local_step = [-1i32; 8];
        let mut is_verify = [9u8; 8];
        let error = prepare_verification_metadata(
            &ftp,
            &seqlen,
            PrepareMetadataOutputs {
                row_to_req: &mut row_to_req,
                local_step: &mut local_step,
                is_verify: &mut is_verify,
            },
        )
        .unwrap_err();
        assert!(error.contains("sums to"), "{error}");
        assert_eq!(row_to_req, [-1i32; 8]);
        assert_eq!(local_step, [-1i32; 8]);
        assert_eq!(is_verify, [9u8; 8]);
    }

    // ------------------------------------------------------ expand_sampling_params ---

    #[test]
    fn expand_sampling_params_copies_every_field_and_hashes_the_step() {
        let temperatures = [1.5f32, 0.25];
        let top_ps = [0.9f32, 1.0];
        let top_ks = [5i32, -1];
        let positions = [7i32, 100];
        let seeds = [0x1122_3344_5566_7788u64, 0xDEAD_BEEF_CAFE_BABEu64];
        let row_to_req = [0i32, 1, 0, 1];
        let local_step = [0i32, 0, 1, 2];
        let mut temperatures_q = [SENTINEL; 4];
        let mut top_ps_q = [SENTINEL; 4];
        let mut top_ks_q = [-7i32; 4];
        let mut positions_q = [-7i32; 4];
        let mut seeds_q = [0u64; 4];
        expand_sampling_params(
            SamplingParamsPerRequest {
                temperatures: &temperatures,
                top_ps: &top_ps,
                top_ks: &top_ks,
                sample_positions: &positions,
                seq_seeds: &seeds,
            },
            &row_to_req,
            &local_step,
            SamplingParamsPerRow {
                temperatures: &mut temperatures_q,
                top_ps: &mut top_ps_q,
                top_ks: &mut top_ks_q,
                sample_positions: &mut positions_q,
                seq_seeds: &mut seeds_q,
            },
        )
        .expect("expand params");
        assert_eq!(bits(temperatures_q[0]), bits(1.5));
        assert_eq!(bits(temperatures_q[1]), bits(0.25));
        assert_eq!(bits(temperatures_q[2]), bits(1.5));
        assert_eq!(bits(temperatures_q[3]), bits(0.25));
        assert_eq!(bits(top_ps_q[0]), bits(0.9));
        assert_eq!(bits(top_ps_q[3]), bits(1.0));
        assert_eq!(top_ks_q, [5, -1, 5, -1]);
        // 7 + 0, 100 + 0, 7 + 1 * 10000019, 100 + 2 * 10000019.
        assert_eq!(positions_q, [7, 100, 10000026, 20000138]);
        assert_eq!(seeds_q, [seeds[0], seeds[1], seeds[0], seeds[1]]);
    }

    #[test]
    fn expand_sampling_params_wraps_the_position_hash_like_the_device() {
        // i32::MAX + 10000019 wraps to a negative position; the device wraps too.
        let temperatures = [1.0f32];
        let top_ps = [1.0f32];
        let top_ks = [-1i32];
        let positions = [i32::MAX];
        let seeds = [1u64];
        let row_to_req = [0i32];
        let local_step = [1i32];
        let mut temperatures_q = [SENTINEL; 1];
        let mut top_ps_q = [SENTINEL; 1];
        let mut top_ks_q = [0i32; 1];
        let mut positions_q = [0i32; 1];
        let mut seeds_q = [0u64; 1];
        expand_sampling_params(
            SamplingParamsPerRequest {
                temperatures: &temperatures,
                top_ps: &top_ps,
                top_ks: &top_ks,
                sample_positions: &positions,
                seq_seeds: &seeds,
            },
            &row_to_req,
            &local_step,
            SamplingParamsPerRow {
                temperatures: &mut temperatures_q,
                top_ps: &mut top_ps_q,
                top_ks: &mut top_ks_q,
                sample_positions: &mut positions_q,
                seq_seeds: &mut seeds_q,
            },
        )
        .expect("expand params");
        assert_eq!(positions_q, [i32::MAX.wrapping_add(DRAFT_POS_HASH_MUL)]);
        assert!(positions_q[0] < 0);
    }

    #[test]
    fn expand_sampling_params_rejects_an_out_of_range_row_and_writes_nothing() {
        let temperatures = [1.0f32, 2.0];
        let top_ps = [1.0f32, 1.0];
        let top_ks = [-1i32, -1];
        let positions = [0i32, 0];
        let seeds = [0u64, 0];
        let row_to_req = [0i32, 2];
        let local_step = [0i32, 0];
        let mut temperatures_q = [SENTINEL; 2];
        let mut top_ps_q = [SENTINEL; 2];
        let mut top_ks_q = [-7i32; 2];
        let mut positions_q = [-7i32; 2];
        let mut seeds_q = [0u64; 2];
        let error = expand_sampling_params(
            SamplingParamsPerRequest {
                temperatures: &temperatures,
                top_ps: &top_ps,
                top_ks: &top_ks,
                sample_positions: &positions,
                seq_seeds: &seeds,
            },
            &row_to_req,
            &local_step,
            SamplingParamsPerRow {
                temperatures: &mut temperatures_q,
                top_ps: &mut top_ps_q,
                top_ks: &mut top_ks_q,
                sample_positions: &mut positions_q,
                seq_seeds: &mut seeds_q,
            },
        )
        .unwrap_err();
        assert!(error.contains("row_to_req[1]"), "{error}");
        assert_eq!(bits(temperatures_q[0]), bits(SENTINEL));
        assert_eq!(top_ks_q, [-7i32; 2]);
        assert_eq!(positions_q, [-7i32; 2]);
        assert_eq!(seeds_q, [0u64; 2]);
    }

    // ---------------------------------------------------------------- map_lookup ---

    #[test]
    fn map_lookup_by_key_returns_the_matching_value_or_minus_inf() {
        // Row 0 matches at column 2; row 1 matches nothing; row 2 matches three
        // duplicate keys and must return the maximum, not the first or the last.
        const ROWS: usize = 3;
        const WIDTH: usize = 4;
        const STRIDE: usize = 8;
        let mut value = [SENTINEL; ROWS * STRIDE];
        let mut key = [0i32; ROWS * STRIDE];
        for row in 0..ROWS {
            for col in 0..WIDTH {
                value[row * STRIDE + col] = (row * 100 + col) as f32;
            }
        }
        key[0] = 10;
        key[1] = 20;
        key[2] = 30;
        key[3] = 40;
        key[STRIDE] = 90;
        key[STRIDE + 1] = 91;
        key[STRIDE + 2] = 92;
        key[STRIDE + 3] = 93;
        key[2 * STRIDE] = 5;
        key[2 * STRIDE + 1] = 5;
        key[2 * STRIDE + 2] = 5;
        key[2 * STRIDE + 3] = 7;
        value[2 * STRIDE] = 1.0;
        value[2 * STRIDE + 1] = 7.0;
        value[2 * STRIDE + 2] = 3.0;
        let query = [30i32, 99, 5];
        let mut out = [SENTINEL; ROWS];
        map_lookup_by_key(
            &value, STRIDE, &key, STRIDE, ROWS, WIDTH, &query, 1, &mut out, 1,
        )
        .expect("by_key");
        assert_eq!(bits(out[0]), bits(2.0));
        assert_eq!(bits(out[1]), NEG_INF, "no match is -inf");
        assert_eq!(bits(out[2]), bits(7.0), "duplicate keys resolve to the max");
    }

    #[test]
    fn map_lookup_by_index_selects_the_column_or_the_out_of_bounds_filler() {
        const ROWS: usize = 4;
        const WIDTH: usize = 4;
        const STRIDE: usize = 6;
        let mut value = [SENTINEL; ROWS * STRIDE];
        for row in 0..ROWS {
            for col in 0..WIDTH {
                value[row * STRIDE + col] = (row * 10 + col) as f32;
            }
        }
        let query = [0i32, 3, -1, 4];
        let mut out = [SENTINEL; ROWS];
        map_lookup_by_index_f32(&value, STRIDE, ROWS, WIDTH, &query, 1, &mut out, 1)
            .expect("by_index f32");
        assert_eq!(bits(out[0]), bits(0.0));
        assert_eq!(bits(out[1]), bits(13.0));
        assert_eq!(bits(out[2]), NEG_INF, "a negative index is out of bounds");
        assert_eq!(bits(out[3]), NEG_INF, "an index at the width is out of bounds");

        let int_value = [7i32, 8, 9, 10, 11, 12];
        let int_query = [2i32, -1];
        let mut int_out = [-7i32; 2];
        map_lookup_by_index_i32(&int_value, 3, 2, 3, &int_query, 1, &mut int_out, 1)
            .expect("by_index i32");
        assert_eq!(int_out, [9, -1], "the integer out-of-bounds filler is -1");
    }

    #[test]
    fn map_lookup_rejects_a_factory_width_above_the_upstream_cap_and_writes_nothing() {
        // force_topk is a factory argument; upstream caps it at 16384. The Rust
        // side accepts the value, the shim must reject it before writing.
        const WIDTH: usize = 16385;
        let value = [1.0f32; WIDTH];
        let query = [0i32];
        let mut out = [SENTINEL; 1];
        let error = map_lookup_by_index_f32(&value, WIDTH, 1, WIDTH, &query, 1, &mut out, 1)
            .unwrap_err();
        assert!(error.contains("force_topk"), "{error}");
        assert_eq!(bits(out[0]), bits(SENTINEL));
    }

    // --------------------------------------------------------- remap_draft_topk ---

    #[test]
    fn remap_draft_topk_aligns_every_column_of_every_row() {
        const TOPK: usize = 4;
        const VOCAB: usize = 8;
        let draft_index = [5i32, 2, 7, 1, 0, 1, 2, 3];
        let draft_logprobs = [-0.5f32, -1.5, -2.5, -3.5, -10.0, -11.0, -12.0, -13.0];
        let pool_ids = [2i32, 6];
        let target = [7i32, 2, 0, 3, 3, 6, 0, 1];
        let read_rows = [0i32, 1];
        let mut aligned = [SENTINEL; 2 * TOPK];
        let mut local_ids = [-7i32; 2];
        let mut identities = [-7i32; 2];
        remap_draft_topk(
            RemapDraftTopkInputs {
                draft_topk_index: &draft_index,
                draft_topk_logprobs: &draft_logprobs,
                draft_token_ids_pool: &pool_ids,
                target_topk_index: &target,
                target_stride: TOPK,
                read_rows: &read_rows,
                force_topk: TOPK,
                vocab_size: VOCAB,
            },
            RemapDraftTopkOutputs {
                aligned_logprobs: &mut aligned,
                aligned_stride: TOPK,
                draft_local_ids: &mut local_ids,
                identity_rows: &mut identities,
            },
        )
        .expect("remap");
        // Row 0: 7 -> -2.5, 2 -> -1.5, 0 and 3 are not in the draft row.
        assert_eq!(bits(aligned[0]), bits(-2.5));
        assert_eq!(bits(aligned[1]), bits(-1.5));
        assert_eq!(bits(aligned[2]), NEG_INF);
        assert_eq!(bits(aligned[3]), NEG_INF);
        // Row 1: 3 -> -13.0, 6 is not in the draft row, 0 -> -10.0, 1 -> -11.0.
        assert_eq!(bits(aligned[4]), bits(-13.0));
        assert_eq!(bits(aligned[5]), NEG_INF);
        assert_eq!(bits(aligned[6]), bits(-10.0));
        assert_eq!(bits(aligned[7]), bits(-11.0));
        // The draft token ids (2 and 6) sit at column 1 of their target rows.
        assert_eq!(local_ids, [1, 1]);
        assert_eq!(identities, [0, 1]);
    }

    #[test]
    fn remap_draft_topk_keeps_the_lowest_duplicate_draft_column() {
        // The draft row repeats index 5 with four different values; the port must
        // keep the lowest column (upstream races, the reference does not resolve).
        let draft_index = [5i32, 5, 5, 5];
        let draft_logprobs = [-1.0f32, -2.0, -3.0, -4.0];
        let pool_ids = [9i32];
        let target = [5i32, 0, 0, 0];
        let read_rows = [0i32];
        let mut aligned = [SENTINEL; 4];
        let mut local_ids = [-7i32; 1];
        let mut identities = [-7i32; 1];
        remap_draft_topk(
            RemapDraftTopkInputs {
                draft_topk_index: &draft_index,
                draft_topk_logprobs: &draft_logprobs,
                draft_token_ids_pool: &pool_ids,
                target_topk_index: &target,
                target_stride: 4,
                read_rows: &read_rows,
                force_topk: 4,
                vocab_size: 8,
            },
            RemapDraftTopkOutputs {
                aligned_logprobs: &mut aligned,
                aligned_stride: 4,
                draft_local_ids: &mut local_ids,
                identity_rows: &mut identities,
            },
        )
        .expect("remap");
        assert_eq!(bits(aligned[0]), bits(-1.0), "the lowest draft column wins");
        assert_eq!(bits(aligned[1]), NEG_INF);
        assert_eq!(
            local_ids, [-1],
            "the draft token id 9 matches no target column"
        );
        assert_eq!(identities, [0]);
    }

    #[test]
    fn remap_draft_topk_rejects_an_index_outside_the_vocabulary_and_writes_nothing() {
        let draft_index = [5i32, 2, 7, 1];
        let draft_logprobs = [-0.5f32, -1.5, -2.5, -3.5];
        let pool_ids = [2i32];
        let target = [7i32, 2, 8, 3]; // 8 == vocab_size: upstream never gathers it
        let read_rows = [0i32];
        let mut aligned = [SENTINEL; 4];
        let mut local_ids = [-7i32; 1];
        let mut identities = [-7i32; 1];
        let error = remap_draft_topk(
            RemapDraftTopkInputs {
                draft_topk_index: &draft_index,
                draft_topk_logprobs: &draft_logprobs,
                draft_token_ids_pool: &pool_ids,
                target_topk_index: &target,
                target_stride: 4,
                read_rows: &read_rows,
                force_topk: 4,
                vocab_size: 8,
            },
            RemapDraftTopkOutputs {
                aligned_logprobs: &mut aligned,
                aligned_stride: 4,
                draft_local_ids: &mut local_ids,
                identity_rows: &mut identities,
            },
        )
        .unwrap_err();
        assert!(error.contains("target_topk_index"), "{error}");
        assert_eq!(bits(aligned[0]), bits(SENTINEL));
        assert_eq!(local_ids, [-7i32]);
        assert_eq!(identities, [-7i32]);
    }

    // ------------------------------------------------------- get_accept_result ---

    fn accept_inputs<'a>(
        raw_accept: &'a [u8],
        candidate_token_ids: &'a [i32],
        is_verify: &'a [u8],
        ftp: &'a [i32],
        row_to_req: &'a [i32],
    ) -> AcceptResultInputs<'a> {
        AcceptResultInputs {
            raw_accept,
            golden: None,
            draft_token_ids_pool: None,
            read_rows: None,
            candidate_token_ids,
            is_verify,
            ftp,
            row_to_req,
        }
    }

    #[test]
    fn accept_result_walks_the_accepted_prefix_of_every_row() {
        let raw_accept = [1u8, 0, 1, 1];
        let candidates = [100i32, 101, 102, 103];
        let is_verify = [1u8, 1, 1, 0];
        let ftp = [0i32];
        let row_to_req = [0i32, 0, 0, 0];
        let mut tokens = [-7i32; 4];
        let mut accept = [9u8; 4];
        let mut is_final = [9u8; 4];
        get_accept_result(
            accept_inputs(&raw_accept, &candidates, &is_verify, &ftp, &row_to_req),
            AcceptResultOutputs {
                token_ids: &mut tokens,
                accept: &mut accept,
                is_final: &mut is_final,
            },
        )
        .expect("accept result");
        assert_eq!(tokens, [100, 101, 102, 103]);
        // Row 1 is the first rejection: not accepted, and it is the final row.
        // Rows 2 and 3 sit behind the break, so they are neither.
        assert_eq!(accept, [1, 0, 0, 0]);
        assert_eq!(is_final, [0, 1, 0, 0]);
    }

    #[test]
    fn accept_result_reaches_the_fresh_row_when_every_draft_is_accepted() {
        let raw_accept = [1u8, 1, 1];
        let candidates = [10i32, 11, 12];
        let is_verify = [1u8, 1, 0];
        let ftp = [0i32];
        let row_to_req = [0i32, 0, 0];
        let mut tokens = [-7i32; 3];
        let mut accept = [9u8; 3];
        let mut is_final = [9u8; 3];
        get_accept_result(
            accept_inputs(&raw_accept, &candidates, &is_verify, &ftp, &row_to_req),
            AcceptResultOutputs {
                token_ids: &mut tokens,
                accept: &mut accept,
                is_final: &mut is_final,
            },
        )
        .expect("accept result");
        assert_eq!(tokens, [10, 11, 12]);
        assert_eq!(accept, [1, 1, 0], "the fresh row is never accepted");
        assert_eq!(is_final, [0, 0, 1], "the fresh row is the final row");
    }

    #[test]
    fn accept_result_applies_the_golden_override() {
        let raw_accept = [1u8, 0, 1, 1];
        let golden = [-1i32, 9, -1, -1];
        let pool = [5i32, 9];
        let read_rows = [0i32, 1, 0, 1];
        let candidates = [100i32, 101, 102, 103];
        let is_verify = [1u8, 1, 1, 0];
        let ftp = [0i32];
        let row_to_req = [0i32, 0, 0, 0];
        let mut tokens = [-7i32; 4];
        let mut accept = [9u8; 4];
        let mut is_final = [9u8; 4];
        get_accept_result(
            AcceptResultInputs {
                raw_accept: &raw_accept,
                golden: Some(&golden),
                draft_token_ids_pool: Some(&pool),
                read_rows: Some(&read_rows),
                candidate_token_ids: &candidates,
                is_verify: &is_verify,
                ftp: &ftp,
                row_to_req: &row_to_req,
            },
            AcceptResultOutputs {
                token_ids: &mut tokens,
                accept: &mut accept,
                is_final: &mut is_final,
            },
        )
        .expect("accept result");
        // golden[1] = 9 overrides raw_accept[1] = 0: it equals pool[read_rows[1]].
        assert_eq!(tokens, [100, 9, 102, 103]);
        assert_eq!(accept, [1, 1, 1, 0]);
        assert_eq!(is_final, [0, 0, 0, 1]);
    }

    #[test]
    fn accept_result_rejects_rows_before_their_request_and_writes_nothing() {
        let raw_accept = [1u8, 1];
        let candidates = [1i32, 2];
        let is_verify = [1u8, 1];
        let ftp = [1i32];
        let row_to_req = [0i32, 0];
        let mut tokens = [-7i32; 2];
        let mut accept = [9u8; 2];
        let mut is_final = [9u8; 2];
        let error = get_accept_result(
            accept_inputs(&raw_accept, &candidates, &is_verify, &ftp, &row_to_req),
            AcceptResultOutputs {
                token_ids: &mut tokens,
                accept: &mut accept,
                is_final: &mut is_final,
            },
        )
        .unwrap_err();
        assert!(error.contains("precedes"), "{error}");
        assert_eq!(tokens, [-7i32; 2]);
        assert_eq!(accept, [9u8; 2]);
        assert_eq!(is_final, [9u8; 2]);
    }

    // --------------------------------------------------- finalize_verification ---

    struct FinalizeFixture {
        row_to_req: Vec<i32>,
        is_verify: Vec<u8>,
        effective_accept: Vec<u8>,
        is_final: Vec<u8>,
        effective_token_ids: Vec<i32>,
        token_logprobs: Vec<f32>,
        sums: Vec<f32>,
        ftp: Vec<i32>,
        seqlen_q: Vec<i32>,
        accept_probs: Vec<f32>,
        confidence_pool: Vec<f32>,
        mtp_rows: Vec<i32>,
        top_logprobs: Vec<f32>,
        top_ids: Vec<i32>,
        stop_ids: Vec<i32>,
    }

    fn finalize_fixture() -> FinalizeFixture {
        FinalizeFixture {
            row_to_req: vec![0, 0, 0, 1, 1, 1],
            is_verify: vec![1, 1, 0, 1, 1, 0],
            effective_accept: vec![1, 1, 1, 1, 0, 1],
            is_final: vec![0, 0, 1, 0, 1, 0],
            effective_token_ids: vec![10, 11, 12, 20, 21, 22],
            token_logprobs: vec![-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
            sums: vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
            ftp: vec![0, 3],
            seqlen_q: vec![3, 3],
            accept_probs: vec![1.0, 0.5, 1.0, 0.25, 0.0, 1.0],
            confidence_pool: vec![1.0, 0.5, 1.0, 1.0, 0.5, 1.0],
            mtp_rows: vec![0, 1, 2, 3, 4, 5],
            // Top-k rows are padded to a stride of 3.
            top_logprobs: vec![
                -1.0, -2.0, 0.0, //
                -2.0, -3.0, 0.0, //
                -3.0, -4.0, 0.0, //
                -4.0, -5.0, 0.0, //
                -5.0, -6.0, 0.0, //
                -6.0, -7.0, 0.0,
            ],
            top_ids: vec![
                0, 1, 0, //
                10, 11, 0, //
                20, 21, 0, //
                30, 31, 0, //
                40, 41, 0, //
                50, 51, 0,
            ],
            stop_ids: vec![12, 99, 21, -1],
        }
    }

    #[test]
    fn finalize_verification_fills_every_output_of_every_row() {
        let f = finalize_fixture();
        let mut last_valid = [-7i32; 2];
        let mut generated = [-7i32; 2];
        let mut verified_counts = [-7i32; 2];
        let mut confidence_error = [SENTINEL; 1];
        let mut emitted = [9u8; 2];
        let mut sampled_ids = [-7i32; 2];
        let mut sampled_logprobs = [SENTINEL; 2];
        let mut sampled_sums = [SENTINEL; 2];
        let mut sampled_top_logprobs = [SENTINEL; 4];
        let mut sampled_top_ids = [-7i32; 4];
        let mut verified_ids = [-7i32; 6];
        let mut verified_logprobs = [SENTINEL; 6];
        let mut verified_sums = [SENTINEL; 6];
        // 6 rows x a stride of 2.
        let mut verified_top_logprobs = [SENTINEL; 12];
        let mut verified_top_ids = [-7i32; 12];
        finalize_verification(
            FinalizeVerificationInputs {
                effective_accept: &f.effective_accept,
                is_final: &f.is_final,
                effective_token_ids: &f.effective_token_ids,
                token_logprobs: &f.token_logprobs,
                sum_smaller_probs: Some(&f.sums),
                top_logprobs: Some((&f.top_logprobs, 3)),
                top_token_ids: Some((&f.top_ids, 3)),
                ftp: &f.ftp,
                seqlen_q: &f.seqlen_q,
                row_to_req: &f.row_to_req,
                is_verify: &f.is_verify,
                accept_probs: Some(&f.accept_probs),
                confidence_pool: Some(&f.confidence_pool),
                mtp_info_read_rows: Some(&f.mtp_rows),
                stop_token_ids: Some((&f.stop_ids, 2)),
                topk_n: 2,
                num_steps: 2,
            },
            FinalizeVerificationOutputs {
                last_valid_offset: &mut last_valid,
                num_generated_tokens: &mut generated,
                num_verified_tokens: &mut verified_counts,
                batch_confidence_error: &mut confidence_error,
                emitted_stop_token: Some(&mut emitted),
                sampled_token_ids: &mut sampled_ids,
                sampled_token_logprobs: &mut sampled_logprobs,
                sampled_sum_smaller_probs: Some(&mut sampled_sums),
                sampled_top_logprobs: Some((&mut sampled_top_logprobs, 2)),
                sampled_top_token_ids: Some((&mut sampled_top_ids, 2)),
                verified_token_ids: &mut verified_ids,
                verified_token_logprobs: &mut verified_logprobs,
                verified_sum_smaller_probs: Some(&mut verified_sums),
                verified_top_logprobs: Some((&mut verified_top_logprobs, 2)),
                verified_top_token_ids: Some((&mut verified_top_ids, 2)),
            },
        )
        .expect("finalize");

        // Verified payload: accepted rows keep their token/logprob/mass, the
        // rejected row 4 is masked to -1 / 0 / 0.
        assert_eq!(verified_ids, [10, 11, 12, 20, -1, 22]);
        assert_eq!(bits(verified_logprobs[0]), bits(-0.1));
        assert_eq!(bits(verified_logprobs[3]), bits(-0.4));
        assert_eq!(bits(verified_logprobs[4]), bits(0.0));
        assert_eq!(bits(verified_logprobs[5]), bits(-0.6));
        assert_eq!(bits(verified_sums[0]), bits(0.25));
        assert_eq!(bits(verified_sums[4]), bits(0.0));
        assert_eq!(bits(verified_sums[5]), bits(1.5));

        // Step counters: accepted rows at step 0 are rows 0 and 3, at step 1 row
        // 1; row 5's step 2 is past num_steps and is dropped, not clamped.
        assert_eq!(generated, [2, 1]);
        // Verified rows: rows 0 and 3 at step 0, rows 1 and 4 at step 1.
        assert_eq!(verified_counts, [2, 2]);

        // Requests: req 0 final at row 2 (step 2), req 1 final at row 4 (step 1).
        assert_eq!(last_valid, [2, 1]);
        assert_eq!(sampled_ids, [12, 21]);
        assert_eq!(bits(sampled_logprobs[0]), bits(-0.3));
        assert_eq!(bits(sampled_logprobs[1]), bits(-0.5));
        assert_eq!(bits(sampled_sums[0]), bits(0.75));
        assert_eq!(bits(sampled_sums[1]), bits(1.25));

        // Rows 12 and 21 match a stop id; the -1 slot never matches.
        assert_eq!(emitted, [1, 1]);

        // Confidence addends: row 0 |1-1|, row 1 |0.5-0.5|, row 3 |0.25-1|,
        // row 4 |0-0.5| -> 0.75 + 0.5 = 1.25, exactly representable.
        assert_eq!(bits(confidence_error[0]), bits(1.25));

        // Top-k: accepted rows publish their logprob/id; the rejected-but-final
        // row 4 publishes zeros to the verified payload and its own values to the
        // request payload.
        assert_eq!(
            verified_top_ids,
            [0, 1, 10, 11, 20, 21, 30, 31, 0, 0, 50, 51]
        );
        assert_eq!(bits(verified_top_logprobs[0]), bits(-1.0));
        assert_eq!(bits(verified_top_logprobs[8]), bits(0.0), "row 4 is masked");
        assert_eq!(bits(verified_top_logprobs[9]), bits(0.0), "row 4 is masked");
        assert_eq!(bits(verified_top_logprobs[10]), bits(-6.0));
        // sampled_top row 0 is row 2's payload, row 1 is row 4's payload.
        assert_eq!(bits(sampled_top_logprobs[0]), bits(-3.0));
        assert_eq!(bits(sampled_top_logprobs[1]), bits(-4.0));
        assert_eq!(bits(sampled_top_logprobs[2]), bits(-5.0));
        assert_eq!(bits(sampled_top_logprobs[3]), bits(-6.0));
        assert_eq!(sampled_top_ids, [20, 21, 40, 41]);
    }

    #[test]
    fn finalize_verification_without_the_optional_payloads_still_writes_the_core() {
        let f = finalize_fixture();
        let mut last_valid = [-7i32; 2];
        let mut generated = [-7i32; 2];
        let mut verified_counts = [-7i32; 2];
        let mut confidence_error = [SENTINEL; 1];
        let mut sampled_ids = [-7i32; 2];
        let mut sampled_logprobs = [SENTINEL; 2];
        let mut verified_ids = [-7i32; 6];
        let mut verified_logprobs = [SENTINEL; 6];
        finalize_verification(
            FinalizeVerificationInputs {
                effective_accept: &f.effective_accept,
                is_final: &f.is_final,
                effective_token_ids: &f.effective_token_ids,
                token_logprobs: &f.token_logprobs,
                sum_smaller_probs: None,
                top_logprobs: None,
                top_token_ids: None,
                ftp: &f.ftp,
                seqlen_q: &f.seqlen_q,
                row_to_req: &f.row_to_req,
                is_verify: &f.is_verify,
                accept_probs: None,
                confidence_pool: None,
                mtp_info_read_rows: None,
                stop_token_ids: None,
                topk_n: 0,
                num_steps: 2,
            },
            FinalizeVerificationOutputs {
                last_valid_offset: &mut last_valid,
                num_generated_tokens: &mut generated,
                num_verified_tokens: &mut verified_counts,
                batch_confidence_error: &mut confidence_error,
                emitted_stop_token: None,
                sampled_token_ids: &mut sampled_ids,
                sampled_token_logprobs: &mut sampled_logprobs,
                sampled_sum_smaller_probs: None,
                sampled_top_logprobs: None,
                sampled_top_token_ids: None,
                verified_token_ids: &mut verified_ids,
                verified_token_logprobs: &mut verified_logprobs,
                verified_sum_smaller_probs: None,
                verified_top_logprobs: None,
                verified_top_token_ids: None,
            },
        )
        .expect("finalize");
        assert_eq!(verified_ids, [10, 11, 12, 20, -1, 22]);
        assert_eq!(generated, [2, 1]);
        assert_eq!(verified_counts, [2, 2]);
        assert_eq!(last_valid, [2, 1]);
        assert_eq!(sampled_ids, [12, 21]);
        assert_eq!(bits(confidence_error[0]), bits(0.0), "no confidence inputs");
    }

    #[test]
    fn finalize_verification_leaves_requests_without_a_final_row_untouched() {
        // No is_final row for request 1: the kernel never writes its slot, so the
        // port must leave the caller's bytes alone.
        let f = finalize_fixture();
        let is_final = [0u8, 0, 1, 0, 0, 0];
        let mut last_valid = [-7i32; 2];
        let mut generated = [-7i32; 2];
        let mut verified_counts = [-7i32; 2];
        let mut confidence_error = [SENTINEL; 1];
        let mut sampled_ids = [-7i32; 2];
        let mut sampled_logprobs = [SENTINEL; 2];
        let mut verified_ids = [-7i32; 6];
        let mut verified_logprobs = [SENTINEL; 6];
        finalize_verification(
            FinalizeVerificationInputs {
                effective_accept: &f.effective_accept,
                is_final: &is_final,
                effective_token_ids: &f.effective_token_ids,
                token_logprobs: &f.token_logprobs,
                sum_smaller_probs: None,
                top_logprobs: None,
                top_token_ids: None,
                ftp: &f.ftp,
                seqlen_q: &f.seqlen_q,
                row_to_req: &f.row_to_req,
                is_verify: &f.is_verify,
                accept_probs: None,
                confidence_pool: None,
                mtp_info_read_rows: None,
                stop_token_ids: None,
                topk_n: 0,
                num_steps: 2,
            },
            FinalizeVerificationOutputs {
                last_valid_offset: &mut last_valid,
                num_generated_tokens: &mut generated,
                num_verified_tokens: &mut verified_counts,
                batch_confidence_error: &mut confidence_error,
                emitted_stop_token: None,
                sampled_token_ids: &mut sampled_ids,
                sampled_token_logprobs: &mut sampled_logprobs,
                sampled_sum_smaller_probs: None,
                sampled_top_logprobs: None,
                sampled_top_token_ids: None,
                verified_token_ids: &mut verified_ids,
                verified_token_logprobs: &mut verified_logprobs,
                verified_sum_smaller_probs: None,
                verified_top_logprobs: None,
                verified_top_token_ids: None,
            },
        )
        .expect("finalize");
        assert_eq!(last_valid, [2, -7], "request 1 keeps the sentinel");
        assert_eq!(sampled_ids, [12, -7]);
        assert_eq!(bits(sampled_logprobs[1]), bits(SENTINEL));
        // The verified payload and the counters are still complete.
        assert_eq!(verified_ids, [10, 11, 12, 20, -1, 22]);
        assert_eq!(generated, [2, 1]);
        assert_eq!(verified_counts, [2, 2]);
    }

    #[test]
    fn finalize_verification_rejects_num_steps_zero_and_writes_nothing() {
        let f = finalize_fixture();
        let mut last_valid = [-7i32; 2];
        let mut sampled_ids = [-7i32; 2];
        let mut sampled_logprobs = [SENTINEL; 2];
        let mut verified_ids = [-7i32; 6];
        let mut verified_logprobs = [SENTINEL; 6];
        let mut confidence_error = [SENTINEL; 1];
        let error = finalize_verification(
            FinalizeVerificationInputs {
                effective_accept: &f.effective_accept,
                is_final: &f.is_final,
                effective_token_ids: &f.effective_token_ids,
                token_logprobs: &f.token_logprobs,
                sum_smaller_probs: None,
                top_logprobs: None,
                top_token_ids: None,
                ftp: &f.ftp,
                seqlen_q: &f.seqlen_q,
                row_to_req: &f.row_to_req,
                is_verify: &f.is_verify,
                accept_probs: None,
                confidence_pool: None,
                mtp_info_read_rows: None,
                stop_token_ids: None,
                topk_n: 0,
                num_steps: 0,
            },
            FinalizeVerificationOutputs {
                last_valid_offset: &mut last_valid,
                num_generated_tokens: &mut [],
                num_verified_tokens: &mut [],
                batch_confidence_error: &mut confidence_error,
                emitted_stop_token: None,
                sampled_token_ids: &mut sampled_ids,
                sampled_token_logprobs: &mut sampled_logprobs,
                sampled_sum_smaller_probs: None,
                sampled_top_logprobs: None,
                sampled_top_token_ids: None,
                verified_token_ids: &mut verified_ids,
                verified_token_logprobs: &mut verified_logprobs,
                verified_sum_smaller_probs: None,
                verified_top_logprobs: None,
                verified_top_token_ids: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("num_steps"), "{error}");
        assert_eq!(last_valid, [-7i32; 2]);
        assert_eq!(sampled_ids, [-7i32; 2]);
        assert_eq!(bits(sampled_logprobs[0]), bits(SENTINEL));
        assert_eq!(verified_ids, [-7i32; 6]);
        assert_eq!(bits(confidence_error[0]), bits(SENTINEL));
    }

    #[test]
    fn finalize_verification_rejects_a_half_present_topk_group_and_writes_nothing() {
        let f = finalize_fixture();
        let mut last_valid = [-7i32; 2];
        let mut generated = [-7i32; 2];
        let mut verified_counts = [-7i32; 2];
        let mut confidence_error = [SENTINEL; 1];
        let mut sampled_ids = [-7i32; 2];
        let mut sampled_logprobs = [SENTINEL; 2];
        let mut verified_ids = [-7i32; 6];
        let mut verified_logprobs = [SENTINEL; 6];
        let error = finalize_verification(
            FinalizeVerificationInputs {
                effective_accept: &f.effective_accept,
                is_final: &f.is_final,
                effective_token_ids: &f.effective_token_ids,
                token_logprobs: &f.token_logprobs,
                sum_smaller_probs: None,
                top_logprobs: Some((&f.top_logprobs, 3)),
                top_token_ids: Some((&f.top_ids, 3)),
                ftp: &f.ftp,
                seqlen_q: &f.seqlen_q,
                row_to_req: &f.row_to_req,
                is_verify: &f.is_verify,
                accept_probs: None,
                confidence_pool: None,
                mtp_info_read_rows: None,
                stop_token_ids: None,
                topk_n: 2,
                num_steps: 2,
            },
            FinalizeVerificationOutputs {
                last_valid_offset: &mut last_valid,
                num_generated_tokens: &mut generated,
                num_verified_tokens: &mut verified_counts,
                batch_confidence_error: &mut confidence_error,
                emitted_stop_token: None,
                sampled_token_ids: &mut sampled_ids,
                sampled_token_logprobs: &mut sampled_logprobs,
                sampled_sum_smaller_probs: None,
                sampled_top_logprobs: None,
                sampled_top_token_ids: None,
                verified_token_ids: &mut verified_ids,
                verified_token_logprobs: &mut verified_logprobs,
                verified_sum_smaller_probs: None,
                verified_top_logprobs: None,
                verified_top_token_ids: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("top-k outputs"), "{error}");
        assert_eq!(last_valid, [-7i32; 2]);
        assert_eq!(generated, [-7i32; 2]);
        assert_eq!(verified_ids, [-7i32; 6]);
    }

    #[test]
    fn finalize_verification_rejects_a_non_boolean_mask_and_writes_nothing() {
        let f = finalize_fixture();
        let mut effective_accept = f.effective_accept.clone();
        effective_accept[2] = 2;
        let mut last_valid = [-7i32; 2];
        let mut generated = [-7i32; 2];
        let mut verified_counts = [-7i32; 2];
        let mut confidence_error = [SENTINEL; 1];
        let mut sampled_ids = [-7i32; 2];
        let mut sampled_logprobs = [SENTINEL; 2];
        let mut verified_ids = [-7i32; 6];
        let mut verified_logprobs = [SENTINEL; 6];
        let error = finalize_verification(
            FinalizeVerificationInputs {
                effective_accept: &effective_accept,
                is_final: &f.is_final,
                effective_token_ids: &f.effective_token_ids,
                token_logprobs: &f.token_logprobs,
                sum_smaller_probs: None,
                top_logprobs: None,
                top_token_ids: None,
                ftp: &f.ftp,
                seqlen_q: &f.seqlen_q,
                row_to_req: &f.row_to_req,
                is_verify: &f.is_verify,
                accept_probs: None,
                confidence_pool: None,
                mtp_info_read_rows: None,
                stop_token_ids: None,
                topk_n: 0,
                num_steps: 2,
            },
            FinalizeVerificationOutputs {
                last_valid_offset: &mut last_valid,
                num_generated_tokens: &mut generated,
                num_verified_tokens: &mut verified_counts,
                batch_confidence_error: &mut confidence_error,
                emitted_stop_token: None,
                sampled_token_ids: &mut sampled_ids,
                sampled_token_logprobs: &mut sampled_logprobs,
                sampled_sum_smaller_probs: None,
                sampled_top_logprobs: None,
                sampled_top_token_ids: None,
                verified_token_ids: &mut verified_ids,
                verified_token_logprobs: &mut verified_logprobs,
                verified_sum_smaller_probs: None,
                verified_top_logprobs: None,
                verified_top_token_ids: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("expected 0 or 1"), "{error}");
        assert_eq!(last_valid, [-7i32; 2]);
        assert_eq!(generated, [-7i32; 2]);
        assert_eq!(bits(sampled_logprobs[0]), bits(SENTINEL));
        assert_eq!(verified_ids, [-7i32; 6]);
    }

    #[test]
    fn finalize_verification_rejects_stop_tokens_without_a_width() {
        let f = finalize_fixture();
        let mut last_valid = [-7i32; 2];
        let mut generated = [-7i32; 2];
        let mut verified_counts = [-7i32; 2];
        let mut confidence_error = [SENTINEL; 1];
        let mut sampled_ids = [-7i32; 2];
        let mut sampled_logprobs = [SENTINEL; 2];
        let mut verified_ids = [-7i32; 6];
        let mut verified_logprobs = [SENTINEL; 6];
        let mut emitted = [9u8; 2];
        let error = finalize_verification(
            FinalizeVerificationInputs {
                effective_accept: &f.effective_accept,
                is_final: &f.is_final,
                effective_token_ids: &f.effective_token_ids,
                token_logprobs: &f.token_logprobs,
                sum_smaller_probs: None,
                top_logprobs: None,
                top_token_ids: None,
                ftp: &f.ftp,
                seqlen_q: &f.seqlen_q,
                row_to_req: &f.row_to_req,
                is_verify: &f.is_verify,
                accept_probs: Some(&f.accept_probs),
                confidence_pool: Some(&f.confidence_pool),
                mtp_info_read_rows: Some(&f.mtp_rows),
                stop_token_ids: Some((&[], 0)),
                topk_n: 0,
                num_steps: 2,
            },
            FinalizeVerificationOutputs {
                last_valid_offset: &mut last_valid,
                num_generated_tokens: &mut generated,
                num_verified_tokens: &mut verified_counts,
                batch_confidence_error: &mut confidence_error,
                emitted_stop_token: Some(&mut emitted),
                sampled_token_ids: &mut sampled_ids,
                sampled_token_logprobs: &mut sampled_logprobs,
                sampled_sum_smaller_probs: None,
                sampled_top_logprobs: None,
                sampled_top_token_ids: None,
                verified_token_ids: &mut verified_ids,
                verified_token_logprobs: &mut verified_logprobs,
                verified_sum_smaller_probs: None,
                verified_top_logprobs: None,
                verified_top_token_ids: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("stop_token_ids"), "{error}");
        assert_eq!(emitted, [9u8; 2]);
        assert_eq!(last_valid, [-7i32; 2]);
        assert_eq!(generated, [-7i32; 2]);
    }
}

/// Sentinels the fixtures start from (`-7` for the payload, `9` for the u8 masks),
/// so "the kernel wrote nothing" is observable on both sides.
#[cfg(test)]
const SENTINEL_I32: i32 = -7;
#[cfg(test)]
const SENTINEL_F32: f32 = -7.0;

// ---------------------------------------------------------------------------
// Byte comparator shared by the oracle unit tests and the CUDA parity tests
// ---------------------------------------------------------------------------

/// Compares two result byte images and reports the first difference as
/// `"<role>: byte <offset> differs: got 0x.. want 0x.."`.
///
/// The parity tests compare whole output buffers by their byte image: every
/// output of this group is either an integer/mask or a bitwise copy of an f32
/// input (header §EXACT), so a tolerance would hide exactly the kind of rounding
/// the group promises not to do. The one order-dependent scalar,
/// `batch_confidence_error`, is fed addends whose sum is exact in f32 rather than
/// being compared with a tolerance.
#[cfg(test)]
fn first_byte_mismatch(role: &str, got: &[u8], want: &[u8]) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!(
            "{role}: length {} differs from {role} expectation {}",
            got.len(),
            want.len()
        ));
    }
    for (offset, (got_byte, want_byte)) in got.iter().zip(want.iter()).enumerate() {
        if got_byte != want_byte {
            return Some(format!(
                "{role}: byte {offset} differs: got 0x{got_byte:02x} want 0x{want_byte:02x}"
            ));
        }
    }
    None
}

/// Byte image of a typed slice, for the byte-exact comparison. Every output of this
/// group is an integer/mask or a bitwise copy of an f32 input, so comparing the
/// bytes is the contract, not an approximation.
#[cfg(test)]
fn image<T: Copy>(values: &[T]) -> Vec<u8> {
    let bytes = core::mem::size_of_val(values);
    let mut out = vec![0u8; bytes];
    unsafe {
        core::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), out.as_mut_ptr(), bytes);
    }
    out
}

/// Panics with the first differing byte, so a parity failure names the buffer.
#[cfg(test)]
fn assert_same_bytes(role: &str, got: &[u8], want: &[u8]) {
    if let Some(message) = first_byte_mismatch(role, got, want) {
        panic!("{message}");
    }
}

#[cfg(test)]
mod comparator_tests {
    use super::first_byte_mismatch;

    /// Non-GPU guard for the comparator itself: a single mutated element has to be
    /// reported, with its offset. Without this a "byte exact" claim could be an
    /// artefact of a comparator that never looks at the bytes.
    #[test]
    fn comparator_catches_a_mutated_element() {
        let want = [0x00u8, 0x01, 0x7f, 0x80, 0xff];
        assert_eq!(first_byte_mismatch("out", &want, &want), None);
        for index in 0..want.len() {
            let mut got = want;
            got[index] ^= 0x01;
            let message = first_byte_mismatch("out", &got, &want)
                .unwrap_or_else(|| panic!("mutation at {index} was not detected"));
            assert!(
                message.contains(&format!("byte {index} differs")),
                "message must name the offset: {message}"
            );
        }
        // A truncated buffer is a mismatch too, not a silent pass.
        assert!(first_byte_mismatch("out", &want[..4], &want).is_some());
    }
}


// ---------------------------------------------------------------------------
// Fixtures and expectations shared by the oracle tests and the CUDA parity tests
// ---------------------------------------------------------------------------

/// Everything below is plain data, so the graded expectations can be checked on
/// any host: `mod oracle_expectations` runs the host oracle (`d41f_<op>_ref`)
/// over these exact fixtures and asserts the same literals the parity tests
/// assert after their byte comparison. A wrong expected value therefore turns the
/// sandbox red instead of costing a device run - which is exactly how the first
/// batch of these literals was found to be wrong (`map_lookup`'s matched value,
/// the `is_final` row of the accept scan, and the `-inf` cell of the remap tile).
#[cfg(test)]
mod fixtures {
    /// 2 requests, 6 packed rows: request 0 is rows 0..3, request 1 rows 4..5.
    pub const ACCEPT_RAW: [u8; 6] = [1, 1, 0, 1, 1, 1];
    pub const ACCEPT_VERIFY: [u8; 6] = [1, 1, 1, 0, 1, 1];
    pub const ACCEPT_CANDIDATE: [i32; 6] = [10, 11, 12, 13, 14, 15];
    pub const ACCEPT_FTP: [i32; 2] = [0, 4];
    pub const ACCEPT_ROW_TO_REQ: [i32; 6] = [0, 0, 0, 0, 1, 1];
    /// `-1` keeps the raw verdict; the other rows compare against the pool.
    pub const ACCEPT_GOLDEN: [i32; 6] = [-1, 11, 99, -1, -1, 77];
    pub const ACCEPT_POOL: [i32; 3] = [7, 11, 8];
    pub const ACCEPT_READ_ROWS: [i32; 6] = [0, 1, 2, 0, 1, 2];

    /// `has_golden = 0`: token is the candidate, row 2 is the request's rejecting
    /// verify row (so it is `is_final`), and row 3 is dead because row 2 broke the
    /// accepted prefix.
    pub const ACCEPT_TOKEN_GOLDEN0: [i32; 6] = [10, 11, 12, 13, 14, 15];
    pub const ACCEPT_ACCEPT_GOLDEN0: [u8; 6] = [1, 1, 0, 0, 1, 1];
    pub const ACCEPT_FINAL_GOLDEN0: [u8; 6] = [0, 0, 1, 0, 0, 0];

    /// `has_golden = 1`: row 1 matches the pool (11), rows 2 and 5 do not (99 vs 8,
    /// 77 vs 8), so both are rejected and row 5 is `is_final`.
    pub const ACCEPT_TOKEN_GOLDEN1: [i32; 6] = [10, 11, 99, 13, 14, 77];
    pub const ACCEPT_ACCEPT_GOLDEN1: [u8; 6] = [1, 1, 0, 0, 1, 0];
    pub const ACCEPT_FINAL_GOLDEN1: [u8; 6] = [0, 0, 1, 0, 0, 1];

    pub fn accept_inputs() -> (
        [u8; 6],
        [u8; 6],
        [i32; 6],
        [i32; 2],
        [i32; 6],
        [i32; 6],
        [i32; 3],
        [i32; 6],
    ) {
        (
            ACCEPT_RAW,
            ACCEPT_VERIFY,
            ACCEPT_CANDIDATE,
            ACCEPT_FTP,
            ACCEPT_ROW_TO_REQ,
            ACCEPT_GOLDEN,
            ACCEPT_POOL,
            ACCEPT_READ_ROWS,
        )
    }

    // ------------------------------------------------------------ map_lookup ---

    /// `map_lookup` BY_KEY fixture: unique keys per row (`row * 100 + col`), so the
    /// device's "every matching lane stores" is race-free, and one query that
    /// matches nothing (`-inf` filler).
    pub const MAP_BY_KEY_ROWS: i64 = 4;
    pub const MAP_BY_KEY_QUERY: [i32; 4] = [3, 155, 205, 9999];

    pub fn map_by_key_key() -> Vec<i32> {
        (0..MAP_BY_KEY_ROWS)
            .flat_map(|row| (0..64).map(move |col| (row * 100 + col) as i32))
            .collect()
    }

    pub fn map_by_key_value() -> Vec<f32> {
        (0..MAP_BY_KEY_ROWS)
            .flat_map(|row| (0..64).map(move |col| ((row * 1000 + col) as f32) * 0.5))
            .collect()
    }

    /// Row 0: key 3 is column 3 -> 1.5. Row 1: key 155 is column 55 -> 527.5.
    /// Row 2: key 205 is column 5 -> 1002.5. Row 3: no match -> -inf.
    pub const MAP_BY_KEY_OUT: [f32; 4] = [1.5, 527.5, 1002.5, f32::NEG_INFINITY];

    // ------------------------------------------------------ remap_draft_topk ---

    pub const REMAP_POOL_ROWS: i64 = 3;
    pub const REMAP_TOTAL_Q: i64 = 2;
    pub const REMAP_FORCE_TOPK: i64 = 64;
    pub const REMAP_VOCAB: i32 = 4096;
    pub const REMAP_DRAFT_IDS: [i32; 3] = [0, 500, 2063];
    pub const REMAP_READ_ROWS: [i32; 2] = [0, 2];

    pub fn remap_draft_index() -> Vec<i32> {
        let mut out = vec![0i32; (REMAP_POOL_ROWS * REMAP_FORCE_TOPK) as usize];
        for row in 0..REMAP_POOL_ROWS {
            for col in 0..REMAP_FORCE_TOPK {
                out[(row * REMAP_FORCE_TOPK + col) as usize] = (row * 1000 + col) as i32;
            }
        }
        out
    }

    pub fn remap_draft_logprobs() -> Vec<f32> {
        let mut out = vec![0f32; (REMAP_POOL_ROWS * REMAP_FORCE_TOPK) as usize];
        for row in 0..REMAP_POOL_ROWS {
            for col in 0..REMAP_FORCE_TOPK {
                out[(row * REMAP_FORCE_TOPK + col) as usize] =
                    -0.5f32 - (row * 100 + col) as f32;
            }
        }
        out
    }

    /// Row 0 walks its draft row (indices 0..63) in a permuted order; row 1 walks the
    /// pool row 2 draft row (indices 2000..2063) backwards except column 60, which
    /// points outside it (3000) and must come back as the `-inf` filler.
    pub fn remap_target_index() -> Vec<i32> {
        let mut out = vec![0i32; (REMAP_TOTAL_Q * REMAP_FORCE_TOPK) as usize];
        for col in 0..REMAP_FORCE_TOPK {
            out[col as usize] = ((col * 3) % REMAP_FORCE_TOPK) as i32;
            out[(REMAP_FORCE_TOPK + col) as usize] = (2000 + 63 - col) as i32;
        }
        out[(REMAP_FORCE_TOPK + 60) as usize] = 3000;
        out
    }

    pub const REMAP_IDENTITY: [i32; 2] = [0, 1];
    pub const REMAP_LOCAL: [i32; 2] = [0, 0];
    /// Row 0 column 0 -> pool[0] = -0.5; row 0 column 60 -> pool[52] = -52.5;
    /// row 1 column 0 -> pool[2063] = -263.5; row 1 column 60 -> filler `-inf`.
    pub const REMAP_CELL_0_0: f32 = -0.5;
    pub const REMAP_CELL_0_60: f32 = -52.5;
    pub const REMAP_CELL_1_0: f32 = -263.5;
    pub const REMAP_CELL_1_60: f32 = f32::NEG_INFINITY;

    // -------------------------------------------------- finalize_verification ---

    pub const FIN_TOTAL_Q: usize = 5;
    pub const FIN_REQ_CNT: usize = 2;
    pub const FIN_TOPK: usize = 4;
    pub const FIN_STEPS: usize = 3;

    /// 2 requests, 5 packed rows, num_steps 3, topk_n 4. Request 0 owns no
    /// `is_final` row, so the outputs it owns must keep the caller's sentinel bytes
    /// on both sides. The confidence addends (1.0, 0.5, 2.0, 0.25) are exact dyadic
    /// values whose total 3.75 is exact in f32 in every order, so the group's single
    /// order-dependent scalar is still compared bit for bit.
    pub struct FinFixture {
        pub ftp: [i32; FIN_REQ_CNT],
        pub seqlen: [i32; FIN_REQ_CNT],
        pub row_to_req: [i32; FIN_TOTAL_Q],
        pub is_verify: [u8; FIN_TOTAL_Q],
        pub effective_accept: [u8; FIN_TOTAL_Q],
        pub is_final_input: [u8; FIN_TOTAL_Q],
        pub token_ids: [i32; FIN_TOTAL_Q],
        pub logprobs: [f32; FIN_TOTAL_Q],
        pub masses: [f32; FIN_TOTAL_Q],
        pub accept_probs: [f32; FIN_TOTAL_Q],
        pub confidence_pool: [f32; 3],
        pub mtp_rows: [i32; FIN_TOTAL_Q],
        pub stop_ids: [i32; FIN_REQ_CNT * 2],
        pub top_logprobs: Vec<f32>,
        pub top_ids: Vec<i32>,
    }

    pub fn fin_fixture() -> FinFixture {
        let mut top_logprobs = vec![0f32; FIN_TOTAL_Q * FIN_TOPK];
        let mut top_ids = vec![0i32; FIN_TOTAL_Q * FIN_TOPK];
        for row in 0..FIN_TOTAL_Q {
            for col in 0..FIN_TOPK {
                top_logprobs[row * FIN_TOPK + col] = -(row as f32) - 0.5 * col as f32;
                top_ids[row * FIN_TOPK + col] = (100 + row * 10 + col) as i32;
            }
        }
        FinFixture {
            ftp: [0, 2],
            seqlen: [2, 3],
            row_to_req: [0, 0, 1, 1, 1],
            is_verify: [1, 1, 1, 1, 0],
            effective_accept: [1, 1, 1, 1, 0],
            is_final_input: [0, 0, 0, 0, 1],
            token_ids: [10, 11, 20, 21, 22],
            logprobs: [-0.5, -0.25, -0.125, -2.0, -4.0],
            masses: [0.5, 1.5, 2.5, 3.5, 4.5],
            accept_probs: [1.5, 0.0, 2.25, 0.0, 0.0],
            confidence_pool: [0.5, 0.25, 0.0],
            mtp_rows: [0, 0, 1, 1, 0],
            stop_ids: [20, 999, 5, 6],
            top_logprobs,
            top_ids,
        }
    }

    /// Sentinels the fixtures start from, so "the kernel wrote nothing" is
    /// observable. `-7` for integers and floats, `9` for the u8 masks.
    pub const FIN_LAST: [i32; FIN_REQ_CNT] = [-7, 2];
    pub const FIN_GENERATED: [i32; FIN_STEPS] = [2, 2, 0];
    pub const FIN_VERIFIED: [i32; FIN_STEPS] = [2, 2, 0];
    pub const FIN_CONF_WITH: f32 = 3.75;
    pub const FIN_CONF_WITHOUT: f32 = 0.0;
    /// `has_confidence` on: request 1 emits (no stop token hit), request 0 keeps the
    /// sentinel. Off: the output does not exist, so both slots keep the sentinel.
    pub const FIN_EMITTED_WITH: [u8; FIN_REQ_CNT] = [9, 0];
    pub const FIN_EMITTED_WITHOUT: [u8; FIN_REQ_CNT] = [9, 9];
    pub const FIN_SAMPLED_IDS: [i32; FIN_REQ_CNT] = [-7, 22];
    pub const FIN_SAMPLED_LP: [f32; FIN_REQ_CNT] = [-7.0, -4.0];
    pub const FIN_SAMPLED_MASSES: [f32; FIN_REQ_CNT] = [-7.0, 4.5];
    pub const FIN_VERIFIED_IDS: [i32; FIN_TOTAL_Q] = [10, 11, 20, 21, -1];
    pub const FIN_VERIFIED_LP: [f32; FIN_TOTAL_Q] = [-0.5, -0.25, -0.125, -2.0, 0.0];
    pub const FIN_VERIFIED_MASSES: [f32; FIN_TOTAL_Q] = [0.5, 1.5, 2.5, 3.5, 0.0];
}

// ---------------------------------------------------------------------------
// CUDA parity (device-only)
// ---------------------------------------------------------------------------

/// CUDA vs host-oracle parity for this group's six dispatching entries, one test
/// per bound variant (9 variants over 11 kernels).
///
/// Compiled only in a `DS41F_WITH_CUDA_OPS=1` test build, so the sandbox reports
/// zero of these tests even under `--ignored`. On a GPU host run:
/// `cargo test -p ds41f-shim -- --ignored cuda_parity`.
///
/// Every test asserts `d41f_cuda_ops_active() == 1` first (that value can only
/// come from an nvcc-compiled launcher), then the launcher's variant count, then
/// after the dispatch the variant name the launcher recorded, so a host-reference
/// fallback cannot masquerade as a CUDA run. Inputs and outputs live in
/// `cudaMalloc` memory: the kernels are device code, so passing host pointers
/// would fault on the B200 instead of comparing anything. The oracle side is
/// `d41f_<op>_ref`, run on host copies of the same inputs, and the comparison is
/// byte exact through [`first_byte_mismatch`].
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::fixtures::*;
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::status;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        // nvcc-compiled probes. d41f_cuda_ops_active also exists strongly in the
        // meta/decode launcher; the weak copy in ours keeps a lone link resolvable.
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w4c_sampling_variant_count() -> i32;
        fn d41f_cuda_w4c_sampling_last_variant() -> *const core::ffi::c_char;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;

    /// One `cudaMalloc` block sliced into per-buffer, 256-byte aligned sub-buffers.
    /// Every kernel argument of this group is a plain pointer, so one allocation is
    /// enough and the per-test focus stays on descriptors and arithmetic.
    struct Arena {
        base: *mut u8,
        used: usize,
        bytes: usize,
    }

    impl Arena {
        fn new(bytes: usize) -> Arena {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes) };
            assert_eq!(rc, 0, "cudaMalloc({bytes})");
            Arena {
                base: ptr.cast::<u8>(),
                used: 0,
                bytes,
            }
        }

        /// Copies `values` in and returns the device address. Alignment is 256 bytes
        /// so the int4 loads of map_lookup's BY_KEY variant are satisfied.
        fn push<T: Copy>(&mut self, values: &[T]) -> *mut c_void {
            let len = core::mem::size_of_val(values).max(1);
            let offset = (self.used + 255) / 256 * 256;
            assert!(
                offset + len <= self.bytes,
                "arena overflow: {} + {} > {}",
                offset,
                len,
                self.bytes
            );
            let ptr = unsafe { self.base.add(offset) };
            let rc = unsafe { cudaMemcpy(ptr.cast(), values.as_ptr().cast(), len, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
            self.used = offset + len;
            ptr.cast()
        }

        fn get<T: Copy>(&self, ptr: *mut c_void, out: &mut [T]) {
            let len = core::mem::size_of_val(out);
            let rc = unsafe { cudaMemcpy(out.as_mut_ptr().cast(), ptr, len, D2H) };
            assert_eq!(rc, 0, "cudaMemcpy D2H");
        }
    }

    impl Drop for Arena {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.base.cast());
            }
        }
    }

    fn t1(ptr: *mut c_void, len: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype: dtype_code,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, row_stride: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype: dtype_code,
        }
    }

    /// The `u8` view a `seq_seeds` payload is described through.
    fn u64_bytes(values: &[u64]) -> Vec<u8> {
        let mut out = vec![0u8; values.len() * 8];
        for (index, value) in values.iter().enumerate() {
            out[index * 8..index * 8 + 8].copy_from_slice(&value.to_ne_bytes());
        }
        out
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w4c_sampling_variant_count() },
            9,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4c_sampling_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    /// `n` elements of `seed`-derived deterministic f32 values in [-8, 8), so a
    /// fixture cannot be confused with a memset pattern.
    fn ramp(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 9) & 0x3ff) as f32 * 0.015625 - 8.0
            })
            .collect()
    }

    // ------------------------------------------- prepare_verification_metadata ---

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_prepare_verification_metadata() {
        assert_cuda_path();
        let ftp = [0i32, 3, 4];
        let seqlen = [3i32, 1, 4];
        let (req_cnt, total_q) = (3i64, 8i64);
        let mut a = Arena::new(4096);
        let p_ftp = a.push(&ftp);
        let p_seq = a.push(&seqlen);
        let p_rtr = a.push(&vec![0i32; total_q as usize]);
        let p_ls = a.push(&vec![0i32; total_q as usize]);
        let p_iv = a.push(&vec![0u8; total_q as usize]);
        let t_ftp = t1(p_ftp, req_cnt, dtype::I32);
        let t_seq = t1(p_seq, req_cnt, dtype::I32);
        let mut t_rtr = t1(p_rtr, total_q, dtype::I32);
        let mut t_ls = t1(p_ls, total_q, dtype::I32);
        let mut t_iv = t1(p_iv, total_q, dtype::U8);
        let code = unsafe {
            ffi::d41f_sampler_prepare_verification_metadata_impl(
                &t_ftp,
                &t_seq,
                &mut t_rtr,
                &mut t_ls,
                &mut t_iv,
                crate::stream::entry_or_refuse("d41f_sampler_prepare_verification_metadata_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("prepare_verification_metadata_tl/steps3");
        let mut cuda_rtr = vec![0i32; total_q as usize];
        let mut cuda_ls = vec![0i32; total_q as usize];
        let mut cuda_iv = vec![0u8; total_q as usize];
        a.get(p_rtr, &mut cuda_rtr);
        a.get(p_ls, &mut cuda_ls);
        a.get(p_iv, &mut cuda_iv);

        let mut ref_rtr = vec![-1i32; total_q as usize];
        let mut ref_ls = vec![-1i32; total_q as usize];
        let mut ref_iv = vec![9u8; total_q as usize];
        let h_ftp = t1(ftp.as_ptr() as *mut c_void, req_cnt, dtype::I32);
        let h_seq = t1(seqlen.as_ptr() as *mut c_void, req_cnt, dtype::I32);
        let mut h_rtr = t1(ref_rtr.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut h_ls = t1(ref_ls.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut h_iv = t1(ref_iv.as_mut_ptr().cast(), total_q, dtype::U8);
        let code = unsafe {
            ffi::d41f_sampler_prepare_verification_metadata_ref(
                &h_ftp,
                &h_seq,
                &mut h_rtr,
                &mut h_ls,
                &mut h_iv,
                crate::stream::entry_or_refuse("d41f_sampler_prepare_verification_metadata_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_same_bytes("row_to_req", &image(&cuda_rtr), &image(&ref_rtr));
        assert_same_bytes("local_step", &image(&cuda_ls), &image(&ref_ls));
        assert_same_bytes("is_verify", &image(&cuda_iv), &image(&ref_iv));
    }

    // -------------------------------------------------- expand_sampling_params ---

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_expand_sampling_params() {
        assert_cuda_path();
        let (req_cnt, total_q) = (3i64, 7i64);
        let temperatures = [1.5f32, 0.5, 2.25];
        let top_ps = [0.9f32, 0.75, 0.5];
        let top_ks = [5i32, 6, 7];
        let positions = [10i32, 20, 30];
        let seeds = [
            0x1111_2222_3333_4444u64,
            0x5555_6666_7777_8888,
            0x9999_aaaa_bbbb_cccc,
        ];
        let row_to_req = [0i32, 0, 1, 2, 2, 2, 1];
        let local_step = [0i32, 1, 0, 0, 1, 2, 0];
        let seed_bytes = u64_bytes(&seeds);

        let mut a = Arena::new(8192);
        let p_temp = a.push(&temperatures);
        let p_tp = a.push(&top_ps);
        let p_tk = a.push(&top_ks);
        let p_pos = a.push(&positions);
        let p_seed = a.push(&seed_bytes);
        let p_rtr = a.push(&row_to_req);
        let p_ls = a.push(&local_step);
        let p_tq = a.push(&vec![0f32; total_q as usize]);
        let p_pq = a.push(&vec![0f32; total_q as usize]);
        let p_kq = a.push(&vec![0i32; total_q as usize]);
        let p_sq = a.push(&vec![0i32; total_q as usize]);
        let p_seedq = a.push(&vec![0u8; (total_q * 8) as usize]);
        let t_temp = t1(p_temp, req_cnt, dtype::F32);
        let t_tp = t1(p_tp, req_cnt, dtype::F32);
        let t_tk = t1(p_tk, req_cnt, dtype::I32);
        let t_pos = t1(p_pos, req_cnt, dtype::I32);
        let t_seed = t1(p_seed, req_cnt * 8, dtype::U8);
        let t_rtr = t1(p_rtr, total_q, dtype::I32);
        let t_ls = t1(p_ls, total_q, dtype::I32);
        let mut t_tq = t1(p_tq, total_q, dtype::F32);
        let mut t_pq = t1(p_pq, total_q, dtype::F32);
        let mut t_kq = t1(p_kq, total_q, dtype::I32);
        let mut t_sq = t1(p_sq, total_q, dtype::I32);
        let mut t_seedq = t1(p_seedq, total_q * 8, dtype::U8);
        let code = unsafe {
            ffi::d41f_sampler_expand_sampling_params_impl(
                &t_temp,
                &t_tp,
                &t_tk,
                &t_pos,
                &t_seed,
                &t_rtr,
                &t_ls,
                &mut t_tq,
                &mut t_pq,
                &mut t_kq,
                &mut t_sq,
                &mut t_seedq,
                crate::stream::entry_or_refuse("d41f_sampler_expand_sampling_params_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("expand_sampling_params_tl/default");
        let mut cuda_tq = vec![0f32; total_q as usize];
        let mut cuda_pq = vec![0f32; total_q as usize];
        let mut cuda_kq = vec![0i32; total_q as usize];
        let mut cuda_sq = vec![0i32; total_q as usize];
        let mut cuda_seedq = vec![0u8; (total_q * 8) as usize];
        a.get(p_tq, &mut cuda_tq);
        a.get(p_pq, &mut cuda_pq);
        a.get(p_kq, &mut cuda_kq);
        a.get(p_sq, &mut cuda_sq);
        a.get(p_seedq, &mut cuda_seedq);

        let mut ref_tq = vec![0f32; total_q as usize];
        let mut ref_pq = vec![0f32; total_q as usize];
        let mut ref_kq = vec![0i32; total_q as usize];
        let mut ref_sq = vec![0i32; total_q as usize];
        let mut ref_seedq = vec![0u8; (total_q * 8) as usize];
        let h_temp = t1(temperatures.as_ptr() as *mut c_void, req_cnt, dtype::F32);
        let h_tp = t1(top_ps.as_ptr() as *mut c_void, req_cnt, dtype::F32);
        let h_tk = t1(top_ks.as_ptr() as *mut c_void, req_cnt, dtype::I32);
        let h_pos = t1(positions.as_ptr() as *mut c_void, req_cnt, dtype::I32);
        let h_seed = t1(seed_bytes.as_ptr() as *mut c_void, req_cnt * 8, dtype::U8);
        let h_rtr = t1(row_to_req.as_ptr() as *mut c_void, total_q, dtype::I32);
        let h_ls = t1(local_step.as_ptr() as *mut c_void, total_q, dtype::I32);
        let mut h_tq = t1(ref_tq.as_mut_ptr().cast(), total_q, dtype::F32);
        let mut h_pq = t1(ref_pq.as_mut_ptr().cast(), total_q, dtype::F32);
        let mut h_kq = t1(ref_kq.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut h_sq = t1(ref_sq.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut h_seedq = t1(ref_seedq.as_mut_ptr().cast(), total_q * 8, dtype::U8);
        let code = unsafe {
            ffi::d41f_sampler_expand_sampling_params_ref(
                &h_temp,
                &h_tp,
                &h_tk,
                &h_pos,
                &h_seed,
                &h_rtr,
                &h_ls,
                &mut h_tq,
                &mut h_pq,
                &mut h_kq,
                &mut h_sq,
                &mut h_seedq,
                crate::stream::entry_or_refuse("d41f_sampler_expand_sampling_params_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_same_bytes("temperatures_q", &image(&cuda_tq), &image(&ref_tq));
        assert_same_bytes("top_ps_q", &image(&cuda_pq), &image(&ref_pq));
        assert_same_bytes("top_ks_q", &image(&cuda_kq), &image(&ref_kq));
        assert_same_bytes("sample_positions_q", &image(&cuda_sq), &image(&ref_sq));
        assert_same_bytes("seq_seeds_q", &cuda_seedq, &ref_seedq);
        // And the expected values, so the oracle and the kernel cannot agree on a
        // wrong answer: seeds and scalars are per-request copies, the position is
        // sample_positions[req] + local_step * 10000019 (i32 wrap).
        assert_same_bytes(
            "seq_seeds_q(expected)",
            &ref_seedq,
            &u64_bytes(&[
                seeds[0], seeds[0], seeds[1], seeds[2], seeds[2], seeds[2], seeds[1],
            ]),
        );
        assert_eq!(
            cuda_sq,
            [
                10i32,
                10 + 10_000_019,
                20,
                30,
                30 + 10_000_019,
                30 + 2 * 10_000_019,
                20
            ]
        );
    }

    // -------------------------------------------------------------- map_lookup ---

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_map_lookup_by_index_i32() {
        assert_cuda_path();
        let rows = 5i64;
        let force_topk = 32i64;
        let value: Vec<i32> = (0..rows)
            .flat_map(|row| (0..force_topk).map(move |col| (row * 1000 + col) as i32))
            .collect();
        // Two in-range columns, a negative index and one past the width: the last
        // two must come back as the i32 filler -1.
        let query = [0i32, 5, 31, -3, 40];
        let mut a = Arena::new(4096);
        let p_value = a.push(&value);
        let p_query = a.push(&query);
        let p_out = a.push(&vec![0x5a5a_5a5ai32; rows as usize]);
        let t_value = t2(p_value, rows, force_topk, force_topk, dtype::I32);
        let t_query = t2(p_query, rows, 1, 1, dtype::I32);
        let mut t_out = t2(p_out, rows, 1, 1, dtype::I32);
        let code = unsafe {
            ffi::d41f_sampler_map_lookup_impl(
                core::ptr::null(),
                &t_value,
                &t_query,
                &mut t_out,
                force_topk as i32,
                0, // D41F_SAMPLER_MAP_BY_INDEX
                dtype::I32,
                crate::stream::entry_or_refuse("d41f_sampler_map_lookup_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("map_lookup_tl/topk32_by_index_i32");
        let mut cuda_out = vec![0i32; rows as usize];
        a.get(p_out, &mut cuda_out);

        let mut ref_out = vec![0x5a5a_5a5ai32; rows as usize];
        let h_value = t2(value.as_ptr() as *mut c_void, rows, force_topk, force_topk, dtype::I32);
        let h_query = t2(query.as_ptr() as *mut c_void, rows, 1, 1, dtype::I32);
        let mut h_out = t2(ref_out.as_mut_ptr().cast(), rows, 1, 1, dtype::I32);
        let code = unsafe {
            ffi::d41f_sampler_map_lookup_ref(
                core::ptr::null(),
                &h_value,
                &h_query,
                &mut h_out,
                force_topk as i32,
                0,
                dtype::I32,
                crate::stream::entry_or_refuse("d41f_sampler_map_lookup_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_same_bytes("out", &image(&cuda_out), &image(&ref_out));
        assert_eq!(cuda_out, [0, 1005, 2031, -1, -1]);
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_map_lookup_by_key_f32() {
        assert_cuda_path();
        let rows = MAP_BY_KEY_ROWS;
        let force_topk = 64i64;
        // Unique keys per row (duplicate keys are an upstream data race) and one row
        // whose query matches nothing, so the -inf filler is covered.
        let key = map_by_key_key();
        let value = map_by_key_value();
        let query = MAP_BY_KEY_QUERY;
        let mut a = Arena::new(8192);
        let p_key = a.push(&key);
        let p_value = a.push(&value);
        let p_query = a.push(&query);
        let p_out = a.push(&vec![0f32; rows as usize]);
        let t_key = t2(p_key, rows, force_topk, force_topk, dtype::I32);
        let t_value = t2(p_value, rows, force_topk, force_topk, dtype::F32);
        let t_query = t2(p_query, rows, 1, 1, dtype::I32);
        let mut t_out = t2(p_out, rows, 1, 1, dtype::F32);
        let code = unsafe {
            ffi::d41f_sampler_map_lookup_impl(
                &t_key,
                &t_value,
                &t_query,
                &mut t_out,
                force_topk as i32,
                1, // D41F_SAMPLER_MAP_BY_KEY
                dtype::F32,
                crate::stream::entry_or_refuse("d41f_sampler_map_lookup_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("map_lookup_tl/topk64_by_key_f32");
        let mut cuda_out = vec![0f32; rows as usize];
        a.get(p_out, &mut cuda_out);

        let mut ref_out = vec![0f32; rows as usize];
        let h_key = t2(key.as_ptr() as *mut c_void, rows, force_topk, force_topk, dtype::I32);
        let h_value = t2(value.as_ptr() as *mut c_void, rows, force_topk, force_topk, dtype::F32);
        let h_query = t2(query.as_ptr() as *mut c_void, rows, 1, 1, dtype::I32);
        let mut h_out = t2(ref_out.as_mut_ptr().cast(), rows, 1, 1, dtype::F32);
        let code = unsafe {
            ffi::d41f_sampler_map_lookup_ref(
                &h_key,
                &h_value,
                &h_query,
                &mut h_out,
                force_topk as i32,
                1,
                dtype::F32,
                crate::stream::entry_or_refuse("d41f_sampler_map_lookup_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_same_bytes("out", &image(&cuda_out), &image(&ref_out));
        // And the values the oracle test already pinned on the CPU.
        assert_same_bytes("out(expected)", &image(&cuda_out), &image(&MAP_BY_KEY_OUT));
    }

    // ------------------------------------------------------- remap_draft_topk ---

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_remap_draft_topk() {
        assert_cuda_path();
        let (pool_rows, total_q) = (REMAP_POOL_ROWS, REMAP_TOTAL_Q);
        let force_topk = REMAP_FORCE_TOPK;
        let vocab_size = REMAP_VOCAB;
        // Same fixture the oracle test pins on the CPU.
        let draft_index = remap_draft_index();
        let draft_logprobs = remap_draft_logprobs();
        let draft_ids = REMAP_DRAFT_IDS;
        let target_index = remap_target_index();
        let read_rows = REMAP_READ_ROWS;
        let mut a = Arena::new(16384);
        let p_draft_index = a.push(&draft_index);
        let p_draft_logprobs = a.push(&draft_logprobs);
        let p_draft_ids = a.push(&draft_ids);
        let p_target = a.push(&target_index);
        let p_read_rows = a.push(&read_rows);
        let p_aligned = a.push(&vec![0f32; (total_q * force_topk) as usize]);
        let p_local = a.push(&vec![i32::MIN; total_q as usize]);
        let p_identity = a.push(&vec![i32::MIN; total_q as usize]);
        let t_draft_index = t2(p_draft_index, pool_rows, force_topk, force_topk, dtype::I32);
        let t_draft_logprobs = t2(p_draft_logprobs, pool_rows, force_topk, force_topk, dtype::F32);
        let t_draft_ids = t1(p_draft_ids, pool_rows, dtype::I32);
        let t_target = t2(p_target, total_q, force_topk, force_topk, dtype::I32);
        let t_read_rows = t1(p_read_rows, total_q, dtype::I32);
        let mut t_aligned = t2(p_aligned, total_q, force_topk, force_topk, dtype::F32);
        let mut t_local = t1(p_local, total_q, dtype::I32);
        let mut t_identity = t1(p_identity, total_q, dtype::I32);
        let code = unsafe {
            ffi::d41f_sampler_remap_draft_topk_impl(
                &t_draft_index,
                &t_draft_logprobs,
                &t_draft_ids,
                &t_target,
                &t_read_rows,
                &mut t_aligned,
                &mut t_local,
                &mut t_identity,
                force_topk as i32,
                vocab_size,
                crate::stream::entry_or_refuse("d41f_sampler_remap_draft_topk_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("remap_draft_topk_tl/topk64_v4096");
        let mut cuda_aligned = vec![0f32; (total_q * force_topk) as usize];
        let mut cuda_local = vec![0i32; total_q as usize];
        let mut cuda_identity = vec![0i32; total_q as usize];
        a.get(p_aligned, &mut cuda_aligned);
        a.get(p_local, &mut cuda_local);
        a.get(p_identity, &mut cuda_identity);

        let mut ref_aligned = vec![0f32; (total_q * force_topk) as usize];
        let mut ref_local = vec![i32::MIN; total_q as usize];
        let mut ref_identity = vec![i32::MIN; total_q as usize];
        let h_draft_index = t2(
            draft_index.as_ptr() as *mut c_void,
            pool_rows,
            force_topk,
            force_topk,
            dtype::I32,
        );
        let h_draft_logprobs = t2(
            draft_logprobs.as_ptr() as *mut c_void,
            pool_rows,
            force_topk,
            force_topk,
            dtype::F32,
        );
        let h_draft_ids = t1(draft_ids.as_ptr() as *mut c_void, pool_rows, dtype::I32);
        let h_target = t2(
            target_index.as_ptr() as *mut c_void,
            total_q,
            force_topk,
            force_topk,
            dtype::I32,
        );
        let h_read_rows = t1(read_rows.as_ptr() as *mut c_void, total_q, dtype::I32);
        let mut h_aligned = t2(
            ref_aligned.as_mut_ptr().cast(),
            total_q,
            force_topk,
            force_topk,
            dtype::F32,
        );
        let mut h_local = t1(ref_local.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut h_identity = t1(ref_identity.as_mut_ptr().cast(), total_q, dtype::I32);
        let code = unsafe {
            ffi::d41f_sampler_remap_draft_topk_ref(
                &h_draft_index,
                &h_draft_logprobs,
                &h_draft_ids,
                &h_target,
                &h_read_rows,
                &mut h_aligned,
                &mut h_local,
                &mut h_identity,
                force_topk as i32,
                vocab_size,
                crate::stream::entry_or_refuse("d41f_sampler_remap_draft_topk_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_same_bytes("aligned_logprobs", &image(&cuda_aligned), &image(&ref_aligned));
        assert_same_bytes("draft_local_ids", &image(&cuda_local), &image(&ref_local));
        assert_same_bytes("identity_rows", &image(&cuda_identity), &image(&ref_identity));
        assert_same_bytes("identity_rows(expected)", &image(&cuda_identity), &image(&REMAP_IDENTITY));
        assert_same_bytes("draft_local_ids(expected)", &image(&cuda_local), &image(&REMAP_LOCAL));
        let cell = |row: usize, col: usize| cuda_aligned[row * REMAP_FORCE_TOPK as usize + col];
        assert_eq!(cell(0, 0).to_bits(), REMAP_CELL_0_0.to_bits(), "tile[0,0]");
        assert_eq!(cell(0, 60).to_bits(), REMAP_CELL_0_60.to_bits(), "tile[0,60]");
        assert_eq!(cell(1, 0).to_bits(), REMAP_CELL_1_0.to_bits(), "tile[1,0]");
        assert_eq!(cell(1, 60).to_bits(), REMAP_CELL_1_60.to_bits(), "tile[1,60]");
    }

    // ------------------------------------------------------ get_accept_result ---

    const ACC_TOTAL_Q: usize = 6;
    const ACC_REQ_CNT: usize = 2;

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_get_accept_result_golden0() {
        assert_cuda_path();
        let (raw, verify, candidate, ftp, row_to_req, _golden, _pool, _read) = accept_inputs();
        let total_q = ACC_TOTAL_Q as i64;
        let req_cnt = ACC_REQ_CNT as i64;
        let mut a = Arena::new(4096);
        let p_raw = a.push(&raw);
        let p_verify = a.push(&verify);
        let p_candidate = a.push(&candidate);
        let p_ftp = a.push(&ftp);
        let p_rtr = a.push(&row_to_req);
        let p_token = a.push(&vec![0i32; ACC_TOTAL_Q]);
        let p_accept = a.push(&vec![0u8; ACC_TOTAL_Q]);
        let p_final = a.push(&vec![0u8; ACC_TOTAL_Q]);
        let t_raw = t1(p_raw, total_q, dtype::U8);
        let t_verify = t1(p_verify, total_q, dtype::U8);
        let t_candidate = t1(p_candidate, total_q, dtype::I32);
        let t_ftp = t1(p_ftp, req_cnt, dtype::I32);
        let t_rtr = t1(p_rtr, total_q, dtype::I32);
        let mut t_token = t1(p_token, total_q, dtype::I32);
        let mut t_accept = t1(p_accept, total_q, dtype::U8);
        let mut t_final = t1(p_final, total_q, dtype::U8);
        let code = unsafe {
            ffi::d41f_sampler_get_accept_result_impl(
                &t_raw,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                &t_candidate,
                &t_verify,
                &t_ftp,
                &t_rtr,
                &mut t_token,
                &mut t_accept,
                &mut t_final,
                0,
                crate::stream::entry_or_refuse("d41f_sampler_get_accept_result_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("get_accept_result_tl/golden0");
        let mut cuda_token = vec![0i32; ACC_TOTAL_Q];
        let mut cuda_accept = vec![0u8; ACC_TOTAL_Q];
        let mut cuda_final = vec![0u8; ACC_TOTAL_Q];
        a.get(p_token, &mut cuda_token);
        a.get(p_accept, &mut cuda_accept);
        a.get(p_final, &mut cuda_final);

        let mut ref_token = vec![0i32; ACC_TOTAL_Q];
        let mut ref_accept = vec![0u8; ACC_TOTAL_Q];
        let mut ref_final = vec![0u8; ACC_TOTAL_Q];
        let h_raw = t1(raw.as_ptr() as *mut c_void, total_q, dtype::U8);
        let h_verify = t1(verify.as_ptr() as *mut c_void, total_q, dtype::U8);
        let h_candidate = t1(candidate.as_ptr() as *mut c_void, total_q, dtype::I32);
        let h_ftp = t1(ftp.as_ptr() as *mut c_void, req_cnt, dtype::I32);
        let h_rtr = t1(row_to_req.as_ptr() as *mut c_void, total_q, dtype::I32);
        let mut h_token = t1(ref_token.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut h_accept = t1(ref_accept.as_mut_ptr().cast(), total_q, dtype::U8);
        let mut h_final = t1(ref_final.as_mut_ptr().cast(), total_q, dtype::U8);
        let code = unsafe {
            ffi::d41f_sampler_get_accept_result_ref(
                &h_raw,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                &h_candidate,
                &h_verify,
                &h_ftp,
                &h_rtr,
                &mut h_token,
                &mut h_accept,
                &mut h_final,
                0,
                crate::stream::entry_or_refuse("d41f_sampler_get_accept_result_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_same_bytes("token_ids_out", &image(&cuda_token), &image(&ref_token));
        assert_same_bytes("accept_out", &image(&cuda_accept), &image(&ref_accept));
        assert_same_bytes("is_final_out", &image(&cuda_final), &image(&ref_final));
        // Row 2 is rejected, so row 3 (a fresh row of request 0) is dead; row 2 is
        // itself the request's `is_final` row.
        assert_same_bytes("token_ids_out(expected)", &image(&cuda_token), &image(&ACCEPT_TOKEN_GOLDEN0));
        assert_same_bytes("accept_out(expected)", &image(&cuda_accept), &ACCEPT_ACCEPT_GOLDEN0);
        assert_same_bytes("is_final_out(expected)", &image(&cuda_final), &ACCEPT_FINAL_GOLDEN0);
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_get_accept_result_golden1() {
        assert_cuda_path();
        let (raw, verify, candidate, ftp, row_to_req, golden, pool, read) = accept_inputs();
        let total_q = ACC_TOTAL_Q as i64;
        let req_cnt = ACC_REQ_CNT as i64;
        let pool_rows = 3i64;
        let mut a = Arena::new(4096);
        let p_raw = a.push(&raw);
        let p_verify = a.push(&verify);
        let p_candidate = a.push(&candidate);
        let p_ftp = a.push(&ftp);
        let p_rtr = a.push(&row_to_req);
        let p_golden = a.push(&golden);
        let p_pool = a.push(&pool);
        let p_read = a.push(&read);
        let p_token = a.push(&vec![0i32; ACC_TOTAL_Q]);
        let p_accept = a.push(&vec![0u8; ACC_TOTAL_Q]);
        let p_final = a.push(&vec![0u8; ACC_TOTAL_Q]);
        let t_raw = t1(p_raw, total_q, dtype::U8);
        let t_verify = t1(p_verify, total_q, dtype::U8);
        let t_candidate = t1(p_candidate, total_q, dtype::I32);
        let t_ftp = t1(p_ftp, req_cnt, dtype::I32);
        let t_rtr = t1(p_rtr, total_q, dtype::I32);
        let t_golden = t1(p_golden, total_q, dtype::I32);
        let t_pool = t1(p_pool, pool_rows, dtype::I32);
        let t_read = t1(p_read, total_q, dtype::I32);
        let mut t_token = t1(p_token, total_q, dtype::I32);
        let mut t_accept = t1(p_accept, total_q, dtype::U8);
        let mut t_final = t1(p_final, total_q, dtype::U8);
        let code = unsafe {
            ffi::d41f_sampler_get_accept_result_impl(
                &t_raw,
                &t_golden,
                &t_pool,
                &t_read,
                &t_candidate,
                &t_verify,
                &t_ftp,
                &t_rtr,
                &mut t_token,
                &mut t_accept,
                &mut t_final,
                1,
                crate::stream::entry_or_refuse("d41f_sampler_get_accept_result_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("get_accept_result_tl/golden1");
        let mut cuda_token = vec![0i32; ACC_TOTAL_Q];
        let mut cuda_accept = vec![0u8; ACC_TOTAL_Q];
        let mut cuda_final = vec![0u8; ACC_TOTAL_Q];
        a.get(p_token, &mut cuda_token);
        a.get(p_accept, &mut cuda_accept);
        a.get(p_final, &mut cuda_final);

        let mut ref_token = vec![0i32; ACC_TOTAL_Q];
        let mut ref_accept = vec![0u8; ACC_TOTAL_Q];
        let mut ref_final = vec![0u8; ACC_TOTAL_Q];
        let h_raw = t1(raw.as_ptr() as *mut c_void, total_q, dtype::U8);
        let h_verify = t1(verify.as_ptr() as *mut c_void, total_q, dtype::U8);
        let h_candidate = t1(candidate.as_ptr() as *mut c_void, total_q, dtype::I32);
        let h_ftp = t1(ftp.as_ptr() as *mut c_void, req_cnt, dtype::I32);
        let h_rtr = t1(row_to_req.as_ptr() as *mut c_void, total_q, dtype::I32);
        let h_golden = t1(golden.as_ptr() as *mut c_void, total_q, dtype::I32);
        let h_pool = t1(pool.as_ptr() as *mut c_void, pool_rows, dtype::I32);
        let h_read = t1(read.as_ptr() as *mut c_void, total_q, dtype::I32);
        let mut h_token = t1(ref_token.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut h_accept = t1(ref_accept.as_mut_ptr().cast(), total_q, dtype::U8);
        let mut h_final = t1(ref_final.as_mut_ptr().cast(), total_q, dtype::U8);
        let code = unsafe {
            ffi::d41f_sampler_get_accept_result_ref(
                &h_raw,
                &h_golden,
                &h_pool,
                &h_read,
                &h_candidate,
                &h_verify,
                &h_ftp,
                &h_rtr,
                &mut h_token,
                &mut h_accept,
                &mut h_final,
                1,
                crate::stream::entry_or_refuse("d41f_sampler_get_accept_result_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_same_bytes("token_ids_out", &image(&cuda_token), &image(&ref_token));
        assert_same_bytes("accept_out", &image(&cuda_accept), &image(&ref_accept));
        assert_same_bytes("is_final_out", &image(&cuda_final), &image(&ref_final));
        // golden[1] = 11 matches pool[read_rows[1]] = pool[1] = 11, so the override
        // accepts; golden[2] = 99 != pool[2] = 8 and golden[5] = 77 != pool[2] = 8,
        // so both stay rejected (and row 5 is the request's `is_final` row).
        assert_same_bytes("token_ids_out(expected)", &image(&cuda_token), &image(&ACCEPT_TOKEN_GOLDEN1));
        assert_same_bytes("accept_out(expected)", &image(&cuda_accept), &ACCEPT_ACCEPT_GOLDEN1);
        assert_same_bytes("is_final_out(expected)", &image(&cuda_final), &ACCEPT_FINAL_GOLDEN1);
    }

    // -------------------------------------------------- finalize_verification ---

    const FIN_TOTAL_Q: usize = 5;
    const FIN_REQ_CNT: usize = 2;
    const FIN_TOPK: usize = 4;
    const FIN_STEPS: usize = 3;

    /// Inputs of both finalize_verification variants: 2 requests, 5 packed rows,
    /// num_steps 3, topk_n 4. Request 0 owns no `is_final` row, so the outputs it
    /// owns must keep the caller's sentinel bytes on both sides. The confidence
    /// addends (1.0, 0.5, 2.0, 0.25) are exact dyadic values whose total 3.75 is
    /// exact in f32 in every order, so the group's single order-dependent scalar is
    /// still compared bit for bit.
    /// Every buffer of the finalize entry, by role. The device side fills them
    /// through the arena, the oracle side through the sentinel-initialised output
    /// vectors, and both go through the same descriptor builder, so the two launch
    /// sites cannot drift apart.
    struct FinPtrs {
        accept: *mut c_void,
        final_in: *mut c_void,
        verify: *mut c_void,
        ids: *mut c_void,
        lp: *mut c_void,
        masses: *mut c_void,
        ftp: *mut c_void,
        seqlen: *mut c_void,
        rtr: *mut c_void,
        top_lp: *mut c_void,
        top_ids: *mut c_void,
        accept_probs: *mut c_void,
        conf_pool: *mut c_void,
        mtp: *mut c_void,
        stop: *mut c_void,
        emitted: *mut c_void,
        last: *mut c_void,
        generated: *mut c_void,
        verified: *mut c_void,
        conf: *mut c_void,
        sampled_ids: *mut c_void,
        sampled_lp: *mut c_void,
        sampled_masses: *mut c_void,
        sampled_top_lp: *mut c_void,
        sampled_top_ids: *mut c_void,
        verified_ids: *mut c_void,
        verified_lp: *mut c_void,
        verified_masses: *mut c_void,
        verified_top_lp: *mut c_void,
        verified_top_ids: *mut c_void,
    }

    /// Device side: one arena, every input copied in, every output pre-filled with
    /// the sentinel the oracle side starts from.
    fn fin_device_ptrs(a: &mut Arena, f: &FinFixture) -> FinPtrs {
        FinPtrs {
            accept: a.push(&f.effective_accept),
            final_in: a.push(&f.is_final_input),
            verify: a.push(&f.is_verify),
            ids: a.push(&f.token_ids),
            lp: a.push(&f.logprobs),
            masses: a.push(&f.masses),
            ftp: a.push(&f.ftp),
            seqlen: a.push(&f.seqlen),
            rtr: a.push(&f.row_to_req),
            top_lp: a.push(&f.top_logprobs),
            top_ids: a.push(&f.top_ids),
            accept_probs: a.push(&f.accept_probs),
            conf_pool: a.push(&f.confidence_pool),
            mtp: a.push(&f.mtp_rows),
            stop: a.push(&f.stop_ids),
            emitted: a.push(&[9u8; FIN_REQ_CNT]),
            last: a.push(&[-7i32; FIN_REQ_CNT]),
            generated: a.push(&[-7i32; FIN_STEPS]),
            verified: a.push(&[-7i32; FIN_STEPS]),
            conf: a.push(&[-7f32]),
            sampled_ids: a.push(&[-7i32; FIN_REQ_CNT]),
            sampled_lp: a.push(&[-7f32; FIN_REQ_CNT]),
            sampled_masses: a.push(&[-7f32; FIN_REQ_CNT]),
            sampled_top_lp: a.push(&[-7f32; FIN_REQ_CNT * FIN_TOPK]),
            sampled_top_ids: a.push(&[-7i32; FIN_REQ_CNT * FIN_TOPK]),
            verified_ids: a.push(&[-7i32; FIN_TOTAL_Q]),
            verified_lp: a.push(&[-7f32; FIN_TOTAL_Q]),
            verified_masses: a.push(&[-7f32; FIN_TOTAL_Q]),
            verified_top_lp: a.push(&[-7f32; FIN_TOTAL_Q * FIN_TOPK]),
            verified_top_ids: a.push(&[-7i32; FIN_TOTAL_Q * FIN_TOPK]),
        }
    }

    /// Oracle side: inputs from the fixture, outputs from `want` (which starts from
    /// the same sentinels).
    fn fin_host_ptrs(f: &FinFixture, want: &mut FinOutputs) -> FinPtrs {
        FinPtrs {
            accept: f.effective_accept.as_ptr() as *mut c_void,
            final_in: f.is_final_input.as_ptr() as *mut c_void,
            verify: f.is_verify.as_ptr() as *mut c_void,
            ids: f.token_ids.as_ptr() as *mut c_void,
            lp: f.logprobs.as_ptr() as *mut c_void,
            masses: f.masses.as_ptr() as *mut c_void,
            ftp: f.ftp.as_ptr() as *mut c_void,
            seqlen: f.seqlen.as_ptr() as *mut c_void,
            rtr: f.row_to_req.as_ptr() as *mut c_void,
            top_lp: f.top_logprobs.as_ptr() as *mut c_void,
            top_ids: f.top_ids.as_ptr() as *mut c_void,
            accept_probs: f.accept_probs.as_ptr() as *mut c_void,
            conf_pool: f.confidence_pool.as_ptr() as *mut c_void,
            mtp: f.mtp_rows.as_ptr() as *mut c_void,
            stop: f.stop_ids.as_ptr() as *mut c_void,
            emitted: want.emitted.as_mut_ptr().cast(),
            last: want.last.as_mut_ptr().cast(),
            generated: want.generated.as_mut_ptr().cast(),
            verified: want.verified.as_mut_ptr().cast(),
            conf: want.conf.as_mut_ptr().cast(),
            sampled_ids: want.sampled_ids.as_mut_ptr().cast(),
            sampled_lp: want.sampled_lp.as_mut_ptr().cast(),
            sampled_masses: want.sampled_masses.as_mut_ptr().cast(),
            sampled_top_lp: want.sampled_top_lp.as_mut_ptr().cast(),
            sampled_top_ids: want.sampled_top_ids.as_mut_ptr().cast(),
            verified_ids: want.verified_ids.as_mut_ptr().cast(),
            verified_lp: want.verified_lp.as_mut_ptr().cast(),
            verified_masses: want.verified_masses.as_mut_ptr().cast(),
            verified_top_lp: want.verified_top_lp.as_mut_ptr().cast(),
            verified_top_ids: want.verified_top_ids.as_mut_ptr().cast(),
        }
    }

    /// Descriptor storage that outlives the call statement: a `d41f_tensor` is read
    /// only while the call runs, and this entry takes thirty descriptors, so each
    /// one is leaked (a few hundred bytes in an `#[ignore]`d test) instead of being
    /// named thirty times per launch site.
    fn pin(t: Tensor) -> *mut Tensor {
        Box::leak(Box::new(t))
    }

    /// The one descriptor builder both launch sites use. `has_optional` is the
    /// (has_sum_smaller_probs, has_confidence) pair: the group has one bound variant
    /// with both clear and one with both set, so a half-present payload is rejected
    /// by the launcher and never reaches here.
    fn fin_args(p: &FinPtrs, has_optional: bool, num_stop_tokens: i32) -> ffi::FinalizeVerificationArgs {
        let total_q = FIN_TOTAL_Q as i64;
        let req_cnt = FIN_REQ_CNT as i64;
        let steps = FIN_STEPS as i64;
        let topk = FIN_TOPK as i64;
        let mut args = ffi::FinalizeVerificationArgs {
            effective_accept: pin(t1(p.accept, total_q, dtype::U8)),
            is_final_input: pin(t1(p.final_in, total_q, dtype::U8)),
            effective_token_ids: pin(t1(p.ids, total_q, dtype::I32)),
            token_logprobs: pin(t1(p.lp, total_q, dtype::F32)),
            sum_smaller_probs: pin(t1(p.masses, total_q, dtype::F32)),
            top_logprobs: pin(t2(p.top_lp, total_q, topk, topk, dtype::F32)),
            top_token_ids: pin(t2(p.top_ids, total_q, topk, topk, dtype::I32)),
            ftp: pin(t1(p.ftp, req_cnt, dtype::I32)),
            seqlen_q: pin(t1(p.seqlen, req_cnt, dtype::I32)),
            row_to_req: pin(t1(p.rtr, total_q, dtype::I32)),
            is_verify: pin(t1(p.verify, total_q, dtype::U8)),
            accept_probs: pin(t1(p.accept_probs, total_q, dtype::F32)),
            confidence_pool: pin(t1(p.conf_pool, 3, dtype::F32)),
            mtp_info_read_rows: pin(t1(p.mtp, total_q, dtype::I32)),
            stop_token_ids: pin(t2(p.stop, req_cnt, 2, 2, dtype::I32)),
            last_valid_offset: pin(t1(p.last, req_cnt, dtype::I32)),
            num_generated_tokens: pin(t1(p.generated, steps, dtype::I32)),
            num_verified_tokens: pin(t1(p.verified, steps, dtype::I32)),
            batch_confidence_error: pin(t1(p.conf, 1, dtype::F32)),
            emitted_stop_token: pin(t1(p.emitted, req_cnt, dtype::U8)),
            sampled_token_ids: pin(t1(p.sampled_ids, req_cnt, dtype::I32)),
            sampled_token_logprobs: pin(t1(p.sampled_lp, req_cnt, dtype::F32)),
            sampled_sum_smaller_probs: pin(t1(p.sampled_masses, req_cnt, dtype::F32)),
            sampled_top_logprobs: pin(t2(p.sampled_top_lp, req_cnt, topk, topk, dtype::F32)),
            sampled_top_token_ids: pin(t2(p.sampled_top_ids, req_cnt, topk, topk, dtype::I32)),
            verified_token_ids: pin(t1(p.verified_ids, total_q, dtype::I32)),
            verified_token_logprobs: pin(t1(p.verified_lp, total_q, dtype::F32)),
            verified_sum_smaller_probs: pin(t1(p.verified_masses, total_q, dtype::F32)),
            verified_top_logprobs: pin(t2(p.verified_top_lp, total_q, topk, topk, dtype::F32)),
            verified_top_token_ids: pin(t2(p.verified_top_ids, total_q, topk, topk, dtype::I32)),
            num_steps: FIN_STEPS as i32,
            num_stop_tokens,
            flags: 0,
        };
        if has_optional {
            args.flags = FINALIZE_HAS_SUM_SMALLER_PROBS | FINALIZE_HAS_CONFIDENCE;
        } else {
            // The absent groups are null pointers here, not fabricated tensors.
            args.sum_smaller_probs = core::ptr::null();
            args.sampled_sum_smaller_probs = core::ptr::null_mut();
            args.verified_sum_smaller_probs = core::ptr::null_mut();
            args.accept_probs = core::ptr::null();
            args.confidence_pool = core::ptr::null();
            args.mtp_info_read_rows = core::ptr::null();
            args.stop_token_ids = core::ptr::null();
            args.emitted_stop_token = core::ptr::null_mut();
        }
        args
    }

    /// Every output of the finalize entry, with the sentinels both sides start from.
    struct FinOutputs {
        last: Vec<i32>,
        generated: Vec<i32>,
        verified: Vec<i32>,
        conf: Vec<f32>,
        emitted: Vec<u8>,
        sampled_ids: Vec<i32>,
        sampled_lp: Vec<f32>,
        sampled_masses: Vec<f32>,
        sampled_top_lp: Vec<f32>,
        sampled_top_ids: Vec<i32>,
        verified_ids: Vec<i32>,
        verified_lp: Vec<f32>,
        verified_masses: Vec<f32>,
        verified_top_lp: Vec<f32>,
        verified_top_ids: Vec<i32>,
    }

    impl FinOutputs {
        fn sentinels() -> FinOutputs {
            FinOutputs {
                last: vec![-7i32; FIN_REQ_CNT],
                generated: vec![-7i32; FIN_STEPS],
                verified: vec![-7i32; FIN_STEPS],
                conf: vec![-7f32; 1],
                emitted: vec![9u8; FIN_REQ_CNT],
                sampled_ids: vec![-7i32; FIN_REQ_CNT],
                sampled_lp: vec![-7f32; FIN_REQ_CNT],
                sampled_masses: vec![-7f32; FIN_REQ_CNT],
                sampled_top_lp: vec![-7f32; FIN_REQ_CNT * FIN_TOPK],
                sampled_top_ids: vec![-7i32; FIN_REQ_CNT * FIN_TOPK],
                verified_ids: vec![-7i32; FIN_TOTAL_Q],
                verified_lp: vec![-7f32; FIN_TOTAL_Q],
                verified_masses: vec![-7f32; FIN_TOTAL_Q],
                verified_top_lp: vec![-7f32; FIN_TOTAL_Q * FIN_TOPK],
                verified_top_ids: vec![-7i32; FIN_TOTAL_Q * FIN_TOPK],
            }
        }

        fn read(&mut self, a: &Arena, p: &FinPtrs) {
            a.get(p.last, &mut self.last);
            a.get(p.generated, &mut self.generated);
            a.get(p.verified, &mut self.verified);
            a.get(p.conf, &mut self.conf);
            a.get(p.emitted, &mut self.emitted);
            a.get(p.sampled_ids, &mut self.sampled_ids);
            a.get(p.sampled_lp, &mut self.sampled_lp);
            a.get(p.sampled_masses, &mut self.sampled_masses);
            a.get(p.sampled_top_lp, &mut self.sampled_top_lp);
            a.get(p.sampled_top_ids, &mut self.sampled_top_ids);
            a.get(p.verified_ids, &mut self.verified_ids);
            a.get(p.verified_lp, &mut self.verified_lp);
            a.get(p.verified_masses, &mut self.verified_masses);
            a.get(p.verified_top_lp, &mut self.verified_top_lp);
            a.get(p.verified_top_ids, &mut self.verified_top_ids);
        }

        fn assert_parity(&self, want: &FinOutputs) {
            assert_same_bytes("last_valid_offset", &image(&self.last), &image(&want.last));
            assert_same_bytes(
                "num_generated_tokens",
                &image(&self.generated),
                &image(&want.generated),
            );
            assert_same_bytes("num_verified_tokens", &image(&self.verified), &image(&want.verified));
            assert_same_bytes(
                "batch_confidence_error",
                &image(&self.conf),
                &image(&want.conf),
            );
            assert_same_bytes("emitted_stop_token", &self.emitted, &want.emitted);
            assert_same_bytes("sampled_token_ids", &image(&self.sampled_ids), &image(&want.sampled_ids));
            assert_same_bytes("sampled_token_logprobs", &image(&self.sampled_lp), &image(&want.sampled_lp));
            assert_same_bytes(
                "sampled_sum_smaller_probs",
                &image(&self.sampled_masses),
                &image(&want.sampled_masses),
            );
            assert_same_bytes("sampled_top_logprobs", &image(&self.sampled_top_lp), &image(&want.sampled_top_lp));
            assert_same_bytes("sampled_top_token_ids", &image(&self.sampled_top_ids), &image(&want.sampled_top_ids));
            assert_same_bytes("verified_token_ids", &image(&self.verified_ids), &image(&want.verified_ids));
            assert_same_bytes("verified_token_logprobs", &image(&self.verified_lp), &image(&want.verified_lp));
            assert_same_bytes(
                "verified_sum_smaller_probs",
                &image(&self.verified_masses),
                &image(&want.verified_masses),
            );
            assert_same_bytes("verified_top_logprobs", &image(&self.verified_top_lp), &image(&want.verified_top_lp));
            assert_same_bytes("verified_top_token_ids", &image(&self.verified_top_ids), &image(&want.verified_top_ids));
        }
    }

    /// One launch pair (zeroing kernel + per-row kernel) against the oracle.
    fn finalize_parity_case(has_optional: bool, num_stop_tokens: i32, variant: &str) {
        assert_cuda_path();
        let f = fin_fixture();
        let mut a = Arena::new(32768);
        let dev = fin_device_ptrs(&mut a, &f);
        let mut args = fin_args(&dev, has_optional, num_stop_tokens);
        let code =
            unsafe { ffi::d41f_sampler_finalize_verification_impl(&mut args, crate::stream::entry_or_refuse("d41f_sampler_finalize_verification_impl")) };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant(variant);
        let mut cuda = FinOutputs::sentinels();
        cuda.read(&a, &dev);

        let mut want = FinOutputs::sentinels();
        let host = fin_host_ptrs(&f, &mut want);
        let mut ref_args = fin_args(&host, has_optional, num_stop_tokens);
        let code =
            unsafe { ffi::d41f_sampler_finalize_verification_ref(&mut ref_args, crate::stream::entry_or_refuse("d41f_sampler_finalize_verification_ref")) };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        cuda.assert_parity(&want);

        // The zeroing launch ran first, so the counters start from 0 rather than
        // from the -7 sentinel. Every literal below is the same one
        // `oracle_expectations::finalize_verification_expectations_match_the_oracle`
        // pins against the host oracle, so a wrong expectation fails on the CPU.
        assert_same_bytes("last_valid_offset(expected)", &image(&cuda.last), &image(&FIN_LAST));
        assert_same_bytes("num_generated(expected)", &image(&cuda.generated), &image(&FIN_GENERATED));
        assert_same_bytes("num_verified(expected)", &image(&cuda.verified), &image(&FIN_VERIFIED));
        assert_same_bytes("sampled_token_ids(expected)", &image(&cuda.sampled_ids), &image(&FIN_SAMPLED_IDS));
        assert_same_bytes("sampled_lp(expected)", &image(&cuda.sampled_lp), &image(&FIN_SAMPLED_LP));
        assert_same_bytes("verified_ids(expected)", &image(&cuda.verified_ids), &image(&FIN_VERIFIED_IDS));
        assert_same_bytes("verified_lp(expected)", &image(&cuda.verified_lp), &image(&FIN_VERIFIED_LP));
        if has_optional {
            // 1.0 + 0.5 + 2.0 + 0.25, all exact dyadic addends: the atomic order
            // cannot change the total, so the scalar is compared bit for bit.
            assert_eq!(cuda.conf[0], FIN_CONF_WITH);
            assert_same_bytes("sampled_masses(expected)", &image(&cuda.sampled_masses), &image(&FIN_SAMPLED_MASSES));
            assert_same_bytes("verified_masses(expected)", &image(&cuda.verified_masses), &image(&FIN_VERIFIED_MASSES));
            assert_same_bytes("emitted(expected)", &cuda.emitted, &FIN_EMITTED_WITH);
        } else {
            assert_eq!(cuda.conf[0].to_bits(), FIN_CONF_WITHOUT.to_bits());
            // The confidence group is absent, so the device writes nothing to the
            // emitted mask and both slots keep the sentinel (this is the assertion
            // that was wrong in the first batch of these fixtures).
            assert_same_bytes("emitted(expected)", &cuda.emitted, &FIN_EMITTED_WITHOUT);
        }
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_finalize_verification_ssp0_conf0() {
        finalize_parity_case(false, 0, "finalize_verification_tl/ssp0_conf0_s3_st1");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_finalize_verification_ssp1_conf1() {
        finalize_parity_case(true, 2, "finalize_verification_tl/ssp1_conf1_s3_st2");
    }
}

// ---------------------------------------------------------------------------
// Non-GPU launch-geometry gate
// ---------------------------------------------------------------------------

/// Cross-checks the launcher's launch geometry against the exported `host.c`.
///
/// Why this test exists: the exporter's derived `dyn_smem` /
/// `host_c_authoritative.smem` fields under-report dynamic shared memory across
/// this export batch (a sanitizer run on another group hit the same class of
/// mismatch on five other entries, and `remap_draft_topk_tl` here declares a
/// 103424-byte `extern __shared__` pool that its manifest calls 0). The only
/// authority is the raw launch stack in `host.c`, whose layout is
///
///     [kernel args..., grid dims..., block.x, block.y, block.z, (smem), (stream)]
///
/// so for a 1-D grid: `slots == n_params + 5` means no dynamic shared memory and
/// `slots == n_params + 6` means the slot at `n_params + 4` is the smem size.
/// Anything else is a layout this gate does not model and it fails loudly.
///
/// The table under test is `csrc/d41f_w4c_sampling_launch_table.h`, which the
/// launcher includes (`kLaunches[]`) and from which it passes both `threads` and
/// `smem` at every launch, so this is not a copy: it is the same numbers. The
/// negative case: forcing the
/// `remap_draft_topk_topk64_v4096` smem back to 0 makes exactly that row fail.
#[cfg(test)]
mod geometry_gate {
    use std::collections::BTreeMap;

    struct Launch {
        id: String,
        threads: i64,
        smem: i64,
        kernel: usize,
        host: String,
    }

    const TABLE: &str = include_str!("../csrc/d41f_w4c_sampling_launch_table.h");

    /// Every row of the launcher's launch table. A row starts a line and may
    /// continue on the next one (the host path is long), so lines are gathered
    /// until the closing parenthesis. Comment and `#error` lines are skipped
    /// because they do not start with the macro name.
    fn table() -> Vec<Launch> {
        let lines: Vec<&str> = TABLE.lines().collect();
        let mut rows = Vec::new();
        let mut index = 0usize;
        while index < lines.len() {
            let trimmed = lines[index].trim();
            if !trimmed.starts_with("D41F_W4C_LAUNCH(") {
                index += 1;
                continue;
            }
            let mut row = trimmed.to_string();
            while !row.contains(')') {
                index += 1;
                row.push(' ');
                row.push_str(lines.get(index).expect("unterminated row").trim());
            }
            index += 1;
            let start = "D41F_W4C_LAUNCH(".len();
            let end = start + row[start..].find(')').expect("unterminated row");
            let body = &row[start..end];
            let fields: Vec<&str> = body.split(',').map(str::trim).collect();
            assert_eq!(fields.len(), 5, "row needs 5 fields: {body}");
            rows.push(Launch {
                id: fields[0].to_string(),
                threads: fields[1].parse().expect("threads"),
                smem: fields[2].parse().expect("smem"),
                kernel: fields[3].parse().expect("kernel index"),
                host: fields[4].trim_matches('"').to_string(),
            });
        }
        assert!(!rows.is_empty(), "no rows parsed from the launch table");
        rows
    }

    /// Stack slots a `host.c` launch pushes, plus the literal pushed at a given
    /// slot (used for `block.x` and the smem size).
    struct HostStack {
        slots: i64,
        literals: BTreeMap<i64, i64>,
    }

    /// Splits one `host.c` into per-launch stacks and reverse-solves the k-th one.
    fn host_stack(path: &std::path::Path, kernel: usize) -> HostStack {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        // The pushes of one launch precede its `if (<symbol>_packed == NULL) {`.
        let mut segments: Vec<(&str, &str)> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find("_packed == NULL)") {
            let marker = cursor + offset;
            let symbol_start = text[..marker].rfind("if (").expect("if ( prefix") + 4;
            let symbol = &text[symbol_start..marker];
            if !symbol.starts_with("__tvm_set_device") {
                segments.push((symbol, &text[cursor..marker]));
            }
            cursor = marker + "_packed == NULL)".len();
        }
        assert!(
            kernel < segments.len(),
            "{}: only {} launch segments, wanted #{}",
            path.display(),
            segments.len(),
            kernel
        );
        let (symbol, segment) = segments[kernel];

        let mut slots = 0i64;
        let mut literals = BTreeMap::new();
        let mut rest = segment;
        while let Some(offset) = rest.find(")[") {
            let after = &rest[offset + 2..];
            let close = after.find(']').expect("slot index");
            let index: i64 = after[..close].parse().expect("slot index digits");
            let tail = &after[close..];
            // Only the scalar pushes matter: they carry the geometry.
            if let Some(value_at) = tail.find(".v_int64) = ") {
                if value_at < 40 {
                    let rhs = &tail[value_at + ".v_int64) = ".len()..];
                    let rhs_end = rhs.find(';').expect("statement end");
                    let rhs = &rhs[..rhs_end];
                    let digits: String = rhs
                        .trim_start_matches('(')
                        .trim_start_matches('(')
                        .trim_start_matches("int64_t)")
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '-')
                        .collect();
                    if let Ok(value) = digits.parse::<i64>() {
                        literals.insert(index, value);
                    }
                }
            }
            if index + 1 > slots {
                slots = index + 1;
            }
            rest = &after[close..];
        }
        assert!(slots > 0, "{}: no stack slots parsed ({symbol})", path.display());
        HostStack { slots, literals }
    }

    /// Parameter count of the k-th kernel of a variant, from its manifest. The
    /// manifest's `params_cu_order` is the argument list the export emitted; only
    /// the derived `dyn_smem` / `smem` fields are untrusted, not this one.
    fn param_count(variant_dir: &std::path::Path, kernel: usize) -> i64 {
        let path = variant_dir.join("manifest.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let mut starts: Vec<usize> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find("\"params_cu_order\"") {
            starts.push(cursor + offset);
            cursor += offset + "\"params_cu_order\"".len();
        }
        assert!(
            kernel < starts.len(),
            "{}: only {} params_cu_order blocks",
            path.display(),
            starts.len()
        );
        let begin = starts[kernel];
        let end = starts.get(kernel + 1).copied().unwrap_or(text.len());
        let block = &text[begin..end];
        let decls = block.matches("\"decl\"").count() as i64;
        assert!(decls > 0, "{}: kernel #{} has no params", path.display(), kernel);
        decls
    }

    /// The gate itself: every row of the launcher's table must equal the geometry
    /// reverse-solved from that variant's `host.c`.
    #[test]
    fn launcher_geometry_matches_the_exported_host_stack() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vendor/TileLang/kernels");
        let rows = table();
        assert_eq!(rows.len(), 11, "the table must cover 11 kernels");
        for row in &rows {
            let host_path = root.join(&row.host);
            let variant_dir = host_path.parent().expect("host.c has a parent").to_path_buf();
            let n_params = param_count(&variant_dir, row.kernel);
            let stack = host_stack(&host_path, row.kernel);

            // args + grid(1-D) + block.xyz, then optionally smem, then the stream.
            let base = n_params + 1 + 3;
            let (smem, rule) = if stack.slots == base + 1 {
                (0i64, "no smem slot")
            } else if stack.slots == base + 2 {
                let value = stack.literals.get(&base).copied().unwrap_or_else(|| {
                    panic!(
                        "{}: smem slot {} is not a literal in {} (kernel #{})",
                        row.id,
                        base,
                        row.host,
                        row.kernel
                    )
                });
                (value, "smem slot present")
            } else {
                panic!(
                    "{}: {} stack slots do not fit the documented layout (n_params {} => {} or {})",
                    row.id,
                    stack.slots,
                    n_params,
                    base + 1,
                    base + 2
                )
            };
            let threads = stack.literals.get(&(n_params + 1)).copied().unwrap_or_else(|| {
                panic!(
                    "{}: block.x slot {} is not a literal in {} (kernel #{})",
                    row.id,
                    n_params + 1,
                    row.host,
                    row.kernel
                )
            });
            assert_eq!(
                (row.threads, row.smem),
                (threads, smem),
                "{}: launcher table says (threads {}, smem {}) but host.c reverse-solves to \
                 (threads {threads}, smem {smem}) [{rule}, n_params {n_params}, \
                 {} slots, kernel #{}]",
                row.id,
                row.threads,
                row.smem,
                stack.slots,
                row.kernel
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Oracle expectations (no GPU): the graded literals are checked here
// ---------------------------------------------------------------------------

/// Runs the host oracle (`d41f_<op>_ref`) over the shared fixtures and asserts the
/// exact values the device-side parity tests assert after their byte comparison.
///
/// This module exists because the first batch of those literals was written by
/// hand and four of them were wrong (the matched value of `map_lookup`, the
/// `is_final` row of the accept scan, the accepted mask of a golden-rejected row
/// and the `-inf` cell of the remap tile). Parity compares device against oracle,
/// so a wrong literal cannot be caught by parity - it needs the oracle alone,
/// which is exactly what this module runs. Any edit to a fixture that changes an
/// expectation therefore fails here, on the CPU, before a device run is spent.
#[cfg(test)]
mod oracle_expectations {
    use super::fixtures::*;
    use super::*;

    #[test]
    fn get_accept_result_expectations_match_the_oracle() {
        let (raw, verify, candidate, ftp, row_to_req, golden, pool, read_rows) = accept_inputs();
        let total_q = raw.len();

        // has_golden = 0.
        let mut token = vec![0i32; total_q];
        let mut accept = vec![0u8; total_q];
        let mut is_final = vec![0u8; total_q];
        get_accept_result(
            AcceptResultInputs {
                raw_accept: &raw,
                golden: None,
                draft_token_ids_pool: None,
                read_rows: None,
                candidate_token_ids: &candidate,
                is_verify: &verify,
                ftp: &ftp,
                row_to_req: &row_to_req,
            },
            AcceptResultOutputs {
                token_ids: &mut token,
                accept: &mut accept,
                is_final: &mut is_final,
            },
        )
        .expect("get_accept_result(golden0)");
        assert_same_bytes("golden0 token", &image(&token), &image(&ACCEPT_TOKEN_GOLDEN0));
        assert_same_bytes("golden0 accept", &accept, &ACCEPT_ACCEPT_GOLDEN0);
        assert_same_bytes("golden0 is_final", &is_final, &ACCEPT_FINAL_GOLDEN0);

        // has_golden = 1.
        let mut token = vec![0i32; total_q];
        let mut accept = vec![0u8; total_q];
        let mut is_final = vec![0u8; total_q];
        get_accept_result(
            AcceptResultInputs {
                raw_accept: &raw,
                golden: Some(&golden),
                draft_token_ids_pool: Some(&pool),
                read_rows: Some(&read_rows),
                candidate_token_ids: &candidate,
                is_verify: &verify,
                ftp: &ftp,
                row_to_req: &row_to_req,
            },
            AcceptResultOutputs {
                token_ids: &mut token,
                accept: &mut accept,
                is_final: &mut is_final,
            },
        )
        .expect("get_accept_result(golden1)");
        assert_same_bytes("golden1 token", &image(&token), &image(&ACCEPT_TOKEN_GOLDEN1));
        assert_same_bytes("golden1 accept", &accept, &ACCEPT_ACCEPT_GOLDEN1);
        assert_same_bytes("golden1 is_final", &is_final, &ACCEPT_FINAL_GOLDEN1);
    }

    #[test]
    fn map_lookup_by_key_expectations_match_the_oracle() {
        let key = map_by_key_key();
        let value = map_by_key_value();
        let rows = MAP_BY_KEY_ROWS as usize;
        let mut out = vec![0f32; rows];
        map_lookup_by_key(
            &value,
            64,
            &key,
            64,
            rows,
            64,
            &MAP_BY_KEY_QUERY,
            1,
            &mut out,
            1,
        )
        .expect("map_lookup(by_key)");
        assert_same_bytes("map_lookup out", &image(&out), &image(&MAP_BY_KEY_OUT));
    }

    #[test]
    fn remap_draft_topk_expectations_match_the_oracle() {
        let draft_index = remap_draft_index();
        let draft_logprobs = remap_draft_logprobs();
        let target = remap_target_index();
        let mut aligned = vec![0f32; (REMAP_TOTAL_Q * REMAP_FORCE_TOPK) as usize];
        let mut local = vec![i32::MIN; REMAP_TOTAL_Q as usize];
        let mut identity = vec![i32::MIN; REMAP_TOTAL_Q as usize];
        remap_draft_topk(
            RemapDraftTopkInputs {
                draft_topk_index: &draft_index,
                draft_topk_logprobs: &draft_logprobs,
                draft_token_ids_pool: &REMAP_DRAFT_IDS,
                target_topk_index: &target,
                target_stride: REMAP_FORCE_TOPK as usize,
                read_rows: &REMAP_READ_ROWS,
                force_topk: REMAP_FORCE_TOPK as usize,
                vocab_size: REMAP_VOCAB as usize,
            },
            RemapDraftTopkOutputs {
                aligned_logprobs: &mut aligned,
                aligned_stride: REMAP_FORCE_TOPK as usize,
                draft_local_ids: &mut local,
                identity_rows: &mut identity,
            },
        )
        .expect("remap_draft_topk");
        assert_same_bytes("identity_rows", &image(&identity), &image(&REMAP_IDENTITY));
        assert_same_bytes("draft_local_ids", &image(&local), &image(&REMAP_LOCAL));
        let cell = |row: usize, col: usize| aligned[row * REMAP_FORCE_TOPK as usize + col];
        assert_eq!(cell(0, 0).to_bits(), REMAP_CELL_0_0.to_bits(), "tile[0,0]");
        assert_eq!(cell(0, 60).to_bits(), REMAP_CELL_0_60.to_bits(), "tile[0,60]");
        assert_eq!(cell(1, 0).to_bits(), REMAP_CELL_1_0.to_bits(), "tile[1,0]");
        assert_eq!(cell(1, 60).to_bits(), REMAP_CELL_1_60.to_bits(), "tile[1,60]");
    }

    #[test]
    fn finalize_verification_expectations_match_the_oracle() {
        for with_optional in [false, true] {
            let f = fin_fixture();
            let total_q = FIN_TOTAL_Q;
            let mut last = [SENTINEL_I32; FIN_REQ_CNT];
            let mut generated = [SENTINEL_I32; FIN_STEPS];
            let mut verified = [SENTINEL_I32; FIN_STEPS];
            let mut conf = [SENTINEL_F32; 1];
            let mut emitted = [9u8; FIN_REQ_CNT];
            let mut sampled_ids = [SENTINEL_I32; FIN_REQ_CNT];
            let mut sampled_lp = [SENTINEL_F32; FIN_REQ_CNT];
            let mut sampled_masses = [SENTINEL_F32; FIN_REQ_CNT];
            let mut sampled_top_lp = [SENTINEL_F32; FIN_REQ_CNT * FIN_TOPK];
            let mut sampled_top_ids = [SENTINEL_I32; FIN_REQ_CNT * FIN_TOPK];
            let mut verified_ids = [SENTINEL_I32; FIN_TOTAL_Q];
            let mut verified_lp = [SENTINEL_F32; FIN_TOTAL_Q];
            let mut verified_masses = [SENTINEL_F32; FIN_TOTAL_Q];
            let mut verified_top_lp = [SENTINEL_F32; FIN_TOTAL_Q * FIN_TOPK];
            let mut verified_top_ids = [SENTINEL_I32; FIN_TOTAL_Q * FIN_TOPK];
            let (sums, sampled_sums, verified_sums) = if with_optional {
                (
                    Some(&f.masses[..]),
                    Some(&mut sampled_masses[..]),
                    Some(&mut verified_masses[..]),
                )
            } else {
                (None, None, None)
            };
            let (conf_in, pool, mtp, stop, emitted_out) = if with_optional {
                (
                    Some(&f.accept_probs[..]),
                    Some(&f.confidence_pool[..]),
                    Some(&f.mtp_rows[..]),
                    Some((&f.stop_ids[..], 2usize)),
                    Some(&mut emitted[..]),
                )
            } else {
                (None, None, None, None, None)
            };
            finalize_verification(
                FinalizeVerificationInputs {
                    effective_accept: &f.effective_accept,
                    is_final: &f.is_final_input,
                    effective_token_ids: &f.token_ids,
                    token_logprobs: &f.logprobs,
                    sum_smaller_probs: sums,
                    top_logprobs: Some((&f.top_logprobs, FIN_TOPK)),
                    top_token_ids: Some((&f.top_ids, FIN_TOPK)),
                    ftp: &f.ftp,
                    seqlen_q: &f.seqlen,
                    row_to_req: &f.row_to_req,
                    is_verify: &f.is_verify,
                    accept_probs: conf_in,
                    confidence_pool: pool,
                    mtp_info_read_rows: mtp,
                    stop_token_ids: stop,
                    num_steps: FIN_STEPS as i32,
                    topk_n: FIN_TOPK,
                },
                FinalizeVerificationOutputs {
                    last_valid_offset: &mut last,
                    num_generated_tokens: &mut generated,
                    num_verified_tokens: &mut verified,
                    batch_confidence_error: &mut conf,
                    emitted_stop_token: emitted_out,
                    sampled_token_ids: &mut sampled_ids,
                    sampled_token_logprobs: &mut sampled_lp,
                    sampled_sum_smaller_probs: sampled_sums,
                    sampled_top_logprobs: Some((&mut sampled_top_lp, FIN_TOPK)),
                    sampled_top_token_ids: Some((&mut sampled_top_ids, FIN_TOPK)),
                    verified_token_ids: &mut verified_ids,
                    verified_token_logprobs: &mut verified_lp,
                    verified_sum_smaller_probs: verified_sums,
                    verified_top_logprobs: Some((&mut verified_top_lp, FIN_TOPK)),
                    verified_top_token_ids: Some((&mut verified_top_ids, FIN_TOPK)),
                },
            )
            .expect("finalize_verification");
            let label = if with_optional { "with" } else { "without" };
            assert_same_bytes(label, &image(&last), &image(&FIN_LAST));
            assert_same_bytes(label, &image(&generated), &image(&FIN_GENERATED));
            assert_same_bytes(label, &image(&verified), &image(&FIN_VERIFIED));
            assert_same_bytes(label, &image(&sampled_ids), &image(&FIN_SAMPLED_IDS));
            assert_same_bytes(label, &image(&sampled_lp), &image(&FIN_SAMPLED_LP));
            assert_same_bytes(label, &image(&verified_ids), &image(&FIN_VERIFIED_IDS));
            assert_same_bytes(label, &image(&verified_lp), &image(&FIN_VERIFIED_LP));
            if with_optional {
                assert_same_bytes(label, &image(&sampled_masses), &image(&FIN_SAMPLED_MASSES));
                assert_same_bytes(label, &image(&verified_masses), &image(&FIN_VERIFIED_MASSES));
                assert_same_bytes(label, &emitted, &FIN_EMITTED_WITH);
                assert_eq!(conf[0].to_bits(), FIN_CONF_WITH.to_bits());
            } else {
                assert_same_bytes(label, &emitted, &FIN_EMITTED_WITHOUT);
                assert_eq!(conf[0].to_bits(), FIN_CONF_WITHOUT.to_bits());
            }
            let _ = total_q;
        }
    }
}

// ---------------------------------------------------------------------------
// Non-GPU variant dispatch gate
// ---------------------------------------------------------------------------

/// Pins the variant selection: for a given factory tuple, the name the table
/// selects must be the expected one, and a tuple that must not select anything
/// has to select nothing.
///
/// The table is `csrc/d41f_w4c_sampling_variants.h`, the same file the launcher
/// includes (`classify()` + `kVariantRows[]`), so this is not a copy of the
/// policy: the entry functions select *through* the table. The negative case:
/// changing a tuple in the header without changing the expectation here turns
/// this test red, which is how a "launched the wrong variant" regression is
/// supposed to surface before a device run is spent.
#[cfg(test)]
mod dispatch_gate {
    const TABLE: &str = include_str!("../csrc/d41f_w4c_sampling_variants.h");

    /// The entry ids of the table header.
    const ENTRY_PREPARE: i32 = 0;
    const ENTRY_EXPAND: i32 = 1;
    const ENTRY_MAP: i32 = 2;
    const ENTRY_REMAP: i32 = 3;
    const ENTRY_ACCEPT: i32 = 4;
    const ENTRY_FINALIZE: i32 = 5;

    struct Row {
        entry: i32,
        key: [i32; 4],
        name: String,
    }

    fn rows() -> Vec<Row> {
        let lines: Vec<&str> = TABLE.lines().collect();
        let mut out = Vec::new();
        let mut index = 0usize;
        while index < lines.len() {
            let trimmed = lines[index].trim();
            if !trimmed.starts_with("D41F_W4C_VARIANT(") {
                index += 1;
                continue;
            }
            let mut row = trimmed.to_string();
            while !row.contains(')') {
                index += 1;
                row.push(' ');
                row.push_str(lines.get(index).expect("unterminated row").trim());
            }
            index += 1;
            let start = "D41F_W4C_VARIANT(".len();
            let end = start + row[start..].find(')').expect("unterminated row");
            let fields: Vec<&str> = row[start..end].split(',').map(str::trim).collect();
            assert_eq!(fields.len(), 7, "row needs 7 fields: {row}");
            out.push(Row {
                entry: fields[1].parse().expect("entry id"),
                key: [
                    fields[2].parse().expect("k0"),
                    fields[3].parse().expect("k1"),
                    fields[4].parse().expect("k2"),
                    fields[5].parse().expect("k3"),
                ],
                name: fields[6].trim_matches('"').to_string(),
            });
        }
        assert_eq!(out.len(), 9, "the table must hold the 9 bound variants");
        out
    }

    /// Mirrors the launcher's `classify`: `-1` is a wildcard, more than one match
    /// is a table bug rather than a first-match win.
    fn classify(entry: i32, key: [i32; 4]) -> Result<Option<String>, String> {
        let mut found: Option<String> = None;
        for row in rows() {
            if row.entry != entry {
                continue;
            }
            let matches = row
                .key
                .iter()
                .zip(key.iter())
                .all(|(want, got)| *want == -1 || want == got);
            if !matches {
                continue;
            }
            if found.is_some() {
                return Err(format!("{entry}/{key:?} matches more than one row"));
            }
            found = Some(row.name);
        }
        Ok(found)
    }

    #[test]
    fn variant_selection_matches_the_table() {
        let cases: &[(i32, [i32; 4], Option<&str>)] = &[
            // No factory scalar selects these two: every tuple hits the only row.
            (ENTRY_PREPARE, [0, 0, 0, 0], Some("prepare_verification_metadata_tl/steps3")),
            (ENTRY_PREPARE, [3, 9, 1, 7], Some("prepare_verification_metadata_tl/steps3")),
            (ENTRY_EXPAND, [0, 0, 0, 0], Some("expand_sampling_params_tl/default")),
            // map_lookup: (mode, value_dtype, force_topk); BY_INDEX is i32/top-32,
            // BY_KEY is f32/top-64, and nothing else has a bound variant.
            (ENTRY_MAP, [0, 5, 32, 0], Some("map_lookup_tl/topk32_by_index_i32")),
            (ENTRY_MAP, [1, 0, 64, 0], Some("map_lookup_tl/topk64_by_key_f32")),
            (ENTRY_MAP, [1, 5, 64, 0], None),
            (ENTRY_MAP, [0, 0, 32, 0], None),
            (ENTRY_MAP, [0, 5, 31, 0], None),
            (ENTRY_MAP, [1, 0, 32, 0], None),
            (ENTRY_MAP, [2, 0, 64, 0], None),
            // remap_draft_topk: force_topk 64 only.
            (ENTRY_REMAP, [64, 0, 0, 0], Some("remap_draft_topk_tl/topk64_v4096")),
            (ENTRY_REMAP, [32, 0, 0, 0], None),
            // get_accept_result: has_golden 0 / 1.
            (ENTRY_ACCEPT, [0, 0, 0, 0], Some("get_accept_result_tl/golden0")),
            (ENTRY_ACCEPT, [1, 0, 0, 0], Some("get_accept_result_tl/golden1")),
            (ENTRY_ACCEPT, [2, 0, 0, 0], None),
            // finalize_verification: (has_sum, has_confidence, num_steps,
            // num_stop_tokens) - the ssp0 row leaves the stop count free because the
            // confidence group (the only reader) is absent, the ssp1 row pins it to 2.
            (
                ENTRY_FINALIZE,
                [0, 0, 3, 0],
                Some("finalize_verification_tl/ssp0_conf0_s3_st1"),
            ),
            (
                ENTRY_FINALIZE,
                [0, 0, 3, 5],
                Some("finalize_verification_tl/ssp0_conf0_s3_st1"),
            ),
            (
                ENTRY_FINALIZE,
                [1, 1, 3, 2],
                Some("finalize_verification_tl/ssp1_conf1_s3_st2"),
            ),
            (ENTRY_FINALIZE, [1, 1, 3, 1], None),
            (ENTRY_FINALIZE, [0, 1, 3, 0], None),
            (ENTRY_FINALIZE, [1, 0, 3, 0], None),
            (ENTRY_FINALIZE, [0, 0, 2, 0], None),
        ];
        for (entry, key, want) in cases {
            let got = classify(*entry, *key).unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(
                got.as_deref(),
                *want,
                "entry {entry} tuple {key:?} selected {got:?}, expected {want:?}"
            );
        }
    }
}
